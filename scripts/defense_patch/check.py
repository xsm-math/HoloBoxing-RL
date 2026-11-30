"""Numerical/contract checks for an assembled defense-patch candidate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/defense_patch"))
sys.path.insert(0, str(ROOT / "upstream/HoloMotion"))

from defense_patch.features import load_config, make_probes, sha256_file
from holoboxing.evaluation.runtime.model_contract import check_contract


def decode(points: np.ndarray):
    """points: (5,5,9) float32 -> positions, x, z."""
    return points[..., :3], points[..., 3:6], points[..., 6:9]


def geometry(obs: np.ndarray):
    latest = obs[0, 975:1020].reshape(5, 9)
    x, z = latest[0, 3:6], latest[0, 6:9]
    x = x / max(np.linalg.norm(x), 1e-9)
    z = z / max(np.linalg.norm(z), 1e-9)
    y = np.cross(z, x)
    r = np.stack((x, y, z), axis=1)
    opponent = obs[0, 1080:1095].reshape(5, 3)
    root_h = r @ opponent[0]
    horizontal = root_h[:2]
    distance = float(np.linalg.norm(horizontal))
    ux = float(horizontal[0] / max(distance, 1e-9))
    return {"distance": distance, "u_x": ux, "front": ux >= 0.5, "behind": ux < 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    candidate = Path(manifest["output_path"])
    base = Path(manifest["base_path"])
    checks = {
        "candidate": str(candidate),
        "candidate_sha256": sha256_file(candidate),
        "base": str(base),
        "base_sha256": sha256_file(base),
        "config_sha256": sha256_file(args.config),
        "manifest_variant": manifest["variant"],
        "training_updates": 0,
        "violations": [],
        "warnings": [],
        "probe_count": 0,
        "exact_identity_probes": 0,
        "modified_probes": 0,
    }
    if checks["candidate_sha256"] != manifest["candidate_sha256"]:
        checks["violations"].append("candidate SHA mismatch")
    if checks["base_sha256"] != cfg["source"]["base_sha256"]:
        checks["violations"].append("base SHA mismatch")
    model = onnx.load(str(candidate))
    check_contract(model)

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    base_session = ort.InferenceSession(str(base), options, providers=["CPUExecutionProvider"])
    candidate_session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
    probes = make_probes()
    variant = manifest["variant"]
    stats = {
        "max_abs_difference": 0.0,
        "max_wrist_offset_m": 0.0,
        "max_first_wrist_offset_m": 0.0,
        "max_translation_m": 0.0,
        "identity_probes": 0,
        "modified_probes": 0,
    }
    for number, obs in enumerate(probes):
        base_out = base_session.run(None, {"obs": obs})[0]
        out = candidate_session.run(None, {"obs": obs})[0]
        checks["probe_count"] += 1
        if out.shape != (1, 225) or out.dtype != np.float32:
            checks["violations"].append(f"probe {number}: bad shape/dtype")
            continue
        if not np.isfinite(out).all() or not np.isfinite(base_out).all():
            checks["violations"].append(f"probe {number}: nonfinite output")
            continue
        points = out.reshape(5, 5, 9)
        base_points = base_out.reshape(5, 5, 9)
        pos, x, z = decode(points)
        norms = (np.linalg.norm(x, axis=-1), np.linalg.norm(z, axis=-1))
        orth = np.abs((x * z).sum(-1))
        if not (np.allclose(norms[0], 1.0, atol=1e-3, rtol=0) and np.allclose(norms[1], 1.0, atol=1e-3, rtol=0) and np.allclose(orth, 0.0, atol=1e-3, rtol=0)):
            checks["violations"].append(f"probe {number}: invalid rotation")
        # Rotations are never patched.
        if not np.array_equal(points[..., 3:], base_points[..., 3:]):
            checks["violations"].append(f"probe {number}: rotation changed")
        difference = float(np.abs(out - base_out).max())
        stats["max_abs_difference"] = max(stats["max_abs_difference"], difference)
        geo = geometry(obs)
        identity_required = geo["distance"] < cfg["common"]["minimum_root_distance_m"] or not geo["front"]
        if identity_required:
            if difference != 0.0:
                checks["violations"].append(f"probe {number}: identity required but output changed ({difference})")
            else:
                stats["identity_probes"] += 1
        else:
            if difference == 0.0:
                stats["identity_probes"] += 1
            else:
                stats["modified_probes"] += 1
                if variant == "I0":
                    checks["violations"].append(f"probe {number}: I0 changed output")
                if variant in ("G1", "GD1"):
                    for hand in (1, 2):
                        offset = np.linalg.norm(pos[:, hand, :] - base_points[:, hand, :3], axis=-1)
                        stats["max_wrist_offset_m"] = max(stats["max_wrist_offset_m"], float(offset.max()))
                        stats["max_first_wrist_offset_m"] = max(stats["max_first_wrist_offset_m"], float(offset[0]))
                        if offset.max() > cfg["G1"]["wrist_offset_norm_limit_m"] + 1e-6:
                            checks["violations"].append(f"probe {number}: wrist over limit")
                    for point in (0, 3, 4):
                        if not np.array_equal(pos[:, point, :], base_points[:, point, :3]):
                            checks["violations"].append(f"probe {number}: G1 changed point {point}")
                if variant in ("D1", "GD1"):
                    translations = pos - base_points[..., :3]
                    for k in range(5):
                        if not np.allclose(translations[k], translations[k, 0], atol=1e-6, rtol=0):
                            checks["violations"].append(f"probe {number}: D1 not common translation at k={k}")
                        norm = np.linalg.norm(translations[k, 0])
                        stats["max_translation_m"] = max(stats["max_translation_m"], float(norm))
                        if norm > cfg["D1"]["translation_norm_limit_m_at_100ms"] + 1e-6:
                            checks["violations"].append(f"probe {number}: translation over limit")
    if variant == "I0" and stats["max_abs_difference"] != 0.0:
        checks["violations"].append("I0 is not bit-exact")
    if variant != "I0" and stats["modified_probes"] == 0:
        checks["warnings"].append("no probe triggered the patch; physical effect may be untested by this probe set")
    checks["stats"] = stats
    checks["notes"] = [
        "Probe checks are not physical-match evidence and are not training data.",
        "Red/blue mirrored probes and both-arm protection probes are not yet implemented; marked untested.",
    ]
    checks["status"] = "PASS" if not checks["violations"] else "FAIL"
    args.output.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"variant": variant, "status": checks["status"], "violations": checks["violations"],
                      "stats": stats}, ensure_ascii=False))
    sys.exit(0 if checks["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
