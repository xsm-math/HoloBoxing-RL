"""Build a single-file defense-patch candidate by composing the frozen base ONNX.

Only the final output is connected to the patch head; no base graph node is
edited. I0 is the explicit zero-patch identity build.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/defense_patch"))
sys.path.insert(0, str(ROOT / "scripts/reengagement"))
sys.path.insert(0, str(ROOT / "upstream/HoloMotion"))

from defense_patch.features import load_config, make_probes, sha256_file
from defense_patch.patch import PatchModule
from build_policies import export
from holoboxing.evaluation.runtime.model_contract import CONTRACT, check_contract
from holoboxing.evaluation.runtime.policy_output import sanitize_target_pose

PATCH_FILES = ("features.py", "patch.py", "build.py", "check.py", "audit.py")


def patch_source_hash() -> str:
    import hashlib

    digest = hashlib.sha256()
    for name in PATCH_FILES:
        path = Path(__file__).parent / name
        if path.exists():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def run_parity(base: Path, candidate: Path, probes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    base_session = ort.InferenceSession(str(base), options, providers=["CPUExecutionProvider"])
    candidate_session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
    maximum, exact = 0.0, 0
    for obs in probes:
        expected = base_session.run(None, {"obs": obs})[0]
        actual = candidate_session.run(None, {"obs": obs})[0]
        delta = float(np.abs(actual - expected).max())
        maximum = max(maximum, delta)
        exact += int(delta == 0.0)
        _, repairs = sanitize_target_pose(actual)
        if any(repairs.values()):
            raise ValueError(f"Output repairs required for {candidate}: {repairs}")
    return {"probes": len(probes), "max_abs_difference": maximum, "exact_probes": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=["I0", "G1", "D1", "GD1"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    base = (ROOT / cfg["source"]["base_path"]).resolve()
    base_sha = sha256_file(base)
    if base_sha != cfg["source"]["base_sha256"]:
        raise ValueError(f"Base SHA mismatch: {base_sha} != {cfg['source']['base_sha256']}")
    config_sha = sha256_file(args.config)
    patch_sha = patch_source_hash()

    probes = make_probes()
    module = PatchModule(cfg, args.variant)
    record = export(base, destination, module, probes)

    parity = run_parity(base, destination, probes)
    if args.variant == "I0" and parity["max_abs_difference"] != 0.0:
        raise ValueError(f"I0 is not bit-exact: {parity}")

    model = onnx.load(destination)
    from onnx import helper

    properties = {
        "policy_contract": CONTRACT,
        "patch_experiment": cfg["experiment_id"],
        "patch_variant": args.variant,
        "patch_version": "v1",
        "base_sha256": base_sha,
        "config_sha256": config_sha,
        "patch_source_sha256": patch_sha,
        "candidate_sha256": sha256_file(destination),
        "training_updates": "0",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    helper.set_model_props(model, properties)
    onnx.save(model, destination)
    check_contract(onnx.load(destination))

    candidate_sha = sha256_file(destination)
    manifest = {
        "experiment_id": cfg["experiment_id"],
        "variant": args.variant,
        "method": cfg.get("method"),
        "training_updates": 0,
        "config_path": str(args.config.resolve()),
        "config_sha256": config_sha,
        "base_path": str(base),
        "base_sha256": base_sha,
        "patch_source_sha256": patch_sha,
        "patch_source_files": [str(Path(__file__).parent / n) for n in PATCH_FILES if (Path(__file__).parent / n).exists()],
        "output_path": str(destination),
        "candidate_sha256": candidate_sha,
        "candidate_bytes": destination.stat().st_size,
        "policy_contract": CONTRACT,
        "export_record": record,
        "base_parity": parity,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "build_dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "torch": torch.__version__,
        },
        "model_properties": properties,
    }
    manifest_path = destination.with_suffix(".manifest.json")
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"variant": args.variant, "output": str(destination), "sha256": candidate_sha,
                      "base_parity": parity, "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
