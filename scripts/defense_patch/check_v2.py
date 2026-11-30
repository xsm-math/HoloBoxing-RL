"""v2 checks: independent NumPy reference, PyTorch formula and ONNX candidate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/defense_patch"))
sys.path.insert(0, str(ROOT / "upstream/HoloMotion"))

from defense_patch.features import make_probes
from defense_patch.features_v2 import load_config, sha256_file
from defense_patch.patch_v2 import patch_v2
from holoboxing.evaluation.runtime.model_contract import check_contract

EPS = 1e-6
H = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)


def ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def sat(v, limit):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.minimum(1.0, limit / np.maximum(n, EPS))


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, EPS)


def root_matrix(x, z):
    return np.stack((x, np.cross(z, x), z), axis=-1)


def common_features(obs, y0, cfg):
    c = cfg["common"]
    points = y0.reshape(1, 5, 5, 9)
    latest = obs[:, 975:1020].reshape(1, 5, 9)
    previous = obs[:, 867:912].reshape(1, 5, 9)
    opponent = obs[:, 1080:1095].reshape(1, 5, 3)
    x, z = latest[:, 0, 3:6], latest[:, 0, 6:9]
    valid = (
        (np.abs(np.linalg.norm(x, axis=-1) - 1) <= c["axes_norm_error_max"]).all()
        and (np.abs(np.linalg.norm(z, axis=-1) - 1) <= c["axes_norm_error_max"]).all()
        and (np.abs((x * z).sum(-1)) <= c["axes_dot_error_max"]).all()
    )
    r_hp = root_matrix(unit(x), unit(z))
    root_h = np.matmul(r_hp, opponent[:, 0, :, None])[..., 0]
    horizontal = root_h[:, :2]
    d = np.linalg.norm(horizontal, axis=-1)
    u = horizontal / np.maximum(d, EPS)[:, None]
    t = np.stack((-u[:, 1], u[:, 0], np.zeros_like(u[:, 0])), axis=-1)
    remaining = obs[:, 1095]
    elapsed = np.maximum(0.0, cfg["evaluation"]["duration_s"] - remaining)
    F = (
        ramp(u[:, 0], *c["front_cosine_rise"])
        * ramp(elapsed, *c["settling_seconds"])
        * ramp(d, *c["distance_rise_m"])
        * (1.0 - ramp(d, *c["distance_fall_m"]))
    )
    wrists = opponent[:, 1:3]
    rho = []
    for center, radius in zip(c["threat_centers_P_m"], c["threat_radii_m"]):
        dist = np.linalg.norm(wrists - np.array(center, np.float32), axis=-1)
        rho.append(ramp(radius + c["threat_margin_m"] - dist, 0.0, c["threat_transition_m"]))
    rho = np.stack(rho, axis=-1)
    risk = rho.reshape(1, -1).max(-1)
    return {"points": points, "latest": latest, "previous": previous, "opponent": opponent, "valid": valid,
            "r_hp": r_hp, "u": u, "t": t, "d": d, "F": F, "risk": risk, "rho": rho}


def reference_patch(obs, y0, cfg, variant):
    pts = y0.reshape(1, 5, 5, 9)
    if variant == "I0":
        return y0.copy()
    f = common_features(obs, y0, cfg)
    if not f["valid"]:
        return y0.copy()
    if variant == "G2":
        g = cfg["G2"]
        u = f["u"]
        u3 = np.concatenate((u, np.zeros_like(u[:, :1])), axis=-1)
        q_now = f["latest"][:, 1:3, :3] - f["latest"][:, 0:1, :3]
        q_prev = f["previous"][:, 1:3, :3] - f["previous"][:, 0:1, :3]
        v_now = ((q_now - q_prev) / cfg["common"]["control_dt_s"] * u3[:, None, :]).sum(-1)
        wrist = pts[:, :, 1:3, :3]
        pelvis = pts[:, :, 0:1, :3]
        rel_h = np.matmul(wrist - pelvis, f["r_hp"].transpose(0, 2, 1))
        seg = (rel_h[:, 1:] - rel_h[:, :-1]) / cfg["common"]["control_dt_s"]
        v_seg = (seg * u3[:, None, None, :]).sum(-1)
        vmax = v_seg.max(1)
        retract = ramp(-v_now, *g["current_retraction_speed_rise_m_s"]) * ramp(-vmax, *g["planned_retraction_speed_rise_m_s"])
        retract = np.where((v_seg >= 0).any(1), 0.0, retract)
        local = np.array([g["guard_anchor_body_m"], [g["guard_anchor_body_m"][0], -g["guard_anchor_body_m"][1], g["guard_anchor_body_m"][2]]], np.float32)[None]
        r_future = root_matrix(unit(pts[:, :, 0, 3:6]), unit(pts[:, :, 0, 6:9]))
        guard = pts[:, :, 0:1, :3] + np.matmul(local[:, None, :, :], r_future.transpose(0, 1, 3, 2))
        b = guard[:, 0] - wrist[:, 0]
        m = (wrist[:, 4] - pts[:, 4, 0:1, :3]) - (wrist[:, 0] - pts[:, 0, 0:1, :3])
        nb, nm = np.linalg.norm(b, axis=-1, keepdims=True), np.linalg.norm(m, axis=-1, keepdims=True)
        align = (unit(b) * unit(m)).sum(-1)
        align = np.where((nb[..., 0] > EPS) & (nm[..., 0] > EPS), align, 0.0)
        priority = retract * ramp(align, *g["return_alignment_cosine_rise"])
        select = np.stack((ramp(priority[:, 0] - priority[:, 1], *g["selection_difference_rise"]),
                           ramp(priority[:, 1] - priority[:, 0], *g["selection_difference_rise"])), 1)
        delta = sat(guard - wrist, g["wrist_offset_limit_m_at_100ms"]) * H[None, :, None, None] * (
            f["F"] * f["risk"])[:, None, None, None] * priority[:, None, :, None] * select[:, None, :, None]
        original = pts[..., :3].copy()
        left = original[:, :, 1] + delta[:, :, 0]
        right = original[:, :, 2] + delta[:, :, 1]
        left = np.where(select[:, 0, None, None] > 0, left, original[:, :, 1])
        right = np.where(select[:, 1, None, None] > 0, right, original[:, :, 2])
        positions = np.stack((original[:, :, 0], left, right, original[:, :, 3], original[:, :, 4]), 2)
        out = np.concatenate((positions, pts[..., 3:]), -1)
        active = (f["F"] * f["risk"]) > 0
        return np.where(active[:, None, None, None], out, pts).reshape(1, 225)
    # S2
    s = cfg["S2"]
    arms = f["opponent"][:, 1:3]
    centers = np.array(cfg["common"]["threat_centers_P_m"], np.float32)[None, None, :, :]
    diff = centers - arms[:, :, None, :]
    b_h = np.matmul(diff, f["r_hp"].transpose(0, 2, 1))
    along = (b_h * f["t"][:, None, None, :]).sum(-1)
    weight = f["rho"] ** 2
    moment = (weight * along).sum((-1, -2)) / (weight.sum((-1, -2)) + EPS)
    upright = ramp((f["latest"][:, 0, 6:9] / np.maximum(np.linalg.norm(f["latest"][:, 0, 6:9], axis=-1, keepdims=True), EPS) * np.array([0, 0, 1], np.float32)).sum(-1), *s["upright_z_cosine_rise"])
    alpha = f["F"] * f["risk"] * upright * np.tanh(moment / s["lateral_moment_softness_m"])
    direction = np.matmul(f["r_hp"].transpose(0, 2, 1), f["t"][..., None])[..., 0]
    displacement = H[None, :, None] * s["pelvis_offset_limit_m_at_100ms"] * alpha[:, None, None] * direction[:, None, :]
    pelvis = pts[:, :, 0, :3]
    increases = []
    for j in (1, 2, 3, 4):
        vec = pts[:, :, j, :3] - pelvis
        increases.append(np.linalg.norm(vec - displacement, axis=-1) - np.linalg.norm(vec, axis=-1))
    inc = np.stack(increases, -1).max()
    beta = min(1.0, s["max_point_to_pelvis_length_increase_m"] / max(inc, EPS))
    displacement = beta * displacement
    positions = np.stack((pelvis + displacement, pts[:, :, 1, :3], pts[:, :, 2, :3], pts[:, :, 3, :3], pts[:, :, 4, :3]), 2)
    out = np.concatenate((positions, pts[..., 3:]), -1)
    active = (f["F"] * f["risk"] * upright) > 0
    return np.where(active[:, None, None, None], out, pts).reshape(1, 225)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    candidate, base = Path(manifest["output_path"]), Path(manifest["base_path"])
    checks = {"variant": manifest["variant"], "candidate": str(candidate), "base": str(base),
              "candidate_sha256": sha256_file(candidate), "base_sha256": sha256_file(base),
              "config_sha256": sha256_file(args.config), "violations": [], "warnings": [], "stats": {}}
    if checks["candidate_sha256"] != manifest["candidate_sha256"]:
        checks["violations"].append("candidate SHA mismatch")
    check_contract(onnx.load(str(candidate)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    bs = ort.InferenceSession(str(base), options, providers=["CPUExecutionProvider"])
    cs = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
    probes = make_probes()
    max_np_torch = max_onnx_torch = max_onnx_np = 0.0
    max_wrist = max_first_wrist = max_pelvis = max_length = 0.0
    exact_identity = 0
    modified = 0
    for idx, obs in enumerate(probes):
        y0 = bs.run(None, {"obs": obs})[0]
        onnx_out = cs.run(None, {"obs": obs})[0]
        t_out = patch_v2(torch.from_numpy(obs), torch.from_numpy(y0), cfg, manifest["variant"]).detach().numpy()
        n_out = reference_patch(obs, y0, cfg, manifest["variant"])
        max_np_torch = max(max_np_torch, float(np.abs(n_out - t_out).max()))
        max_onnx_torch = max(max_onnx_torch, float(np.abs(onnx_out - t_out).max()))
        max_onnx_np = max(max_onnx_np, float(np.abs(onnx_out - n_out).max()))
        if not np.isfinite(onnx_out).all():
            checks["violations"].append(f"probe {idx} nonfinite")
            continue
        p = onnx_out.reshape(5, 5, 9)
        p0 = y0.reshape(5, 5, 9)
        x, z = p[..., 3:6], p[..., 6:9]
        if not (np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-3, rtol=0) and np.allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-3, rtol=0) and np.allclose((x * z).sum(-1), 0, atol=1e-3, rtol=0)):
            checks["violations"].append(f"probe {idx} invalid rotation")
        if not np.array_equal(p[..., 3:], p0[..., 3:]):
            checks["violations"].append(f"probe {idx} rotation changed")
        diff = float(np.abs(onnx_out - y0).max())
        if diff == 0:
            exact_identity += 1
        else:
            modified += 1
            if manifest["variant"] == "G2":
                for hand in (1, 2):
                    off = np.linalg.norm(p[..., hand, :3] - p0[..., hand, :3], axis=-1)
                    max_wrist = max(max_wrist, float(off.max()))
                    max_first_wrist = max(max_first_wrist, float(off[0]))
                changed = [hand for hand in (1, 2) if np.abs(p[..., hand, :3] - p0[..., hand, :3]).max() > 1e-8]
                if len(changed) > 1:
                    checks["violations"].append(f"probe {idx} changed both wrists")
                if max_wrist > cfg["G2"]["wrist_offset_limit_m_at_100ms"] + 1e-6:
                    checks["violations"].append(f"probe {idx} wrist over limit")
            if manifest["variant"] == "S2":
                max_pelvis = max(max_pelvis, float(np.linalg.norm(p[:, 0, :3] - p0[:, 0, :3], axis=-1).max()))
                if max_pelvis > cfg["S2"]["pelvis_offset_limit_m_at_100ms"] + 1e-6:
                    checks["violations"].append(f"probe {idx} pelvis over limit")
                for point in (1, 2, 3, 4):
                    if not np.array_equal(p[:, point, :3], p0[:, point, :3]):
                        checks["violations"].append(f"probe {idx} changed point {point}")
                for k in range(5):
                    for point in (1, 2, 3, 4):
                        l0 = np.linalg.norm(p0[k, point, :3] - p0[k, 0, :3])
                        l1 = np.linalg.norm(p0[k, point, :3] - p[k, 0, :3])
                        max_length = max(max_length, float(l1 - l0))
    if max_onnx_torch > cfg["numerical_checks"]["numpy_torch_onnx_max_abs_error"]:
        checks["violations"].append(f"ONNX-vs-Torch {max_onnx_torch}")
    if max_np_torch > cfg["numerical_checks"]["numpy_torch_onnx_max_abs_error"]:
        checks["violations"].append(f"NumPy-vs-Torch {max_np_torch}")
    if manifest["variant"] == "I0" and modified:
        checks["violations"].append("I0 changed outputs")
    if manifest["variant"] != "I0" and modified == 0:
        checks["warnings"].append("no probe triggered the patch")
    checks["stats"] = {
        "probes": len(probes), "modified_probes": modified, "exact_identity_probes": exact_identity,
        "max_numpy_torch": max_np_torch, "max_onnx_torch": max_onnx_torch, "max_onnx_numpy": max_onnx_np,
        "max_g2_wrist_offset_m": max_wrist, "max_g2_first_wrist_offset_m": max_first_wrist,
        "max_s2_pelvis_offset_m": max_pelvis, "max_s2_length_increase_m": max_length,
    }
    checks["status"] = "PASS" if not checks["violations"] else "FAIL"
    args.output.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"variant": checks["variant"], "status": checks["status"], "violations": checks["violations"], "stats": checks["stats"]}, ensure_ascii=False))
    sys.exit(0 if checks["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
