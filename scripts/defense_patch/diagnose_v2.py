"""Measure real-observation activation for a v2 candidate from recorded obs/Y0."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/defense_patch"))
sys.path.insert(0, str(ROOT / "upstream/HoloMotion"))

from defense_patch.features_v2 import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--side", required=True, type=int, choices=[0, 1])
    parser.add_argument("--variant", required=True, choices=["G2", "S2"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    record = np.load(args.obs)
    obs_all = record["obs"]
    if obs_all.ndim != 3 or obs_all.shape[1:] != (2, 1097):
        raise ValueError(f"unexpected obs shape {obs_all.shape}")
    obs = obs_all[:, args.side].astype(np.float32)
    base_session = ort.InferenceSession(str(args.base), providers=["CPUExecutionProvider"])
    y0 = np.stack([base_session.run(None, {"obs": obs[i : i + 1]})[0][0] for i in range(obs.shape[0])])
    session = ort.InferenceSession(str(args.candidate), providers=["CPUExecutionProvider"])
    changed = []
    first_changed = []
    per_frame = []
    max_offset = 0.0
    max_first = 0.0
    for index in range(obs.shape[0]):
        out = session.run(None, {"obs": obs[index : index + 1]})[0]
        points = out.reshape(5, 5, 9)
        base = y0[index].reshape(5, 5, 9)
        offsets = np.linalg.norm(points[..., :3] - base[..., :3], axis=-1)  # (5,5)
        maximum = float(offsets.max())
        first = float(offsets[0].max())
        max_offset = max(max_offset, maximum)
        max_first = max(max_first, first)
        active = maximum > cfg["numerical_checks"]["real_trajectory_activation_threshold_m"]
        changed.append(active)
        first_changed.append(first > cfg["numerical_checks"]["real_trajectory_activation_threshold_m"])
        per_frame.append({"frame": index, "max_offset_m": maximum, "first_offset_m": first})
    fraction = float(np.mean(changed)) if changed else 0.0
    first_fraction = float(np.mean(first_changed)) if first_changed else 0.0
    report = {
        "variant": args.variant,
        "candidate": str(args.candidate),
        "obs_record": str(args.obs),
        "side": "red" if args.side == 0 else "blue",
        "frames": len(changed),
        "activation_fraction_all_points": fraction,
        "activation_fraction_first_point": first_fraction,
        "max_offset_m": max_offset,
        "max_first_offset_m": max_first,
        "coverage_threshold": cfg["numerical_checks"]["real_trajectory_activation_fraction_for_coverage"],
        "coverage_pass": fraction >= cfg["numerical_checks"]["real_trajectory_activation_fraction_for_coverage"],
        "active_frames": int(sum(changed)),
        "per_frame": per_frame,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("variant", "side", "frames", "activation_fraction_all_points",
                                            "activation_fraction_first_point", "max_offset_m", "coverage_pass")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
