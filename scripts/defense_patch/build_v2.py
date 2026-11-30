"""Build model4 defense-patch v2 candidates I0/G2/S2."""
from __future__ import annotations

import argparse
import json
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

from defense_patch.features import make_probes
from defense_patch.features_v2 import load_config, sha256_file
from defense_patch.patch_v2 import PatchV2
from build_policies import export
from holoboxing.evaluation.runtime.model_contract import CONTRACT, check_contract
from holoboxing.evaluation.runtime.policy_output import sanitize_target_pose

PATCH_FILES = ("features_v2.py", "patch_v2.py", "build_v2.py", "check_v2.py", "diagnose_v2.py", "audit_v2.py")


def patch_source_hash():
    import hashlib
    digest = hashlib.sha256()
    for name in PATCH_FILES:
        path = Path(__file__).parent / name
        if path.exists():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def parity(base, candidate, probes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    bs = ort.InferenceSession(str(base), options, providers=["CPUExecutionProvider"])
    cs = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
    maximum, exact = 0.0, 0
    for obs in probes:
        e = bs.run(None, {"obs": obs})[0]
        a = cs.run(None, {"obs": obs})[0]
        d = float(np.abs(a - e).max())
        maximum = max(maximum, d)
        exact += int(d == 0.0)
        _, repairs = sanitize_target_pose(a)
        if any(repairs.values()):
            raise ValueError(f"repairs required for {candidate}: {repairs}")
    return {"probes": len(probes), "max_abs_difference": maximum, "exact_probes": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=["I0", "G2", "S2"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    base = (ROOT / cfg["base_path"]).resolve()
    base_sha = sha256_file(base)
    if base_sha != cfg["base_sha256"]:
        raise ValueError(f"base SHA mismatch: {base_sha}")
    config_sha = sha256_file(args.config)
    patch_sha = patch_source_hash()
    probes = make_probes()
    record = export(base, destination, PatchV2(cfg, args.variant), probes)
    result = parity(base, destination, probes)
    if args.variant == "I0" and result["max_abs_difference"] != 0.0:
        raise ValueError(f"I0 not exact: {result}")
    model = onnx.load(destination)
    from onnx import helper

    props = {
        "policy_contract": CONTRACT,
        "patch_experiment": cfg["experiment_id"],
        "patch_variant": args.variant,
        "patch_version": "v2",
        "base_sha256": base_sha,
        "config_sha256": config_sha,
        "patch_source_sha256": patch_sha,
        "candidate_sha256": sha256_file(destination),
        "training_updates": "0",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    helper.set_model_props(model, props)
    onnx.save(model, destination)
    check_contract(onnx.load(destination))
    candidate_sha = sha256_file(destination)
    manifest = {
        "experiment_id": cfg["experiment_id"],
        "variant": args.variant,
        "training_updates": 0,
        "config_path": str(args.config.resolve()),
        "config_sha256": config_sha,
        "base_path": str(base),
        "base_sha256": base_sha,
        "patch_source_sha256": patch_sha,
        "output_path": str(destination),
        "candidate_sha256": candidate_sha,
        "candidate_bytes": destination.stat().st_size,
        "policy_contract": CONTRACT,
        "export_record": record,
        "base_parity": result,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "build_dependencies": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "onnx": onnx.__version__, "onnxruntime": ort.__version__, "torch": torch.__version__,
        },
        "model_properties": props,
    }
    manifest_path = destination.with_suffix(".manifest.json")
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"variant": args.variant, "output": str(destination), "sha256": candidate_sha,
                      "base_parity": result, "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
