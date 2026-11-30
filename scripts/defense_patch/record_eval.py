"""Read-only observation recorder for v2 diagnostic collection.

Wraps the official upper-observation method and records the exact legal obs
input. It changes no physics, controller, observation construction or action,
and keeps the CUDA execution path. Y0 is recomputed from the frozen base ONNX
offline for diagnosis; the base is deterministic.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from holoboxing.evaluation.match import evaluate_match
from holoboxing.evaluation.runtime import ordered_topk, upper
from holoboxing.evaluation.runtime.holomotion_v2_runtime import install_runtime
from holoboxing.evaluation.runtime.model_contract import sha256

CASES = {
    "before-red": ("before", "opponent"),
    "after-red": ("defense", "opponent"),
    "before-blue": ("opponent", "before"),
    "after-blue": ("opponent", "defense"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    case = parser.parse_args().case
    assets = Path(os.environ["HOLOBOXING_ASSETS"])
    lower = Path(os.environ["HOLOBOXING_LOWER"])
    frozen = (lower / "exported" / "model_10500.onnx").resolve(strict=True)
    cache = Path("/eval-cache/lower_batch_1_ordered.onnx")
    record = json.loads(cache.with_suffix(".json").read_text())
    if record["specialized_sha256"] != sha256(frozen):
        raise ValueError("The cached graph came from a different frozen model")
    if record["converter_sha256"] != sha256(Path(ordered_topk.__file__)):
        raise ValueError("The cached graph came from a different converter")
    if record["execution_bytes"] != cache.stat().st_size or record["execution_sha256"] != sha256(cache):
        raise ValueError("The cached graph failed integrity verification")

    original_execution = ordered_topk.execution_source

    def execution_source(path):
        if Path(path).resolve() == frozen:
            return str(cache)
        return original_execution(path)

    ordered_topk.execution_source = execution_source
    install_runtime(lower)
    captured = []
    original_window = upper.FivePointReferencePair.window

    def recording_window(self, kinematics, *, fighters=(0, 1)):
        result = original_window(self, kinematics, fighters=fighters)
        raw_obs = self.features.outputs["obs"]
        observations = np.asarray(raw_obs.numpy() if hasattr(raw_obs, "numpy") else raw_obs, dtype=np.float32)
        for index, fighter in enumerate(fighters):
            captured.append((int(fighter), observations[fighter].copy(), np.array(result[index], dtype=np.float32, copy=True)))
        return result

    upper.FivePointReferencePair.window = recording_window
    inputs = Path("/inputs")
    red, blue = (inputs / f"{name}.onnx" for name in CASES[case])
    output = Path("/results") / case
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print(f"VERIFIED_FILE_BACKED_LOWER {record['execution_sha256']}", flush=True)
    try:
        print(f"MATCH_START {case}", flush=True)
        match = evaluate_match(red, blue, assets, lower, output)
        print("MATCH_COMPLETE " + json.dumps({"case": case, "wall_s": round(time.monotonic() - started, 2), **match}), flush=True)
    finally:
        upper.FivePointReferencePair.window = original_window
        ordered_topk.execution_source = original_execution

    if not captured:
        raise ValueError("no observations captured")
    pairs = len(captured) // 2
    if pairs * 2 != len(captured):
        raise ValueError(f"unexpected capture count: {len(captured)}")
    obs = np.stack([item[1] for item in captured]).reshape(pairs, 2, 1097)
    y0 = np.stack([item[2] for item in captured]).reshape(pairs, 2, 225)
    path = output / "obs_capture.npz"
    np.savez_compressed(path, obs=obs, y0=y0, case=case)
    print(json.dumps({"capture": str(path), "frames": pairs,
                      "obs_shape": list(obs.shape), "y0_shape": list(y0.shape),
                      "bytes": path.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
