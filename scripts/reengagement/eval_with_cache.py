"""Run the official v12 evaluator with a verified file-backed lower graph."""

import argparse
import json
import os
from pathlib import Path
import time

from holoboxing.evaluation.match import evaluate_match
from holoboxing.evaluation.runtime import ordered_topk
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

    original = ordered_topk.execution_source

    def execution_source(path):
        if Path(path).resolve() == frozen:
            return str(cache)
        return original(path)

    ordered_topk.execution_source = execution_source
    inputs = Path("/inputs")
    red, blue = (inputs / f"{name}.onnx" for name in CASES[case])
    output = Path("/results") / case
    started = time.monotonic()
    print(f"VERIFIED_FILE_BACKED_LOWER {record['execution_sha256']}", flush=True)
    try:
        print(f"MATCH_START {case}", flush=True)
        match = evaluate_match(red, blue, assets, lower, output)
        print(
            "MATCH_COMPLETE "
            + json.dumps({"case": case, "wall_s": round(time.monotonic() - started, 2), **match}),
            flush=True,
        )
    finally:
        ordered_topk.execution_source = original


if __name__ == "__main__":
    main()
