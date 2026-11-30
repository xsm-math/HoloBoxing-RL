"""Audit v2 candidate matches against the frozen v1 same-identity baseline."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/defense_patch"))

from defense_patch.audit import analyze_match

BASELINE = ROOT / "outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/matches/BvsB"
MODEL4_SHA = "1c2756e3f2292f1d653d163028b4f98db4c001dcb2900f3b03c5c71042108780"


def load_pair(directory: Path, candidate_sha: str):
    out = {}
    for color in ("red", "blue"):
        path = directory / f"after-{color}" / "match.json"
        if path.exists():
            out[color] = analyze_match(path, candidate_sha, color)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = args.run.resolve()
    baseline = load_pair(BASELINE, MODEL4_SHA)
    report = {"run": str(run), "baseline": {"path": str(BASELINE), "colors": baseline}, "candidates": {}, "verdicts": {}}
    for variant in ("G2", "S2"):
        directory = run / "matches" / f"{variant}vsB"
        eval_path = directory / "evaluation.json"
        if not eval_path.exists():
            report["candidates"][variant] = {"status": "NOT_RUN"}
            continue
        evaluation = json.loads(eval_path.read_text(encoding="utf-8-sig"))
        candidate_sha = evaluation["candidate_sha256"]
        colors = load_pair(directory, candidate_sha)
        report["candidates"][variant] = {"status": "COMPLETE" if len(colors) == 2 else "PARTIAL",
                                         "candidate_sha256": candidate_sha, "colors": colors}
        rows = []
        for color in ("red", "blue"):
            b = baseline.get(color)
            c = colors.get(color)
            if not b or not c:
                rows.append({"color": color, "missing": True})
                continue
            criteria = {
                "own_hits_not_decrease": c["candidate_hits"]["n"] >= b["candidate_hits"]["n"],
                "conceded_not_increase": c["score_opponent"] <= b["score_opponent"],
                "base_win_not_turned_loss": (not (b["score_candidate"] > b["score_opponent"])) or (c["score_candidate"] > c["score_opponent"]),
                "no_extra_falls": c["fall_count"][0 if color == "red" else 1] <= b["fall_count"][0 if color == "red" else 1],
                "no_extra_ko": c["ko_count"][0 if color == "red" else 1] <= b["ko_count"][0 if color == "red" else 1],
                "no_output_repairs": sum(c["competitor_sanitization_total"]) == 0,
            }
            rows.append({"color": color, "baseline": {"score": [b["score_candidate"], b["score_opponent"]],
                                                      "hits": [b["candidate_hits"]["n"], b["opponent_hits"]["n"]]},
                         "candidate": {"score": [c["score_candidate"], c["score_opponent"]],
                                       "hits": [c["candidate_hits"]["n"], c["opponent_hits"]["n"]]},
                         "criteria": criteria, "candidate_segments": c["candidate_hits"]["segments"],
                         "opponent_segments": c["opponent_hits"]["segments"],
                         "candidate_max_gap": c["candidate_hits"]["max_gap"]})
        if len(rows) != 2 or any("missing" in row for row in rows):
            report["verdicts"][variant] = {"status": "INCOMPLETE", "rows": rows}
            continue
        retention = all(all(v for v in row["criteria"].values()) for row in rows)
        wins = all(row["candidate"]["score"][0] > row["candidate"]["score"][1] for row in rows)
        base_conceded = [row["baseline"]["score"][1] for row in rows]
        cand_conceded = [row["candidate"]["score"][1] for row in rows]
        improvement = any(c < b for c, b in zip(cand_conceded, base_conceded))
        other_not_increased = all(c <= b for c, b in zip(cand_conceded, base_conceded))
        zero_preserved = all(not (b == 0 and c > 0) for b, c in zip(base_conceded, cand_conceded))
        report["verdicts"][variant] = {
            "status": "PASS" if (retention and wins and improvement and other_not_increased and zero_preserved) else "FAIL",
            "retention_pass": retention, "wins_both_colors": wins,
            "defense_improvement": improvement, "other_side_not_increased": other_not_increased,
            "zero_conceded_preserved": zero_preserved, "rows": rows,
        }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdicts": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in report["verdicts"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
