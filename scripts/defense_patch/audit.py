"""Audit the first 8-match defense-patch development batch.

All scores are candidate:opponent. The B-vs-B pair is the per-colour baseline;
I0 must reproduce it exactly; G1/D1 are compared condition by condition.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAIRS = {"BvsB": None, "I0vsB": "I0", "G1vsB": "G1", "D1vsB": "D1"}
SEGMENTS = ((0, 2), (2, 5), (5, 30), (30, 60))
DIST_BANDS = ((0.0, 0.5), (0.5, 0.65), (0.65, 0.75), (0.75, 1.0), (1.0, 99.0))


def quat_mat(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
        [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
        [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)],
    ])


def facing_deg(pos_self, quat_self, pos_other):
    fwd = quat_mat(quat_self)[:, 0]
    fwd[2] = 0
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    bearing = pos_other[:2] - pos_self[:2]
    bearing = bearing / (np.linalg.norm(bearing) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(fwd[:2] @ bearing, -1, 1))))


def analyze_match(path: Path, candidate_sha: str, color: str):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    frames = raw["frames"]
    summary = raw["summary"]
    metadata = raw.get("metadata", {})
    ids = [x.lower() for x in summary["model_id"]]
    if ids[0] == ids[1]:
        side = 0 if color == "red" else 1
    else:
        side = 0 if ids[0] == candidate_sha.lower() else 1
    other = 1 - side
    root = np.asarray([f["root_pos"] for f in frames], dtype=np.float64)
    quat = np.asarray([f["root_quat"] for f in frames], dtype=np.float64)
    events = [(i, e) for i, f in enumerate(frames) for e in f.get("events", []) if e.get("type") == "HIT"]
    our_hits = [(i, e) for i, e in events if e["actor"] == side]
    their_hits = [(i, e) for i, e in events if e["actor"] == other]
    contacts = [(i, c) for i, f in enumerate(frames) for c in f.get("contacts", [])]
    their_contacts = [(i, c) for i, c in contacts if c["actor"] == other]
    our_contacts = [(i, c) for i, c in contacts if c["actor"] == side]

    def hit_summary(seq):
        if not seq:
            return {"n": 0, "first": None, "max_gap": None, "head": 0, "torso": 0,
                    "impulse_med": None, "peak_med": None, "segments": [0, 0, 0, 0]}
        times = [e["round_elapsed_s"] for i, e in seq]
        impulses = [e["normal_impulse_ns"] for i, e in seq]
        peaks = [e["peak_force"] for i, e in seq]
        head = sum(1 for i, e in seq if e["body_part"] == "head")
        torso = sum(1 for i, e in seq if e["body_part"] == "torso")
        segments = [sum(1 for t in times if lo <= t < hi) for lo, hi in SEGMENTS]
        bounds = [0.0] + times + [60.0]
        gap = max(b - a for a, b in zip(bounds, bounds[1:]))
        return {"n": len(seq), "first": float(times[0]), "max_gap": float(gap),
                "head": head, "torso": torso,
                "impulse_med": float(np.median(impulses)), "peak_med": float(np.median(peaks)),
                "segments": segments}

    distances = np.linalg.norm(root[:, side, :2] - root[:, other, :2], axis=1)
    band_rows = []
    for lo, hi in DIST_BANDS:
        mask = (distances >= lo) & (distances < hi)
        band_rows.append({
            "band_m": [lo, hi],
            "dwell_s": float(mask.sum() / 50.0),
            "hits_for": int(sum(1 for i, e in our_hits if mask[i])),
            "hits_against": int(sum(1 for i, e in their_hits if mask[i])),
        })
    their_faces = [facing_deg(root[i, side], quat[i, side], root[i, other]) for i, e in their_hits]
    our_faces = [facing_deg(root[i, other], quat[i, other], root[i, side]) for i, e in our_hits]
    their_valid = sum(1 for i, c in their_contacts if c.get("valid"))
    our_valid = sum(1 for i, c in our_contacts if c.get("valid"))
    repairs = metadata.get("competitor_sanitization_total", [0, 0])
    return {
        "color": color,
        "candidate_side": "red" if side == 0 else "blue",
        "score_candidate": int(summary["final_score"][side]),
        "score_opponent": int(summary["final_score"][other]),
        "winner": int(summary["winner"]),
        "candidate_hits": hit_summary(our_hits),
        "opponent_hits": hit_summary(their_hits),
        "fall_count": [int(x) for x in summary.get("fall_count", [0, 0])],
        "ko_count": [int(x) for x in summary.get("ko_count", [0, 0])],
        "end_reason": summary.get("end_reason"),
        "facing_at_their_hits_med": float(np.median(their_faces)) if their_faces else None,
        "facing_at_our_hits_med": float(np.median(our_faces)) if our_faces else None,
        "their_contact_samples": len(their_contacts),
        "their_valid_contacts": their_valid,
        "our_contact_samples": len(our_contacts),
        "our_valid_contacts": our_valid,
        "distance_bands": band_rows,
        "competitor_sanitization_total": repairs,
        "metadata_sha": {
            "policy_sha256": metadata.get("policy_sha256"),
            "upper_policy_sha256": metadata.get("upper_policy_sha256"),
            "lower_controller_model_sha256": metadata.get("lower_controller_model_sha256"),
        },
        "cuda": {"lower": metadata.get("lower_cuda_verified"), "upper": metadata.get("upper_cuda_verified")},
    }


def match_identity(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        "model_id": raw["summary"]["model_id"],
        "score": raw["summary"]["final_score"],
        "hits": raw["summary"]["hit_count"],
        "root_pos": np.asarray([f["root_pos"] for f in raw["frames"]], dtype=np.float32),
        "dof_pos": np.asarray([f["dof_pos"] for f in raw["frames"]], dtype=np.float32),
    }


def compare_trajectory(a: Path, b: Path):
    left, right = match_identity(a), match_identity(b)
    return {
        "model_id_equal": left["model_id"] == right["model_id"],
        "score_equal": left["score"] == right["score"],
        "hits_equal": left["hits"] == right["hits"],
        "root_pos_equal": bool(np.array_equal(left["root_pos"], right["root_pos"])),
        "dof_pos_equal": bool(np.array_equal(left["dof_pos"], right["dof_pos"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = args.run.resolve()
    pairs = {}
    for pair in PAIRS:
        directory = run / "matches" / pair
        if not (directory / "evaluation.json").exists():
            pairs[pair] = {"status": "MISSING"}
            continue
        evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8-sig"))
        candidate_sha = evaluation["candidate_sha256"]
        colors = {}
        for color in ("red", "blue"):
            path = directory / f"after-{color}" / "match.json"
            if path.exists():
                colors[color] = analyze_match(path, candidate_sha, color)
        pairs[pair] = {"status": "COMPLETE" if len(colors) == 2 else "PARTIAL",
                       "candidate_sha256": candidate_sha,
                       "reference_sha256": evaluation.get("reference_sha256"),
                       "colors": colors}

    audit = {"run": str(run), "pairs": pairs, "comparisons": [], "verdicts": {}}
    baseline = pairs.get("BvsB", {})
    if baseline.get("status") == "COMPLETE":
        for variant in ("I0", "G1", "D1"):
            pair = pairs.get(f"{variant}vsB", {})
            if pair.get("status") != "COMPLETE":
                audit["comparisons"].append({"variant": variant, "status": "MISSING"})
                continue
            for color in ("red", "blue"):
                base = baseline["colors"][color]
                cand = pair["colors"][color]
                criteria = {
                    "own_hits_not_decrease": cand["candidate_hits"]["n"] >= base["candidate_hits"]["n"],
                    "conceded_not_increase": cand["score_opponent"] <= base["score_opponent"],
                    "base_win_retained": (not (base["score_candidate"] > base["score_opponent"])) or (cand["score_candidate"] > cand["score_opponent"]),
                    "no_extra_falls": cand["fall_count"][0 if color == "red" else 1] <= base["fall_count"][0 if color == "red" else 1],
                    "no_extra_ko": cand["ko_count"][0 if color == "red" else 1] <= base["ko_count"][0 if color == "red" else 1],
                    "no_output_repairs": sum(cand["competitor_sanitization_total"]) == 0,
                }
                if variant == "I0":
                    criteria["i0_trajectory_equal"] = compare_trajectory(
                        run / "matches/BvsB" / f"after-{color}" / "match.json",
                        run / "matches/I0vsB" / f"after-{color}" / "match.json",
                    )
                audit["comparisons"].append({
                    "variant": variant, "color": color,
                    "baseline": {"score": [base["score_candidate"], base["score_opponent"]],
                                 "hits": [base["candidate_hits"]["n"], base["opponent_hits"]["n"]]},
                    "candidate": {"score": [cand["score_candidate"], cand["score_opponent"]],
                                  "hits": [cand["candidate_hits"]["n"], cand["opponent_hits"]["n"]]},
                    "criteria": criteria,
                })
        # Verdicts per variant.
        for variant in ("I0", "G1", "D1"):
            rows = [x for x in audit["comparisons"] if x["variant"] == variant]
            if len(rows) != 2:
                audit["verdicts"][variant] = {"status": "INCOMPLETE"}
                continue
            if variant == "I0":
                same = all(
                    rows_color.get("criteria", {}).get("i0_trajectory_equal", {}).get("score_equal")
                    and rows_color.get("criteria", {}).get("i0_trajectory_equal", {}).get("root_pos_equal")
                    for rows_color in rows
                )
                audit["verdicts"][variant] = {"status": "PASS" if same else "FAIL",
                                              "identity": [r["criteria"]["i0_trajectory_equal"] for r in rows]}
                continue
            retention = all(all(v for k, v in r["criteria"].items()) for r in rows)
            wins = all(r["candidate"]["score"][0] > r["candidate"]["score"][1] for r in rows)
            base_conceded = [r["baseline"]["score"][1] for r in rows]
            cand_conceded = [r["candidate"]["score"][1] for r in rows]
            reduction = any(c < b for c, b in zip(cand_conceded, base_conceded))
            other_not_increased = all(c <= b for c, b in zip(cand_conceded, base_conceded))
            zero_preserved = all(not (b == 0 and c > 0) for b, c in zip(base_conceded, cand_conceded))
            audit["verdicts"][variant] = {
                "status": "PASS" if (retention and wins and reduction and other_not_increased and zero_preserved) else "FAIL",
                "retention_pass": retention,
                "wins_both_colors": wins,
                "actual_conceded_reduction": reduction,
                "other_side_not_increased": other_not_increased,
                "zero_conceded_preserved": zero_preserved,
            }
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "wrote", "verdicts": audit["verdicts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
