"""PQC cohort summary: apply the pre-registered decision rules (Archive/PQC/PREREGISTRATION.md) to the per-exam JSONs.

Writes OUT/pqc_summary.json (per exam: verdict + reasons + key numbers) and prints a text report.
Verdicts: aside (not used), training_only, test_eligible. Exams 001-077 never seen in an archive are 'missing'.
"""
import os, json, glob
import numpy as np

OUT = r"E:\data\python\diffusion\prostate"
VALID_MIN = {"b1000x": 0.95, "b50x": 0.98}
ALL = [f"{i:03d}" for i in range(1, 78)]


def main():
    res = {}
    for p in glob.glob(os.path.join(OUT, "qc", "AXDIFF_*.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        res[r["exam"]] = r
    snr_med = {e: float(np.median([r["qc"][f"b1000{d}"]["snr"] for d in "xyz"]))
               for e, r in res.items() if "error" not in r}
    cohort = float(np.median(list(snr_med.values()))) if snr_med else float("nan")
    rows = {}
    for e in ALL:
        r = res.get(e)
        if r is None:
            rows[e] = {"verdict": "aside", "reasons": ["missing (not in the truncated archive)"]}; continue
        if "error" in r:
            rows[e] = {"verdict": "aside", "reasons": [f"incomplete/unreadable file: {r['error'][:120]}"]}; continue
        reasons = [f"validation corr {k} {r['validation'][k]['corr']:.3f} < {v}" for k, v in VALID_MIN.items()
                   if r["validation"][k]["corr"] < v]
        if snr_med[e] < 0.5 * cohort:
            reasons.append(f"b1000 SNR {snr_med[e]:.2f} < 0.5 x cohort median {cohort:.2f}")
        flagged = [d for d in "xyz" if r["qc"][f"b1000{d}"]["flagged"]]
        row = {"snr_b1000_median": round(snr_med[e], 3), "flagged_directions": flagged,
               "gate_p": {d: round(r["qc"][f"b1000{d}"]["gate_p"], 4) for d in "xyz"},
               "estimator_p": {d: round(r["qc"][f"b1000{d}"]["estimator"]["p_min_bonf"], 4) for d in "xyz"},
               "excess": {d: round(r["qc"][f"b1000{d}"]["excess_body_over_outside"], 3) for d in "xyz"},
               "colour": {d: round(r["qc"][f"b1000{d}"]["colour_fine_over_coarse"], 3) for d in "xyz"},
               "validation": {k: round(r["validation"][k]["corr"], 4) for k in VALID_MIN}}
        if reasons:
            row.update(verdict="aside", reasons=reasons)
        elif flagged:
            row.update(verdict="training_only", reasons=[f"b1000{d} flagged (gate p {row['gate_p'][d]}, "
                                                         f"estimator p {row['estimator_p'][d]})" for d in flagged])
        else:
            row.update(verdict="test_eligible", reasons=[])
        rows[e] = row
    counts = {v: sum(r["verdict"] == v for r in rows.values()) for v in ("test_eligible", "training_only", "aside")}
    summary = {"cohort_median_snr_b1000": cohort, "counts": counts, "exams": rows,
               "stop_rule_triggered": counts["test_eligible"] < 20}
    with open(os.path.join(OUT, "pqc_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"cohort median b1000 SNR/average {cohort:.2f}; counts {counts}; stop rule "
          f"{'TRIGGERED (< 20 test-eligible)' if summary['stop_rule_triggered'] else 'not triggered'}")
    for e, r in rows.items():
        print(e, r["verdict"], "; ".join(r["reasons"]))


if __name__ == "__main__":
    main()
