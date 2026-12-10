"""Audit frozen fits and export the coverage table with explicit denominators."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from runtime import limit_native_threads

limit_native_threads()
import numpy as np


BASE = ("full", "tree", "linear_full", "linear_tree", "fixed_random")
ABLATION = ("spm_only", "xpm_only")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_sample(path, labels, threshold, partition):
    with np.load(path) as data:
        power = np.sum(abs(data["source"])**2, axis=1)
        assert np.max(abs(power - .01)) < 2e-17
        converged = data["converged"]
        readout = (data["field"] + data["iq_noise"]).real
        correct = ((readout >= threshold) == labels[data["pattern"]]) & converged
        assert correct.sum() == partition["correct"]
        assert np.sum(~converged) == partition["unresolved"]
        assert len(converged) == partition["n"]
        return bool(data["clean_converged"].all())


def analyze(base, verify=True):
    manifest = read(base/"function_manifest.json")
    tables = {}
    flat = []
    for bits in (2, 3):
        name = str(bits)
        for family in (*BASE, *ABLATION):
            truth = manifest[name]
            if bits == 3 and family in ABLATION:
                truth = truth[:1]
            rows = []
            aggregate = {method: {"n": 0, "decision_diff": 0, "decision_diff_away_1sigma": 0,
                                  "abs_delta_Re_gt_1sigma": 0, "max_abs_delta_Re_sqrt_W": None}
                         for method in ("cold", "near_tcmt")}
            aggregate_qualified = json.loads(json.dumps(aggregate))
            tmm_cross_root_checked = tmm_cross_root_distinct = 0
            for function in truth:
                index = function["id"]
                result = base/f"test_{bits}_{family}_{index:03d}.json"
                fit = base/f"fit_{bits}_{family}_{index:03d}.json"
                row = {"bits": bits, "family": family, "id": index,
                       "truth": "".join(map(str, function["labels"])),
                       "linearly_separable": function["linearly_separable"],
                       "fitted": fit.exists(), "tested": result.exists(), "qualified": False,
                       "test_n": None, "test_correct": None, "test_unresolved": None,
                       "train_n": None, "train_unresolved": None,
                       "nominal_codes_all_converged": None,
                       "worst_code_accuracy": None, "worst_code_p05_margin_sqrt_W": None}
                trained = read(fit) if fit.exists() else {}
                if "threshold_sqrt_W" in trained:
                    train = trained["training"]
                    row.update({"train_n": train["n"], "train_unresolved": train["unresolved"],
                                "nominal_codes_all_converged": all(trained["clean_time_domain_converged"])})
                if result.exists():
                    test = read(result)
                    assert test["fit_sha256"] == hashlib.sha256(fit.read_bytes()).hexdigest()
                    row["qualified"] = test["qualifies"]
                    if test.get("evaluated"):
                        held = test["heldout"]
                        if verify:
                            labels = np.array(trained["label"])
                            threshold = trained["threshold_sqrt_W"]
                            clean_train = audit_sample(fit.with_suffix(".npz"), labels, threshold, train)
                            clean_test = audit_sample(result.with_suffix(".npz"), labels, threshold, held)
                            row["nominal_codes_all_converged"] = clean_train and clean_test
                            assert test["qualifies"] == (held["accuracy"] >= .95 and held["unresolved"] == 0
                                                         and train["unresolved"] == 0 and clean_train and clean_test)
                        margins = [code["p05_margin_sqrt_W"] for code in held["per_pattern"]]
                        values = [code["correct"]/code["n"] for code in held["per_pattern"]]
                        row.update({"test_n": held["n"], "test_correct": held["correct"],
                                    "test_unresolved": held["unresolved"],
                                    "worst_code_accuracy": min(values),
                                    "worst_code_p05_margin_sqrt_W": min(margins) if None not in margins else None})
                        for code in test["tmm_clean"]:
                            if code.get("TMM_cross_initialization_relative_power_difference") is not None:
                                tmm_cross_root_checked += 1
                                tmm_cross_root_distinct += code["TMM_cross_initialization_relative_power_difference"] > .02
                            for method in aggregate:
                                mode = code.get(method)
                                if mode is None:
                                    continue
                                for group in [aggregate, aggregate_qualified] if row["qualified"] else [aggregate]:
                                    entry = group[method]
                                    entry["n"] += 1
                                    entry["decision_diff"] += mode["decision_diff"]
                                    entry["decision_diff_away_1sigma"] += mode["decision_diff_away_from_threshold_1_sigma"]
                                    entry["abs_delta_Re_gt_1sigma"] += mode["absolute_readout_difference_gt_1_sigma"]
                                    entry["max_abs_delta_Re_sqrt_W"] = max(entry["max_abs_delta_Re_sqrt_W"] or 0.,
                                                                           abs(mode["delta_Re_sqrt_W"]))
                rows.append(row)
                flat.append(row)
            eligible = [row for row in rows if row["qualified"]]
            tables[f"{bits}/{family}"] = {
                "planned": len(rows), "fit_files": sum(row["fitted"] for row in rows),
                "test_files": sum(row["tested"] for row in rows),
                "complete_holdout": sum(row["test_n"] is not None for row in rows),
                "resolved_all_splits": sum(row["test_unresolved"] == 0 and row["train_unresolved"] == 0
                                           and row["nominal_codes_all_converged"]
                                           for row in rows),
                "qualified": len(eligible), "qualified_ids": [row["id"] for row in eligible],
                "qualified_nonseparable_ids": [row["id"] for row in eligible if not row["linearly_separable"]],
                "tested_nonqualified_ids": [row["id"] for row in rows if row["test_n"] is not None and not row["qualified"]],
                "without_scored_holdout_ids": [row["id"] for row in rows if row["test_n"] is None],
                "with_unresolved_heldout_ids": [row["id"] for row in rows if (row["test_unresolved"] or 0) > 0],
                "without_full_trajectory_resolution_ids": [row["id"] for row in rows
                    if row["test_n"] is not None and not (
                        row["test_unresolved"] == 0 and row["train_unresolved"] == 0 and row["nominal_codes_all_converged"])],
                "at_least_95_percent_without_full_resolution_ids": [row["id"] for row in rows
                    if row["test_n"] is not None and row["test_correct"]/row["test_n"] >= .95 and not row["qualified"]],
                "worst_qualified_code_accuracy": min((row["worst_code_accuracy"] for row in eligible), default=None),
                "worst_qualified_code_p05_sqrt_W": min((row["worst_code_p05_margin_sqrt_W"] for row in eligible), default=None),
                "tmm_nominal_all": aggregate, "tmm_nominal_qualified": aggregate_qualified,
                "tmm_cold_vs_seeded_power_difference_gt_2pct": tmm_cross_root_distinct,
                "tmm_cold_vs_seeded_pairs": tmm_cross_root_checked,
            }
    sets = {}
    for bits in (2, 3):
        for a, b in (("full", "tree"), ("full", "linear_full"), ("tree", "linear_tree")):
            left = set(tables[f"{bits}/{a}"]["qualified_ids"])
            right = set(tables[f"{bits}/{b}"]["qualified_ids"])
            sets[f"{bits}/{a}_vs_{b}"] = {"shared": sorted(left & right), "left_only": sorted(left-right),
                                         "right_only": sorted(right-left)}
    return {"groups": tables, "paired_coverage": sets}, flat


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--out", required=True, type=Path)
    command.add_argument("--skip-sample-audit", action="store_true")
    args = command.parse_args()
    report, rows = analyze(args.out, not args.skip_sample_audit)
    (args.out/"coverage_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with (args.out/"coverage_by_function.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, row in report["groups"].items():
        print(f'{name}: {row["qualified"]}/{row["planned"]}, scored {row["complete_holdout"]}, '
              f'resolved {row["resolved_all_splits"]}, nonseparable {row["qualified_nonseparable_ids"]}')


if __name__ == "__main__":
    main()
