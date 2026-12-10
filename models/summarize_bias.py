"""Recompute five-candidate selection and paired tests from the saved seed records."""
import json
from pathlib import Path

from runtime import limit_native_threads

limit_native_threads()

import numpy as np

from bias_statistics import describe, paired

ROOT = Path(__file__).resolve().parents[1]


def check_seed_order(actual, expected):
    if actual != expected:
        raise ValueError(f"Expected seed order {expected}, got {actual}")


def main():
    data = json.loads((ROOT / "data/reference/bias_results.json").read_text(encoding="utf-8"))
    candidates = list(data["bias_voltages_V"])
    selection_seeds = data["selection_seeds"]
    test_seeds = data["test_seeds"]
    if set(selection_seeds) & set(test_seeds):
        raise ValueError("Selection and test seeds overlap")

    summary = {"selection_seeds": selection_seeds, "test_seeds": test_seeds, "platforms": {}}
    fir30 = np.asarray(data["FIR30"]["results_in_seed_order"])
    summary["FIR30"] = describe(fir30)
    print(f'FIR30 test NMSE: {summary["FIR30"]["mean"]:.8f} +/- {summary["FIR30"]["sample_SD"]:.8f}')

    for platform, saved_selection in data["selection"].items():
        scores = {}
        for candidate in candidates:
            saved = saved_selection["candidates"][candidate]
            values = saved["IQ_NMSE_in_seed_order"]
            if len(values) != len(selection_seeds):
                raise ValueError(f"Missing selection scores for {platform}, {candidate}")
            score = scores[candidate] = describe(values)
            np.testing.assert_allclose([score["mean"], score["sample_SD"]],
                                       [saved["mean"], saved["sample_SD"]], rtol=0, atol=1e-12)
            print(f'{platform} selection {candidate}: {score["mean"]:.8f} +/- {score["sample_SD"]:.8f}')

        selected = min(candidates, key=lambda candidate: scores[candidate]["mean"])
        saved_test = data["test"][platform]
        if selected != saved_selection["selected_bias"] or selected != saved_test["bias"]:
            raise ValueError(f"{platform} selected {selected}, but the reference records disagree")
        print(f"{platform} selected {selected}")

        tested = {}
        for readout, saved in saved_test["readouts"].items():
            rows = saved["per_seed"]
            check_seed_order([row["seed"] for row in rows], test_seeds)
            nonlinear = [row["NL"] for row in rows]
            linear = [row["matched_linear"] for row in rows]
            np.testing.assert_allclose([row["FIR30"] for row in rows], fir30, rtol=0, atol=1e-12)
            result = tested[readout] = {
                "NL": describe(nonlinear), "matched_linear": describe(linear),
                "vs_matched_linear": paired(nonlinear, linear), "vs_FIR30": paired(nonlinear, fir30),
            }
            for name in ("NL", "matched_linear"):
                np.testing.assert_allclose(list(result[name].values()), list(saved[name].values()),
                                           rtol=0, atol=1e-12)
            print(f'{platform} {readout} test NMSE: NL={result["NL"]["mean"]:.8f}, '
                  f'linear={result["matched_linear"]["mean"]:.8f}')
            for name in ("vs_matched_linear", "vs_FIR30"):
                comparison = result[name]
                counts = [comparison[key] for key in ("wins", "losses", "ties")]
                expected = [saved[name][key] for key in ("wins", "losses", "ties")]
                if counts != expected:
                    raise ValueError(f"Paired W/L/T disagreement for {platform} {readout} {name}")
                np.testing.assert_allclose(comparison["mean_delta"], saved[name]["mean_delta"],
                                           rtol=0, atol=1e-12)
                print(f'  {name}: delta={comparison["mean_delta"]:+.8f}, W/L/T={counts}')
        summary["platforms"][platform] = {
            "selected_bias": selected, "candidates": scores, "tests": tested,
        }

    out = ROOT / "build/summary/bias_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved build/summary/bias_summary.json")


if __name__ == "__main__":
    main()
