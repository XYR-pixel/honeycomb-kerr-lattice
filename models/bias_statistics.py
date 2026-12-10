"""Sample and paired statistics for the NARMA-10 bias protocol."""
import math

import numpy as np
from scipy import stats


def describe(values):
    data = np.asarray(values, dtype=float)
    return {"mean": float(data.mean()), "sample_SD": float(data.std(ddof=1))}


def paired(new, ref):
    d = np.array(new) - np.array(ref)
    values = describe(d)
    margin = float(stats.t.ppf(.975, len(d) - 1)) * values["sample_SD"] / math.sqrt(len(d))
    t = stats.ttest_rel(new, ref, alternative="two-sided")
    w = stats.wilcoxon(d, alternative="two-sided", method="auto")
    return {
        "delta_NL_minus_reference_in_seed_order": d.tolist(),
        "mean_delta": values["mean"], "sample_SD_delta": values["sample_SD"],
        "mean_delta_95pct_t_CI": [values["mean"] - margin, values["mean"] + margin],
        "paired_t": {"statistic": float(t.statistic), "df": len(d) - 1, "p": float(t.pvalue)},
        "wilcoxon_signed_rank": {"statistic": float(w.statistic), "p": float(w.pvalue), "method": "scipy auto"},
        "wins": int(sum(d < 0)), "losses": int(sum(d > 0)), "ties": int(sum(d == 0)),
    }
