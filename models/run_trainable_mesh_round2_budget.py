"""Search-budget sensitivity of the full versus tree coverage gap (round two).

Reruns the round-two training and held-out protocol unchanged except for a larger
search budget: the shared phase pool, proxy evaluations per restart, clean
time-domain screens and noisy finalists are enlarged. The first 64 pool
candidates are identical to the base run, so the enlarged pool is a superset.
Seeds, noise realizations, thresholds and qualification rule are unchanged.
Write to a fresh output directory; existing per-function files are checkpoints.
"""
import argparse
from pathlib import Path

import run_trainable_mesh_round2 as r2

# Two-input functions run in full; three-input runs parity and every function
# on which the base-budget full and tree meshes disagreed.
THREE_IDS = (150, 53, 235, 2, 17, 77, 88, 111, 112, 124, 250)


def summarize(out, base):
    """Pair base- and enlarged-budget qualification and pool convergence counts."""
    import json
    import numpy as np
    report = {"qualified": {}, "pool_all_codeword_zero_start_converged": {}}
    for bits in (2, 3):
        ids = list(range(16)) if bits == 2 else list(THREE_IDS)
        for family in ("full", "tree"):
            key = f"{bits}/{family}"
            row = {}
            for tag, folder in (("base", base), ("enlarged", out)):
                hits = []
                for i in ids:
                    path = folder/f"test_{bits}_{family}_{i:03d}.json"
                    if path.exists() and json.loads(path.read_text(encoding="utf-8"))["qualifies"]:
                        hits.append(i)
                row[tag] = {"n": len(hits), "of": len(ids), "ids": hits}
                with np.load(folder/f"pool_{bits}_{family}.npz") as data:
                    report["pool_all_codeword_zero_start_converged"].setdefault(key, {})[tag] = {
                        "converged": int(np.sum(data["dynamic"])),
                        "candidates": int(np.sum(data["dynamic"])) + int(data["failures"])
                        + int(len(data["dynamic"]) - np.sum(data["dynamic"]))}
            report["qualified"][key] = row
            print(key, {tag: f"{v['n']}/{v['of']} {v['ids']}" for tag, v in row.items()},
                  report["pool_all_codeword_zero_start_converged"][key], flush=True)
    r2.json_write(out/"budget_comparison.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--summarize-against", type=Path,
                        help="base round-two directory; only writes budget_comparison.json")
    parser.add_argument("--pool", type=int, default=256)
    parser.add_argument("--evals", type=int, default=126)
    parser.add_argument("--shortlist", type=int, default=28)
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--bits", type=int, choices=(2, 3), action="append")
    parser.add_argument("--families", nargs="+", default=["full", "tree"])
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    if args.summarize_against:
        summarize(args.out, args.summarize_against)
        return 0
    r2.POOL_COUNT, r2.EVALS = args.pool, args.evals
    r2.CLEAN_SHORTLIST, r2.FINALISTS = args.shortlist, args.finalists
    args.out.mkdir(parents=True, exist_ok=True)
    r2.function_manifest(args.out)
    r2.json_write(args.out/"budget_protocol.json", {
        "pool_candidates": r2.POOL_COUNT, "maximum_proxy_evals_per_restart": r2.EVALS,
        "restarts": 3, "additional_clean_time_domain_screen_limit": r2.CLEAN_SHORTLIST,
        "time_domain_finalists": r2.FINALISTS, "families": args.families,
        "three_input_ids": list(THREE_IDS), "base_protocol": "round-2/coverage_protocol.json",
    })
    try:
        for bits in args.bits or (2, 3):
            ids = range(16) if bits == 2 else THREE_IDS
            r2.run_pairs(args.out, bits, tuple(args.families), ids, args.deadline_epoch)
    except TimeoutError as error:
        print(str(error), flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
