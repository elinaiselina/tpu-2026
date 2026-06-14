"""Aggregate JSON eval results into a comparison table.

Reads one or more JSON files produced by evaluate.py and prints a markdown
table.  Each JSON file is one (model, preset, seed) combination.

For greedy runs (deterministic), uncertainty is shown as a 95% bootstrap CI
over the per-example correct/incorrect outcomes.

For stochastic runs with multiple seeds, the table shows mean ± std over seeds
(and the CI from the first seed as a secondary measure).

Usage:
    python make_table.py outputs/results/*.json
    python make_table.py outputs/results/base_greedy_seed0_*.json outputs/results/v5_*.json
"""
import json
import math
import random
import sys
from collections import defaultdict


_LABEL_ORDER = ["base", "v5_step2000", "v5_step3364", "v5_steplast"]


def _bootstrap_ci(bits, n_boot=5000, alpha=0.05, rng_seed=42):
    random.seed(rng_seed)
    n = len(bits)
    means = sorted(
        sum(random.choices(bits, k=n)) / n
        for _ in range(n_boot)
    )
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return lo * 100, hi * 100


def _label_sort_key(label):
    try:
        return _LABEL_ORDER.index(label)
    except ValueError:
        return len(_LABEL_ORDER)


def main():
    paths = sys.argv[1:]
    if not paths:
        print("Usage: python make_table.py <results/*.json>")
        sys.exit(1)

    records = []
    for p in sorted(paths):
        with open(p) as fh:
            records.append(json.load(fh))

    # Group by (label, preset).
    groups = defaultdict(list)
    for r in records:
        groups[(r["label"], r["preset"])].append(r)

    col_w = [30, 10, 16, 14, 13, 12, 7]
    headers = ["Model", "Preset", "acc (%)", "95% CI", "partial (%)", "format (%)", "seeds"]

    def row(*cells):
        return "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, col_w)) + " |"

    sep = "|-" + "-|-".join("-" * w for w in col_w) + "-|"

    print(row(*headers))
    print(sep)

    sorted_keys = sorted(groups.keys(), key=lambda k: (_label_sort_key(k[0]), k[1]))

    for (label, preset) in sorted_keys:
        recs_group = groups[(label, preset)]
        accs  = [r["acc"]        for r in recs_group]
        paccs = [r["partial_acc"] for r in recs_group]
        faccs = [r["format_acc"] for r in recs_group]

        bits = [1 if e["correct"] else 0 for e in recs_group[0]["per_example"]]
        lo, hi = _bootstrap_ci(bits)
        ci_str = f"[{lo:.1f}, {hi:.1f}]"

        if len(recs_group) == 1:
            acc_str  = f"{accs[0]:.2f}"
            pacc_str = f"{paccs[0]:.2f}"
            facc_str = f"{faccs[0]:.2f}"
        else:
            mean_acc  = sum(accs)  / len(accs)
            mean_pacc = sum(paccs) / len(paccs)
            mean_facc = sum(faccs) / len(faccs)
            var_acc = sum((a - mean_acc) ** 2 for a in accs) / len(accs)
            std_acc = math.sqrt(var_acc)
            acc_str  = f"{mean_acc:.2f} ± {std_acc:.2f}"
            pacc_str = f"{mean_pacc:.2f}"
            facc_str = f"{mean_facc:.2f}"

        print(row(label, preset, acc_str, ci_str, pacc_str, facc_str, len(recs_group)))


if __name__ == "__main__":
    main()
