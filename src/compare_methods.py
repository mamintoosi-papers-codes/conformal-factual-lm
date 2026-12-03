"""Compare a new sub-claim scoring idea against the paper's baseline.

This script reuses the cached annotations and scores in
``out/<dataset>_subclaims_with_scores.jsonl`` and evaluates every method with
exactly the same leave-one-out conformal protocol as the paper figures:

    for each alpha:
        for each held-out entry i:
            fit threshold on the other n-1 entries
            accept sub-claims with score + noise >= threshold
            record (all accepted sub-claims correct, fraction removed)
        average over entries

It reports coverage, average percent removed, standard error and the
difference from the baseline method, plus a ranking-quality AUC computed
against the human annotations.

Usage
-----
Compare methods already stored in the scores file::

    python -m src.compare_methods --dataset MATH

Add a new idea whose scores you computed yourself. The file can be any of:

* a flat list with one score per sub-claim, in file order (total = sum of
  claims across all entries),
* a list of lists, one list per entry, parallel to the entries,
* ``{"data": [...]}`` wrapping either of the above,
* a dict mapping entry index to a list of per-claim scores.

::

    python -m src.compare_methods --dataset MATH \
        --extra-scores out/my_idea_scores.json --extra-name my-idea

The extra scores are injected in memory only; the cached file is not
modified. ``--out`` writes the markdown report to a file.
"""

import argparse
import json
import os
import sys

import numpy as np

from src.calibrate_thresh import (
    CORRECT_ANNOTATIONS,
    compute_threshold,
    get_legend_name,
    get_title_name,
    load_calibration,
)


def parse_alphas(value):
    alphas = []
    for part in value.split(","):
        part = part.strip()
        if part:
            alphas.append(float(part))
    if not alphas:
        raise argparse.ArgumentTypeError("at least one alpha is required")
    for alpha in alphas:
        if not 0 < alpha < 1:
            raise argparse.ArgumentTypeError("alphas must be in (0, 1)")
    return alphas


def default_a(dataset):
    return 0.96 if dataset.lower() == "factscore" else 1


def load_extra_scores(path, data, method_name):
    """Adds ``<method_name>-score`` to every claim, in memory."""
    with open(path, "r") as fopen:
        obj = json.load(fopen)
    if isinstance(obj, dict) and "data" in obj:
        obj = obj["data"]

    entries = data
    total_claims = sum(len(entry["claims"]) for entry in entries)

    # Flat list: one score per sub-claim across all entries, in file order.
    if isinstance(obj, list) and len(obj) == total_claims and all(
        isinstance(value, (int, float)) for value in obj
    ):
        rows = []
        cursor = 0
        for entry in entries:
            width = len(entry["claims"])
            rows.append(obj[cursor : cursor + width])
            cursor += width
    elif isinstance(obj, dict):
        rows = []
        for i in range(len(entries)):
            if str(i) in obj:
                rows.append(obj[str(i)])
            elif i in obj:
                rows.append(obj[i])
            else:
                raise ValueError(f"missing entry {i} in {path}")
    elif isinstance(obj, list):
        rows = obj
    else:
        raise ValueError(
            f"{path} must be a flat list, a list of lists, or a dict of lists"
        )

    if len(rows) != len(entries):
        raise ValueError(
            f"{path} has {len(rows)} entries but the dataset has {len(entries)}"
        )

    for i, (entry, row) in enumerate(zip(entries, rows)):
        if len(row) != len(entry["claims"]):
            raise ValueError(
                f"entry {i}: {len(row)} scores for {len(entry['claims'])} claims"
            )
        for claim, score in zip(entry["claims"], row):
            claim[method_name + "-score"] = float(score)


def check_method(data, method):
    missing = [
        i
        for i, entry in enumerate(data)
        if any(method + "-score" not in claim for claim in entry["claims"])
    ]
    if missing:
        raise ValueError(
            f"method '{method}' is missing scores for {len(missing)} entries "
            f"(first: {missing[0]})"
        )
    if data and data[0].get("claims") and "noise" not in data[0]["claims"][0]:
        raise ValueError("the scores file has no 'noise' field")


def evaluate(data, method, alphas, a):
    """Returns per-alpha coverage and fraction removed, matching the plots."""
    rows = []
    for alpha in alphas:
        correct = []
        removed = []
        for i in range(len(data)):
            calibration_data = data[:i] + data[i + 1 :]
            test_data = data[i]
            threshold = compute_threshold(alpha, calibration_data, a, method)
            accepted = [
                claim
                for claim in test_data["claims"]
                if claim[method + "-score"] + claim["noise"] >= threshold
            ]
            removed.append(1 - len(accepted) / len(test_data["claims"]))
            entailed = (
                np.mean(
                    [
                        claim["annotation"] in CORRECT_ANNOTATIONS
                        for claim in accepted
                    ]
                )
                if accepted
                else 1
            )
            correct.append(entailed >= a)
        rows.append(
            {
                "alpha": alpha,
                "coverage": float(np.mean(correct)),
                "removed": float(np.mean(removed)),
                "se": float(
                    np.std(removed) * 1.96 / np.sqrt(len(removed))
                ),
            }
        )
    return rows


def ranking_auc(data, method):
    positives = [
        claim[method + "-score"]
        for entry in data
        for claim in entry["claims"]
        if claim["annotation"] in CORRECT_ANNOTATIONS
    ]
    negatives = [
        claim[method + "-score"]
        for entry in data
        for claim in entry["claims"]
        if claim["annotation"] not in CORRECT_ANNOTATIONS
    ]
    if not positives or not negatives:
        return float("nan")
    wins = sum(
        (p > n) + 0.5 * (p == n) for p in positives for n in negatives
    )
    return wins / (len(positives) * len(negatives))


def format_report(dataset, a, model, baseline, results, aucs, extra_note=None):
    lines = []
    lines.append(f"# Comparison: {get_title_name(dataset)} (a={a})")
    lines.append("")
    lines.append(f"- model: `{model}`")
    lines.append(f"- baseline: `{get_legend_name(baseline)}`")
    lines.append(
        "- protocol: leave-one-out conformal, same annotations and noise as the "
        "paper figures"
    )
    if extra_note:
        lines.append(f"- {extra_note}")
    lines.append("")

    # Summary table.
    lines.append("## Summary")
    lines.append("")
    lines.append(
        "| method | AUC | mean coverage | mean removed | mean Δremoved | Pareto wins |"
    )
    lines.append("|---|---|---|---|---|---|")
    base_rows = results[baseline]
    for method, rows in results.items():
        auc = aucs[method]
        mean_cov = np.mean([row["coverage"] for row in rows])
        mean_rem = np.mean([row["removed"] for row in rows])
        if method == baseline:
            delta = "—"
            wins = "—"
        else:
            delta = np.mean(
                [row["removed"] - base["removed"] for row, base in zip(rows, base_rows)]
            )
            wins = sum(
                1
                for row, base in zip(rows, base_rows)
                if row["coverage"] >= base["coverage"]
                and row["removed"] <= base["removed"]
                and (
                    row["coverage"] > base["coverage"]
                    or row["removed"] < base["removed"]
                )
            )
            delta = f"{delta:+.3f}"
            wins = f"{wins}/{len(rows)}"
        lines.append(
            f"| {get_legend_name(method)} | {auc:.3f} | {mean_cov:.3f} | "
            f"{mean_rem:.3f} | {delta} | {wins} |"
        )
    lines.append("")
    lines.append(
        "Pareto wins: at the same alpha, coverage is no lower and fewer "
        "sub-claims are removed than the baseline."
    )
    lines.append("")

    # Per-alpha table.
    lines.append("## Per-alpha results")
    lines.append("")
    lines.append(
        "| method | alpha | coverage | removed | ±1.96 SE | Δremoved vs baseline |"
    )
    lines.append("|---|---|---|---|---|---|")
    for method, rows in results.items():
        for row, base in zip(rows, base_rows):
            delta = (
                "—"
                if method == baseline
                else f"{row['removed'] - base['removed']:+.3f}"
            )
            lines.append(
                f"| {get_legend_name(method)} | {row['alpha']:.2f} | "
                f"{row['coverage']:.3f} | {row['removed']:.3f} | "
                f"{row['se']:.3f} | {delta} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare sub-claim scoring methods with the paper's LOO protocol."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="dataset prefix used in out/<prefix>_subclaims_with_scores.jsonl",
    )
    parser.add_argument(
        "--scores-file",
        default=None,
        help="default: out/<dataset>_subclaims_with_scores.jsonl",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="score fields to compare (e.g. frequency+gpt gpt optimal)",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="default: frequency+gpt when present, else frequency",
    )
    parser.add_argument(
        "--extra-scores",
        default=None,
        help="JSON file with scores for a new method",
    )
    parser.add_argument(
        "--extra-name",
        default="custom",
        help="score field name for --extra-scores (default: custom)",
    )
    parser.add_argument(
        "--a",
        type=float,
        default=None,
        help="required correct fraction (default: 0.96 for factscore, else 1)",
    )
    parser.add_argument(
        "--alphas",
        type=parse_alphas,
        default=parse_alphas("0.05,0.10,0.15,0.20,0.25"),
        help="comma-separated target alphas (default: 0.05,...,0.25)",
    )
    parser.add_argument("--out", default=None, help="write the report to this path")
    args = parser.parse_args(argv)

    dataset = args.dataset
    a = args.a if args.a is not None else default_a(dataset)
    scores_path = (
        args.scores_file
        or f"out/{dataset}_subclaims_with_scores.jsonl"
    )
    if not os.path.exists(scores_path):
        parser.error(f"scores file not found: {scores_path}")

    data = load_calibration(scores_path)
    model = os.environ.get("LOCAL_MODEL", "gemma3:27b")

    available = set()
    for entry in data:
        for claim in entry["claims"]:
            available.update(
                key[: -len("-score")]
                for key in claim
                if key.endswith("-score")
            )

    baseline = args.baseline
    if baseline is None:
        baseline = "frequency+gpt" if "frequency+gpt" in available else "frequency"
    if baseline not in available:
        parser.error(
            f"baseline '{baseline}' not found; available: {sorted(available)}"
        )

    extra_note = None
    if args.extra_scores:
        extra_name = args.extra_name
        if extra_name.endswith("-score"):
            extra_name = extra_name[: -len("-score")]
        load_extra_scores(args.extra_scores, data, extra_name)
        available.add(extra_name)
        extra_note = (
            f"new method `{get_legend_name(extra_name)}` loaded from "
            f"`{args.extra_scores}`"
        )

    methods = args.methods or [
        baseline,
        *[m for m in ("gpt", "optimal") if m in available],
    ]
    # Keep order stable and put the baseline first.
    methods = [baseline] + [m for m in methods if m != baseline]
    if extra_note and extra_name not in methods:
        methods.append(extra_name)

    results = {}
    aucs = {}
    for method in methods:
        check_method(data, method)
        aucs[method] = ranking_auc(data, method)
        results[method] = evaluate(data, method, args.alphas, a)

    report = format_report(dataset, a, model, baseline, results, aucs, extra_note)
    print(report)
    if args.out:
        with open(args.out, "w") as fopen:
            fopen.write(report + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
