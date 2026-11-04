#!/usr/bin/env python3
"""Aggregate the results of ./evaluation over several seeds (mean +- sample std, n-1).

Example (after running ./evaluation with --seed 0, 1, 2 for each task):

    python Src/Evaluation/aggregate_seeds.py --model Qwen3_30B_A3B --tasks humaneval --seeds 0 1 2

Reads Src/Evaluation/results/ and reports, per task, the accuracy (pass@1 for humaneval / mbpp,
accuracy for gpqa / math500) and the cache hit rate, both in percent.
"""
import argparse
import csv
import glob
import json
import os
import statistics

OC_NAME = {
    "Qwen3_30B_A3B": "qwen3moe",
    "DeepSeek_v2_Lite_Chat": "deepseek",
    "OLMoE_1B_7B_0125_Instruct": "olmoe",
}
CODE_TASKS = ("humaneval", "mbpp")


def read_bigcode(results_dir, model, policy, task, seed):
    base = os.path.join(results_dir, f"{model}_{policy}_{task}_seed{seed}")
    with open(base + "_results.json") as f:
        res = json.load(f)
    key = task if task in res else next(k for k in res if k != "config")
    with open(base + "_simulation_stats.json") as f:
        stats = json.load(f)
    return res[key]["pass@1"] * 100.0, stats["cache_hit_rate"] * 100.0, stats.get("avg_topk")


def read_opencompass(results_dir, model, policy, task, seed):
    pattern = os.path.join(
        results_dir, "opencompass", f"simulation-{OC_NAME[model]}-*-{policy}*_{task}*_seed{seed}"
    )
    run_dirs = sorted(glob.glob(os.path.join(pattern, "*")))  # one timestamped dir per run; take the latest
    run_dirs = [d for d in run_dirs if glob.glob(os.path.join(d, "summary", "summary_*.csv"))]
    if not run_dirs:
        raise FileNotFoundError(pattern)
    run_dir = run_dirs[-1]
    with open(glob.glob(os.path.join(run_dir, "summary", "summary_*.csv"))[0]) as f:
        rows = list(csv.reader(f))
    score = float(rows[1][-1])
    with open(glob.glob(os.path.join(run_dir, "predictions", "*", "cache_stats.json"))[0]) as f:
        cache_stats = json.load(f)
    return score, cache_stats["hit_rate"] * 100.0, cache_stats.get("avg_topk")


def mean_std(values):
    if not values:
        return float("nan"), float("nan")
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else float("nan"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(OC_NAME))
    p.add_argument("--cache_policy", default="ML_CECAR")
    p.add_argument("--tasks", nargs="+", default=["humaneval", "mbpp", "gpqa", "math500"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    p.add_argument("--out_json", default=None, help="optionally save the aggregated numbers as JSON")
    args = p.parse_args()

    out, lines = {}, []
    lines.append(f"{args.model}, cache_policy={args.cache_policy}, seeds={args.seeds}")
    lines.append("")
    lines.append("| Task | Accuracy (%) | Cache hit rate (%) | Avg experts per token and layer | n seeds | per-seed accuracy |")
    lines.append("|---|---|---|---|---|---|")
    for task in args.tasks:
        reader = read_bigcode if task in CODE_TASKS else read_opencompass
        scores, hits, topks, used = [], [], [], []
        for seed in args.seeds:
            try:
                s, h, k = reader(args.results_dir, args.model, args.cache_policy, task, seed)
            except (FileNotFoundError, KeyError, StopIteration, IndexError, ValueError) as e:
                print(f"[warn] missing/unreadable: task={task} seed={seed} ({type(e).__name__}: {e})")
                continue
            scores.append(s)
            hits.append(h)
            if k is not None:
                topks.append(float(k))
            used.append(seed)
        (sm, ss), (hm, hs), (km, ks) = mean_std(scores), mean_std(hits), mean_std(topks)
        out[task] = dict(seeds=used, scores=scores, hit_rates=hits, avg_topks=topks, score_mean=sm, score_std=ss,
                         hit_mean=hm, hit_std=hs, topk_mean=km, topk_std=ks)
        per_seed = ", ".join(f"{x:.2f}" for x in scores)
        lines.append(f"| {task} | {sm:.2f} ± {ss:.2f} | {hm:.2f} ± {hs:.2f} | {km:.2f} ± {ks:.2f} | {len(used)} | {per_seed} |")
    lines.append("")
    lines.append("± is the sample standard deviation (n-1) over seeds; it is nan when fewer than 2 seeds are available.")
    print("\n".join(lines))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
