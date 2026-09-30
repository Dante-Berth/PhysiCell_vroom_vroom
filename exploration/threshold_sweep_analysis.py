"""Return against IC compactness, per observation mode, for the random-threshold sweep.

The sweep (launched 2026-09-28, `run_threshold.sh`) draws the network_field threshold
per episode in [0.45, 0.85] at matched cell counts, under uniform action. The rolling
`charts/*_return_mean` curves average over every threshold, so they cannot show the
effect the sweep exists for. This script pairs each episode's `return_raw` with the
`ic_threshold` logged in the same wandb row and bins by threshold.

The prediction: if an observation that resolves position lets the policy adapt to
compactness, image modes lose less return than scalar modes as the threshold rises.

    python threshold_sweep_analysis.py                  # test split, last half of training
    python threshold_sweep_analysis.py --split train --from-frac 0.0
    python threshold_sweep_analysis.py --project SAC_ASYNC_TME_INFLUX_RANDOM_THRESHOLD  # C13
    python threshold_sweep_analysis.py --project SAC_ASYNC_TME_INFLUX_RANDOM_THRESHOLD --by ic_band_frac
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import wandb

ENTITY, PROJECT = "thomas-phd", "SAC_ASYNC_TME_UNIFORM_RANDOM_THRESHOLD"


def mode_of(name):
    if name.startswith("random_baseline"):
        return "random"
    m = re.match(r"SAC_(.+?)_(?:influx|thr)", name)
    return m.group(1) if m else name


def seed_of(run):
    """The seed from the run config; run names end in a timestamp, so `seed(\d+)$`
    matched nothing and every run came out as seed -1 (n = 1 per mode)."""
    seed = (run.config.get("simulation") or {}).get("seed")
    if seed is None:
        m = re.search(r"seed(\d+)(?:_\d+)?$", run.name)
        seed = m.group(1) if m else -1
    return int(seed)


def fetch(split, cache, project, by="ic_threshold"):
    if os.path.exists(cache):
        return pd.read_csv(cache)
    api = wandb.Api(timeout=60)
    keys = [f"charts/{split}_return_raw", f"charts/{split}_{by}", "samples_drained"]
    rows = []
    for run in api.runs(f"{ENTITY}/{project}"):
        seed = seed_of(run)
        for r in run.scan_history(keys=keys):
            rows.append({
                "run": run.name, "state": run.state, "mode": mode_of(run.name),
                "seed": seed,
                "samples": r["samples_drained"],
                "ret": r[keys[0]], "thr": r[keys[1]],
            })
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--from-frac", type=float, default=0.5,
                    help="keep episodes after this fraction of each run's samples")
    ap.add_argument("--bins", type=float, nargs="+", default=[0.45, 0.55, 0.65, 0.75, 0.85])
    ap.add_argument("--out", default="output/threshold_sweep")
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--by", default="ic_threshold", choices=["ic_threshold", "ic_band_frac"],
                    help="C13: ic_band_frac = IC tumour fraction within 17.5 um of the wall")
    ap.add_argument("--refresh", action="store_true", help="ignore the cached wandb pull")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cache = f"{a.out}/episodes_{a.project}_{a.split}_{a.by}.csv"
    if a.refresh and os.path.exists(cache):
        os.remove(cache)
    df = fetch(a.split, cache, a.project, a.by).dropna(subset=["thr"])
    if df.empty:
        raise SystemExit(f"no {a.split} episodes with {a.by} yet")

    cut = df.groupby("run").samples.transform("max") * a.from_frac
    df = df[df.samples >= cut].copy()
    bins = a.bins
    if a.by == "ic_band_frac" and bins == ap.get_default("bins"):
        bins = [0.0, 0.05, 0.25, 0.5, 1.0]
    df["bin"] = pd.cut(df.thr, bins, include_lowest=True)

    # seed is the unit: average within (mode, seed, bin) first, then across seeds
    per_seed = df.groupby(["mode", "seed", "bin"], observed=True).ret.mean().reset_index()
    table = per_seed.groupby(["mode", "bin"], observed=True).ret.agg(
        ["mean", "std", "count"]).round(2)
    print(f"{a.split} return by threshold bin (mean over seeds, n = seeds)\n")
    print(table.unstack("bin").to_string())

    # one number per (mode, seed): slope of return on threshold
    slopes = (df.groupby(["mode", "seed"])[["thr", "ret"]]
                .apply(lambda g: np.polyfit(g.thr, g.ret, 1)[0] if len(g) > 5 else np.nan)
                .rename("slope").reset_index())
    print("\nslope of return on threshold (more negative = hurt more by compactness)\n")
    print(slopes.groupby("mode").slope.agg(["mean", "std", "count"]).round(1).to_string())
    table.to_csv(f"{a.out}/by_bin_{a.split}.csv")
    slopes.to_csv(f"{a.out}/slopes_{a.split}.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for mode, g in per_seed.groupby("mode"):
        s = g.groupby("bin", observed=True).ret.agg(["mean", "std"])
        x = [iv.mid for iv in s.index]
        ax.errorbar(x, s["mean"], yerr=s["std"], marker="o", capsize=3, label=mode)
    ax.set_xlabel("IC threshold (higher = more compact tumour)")
    ax.set_ylabel(f"{a.split} episode return")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/return_vs_threshold_{a.split}.png", dpi=200)
    print(f"\nwrote {a.out}/")


if __name__ == "__main__":
    main()
