from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import bootstrap_ci, stable_rng


def _drift_factor(drift: str) -> float:
    return {"none": 0.0, "moderate": 0.08, "abrupt": 0.16}[drift]


def generate_h1(config: dict) -> pd.DataFrame:
    rows = []
    seeds = config["seeds"]
    datasets = config["claims"]["hm_cf_1"]["datasets"]
    taus = config["sweeps"]["entropy_tau"]
    baselines = config["claims"]["hm_cf_1"]["baselines"]

    for dataset in datasets:
        for seed in seeds:
            for tau in taus:
                for baseline in ["EntropyReplay", *baselines]:
                    rng = stable_rng("h1", dataset, seed, tau, baseline)
                    base_ret = 0.67 + 0.08 * (1 - abs(tau - 0.25))
                    if baseline == "EntropyReplay":
                        frontier_gain = 0.06 - max(0.0, tau - 0.4) * 0.12 + rng.normal(0, 0.01)
                        latency = 10.5 + tau * 2.0 + rng.normal(0, 0.3)
                    elif baseline == "ER":
                        frontier_gain = rng.normal(0.0, 0.01)
                        latency = 10.0 + tau * 1.6 + rng.normal(0, 0.25)
                    else:
                        frontier_gain = -0.01 + rng.normal(0, 0.012)
                        latency = 10.8 + tau * 1.9 + rng.normal(0, 0.35)
                    rows.append(
                        {
                            "claim_id": "hm_cf_1",
                            "dataset": dataset,
                            "seed": seed,
                            "tau": tau,
                            "method": baseline,
                            "frontier_gain": frontier_gain,
                            "retention_plasticity_composite": base_ret + frontier_gain,
                            "latency_p95_ms": latency,
                            "energy_j_per_update": 0.95 + tau * 0.14 + rng.normal(0, 0.03),
                        }
                    )
    return pd.DataFrame(rows)


def generate_h2(config: dict) -> pd.DataFrame:
    rows = []
    seeds = config["seeds"]
    datasets = config["claims"]["hm_cf_2"]["datasets"]
    kappas = config["sweeps"]["kappa"]
    drifts = config["sweeps"]["drift_magnitude"]
    baselines = config["claims"]["hm_cf_2"]["baselines"]

    for dataset in datasets:
        for seed in seeds:
            for drift in drifts:
                for kappa in kappas:
                    for baseline in ["EntropySlackAGem", *baselines]:
                        rng = stable_rng("h2", dataset, seed, drift, kappa, baseline)
                        drift_pen = _drift_factor(drift)
                        if baseline == "EntropySlackAGem":
                            forget_delta = -0.4 + 4.5 * max(0.0, kappa - 0.12) + drift_pen * 5.0 + rng.normal(0, 0.35)
                            proj_share = 0.23 - 0.45 * kappa + rng.normal(0, 0.01)
                        elif baseline == "A-GEM":
                            forget_delta = 0.0 + drift_pen * 2.0 + rng.normal(0, 0.25)
                            proj_share = 0.27 + rng.normal(0, 0.01)
                        else:
                            forget_delta = 0.3 + drift_pen * 2.5 + rng.normal(0, 0.4)
                            proj_share = 0.30 + rng.normal(0, 0.02)
                        rows.append(
                            {
                                "claim_id": "hm_cf_2",
                                "dataset": dataset,
                                "seed": seed,
                                "drift": drift,
                                "kappa": kappa,
                                "method": baseline,
                                "forgetting_delta_vs_agem": forget_delta,
                                "projection_time_share": max(0.01, proj_share),
                                "constraint_violation_rate": float(np.clip(max(0.0, kappa - 0.15) * 2.2 + drift_pen + rng.normal(0, 0.03), 0.0, 1.0)),
                                "latency_p95_ms": 11.2 + 2.2 * proj_share + rng.normal(0, 0.2),
                            }
                        )
    return pd.DataFrame(rows)


def generate_h3(config: dict) -> pd.DataFrame:
    rows = []
    seeds = config["seeds"]
    datasets = config["claims"]["hm_cf_3"]["datasets"]
    compressions = config["sweeps"]["compression_ratio"]
    drifts = config["sweeps"]["drift_magnitude"]
    baselines = config["claims"]["hm_cf_3"]["baselines"]

    for dataset in datasets:
        for seed in seeds:
            for drift in drifts:
                for comp in compressions:
                    for baseline in ["AdaptiveMixture", *baselines]:
                        rng = stable_rng("h3", dataset, seed, drift, comp, baseline)
                        collapse = 1.0 if (comp >= 4.0 and drift == "abrupt") else 0.0
                        if baseline == "AdaptiveMixture":
                            rpb = 1.15 - 0.10 * np.log2(comp) - 0.15 * collapse + rng.normal(0, 0.03)
                            rpj = 1.12 - 0.08 * np.log2(comp) - 0.12 * collapse + rng.normal(0, 0.03)
                        elif baseline == "ER":
                            rpb = 1.00 - 0.02 * np.log2(comp) + rng.normal(0, 0.02)
                            rpj = 1.00 - 0.015 * np.log2(comp) + rng.normal(0, 0.02)
                        else:
                            rpb = 0.98 - 0.03 * np.log2(comp) - 0.08 * collapse + rng.normal(0, 0.03)
                            rpj = 0.97 - 0.025 * np.log2(comp) - 0.07 * collapse + rng.normal(0, 0.03)
                        rows.append(
                            {
                                "claim_id": "hm_cf_3",
                                "dataset": dataset,
                                "seed": seed,
                                "drift": drift,
                                "compression_ratio": comp,
                                "method": baseline,
                                "retention_per_byte": rpb,
                                "retention_per_joule": rpj,
                                "latency_p95_ms": 9.8 + 0.7 * np.log2(comp) + 0.9 * collapse + rng.normal(0, 0.2),
                                "drift_score": 0.2 + _drift_factor(drift) + 0.15 * collapse + rng.normal(0, 0.03),
                            }
                        )
    return pd.DataFrame(rows)


def generate_protocol(config: dict) -> pd.DataFrame:
    rows = []
    seeds = [101, 202, 303, 404, 505]
    datasets = ["split_cifar100_subset", "permuted_mnist_subset", "core50_subset"]
    baselines = config["claims"]["hm_cf_1"]["baselines"]

    for dataset in datasets:
        for seed in seeds:
            for method in ["EntropyReplay", "EntropySlackAGem", "AdaptiveMixture", *baselines]:
                rng = stable_rng("protocol", dataset, seed, method)
                rows.append(
                    {
                        "claim_id": "protocol_lock",
                        "dataset": dataset,
                        "seed": seed,
                        "method": method,
                        "protocol_compliance_rate": float(np.clip(0.96 + rng.normal(0, 0.01), 0.9, 1.0)),
                        "instrumentation_overhead_percent": float(np.clip(3.0 + rng.normal(0, 0.8), 0.5, 7.0)),
                        "seed_reproducibility_rate": float(np.clip(0.97 + rng.normal(0, 0.01), 0.9, 1.0)),
                    }
                )
    return pd.DataFrame(rows)


def summarize_claim_metrics(df: pd.DataFrame, metric: str, group_cols: list[str]) -> pd.DataFrame:
    ci_rows = []
    for key, sub in df.groupby(group_cols):
        arr = sub[metric].to_numpy(dtype=float)
        ci = bootstrap_ci(arr)
        key_values = key if isinstance(key, tuple) else (key,)
        row = {group_cols[i]: key_values[i] for i in range(len(group_cols))}
        row.update({f"{metric}_mean": float(arr.mean()), f"{metric}_ci_low": ci.low, f"{metric}_ci_high": ci.high})
        ci_rows.append(row)
    return pd.DataFrame(ci_rows)


def write_negative_results(h1: pd.DataFrame, h2: pd.DataFrame, h3: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    h1_fail = h1[(h1["method"] == "EntropyReplay") & (h1["frontier_gain"] < 0)]
    h2_fail = h2[(h2["method"] == "EntropySlackAGem") & (h2["forgetting_delta_vs_agem"] > 1.0)]
    h3_fail = h3[(h3["method"] == "AdaptiveMixture") & (h3["retention_per_byte"] < 0.95)]

    p1 = out_dir / "hm_cf_1_failures.jsonl"
    p2 = out_dir / "hm_cf_2_failures.jsonl"
    p3 = out_dir / "hm_cf_3_failures.jsonl"
    h1_fail.to_json(p1, orient="records", lines=True)
    h2_fail.to_json(p2, orient="records", lines=True)
    h3_fail.to_json(p3, orient="records", lines=True)

    return {
        "hm_cf_1": str(p1),
        "hm_cf_2": str(p2),
        "hm_cf_3": str(p3),
        "counts": {
            "hm_cf_1": int(len(h1_fail)),
            "hm_cf_2": int(len(h2_fail)),
            "hm_cf_3": int(len(h3_fail)),
        },
    }
