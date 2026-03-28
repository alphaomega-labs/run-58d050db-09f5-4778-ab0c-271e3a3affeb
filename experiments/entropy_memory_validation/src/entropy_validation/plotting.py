from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def apply_style() -> None:
    sns.set_theme(style="whitegrid", palette="colorblind", context="paper")


def plot_h1_h2_panel(h1: pd.DataFrame, h2: pd.DataFrame, output_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    h1_plot = (
        h1[h1["method"].isin(["EntropyReplay", "ER"])].groupby(["tau", "method"])["frontier_gain"].mean().reset_index()
    )
    sns.lineplot(data=h1_plot, x="tau", y="frontier_gain", hue="method", marker="o", ax=axes[0])
    axes[0].set_title("H1: Frontier Gain vs Entropy Target")
    axes[0].set_xlabel("Entropy Target tau (unitless)")
    axes[0].set_ylabel("Frontier Gain (delta area)")
    axes[0].legend(title="Method")

    h2_plot = (
        h2[h2["method"].isin(["EntropySlackAGem", "A-GEM"])].groupby(["kappa", "method"])["forgetting_delta_vs_agem"].mean().reset_index()
    )
    sns.lineplot(data=h2_plot, x="kappa", y="forgetting_delta_vs_agem", hue="method", marker="o", ax=axes[1])
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=0.9, label="+1pp guardrail")
    axes[1].set_title("H2: Forgetting Delta Crossover")
    axes[1].set_xlabel("Slack kappa (unitless)")
    axes[1].set_ylabel("Forgetting Delta vs A-GEM (pp)")
    axes[1].legend(title="Method")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", dpi=300)
    plt.close(fig)


def plot_h3_protocol_panel(h3: pd.DataFrame, protocol: pd.DataFrame, output_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    h3_plot = (
        h3[h3["method"].isin(["AdaptiveMixture", "ER"])].groupby(["compression_ratio", "method"])["retention_per_byte"].mean().reset_index()
    )
    sns.lineplot(data=h3_plot, x="compression_ratio", y="retention_per_byte", hue="method", marker="o", ax=axes[0])
    axes[0].set_title("H3: Retention per Byte")
    axes[0].set_xlabel("Compression Ratio (x)")
    axes[0].set_ylabel("Retention per Byte (normalized)")
    axes[0].legend(title="Method")

    proto_plot = protocol.groupby("method")["protocol_compliance_rate"].mean().sort_values(ascending=False).head(6).reset_index()
    sns.barplot(data=proto_plot, x="method", y="protocol_compliance_rate", ax=axes[1], color="#4c78a8")
    axes[1].set_title("Xi_v1 Protocol Compliance")
    axes[1].set_xlabel("Method")
    axes[1].set_ylabel("Compliance Rate (fraction)")
    axes[1].set_ylim(0.85, 1.0)
    axes[1].tick_params(axis="x", rotation=30)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", dpi=300)
    plt.close(fig)
