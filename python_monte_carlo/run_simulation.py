"""
Command-line runner and visualization generator for the Monte Carlo Risk Simulation.

Usage:
    python run_simulation.py --iterations 25000 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from monte_carlo_risk import (
    SimulationResult,
    convergence_profile,
    load_project_config,
    run_monte_carlo,
)


def print_summary(result: SimulationResult) -> None:
    """Print a clean tabular summary of cost and timeline risk metrics."""
    currency = result.metadata.get("currency", "USD")
    unit = result.metadata.get("time_unit", "days")
    project = result.metadata.get("project_name", "Project")

    cs = result.cost_stats
    ds = result.duration_stats

    print("=" * 72)
    print(f"MONTE CARLO RISK SIMULATION — {project}")
    print(f"Iterations: {result.iterations:,}")
    print("=" * 72)

    print(f"\n[1] PROJECT COST ({currency})")
    print(f"  Expected Mean          : {cs.mean:>12,.2f}")
    print(f"  Standard Deviation     : {cs.std:>12,.2f}")
    print(f"  95% CI (Mean, CLT)     : [{cs.mean_ci_95[0]:,.2f}, {cs.mean_ci_95[1]:,.2f}]")
    print(f"  95% Prediction Interval: [{cs.prediction_ci_95[0]:,.2f}, {cs.prediction_ci_95[1]:,.2f}]")
    print(f"  Percentiles (P50/P80/P95): {cs.median:,.0f} / {cs.p80:,.0f} / {cs.p95:,.0f}")
    if cs.baseline is not None and cs.prob_overrun is not None:
        print(f"  Baseline Budget        : {cs.baseline:>12,.2f}")
        print(f"  P(Cost > Baseline)     : {cs.prob_overrun * 100:>11.2f}%")

    print(f"\n[2] PROJECT TIMELINE ({unit})")
    print(f"  Expected Mean          : {ds.mean:>12.2f}")
    print(f"  Standard Deviation     : {ds.std:>12.2f}")
    print(f"  95% CI (Mean, CLT)     : [{ds.mean_ci_95[0]:.2f}, {ds.mean_ci_95[1]:.2f}]")
    print(f"  95% Prediction Interval: [{ds.prediction_ci_95[0]:.2f}, {ds.prediction_ci_95[1]:.2f}]")
    print(f"  Percentiles (P50/P80/P95): {ds.median:.1f} / {ds.p80:.1f} / {ds.p95:.1f}")
    if ds.baseline is not None and ds.prob_overrun is not None:
        print(f"  Baseline Deadline      : {ds.baseline:>12.2f}")
        print(f"  P(Duration > Deadline) : {ds.prob_overrun * 100:>11.2f}%")

    print("\n[3] TOP COST RISK DRIVERS (Pearson r)")
    for name, corr in list(result.cost_sensitivity.items())[:5]:
        print(f"  {name:<34s} r = {corr:+.3f}")
    print("=" * 72)


def plot_histograms_and_convergence(result: SimulationResult, output_path: Path) -> None:
    """Generate a 2x2 publication-quality figure: cost/timeline risk histograms + CDF + convergence."""
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.size": 10,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    currency = result.metadata.get("currency", "USD")
    unit = result.metadata.get("time_unit", "days")

    # --- Panel A: Project Cost Histogram ---
    ax = axes[0, 0]
    costs_k = result.total_costs / 1000.0
    cs = result.cost_stats
    ax.hist(costs_k, bins=60, density=True, color="#2563EB", alpha=0.72, edgecolor="#1E40AF", linewidth=0.4)
    ax.axvspan(cs.prediction_ci_95[0] / 1000.0, cs.prediction_ci_95[1] / 1000.0,
               color="#93C5FD", alpha=0.28, label="95% Prediction Interval")
    ax.axvline(cs.mean / 1000.0, color="#0F172A", linestyle="-", linewidth=2.0,
               label=f"Mean: ${cs.mean/1000:.1f}k")
    ax.axvline(cs.p95 / 1000.0, color="#DC2626", linestyle="--", linewidth=1.8,
               label=f"P95 Risk: ${cs.p95/1000:.1f}k")
    if cs.baseline is not None:
        ax.axvline(cs.baseline / 1000.0, color="#059669", linestyle=":", linewidth=2.2,
                   label=f"Baseline: ${cs.baseline/1000:.1f}k ({cs.prob_overrun*100:.1f}% overrun)")
    ax.set_title(f"Project Cost Risk Distribution (N = {result.iterations:,})", fontweight="bold")
    ax.set_xlabel(f"Total Project Cost (Thousands {currency})")
    ax.set_ylabel("Probability Density")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # --- Panel B: Project Timeline Histogram ---
    ax = axes[0, 1]
    ds = result.duration_stats
    ax.hist(result.total_durations, bins=60, density=True, color="#7C3AED", alpha=0.72,
            edgecolor="#5B21B6", linewidth=0.4)
    ax.axvspan(ds.prediction_ci_95[0], ds.prediction_ci_95[1],
               color="#DDD6FE", alpha=0.35, label="95% Prediction Interval")
    ax.axvline(ds.mean, color="#0F172A", linestyle="-", linewidth=2.0,
               label=f"Mean: {ds.mean:.1f} {unit}")
    ax.axvline(ds.p95, color="#DC2626", linestyle="--", linewidth=1.8,
               label=f"P95 Risk: {ds.p95:.1f} {unit}")
    if ds.baseline is not None:
        ax.axvline(ds.baseline, color="#059669", linestyle=":", linewidth=2.2,
                   label=f"Deadline: {ds.baseline:.0f} {unit} ({ds.prob_overrun*100:.1f}% late)")
    ax.set_title(f"Project Timeline Risk Distribution (N = {result.iterations:,})", fontweight="bold")
    ax.set_xlabel(f"Total Project Duration ({unit})")
    ax.set_ylabel("Probability Density")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # --- Panel C: Sensitivity Tornado Chart (Cost & Timeline Drivers) ---
    ax = axes[1, 0]
    names = list(result.cost_sensitivity.keys())[::-1]
    cost_r = [result.cost_sensitivity[k] for k in names]
    y_pos = np.arange(len(names))
    colors = ["#EF4444" if "[Risk]" in n else "#3B82F6" for n in names]
    ax.barh(y_pos, cost_r, color=colors, alpha=0.85, edgecolor="#1E293B", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Correlation with Total Project Cost (Pearson r)")
    ax.set_title("Sensitivity Analysis — Cost Variance Drivers", fontweight="bold")
    ax.set_xlim(0, max(cost_r) * 1.18)
    for idx, val in enumerate(cost_r):
        ax.text(val + 0.01, idx, f"{val:.2f}", va="center", fontsize=8.5)

    # --- Panel D: Monte Carlo Mean Convergence & 95% CI Shrinkage ---
    ax = axes[1, 1]
    ns, means, half_widths = convergence_profile(result.total_costs / 1000.0)
    ax.plot(ns, means, color="#0F172A", linewidth=1.8, label="Running Sample Mean")
    ax.fill_between(ns, means - half_widths, means + half_widths,
                    color="#38BDF8", alpha=0.35, label="95% Confidence Band (±1.96 s/√N)")
    ax.set_xscale("log")
    ax.set_title("Monte Carlo Convergence Verification — O(1/√N)", fontweight="bold")
    ax.set_xlabel("Number of Iterations N (log scale)")
    ax.set_ylabel(f"Estimated Mean Cost (Thousands {currency})")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle(
        f"Monte Carlo Project Risk Analysis — {result.metadata.get('project_name', '')}",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    default_config = Path(__file__).parent / "sample_project.json"
    default_output = Path(__file__).parent / "outputs" / "cost_timeline_risk_analysis.png"

    parser = argparse.ArgumentParser(
        description="Run a 10,000+ iteration Monte Carlo project risk simulation."
    )
    parser.add_argument("--config", type=Path, default=default_config, help="Path to project JSON config.")
    parser.add_argument("--iterations", type=int, default=25_000, help="Number of Monte Carlo iterations (>= 10000 recommended).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output", type=Path, default=default_output, help="Path to save the output PNG figure.")
    args = parser.parse_args()

    tasks, risks, meta = load_project_config(args.config)
    result = run_monte_carlo(
        tasks=tasks,
        risk_events=risks,
        iterations=args.iterations,
        seed=args.seed,
        baseline_budget=meta.get("baseline_budget"),
        baseline_deadline=meta.get("baseline_deadline"),
        metadata=meta,
    )

    print_summary(result)
    plot_histograms_and_convergence(result, args.output)
    print(f"\nSaved risk analysis dashboard to: {args.output}")


if __name__ == "__main__":
    main()
