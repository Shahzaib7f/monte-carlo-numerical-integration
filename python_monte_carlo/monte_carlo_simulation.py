"""
Monte Carlo Risk Simulation for Project Costs and Timelines (Python + NumPy)

Runs 10,000+ random iterations using triangular distributions (optimistic,
most likely, pessimistic) to estimate total project cost and timeline,
95% confidence intervals, overrun probabilities, and risk histograms.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 1. Define project tasks: (min / optimistic, most_likely, max / pessimistic)
TASKS = [
    {"name": "Planning & Design",   "cost": (12000, 15000, 22000), "days": (8,  12, 18)},
    {"name": "Backend Development", "cost": (25000, 35000, 50000), "days": (20, 28, 42)},
    {"name": "Frontend & UI",       "cost": (15000, 20000, 30000), "days": (14, 18, 28)},
    {"name": "Testing & QA",        "cost": (10000, 14000, 22000), "days": (10, 14, 22)},
    {"name": "Deployment & Handover", "cost": (6000, 9000, 15000), "days": (5,   8, 14)},
]

BASELINE_BUDGET = 100000   # Target budget in USD
BASELINE_DEADLINE = 85     # Target timeline in days
ITERATIONS = 10000         # 10,000 Monte Carlo iterations


def run_simulation(iterations=ITERATIONS, seed=42):
    """Run vectorized Monte Carlo simulation for total cost and duration."""
    np.random.seed(seed)

    total_costs = np.zeros(iterations)
    total_days = np.zeros(iterations)

    for task in TASKS:
        c_min, c_likely, c_max = task["cost"]
        d_min, d_likely, d_max = task["days"]

        # Sample 10,000 random outcomes from a triangular distribution
        total_costs += np.random.triangular(c_min, c_likely, c_max, size=iterations)
        total_days += np.random.triangular(d_min, d_likely, d_max, size=iterations)

    return total_costs, total_days


def summarize(data, baseline, label, unit):
    """Compute mean, standard deviation, 95% intervals, and overrun probability."""
    mean = np.mean(data)
    std = np.std(data, ddof=1)

    # 95% empirical interval (2.5th to 97.5th percentile of outcomes)
    ci_low, ci_high = np.percentile(data, [2.5, 97.5])

    # 95% confidence interval for the mean (Central Limit Theorem)
    margin = 1.96 * (std / np.sqrt(len(data)))
    mean_ci = (mean - margin, mean + margin)

    overrun_prob = np.mean(data > baseline) * 100

    print(f"\n--- {label} ({unit}) ---")
    print(f"  Mean                    : {mean:,.2f}")
    print(f"  Standard Deviation      : {std:,.2f}")
    print(f"  95% Outcome Interval    : [{ci_low:,.2f}, {ci_high:,.2f}]")
    print(f"  95% CI for Mean (CLT)   : [{mean_ci[0]:,.2f}, {mean_ci[1]:,.2f}]")
    print(f"  Baseline Target         : {baseline:,.2f}")
    print(f"  Probability of Overrun  : {overrun_prob:.2f}%")

    return mean, ci_low, ci_high, overrun_prob


def plot_histograms(costs, days, output_path):
    """Plot side-by-side risk histograms for project cost and timeline."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=160)

    # Cost Histogram
    ax = axes[0]
    c_mean = np.mean(costs)
    c_low, c_high = np.percentile(costs, [2.5, 97.5])
    ax.hist(costs / 1000, bins=50, color="#2563EB", alpha=0.75, edgecolor="white")
    ax.axvline(c_mean / 1000, color="black", linewidth=2, label=f"Mean: ${c_mean/1000:.1f}k")
    ax.axvline(c_low / 1000, color="#DC2626", linestyle="--", linewidth=1.6, label=f"95% Interval: [${c_low/1000:.1f}k, ${c_high/1000:.1f}k]")
    ax.axvline(c_high / 1000, color="#DC2626", linestyle="--", linewidth=1.6)
    ax.axvline(BASELINE_BUDGET / 1000, color="#059669", linestyle=":", linewidth=2, label=f"Budget: ${BASELINE_BUDGET/1000:.0f}k")
    ax.set_title(f"Project Cost Risk Histogram (N = {len(costs):,})", fontweight="bold")
    ax.set_xlabel("Total Cost (Thousands USD)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # Timeline Histogram
    ax = axes[1]
    d_mean = np.mean(days)
    d_low, d_high = np.percentile(days, [2.5, 97.5])
    ax.hist(days, bins=50, color="#7C3AED", alpha=0.75, edgecolor="white")
    ax.axvline(d_mean, color="black", linewidth=2, label=f"Mean: {d_mean:.1f} days")
    ax.axvline(d_low, color="#DC2626", linestyle="--", linewidth=1.6, label=f"95% Interval: [{d_low:.1f}, {d_high:.1f}]")
    ax.axvline(d_high, color="#DC2626", linestyle="--", linewidth=1.6)
    ax.axvline(BASELINE_DEADLINE, color="#059669", linestyle=":", linewidth=2, label=f"Deadline: {BASELINE_DEADLINE} days")
    ax.set_title(f"Project Timeline Risk Histogram (N = {len(days):,})", fontweight="bold")
    ax.set_xlabel("Total Duration (Days)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    costs, days = run_simulation(iterations=ITERATIONS, seed=42)

    print(f"Monte Carlo Project Risk Simulation (N = {ITERATIONS:,} iterations)")
    summarize(costs, BASELINE_BUDGET, "Project Cost", "USD")
    summarize(days, BASELINE_DEADLINE, "Project Timeline", "Days")

    out_file = Path(__file__).parent / "outputs" / "risk_histograms.png"
    plot_histograms(costs, days, out_file)
    print(f"\nSaved risk histograms to: {out_file}")
