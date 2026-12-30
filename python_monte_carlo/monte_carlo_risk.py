"""
Monte Carlo Risk Simulation Engine for Uncertain Project Costs and Timelines.

Implements vectorized NumPy sampling (10,000+ iterations) using PERT-Beta,
Triangular, Normal, and Lognormal distributions, along with discrete Bernoulli
risk events, critical-path schedule aggregation, 95% confidence/prediction
intervals, sensitivity analysis, and O(1/sqrt(N)) convergence verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path

import numpy as np


Z_95 = 1.959963984540054  # Standard normal 97.5th percentile for two-sided 95% CI


@dataclass(frozen=True)
class TaskSpec:
    """Uncertain cost and duration parameters for a single project work package."""

    name: str
    cost: Tuple[float, float, float]        # (optimistic, most_likely, pessimistic)
    duration: Tuple[float, float, float]    # (optimistic, most_likely, pessimistic)
    distribution: str = "pert"              # "pert" | "triangular" | "normal" | "lognormal"
    path: str = "sequential"                # "sequential" or any named parallel branch


@dataclass(frozen=True)
class RiskEventSpec:
    """Discrete probabilistic risk event (Bernoulli trigger + PERT impact)."""

    name: str
    probability: float
    cost_impact: Tuple[float, float, float]
    duration_impact: Tuple[float, float, float]


@dataclass(frozen=True)
class SummaryStats:
    """Statistical summary of a simulated Monte Carlo distribution."""

    iterations: int
    mean: float
    std: float
    median: float
    p80: float
    p90: float
    p95: float
    mean_ci_95: Tuple[float, float]         # 95% CI for the true mean (CLT)
    prediction_ci_95: Tuple[float, float]   # 95% empirical interval [P2.5, P97.5]
    baseline: Optional[float] = None
    prob_overrun: Optional[float] = None    # P(X > baseline)


@dataclass
class SimulationResult:
    """Full output of a Monte Carlo project risk simulation."""

    iterations: int
    total_costs: np.ndarray
    total_durations: np.ndarray
    task_costs: Dict[str, np.ndarray]
    task_durations: Dict[str, np.ndarray]
    cost_stats: SummaryStats
    duration_stats: SummaryStats
    cost_sensitivity: Dict[str, float]      # Pearson r with total cost
    duration_sensitivity: Dict[str, float]  # Pearson r with total duration
    metadata: Dict[str, object] = field(default_factory=dict)


def sample_pert(
    rng: np.random.Generator,
    low: float,
    mode: float,
    high: float,
    size: int,
    lambd: float = 4.0,
) -> np.ndarray:
    """
    Sample from a modified PERT (Beta) distribution on [low, high].

    Parameters
    ----------
    low : float
        Optimistic estimate (a).
    mode : float
        Most likely estimate (m), with low <= mode <= high.
    high : float
        Pessimistic estimate (b).
    size : int
        Number of Monte Carlo draws.
    lambd : float, default=4.0
        Shape weight on the mode (standard PERT uses lambda = 4).
    """
    if not (low <= mode <= high):
        raise ValueError(f"PERT requires low <= mode <= high, got ({low}, {mode}, {high}).")
    if high == low:
        return np.full(size, float(low), dtype=np.float64)

    alpha = 1.0 + lambd * (mode - low) / (high - low)
    beta = 1.0 + lambd * (high - mode) / (high - low)
    return low + rng.beta(alpha, beta, size=size) * (high - low)


def sample_distribution(
    rng: np.random.Generator,
    params: Tuple[float, float, float],
    distribution: str,
    size: int,
) -> np.ndarray:
    """Draw `size` vectorized samples from the requested distribution."""
    a, m, b = params
    dist = distribution.lower().strip()

    if dist == "pert":
        return sample_pert(rng, a, m, b, size=size)
    if dist == "triangular":
        if not (a <= m <= b):
            raise ValueError(f"Triangular requires a <= m <= b, got {params}.")
        if a == b:
            return np.full(size, float(a), dtype=np.float64)
        return rng.triangular(a, m, b, size=size)
    if dist == "normal":
        # Interpret (a, m, b) as approximate 3-sigma bounds around mean m
        sigma = max((b - a) / 6.0, 1e-9)
        return np.clip(rng.normal(loc=m, scale=sigma, size=size), 0.0, None)
    if dist == "lognormal":
        # Match mean m and approximate std (b - a) / 6
        sigma_x = max((b - a) / 6.0, 1e-9)
        variance = sigma_x ** 2
        sigma_ln = np.sqrt(np.log1p(variance / (m ** 2)))
        mu_ln = np.log(m) - 0.5 * (sigma_ln ** 2)
        return rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=size)

    raise ValueError(f"Unsupported distribution '{distribution}'.")


def compute_summary_stats(
    samples: np.ndarray,
    baseline: Optional[float] = None,
) -> SummaryStats:
    """Compute summary statistics, 95% confidence interval, and overrun probability."""
    n = int(samples.size)
    mean = float(np.mean(samples))
    std = float(np.std(samples, ddof=1))
    se = std / np.sqrt(n)
    half_width = Z_95 * se

    p025, p50, p80, p90, p95, p975 = np.percentile(samples, [2.5, 50.0, 80.0, 90.0, 95.0, 97.5])
    prob_overrun = float(np.mean(samples > baseline)) if baseline is not None else None

    return SummaryStats(
        iterations=n,
        mean=mean,
        std=std,
        median=float(p50),
        p80=float(p80),
        p90=float(p90),
        p95=float(p95),
        mean_ci_95=(mean - half_width, mean + half_width),
        prediction_ci_95=(float(p025), float(p975)),
        baseline=baseline,
        prob_overrun=prob_overrun,
    )


def _compute_correlations(
    components: Dict[str, np.ndarray],
    total: np.ndarray,
) -> Dict[str, float]:
    """Compute Pearson correlation between each driver and total outcome."""
    correlations: Dict[str, float] = {}
    total_std = float(np.std(total))
    if total_std == 0.0:
        return {name: 0.0 for name in components}

    for name, values in components.items():
        if float(np.std(values)) == 0.0:
            correlations[name] = 0.0
        else:
            correlations[name] = float(np.corrcoef(values, total)[0, 1])

    return dict(sorted(correlations.items(), key=lambda kv: abs(kv[1]), reverse=True))


def run_monte_carlo(
    tasks: List[TaskSpec],
    risk_events: Optional[List[RiskEventSpec]] = None,
    iterations: int = 20_000,
    seed: Optional[int] = 42,
    baseline_budget: Optional[float] = None,
    baseline_deadline: Optional[float] = None,
    metadata: Optional[Dict[str, object]] = None,
) -> SimulationResult:
    """
    Execute a vectorized Monte Carlo simulation for project cost and duration.

    Costs always aggregate additively across all tasks and triggered risk events.
    Durations aggregate sequentially for tasks with path == 'sequential', while
    named parallel branches (e.g. 'parallel_a', 'parallel_b') run concurrently
    and contribute max(branch_durations) to the critical path.
    """
    if iterations < 100:
        raise ValueError("iterations must be at least 100.")
    if not tasks:
        raise ValueError("At least one task is required.")

    rng = np.random.default_rng(seed)
    risk_events = risk_events or []

    task_costs: Dict[str, np.ndarray] = {}
    task_durations: Dict[str, np.ndarray] = {}

    total_costs = np.zeros(iterations, dtype=np.float64)
    sequential_duration = np.zeros(iterations, dtype=np.float64)
    parallel_branches: Dict[str, np.ndarray] = {}

    for task in tasks:
        c_draw = sample_distribution(rng, task.cost, task.distribution, iterations)
        d_draw = sample_distribution(rng, task.duration, task.distribution, iterations)

        task_costs[task.name] = c_draw
        task_durations[task.name] = d_draw
        total_costs += c_draw

        if task.path == "sequential":
            sequential_duration += d_draw
        else:
            if task.path not in parallel_branches:
                parallel_branches[task.path] = np.zeros(iterations, dtype=np.float64)
            parallel_branches[task.path] += d_draw

    if parallel_branches:
        critical_parallel = np.maximum.reduce(list(parallel_branches.values()))
        total_durations = sequential_duration + critical_parallel
    else:
        total_durations = sequential_duration

    for event in risk_events:
        if not (0.0 <= event.probability <= 1.0):
            raise ValueError(f"Risk probability must be in [0, 1], got {event.probability}.")
        triggered = rng.random(iterations) < event.probability
        c_impact = np.where(triggered, sample_pert(rng, *event.cost_impact, size=iterations), 0.0)
        d_impact = np.where(triggered, sample_pert(rng, *event.duration_impact, size=iterations), 0.0)

        key = f"[Risk] {event.name}"
        task_costs[key] = c_impact
        task_durations[key] = d_impact
        total_costs += c_impact
        total_durations += d_impact

    return SimulationResult(
        iterations=iterations,
        total_costs=total_costs,
        total_durations=total_durations,
        task_costs=task_costs,
        task_durations=task_durations,
        cost_stats=compute_summary_stats(total_costs, baseline=baseline_budget),
        duration_stats=compute_summary_stats(total_durations, baseline=baseline_deadline),
        cost_sensitivity=_compute_correlations(task_costs, total_costs),
        duration_sensitivity=_compute_correlations(task_durations, total_durations),
        metadata=metadata or {},
    )


def convergence_profile(
    samples: np.ndarray,
    checkpoints: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Track running sample mean and 95% CI half-width across increasing iteration counts
    to empirically verify the O(1 / sqrt(N)) Monte Carlo convergence rate.
    """
    n = samples.size
    if checkpoints is None:
        checkpoints = np.unique(np.geomspace(100, n, num=40).astype(int)).tolist()

    ns = np.array([k for k in checkpoints if 2 <= k <= n], dtype=int)
    means = np.empty(ns.size, dtype=np.float64)
    half_widths = np.empty(ns.size, dtype=np.float64)

    for i, k in enumerate(ns):
        subset = samples[:k]
        means[i] = float(np.mean(subset))
        half_widths[i] = Z_95 * float(np.std(subset, ddof=1)) / np.sqrt(k)

    return ns, means, half_widths


def load_project_config(
    json_path: Path,
) -> Tuple[List[TaskSpec], List[RiskEventSpec], Dict[str, object]]:
    """Load tasks, risk events, and project metadata from a JSON configuration file."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tasks = [
        TaskSpec(
            name=item["name"],
            cost=tuple(item["cost"]),
            duration=tuple(item["duration"]),
            distribution=item.get("distribution", "pert"),
            path=item.get("path", "sequential"),
        )
        for item in raw["tasks"]
    ]
    risks = [
        RiskEventSpec(
            name=item["name"],
            probability=float(item["probability"]),
            cost_impact=tuple(item["cost_impact"]),
            duration_impact=tuple(item["duration_impact"]),
        )
        for item in raw.get("risk_events", [])
    ]
    meta = {
        "project_name": raw.get("project_name", "Project Risk Model"),
        "currency": raw.get("currency", "USD"),
        "time_unit": raw.get("time_unit", "days"),
        "baseline_budget": raw.get("baseline_budget"),
        "baseline_deadline": raw.get("baseline_deadline"),
    }
    return tasks, risks, meta
