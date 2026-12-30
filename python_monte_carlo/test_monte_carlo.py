"""Automated verification tests for the Monte Carlo risk simulation engine."""

from pathlib import Path
import numpy as np
import pytest

from monte_carlo_risk import (
    RiskEventSpec,
    TaskSpec,
    compute_summary_stats,
    convergence_profile,
    load_project_config,
    run_monte_carlo,
    sample_pert,
)


def test_pert_theoretical_mean_convergence():
    """Sample mean of PERT(a, m, b) should closely match (a + 4m + b) / 6."""
    rng = np.random.default_rng(123)
    a, m, b = 10.0, 20.0, 48.0
    expected_mean = (a + 4.0 * m + b) / 6.0
    draws = sample_pert(rng, a, m, b, size=50_000)

    assert np.all((draws >= a) & (draws <= b))
    assert abs(np.mean(draws) - expected_mean) < 0.15


def test_reproducibility_with_fixed_seed():
    """Identical random seeds must produce bit-for-bit identical simulation outputs."""
    tasks, risks, meta = load_project_config(Path(__file__).parent / "sample_project.json")
    r1 = run_monte_carlo(tasks, risks, iterations=10_000, seed=7, baseline_budget=meta["baseline_budget"])
    r2 = run_monte_carlo(tasks, risks, iterations=10_000, seed=7, baseline_budget=meta["baseline_budget"])

    assert np.array_equal(r1.total_costs, r2.total_costs)
    assert np.array_equal(r1.total_durations, r2.total_durations)


def test_parallel_path_critical_path_logic():
    """Parallel tasks should contribute max(branch A, branch B) to duration, while costs sum."""
    tasks = [
        TaskSpec("Seq", cost=(10, 10, 10), duration=(5, 5, 5), path="sequential"),
        TaskSpec("BranchA", cost=(20, 20, 20), duration=(10, 10, 10), path="p1"),
        TaskSpec("BranchB", cost=(30, 30, 30), duration=(18, 18, 18), path="p2"),
    ]
    res = run_monte_carlo(tasks, iterations=1_000, seed=0)

    assert np.allclose(res.total_costs, 60.0)
    assert np.allclose(res.total_durations, 23.0)  # 5 + max(10, 18)


def test_confidence_interval_shrinks_at_inverse_sqrt_rate():
    """95% CI half-width should decrease roughly by 10x when N increases by 100x."""
    rng = np.random.default_rng(99)
    samples = rng.normal(loc=100.0, scale=15.0, size=100_000)
    ns, _, hw = convergence_profile(samples, checkpoints=[1_000, 100_000])

    ratio = hw[0] / hw[1]
    assert 8.5 < ratio < 11.5


def test_summary_stats_ordering_and_overrun_probability():
    """Percentiles and 95% intervals must obey strict monotonic ordering."""
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=100.0, scale=10.0, size=20_000)
    stats = compute_summary_stats(samples, baseline=100.0)

    assert stats.prediction_ci_95[0] < stats.mean_ci_95[0] < stats.mean < stats.mean_ci_95[1] < stats.prediction_ci_95[1]
    assert stats.median < stats.p80 < stats.p90 < stats.p95
    assert 0.48 < stats.prob_overrun < 0.52


def test_invalid_inputs_raise():
    """Invalid task bounds or risk probabilities should raise ValueError."""
    bad_task = [TaskSpec("Bad", cost=(50, 10, 20), duration=(1, 2, 3))]
    with pytest.raises(ValueError):
        run_monte_carlo(bad_task, iterations=1_000)

    good_task = [TaskSpec("Good", cost=(10, 20, 30), duration=(1, 2, 3))]
    bad_risk = [RiskEventSpec("BadRisk", probability=1.5, cost_impact=(1, 2, 3), duration_impact=(1, 2, 3))]
    with pytest.raises(ValueError):
        run_monte_carlo(good_task, risk_events=bad_risk, iterations=1_000)
