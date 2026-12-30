# Monte Carlo Risk & Numerical Integration Modeling

Applied mathematics and computational modeling repository combining **stochastic project risk simulation in Python (NumPy)** with **reusable numerical quadrature and automated error verification in MATLAB**.

---

## Repository Structure

```text
monte-carlo-numerical-integration/
├── python_monte_carlo/
│   ├── monte_carlo_risk.py          # Vectorized NumPy Monte Carlo engine (10,000+ iterations)
│   ├── run_simulation.py            # CLI runner & matplotlib visualization dashboard
│   ├── sample_project.json          # Multi-phase cost, timeline & discrete risk event model
│   ├── test_monte_carlo.py          # Automated pytest verification suite
│   ├── requirements.txt
│   └── outputs/
│       └── cost_timeline_risk_analysis.png
├── matlab_numerical_integration/
│   ├── trapezoidal_rule.m           # Composite Trapezoidal Rule (uniform & non-uniform grids)
│   ├── simpsons_one_third.m         # Composite Simpson's 1/3 Rule (with optional hybrid 1/3+3/8)
│   ├── verify_integration_error.m   # Automated analytical error margin verification
│   ├── run_demo.m                   # Benchmark suite, O(h^2) vs O(h^4) study & CSV demo
│   ├── sample_discrete_data.csv     # Uniformly sampled velocity-time sensor dataset (N = 40)
│   ├── README.md
│   └── outputs/
│       └── integration_convergence.png
├── LICENSE
└── README.md
```

---

## Part 1 — Monte Carlo Project Risk Simulation (Python / NumPy)

### Mathematical Formulation
- **Task Uncertainty Modeling**: Each work package is modeled using three-point estimates $(a, m, b)$ — optimistic, most likely, and pessimistic — via the **PERT-Beta** distribution (alongside Triangular, Normal, and Lognormal options):
  $$\alpha = 1 + 4\frac{m - a}{b - a}, \qquad \beta = 1 + 4\frac{b - m}{b - a}, \qquad X = a + (b - a)\,\text{Beta}(\alpha, \beta)$$
- **Discrete Risk Events**: Contingent risks trigger via Bernoulli trials $Z \sim \text{Bernoulli}(p)$ with PERT-distributed cost and schedule impacts.
- **Schedule Aggregation**: Sequential phases sum directly while concurrent workstreams aggregate via the critical path $\max(\text{Path}_A, \text{Path}_B)$.
- **Confidence & Prediction Intervals**:
  - **95% Confidence Interval for the Mean (CLT)**: $\bar{x} \pm 1.96\,\frac{s}{\sqrt{N}}$ (decaying at $O(1/\sqrt{N})$)
  - **95% Prediction Interval**: empirical $[P_{2.5},\, P_{97.5}]$ interval capturing outcome spread.

### Sample Results (`N = 25,000` Iterations, `seed = 42`)

| Metric | Project Cost (USD) | Project Timeline (Days) |
| --- | ---: | ---: |
| Expected Mean | \$164,221.99 | 103.79 |
| Standard Deviation | \$11,799.81 | 9.05 |
| 95% CI for Mean (CLT) | [\$164,075.72, \$164,368.26] | [103.68, 103.90] |
| 95% Prediction Interval | [\$143,407.09, \$189,137.77] | [87.58, 122.90] |
| P50 / P80 / P95 | \$163,551 / \$174,199 / \$184,779 | 103.3 / 111.3 / 119.6 |
| Baseline Target | \$165,000.00 | 115.00 |
| Overrun Probability | **45.12%** | **11.46%** |

![Monte Carlo Cost and Timeline Risk Analysis](python_monte_carlo/outputs/cost_timeline_risk_analysis.png)

### How to Run (Python)

```bash
cd python_monte_carlo
pip install -r requirements.txt

# Run 25,000-iteration simulation and regenerate dashboard plots
python run_simulation.py --iterations 25000 --seed 42

# Run automated verification tests
pytest test_monte_carlo.py -v
```

---

## Part 2 — Numerical Integration & Error Verification Toolkit (MATLAB)

### Implemented Quadrature Rules
- **Composite Trapezoidal Rule** (`trapezoidal_rule.m`): Supports both uniform and non-uniform discrete grids $(x_i, y_i)$ with global truncation error $O(h^2)$.
- **Composite Simpson's 1/3 Rule** (`simpsons_one_third.m`): Enforces grid uniformity and even subinterval checks (with optional hybrid Simpson's 1/3 + 3/8 handling for odd $N$), achieving $O(h^4)$ accuracy and exactness for polynomials up to degree 3.
- **Automated Error Margin Verification** (`verify_integration_error.m`): Evaluates both rules against analytical ground truth, computing absolute error, relative error (%), pass/fail tolerance compliance, and Simpson's accuracy improvement factor.

### Analytical Benchmark Verification (`N = 20`, Relative Tolerance `1e-4`)

| Function | Exact Integral | Trapezoidal \|Error\| | Trap Pass | Simpson's 1/3 \|Error\| | Simp Pass |
| --- | ---: | ---: | :---: | ---: | :---: |
| $x^3 - 2x^2 + 3x + 1$ on $[0, 4]$ | 49.333333 | `1.067e-01` | FAIL | `7.105e-15` | PASS |
| $\sin(x)$ on $[0, \pi]$ | 2.000000 | `4.114e-03` | FAIL | `6.784e-06` | PASS |
| $e^x \cos(x)$ on $[0, \pi/2]$ | 1.905239 | `2.986e-03` | FAIL | `1.615e-06` | PASS |
| $\frac{1}{1+x^2}$ on $[0, 1]$ | 0.785398 | `1.042e-04` | FAIL | `1.550e-10` | PASS |

### Empirical Convergence Rate Verification — $f(x) = e^x \cos(x)$ on $[0, \pi/2]$

| Subintervals $N$ | Step Size $h$ | Trapezoidal \|Error\| | Observed Order $p$ | Simpson's 1/3 \|Error\| | Observed Order $p$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.15708 | `1.1941e-02` | — | `2.6006e-05` | — |
| 20 | 0.07854 | `2.9864e-03` | 2.00 | `1.6146e-06` | 4.01 |
| 40 | 0.03927 | `7.4668e-04` | 2.00 | `1.0074e-07` | 4.00 |
| 80 | 0.01963 | `1.8668e-04` | 2.00 | `6.2939e-09` | 4.00 |
| 160 | 0.00982 | `4.6669e-05` | 2.00 | `3.9332e-10` | 4.00 |
| 320 | 0.00491 | `1.1667e-05` | 2.00 | `2.4582e-11` | 4.00 |

On the discrete velocity sensor dataset (`sample_discrete_data.csv`, $N = 40$, $h = 0.25\text{ s}$), Simpson's 1/3 achieves an absolute error of `1.606e-05` (`0.000018%` relative error) versus `2.472e-02` (`0.0273%`) for Trapezoidal — a **1,539.4× reduction in error**.

![Numerical Integration Convergence Comparison](matlab_numerical_integration/outputs/integration_convergence.png)

### How to Run (MATLAB / Octave)

```matlab
cd matlab_numerical_integration
run_demo
```

---

## License

Released under the [MIT License](LICENSE).
