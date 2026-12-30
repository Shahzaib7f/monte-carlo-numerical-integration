# Monte Carlo Risk & Numerical Integration Modeling

Clean, readable implementations of **Monte Carlo project risk modeling in Python (NumPy & Matplotlib)** and **numerical integration with automated error verification in MATLAB**.

---

## Project Structure

```text
monte-carlo-numerical-integration/
├── python_monte_carlo/
│   ├── monte_carlo_simulation.py    # 10,000-iteration NumPy simulation & histograms
│   ├── requirements.txt
│   └── outputs/
│       └── risk_histograms.png
└── matlab_numerical_integration/
    ├── trapezoidal_rule.m           # Composite Trapezoidal Rule
    ├── simpsons_one_third.m         # Composite Simpson's 1/3 Rule
    ├── verify_integration.m         # Automated error margin verification
    ├── run_demo.m                   # Benchmarks, CSV example & error plot
    ├── sample_data.csv              # Discrete velocity vs. time dataset
    └── outputs/
        └── error_comparison.png
```

---

## 1. Monte Carlo Risk Simulation (Python / NumPy)

Each of 5 project tasks is modeled with three-point estimates `(optimistic, most_likely, pessimistic)` using `np.random.triangular` across **10,000 iterations** to estimate total project cost and timeline.

### Summary Results (`N = 10,000`, `seed = 42`)

| Metric | Project Cost (USD) | Project Timeline (Days) |
| --- | ---: | ---: |
| Mean | \$99,943.03 | 86.99 |
| Standard Deviation | \$7,051.43 | 6.58 |
| 95% Outcome Interval (2.5% – 97.5%) | [\$86,683.90, \$113,910.56] | [74.99, 100.43] |
| 95% CI for Mean (CLT) | [\$99,804.83, \$100,081.24] | [86.86, 87.12] |
| Baseline Target | \$100,000.00 | 85.00 |
| Overrun Probability | **48.77%** | **60.35%** |

![Project Cost and Timeline Risk Histograms](python_monte_carlo/outputs/risk_histograms.png)

### How to Run

```bash
cd python_monte_carlo
pip install -r requirements.txt
python monte_carlo_simulation.py
```

---

## 2. Numerical Integration Toolkit (MATLAB)

Reusable MATLAB functions for discrete data $(x_i, y_i)$:
- **Composite Trapezoidal Rule** (`trapezoidal_rule.m`) — $O(h^2)$ accuracy, supports uniform and non-uniform grids.
- **Composite Simpson's 1/3 Rule** (`simpsons_one_third.m`) — $O(h^4)$ accuracy for uniformly spaced grids with even subintervals $N$.
- **Automated Error Verification** (`verify_integration.m`) — computes absolute error, relative error (%), and checks `PASS`/`FAIL` against a tolerance (`0.1%`).

### Benchmark Results (`N = 20`, Relative Tolerance = `0.1%`)

| Integral | Exact | Trapezoidal Error | Trap | Simpson's 1/3 Error | Simp |
| --- | ---: | ---: | :---: | ---: | :---: |
| $\int_0^4 x^3\,dx$ | 64.0000 | `1.60e-01` | FAIL | `0.00e+00` | PASS |
| $\int_0^\pi \sin(x)\,dx$ | 2.0000 | `4.11e-03` | FAIL | `6.78e-06` | PASS |
| $\int_0^2 e^x\,dx$ | 6.3891 | `5.32e-03` | PASS | `3.55e-06` | PASS |
| Discrete Velocity CSV ($t \in [0, 10]$ s) | 75.4579 | `8.18e-02` | FAIL | `2.17e-04` | PASS |

![Trapezoidal vs Simpson Integration Error Comparison](matlab_numerical_integration/outputs/error_comparison.png)

### How to Run (MATLAB)

```matlab
cd matlab_numerical_integration
run_demo
```

---

## License

MIT License
