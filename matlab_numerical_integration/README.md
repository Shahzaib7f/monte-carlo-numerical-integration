# MATLAB Numerical Integration Toolkit

Reusable MATLAB functions implementing the **Composite Trapezoidal Rule** and **Composite Simpson's 1/3 Rule** for discrete datasets $(x_i, y_i)$, paired with automated error-margin verification against analytical integrals.

## Functions

| File | Purpose |
| --- | --- |
| `trapezoidal_rule.m` | Composite Trapezoidal Rule supporting both uniform and non-uniform discrete grids |
| `simpsons_one_third.m` | Composite Simpson's 1/3 Rule with strict grid validation and optional hybrid 1/3 + 3/8 handling for odd subintervals |
| `verify_integration_error.m` | Automated verification engine returning absolute error, relative error (%), pass/fail tolerance status, and accuracy improvement ratio |
| `run_demo.m` | End-to-end benchmark suite, $O(h^2)$ vs. $O(h^4)$ convergence analysis, and discrete sensor CSV example |
| `sample_discrete_data.csv` | Uniformly sampled velocity-time dataset ($N = 40$ subintervals, $h = 0.25\text{ s}$) |

## Mathematical Background

For a uniform partition $a = x_0 < x_1 < \dots < x_N = b$ with step size $h = \frac{b-a}{N}$:

- **Composite Trapezoidal Rule** ($O(h^2)$):
  $$I_T = \frac{h}{2}\left[y_0 + 2\sum_{i=1}^{N-1} y_i + y_N\right], \qquad E_T = -\frac{b-a}{12}h^2 f''(\xi)$$

- **Composite Simpson's 1/3 Rule** ($O(h^4)$, even $N$):
  $$I_S = \frac{h}{3}\left[y_0 + 4\sum_{i=1,3,\dots}^{N-1} y_i + 2\sum_{i=2,4,\dots}^{N-2} y_i + y_N\right], \qquad E_S = -\frac{b-a}{180}h^4 f^{(4)}(\xi)$$

## Quick Start in MATLAB

```matlab
% 1. Run the full benchmark & verification suite
run_demo

% 2. Integrate any discrete dataset (x, y)
x = linspace(0, pi, 41);
y = sin(x);
report = verify_integration_error(x, y, 2.0, 1e-5, 'sin(x) on [0, pi]');
disp(report.simpson)
```
