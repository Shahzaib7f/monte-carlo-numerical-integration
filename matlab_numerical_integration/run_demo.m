%% Numerical Integration Demo — Trapezoidal vs. Simpson's 1/3 Rule
% Compares numerical approximations against exact analytical integrals
% and verifies error margins on both test functions and a discrete CSV dataset.

clear; clc;

N = 20;           % Number of subintervals (must be even for Simpson's 1/3)
tol = 1e-3;       % 0.1% relative error tolerance

fprintf('=== Analytical Benchmark Verification (N = %d, tol = %.1e) ===\n\n', N, tol);

% 1. Polynomial: integral of x^3 on [0, 4] -> exact = 64
x1 = linspace(0, 4, N + 1);
r1 = verify_integration(x1, x1.^3, 64.0, tol);
print_row('x^3 on [0, 4]', r1);

% 2. Trigonometric: integral of sin(x) on [0, pi] -> exact = 2
x2 = linspace(0, pi, N + 1);
r2 = verify_integration(x2, sin(x2), 2.0, tol);
print_row('sin(x) on [0, pi]', r2);

% 3. Exponential: integral of exp(x) on [0, 2] -> exact = e^2 - 1
x3 = linspace(0, 2, N + 1);
r3 = verify_integration(x3, exp(x3), exp(2) - 1, tol);
print_row('exp(x) on [0, 2]', r3);

% 4. Discrete dataset from CSV: velocity (m/s) vs time (s) -> total distance (m)
fprintf('\n=== Discrete Dataset Verification (sample_data.csv) ===\n');
data = readmatrix('sample_data.csv');
t = data(:, 1);
v = data(:, 2);
exact_dist = 100 - 25 * (1 - exp(-4));  % Analytical integral of v(t) = 10*(1 - exp(-0.4*t)) on [0, 10]
r4 = verify_integration(t, v, exact_dist, tol);
print_row('Velocity CSV [0, 10]s', r4);

% 5. Error Comparison as N increases for sin(x) on [0, pi]
N_values = [10, 20, 40, 80, 160];
trap_errs = zeros(size(N_values));
simp_errs = zeros(size(N_values));

for i = 1:length(N_values)
    x = linspace(0, pi, N_values(i) + 1);
    res = verify_integration(x, sin(x), 2.0, tol);
    trap_errs(i) = res.trap_abs_err;
    simp_errs(i) = res.simp_abs_err;
end

figure;
loglog(N_values, trap_errs, '-o', 'LineWidth', 2, 'DisplayName', 'Trapezoidal Rule O(h^2)');
hold on;
loglog(N_values, simp_errs, '-s', 'LineWidth', 2, 'DisplayName', 'Simpson''s 1/3 Rule O(h^4)');
grid on;
xlabel('Number of Subintervals (N)');
ylabel('Absolute Error');
title('Integration Error Comparison: Trapezoidal vs. Simpson''s 1/3');
legend('Location', 'southwest');

function print_row(name, r)
    fprintf('%-22s | Exact: %8.4f | Trap Err: %.2e (%s) | Simp Err: %.2e (%s)\n', ...
        name, r.exact, r.trap_abs_err, status(r.trap_pass), r.simp_abs_err, status(r.simp_pass));
end

function s = status(ok)
    if ok, s = 'PASS'; else, s = 'FAIL'; end
end
