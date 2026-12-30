%% Numerical Integration Toolkit — Benchmark, Convergence & Discrete Data Demo
% Demonstrates reusable MATLAB implementations of:
%   1. Composite Trapezoidal Rule   (O(h^2))
%   2. Composite Simpson's 1/3 Rule (O(h^4))
%   3. Automated Error Margin Verification against Analytical Integrals
%
% Compatible with MATLAB R2019b+ and GNU Octave 6+.

clear; clc;

fprintf('=========================================================================\n');
fprintf('  MATLAB NUMERICAL INTEGRATION TOOLKIT — AUTOMATED VERIFICATION SUITE\n');
fprintf('=========================================================================\n\n');

%% 1. Analytical Benchmark Suite (N = 20 subintervals, tolerance = 1e-4)
N_bench = 20;
tol = 1e-4;

benchmarks = {
    'Cubic: x^3 - 2x^2 + 3x + 1 on [0, 4]', @(x) x.^3 - 2*x.^2 + 3*x + 1, 0, 4, (4^4/4 - 2*4^3/3 + 3*4^2/2 + 4);
    'Trig:  sin(x) on [0, pi]',             @(x) sin(x),                  0, pi, 2.0;
    'Exp:   exp(x)*cos(x) on [0, pi/2]',    @(x) exp(x).*cos(x),          0, pi/2, 0.5*(exp(pi/2) - 1);
    'Rat:   1/(1 + x^2) on [0, 1]',         @(x) 1 ./ (1 + x.^2),         0, 1, pi/4;
};

fprintf('[PART 1] ANALYTICAL BENCHMARK VERIFICATION (N = %d, rel. tol = %.1e)\n', N_bench, tol);
fprintf('%-38s | %-11s | %-10s | %-6s | %-10s | %-6s\n', ...
    'Benchmark Function', 'Exact', 'Trap Err', 'Pass', 'Simp Err', 'Pass');
fprintf('%s\n', repmat('-', 1, 95));

for k = 1:size(benchmarks, 1)
    lbl   = benchmarks{k, 1};
    fn    = benchmarks{k, 2};
    a     = benchmarks{k, 3};
    b     = benchmarks{k, 4};
    exact = benchmarks{k, 5};

    x = linspace(a, b, N_bench + 1);
    y = fn(x);
    rep = verify_integration_error(x, y, exact, tol, lbl);

    fprintf('%-38s | %11.6f | %10.3e | %-6s | %10.3e | %-6s\n', ...
        lbl, exact, ...
        rep.trapezoidal.abs_error, pass_str(rep.trapezoidal.passed), ...
        rep.simpson.abs_error,     pass_str(rep.simpson.passed));
end

%% 2. Empirical Order-of-Accuracy Study: O(h^2) vs O(h^4)
fprintf('\n[PART 2] CONVERGENCE ORDER VERIFICATION — f(x) = exp(x)*cos(x) on [0, pi/2]\n');
fn_conv = @(x) exp(x) .* cos(x);
exact_conv = 0.5 * (exp(pi/2) - 1);
N_list = [10, 20, 40, 80, 160, 320];

h_vals = zeros(size(N_list));
err_trap = zeros(size(N_list));
err_simp = zeros(size(N_list));

fprintf('%-6s | %-10s | %-12s | %-8s | %-12s | %-8s\n', ...
    'N', 'Step h', 'Trap |Err|', 'Order p', 'Simp |Err|', 'Order p');
fprintf('%s\n', repmat('-', 1, 70));

for i = 1:numel(N_list)
    N = N_list(i);
    x = linspace(0, pi/2, N + 1);
    y = fn_conv(x);
    rep = verify_integration_error(x, y, exact_conv, 1e-6);

    h_vals(i) = (pi/2) / N;
    err_trap(i) = rep.trapezoidal.abs_error;
    err_simp(i) = rep.simpson.abs_error;

    if i == 1
        p_t = NaN;
        p_s = NaN;
    else
        p_t = log(err_trap(i-1) / err_trap(i)) / log(h_vals(i-1) / h_vals(i));
        p_s = log(err_simp(i-1) / err_simp(i)) / log(h_vals(i-1) / h_vals(i));
    end

    fprintf('%-6d | %10.5f | %12.4e | %8.2f | %12.4e | %8.2f\n', ...
        N, h_vals(i), err_trap(i), p_t, err_simp(i), p_s);
end

%% 3. Discrete Experimental Dataset Integration (Velocity -> Total Distance)
fprintf('\n[PART 3] DISCRETE SENSOR DATASET — sample_discrete_data.csv\n');
data_path = fullfile(fileparts(mfilename('fullpath')), 'sample_discrete_data.csv');
raw = readmatrix(data_path);
t_sec = raw(:, 1);
v_ms  = raw(:, 2);

% Analytical ground truth for v(t) = 12*(1 - exp(-0.4*t)) + 1.5*sin(0.6*t) on [0, 10]
exact_distance = 12 * (10 + (exp(-4) - 1) / 0.4) + (1.5 / 0.6) * (1 - cos(6));
rep_data = verify_integration_error(t_sec, v_ms, exact_distance, 1e-4, 'Sensor Velocity Profile');

fprintf('  Samples        : %d points (%d subintervals, h = %.2f s)\n', ...
    numel(t_sec), rep_data.num_intervals, t_sec(2) - t_sec(1));
fprintf('  Analytical Ref : %.6f m\n', rep_data.exact);
fprintf('  Trapezoidal    : %.6f m  (abs err = %.3e, rel = %.4f%%, %s)\n', ...
    rep_data.trapezoidal.approx, rep_data.trapezoidal.abs_error, ...
    rep_data.trapezoidal.rel_error_pct, pass_str(rep_data.trapezoidal.passed));
fprintf('  Simpson''s 1/3  : %.6f m  (abs err = %.3e, rel = %.4f%%, %s)\n', ...
    rep_data.simpson.approx, rep_data.simpson.abs_error, ...
    rep_data.simpson.rel_error_pct, pass_str(rep_data.simpson.passed));
fprintf('  Accuracy Gain  : Simpson''s 1/3 reduced error by %.1fx\n', ...
    rep_data.simpson_improvement_factor);

%% 4. Generate Log-Log Convergence Plot
fig = figure('Visible', 'off', 'Position', [100, 100, 760, 480]);
loglog(h_vals, err_trap, '-o', 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', 'Trapezoidal Rule — O(h^2)');
hold on;
loglog(h_vals, err_simp, '-s', 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', 'Simpson''s 1/3 Rule — O(h^4)');
grid on;
set(gca, 'XDir', 'reverse');
xlabel('Step Size h (decreasing right ->)');
ylabel('Absolute Integration Error |I_{exact} - I_{approx}|');
title('Convergence Rate Comparison: Trapezoidal O(h^2) vs. Simpson''s 1/3 O(h^4)');
legend('Location', 'southwest');

out_dir = fullfile(fileparts(mfilename('fullpath')), 'outputs');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
saveas(fig, fullfile(out_dir, 'integration_convergence.png'));
close(fig);
fprintf('\nSaved convergence plot to outputs/integration_convergence.png\n');

function s = pass_str(flag)
    if flag
        s = 'PASS';
    else
        s = 'FAIL';
    end
end
