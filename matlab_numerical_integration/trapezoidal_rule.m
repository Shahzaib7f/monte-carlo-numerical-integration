function [I, info] = trapezoidal_rule(x, y)
%TRAPEZOIDAL_RULE Approximate a definite integral from discrete data (x, y)
%using the Composite Trapezoidal Rule.
%
%   [I, info] = TRAPEZOIDAL_RULE(x, y) computes the definite integral of a
%   discrete dataset y = f(x) over [x(1), x(end)]. Supports both uniform
%   and non-uniform grid spacing.
%
%   Formula (general spacing):
%       I = sum_{i=1}^{N} (x(i+1) - x(i)) * (y(i) + y(i+1)) / 2
%
%   Theoretical truncation error (uniform step h, f in C^2[a, b]):
%       E_T = -((b - a) / 12) * h^2 * f''(xi) = O(h^2)
%
%   Inputs:
%       x - Numeric vector of strictly increasing sample locations (length >= 2)
%       y - Numeric vector of function values matching length(x)
%
%   Outputs:
%       I    - Scalar definite integral approximation
%       info - Struct with grid metadata (method, num_intervals, is_uniform, h_min, h_max)

    validate_xy_inputs(x, y);
    x = double(x(:));
    y = double(y(:));

    dx = diff(x);
    I = sum(0.5 .* dx .* (y(1:end-1) + y(2:end)));

    h_min = min(dx);
    h_max = max(dx);
    is_uniform = (h_max - h_min) <= 1e-9 * max(1.0, abs(h_max));

    info = struct( ...
        'method', 'Composite Trapezoidal Rule', ...
        'num_intervals', numel(dx), ...
        'is_uniform', is_uniform, ...
        'h_min', h_min, ...
        'h_max', h_max, ...
        'theoretical_order', 2 ...
    );
end

function validate_xy_inputs(x, y)
    if ~isnumeric(x) || ~isnumeric(y) || ~isvector(x) || ~isvector(y)
        error('trapezoidal_rule:InvalidInput', 'Inputs x and y must be numeric vectors.');
    end
    if numel(x) ~= numel(y)
        error('trapezoidal_rule:LengthMismatch', 'Vectors x and y must have the same length.');
    end
    if numel(x) < 2
        error('trapezoidal_rule:TooFewPoints', 'At least 2 data points are required.');
    end
    if any(~isfinite(x)) || any(~isfinite(y))
        error('trapezoidal_rule:NonFiniteValues', 'Inputs x and y must contain only finite values.');
    end
    if any(diff(double(x(:))) <= 0)
        error('trapezoidal_rule:NonMonotonicX', 'Input vector x must be strictly increasing.');
    end
end
