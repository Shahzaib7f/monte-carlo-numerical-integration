function [I, info] = simpsons_one_third(x, y, allowOddFallback)
%SIMPSONS_ONE_THIRD Approximate a definite integral from discrete data (x, y)
%using the Composite Simpson's 1/3 Rule.
%
%   [I, info] = SIMPSONS_ONE_THIRD(x, y) computes the definite integral of a
%   uniformly spaced discrete dataset y = f(x) with an EVEN number of
%   subintervals N = length(x) - 1 >= 2.
%
%   [I, info] = SIMPSONS_ONE_THIRD(x, y, true) enables automatic hybrid
%   handling when N is odd: Simpson's 1/3 is applied on the first N - 3
%   subintervals and Simpson's 3/8 Rule on the final 3 subintervals (keeping
%   O(h^4) accuracy when N >= 3), or Trapezoidal Rule if N == 1.
%
%   Formula (even N, uniform step h):
%       I = (h / 3) * [ y_0 + 4*sum(y_odd) + 2*sum(y_even_interior) + y_N ]
%
%   Theoretical truncation error (f in C^4[a, b]):
%       E_S = -((b - a) / 180) * h^4 * f''''(xi) = O(h^4)
%
%   Inputs:
%       x                - Strictly increasing uniformly spaced numeric vector
%       y                - Numeric vector of function values matching length(x)
%       allowOddFallback - Optional logical flag (default: false)
%
%   Outputs:
%       I    - Scalar definite integral approximation
%       info - Struct with grid metadata and method details

    if nargin < 3
        allowOddFallback = false;
    end

    validate_simpson_inputs(x, y);
    x = double(x(:));
    y = double(y(:));

    dx = diff(x);
    N = numel(dx);
    h = mean(dx);

    % Verify uniform spacing
    if max(abs(dx - h)) > 1e-9 * max(1.0, abs(h))
        error('simpsons_one_third:NonUniformGrid', ...
            'Simpson''s 1/3 Rule requires uniformly spaced x values (max spacing deviation = %.3e).', ...
            max(abs(dx - h)));
    end

    used_hybrid = false;

    if mod(N, 2) == 0
        % Standard Composite Simpson's 1/3 Rule (1-based MATLAB indexing):
        % y(1) = y_0, y(2:2:end-1) = odd indices, y(3:2:end-2) = interior even indices, y(end) = y_N
        I = (h / 3.0) * ( ...
            y(1) ...
            + 4.0 * sum(y(2:2:end-1)) ...
            + 2.0 * sum(y(3:2:end-2)) ...
            + y(end) ...
        );
        method_label = 'Composite Simpson''s 1/3 Rule';
    else
        if ~allowOddFallback
            error('simpsons_one_third:OddSubintervals', ...
                ['Composite Simpson''s 1/3 Rule requires an even number of subintervals ' ...
                 '(got N = %d). Pass allowOddFallback = true to use hybrid 1/3 + 3/8 integration.'], N);
        end

        used_hybrid = true;
        if N == 1
            I = 0.5 * h * (y(1) + y(2));
            method_label = 'Trapezoidal Fallback (N = 1)';
        else
            % Apply Simpson's 1/3 on first N - 3 subintervals (if N > 3)
            I_13 = 0.0;
            if N > 3
                y_sub = y(1:end-3);
                I_13 = (h / 3.0) * ( ...
                    y_sub(1) ...
                    + 4.0 * sum(y_sub(2:2:end-1)) ...
                    + 2.0 * sum(y_sub(3:2:end-2)) ...
                    + y_sub(end) ...
                );
            end
            % Apply Simpson's 3/8 Rule on last 3 subintervals to preserve O(h^4) accuracy
            I_38 = (3.0 * h / 8.0) * (y(end-3) + 3.0 * y(end-2) + 3.0 * y(end-1) + y(end));
            I = I_13 + I_38;
            method_label = 'Hybrid Simpson''s 1/3 + 3/8 Rule';
        end
    end

    info = struct( ...
        'method', method_label, ...
        'num_intervals', N, ...
        'step_size', h, ...
        'used_hybrid_odd_handling', used_hybrid, ...
        'theoretical_order', 4 ...
    );
end

function validate_simpson_inputs(x, y)
    if ~isnumeric(x) || ~isnumeric(y) || ~isvector(x) || ~isvector(y)
        error('simpsons_one_third:InvalidInput', 'Inputs x and y must be numeric vectors.');
    end
    if numel(x) ~= numel(y)
        error('simpsons_one_third:LengthMismatch', 'Vectors x and y must have the same length.');
    end
    if numel(x) < 3
        error('simpsons_one_third:TooFewPoints', 'At least 3 data points (2 subintervals) are required.');
    end
    if any(~isfinite(x)) || any(~isfinite(y))
        error('simpsons_one_third:NonFiniteValues', 'Inputs x and y must contain only finite values.');
    end
    if any(diff(double(x(:))) <= 0)
        error('simpsons_one_third:NonMonotonicX', 'Input vector x must be strictly increasing.');
    end
end
