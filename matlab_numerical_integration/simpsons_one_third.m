function I = simpsons_one_third(x, y)
%SIMPSONS_ONE_THIRD Approximate the definite integral of discrete data (x, y)
%using the Composite Simpson's 1/3 Rule.
%
%   I = simpsons_one_third(x, y)
%   Requires uniformly spaced x and an even number of subintervals (N = length(x) - 1).

    if length(x) ~= length(y) || length(x) < 3
        error('x and y must be vectors of the same length (>= 3 points).');
    end

    x = x(:);
    y = y(:);
    N = length(x) - 1;

    if mod(N, 2) ~= 0
        error('Simpson''s 1/3 Rule requires an even number of subintervals (odd number of points).');
    end

    dx = diff(x);
    h = mean(dx);
    if max(abs(dx - h)) > 1e-9
        error('Simpson''s 1/3 Rule requires uniformly spaced x values.');
    end

    % Formula: (h / 3) * [y_0 + 4*(odd points) + 2*(even interior points) + y_N]
    I = (h / 3) * (y(1) + 4 * sum(y(2:2:end-1)) + 2 * sum(y(3:2:end-2)) + y(end));
end
