function I = trapezoidal_rule(x, y)
%TRAPEZOIDAL_RULE Approximate the definite integral of discrete data (x, y)
%using the Composite Trapezoidal Rule.
%
%   I = trapezoidal_rule(x, y)
%   Works for both uniform and non-uniform spacing.

    if length(x) ~= length(y) || length(x) < 2
        error('x and y must be vectors of the same length (>= 2 points).');
    end

    x = x(:);
    y = y(:);

    % Sum the areas of each trapezoid: (x_{i+1} - x_i) * (y_i + y_{i+1}) / 2
    dx = diff(x);
    I = sum(0.5 .* dx .* (y(1:end-1) + y(2:end)));
end
