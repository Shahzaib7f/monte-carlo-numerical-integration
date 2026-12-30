function result = verify_integration(x, y, exact_value, tolerance)
%VERIFY_INTEGRATION Compare Trapezoidal and Simpson's 1/3 Rules against an
%analytical (exact) integral and check whether errors meet the tolerance.
%
%   result = verify_integration(x, y, exact_value, tolerance)

    if nargin < 4
        tolerance = 1e-3;  % Default relative error tolerance (0.1%)
    end

    I_trap = trapezoidal_rule(x, y);
    I_simp = simpsons_one_third(x, y);

    trap_abs_err = abs(exact_value - I_trap);
    simp_abs_err = abs(exact_value - I_simp);

    trap_rel_err = trap_abs_err / abs(exact_value);
    simp_rel_err = simp_abs_err / abs(exact_value);

    result.exact = exact_value;
    result.trap_approx = I_trap;
    result.trap_abs_err = trap_abs_err;
    result.trap_rel_pct = trap_rel_err * 100;
    result.trap_pass = trap_rel_err <= tolerance;

    result.simp_approx = I_simp;
    result.simp_abs_err = simp_abs_err;
    result.simp_rel_pct = simp_rel_err * 100;
    result.simp_pass = simp_rel_err <= tolerance;
end
