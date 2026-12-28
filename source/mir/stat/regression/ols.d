/++
Ordinary least squares coefficient estimation.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.ols;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.types: Element;
import mir.stat.regression.errors: RegressionStatus, RegressionResult;
import mir.stat.regression.internal.ols: compatibleOls, OlsDimensions, validate, solve;

/// Whether to fit a constant term. No attempt is made to detect a constant predictor.
enum Intercept
{
    /// Estimate a constant and return it before the slopes.
    include,
    /// Fit through the origin.
    exclude
}

/++
Estimate ordinary least squares coefficients with column-pivoted Householder QR.
Only the coefficients are retained. The inputs are preserved.

Params:
    intercept = Include a constant term by default. Use `Intercept.exclude`
        to omit it.
    x = Real matrix with predictors in rows and observations in columns.
        A vector supplies a single predictor. Transpose an observations-by-predictors
        matrix explicitly. A zero-row matrix fits a constant alone.
    y = Response vector with one entry per observation. Both inputs must
        have the same element type, `float`, `double` or `real`.
    tolerance = Relative rank tolerance, at least zero and below one.
        The default (-1) uses the number of coefficients times machine
        epsilon. Zero tests for exact zeros on the computed diagonal.
        A positive tolerance must remain positive and below one in the
        input precision.

The design must have full column rank and at least as many observations
as coefficients. With a constant, tightly clustered values of the same
sign are shifted to reduce loss of precision. Predictors are scaled by
powers of two before pivoting. Rank is estimated on this transformed design
using the reciprocal condition of leading triangular blocks.

Returns: A GC-owned contiguous vector in original units, with the optional
    intercept first and slopes in input row order.
Throws: `RegressionException` for invalid input, deficient rank or numerical
    failure, including underflow that loses predictor information during
    scaling or a nonzero slope that rounds to zero in its original units.
    Exceptions from computed inputs propagate.
+/
auto ordinaryLeastSquaresCoefficients(Intercept intercept = Intercept.include, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (compatibleOls!(X, Y))
{
    return tryOrdinaryLeastSquaresCoefficients!intercept(x, y, tolerance).orThrow();
}

/// Short name for ordinaryLeastSquaresCoefficients.
alias olsCoefficients = ordinaryLeastSquaresCoefficients;

/++
Checked counterpart to `ordinaryLeastSquaresCoefficients`. On failure
`status` describes the error and `value` is an empty slice. Exceptions
from input evaluation and allocation failures propagate.
+/
auto tryOrdinaryLeastSquaresCoefficients(Intercept intercept = Intercept.include, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (compatibleOls!(X, Y))
{
    import mir.stat.internal.linearAlgebra.allocation: Allocation, allocate, AllocatedSlice;
    import mir.ndslice.slice: toSlice;

    alias T = Element!Y;
    alias Result = RegressionResult!(AllocatedSlice!(Allocation.gc, T, 1));
    enum constant = intercept == Intercept.include;
    OlsDimensions dims;
    T threshold;
    // Keep both descriptors (and any slice owners) stable across lazy
    // input evaluation. Validate the views that the solver actually reads.
    auto predictors = x.toSlice;
    auto response = y.toSlice;
    auto status = validate!constant(predictors, response, tolerance, dims, threshold);
    if (status != RegressionStatus.success) return Result(status);
    int unused;
    auto beta = allocate!(Allocation.gc, T)(unused, [dims.coefficients]);
    auto work = allocate!(Allocation.gc, T)(unused, [dims.workspace]);
    auto order = allocate!(Allocation.gc, size_t)(unused, [dims.coefficients]);
    status = solve!constant(predictors, response, dims, threshold, beta.field, work.field, order.field);
    if (status != RegressionStatus.success) return Result(status);
    return Result(status, beta);
}

/// Short name for tryOrdinaryLeastSquaresCoefficients.
alias tryOlsCoefficients = tryOrdinaryLeastSquaresCoefficients;

/// Fit a plane with a constant. Each predictor occupies one row.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.regression;
    import std.math: fabs;
    const double[8] x = [0, 1, 0, 1, 0, 0, 1, 1];
    const double[4] y = [2, 5, 1, 4];
    auto beta = olsCoefficients(x[].sliced(2, 4), y[]);
    assert(beta.length == 3);
    assert(fabs(beta[0] - 2) < 1e-14);
    assert(fabs(beta[1] - 3) < 1e-14);
    assert(fabs(beta[2] + 1) < 1e-14);
}

/// Fit through the origin and inspect the status before accessing the slope.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    double[3] x = [1, 2, 3], y = [2, 4, 6];
    auto result = tryOlsCoefficients!(Intercept.exclude)(x[], y[]);
    assert(result.status == RegressionStatus.success);
    assert(result.value.length == 1 && fabs(result.value[0] - 2) < 1e-14);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed, reversed;
    import mir.ndslice.topology: universal, map;
    import std.math: fabs;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // The last predictor has the larger remaining norm. Check that
        // solving restores the original input order, signs and units.
        T[10] data = [0, -8, 1, 8, 0, -8, 0, 8, 0, 0];
        T[5] y = [5, 3, 5, 1, 3];
        const original = data;
        const saved = y;
        auto x = data[].sliced(5, 2).universal.transposed;
        const result = tryOlsCoefficients(x, y[]);
        assert(result.status == RegressionStatus.success);
        assert(data == original && y == saved);
        auto computed = x.reversed!1.map!"a * 2";
        auto beta = ordinaryLeastSquaresCoefficients(computed, y[].sliced.universal.reversed);
        assert(data == original && y == saved);
        data[] = T.nan;
        y[] = T.nan;
        const T[3] expected = [3, 2, -0.25];
        foreach (i; 0 .. 3)
        {
            assert(fabs(result.value[i] - expected[i]) < 64 * T.epsilon);
            assert(fabs(beta[i] - (i ? expected[i] / 2 : expected[i])) < 64 * T.epsilon);
        }

        const T[3] samples = [1, 5, 3];
        const empty = data[0 .. 0].sliced(0, 3);
        auto mean = tryOlsCoefficients(empty, samples[]).orThrow();
        assert(mean.length == 1 && fabs(mean[0] - 3) < 16 * T.epsilon);
        assert(tryOlsCoefficients!(Intercept.exclude)(empty, samples[]).status ==
            RegressionStatus.invalidDimensions);
        // Exactly determined systems still have a unique solution.
        T[2] z = [0, 2];
        auto line = olsCoefficients(z[], samples[0 .. 2]);
        assert(fabs(line[0] - 1) < 16 * T.epsilon && fabs(line[1] - 2) < 16 * T.epsilon);
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs, ldexp;
    // A common offset leaves very little variation in the original units.
    const double[5] x = [1e12, 1e12 + 1, 1e12 + 2, 1e12 + 3, 1e12 + 4];
    const double[5] y = [1, 4, 7, 10, 13];
    auto beta = olsCoefficients(x[], y[]);
    assert(fabs(beta[1] - 3) < 1e-14);
    assert(fabs(beta[0] - (1 - 3e12)) < 0.01);

    // The original column scales differ by more than double.max.
    double a = ldexp(1.0, -600), b = ldexp(1.0, 600);
    double[6] design = [a, 0, 0, 0, b, 0];
    double[3] response = [2, -3, 0];
    auto slopes = olsCoefficients!(Intercept.exclude)(design[].sliced(2, 3), response[]);
    assert(slopes[0] == 2 / a && slopes[1] == -3 / b);

    // Scaling the response by its maximum alone would erase its first entry.
    const u = ldexp(1.0, -100), v = ldexp(1.0, 1000);
    double[4] diagonal = [u, 0, 0, v];
    double[2] wide = [u, v];
    auto exact = olsCoefficients!(Intercept.exclude)(diagonal[].sliced(2, 2), wide[]);
    assert(exact[0] == 1 && exact[1] == 1);

    // Losing the off-diagonal u during scaling would change the second
    // slope from 1 to 2 despite the original system being nonsingular.
    double[4] triangular = [v, u, 0, u];
    double[2] rhs = [v, 2 * u];
    auto lost = tryOlsCoefficients!(Intercept.exclude)(triangular[].sliced(2, 2), rhs[]);
    assert(lost.status == RegressionStatus.numericalFailure && !lost.value.length);

    // The product of the slope and predictor offset exceeds double.max.
    const m = double.max / 16;
    double[3] shifted = [2, 2.5, 3], large = [5*m, 10*m, 15*m];
    auto line = olsCoefficients(shifted[], large[]);
    assert(fabs(line[0]/m + 15) < 1e-13 && fabs(line[1]/m - 10) < 1e-13);

    // The nonzero slope 2^-1200 is unrepresentable in the original units.
    const w = ldexp(1.0, -200);
    double[3] huge = [v, 1.5*v, 2*v], small = [w, 1.5*w, 2*w];
    assert(tryOlsCoefficients(huge[], small[]).status == RegressionStatus.numericalFailure);

    double[6] near = [1, 0, 0, 1, 1e-8, 0];
    assert(tryOlsCoefficients!(Intercept.exclude)(near[].sliced(2, 3), response[], 1e-7).status ==
        RegressionStatus.rankDeficient);
    assert(tryOlsCoefficients!(Intercept.exclude)(near[].sliced(2, 3), response[], 1e-10).status ==
        RegressionStatus.success);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression.errors: RegressionException;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.exception: assertThrown;
    alias S = RegressionStatus;

    void check(scope double[] x, scope double[] y, S expected, real tolerance = -1)
    {
        auto result = tryOrdinaryLeastSquaresCoefficients(x, y, tolerance);
        assert(result.status == expected && !result.value.length);
        foreach (unwrap; [false, true])
        {
            try
            {
                auto ignored = unwrap ? result.orThrow() : olsCoefficients(x, y, tolerance);
                assert(0);
            }
            catch (RegressionException e) assert(e.status == expected);
        }
    }
    double[3] x = [1, 1, 1], y = [1, 2, 3];
    check(x[], y[0 .. 2], S.invalidDimensions);
    check(x[0 .. 1], y[0 .. 1], S.insufficientObservations);
    check(x[], y[], S.rankDeficient);
    foreach (t; [-0.5, 1.0, double.nan, double.infinity])
        check(x[], y[], S.invalidTolerance, t);
    x[1] = double.infinity;
    check(x[], y[], S.nonfiniteInput);
    x[1] = 2;
    y[2] = double.nan;
    check(x[], y[], S.nonfiniteInput);
    y[2] = 3;
    double[6] duplicate = [1, 2, 3, 1, 2, 3];
    assert(tryOlsCoefficients(duplicate[].sliced(2, 3), y[]).status == S.rankDeficient);
    double[1] tiny = [double.min_normal * double.epsilon];
    assert(tryOlsCoefficients!(Intercept.exclude)(tiny[], y[0 .. 1]).status == S.numericalFailure);
    double[2] narrow = [0, tiny[0]];
    check(narrow[], y[0 .. 2], S.numericalFailure);

    RegressionResult!(double[]) empty;
    assert(empty.status == S.uninitialized);
    try
    {
        cast(void) empty.orThrow();
        assert(0);
    }
    catch (RegressionException e) assert(e.status == S.uninitialized);

    double fail(double) { throw new Exception("computed predictor"); }
    assertThrown!Exception(cast(void) tryOlsCoefficients(x[].sliced.map!fail, y[]));
    static assert(!__traits(compiles, olsCoefficients(x[], [1f, 2f, 3f])));
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.math: fabs;
    double[] x = [0, 1, 2], y = [1, 3, 5];
    double evaluate(double v) @safe
    {
        y = null;
        return v;
    }
    auto beta = olsCoefficients(x.sliced.map!evaluate, y);
    assert(y is null);
    assert(fabs(beta[0] - 1) < 1e-14 && fabs(beta[1] - 2) < 1e-14);

    // A convertible vector need not expose a length of its own.
    import mir.ndslice.allocation: rcslice;
    static struct Response
    {
        double[] values;
        auto moveToSlice() @safe { return values.sliced; }
    }
    const owned = x.sliced.rcslice;
    beta = olsCoefficients(owned, Response([1, 3, 5]));
    assert(fabs(beta[0] - 1) < 1e-14 && fabs(beta[1] - 2) < 1e-14);
}
