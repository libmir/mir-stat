/++
Fitted ordinary least squares models.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.fit;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.internal.linearAlgebra.types: Element, isObservationSelection, observationColumns;
import mir.stat.regression.errors: RegressionStatus, RegressionResult;
import mir.stat.regression.ols: Intercept;
import mir.stat.regression.internal.formula: OlsSpec;
import mir.stat.regression.internal.ols: compatibleOls, OlsDimensions, validate, solve;
import mir.stat.regression.internal.fit: FitState, layout;

/// Select the information retained after fitting, independently of allocation.
enum OlsStorage
{
    /// Coefficients, transformations, triangular factor, permutation and statistics.
    compact,
    /// Also retain residuals and fitted values. This is the default.
    standard,
    /// Also retain predictors, response and Householder reflectors.
    comprehensive
}

private template Options(alias spec, OlsStorage storage)
{
    static if (is(typeof(spec) == OlsStorage))
    {
        alias formula = OlsSpec!(Intercept.include);
        enum policy = spec;
        enum valid = storage == OlsStorage.standard && policy <= OlsStorage.max;
    }
    else
    {
        alias formula = OlsSpec!spec;
        enum policy = storage;
        enum valid = formula.valid && storage <= OlsStorage.max;
    }
}

/++
A full-rank ordinary least squares fit. Read-only slices share the model's
storage. GC-owned fits remain valid independently of the original inputs.
With k coefficients and n observations, compact storage uses O(k²) space,
standard O(k² + n), and comprehensive O(nk + k²). No dense Q is formed.

With an intercept, total variation is centered and the intercept is excluded
from the explained variation. Without an intercept both use the uncentered
convention. An undefined statistic returns NaN without invalidating the fit.
+/
struct OlsFit(T, OlsStorage retention = OlsStorage.standard, Allocation allocation = Allocation.gc)
{
    /// Compile-time storage policy.
    enum storage = retention;
    private enum vectors = retention != OlsStorage.compact;
    private enum full = retention == OlsStorage.comprehensive;
    private FitState!(T, vectors, full) state;
    private AllocatedSlice!(allocation, T, 1) values;
    private AllocatedSlice!(allocation, size_t, 1) order;

    /// Number of observations used for estimation.
    @property size_t observations() const { return state.layout.dims.observations; }
    /// Number of predictors, excluding the optional intercept.
    @property size_t predictors() const { return rank - hasIntercept; }
    /// Numerical rank. Rank-deficient designs currently fail estimation.
    @property size_t rank() const { return state.layout.dims.coefficients; }
    /// Whether the model includes a constant.
    @property bool hasIntercept() const { return state.hasIntercept; }
    /// Observations minus numerical rank.
    @property size_t residualDegreesOfFreedom() const { return observations - rank; }
    /// Coefficients in original units and predictor order, intercept first if present.
    @property auto coefficients() const { return values.lightConst[0 .. rank]; }
    /// Original coefficient indices in QR pivot order.
    @property auto permutation() const { return order.lightConst; }

    private auto matrix(size_t start, size_t rows, size_t cols) const
    {
        import mir.ndslice.topology: reshape;
        int error;
        auto view = values.lightConst[start .. start + rows*cols].reshape(
            [cast(ptrdiff_t) rows, cast(ptrdiff_t) cols], error);
        assert(!error);
        return view;
    }

    /// Offsets subtracted from predictors before QR, in coefficient order.
    /// The implicit intercept has offset zero and divisor one.
    @property auto offsets() const { return values.lightConst[2*rank .. 3*rank]; }
    /// Divisors applied after shifting predictors, in coefficient order.
    @property auto divisors() const { return values.lightConst[3*rank .. 4*rank]; }

    /// Upper triangular R of the shifted, scaled design in pivot order.
    @property auto triangularFactor() const
    {
        import mir.ndslice.dynamic: transposed;
        import mir.ndslice.topology: universal;
        import mir.stat.internal.linearAlgebra.views: triangularView;
        auto a = matrix(4*rank, rank, full ? observations : rank);
        return triangularView(a.universal.transposed[0 .. rank, 0 .. rank]);
    }

    static if (vectors)
    {
        /// Observed minus fitted responses, computed from orthogonal residual coordinates.
        @property auto residuals() const
        {
            const start = state.layout.vectors;
            return values.lightConst[start .. start + observations];
        }
        /// Least squares projection in observation order.
        @property auto fittedValues() const
        {
            const start = state.layout.vectors + observations;
            return values.lightConst[start .. state.layout.weights];
        }
    }
    static if (full)
    {
        /// Compact QR storage, with reflector tails below R.
        @property auto factorStorage() const
        {
            import mir.ndslice.dynamic: transposed;
            import mir.ndslice.topology: universal;
            return matrix(4*rank, rank, observations).universal.transposed;
        }
        /// One Householder weight per coefficient.
        @property auto reflectorWeights() const
        {
            return values.lightConst[state.layout.weights .. state.layout.data];
        }

        /// Original predictor rows, excluding the implicit intercept.
        @property auto design() const
        {
            return matrix(state.layout.data, predictors + 1, observations)[0 .. predictors, 0 .. $];
        }
        /// Original responses in observation order.
        @property auto response() const
        {
            return values.lightConst[state.layout.result - observations .. state.layout.result];
        }
    }

    /// Sum of squared residuals.
    @property T residualSumOfSquares() const { return state.residual.squared; }
    /// Sum of squared fitted deviations from the mean, or zero baseline without a constant.
    @property T explainedSumOfSquares() const { return state.explained.squared; }
    /// Total sum of squares from the orthogonal decomposition.
    @property T totalSumOfSquares() const { return explainedSumOfSquares + residualSumOfSquares; }
    /// Residual sum of squares per residual degree of freedom, NaN when saturated.
    @property T residualVariance() const
    {
        return state.residual.residualScale(residualDegreesOfFreedom, true);
    }
    /// Square root of the residual variance, evaluated without first squaring the norm.
    @property T residualStandardError() const
    {
        return state.residual.residualScale(residualDegreesOfFreedom, false);
    }
    /// Explained fraction of total variation. NaN when total variation is zero.
    @property T rSquared() const { return state.explained.share(state.residual); }
    /// One minus the residual to total mean square ratio. NaN when saturated.
    @property T adjustedRSquared() const
    {
        const df = residualDegreesOfFreedom;
        if (!df) return T.nan;
        return 1 - state.residual.share(state.explained) * (observations - hasIntercept) / df;
    }
}

/++
Fit an ordinary least squares model using the same pivoted QR solve and
rank tolerance as `olsCoefficients`. Predictors occupy rows and observations
occupy columns. A vector supplies one predictor. Use `byDim!0` for observations
in rows. An intercept is included by default.

Params:
    spec = An Intercept option, compile-time formula or OlsStorage policy.
    storage = Information to retain when the first argument specifies the model.
    x = Predictor matrix, single predictor, or rectangular observation selection.
    y = Response vector with the same floating-point type as x.
    tolerance = Relative rank tolerance as for `olsCoefficients`.

Returns: A GC-owned OlsFit, independent of the inputs.
Throws: RegressionException for validation, rank or numerical failure.
    Exceptions from input evaluation propagate.
+/
auto ordinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage).valid && compatibleOls!(X, Y))
{
    return tryOrdinaryLeastSquares!(spec, storage)(x, y, tolerance).orThrow();
}

/// Short name for ordinaryLeastSquares.
alias ols = ordinaryLeastSquares;

/// Checked fit. Inspect status before accessing the fitted value.
auto tryOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage).valid && compatibleOls!(X, Y))
{
    import mir.stat.internal.linearAlgebra.allocation: allocate;
    import mir.ndslice.slice: toSlice;
    alias Opt = Options!(spec, storage);
    alias T = Element!Y;
    alias Fit = OlsFit!(T, Opt.policy);
    alias Result = RegressionResult!Fit;
    enum constant = Opt.formula.constant;
    static if (isObservationSelection!X) auto predictors = observationColumns(x);
    else auto predictors = x.toSlice;
    auto response = y.toSlice;
    OlsDimensions dims;
    T threshold;
    auto status = validate!(constant, Opt.formula.only)(predictors, response, tolerance, dims, threshold);
    if (status != RegressionStatus.success) return Result(status);

    Fit fit;
    status = layout!(T, Fit.vectors, Fit.full)(dims, constant, fit.state.layout);
    if (status != RegressionStatus.success) return Result(status);
    int unused;
    fit.values = allocate!(Allocation.gc, T)(unused, [fit.state.layout.result]);
    fit.order = allocate!(Allocation.gc, size_t)(unused, [dims.coefficients]);
    auto work = allocate!(Allocation.gc, T)(unused, [fit.state.layout.work]);
    status = solve!constant(predictors, response, dims, threshold, fit.values.field,
        work.field, fit.order.field, fit.state);
    if (status != RegressionStatus.success) return Result(status);
    return Result(status, fit);
}

/// Short name for tryOrdinaryLeastSquares.
alias tryOls = tryOrdinaryLeastSquares;

/// Fit a line, inspect the residuals and reuse the fitted statistics.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    const double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols(x[], y[]);
    assert(fit.coefficients == olsCoefficients(x[], y[]));
    assert(fabs(fit.residuals[1] + 2) < 1e-14);
    assert(fabs(fit.fittedValues[1] - 3) < 1e-14);
    assert(fabs(fit.rSquared - 4.0 / 7) < 1e-14);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto compact = ols!(OlsStorage.compact)(x[], y[]);
    static assert(!__traits(compiles, compact.residuals));
    static assert(!__traits(compiles, compact.design));
    static assert(!__traits(compiles, { compact.coefficients[0] = 1; }));
    auto full = ols!("~ .", OlsStorage.comprehensive)(x[], y[]);
    assert(full.rank == 2 && full.observations == 3 && full.predictors == 1);
    assert(full.hasIntercept && full.residualDegreesOfFreedom == 1);
    assert(full.coefficients == compact.coefficients);
    assert(full.permutation[0] == 0);
    assert(fabs(full.residualSumOfSquares - 6) < 1e-13);
    assert(fabs(full.explainedSumOfSquares - 8) < 1e-13);
    assert(fabs(full.totalSumOfSquares - 14) < 1e-13);
    assert(fabs(full.residualVariance - 6) < 1e-13);
    assert(fabs(full.residualStandardError - 2.449489742783178) < 1e-13);
    assert(fabs(full.adjustedRSquared - 1.0 / 7) < 1e-13);
    x[] = 42;
    y[] = 42;
    assert(full.design[0, 0] == -1 && full.response[0] == 2);
    assert(tryOls(x[], y[]).status == RegressionStatus.rankDeficient);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: fabs, isNaN, ldexp, sqrt;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        enum tol = 64 * T.epsilon;
        const T[3] x = [1, 0, 0], y = [3, 4, 0];
        auto zero = ols!"~ . - 1"(x[], y[]);
        assert(!zero.hasIntercept && zero.rank == 1);
        assert(fabs(zero.rSquared - 0.36) < tol);
        assert(fabs(zero.adjustedRSquared - 0.04) < tol);
        assert(zero.totalSumOfSquares == 25);
        assert(zero.residualVariance == 8);
        auto mean = ols!("~ 1", OlsStorage.comprehensive)(x[], y[]);
        assert(mean.design.length == 0 && mean.predictors == 0 && mean.rSquared == 0);
        assert(mean.adjustedRSquared == 0 && mean.explainedSumOfSquares == 0);
        assert(fabs(mean.coefficients[0] - 7.0 / 3) < tol);
        const T[3] same = [7, 7, 7];
        auto flat = ols(x[], same[]);
        assert(isNaN(flat.rSquared) && isNaN(flat.adjustedRSquared));
        assert(flat.residualVariance == 0 && flat.totalSumOfSquares == 0);
        auto saturated = ols(x[0 .. 2], y[0 .. 2]);
        assert(saturated.residualDegreesOfFreedom == 0 && saturated.rSquared == 1);
        assert(isNaN(saturated.residualVariance) && isNaN(saturated.residualStandardError));
        assert(isNaN(saturated.adjustedRSquared));
        assert(saturated.residualSumOfSquares == 0);
        foreach (e; [T.min_exp + 8, T.max_exp - 8])
        {
            const a = ldexp(T(1), e);
            T[3] wide = [3*a, 4*a, 0];
            auto fit = ols!(Intercept.exclude, OlsStorage.compact)(x[], wide[]);
            assert(fabs(fit.rSquared - 0.36) < tol);
            assert(fabs(fit.residualStandardError/a - sqrt(T(8))) < tol);
        }
    }}
    const double[8] rows = [1, 1, 0, 0, 0, 0, 0, 1];
    const double[4] y = [6, 1, 1, 4];
    auto x = rows[].sliced(4, 2).byDim!0;
    auto full = ols!(OlsStorage.comprehensive)(x, y[]);
    auto compact = ols!(OlsStorage.compact)(x, y[]);
    assert(full.permutation[1] == 2 && compact.permutation == full.permutation);
    assert(full.reflectorWeights.length == 3 && full.factorStorage.length == 4);
    foreach (i; 0 .. 3)
    {
        assert(full.offsets[i] == 0 && full.divisors[i] == 1);
        foreach (j; 0 .. 3)
        {
            const r = compact.triangularFactor[i, j];
            assert(r == full.triangularFactor[i, j]);
            assert(r == (i > j ? 0 : full.factorStorage[i, j]));
        }
    }
    assert(tryOls(x, y[1 .. $]).status == RegressionStatus.invalidDimensions);
    static assert(!__traits(compiles, ols!"~ age"(x, y[])));
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: fabs, isInfinity;
    // The norm overflows, but the residual standard error fits.
    const m = double.max * 0.75;
    double[4] x = [1, 0, 0, 0], y = [double.min_normal, m, m, m];
    auto fit = ols!(Intercept.exclude)(x[], y[]);
    assert(isInfinity(fit.residualSumOfSquares));
    assert(fabs(fit.residualStandardError / m - 1) < 1e-14);

    // The first fitted value would be 1.2 times double.max.
    double[3] a = [2, 1, 0], b = [double.max, double.max, 0];
    auto failed = tryOls!(Intercept.exclude)(a[], b[]);
    assert(failed.status == RegressionStatus.numericalFailure);
    assert(tryOls!(Intercept.exclude, OlsStorage.compact)(a[], b[]).status ==
        RegressionStatus.success);
}
