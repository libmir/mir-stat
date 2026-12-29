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
import mir.stat.regression.ols: Intercept, regressionBuffer;
import mir.stat.regression.internal.formula: OlsSpec;
import mir.stat.regression.internal.ols: compatibleOls, OlsDimensions, validate, validateBuffers, solve;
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
    import std.traits: Unqual;
    static if (is(typeof(spec)) && is(Unqual!(typeof(spec)) == OlsStorage))
    {
        alias formula = OlsSpec!(Intercept.include);
        enum policy = spec;
        enum valid = storage == OlsStorage.standard && policy >= OlsStorage.min && policy <= OlsStorage.max;
    }
    else
    {
        alias formula = OlsSpec!spec;
        enum policy = storage;
        enum valid = formula.valid && storage >= OlsStorage.min && storage <= OlsStorage.max;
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
    @property T totalSumOfSquares() const { return state.explained.combined(state.residual, false); }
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
    @property T rSquared() const { return state.explained.combined(state.residual, true); }
    /// One minus the residual to total mean square ratio. NaN when saturated.
    @property T adjustedRSquared() const
    {
        const df = residualDegreesOfFreedom;
        if (!df) return T.nan;
        return 1 - state.residual.combined(state.explained, true) * (observations - hasIntercept) / df;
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
    int unused;
    return estimateFit!(Allocation.gc, spec, storage)(unused, x, y, tolerance);
}

/// Short name for tryOrdinaryLeastSquares.
alias tryOls = tryOrdinaryLeastSquares;

/++
Reference-counted fit. Copies of the model and returned slices share
ownership of their storage. Keep an owning copy alive when borrowing
a pointer or a lightScope view.
+/
auto rcOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage).valid && compatibleOls!(X, Y))
{
    return tryRcOrdinaryLeastSquares!(spec, storage)(x, y, tolerance).orThrow();
}

/// Short name for rcOrdinaryLeastSquares.
alias rcOls = rcOrdinaryLeastSquares;

/// Checked reference-counted fit. Input exceptions propagate.
auto tryRcOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage).valid && compatibleOls!(X, Y))
{
    int unused;
    return estimateFit!(Allocation.rc, spec, storage)(unused, x, y, tolerance);
}

/// Short name for tryRcOrdinaryLeastSquares.
alias tryRcOls = tryRcOrdinaryLeastSquares;

/++
Fit with a custom allocator. Dispose exactly once with `disposeOls` after
the last use of the model, its copies and any borrowed views. Keep the
allocator and its backing storage alive until disposal.
+/
auto makeOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard, A, X, Y)(
    auto ref A allocator, scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage).valid && compatibleOls!(X, Y))
{
    return tryMakeOrdinaryLeastSquares!(spec, storage)(allocator, x, y, tolerance).orThrow();
}

/// Short name for makeOrdinaryLeastSquares.
alias makeOls = makeOrdinaryLeastSquares;

/++
Checked custom fit. The allocator must supply disjoint, aligned blocks of
the requested byte sizes and support nonthrowing disposal. Allocator and
input exceptions propagate. Scratch is released on every path. Only a
successful call transfers the two retained blocks to the caller.
+/
auto tryMakeOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard, A, X, Y)(
    auto ref A allocator, scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage).valid && compatibleOls!(X, Y))
{
    return estimateFit!(Allocation.custom, spec, storage)(allocator, x, y, tolerance);
}

/// Short name for tryMakeOrdinaryLeastSquares.
alias tryMakeOls = tryMakeOrdinaryLeastSquares;

/// Release a custom fit in reverse allocation order and reset its descriptor.
void disposeOls(A, T, OlsStorage storage)(auto ref A allocator,
    ref OlsFit!(T, storage, Allocation.custom) fit)
{
    import std.experimental.allocator: dispose;
    if (!fit.rank) return;
    allocator.dispose(fit.order.field);
    allocator.dispose(fit.values.field);
    fit = typeof(fit).init;
}

private auto estimateFit(Allocation allocation, alias spec, OlsStorage storage, A, X, Y)(
    ref A allocator, scope ref X x, scope ref Y y, real tolerance)
{
    static if (allocation == Allocation.custom) import std.experimental.allocator: dispose;
    import mir.ndslice.slice: toSlice;
    alias Opt = Options!(spec, storage);
    alias T = Element!Y;
    alias Fit = OlsFit!(T, Opt.policy, allocation);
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
    static if (allocation == Allocation.custom) bool transferred;
    fit.values = regressionBuffer!(allocation, T)(allocator, fit.state.layout.result,
        RegressionStatus.insufficientStorage, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (allocation == Allocation.custom)
        if (!transferred) allocator.dispose(fit.values.field);

    fit.order = regressionBuffer!(allocation, size_t)(allocator, dims.coefficients,
        RegressionStatus.insufficientStorage, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (allocation == Allocation.custom)
        if (!transferred) allocator.dispose(fit.order.field);

    auto work = regressionBuffer!(allocation, T)(allocator, fit.state.layout.work,
        RegressionStatus.insufficientWorkspace, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (allocation == Allocation.custom) allocator.dispose(work.field);
    static if (allocation == Allocation.custom)
    {
        status = validateBuffers(predictors, response, fit.values.field, work.field, fit.order.field,
            fit.state.layout.result, fit.state.layout.work, dims.coefficients);
        if (status != RegressionStatus.success) return Result(status);
    }
    status = solve!constant(predictors, response, dims, threshold, fit.values.lightScope.field,
        work.lightScope.field, fit.order.lightScope.field, fit.state);
    if (status != RegressionStatus.success) return Result(status);
    static if (allocation == Allocation.custom) transferred = true;
    return Result(status, fit);
}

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
    static assert(!__traits(compiles, ols!(cast(OlsStorage) -1)(x, y[])));
    const OlsStorage policy = OlsStorage.compact;
    assert(rcOls!policy(x, y[]).coefficients == compact.coefficients);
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

/// Reference-counted results and views outlive the inputs and the original fit.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    auto line()
    {
        double[3] x = [0, 1, 2], y = [1, 3, 5];
        auto result = tryRcOls!(OlsStorage.comprehensive)(x[], y[]);
        assert(result.status == RegressionStatus.success);
        return result.value;
    }
    auto fit = line();
    auto copy = fit;
    fit = typeof(fit).init;
    auto design = copy.design;
    auto residual = copy.residuals;
    auto beta = copy.coefficients;
    auto order = copy.permutation;
    auto r = copy.triangularFactor;
    copy = typeof(copy).init;
    assert(design[0, 1] == 1 && fabs(residual[1]) < 1e-14);
    assert(fabs(beta[1] - 2) < 1e-14 && order[0] == 0 && fabs(r[0, 0]) > 1);
}

/// Release both retained buffers together.
version(mir_stat_test_regression)
@system nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.experimental.allocator.mallocator: Mallocator;
    double[3] x = [1, 0, 0], y = [2, 4, 6];
    auto result = tryMakeOls!"~ . - 1"(Mallocator.instance, x[], y[]);
    assert(result.status == RegressionStatus.success);
    scope(exit) disposeOls(Mallocator.instance, result.value);
    assert(result.value.coefficients[0] == 2);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    alias S = RegressionStatus;
    static struct Stack
    {
        void[][3] blocks;
        size_t live;
        size_t stop = 3;
        Exception failure;

        void[] allocate(size_t bytes)
        {
            if (live == stop)
            {
                if (failure !is null) throw failure;
                return null;
            }
            auto b = Mallocator.instance.allocate(bytes);
            blocks[live++] = b;
            return b;
        }

        bool deallocate(void[] block) nothrow
        {
            assert(live && blocks[live-1] is block);
            --live;
            return Mallocator.instance.deallocate(block);
        }
    }
    double[3] x = [1, 2, 3], y = [1, 3, 5];
    Stack stack;
    auto model = makeOls!(OlsStorage.comprehensive)(stack, x[], y[]);
    assert(stack.live == 2 && model.design[0, 1] == 2);
    disposeOls(stack, model);
    assert(!stack.live && !model.rank);
    auto failure = new Exception("fit evaluation");
    foreach (i; 0 .. 3)
    {
        stack.stop = i;
        stack.failure = null;
        auto result = tryMakeOls(stack, x[], y[]);
        assert(!stack.live && !result.value.rank);
        assert(result.status == (i == 2 ? S.insufficientWorkspace : S.insufficientStorage));
        stack.failure = failure;
        try
        {
            cast(void) tryMakeOls(stack, x[], y[]);
            assert(0);
        }
        catch (Exception e) assert(e is failure && !stack.live);
    }
    stack.stop = 3;
    double fail(double v) { throw failure; }
    try
    {
        cast(void) tryMakeOls(stack, x[], y[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is failure && !stack.live);
    x[] = 1;
    assert(tryMakeOls(stack, x[], y[]).status == S.rankDeficient && !stack.live);
    assert(tryRcOls(x[], y[]).status == S.rankDeficient);
    static assert(!__traits(compiles, disposeOls(stack, ols(x[], y[]))));
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: ldexp;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[2] x = [0, 1], y = [ldexp(T(1), T.mant_dig + 3), 1];
        static foreach (s; AliasSeq!(OlsStorage.standard, OlsStorage.comprehensive))
        {{
            auto saturated = ols!s(x[], y[]);
            assert(saturated.fittedValues == y[]);
            assert(saturated.residuals[0] == 0 && saturated.residuals[1] == 0);
        }}
    }}
    const double tiny = double.min_normal * double.epsilon;
    double[2] axis = [1, 0], response = [ldexp(1.0, -537), 1];
    auto small = ols!(Intercept.exclude)(axis[], response[]);
    assert(small.explainedSumOfSquares == tiny && small.rSquared == tiny);
    response[] = 1.4e-162;
    auto split = ols!(Intercept.exclude)(axis[], response[]);
    assert(split.totalSumOfSquares == tiny && split.rSquared == 0.5);
}
