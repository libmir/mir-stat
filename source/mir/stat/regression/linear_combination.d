/++
Individual linear combinations of fitted OLS coefficients.

Supply a finite weight for each coefficient in original order, including
the intercept first when present. Use the fit's floating-point type.
The weights need not sum to zero. A combination is estimable when its
weights lie in the numerical row space of the fitted design.
With duplicate predictors the sum of their slopes can be estimable
even when neither slope is individually identifiable.
This differs from reporting coefficients for a pivot-selected subset.

The fit retains a dependency equation for each omitted predictor. Only
participating weights enter the relative rounding allowance. Classification
is approximate near the limits of floating-point resolution. A dependency
too small to distinguish from roundoff may be treated as zero. After
intentional rank truncation, prediction allows the training discrepancy,
while combinations test the projected equation at the scale of the weights.
Consequently a training row can yield a prediction but fail this test.

Non-estimable combinations return successfully with estimable == false
and NaN statistics. A saturated fit can still estimate a combination,
but has no residual degrees of freedom for inference. All-zero weights
give a deterministic zero with interval [0, 0] and undefined tests.
A nonfinite weight or null value gives $(D RegressionStatus.nonfiniteInput).
If the solver cannot scale the weights together without loss or the
estimate overflows, the status is $(D RegressionStatus.numericalFailure).

Classical inference works with all storage policies. For HC0 through HC3
supply the original repeatable design in training order after the weights, or omit
it with comprehensive storage. These methods require retained residuals
and use Student t reference probabilities with residual degrees of freedom.
As for coefficient inference, unit leverage makes HC2 and HC3 unavailable.
A single direction is solved from the retained QR factor and projected
onto each score. No coefficient covariance matrix is formed.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2027 Mir Stat Authors.
+/
module mir.stat.regression.linear_combination;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.inference: CovarianceEstimator, Scalar, isFit, available, accepts;
import mir.stat.regression.internal.linear_combination: Combination, prepareCombination;
import mir.stat.regression.internal.inference: statistic, testProbability, bounds, criticalValue, validLevel;
import mir.stat.regression.internal.ols: restoreScale;
import mir.stat.internal.linearAlgebra.types: vector, Element;
import mir.stat.internal.linearAlgebra.allocation: Allocation;
import std.math: frexp, isFinite, isNaN, sqrt;

private alias S = RegressionStatus;
private alias C = CovarianceEstimator;

/++
Self-contained estimate and inference for a single linear combination.
Copies retain no references to the fit, inputs or workspace. Tests and
intervals use the unrounded scales even if a displayed value underflows.
+/
struct OlsLinearCombination(T)
{
    static if (is(T == float)) private alias F = double;
    else private alias F = T;
    private F center, correction, se;
    private int base, correctionBase, shift;
    private size_t df;
    private C method;
    private bool initialized, identified, zero;

    /// Whether the combination is identifiable in the fitted model.
    @property bool estimable() const { return identified; }
    /// Number of observations minus numerical rank.
    @property size_t degreesOfFreedom() const { return df; }
    /// Estimator used for the variance.
    @property CovarianceEstimator covarianceEstimator() const { return method; }
    /// Weighted sum of the coefficients in their original units.
    @property T estimate() const { return cast(T) restoreScale(center, base); }
    /// Estimated standard deviation of the combination.
    @property T standardError() const { return cast(T) restoreScale(se, shift); }
    /// Estimated variance, computed before rounding the standard error.
    @property T variance() const { return cast(T) restoreScale(se*se, 2*shift); }

    /// Signed t-statistic for equality to nullValue, which defaults to zero.
    T tStatistic(T nullValue = 0) const { return tryTStatistic(nullValue).orThrow(); }
    /// Checked t-statistic. A nonfinite null value is invalid.
    RegressionResult!T tryTStatistic(T nullValue = 0) const { return test!false(nullValue); }

    /// Two-sided Student t probability for the specified null value.
    T pValue(T nullValue = 0) const { return tryPValue(nullValue).orThrow(); }
    /// Checked two-sided probability.
    RegressionResult!T tryPValue(T nullValue = 0) const { return test!true(nullValue); }

    private RegressionResult!T test(bool probability)(T nullValue) const
    {
        alias Result = RegressionResult!T;
        if (!initialized) return Result(S.uninitialized);
        if (!isFinite(nullValue)) return Result(S.nonfiniteInput);
        if (zero || isNaN(se)) return Result(S.success, T.nan);
        // Subtract on a common binary scale before dividing by the
        // error. The difference itself may exceed the output range.
        int e;
        const q = frexp(F(nullValue), e);
        int common = !q || (center && base > e) ? base : e;
        F delta = restoreScale(center, base-common) - restoreScale(q, e-common);
        if (q && correction)
        {
            if (delta) delta += restoreScale(correction, correctionBase-common);
            else
            {
                delta = correction;
                common = correctionBase;
            }
        }
        const t = statistic(delta, se, shift-common);
        static if (probability)
            return Result(S.success, cast(T) testProbability(t, delta, se, shift-common, df));
        else return Result(S.success, cast(T) t);
    }

    /// Lower and upper endpoints for a confidence level strictly between zero and one.
    T[2] confidenceInterval(real level) const { return tryConfidenceInterval(level).orThrow(); }

    /// Checked confidence interval. Neither operation allocates on success.
    RegressionResult!(T[2]) tryConfidenceInterval(real level) const
    {
        alias Result = RegressionResult!(T[2]);
        if (!initialized) return Result(S.uninitialized);
        if (!validLevel(level)) return Result(S.invalidConfidenceLevel);
        T[2] interval;
        if (!se) interval[] = estimate;
        else if (!isNaN(se))
        {
            int e;
            const critical = criticalValue!F(level, df, e);
            bounds(center, base, critical*se, shift+e, interval[0], interval[1]);
        }
        return Result(S.success, interval);
    }
}

private enum compatible(M, W) = isFit!M && vector!W && is(Element!W == Scalar!M);

private auto calculate(C method, M, V, X, T)(scope ref const M fit, scope ref V weights,
    scope ref X input, scope T[] work)
{
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;

    alias Value = OlsLinearCombination!T;
    alias F = Value.F;
    alias Result = RegressionResult!Value;
    Combination!F combination;
    auto status = prepareCombination(fit, weights, work, combination);
    if (status != S.success) return Result(status);
    Value result;
    result.initialized = true;
    result.identified = combination.identified;
    result.zero = combination.zero;
    result.df = fit.residualDegreesOfFreedom;
    result.method = method;
    static if (method != C.classical)
    {
        import mir.stat.regression.internal.diagnostics: readRow;
        import mir.stat.regression.internal.hc: hcCombination;
        if (!result.identified || result.zero || !result.df)
        {
            foreach (i; 0 .. fit.observations)
            {
                status = readRow(fit, input, i, T[].init);
                if (status != S.success) return Result(status);
            }
        }
        else
        {
            status = hcCombination!method(fit, input, work, combination.shift, result.se, result.shift);
            if (status != S.success) return Result(status);
        }
    }
    if (!result.identified) return Result(S.success, result);

    int e;
    result.center = frexp(combination.center, e);
    result.base = combination.base + e;
    result.correction = combination.correction;
    result.correctionBase = combination.correctionBase;
    if (!isFinite(result.estimate)) return Result(S.numericalFailure);
    if (result.zero) result.se = 0;
    else if (method == C.classical && result.df)
    {
        ScaledSquares!(F, true) squares;
        foreach (v; work[0 .. fit.rank]) squares.put(v);
        const residual = fit.state.residual;
        int scale;
        result.se = squares.frexpNorm(scale) * residual.fraction / sqrt(F(result.df));
        result.shift = combination.shift + scale + residual.exponent;
    }
    return Result(S.success, result);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, PI, atan, sqrt;
    // The first two responses are the coefficients. Only the last
    // contributes to the residual norm, with one degree of freedom.
    double[6] x = [1,0,0, 0,1,0];
    double[3] y = [1,0x1p-54,0x1p-80];
    auto fit = ols!(Intercept.exclude)(x[].sliced(2,3), y[]);
    foreach (sign; [-1.0, 1.0])
    {
        double[2] w = [sign,sign];
        const v = fit.linearCombination(w[]);
        const t = sign * 0x1p26 / sqrt(2.0);
        const p = 2 / PI * atan(1 / fabs(t));
        assert(v.estimate == sign);
        assert(fabs(v.tStatistic(sign) / t - 1) < 1e-14);
        assert(fabs(v.pValue(sign) / p - 1) < 1e-13);
        // The nearest larger magnitude null leaves a three-quarter
        // ulp difference after accounting for the correction.
        assert(fabs(v.tStatistic(sign*(1 + double.epsilon)) / t + 3) < 1e-14);
    }
    y[] = [1,0x1p-600,0x1p-610];
    fit = ols!(Intercept.exclude)(x[].sliced(2,3), y[]);
    double[2] w = [0x1p600,1];
    const v = fit.linearCombination(w[]);
    assert(v.tStatistic(w[0]) == 0x1p-590);
}

/// Compute a linear combination using temporary GC scratch.
auto linearCombination(CovarianceEstimator method = CovarianceEstimator.classical, M, W, X = typeof(null))(
    scope auto ref const M fit, scope auto ref W weights, scope auto ref X x = X.init)
    if (compatible!(M, W) && accepts!(method, M, X))
{
    return tryLinearCombination!method(fit, weights, x).orThrow();
}

/// Estimate the conditional mean at x = 1.5 and test it against one.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    double[4] x = [0, 1, 2, 3], y = [1, 3, 2, 5];
    auto fit = ols!(OlsStorage.compact)(x[], y[]);
    double[2] c = [1, 1.5];
    auto result = fit.linearCombination(c[]);
    assert(result.estimable && result.degreesOfFreedom == 2);
    assert(fabs(result.estimate - 2.75) < 1e-13);
    assert(fabs(result.variance - 0.3375) < 1e-13);
    assert(fabs(result.tStatistic(1) - 3.01232038) < 1e-8);
    assert(fabs(result.pValue(1) - 0.09479395) < 1e-8);
    auto ci = result.confidenceInterval(0.95);
    assert(fabs(ci[0] - 0.25038464) < 1e-8 && fabs(ci[1] - 5.24961536) < 1e-8);
}

/// Use HC3 for an estimable sum of two aliased slopes.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, isNaN;
    double[8] x = [0,1,2,3,0,1,2,3];
    double[4] y = [1,3,2,5];
    auto design = x[].sliced(2, 4);
    auto fit = ols(design, y[]);
    double[3] c = [0,1,1];
    auto slopes = fit.linearCombination!(CovarianceEstimator.hc3)(c[], design);
    auto single = ols(x[0 .. 4], y[]);
    auto se = single.standardErrors!(CovarianceEstimator.hc3)(x[0 .. 4]);
    assert(slopes.estimable && fabs(slopes.standardError - se[1]) < 1e-13);
    c[2] = 0;
    auto one = fit.linearCombination!(CovarianceEstimator.hc3)(c[], design);
    assert(!one.estimable && isNaN(one.estimate) && isNaN(one.standardError));
}

/// Checked form of linearCombination. Input exceptions propagate.
auto tryLinearCombination(CovarianceEstimator method = CovarianceEstimator.classical, M, W, X = typeof(null))(
    scope auto ref const M model, scope auto ref W weights, scope auto ref X x = X.init)
    if (compatible!(M, W) && accepts!(method, M, X))
{
    int unused;
    return run!(method, Allocation.gc, false)(model, unused, weights, x);
}

/// Number of temporary scalar elements required for one combination.
size_t linearCombinationWorkspaceSize(CovarianceEstimator method = CovarianceEstimator.classical, M)(
    scope auto ref const M fit) if (available!(method, M))
{
    return tryLinearCombinationWorkspaceSize!method(fit).orThrow();
}

/// Checked workspace query. The scratch may be reused between calls.
RegressionResult!size_t tryLinearCombinationWorkspaceSize(CovarianceEstimator method = CovarianceEstimator.classical, M)(
    scope auto ref const M fit) if (available!(method, M))
{
    if (!fit.coefficientCount) return typeof(return)(S.uninitialized);
    import std.algorithm.comparison: max;
    const size = 2*fit.coefficientCount;
    static if (method == C.classical) return typeof(return)(S.success, size);
    else return typeof(return)(S.success, max(size, 3*fit.rank));
}

/// Allocate temporary storage with allocator and release it before returning.
auto makeLinearCombination(CovarianceEstimator method = CovarianceEstimator.classical, M, A, W, X = typeof(null))(
    scope auto ref const M fit, auto ref A allocator,
    scope auto ref W weights, scope auto ref X x = X.init)
    if (compatible!(M, W) && accepts!(method, M, X))
{
    return tryMakeLinearCombination!method(fit, allocator, weights, x).orThrow();
}

/// Checked custom allocation. Allocator and input exceptions propagate.
/// As with the other custom paths, deallocation must not throw.
auto tryMakeLinearCombination(CovarianceEstimator method = CovarianceEstimator.classical, M, A, W, X = typeof(null))(
    scope auto ref const M fit, auto ref A allocator,
    scope auto ref W weights, scope auto ref X x = X.init)
    if (compatible!(M, W) && accepts!(method, M, X))
{
    return run!(method, Allocation.custom, false)(fit, allocator, weights, x);
}

/++
Use caller scratch disjoint from the fit and inputs. For computed inputs,
the caller must also ensure that hidden dependencies do not overlap.
The used prefix is unspecified after a failed computation.
+/
auto linearCombinationWithWorkspace(CovarianceEstimator method = CovarianceEstimator.classical, M, W, T)(
    scope auto ref const M fit, scope auto ref W weights, scope T[] work)
    if (compatible!(M, W) && is(T == Scalar!M) && accepts!(method, M, typeof(null)))
{
    return tryLinearCombinationWithWorkspace!method(fit, weights, work).orThrow();
}

/// Checked caller-storage form. No internal allocations.
auto tryLinearCombinationWithWorkspace(CovarianceEstimator method = CovarianceEstimator.classical, M, W, T)(
    scope auto ref const M fit, scope auto ref W weights, scope T[] work)
    if (compatible!(M, W) && is(T == Scalar!M) && accepts!(method, M, typeof(null)))
{
    int unused;
    return run!(method, Allocation.gc, true)(fit, unused, weights, null, work);
}

/// Use supplied training predictors for HC inference with caller storage.
auto linearCombinationWithWorkspace(CovarianceEstimator method, M, W, X, T)(
    scope auto ref const M fit, scope auto ref W weights, scope auto ref X x, scope T[] work)
    if (compatible!(M, W) && is(T == Scalar!M) && accepts!(method, M, X))
{
    return tryLinearCombinationWithWorkspace!method(fit, weights, x, work).orThrow();
}

/// Checked form with supplied predictors.
auto tryLinearCombinationWithWorkspace(CovarianceEstimator method, M, W, X, T)(
    scope auto ref const M fit, scope auto ref W weights, scope auto ref X x, scope T[] work)
    if (compatible!(M, W) && is(T == Scalar!M) && accepts!(method, M, X))
{
    int unused;
    return run!(method, Allocation.gc, true)(fit, unused, weights, x, work);
}

private auto run(C method, Allocation policy, bool supplied, M, A, W, X, T = Scalar!M)(scope ref const M model,
    ref A allocator, scope ref W weights, scope auto ref X x, scope T[] workspace = null)
{
    import mir.ndslice.slice: toSlice;
    import mir.stat.regression.coefficients: regressionBuffer;
    import mir.stat.regression.internal.ols: validatePrediction;
    alias Result = RegressionResult!(OlsLinearCombination!T);
    // Retain owners across conversions, allocations and computed inputs.
    scope auto fit = model;
    const size = tryLinearCombinationWorkspaceSize!method(fit);
    if (size.status != S.success) return Result(size.status);
    auto c = weights.toSlice;
    if (c.length != fit.coefficientCount) return Result(S.invalidDimensions);
    import mir.stat.internal.linearAlgebra.types: isObservationSelection, observationColumns;
    static if (method == C.classical) alias input = x;
    else static if (is(X == typeof(null))) auto input = fit.design.lightScope;
    else static if (isObservationSelection!X) auto input = observationColumns(x);
    else auto input = x.toSlice;
    auto status = S.success;
    static if (!is(X == typeof(null)))
    {
        size_t n;
        status = fit.predictionShape(input, n);
        if (status != S.success) return Result(status);
        if (n != fit.observations) return Result(S.invalidDimensions);
    }
    static if (supplied)
    {
        if (workspace.length < size.value) return Result(S.insufficientWorkspace);
        auto work = workspace[0 .. size.value];
    }
    else
    {
        auto buffer = regressionBuffer!(policy, T)(allocator, size.value, S.insufficientWorkspace, status);
        if (status != S.success) return Result(status);
        auto work = buffer.field;
    }
    scope(exit) static if (policy == Allocation.custom)
    {
        import std.experimental.allocator: dispose;
        allocator.dispose(buffer.field);
    }
    static if (supplied || policy == Allocation.custom)
    {
        status = validatePrediction(c, fit.values.lightScope.field, fit.order.lightScope.field, work);
        if (status != S.success) return Result(status);
        static if (!is(X == typeof(null)))
        {
            status = validatePrediction(input, fit.values.lightScope.field, fit.order.lightScope.field, work);
            if (status != S.success) return Result(status);
        }
    }
    return calculate!method(fit, c, input, work);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.meta: AliasSeq;
    import std.math: ldexp, fabs;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[4] x = [0,1,2,3], y = [1,3,2,5];
        auto fit = ols(x[], y[]);
        T[2] c = [0,1];
        auto slope = fit.linearCombination(c[]);
        assert(slope.covarianceEstimator == C.classical);
        assert(fabs(slope.estimate - fit.coefficients[1]) < 8*T.epsilon);
        assert(fabs(slope.standardError - fit.standardErrors[1]) < 8*T.epsilon);
        assert(fabs(slope.tStatistic - fit.tStatistics[1]) < 32*T.epsilon);
        assert(fabs(slope.pValue - fit.pValues[1]) < 32*T.epsilon);
        assert(slope.tryTStatistic(T.nan).status == S.nonfiniteInput);
        assert(slope.tryPValue(T.infinity).status == S.nonfiniteInput);
        assert(slope.tryConfidenceInterval(1).status == S.invalidConfidenceLevel);
        auto empty = typeof(slope).init;
        assert(empty.tryPValue.status == S.uninitialized);
        assert(empty.tryConfidenceInterval(0.95).status == S.uninitialized);
        c[] = 0;
        auto zero = fit.linearCombination(c[]);
        assert(zero.estimable && zero.estimate == 0 && zero.variance == 0);
        assert(isNaN(zero.tStatistic) && isNaN(zero.pValue(1)));
        assert(zero.confidenceInterval(0.95) == [T(0), T(0)]);
    }}
    const h = ldexp(1.0, 52);
    double[4] x = [h, h+1, h+2, h+3];
    auto line = ols(x[], x[]);
    double[2] c = [1, 0.125];
    assert(line.linearCombination(c[]).estimate == 0.125);
    c[] = [2, 2*h + 2];
    assert(line.linearCombination(c[]).estimate == 2*h + 2);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    double[4] x = [0,1,2,3], y = [1,3,2,5];
    auto fit = ols(x[], y[]);
    auto empty = typeof(fit).init;
    double[2] c = [1,1.5];
    assert(empty.tryLinearCombination(c[]).status == S.uninitialized);
    assert(fit.tryLinearCombination(x[]).status == S.invalidDimensions);
    assert(fit.linearCombinationWorkspaceSize == 4);
    auto evaluate(scope ref const typeof(fit) model, scope const(double)[] w)
        @safe pure nothrow @nogc
    {
        double[5] scratch;
        scratch[4] = 7;
        auto result = model.tryLinearCombinationWithWorkspace(w, scratch[]);
        assert(result.status == S.success && scratch[4] == 7);
        assert(result.value.tryPValue.status == S.success);
        assert(result.value.tryConfidenceInterval(0.95).status == S.success);
        return result.value;
    }
    auto independent = evaluate(fit, c[]);
    assert(fabs(independent.estimate - 2.75) < 1e-14);
    double[4] work;
    assert(fit.tryLinearCombinationWithWorkspace(c[], work[0..3]).status == S.insufficientWorkspace);
    assert(fit.tryLinearCombinationWithWorkspace(work[1..3], work[]).status == S.invalidStorage);
    assert(fit.linearCombinationWithWorkspace(c[], work[]).estimate == independent.estimate);
    c[1] = double.infinity;
    assert(fit.tryLinearCombination(c[]).status == S.nonfiniteInput);
    assert(fabs(independent.estimate - 2.75) < 1e-14);
}

version(mir_stat_test_regression)
unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.exception: assertThrown;
    static struct Allocator
    {
        size_t live;
        bool reject;
        void[] allocate(size_t bytes)
        {
            if (reject) return null;
            ++live;
            return Mallocator.instance.allocate(bytes);
        }
        bool deallocate(void[] block)
        {
            --live;
            return Mallocator.instance.deallocate(block);
        }
    }
    Allocator allocator;
    double[4] x = [0,1,2,3], y = [1,3,2,5];
    double[2] c = [1,0];
    auto fit = ols(x[], y[]);
    auto result = fit.makeLinearCombination(allocator, c[]);
    assert(result.estimate == fit.linearCombination(c[]).estimate && !allocator.live);
    static double fail(double v) { throw new Exception("weights"); }
    assertThrown!Exception(cast(void) fit.tryMakeLinearCombination(allocator, c[].sliced.map!fail));
    assert(!allocator.live);
    c[1] = double.nan;
    assert(fit.tryMakeLinearCombination(allocator, c[]).status == S.nonfiniteInput);
    assert(!allocator.live);
    allocator.reject = true;
    assert(fit.tryMakeLinearCombination(allocator, c[]).status == S.insufficientWorkspace);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    double[4] x = [0,1,2,3], y = [1,3,2,5];
    auto fit = ols(x[], y[]);
    auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
    double[2] c = [1,1.5];
    double[6] work;
    static foreach (method; [C.hc0, C.hc1, C.hc2, C.hc3])
    {{
        auto v = fit.covarianceMatrix!method(x[]);
        auto expected = v[0,0] + 3*v[0,1] + 2.25*v[1,1];
        auto value = fit.linearCombination!method(c[], x[]);
        assert(fabs(value.variance - expected) < 1e-13);
        assert(value.covarianceEstimator == method);
        assert(fit.linearCombinationWorkspaceSize!method == work.length);
        assert(full.linearCombination!method(c[]).variance == value.variance);
        assert(fit.linearCombinationWithWorkspace!method(c[], x[], work[]).variance == value.variance);
        static assert(!__traits(compiles, fit.linearCombination!method(c[])));
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[6] a = [0,1,0,2,3,2], b = [0,0,1,1,4,3], y = [1,3,4,5,0,3];
        T[24] storage;
        auto x = storage[].sliced(4,6);
        foreach (q; 0 .. 6)
        {
            x[0,q] = a[q];
            x[1,q] = 256*a[q] + b[q];
            x[2,q] = x[0,q] + x[1,q];
        }
        // Rounding in the correlated pair used to reject the third row.
        auto design = x[0 .. 3, 0 .. 6];
        auto fit = ols!(OlsStorage.comprehensive)(design, y[]);
        T[4] row = [1,0,1,1];
        assert(fit.rank == 3 && fit.linearCombination(row[]).estimable);
        assert(fit.linearCombination!(C.hc3)(row[]).estimable);
        assert(!isNaN(fit.predict(design)[2]));

        // In pivot order the correction can also expose a denominator
        // hidden by the conditioning of the initial triangular solve.
        foreach (m; [3, 5, 7])
        {
            foreach (q; 0 .. 6) x[2,q] = 3*a[q] + m*x[1,q];
            auto ratio = ols(design, y[]);
            row[] = [1,0,1,m];
            assert(ratio.rank == 3 && ratio.linearCombination(row[]).estimable);
            row[3] += 1;
            assert(!ratio.linearCombination(row[]).estimable);
        }

        // A small independent predictor must not turn a violation of
        // the sum constraint into an estimable direction.
        foreach (q; 0 .. 6)
        {
            x[1,q] = b[q];
            x[2,q] = a[q] + b[q];
            x[3,q] = (32*a[q] + q+1)*T.epsilon/8;
        }
        auto independent = ols(x, y[]);
        T[5] w = [0,1,0,0,1];
        assert(independent.rank == 4 && !independent.linearCombination(w[]).estimable);
        w[3] = 1;
        assert(independent.linearCombination(w[]).estimable);

        // The original equation controls large intercept weights. The
        // centered equation distinguishes nearby points near a large shift.
        const h = T(0.25)/T.epsilon;
        T[8] copies = [h,h+1,h+2,h+3, h,h+1,h+2,h+3];
        auto same = ols(copies[].sliced(2,4), y[0 .. 4]);
        T[3] shifted = [1,h,h+1];
        assert(!same.linearCombination(shifted[]).estimable);
        assert(isNaN(same.predict(shifted[1 .. $].sliced(2,1))[0]));
        shifted[] = [h,1,0];
        assert(!same.linearCombination(shifted[]).estimable);
        shifted[2] = 1;
        assert(same.linearCombination(shifted[]).estimable);
    }}

    // 17c = 7a + 27b + 17t. No single coefficient normalizes
    // these shifted columns to exactly representable binary ratios.
    foreach (h; [32.0, 0x1p46])
    foreach (t; [0.0, 1.0])
    {
        double[12] x = [h,h+17,h,h+17, h,h,h+17,h+17, 2*h+t,2*h+7+t,2*h+27+t,2*h+34+t];
        double[4] y = [1,3,5,1], c = [1,0,0,t];
        auto fit = ols(x[].sliced(3,4), y[]);
        assert(fit.rank == 3 && fit.linearCombination(c[]).estimable);
        assert(!isNaN(fit.predict(c[1 .. $].sliced(3,1))[0]));
        c[3] += 1;
        assert(!fit.linearCombination(c[]).estimable);
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    import std.math: fabs;
    // Four copies of each axis and two copies of v = d*(1+e,1)
    // give X'X = 4I + 2vv'. Only the last two residuals are nonzero.
    // For weights (1-e,-1), w'v = -d*e² even though rounding the
    // products before subtraction gives zero. Each HC0 score has
    // magnitude m*d*e²/(4 + 2v'v), or one to working precision.
    foreach (d; [0x1p-40, 0x1p-600])
    {
        const e = 0x1p-27, m = 0x1p56/d;
        double[20] x = [1,0,1,1,1,0,0,0,(1+e)*d,(1+e)*d,
                        0,1,0,0,0,1,1,1,d,d];
        double[10] y = [0,0,0,0,0,0,0,0,m,-m];
        auto fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[].sliced(2,10), y[]);
        double[2] w = [1-e,-1];
        double[6] work;
        static foreach (method; AliasSeq!(C.hc0, C.hc1, C.hc2, C.hc3))
        {{
            const v = fit.linearCombinationWithWorkspace!method(w[], work[]);
            const expected = method == C.hc1 ? 2.5 : 2.0;
            assert(fabs(v.variance - expected) < 1e-13);
            assert(v.pValue(1) > 0.49 && v.pValue(1) < 0.55);
        }}
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed, strided;
    import mir.ndslice.topology: universal;
    import std.math: fabs;
    double[4] x = [0,1,2,3], y = [1,3,2,5];
    auto fit = ols(x[], y[]);
    double[4] c = [1,9,1.5,9];
    auto weights = c[].sliced.strided(2);
    double[6] work;
    auto input = x[].sliced(4,1).universal.transposed;
    const value = fit.linearCombinationWithWorkspace!(C.hc3)(weights, input, work[]);
    assert(fabs(value.estimate - 2.75) < 1e-14);
    assert(fit.tryLinearCombination!(C.hc3)(weights, x[1..$]).status == S.invalidDimensions);
    assert(fit.tryLinearCombinationWithWorkspace!(C.hc3)(weights, work[0..4], work[]).status == S.invalidStorage);
    assert(fit.tryLinearCombinationWithWorkspace!(C.hc3)(weights, x[], work[1..$]).status == S.insufficientWorkspace);
    c[] = 0;
    assert(fit.linearCombination!(C.hc3)(weights, x[]).variance == 0);
    x[3] = double.nan;
    assert(fit.tryLinearCombination!(C.hc3)(weights, x[]).status == S.nonfiniteInput);

    x[] = [0,0,0,1];
    auto unit = ols(x[], y[]);
    c[0] = 1;
    auto unavailable = unit.linearCombination!(C.hc2)(weights, x[]);
    assert(unavailable.estimable && isNaN(unavailable.standardError));
    assert(isNaN(unavailable.confidenceInterval(0.9)[1]));
    auto saturated = ols(x[2..4], y[2..4]);
    auto point = saturated.linearCombination!(C.hc0)(weights, x[2..4]);
    assert(point.estimable && !point.degreesOfFreedom && isNaN(point.standardError));
    assert(fabs(point.estimate - 2) < 1e-14);
    x[] = 0;
    auto none = ols!(Intercept.exclude)(x[], y[]);
    assert(!none.linearCombination(c[0..1]).estimable);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.math: fabs;
    double[4] x = [0,1,2,3], y = [1,3,2,5];
    auto fit = rcOls!(OlsStorage.comprehensive)(x[], y[]);
    double[2] c = [0,1];
    const expected = fit.linearCombination!(C.hc3)(c[]);
    size_t reads;
    double replace(double v)
    {
        ++reads;
        fit = typeof(fit).init;
        return v;
    }
    double[6] work;
    auto result = fit.tryLinearCombinationWithWorkspace!(C.hc3)(c[].sliced.map!replace, work[]);
    assert(result.status == S.success && reads == 2 && !fit.coefficientCount);
    work[] = double.nan;
    assert(result.value.standardError == expected.standardError);

    // Squaring a tiny standard error underflows. Inference should still
    // agree with the original statistic and two-sided probability.
    auto standard = ols(x[], y[]);
    c[1] = -0x1p-700;
    auto scaled = standard.linearCombination!(C.hc3)(c[], x[]);
    assert(scaled.variance == 0 && scaled.standardError > 0);
    assert(fabs(scaled.tStatistic + expected.tStatistic) < 1e-13);
    assert(fabs(scaled.pValue - expected.pValue) < 1e-13);
    c[1] = double.max;
    assert(standard.tryLinearCombination(c[]).status == S.numericalFailure);
    try
    {
        standard.linearCombination(c[]);
        assert(false);
    }
    catch (RegressionException e) assert(e.status == S.numericalFailure);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    // The middle term is smaller than the roundoff of the first
    // correction. Both larger pairs cancel exactly in either order.
    double[30] axes = 0;
    foreach (i; 0 .. 5) axes[6*i+i] = 1;
    foreach (paired; [false, true])
    {
        double[6] y = paired ? [0x1p120,0x1p120,0x1p60,0x1p60,1,1]
                             : [0x1p120,0x1p60,1,0x1p120,0x1p60,1];
        double[5] c = paired ? [1.,-1,1,-1,1] : [1.,1,1,-1,-1];
        auto fit = ols!(Intercept.exclude)(axes[].sliced(5,6), y[]);
        auto z = fit.linearCombination(c[]);
        assert(z.estimate == 1);
        assert(fabs(z.variance - 5) < 1e-14);
        assert(fabs(z.tStatistic - 0.4472135954999579) < 1e-14);
        assert(fabs(z.pValue - 0.73227952719877) < 1e-13);
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    // For b = m*a + 1 the weights must satisfy wb = m*wa + w0.
    // The unit offset is small compared to either predictor's origin.
    const h = 0x1p46;
    double[4] y = [1,2,4,2];
    foreach (m; [3.0, -3.0, 1.0])
    foreach (swap; [false, true])
    {
        double[8] x;
        auto rows = x[].sliced(2,4);
        foreach (i; 0 .. 4)
        {
            rows[swap,i] = h + i;
            rows[!swap,i] = m*(h+i) + 1;
        }
        auto fit = ols(rows, y[]);
        assert(fit.rank == 2);
        double[3] c = [1,0,0];
        assert(!fit.linearCombination(c[]).estimable);
        c[1+!swap] = 1;
        assert(fit.linearCombination(c[]).estimable);
        c[0] = 0;
        c[1+swap] = 1;
        c[1+!swap] = m;
        assert(fit.linearCombination(c[]).estimable);
    }

    // An ordinary decimal multiple need not have an exactly
    // vanishing residual in binary arithmetic.
    double[8] decimal = [1,2,3,7, 0.1,0.2,0.3,0.7];
    auto proportional = ols(decimal[].sliced(2,4), y[]);
    double[3] intercept = [1,0,0];
    assert(proportional.rank == 2 && proportional.linearCombination(intercept[]).estimable);

    // Rounding an ordinary decimal product before centering must not
    // create a spurious intercept in the original equation.
    foreach (start; [7.0, 10.0, 15.0, 17.0, 32.0])
    {
        foreach (i; 0 .. 4)
        {
            decimal[i] = start + i;
            decimal[i+4] = 0.1*decimal[i];
        }
        auto multiple = ols(decimal[].sliced(2,4), y[]);
        assert(multiple.rank == 2 && multiple.linearCombination(intercept[]).estimable);
        double[2] point = [0,0];
        import std.math: isFinite;
        assert(isFinite(multiple.predict(point[].sliced(2,1))[0]));
        point[1] = 1;
        assert(!isFinite(multiple.predict(point[].sliced(2,1))[0]));
    }

    // A large transformed weight on a third independent predictor
    // must not conceal unequal weights on the first two slopes.
    double[12] x = [0,5,6,3, 0,5,6,3, 1e-20,2e-20,3e-20,4e-20];
    auto rows = x[].sliced(3,4);
    double[4] c = [0,1,0,1];
    auto fit = ols(rows, y[]);
    auto origin = ols!(Intercept.exclude)(rows, y[]);
    assert(!fit.linearCombination(c[]).estimable);
    assert(!origin.linearCombination(c[1..$]).estimable);
    c[2] = 1;
    assert(fit.linearCombination(c[]).estimable);
    assert(origin.linearCombination(c[1..$]).estimable);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    static foreach (policy; AliasSeq!(OlsStorage.compact, OlsStorage.standard, OlsStorage.comprehensive))
    {{
        enum sizes = olsWorkspaceSize!(double, policy)(2, 4);
        double[sizes.result] data;
        double[sizes.work] work;
        size_t[sizes.order] order;
        const h = 0x1p46;
        double[8] x = [h,h+1,h+2,h+3, 3*h+1,3*h+4,3*h+7,3*h+10];
        double[4] y = [1,2,4,2];
        auto design = x[].sliced(2,4);
        auto fit = tryOlsWithWorkspace!policy(design, y[], data[], work[], order[]);
        assert(fit.status == S.success);
        const saved = data;
        x[0] = 0;
        y[3] = double.nan;
        auto failed = tryOlsWithWorkspace!policy(design, y[], data[], work[], order[]);
        assert(failed.status == S.nonfiniteInput);
        // Omitted coefficients contain NaN.
        foreach (i, v; saved) assert(data[i] is v);
        work[] = double.nan;
        double[3] c = [1,0,1];
        auto valid = fit.value.tryLinearCombinationWithWorkspace(c[], work[]);
        assert(valid.status == S.success && valid.value.estimable);
        c[2] = 0;
        auto invalid = fit.value.tryLinearCombinationWithWorkspace(c[], work[]);
        assert(invalid.status == S.success && !invalid.value.estimable);
        static if (policy == OlsStorage.comprehensive)
        {
            assert(fit.value.design[0,0] == h);
            assert(fit.value.response[3] == 2);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double))
    {{
        // The restriction for c = a + b + t is wc = wa + wb + t*w0.
        // These directions extrapolate far beyond the training range.
        T[4] y = [1,2,3,5];
        foreach (h; [T(0.0078125) / T.epsilon, T(0.25) / T.epsilon])
        foreach (t; [T(0), T(1)])
        foreach (i; 0 .. 3)
        {
            const j = (i+1)%3, k = (i+2)%3;
            T[12] storage;
            auto x = storage[].sliced(3,4);
            foreach (q; 0 .. 4)
            {
                x[i,q] = h + q/2;
                x[j,q] = h + q%2;
                x[k,q] = x[i,q] + x[j,q] + t;
            }
            auto fit = ols!(OlsStorage.comprehensive)(x, y[]);
            assert(fit.rank == 3);
            T[4] w = [1,0,0,0];
            w[i+1] = 1;
            w[k+1] = t;
            assert(!fit.linearCombination(w[]).estimable);
            assert(!fit.linearCombination!(C.hc3)(w[]).estimable);
            w[k+1] = t+1;
            assert(fit.linearCombination(w[]).estimable);
            assert(fit.linearCombination!(C.hc3)(w[]).estimable);
            w[i+1] = 0;
            assert(!fit.linearCombination(w[]).estimable);
        }

        // An unshifted difference can distinguish nearly equal slopes.
        // For c = (1+d)*(a-h) - (b-h) the intercept is -d*h.
        {
            const h = T(0.0078125) / T.epsilon;
            const d = 16*T.epsilon;
            T[12] x = [h,h,h+1,h+1, h,h+1,h,h+1, 0,-1,1+d,d];
            auto fit = ols(x[].sliced(3,4), y[]);
            T[4] w = [1,0,0,-d*h];
            assert(fit.rank == 3 && fit.linearCombination(w[]).estimable);
            w[3] += 1;
            assert(!fit.linearCombination(w[]).estimable);
        }

        T[6] a = [0,1,0,2,3,2], b = [0,0,1,1,4,3], response = [1,3,4,5,0,3];
        T[24] storage;
        auto x = storage[].sliced(4,6);
        foreach (q; 0 .. 6)
        {
            x[0,q] = a[q];
            x[1,q] = b[q];
            x[2,q] = a[q] + b[q];
            x[3,q] = (q+1) * (is(T == float) ? T(1e-6) : T(1e-20));
        }
        auto fit = ols!(OlsStorage.compact)(x, response[]);
        assert(fit.rank == 4);
        T[5] w = [0,1,0,0,1];
        assert(!fit.linearCombination(w[]).estimable);
        w[3] = 1;
        assert(fit.linearCombination(w[]).estimable);
        w[1] = 0;
        assert(!fit.linearCombination(w[]).estimable);

        auto noConstant = ols!(Intercept.exclude)(x, response[]);
        assert(!noConstant.linearCombination(w[1 .. $]).estimable);
        w[1] = 1;
        assert(noConstant.linearCombination(w[1 .. $]).estimable);

        // The scaled coordinates can all be in range even when the
        // weights on duplicate predictors disagree.
        foreach (m; [T(1), T(3)])
        {
            T[12] copies = [0,1,0,1, 0,m,0,m, 0,0,1,1];
            auto duplicates = ols(copies[].sliced(3,4), y[]);
            const big = T(4) / T.epsilon;
            T[4] c = [big,1,0,0];
            assert(!duplicates.linearCombination(c[]).estimable);
            c[3] = big;
            assert(!duplicates.linearCombination(c[]).estimable);
            c[2] = m;
            assert(duplicates.linearCombination(c[]).estimable);
        }

        // A weak second slope can determine the entire value at a=0.
        a[] = [0,1,0,1,0,1];
        b[] = [0,0,1,1,0,1];
        response[] = [1,2,3,5,4,2];
        foreach (delta; [T.epsilon, 64*T.epsilon])
        {
            foreach (q; 0 .. 6)
            {
                x[0,q] = a[q];
                x[1,q] = b[q];
                x[2,q] = a[q] + delta*b[q];
            }
            auto design = x[0 .. 3, 0 .. 6];
            auto weak = ols(design, response[]);
            T[4] row = [1,0,1,delta];
            auto result = weak.linearCombination(row[]);
            assert(weak.rank == 3 && result.estimable);
            assert(fabs(result.estimate - weak.predict(design)[2]) < 16*T.epsilon);
            row[3] = 1;
            assert(!weak.linearCombination(row[]).estimable);
            if (delta > T.epsilon)
            {
                // A zero intercept weight cannot use the training ranges.
                row[] = [0,0,1,delta];
                assert(weak.linearCombination(row[]).estimable);
            }
        }
    }}
}
