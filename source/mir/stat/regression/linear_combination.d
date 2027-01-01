/++
Individual linear combinations of fitted OLS coefficients.

Supply a finite weight for each coefficient in original order, including
the intercept first when present. The weights need not sum to zero.
A combination is estimable when its weights lie in the row space of the
retained design. With duplicate predictors the sum of their slopes can
be estimable even when neither slope is individually identifiable.
This differs from reporting coefficients for a pivot-selected subset.

Non-estimable combinations return successfully with estimable == false
and NaN statistics. A saturated fit can still estimate a combination,
but has no residual degrees of freedom for inference. All-zero weights
give a deterministic zero with interval [0, 0] and undefined tests.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2027 Mir Stat Authors.
+/
module mir.stat.regression.linear_combination;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.inference: CovarianceEstimator, Scalar, isFit;
import mir.stat.regression.internal.linear_combination: Combination, prepareCombination;
import mir.stat.regression.internal.inference: statistic, testProbability, bounds, criticalValue, validLevel;
import mir.stat.regression.internal.ols: restoreScale;
import mir.stat.internal.linearAlgebra.types: vector, Element, asView;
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
    private F center, se;
    private int base, shift;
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
        const common = !q || (center && base > e) ? base : e;
        const delta = restoreScale(center, base-common) - restoreScale(q, e-common);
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

private auto calculate(M, V, T)(scope ref const M fit, scope ref V weights, scope T[] work)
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
    if (!result.identified) return Result(S.success, result);

    int e;
    result.center = frexp(combination.center, e);
    result.base = combination.base + e;
    if (!isFinite(result.estimate)) return Result(S.numericalFailure);
    if (result.zero) result.se = 0;
    else if (result.df)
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

/// Compute a linear combination using temporary GC scratch.
auto linearCombination(M, W)(scope auto ref const M fit, scope auto ref W weights)
    if (compatible!(M, W))
{
    return tryLinearCombination(fit, weights).orThrow();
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

/// Checked form of linearCombination. Input exceptions propagate.
auto tryLinearCombination(M, W)(scope auto ref const M model, scope auto ref W weights)
    if (compatible!(M, W))
{
    alias T = Scalar!M;
    alias Result = RegressionResult!(OlsLinearCombination!T);
    scope auto fit = model;
    if (!fit.coefficientCount) return Result(S.uninitialized);
    auto c = weights.asView;
    if (c.length != fit.coefficientCount) return Result(S.invalidDimensions);
    auto work = new T[2*c.length];
    return calculate(fit, c, work);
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
