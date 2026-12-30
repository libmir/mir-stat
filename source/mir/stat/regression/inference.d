/++
Classical ordinary least squares inference.

Import `mir.stat.regression` to call these functions on any fitted model,
including a compact fit. All coefficient results follow the original
predictor order with the optional intercept first. Estimating the error
variance requires positive residual degrees of freedom. With none, the
fit remains valid and the corresponding statistics are NaN.
For an exact zero residual norm, a nonzero estimate has an infinite
t-statistic and zero p-value. A zero estimate then gives NaN for both.
Coefficient intervals collapse to their estimates in this case.

Specify a confidence level strictly between zero and one after the other
arguments. Confidence intervals have two rows. Row zero contains the
lower bounds and row one the upper bounds.

The ordinary functions return GC-owned results. The `rc` variants share
ownership through reference counting. Pass a custom allocator after the
fit to a `make` variant and dispose the entire result field once after
its last use. Allocators must supply disjoint, aligned blocks of the
requested sizes and support nonthrowing disposal. Allocator exceptions
propagate. The `try` variants return a checked result or status.

Workspace calls accept flat output and scratch arrays, in that order.
Matrices use row-major storage. Supply exactly the result length and at
least that many scratch elements plus the coefficient count. Both used
buffers must be disjoint from one another and the fit. On failure only
scratch may change. Ordinary array workspace calls allocate no memory.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.inference;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.coefficients: regressionBuffer;
import mir.stat.regression.fit: OlsFit;
import mir.stat.regression.internal.inference: Measure, coefficientsInto, validLevel;
import mir.stat.regression.internal.ols: validateResult;
import std.traits: isInstanceOf, Unqual;

private enum isFit(M) = isInstanceOf!(OlsFit, Unqual!M);
private alias Scalar(M) = Unqual!(typeof(M.init.coefficients[0]));

private template CoefficientAPI(Measure what)
{
    import std.meta: AliasSeq;
    enum intervals = what == Measure.confidence;
    enum matrix = what == Measure.covariance || intervals;
    static if (intervals) alias Level = AliasSeq!real;
    else alias Level = AliasSeq!();

    auto get(M)(scope auto ref const M fit, Level level) if (isFit!M)
    {
        return checked(fit, level).orThrow();
    }

    auto checked(M)(scope auto ref const M fit, Level level) if (isFit!M)
    {
        int unused;
        return allocateResult!(Allocation.gc)(fit, unused, level);
    }

    auto rc(M)(scope auto ref const M fit, Level level) if (isFit!M)
    {
        return checkedRc(fit, level).orThrow();
    }

    auto checkedRc(M)(scope auto ref const M fit, Level level) if (isFit!M)
    {
        int unused;
        return allocateResult!(Allocation.rc)(fit, unused, level);
    }

    auto make(M, A)(scope auto ref const M fit, auto ref A allocator, Level level) if (isFit!M)
    {
        return checkedMake(fit, allocator, level).orThrow();
    }

    auto checkedMake(M, A)(scope auto ref const M fit, auto ref A allocator, Level level) if (isFit!M)
    {
        return allocateResult!(Allocation.custom)(fit, allocator, level);
    }

    private auto allocateResult(Allocation policy, M, A)(scope ref const M model, ref A allocator, Level level)
    {
        static if (policy == Allocation.custom) import std.experimental.allocator: dispose;
        alias T = Scalar!M;
        alias Result = RegressionResult!(AllocatedSlice!(policy, T, matrix ? 2 : 1));
        // Keep RC storage alive if an allocator replaces the original fit.
        scope auto fit = model;
        const k = fit.rank;
        if (!k) return Result(RegressionStatus.uninitialized);
        static if (intervals)
            if (!validLevel(level[0])) return Result(RegressionStatus.invalidConfidenceLevel);
        const rows = intervals ? 2 : matrix ? k : 1;
        const count = rows*k;
        auto status = RegressionStatus.success;
        auto output = regressionBuffer!(policy, T)(allocator, count,
            RegressionStatus.insufficientStorage, status);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom) bool transferred;
        scope(exit) static if (policy == Allocation.custom)
            if (!transferred) allocator.dispose(output.field);
        auto work = regressionBuffer!(policy, T)(allocator, k,
            RegressionStatus.insufficientWorkspace, status);
        if (status != RegressionStatus.success) return Result(status);
        scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
        static if (policy == Allocation.custom)
        {
            status = validateResult(fit.values.lightScope.field, fit.order.lightScope.field,
                output.field, work.field);
            if (status != RegressionStatus.success) return Result(status);
        }
        status = coefficientsInto!what(fit, output.lightScope.field, work.lightScope.field, level);
        if (status != RegressionStatus.success) return Result(status);
        static if (matrix)
        {
            import mir.ndslice.topology: reshape;
            int error;
            auto value = output.reshape([cast(ptrdiff_t) rows, cast(ptrdiff_t) k], error);
            assert(!error);
        }
        else alias value = output;
        static if (policy == Allocation.custom) transferred = true;
        return Result(status, value);
    }

    void workspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work, Level level)
        if (isFit!M && is(T == Scalar!M))
    {
        checkedWorkspace(fit, output, work, level).orThrow();
    }

    RegressionStatus checkedWorkspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work, Level level)
        if (isFit!M && is(T == Scalar!M))
    {
        const k = fit.rank;
        if (!k) return RegressionStatus.uninitialized;
        static if (intervals)
            if (!validLevel(level[0])) return RegressionStatus.invalidConfidenceLevel;
        const rows = intervals ? 2 : matrix ? k : 1;
        const count = rows*k;
        if (output.length != count) return RegressionStatus.invalidStorage;
        if (work.length < count + k) return RegressionStatus.insufficientWorkspace;
        auto status = validateResult(fit.values.lightScope.field, fit.order.lightScope.field,
            output, work[0 .. count+k]);
        if (status != RegressionStatus.success) return status;
        auto staged = work[0 .. count];
        status = coefficientsInto!what(fit, staged, work[count .. count+k], level);
        if (status == RegressionStatus.success) output[] = staged[];
        return status;
    }
}

/// Classical coefficient covariance matrix of shape k by k for k coefficients.
alias covarianceMatrix = CoefficientAPI!(Measure.covariance).get;
/// ditto
alias tryCovarianceMatrix = CoefficientAPI!(Measure.covariance).checked;
/// ditto
alias rcCovarianceMatrix = CoefficientAPI!(Measure.covariance).rc;
/// ditto
alias tryRcCovarianceMatrix = CoefficientAPI!(Measure.covariance).checkedRc;
/// ditto
alias makeCovarianceMatrix = CoefficientAPI!(Measure.covariance).make;
/// ditto
alias tryMakeCovarianceMatrix = CoefficientAPI!(Measure.covariance).checkedMake;
/// ditto
alias covarianceMatrixWithWorkspace = CoefficientAPI!(Measure.covariance).workspace;
/// ditto
alias tryCovarianceMatrixWithWorkspace = CoefficientAPI!(Measure.covariance).checkedWorkspace;

/// Coefficient standard errors, computed without forming the covariance matrix.
alias standardErrors = CoefficientAPI!(Measure.errors).get;
/// ditto
alias tryStandardErrors = CoefficientAPI!(Measure.errors).checked;
/// ditto
alias rcStandardErrors = CoefficientAPI!(Measure.errors).rc;
/// ditto
alias tryRcStandardErrors = CoefficientAPI!(Measure.errors).checkedRc;
/// ditto
alias makeStandardErrors = CoefficientAPI!(Measure.errors).make;
/// ditto
alias tryMakeStandardErrors = CoefficientAPI!(Measure.errors).checkedMake;
/// ditto
alias standardErrorsWithWorkspace = CoefficientAPI!(Measure.errors).workspace;
/// ditto
alias tryStandardErrorsWithWorkspace = CoefficientAPI!(Measure.errors).checkedWorkspace;

/// Signed t-statistics testing each coefficient against zero.
alias tStatistics = CoefficientAPI!(Measure.t).get;
/// ditto
alias tryTStatistics = CoefficientAPI!(Measure.t).checked;
/// ditto
alias rcTStatistics = CoefficientAPI!(Measure.t).rc;
/// ditto
alias tryRcTStatistics = CoefficientAPI!(Measure.t).checkedRc;
/// ditto
alias makeTStatistics = CoefficientAPI!(Measure.t).make;
/// ditto
alias tryMakeTStatistics = CoefficientAPI!(Measure.t).checkedMake;
/// ditto
alias tStatisticsWithWorkspace = CoefficientAPI!(Measure.t).workspace;
/// ditto
alias tryTStatisticsWithWorkspace = CoefficientAPI!(Measure.t).checkedWorkspace;

/// Two-sided Student t probabilities for the coefficient tests.
alias pValues = CoefficientAPI!(Measure.probability).get;
/// ditto
alias tryPValues = CoefficientAPI!(Measure.probability).checked;
/// ditto
alias rcPValues = CoefficientAPI!(Measure.probability).rc;
/// ditto
alias tryRcPValues = CoefficientAPI!(Measure.probability).checkedRc;
/// ditto
alias makePValues = CoefficientAPI!(Measure.probability).make;
/// ditto
alias tryMakePValues = CoefficientAPI!(Measure.probability).checkedMake;
/// ditto
alias pValuesWithWorkspace = CoefficientAPI!(Measure.probability).workspace;
/// ditto
alias tryPValuesWithWorkspace = CoefficientAPI!(Measure.probability).checkedWorkspace;

/// Pointwise confidence intervals. Pass the confidence level last. Rows are lower and upper bounds.
alias confidenceIntervals = CoefficientAPI!(Measure.confidence).get;
/// ditto
alias tryConfidenceIntervals = CoefficientAPI!(Measure.confidence).checked;
/// ditto
alias rcConfidenceIntervals = CoefficientAPI!(Measure.confidence).rc;
/// ditto
alias tryRcConfidenceIntervals = CoefficientAPI!(Measure.confidence).checkedRc;
/// ditto
alias makeConfidenceIntervals = CoefficientAPI!(Measure.confidence).make;
/// ditto
alias tryMakeConfidenceIntervals = CoefficientAPI!(Measure.confidence).checkedMake;
/// ditto
alias confidenceIntervalsWithWorkspace = CoefficientAPI!(Measure.confidence).workspace;
/// ditto
alias tryConfidenceIntervalsWithWorkspace = CoefficientAPI!(Measure.confidence).checkedWorkspace;

/// Infer coefficients from a compact fit.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols!(OlsStorage.compact)(x[], y[]);
    auto se = fit.standardErrors;
    auto cov = fit.covarianceMatrix;
    assert(fabs(se[0] - sqrt(2.0)) < 1e-13 && fabs(se[1] - sqrt(3.0)) < 1e-13);
    assert(fabs(cov[0, 0] - 2) < 1e-13 && fabs(cov[1, 1] - 3) < 1e-13);
    assert(fabs(cov[0, 1]) < 1e-13 && cov[0, 1] == cov[1, 0]);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.regression;
    import std.math: fabs, isNaN, ldexp;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // The two baseline observations have mean 1 and variance 2.
        // The slopes are (y[1] - y[2])/2 and y[2] minus that mean.
        T[8] x = [10, 12, 10, 10, 0, 1, 1, 0];
        T[4] y = [0, 5, 3, 2];
        T[9] expected = [101, -10, 9, -10, 1, -1, 9, -1, 3];
        const fit = rcOls!(OlsStorage.comprehensive)(x[].sliced(2, 4), y[]);
        assert(fit.permutation[1] == 2);
        auto cov = fit.rcCovarianceMatrix;
        auto se = fit.tryRcStandardErrors.orThrow();
        assert(cov.length!0 == 3 && cov.length!1 == 3);
        foreach (i; 0 .. 3)
        {
            assert(fabs(se[i] * se[i] / cov[i, i] - 1) < 8 * T.epsilon);
            foreach (j; 0 .. 3)
                assert(fabs(cov[i, j] / expected[3*i+j] - 1) < 128 * T.epsilon);
        }
        auto saturated = ols(y[0 .. 2], y[0 .. 2]);
        assert(isNaN(saturated.standardErrors[0]) && isNaN(saturated.covarianceMatrix[1, 1]));

        // Variance and inverse predictor scale need not be representable
        // separately. The slope and its standard error are both one.
        foreach (e; [T.max_exp - 4, T.min_exp + 4])
        {
            const a = ldexp(T(1), e);
            T[2] axis = [a, 0], response = [a, a];
            auto scaled = ols!"~ . - 1"(axis[], response[]);
            assert(scaled.standardErrors[0] == 1 && scaled.covarianceMatrix[0, 0] == 1);
        }
    }}
}

/// Compute a covariance matrix using only stack buffers.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    enum size = olsWorkspaceSize!double(1, 3);
    double[3] x = [10, 11, 12], y = [2, 1, 6];
    double[size.result] data;
    double[size.work] work;
    size_t[size.order] order;
    auto model = tryOlsWithWorkspace(x[], y[], data[], work[], order[]);
    assert(model.status == RegressionStatus.success);
    double[4] covariance;
    double[6] scratch;
    auto status = model.value.tryCovarianceMatrixWithWorkspace(covariance[], scratch[]);
    assert(status == RegressionStatus.success);
    assert(fabs(covariance[0] - 365) < 1e-11 && fabs(covariance[1] + 33) < 1e-12);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.exception: assertThrown;
    alias S = RegressionStatus;
    OlsFit!double empty;
    assert(empty.tryStandardErrors.status == S.uninitialized);
    assertThrown!RegressionException(empty.covarianceMatrix);
    double[3] x = [0, 1, 2], y = [2, 1, 6];
    auto fit = ols(x[], y[]);
    double[2] outp = 42;
    double[4] work;
    assert(empty.tryStandardErrorsWithWorkspace(outp[], work[]) == S.uninitialized);
    assert(fit.tryCovarianceMatrixWithWorkspace(outp[], work[]) == S.invalidStorage);
    assert(fit.tryStandardErrorsWithWorkspace(outp[], work[1 .. $]) == S.insufficientWorkspace);
    assert(fit.tryStandardErrorsWithWorkspace(work[0 .. 2], work[]) == S.invalidStorage);
    assert(outp[0] == 42 && outp[1] == 42);
    fit.standardErrorsWithWorkspace(outp[], work[]);
    assert(outp[] == fit.standardErrors);

    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    const tiny = ldexp(1.0, -600);
    double[6] a = [1, 0, 0, 1, tiny, 0];
    double[3] b = [0, 0, tiny];
    auto ill = ols!"~ . - 1"(a[].sliced(2, 3), b[], 0);
    assert(ill.covarianceMatrix.field == [1.0, -1, -1, 1]);
    // A still smaller pivot makes even the first solve unrepresentable.
    a[4] = ldexp(1.0, -1070);
    auto singular = ols!"~ . - 1"(a[].sliced(2, 3), b[], 0);
    outp[] = 42;
    assert(singular.tryStandardErrorsWithWorkspace(outp[], work[]) == S.numericalFailure);
    assert(outp[0] == 42 && outp[1] == 42);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.stat.regression;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    alias S = RegressionStatus;
    static struct Stack
    {
        void[][2] blocks;
        size_t live;
        size_t capacity;
        Exception failure;

        void[] allocate(size_t bytes)
        {
            if (live == capacity)
            {
                if (failure !is null) throw failure;
                return null;
            }
            return blocks[live++] = Mallocator.instance.allocate(bytes);
        }

        bool deallocate(void[] block) nothrow
        {
            assert(live && blocks[live-1] is block);
            --live;
            return Mallocator.instance.deallocate(block);
        }
    }
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols(x[], y[]);
    Stack stack;
    assert(fit.tryMakeCovarianceMatrix(stack).status == S.insufficientStorage);
    stack.capacity = 1;
    assert(fit.tryMakeStandardErrors(stack).status == S.insufficientWorkspace && !stack.live);
    stack.failure = new Exception("inference allocation");
    try
    {
        cast(void) fit.tryMakeStandardErrors(stack);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    stack.capacity = 2;
    auto cov = fit.makeCovarianceMatrix(stack);
    assert(stack.live == 1 && cov == fit.covarianceMatrix);
    stack.dispose(cov.field);
    assert(!stack.live);
}

/// Overall test of the joint null hypothesis that all slopes are zero.
struct OlsFTest(T)
{
    /// Observed ratio of regression and residual mean squares.
    T statistic;
    /// Upper-tail probability.
    T pValue;
    /// Tested slopes, excluding an optional intercept.
    size_t numeratorDegreesOfFreedom;
    /// Observations minus rank.
    size_t denominatorDegreesOfFreedom;
}

/++
Compare the fitted model with a constant mean, or with zero if the
intercept was excluded. A model with no slopes or no residual degrees
of freedom has an undefined test. Zero residual variation gives infinity
and p = 0 if explained variation is positive, otherwise both are NaN.
+/
auto fTest(M)(scope auto ref const M fit) if (isFit!M)
{
    return tryFTest(fit).orThrow();
}

/// Checked overall F-test. No allocation or additional factorization is needed.
auto tryFTest(M)(scope auto ref const M fit) if (isFit!M)
{
    import mir.stat.distribution.f: fCCDF;
    import mir.stat.regression.internal.ols: restoreScale;
    alias T = Scalar!M;
    static if (is(T == float)) alias F = double;
    else alias F = T;
    alias Result = RegressionResult!(OlsFTest!T);
    if (!fit.rank) return Result(RegressionStatus.uninitialized);
    OlsFTest!T test;
    const p = test.numeratorDegreesOfFreedom = fit.predictors;
    const df = test.denominatorDegreesOfFreedom = fit.residualDegreesOfFreedom;
    const model = fit.state.explained;
    const error = fit.state.residual;
    if (p && df && (model.fraction || error.fraction))
    {
        if (!error.fraction)
        {
            test.statistic = T.infinity;
            test.pValue = 0;
        }
        else
        {
            const ratio = F(model.fraction) / error.fraction;
            const shift = model.exponent - error.exponent;
            const value = restoreScale(ratio * ratio * df / p, 2 * shift);
            test.statistic = cast(T) value;
            if (value == F.infinity && df <= 2)
            {
                // F overflow need not zero the tail. For these two degrees
                // of freedom the leading incomplete-beta term suffices
                // since the relative correction is of order 1/F.
                import mir.math.internal.log_beta: logBeta;
                import std.math: exp;
                test.pValue = cast(T)(df == 1 ?
                    restoreScale(2 * exp(-logBeta(F(0.5), F(p)/2)) / ratio, -shift) :
                    restoreScale(F(p) / (2 * ratio * ratio), -2 * shift));
            }
            else test.pValue = cast(T) fCCDF(value, F(p), F(df));
        }
    }
    return Result(RegressionStatus.success, test);
}

/// Coefficient tests and pointwise intervals for a line.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    // The residual has one degree of freedom. The 50% Cauchy critical
    // value is one, and the single-slope F statistic is t squared.
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    const fit = ols(x[], y[]);
    auto t = fit.tStatistics;
    auto p = fit.pValues;
    auto ci = fit.confidenceIntervals(0.5);
    auto test = fit.fTest;
    assert(fabs(t[1] - 2/sqrt(3.0)) < 1e-13);
    assert(fabs(ci[0, 1] - (2-sqrt(3.0))) < 1e-13);
    assert(fabs(ci[1, 1] - (2+sqrt(3.0))) < 1e-13);
    assert(test.numeratorDegreesOfFreedom == 1 && test.denominatorDegreesOfFreedom == 1);
    assert(fabs(test.statistic - 4.0/3) < 1e-13 && fabs(test.pValue - p[1]) < 1e-13);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, isNaN, PI, tan;
    import std.meta: AliasSeq;
    import std.exception: assertThrown;
    alias S = RegressionStatus;
    OlsFit!double empty;
    assert(empty.tryFTest.status == S.uninitialized);
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // With one residual degree of freedom t follows a Cauchy law.
        T[2] x = [1, 0], y = [-1, 1];
        auto fit = ols!"~ . - 1"(x[], y[]);
        assert(fit.tStatistics[0] == -1);
        assert(fabs(fit.pValues[0] - 0.5) < 2e-6);
        assert(fabs(fit.fTest.pValue - 0.5) < 2e-6);
        assert(fit.fTest.statistic == 1);
        auto ci = fit.rcConfidenceIntervals(0.95);
        assert(ci.length!0 == 2 && ci.length!1 == 1);
        assert(fabs(ci[1, 0] + 1 - tan(0.475L * PI)) < 2e-6);
        y[0] = 0;
        auto zero = ols!"~ . - 1"(x[], y[]);
        foreach (level; [0.25L, 1e-20L])
        {
            auto bounds = zero.confidenceIntervals(level);
            assert(fabs(bounds[1, 0] / tan(level * PI / 2) - 1) < 2e-6);
        }
        assert(zero.fTest.statistic == 0 && zero.fTest.pValue == 1);
        auto saturated = ols(x[], y[]);
        assert(isNaN(saturated.pValues[0]) && isNaN(saturated.fTest.statistic));
        assert(isNaN(saturated.confidenceIntervals(0.95)[0, 1]));
        assert(isNaN(ols!"~ 1"(x[], y[]).fTest.pValue));
        y[] = 0;
        auto flat = ols!"~ . - 1"(x[], y[]);
        assert(isNaN(flat.fTest.pValue) && isNaN(flat.tStatistics[0]) && isNaN(flat.pValues[0]));
        y[0] = -3;
        auto exact = ols!"~ . - 1"(x[], y[]);
        assert(exact.tStatistics[0] == -T.infinity && exact.pValues[0] == 0);
        assert(exact.fTest.statistic == T.infinity && exact.fTest.pValue == 0);
        assert(exact.confidenceIntervals(0.95).field == [T(-3), T(-3)]);
        foreach (level; [0.0, 1.0, -1.0, double.infinity, double.nan])
            assert(exact.tryConfidenceIntervals(level).status == S.invalidConfidenceLevel);
        assertThrown!RegressionException(exact.confidenceIntervals(1));
    }}
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    alias S = RegressionStatus;
    enum size = olsWorkspaceSize!(double, "~ . - 1")(1, 2);
    double[2] x = [1, 0], y = [1, 1], result = 42;
    double[size.result] data;
    double[size.work] work;
    size_t[size.order] order;
    auto model = tryOlsWithWorkspace!"~ . - 1"(x[], y[], data[], work[], order[]);
    assert(model.status == S.success);
    assert(model.value.tryConfidenceIntervalsWithWorkspace(result[], work[], 1) == S.invalidConfidenceLevel);
    assert(result[0] == 42 && result[1] == 42);
    assert(model.value.tryConfidenceIntervalsWithWorkspace(result[], work[], 0.5) == S.success);
    assert(fabs(result[0]) < 1e-14 && fabs(result[1] - 2) < 1e-14);
    assert(model.value.tryPValuesWithWorkspace(result[0 .. 1], work[]) == S.success);
    assert(fabs(result[0] - 0.5) < 1e-14);
    assert(model.value.tryFTest.status == S.success);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: ldexp, fabs, PI, isFinite;
    double[3] x = [1, 0, 0], y = [1, ldexp(1.0, -512), 0];
    auto two = ols!"~ . - 1"(x[], y[]);
    assert(two.fTest.statistic == double.infinity);
    assert(two.fTest.pValue == double.min_normal / 8);
    y[1] = double.min_normal / 8;
    auto one = ols!"~ . - 1"(x[0 .. 2], y[0 .. 2]);
    assert(one.fTest.statistic == double.infinity && one.tStatistics[0] == double.infinity);
    assert(fabs(one.fTest.pValue / y[1] - 2/PI) < 1e-13);
    assert(fabs(one.pValues[0] / y[1] - 2/PI) < 1e-13);
    y[0] = double.max / 2;
    y[1] = double.max / 8;
    auto wide = ols!"~ . - 1"(x[0 .. 2], y[0 .. 2]).confidenceIntervals(0.93);
    assert(isFinite(wide[0, 0]) && wide[1, 0] == double.infinity);

    // The fitted slope rounds to one subnormal unit and its standard
    // error to zero. Their ratio is three in the coordinates of the solve.
    x[0] = ldexp(1.0, 1022);
    y[0] = ldexp(3.0, -54);
    y[1] = ldexp(1.0, -54);
    auto tiny = ols!"~ . - 1"(x[0 .. 2], y[0 .. 2]);
    assert(tiny.tStatistics[0] == 3 && tiny.fTest.statistic == 9);
    assert(fabs(tiny.pValues[0] - tiny.fTest.pValue) < 1e-14);
    y[1] *= 2;
    auto ci = ols!"~ . - 1"(x[0 .. 2], y[0 .. 2]).confidenceIntervals(0.5);
    assert(ci[0, 0] == 0 && ci[1, 0] == double.min_normal * double.epsilon);
    static if (real.min_exp < double.min_exp)
    {
        x[0] = 1;
        y[0] = 0;
        y[1] = ldexp(1.0, 1000);
        const level = ldexp(1.0L, -1100);
        auto narrow = ols!"~ . - 1"(x[0 .. 2], y[0 .. 2]).confidenceIntervals(level);
        assert(fabs(ldexp(narrow[1, 0], 100) - PI/2) < 1e-14);
    }
}
