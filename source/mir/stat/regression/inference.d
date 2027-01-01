/++
Classical and heteroskedasticity-consistent ordinary least squares inference.

Import `mir.stat.regression` for inference on fitted models. Classical
inference supports all storage policies. Coefficients follow the original
predictor order with the optional intercept first. Aliased coefficients
have NaN statistics, including both interval endpoints and their entire
covariance rows and columns. Inference for the remaining coefficients
uses the independent columns selected by pivoted QR. Estimating the error
variance requires positive residual degrees of freedom. With none, the
fit remains valid and the corresponding statistics are NaN.
For an exact zero residual norm, a nonzero estimate has an infinite
t-statistic and zero p-value. A zero estimate then gives NaN for both.
Coefficient intervals collapse to their estimates in this case.

Coefficient inference defaults to classical standard errors.
Select $(D CovarianceEstimator.hc0) through $(D CovarianceEstimator.hc3) for independent
errors with unequal variance. HC0 weights each observation by its squared
residual. HC1 multiplies HC0 by n/(n-rank). HC2 and HC3 divide the HC0
weights by 1-h and (1-h) squared, respectively, using training leverage h.
If any complement is zero or unresolved, all HC2 and HC3 entries are NaN.
The same applies when cancellation prevents recovering the residual of
a dominant predictor observation without its original response. A
comprehensive fit retains the response for that recovery.

For example, use $(D fit.standardErrors!(CovarianceEstimator.hc3)(x))
or $(D fit.confidenceIntervals!(CovarianceEstimator.hc3)(x, 0.95)).
Robust coefficient tests and intervals use an approximate Student t
reference with n-rank degrees of freedom. This choice does not change
the fitted values, classical overall F-test or prediction intervals.

For robust inference a standard fit requires the original predictors in training order, including
aliased predictors and excluding the implicit intercept. A comprehensive
fit can omit the predictors. Compact fits lack residuals and support only
classical inference. The supplied design must be repeatable because near-unit
leverage may require additional passes. Shape and finiteness are checked
for predictors used by the model. For an intercept-only formula, only
the observation count matters. The caller is responsible for the identity
and order of the data.

With one residual degree of freedom, squared residuals can be recovered
from the residual norm and leverage. With more degrees of freedom, if
subnormal residuals lose bits on conversion to response units or cannot
be protected during projection, robust inference reports numericalFailure
unless the affected row can be recovered. The original fit remains valid.

Specify a confidence level strictly between zero and one after the other
arguments. Confidence intervals have two rows. Row zero contains the
lower bounds and row one the upper bounds. For intervals at new points,
supply the predictors as for $(D fit.predict), before any workspace
arguments. Each column corresponds to one new observation. Non-estimable points
have NaN in both bounds, as for point prediction. The mean
interval estimates the conditional mean. The prediction interval also
includes the variance of one independent new error.

The ordinary array functions return GC-owned results. The `rc` variants share
ownership through reference counting. Pass a custom allocator after the
fit to a `make` variant and dispose the entire field of a nonempty result
once after its last use. Allocators must supply disjoint, aligned blocks
of the requested sizes and support nonthrowing disposal. The `try` variants
return a checked result or status. Exceptions from allocators and computed
inputs propagate even on checked calls.

Workspace calls accept flat output and scratch arrays, in that order.
Matrices use row-major storage. Let k be the coefficient count and m
the exact output length in elements. Supply at least $(D m + k) scratch
elements for classical coefficient statistics and $(D m + 2*k) for intervals at
new points. For robust inference use the corresponding WorkspaceSize query
with the same estimator. Empty predictions require no scratch. Both used buffers must
be disjoint from one another, the fit and the predictors, including any
storage hidden behind a computed input. On failure only scratch may
change. Ordinary array workspace calls allocate no memory.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.inference;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.coefficients: regressionBuffer;
import mir.stat.regression.fit: OlsFit, OlsStorage;
import mir.stat.regression.internal.hc: hcScratch, hcInto;
import mir.stat.regression.internal.inference: Measure, coefficientsInto, validLevel;
import mir.stat.regression.internal.ols: compatibleOls, validateResult;
import std.traits: isInstanceOf, Unqual;

package(mir.stat.regression) enum isFit(M) = isInstanceOf!(OlsFit, Unqual!M);
package(mir.stat.regression) alias Scalar(M) = Unqual!(typeof(M.init.coefficients[0]));

/// Choice of coefficient covariance estimator for an existing fit.
enum CovarianceEstimator
{
    classical, /// Common error variance.
    hc0,       /// Squared residuals.
    hc1,       /// HC0 multiplied by n / (n - rank).
    hc2,       /// Squared residuals divided by 1 - leverage.
    hc3,       /// Squared deleted residuals.
}

private alias C = CovarianceEstimator;

package(mir.stat.regression) enum available(C method, M) = isFit!M && (method == C.classical ||
    (method >= C.hc0 && method <= C.hc3 && M.storage != OlsStorage.compact));

package(mir.stat.regression) enum accepts(C method, M, X) = available!(method, M) &&
    (method == C.classical ? is(X == typeof(null)) :
    is(X == typeof(null)) ? M.storage == OlsStorage.comprehensive : compatibleOls!(X, Scalar!M[]));

private template Sizes(Measure what)
{
    size_t get(C method = C.classical, M)(scope auto ref const M fit) if (available!(method, M))
    {
        return checked!method(fit).orThrow();
    }

    RegressionResult!size_t checked(C method = C.classical, M)(scope auto ref const M fit)
        if (available!(method, M))
    {
        alias Result = RegressionResult!size_t;
        const k = fit.coefficientCount;
        if (!k) return Result(RegressionStatus.uninitialized);
        // The fit already owns at least k*k + 4*k elements. Even
        // three such blocks fit in size_t before conversion to bytes.
        const used = Buffers!(what, method).stagedRows(k) * k + Buffers!(what, method).scratchSize(fit);
        if (used > size_t.max / Scalar!M.sizeof) return Result(RegressionStatus.invalidDimensions);
        return Result(RegressionStatus.success, used);
    }
}

private template CoefficientAPI(Measure what)
{
    auto get(M)(scope auto ref const M fit) if (isFit!M)
    {
        return checked(fit).orThrow();
    }

    auto checked(M)(scope auto ref const M fit) if (isFit!M)
    {
        int unused;
        return Buffers!what.allocateResult!(Allocation.gc)(fit, unused, null);
    }

    auto rc(M)(scope auto ref const M fit) if (isFit!M)
    {
        return checkedRc(fit).orThrow();
    }

    auto checkedRc(M)(scope auto ref const M fit) if (isFit!M)
    {
        int unused;
        return Buffers!what.allocateResult!(Allocation.rc)(fit, unused, null);
    }

    auto make(M, A)(scope auto ref const M fit, auto ref A allocator) if (isFit!M)
    {
        return checkedMake(fit, allocator).orThrow();
    }

    auto checkedMake(M, A)(scope auto ref const M fit, auto ref A allocator) if (isFit!M)
    {
        return Buffers!what.allocateResult!(Allocation.custom)(fit, allocator, null);
    }

    void workspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work)
        if (isFit!M && is(T == Scalar!M))
    {
        checkedWorkspace(fit, output, work).orThrow();
    }

    RegressionStatus checkedWorkspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work)
        if (isFit!M && is(T == Scalar!M))
    {
        return Buffers!what.into(fit, null, output, work);
    }


    auto get(C method, M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(method, M, X))
    {
        return checked!method(fit, x).orThrow();
    }

    auto checked(C method, M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(method, M, X))
    {
        int unused;
        return Buffers!(what, method).allocateResult!(Allocation.gc)(fit, unused, x);
    }

    auto rc(C method, M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(method, M, X))
    {
        return checkedRc!method(fit, x).orThrow();
    }

    auto checkedRc(C method, M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(method, M, X))
    {
        int unused;
        return Buffers!(what, method).allocateResult!(Allocation.rc)(fit, unused, x);
    }

    auto make(C method, M, A, X = typeof(null))(scope auto ref const M fit, auto ref A allocator,
        scope auto ref X x = X.init) if (accepts!(method, M, X))
    {
        return checkedMake!method(fit, allocator, x).orThrow();
    }

    auto checkedMake(C method, M, A, X = typeof(null))(scope auto ref const M fit, auto ref A allocator,
        scope auto ref X x = X.init) if (accepts!(method, M, X))
    {
        return Buffers!(what, method).allocateResult!(Allocation.custom)(fit, allocator, x);
    }

    void workspace(C method, M, T)(scope auto ref const M fit, scope T[] output, scope T[] work)
        if (accepts!(method, M, typeof(null)) && is(T == Scalar!M))
    {
        checkedWorkspace!method(fit, output, work).orThrow();
    }

    RegressionStatus checkedWorkspace(C method, M, T)(scope auto ref const M fit,
        scope T[] output, scope T[] work) if (accepts!(method, M, typeof(null)) && is(T == Scalar!M))
    {
        return Buffers!(what, method).into(fit, null, output, work);
    }

    void workspace(C method, M, X, T)(scope auto ref const M fit, scope auto ref X x,
        scope T[] output, scope T[] work) if (accepts!(method, M, X) && is(T == Scalar!M))
    {
        checkedWorkspace!method(fit, x, output, work).orThrow();
    }

    RegressionStatus checkedWorkspace(C method, M, X, T)(scope auto ref const M fit,
        scope auto ref X x, scope T[] output, scope T[] work)
        if (accepts!(method, M, X) && is(T == Scalar!M))
    {
        return Buffers!(what, method).into(fit, x, output, work);
    }
}

private template PredictionAPI(Measure what)
{
    auto get(M, X)(scope auto ref const M fit, scope auto ref X x, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]))
    {
        return checked(fit, x, level).orThrow();
    }

    auto checked(M, X)(scope auto ref const M fit, scope auto ref X x, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]))
    {
        int unused;
        return Buffers!what.allocateResult!(Allocation.gc)(fit, unused, x, level);
    }

    auto rc(M, X)(scope auto ref const M fit, scope auto ref X x, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]))
    {
        return checkedRc(fit, x, level).orThrow();
    }

    auto checkedRc(M, X)(scope auto ref const M fit, scope auto ref X x, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]))
    {
        int unused;
        return Buffers!what.allocateResult!(Allocation.rc)(fit, unused, x, level);
    }

    auto make(M, X, A)(scope auto ref const M fit, auto ref A allocator, scope auto ref X x, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]))
    {
        return checkedMake(fit, allocator, x, level).orThrow();
    }

    auto checkedMake(M, X, A)(scope auto ref const M fit, auto ref A allocator, scope auto ref X x, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]))
    {
        return Buffers!what.allocateResult!(Allocation.custom)(fit, allocator, x, level);
    }

    void workspace(M, X, T)(scope auto ref const M fit, scope auto ref X x, scope T[] output, scope T[] work, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]) && is(T == Scalar!M))
    {
        checkedWorkspace(fit, x, output, work, level).orThrow();
    }

    RegressionStatus checkedWorkspace(M, X, T)(scope auto ref const M fit, scope auto ref X x,
        scope T[] output, scope T[] work, real level)
        if (isFit!M && compatibleOls!(X, Scalar!M[]) && is(T == Scalar!M))
    {
        return Buffers!what.into(fit, x, output, work, level);
    }
}

package(mir.stat.regression) template SummaryBuffers(C method = C.classical)
{
    alias size = Sizes!(Measure.report).get;
    alias checkedSize = Sizes!(Measure.report).checked;
    alias allocate = Buffers!(Measure.report, method).allocateResult;
    alias into = Buffers!(Measure.report, method).into;
}

private template Buffers(Measure what, C method = C.classical)
{
    import mir.stat.internal.linearAlgebra.types: isObservationSelection, observationColumns;
    import mir.stat.regression.internal.ols: validatePrediction;
    import mir.stat.regression.internal.inference: predictionsInto;
    import mir.ndslice.slice: toSlice;

    enum predict = what == Measure.mean || what == Measure.prediction;
    enum robust = method != C.classical;
    enum report = what == Measure.report;

    // Only the three inference rows need staging. The estimates can
    // be copied from the fit once the calculation has succeeded.
    size_t stagedRows(size_t k) @safe pure nothrow @nogc
    {
        return report ? 3 : intervals ? 2 : matrix ? k : 1;
    }

    size_t scratchSize(M)(scope ref const M fit)
    {
        static if (robust) return hcScratch!what(fit.coefficientCount, fit.rank);
        else return (predict ? 2 : 1) * fit.coefficientCount;
    }

    enum intervals = predict || what == Measure.confidence;
    enum matrix = what == Measure.covariance || intervals;

    private RegressionStatus shape(M, X)(scope ref const M fit, scope ref X input,
        real level, out size_t columns)
    {
        if (!fit.coefficientCount) return RegressionStatus.uninitialized;
        static if (intervals)
            if (!validLevel(level)) return RegressionStatus.invalidConfidenceLevel;
        static if (predict)
        {
            auto status = fit.predictionShape(input, columns);
            if (status != RegressionStatus.success) return status;
            if (columns > size_t.max / Scalar!M.sizeof / 2)
                return RegressionStatus.invalidDimensions;
        }
        else
        {
            columns = fit.coefficientCount;
            static if (robust)
            {
                const size = Sizes!what.checked!method(fit);
                if (size.status != RegressionStatus.success) return size.status;
                static if (!is(X == typeof(null)))
                {
                    size_t n;
                    auto status = fit.predictionShape(input, n);
                    if (status != RegressionStatus.success) return status;
                    if (n != fit.observations) return RegressionStatus.invalidDimensions;
                }
            }
        }
        return RegressionStatus.success;
    }

    auto allocateResult(Allocation policy, M, A, X)(scope ref const M model, ref A allocator,
        scope auto ref X x, real level = 0)
    {
        static if (policy == Allocation.custom) import std.experimental.allocator: dispose;
        alias T = Scalar!M;
        alias Slice = AllocatedSlice!(policy, T, matrix ? 2 : 1);
        alias Result = RegressionResult!Slice;
        // An input conversion or allocator may replace the original fit.
        scope auto fit = model;
        static if (is(X == typeof(null))) alias input = x;
        else static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        size_t columns;
        auto status = shape(fit, input, level, columns);
        if (status != RegressionStatus.success) return Result(status);
        const rows = stagedRows(fit.coefficientCount);
        const offset = report ? columns : 0;
        const count = rows * columns + offset;
        static if (predict)
            if (!count) return Result(status, Slice([size_t(2), 0], typeof(Slice.init._iterator).init));
        auto output = regressionBuffer!(policy, T)(allocator, count,
            RegressionStatus.insufficientStorage, status);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom) bool transferred;
        scope(exit) static if (policy == Allocation.custom)
            if (!transferred) allocator.dispose(output.field);
        // Classical summaries can borrow the estimates row as solve scratch.
        enum reuse = report && !robust;
        const scratch = reuse ? 0 : scratchSize(fit);
        auto buffer = scratch ? regressionBuffer!(policy, T)(allocator, scratch,
            RegressionStatus.insufficientWorkspace, status) : typeof(output).init;
        if (status != RegressionStatus.success) return Result(status);
        scope(exit) static if (policy == Allocation.custom)
            if (scratch) allocator.dispose(buffer.field);
        static if (policy == Allocation.custom)
        {
            status = check(fit, input, output.field, buffer.field);
            if (status != RegressionStatus.success) return Result(status);
        }
        auto block = output.lightScope.field;
        auto work = reuse ? block[0 .. offset] : buffer.lightScope.field;
        status = compute(fit, input, block[offset .. $], work, level);
        if (status != RegressionStatus.success) return Result(status);
        static if (report) block[0 .. columns] = fit.values.lightScope.field[0 .. columns];
        static if (matrix)
        {
            import mir.ndslice.topology: reshape;
            int error;
            auto value = output.reshape([cast(ptrdiff_t) rows, cast(ptrdiff_t) columns], error);
            assert(!error);
        }
        else alias value = output;
        static if (policy == Allocation.custom) transferred = true;
        return Result(status, value);
    }

    RegressionStatus into(M, X, T)(scope ref const M model, scope auto ref X x,
        scope T[] output, scope T[] work, real level = 0)
    {
        static if (!is(X == typeof(null)))
        {
            scope auto fit = model;
            static if (isObservationSelection!X) auto input = observationColumns(x);
            else auto input = x.toSlice;
        }
        else
        {
            alias fit = model;
            alias input = x;
        }
        size_t columns;
        auto status = shape(fit, input, level, columns);
        if (status != RegressionStatus.success) return status;
        const count = stagedRows(fit.coefficientCount) * columns;
        const offset = report ? columns : 0;
        if (output.length != count + offset) return RegressionStatus.invalidStorage;
        static if (predict) if (!count) return RegressionStatus.success;
        const used = count + scratchSize(fit);
        if (work.length < used) return RegressionStatus.insufficientWorkspace;
        status = check(fit, input, output, work[0 .. used]);
        if (status != RegressionStatus.success) return status;
        auto staged = work[0 .. count];
        status = compute(fit, input, staged, work[count .. used], level);
        if (status == RegressionStatus.success)
        {
            static if (report) output[0 .. offset] = fit.values.lightScope.field[0 .. offset];
            output[offset .. $] = staged[];
        }
        return status;
    }

    private RegressionStatus check(M, X, T)(scope ref const M fit, scope ref X input,
        scope T[] output, scope T[] work)
    {
        auto values = fit.values.lightScope.field;
        auto order = fit.order.lightScope.field;
        static if (!is(X == typeof(null))) return validatePrediction(input, values, order, output, work);
        else return validateResult(values, order, output, work);
    }

    private RegressionStatus compute(M, X, T)(scope ref const M fit, scope ref X input,
        scope T[] output, scope T[] work, real level)
    {
        static if (predict) return predictionsInto!what(fit, input, output, work, level);
        else static if (robust)
        {
            static if (is(X == typeof(null))) auto design = fit.design.lightScope;
            else alias design = input;
            return hcInto!(method, what)(fit, design, output, work, level);
        }
        else return coefficientsInto!what(fit, output, work, level);
    }
}

/// Coefficient covariance matrix of shape k by k for k coefficients.
alias covarianceMatrix = CoefficientAPI!(Measure.covariance).get;

/// Compare supplied and retained designs for HC3.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    double[4] x = [0, 1, 2, 3], y = [1, 3, 2, 5];
    auto fit = ols(x[], y[]);
    auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
    assert(fit.covarianceMatrix!(CovarianceEstimator.classical) == fit.covarianceMatrix);
    auto se = fit.standardErrors!(CovarianceEstimator.hc3)(x[]);
    assert(se == full.standardErrors!(CovarianceEstimator.hc3));
    auto v = fit.covarianceMatrix!(CovarianceEstimator.hc3)(x[]);
    assert(v[1, 0] == v[0, 1]);
    double[4] output;
    double[18] work;
    assert(fit.covarianceMatrixWorkspaceSize!(CovarianceEstimator.hc3) == work.length);
    full.covarianceMatrixWithWorkspace!(CovarianceEstimator.hc3)(output[], work[]);
    assert(output[] == v.field);
    fit.covarianceMatrixWithWorkspace!(CovarianceEstimator.hc3)(x[], output[], work[]);
    assert(output[] == v.field);
}

/// Checked coefficient covariance matrix.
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

/// Scratch elements for the corresponding workspace call, including staged output.
alias covarianceMatrixWorkspaceSize = Sizes!(Measure.covariance).get;
/// ditto
alias tryCovarianceMatrixWorkspaceSize = Sizes!(Measure.covariance).checked;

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

/// Scratch elements for the corresponding workspace call, including staged output.
alias standardErrorsWorkspaceSize = Sizes!(Measure.errors).get;
/// ditto
alias tryStandardErrorsWorkspaceSize = Sizes!(Measure.errors).checked;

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

/// Scratch elements for the corresponding workspace call, including staged output.
alias tStatisticsWorkspaceSize = Sizes!(Measure.t).get;
/// ditto
alias tryTStatisticsWorkspaceSize = Sizes!(Measure.t).checked;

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

/// Scratch elements for the corresponding workspace call, including staged output.
alias pValuesWorkspaceSize = Sizes!(Measure.probability).get;
/// ditto
alias tryPValuesWorkspaceSize = Sizes!(Measure.probability).checked;

/// Pointwise confidence intervals. Pass the confidence level last. Rows are lower and upper bounds.
auto confidenceIntervals(M)(scope auto ref const M fit, real level)
    if (isFit!M)
{
    return tryConfidenceIntervals(fit, level).orThrow();
}

/// ditto
auto tryConfidenceIntervals(M)(scope auto ref const M fit, real level)
    if (isFit!M)
{
    int unused;
    return Buffers!(Measure.confidence).allocateResult!(Allocation.gc)(fit, unused, null, level);
}

/// ditto
auto rcConfidenceIntervals(M)(scope auto ref const M fit, real level)
    if (isFit!M)
{
    return tryRcConfidenceIntervals(fit, level).orThrow();
}

/// ditto
auto tryRcConfidenceIntervals(M)(scope auto ref const M fit, real level)
    if (isFit!M)
{
    int unused;
    return Buffers!(Measure.confidence).allocateResult!(Allocation.rc)(fit, unused, null, level);
}

/// ditto
auto makeConfidenceIntervals(M, A)(scope auto ref const M fit, auto ref A allocator, real level)
    if (isFit!M)
{
    return tryMakeConfidenceIntervals(fit, allocator, level).orThrow();
}

/// ditto
auto tryMakeConfidenceIntervals(M, A)(scope auto ref const M fit, auto ref A allocator, real level)
    if (isFit!M)
{
    return Buffers!(Measure.confidence).allocateResult!(Allocation.custom)(fit, allocator, null, level);
}

/// ditto
void confidenceIntervalsWithWorkspace(M, T)(scope auto ref const M fit,
    scope T[] output, scope T[] work, real level)
    if (isFit!M && is(T == Scalar!M))
{
    tryConfidenceIntervalsWithWorkspace(fit, output, work, level).orThrow();
}

/// ditto
RegressionStatus tryConfidenceIntervalsWithWorkspace(M, T)(scope auto ref const M fit,
    scope T[] output, scope T[] work, real level)
    if (isFit!M && is(T == Scalar!M))
{
    return Buffers!(Measure.confidence).into(fit, null, output, work, level);
}

/// ditto
auto confidenceIntervals(CovarianceEstimator method, M)(scope auto ref const M fit, real level)
    if (accepts!(method, M, typeof(null)))
{
    return tryConfidenceIntervals!method(fit, level).orThrow();
}

/// ditto
auto tryConfidenceIntervals(CovarianceEstimator method, M)(scope auto ref const M fit, real level)
    if (accepts!(method, M, typeof(null)))
{
    int unused;
    return Buffers!(Measure.confidence, method).allocateResult!(Allocation.gc)(fit, unused, null, level);
}

/// ditto
auto rcConfidenceIntervals(CovarianceEstimator method, M)(scope auto ref const M fit, real level)
    if (accepts!(method, M, typeof(null)))
{
    return tryRcConfidenceIntervals!method(fit, level).orThrow();
}

/// ditto
auto tryRcConfidenceIntervals(CovarianceEstimator method, M)(scope auto ref const M fit, real level)
    if (accepts!(method, M, typeof(null)))
{
    int unused;
    return Buffers!(Measure.confidence, method).allocateResult!(Allocation.rc)(fit, unused, null, level);
}

/// ditto
auto makeConfidenceIntervals(CovarianceEstimator method, M, A)(scope auto ref const M fit, auto ref A allocator, real level)
    if (accepts!(method, M, typeof(null)))
{
    return tryMakeConfidenceIntervals!method(fit, allocator, level).orThrow();
}

/// ditto
auto tryMakeConfidenceIntervals(CovarianceEstimator method, M, A)(scope auto ref const M fit, auto ref A allocator, real level)
    if (accepts!(method, M, typeof(null)))
{
    return Buffers!(Measure.confidence, method).allocateResult!(Allocation.custom)(fit, allocator, null, level);
}

/// ditto
void confidenceIntervalsWithWorkspace(CovarianceEstimator method, M, T)(scope auto ref const M fit,
    scope T[] output, scope T[] work, real level)
    if (accepts!(method, M, typeof(null)) && is(T == Scalar!M))
{
    tryConfidenceIntervalsWithWorkspace!method(fit, output, work, level).orThrow();
}

/// ditto
RegressionStatus tryConfidenceIntervalsWithWorkspace(CovarianceEstimator method, M, T)(scope auto ref const M fit,
    scope T[] output, scope T[] work, real level)
    if (accepts!(method, M, typeof(null)) && is(T == Scalar!M))
{
    return Buffers!(Measure.confidence, method).into(fit, null, output, work, level);
}

/// ditto
auto confidenceIntervals(CovarianceEstimator method, M, X)(scope auto ref const M fit,
    scope auto ref X x, real level)
    if (accepts!(method, M, X))
{
    return tryConfidenceIntervals!method(fit, x, level).orThrow();
}

/// ditto
auto tryConfidenceIntervals(CovarianceEstimator method, M, X)(scope auto ref const M fit,
    scope auto ref X x, real level)
    if (accepts!(method, M, X))
{
    int unused;
    return Buffers!(Measure.confidence, method).allocateResult!(Allocation.gc)(fit, unused, x, level);
}

/// ditto
auto rcConfidenceIntervals(CovarianceEstimator method, M, X)(scope auto ref const M fit,
    scope auto ref X x, real level)
    if (accepts!(method, M, X))
{
    return tryRcConfidenceIntervals!method(fit, x, level).orThrow();
}

/// ditto
auto tryRcConfidenceIntervals(CovarianceEstimator method, M, X)(scope auto ref const M fit,
    scope auto ref X x, real level)
    if (accepts!(method, M, X))
{
    int unused;
    return Buffers!(Measure.confidence, method).allocateResult!(Allocation.rc)(fit, unused, x, level);
}

/// ditto
auto makeConfidenceIntervals(CovarianceEstimator method, M, A, X)(scope auto ref const M fit, auto ref A allocator,
    scope auto ref X x, real level)
    if (accepts!(method, M, X))
{
    return tryMakeConfidenceIntervals!method(fit, allocator, x, level).orThrow();
}

/// ditto
auto tryMakeConfidenceIntervals(CovarianceEstimator method, M, A, X)(scope auto ref const M fit, auto ref A allocator,
    scope auto ref X x, real level)
    if (accepts!(method, M, X))
{
    return Buffers!(Measure.confidence, method).allocateResult!(Allocation.custom)(fit, allocator, x, level);
}

/// ditto
void confidenceIntervalsWithWorkspace(CovarianceEstimator method, M, X, T)(scope auto ref const M fit,
    scope auto ref X x, scope T[] output, scope T[] work, real level)
    if (accepts!(method, M, X) && is(T == Scalar!M))
{
    tryConfidenceIntervalsWithWorkspace!method(fit, x, output, work, level).orThrow();
}

/// ditto
RegressionStatus tryConfidenceIntervalsWithWorkspace(CovarianceEstimator method, M, X, T)(scope auto ref const M fit,
    scope auto ref X x, scope T[] output, scope T[] work, real level)
    if (accepts!(method, M, X) && is(T == Scalar!M))
{
    return Buffers!(Measure.confidence, method).into(fit, x, output, work, level);
}

/// Scratch elements for the corresponding workspace call, including staged output.
alias confidenceIntervalsWorkspaceSize = Sizes!(Measure.confidence).get;
/// ditto
alias tryConfidenceIntervalsWorkspaceSize = Sizes!(Measure.confidence).checked;

/// Pointwise confidence intervals for the conditional mean. Pass new predictors, then the level.
alias meanConfidenceIntervals = PredictionAPI!(Measure.mean).get;
/// ditto
alias tryMeanConfidenceIntervals = PredictionAPI!(Measure.mean).checked;
/// ditto
alias rcMeanConfidenceIntervals = PredictionAPI!(Measure.mean).rc;
/// ditto
alias tryRcMeanConfidenceIntervals = PredictionAPI!(Measure.mean).checkedRc;
/// ditto
alias makeMeanConfidenceIntervals = PredictionAPI!(Measure.mean).make;
/// ditto
alias tryMakeMeanConfidenceIntervals = PredictionAPI!(Measure.mean).checkedMake;
/// ditto
alias meanConfidenceIntervalsWithWorkspace = PredictionAPI!(Measure.mean).workspace;
/// ditto
alias tryMeanConfidenceIntervalsWithWorkspace = PredictionAPI!(Measure.mean).checkedWorkspace;

/// Pointwise prediction intervals for individual observations at the supplied new predictors.
alias predictionIntervals = PredictionAPI!(Measure.prediction).get;
/// ditto
alias tryPredictionIntervals = PredictionAPI!(Measure.prediction).checked;
/// ditto
alias rcPredictionIntervals = PredictionAPI!(Measure.prediction).rc;
/// ditto
alias tryRcPredictionIntervals = PredictionAPI!(Measure.prediction).checkedRc;
/// ditto
alias makePredictionIntervals = PredictionAPI!(Measure.prediction).make;
/// ditto
alias tryMakePredictionIntervals = PredictionAPI!(Measure.prediction).checkedMake;
/// ditto
alias predictionIntervalsWithWorkspace = PredictionAPI!(Measure.prediction).workspace;
/// ditto
alias tryPredictionIntervalsWithWorkspace = PredictionAPI!(Measure.prediction).checkedWorkspace;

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
    import std.math: fabs, isNaN, ldexp, sqrt;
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
        auto mean = fit.meanConfidenceIntervals(x[].sliced(2, 4), 0.5);
        assert(fabs(mean[0, 0]) < 128 * T.epsilon);
        assert(fabs(mean[1, 1] - (5 + sqrt(T(2)))) < 256 * T.epsilon);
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
    // The cross term is subnormal before applying the residual variance.
    import std.math: fabs;
    double[6] axes = [1.875, 0, 0, double.min_normal * double.epsilon, 1.625, 0];
    double[3] errors = [0, 0, ldexp(1.0, 511)];
    auto diagonal = ols!"~ . - 1"(axes[].sliced(2, 3), errors[]);
    const cross = -double.epsilon / (1.875 * 1.625 * 1.625);
    assert(fabs(diagonal.covarianceMatrix[0, 1] / cross - 1) < 1e-14);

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
    assert(fit.tryMakeSummary!(C.hc3)(stack, x[]).status == S.insufficientWorkspace && !stack.live);
    stack.failure = new Exception("inference allocation");
    try
    {
        cast(void) fit.tryMakeSummary!(C.hc3)(stack, x[]);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    try
    {
        cast(void) fit.tryMakeStandardErrors(stack);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    stack.capacity = 2;
    auto summary = fit.makeSummary!(C.hc3)(stack, x[]);
    assert(stack.live == 1 && stack.blocks[0].length == 8 * double.sizeof);
    assert(summary.pValues == fit.pValues!(C.hc3)(x[]));
    disposeSummary(stack, summary);
    assert(!stack.live);
    auto cov = fit.makeCovarianceMatrix(stack);
    assert(stack.live == 1 && cov == fit.covarianceMatrix);
    stack.dispose(cov.field);
    auto bounds = fit.makeConfidenceIntervals(stack, 0.95);
    assert(stack.live == 1 && bounds == fit.confidenceIntervals(0.95));
    stack.dispose(bounds.field);
    auto none = fit.makePredictionIntervals(stack, x[0 .. 0], 0.95);
    assert(!none.length!1 && !stack.live);
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    auto interval = fit.makePredictionIntervals(stack, x[], 0.95);
    assert(stack.live == 1 && interval == fit.predictionIntervals(x[], 0.95));
    stack.dispose(interval.field);
    double fail(double v) { if (v == 1) throw stack.failure; return v; }
    try
    {
        cast(void) fit.tryMakeSummary!(C.hc2)(stack, x[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    x[2] = double.nan;
    assert(fit.tryMakeSummary!(C.hc3)(stack, x[]).status == S.nonfiniteInput && !stack.live);
    x[2] = 1;
    auto robust = fit.makeCovarianceMatrix!(C.hc2)(stack, x[]);
    assert(stack.live == 1 && robust == fit.covarianceMatrix!(C.hc2)(x[]));
    stack.dispose(robust.field);
    auto robustCI = fit.makeConfidenceIntervals!(C.hc2)(stack, x[], 0.95);
    assert(stack.live == 1 && robustCI == fit.rcConfidenceIntervals!(C.hc2)(x[], 0.95));
    stack.dispose(robustCI.field);
    auto stored = ols!(OlsStorage.comprehensive)(x[], y[]);
    auto storedCI = stored.makeConfidenceIntervals!(C.hc2)(stack, 0.95);
    assert(stack.live == 1 && storedCI == stored.rcConfidenceIntervals!(C.hc2)(0.95));
    stack.dispose(storedCI.field);
    try
    {
        cast(void) fit.tryMakeStandardErrors!(C.hc0)(stack, x[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    try
    {
        cast(void) fit.tryMakePredictionIntervals(stack, x[].sliced.map!fail, 0.95);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    x[2] = double.nan;
    assert(fit.tryMakeStandardErrors!(C.hc0)(stack, x[]).status == S.nonfiniteInput);
    assert(!stack.live);
    assert(fit.tryMakeMeanConfidenceIntervals(stack, x[], 0.9).status == S.nonfiniteInput);
    assert(!stack.live);
}

/// Overall test of the joint null hypothesis that all slopes are zero.
struct OlsFTest(T)
{
    /// Observed ratio of regression and residual mean squares.
    T statistic;
    /// Upper-tail probability.
    T pValue;
    /// Independent slopes, excluding an optional intercept.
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
    import mir.stat.regression.internal.inference: centralTestPValue;
    import mir.stat.regression.internal.ols: restoreScale;
    alias T = Scalar!M;
    static if (is(T == float)) alias F = double;
    else alias F = T;
    alias Result = RegressionResult!(OlsFTest!T);
    if (!fit.coefficientCount) return Result(RegressionStatus.uninitialized);
    OlsFTest!T test;
    const p = test.numeratorDegreesOfFreedom = fit.rank - fit.hasIntercept;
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
            if (p == 1 && value < F(0.25))
                test.pValue = cast(T) centralTestPValue(value, df);
            else if (value == F.infinity && df <= 2)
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
    static assert(!__traits(compiles, model.value.standardErrors(0.95)));
    static assert(!__traits(compiles, model.value.confidenceIntervals()));
    assert(model.value.tryTStatisticsWithWorkspace(result[0 .. 1], work[]) == S.success);
    assert(result[0] == 1);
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

/// A new observation has greater uncertainty than its conditional mean.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    const fit = ols!(OlsStorage.compact)(x[], y[]);
    double[2] points = [0, 2];
    auto mean = fit.meanConfidenceIntervals(points[], 0.5);
    auto prediction = fit.predictionIntervals(points[], 0.5);
    assert(fabs(mean[0, 0] - (3 - sqrt(2.0))) < 1e-13);
    assert(fabs(mean[1, 1] - (7 + sqrt(14.0))) < 1e-13);
    assert(fabs(prediction[0, 0] - (3 - sqrt(8.0))) < 1e-13);
    assert(fabs(prediction[1, 1] - (7 + sqrt(20.0))) < 1e-13);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    alias S = RegressionStatus;
    double[3] x = [1, 2, 3], y = [2, 1, 6];
    auto model = tryRcOls(x[], y[]);
    assert(model.status == S.success);
    auto fit = model.value;
    double[6] output;
    double[10] work;
    auto rows = x[].sliced(3, 1).byDim!0;
    assert(fit.tryMeanConfidenceIntervalsWithWorkspace(rows, output[], work[], 0.95) == S.success);
    auto expected = fit.tryRcMeanConfidenceIntervals(x[], 0.95);
    assert(expected.status == S.success && output[] == expected.value.field);
    assert(fit.tryPredictionIntervalsWithWorkspace(x[], output[], work[], 0) == S.invalidConfidenceLevel);
    assert(fit.tryPredictionIntervalsWithWorkspace(x[], output[], work[1 .. $], 0.9) == S.insufficientWorkspace);
    assert(fit.tryPredictionIntervalsWithWorkspace(x[], output[1 .. $], work[], 0.9) == S.invalidStorage);
    assert(fit.tryPredictionIntervalsWithWorkspace(output[0 .. 3], output[], work[], 0.9) == S.invalidStorage);
    assert(fit.tryPredictionIntervalsWithWorkspace(x[], output[], work[], 0.9) == S.success);
    x[2] = double.nan;
    output[] = 7;
    assert(fit.tryPredictionIntervalsWithWorkspace(x[], output[], work[], 0.9) == S.nonfiniteInput);
    foreach (v; output) assert(v == 7);
    assert(fit.tryPredictionIntervalsWithWorkspace(x[0 .. 0], output[0 .. 0], work[0 .. 0], 0.9) == S.success);
    auto empty = fit.tryRcPredictionIntervals(x[0 .. 0], 0.9);
    assert(empty.status == S.success && empty.value.length == 2 && !empty.value.length!1);
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.math: fabs, isNaN, ldexp;
    alias S = RegressionStatus;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = rcOls(x[], y[]);
    size_t reads;
    double read(double v) @safe
    {
        fit = typeof(fit).init;
        ++reads;
        return v;
    }
    auto expected = fit.predict(x[]);
    auto interval = fit.rcPredictionIntervals(x[].sliced.map!read, 0.95);
    assert(reads == 3 && !fit.coefficientCount);
    foreach (i, v; expected.field)
        assert(fabs((interval[0, i] + interval[1, i])/2 - v) < 1e-13);
    assert(fit.tryPredictionIntervals(x[], 0.95).status == S.uninitialized);
    fit = rcOls(x[], y[]);
    assert(fit.tryMeanConfidenceIntervals(x[0 .. 2].sliced(2, 1), 0.9).status == S.invalidDimensions);
    import mir.ndslice.topology: iota;
    auto many = iota(size_t.max / double.sizeof / 2 + 1).map!"cast(double)a";
    assert(fit.tryPredictionIntervals(many, 0.9).status == S.invalidDimensions);
    double[6] buffer;
    double[10] scratch;
    fit.predictionIntervalsWithWorkspace(x[].sliced.map!read, buffer[], scratch[], 0.95);
    assert(!fit.coefficientCount && reads == 6 && buffer[] == interval.field);
    fit = rcOls(x[], y[]);
    auto reference = fit.standardErrors!(C.hc0)(x[]);
    auto robust = fit.rcStandardErrors!(C.hc0)(x[].sliced.map!read);
    assert(!fit.coefficientCount && robust == reference);
    auto saturated = ols(x[0 .. 2], y[0 .. 2]);
    assert(isNaN(saturated.predictionIntervals(x[], 0.95)[0, 0]));
    y[] = 4;
    auto constant = ols!"~ 1"(x[], y[]);
    auto exact = constant.meanConfidenceIntervals(x[], 0.9);
    assert(exact[0, 0] == 4 && exact[1, 1] == 4);

    // Leverage can overflow even when the interval is representable.
    double[2] train = [ldexp(1.0, -900), 0];
    double[2] response = [train[0], train[0]];
    double[2] points = [ldexp(1.0, 700), 0];
    auto tiny = ols!"~ . - 1"(train[], response[]);
    auto mean = tiny.meanConfidenceIntervals(points[], 0.5);
    assert(fabs(mean[1, 0]/points[0] - 2) < 1e-14 && mean[1, 1] == 0);
    auto future = tiny.predictionIntervals(points[], 0.5);
    assert(fabs(future[1, 1]/train[0] - 1) < 1e-14);

    train[0] = 1;
    response[] = [0.625, 0.75];
    points[0] = double.min_normal * double.epsilon;
    auto sub = ols!"~ . - 1"(train[], response[]).meanConfidenceIntervals(points[], 0.5);
    assert(sub[1, 0] == points[0]);

    // At this extrapolation point the difference from the training
    // origin overflows. The new contrast on the two means is (-4, 5).
    import std.math: sqrt;
    const unit = ldexp(1.0, 1022);
    x[] = [3*unit, 2*unit, 2*unit];
    y[] = [1, 2, 0];
    points[0] = -2*unit;
    auto far = ols(x[], y[]).meanConfidenceIntervals(points[], 0.5);
    assert(fabs(far[1, 0] - (1 + sqrt(57.0))) < 1e-13);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, isNaN, ldexp, sqrt;

    // The norm of two minimal subnormal residuals rounds to a single
    // unit. Recover the unrounded norm before dividing by sqrt(df).
    enum m = double.min_normal;
    enum q = m * double.epsilon;
    double[8] x = [1, 0, 0, 0, 0, m, 0, 0];
    double[4] y = [1, q, q, q];
    auto fit = ols!"~ . - 1"(x[].sliced(2, 4), y[]);
    assert(fit.standardErrors[1] == double.epsilon);
    assert(fit.tStatistics[1] == 1);
    assert(fabs(fit.pValues[1] - (1 - 1/sqrt(3.0))) < 1e-14);

    // The two-sided probability rounds to one unit, each half to zero.
    y[1] = ldexp(1.25, -537);
    y[2] = 0;
    auto tail = ols!"~ . - 1"(x[0 .. 3], y[0 .. 3]);
    assert(tail.pValues[0] == q && tail.fTest.pValue == q);

    // With zero residuals even a very small admitted pivot needs no
    // solve. Keep the zero-over-zero test undefined.
    double[6] a = [1, 0, 0, 1, ldexp(1.0, -1070), 0];
    double[3] b = [1, 0, 0];
    auto exact = ols!"~ . - 1"(a[].sliced(2, 3), b[], 0);
    assert(exact.standardErrors[0] == 0 && exact.covarianceMatrix[1, 1] == 0);
    assert(exact.tStatistics[0] == double.infinity && isNaN(exact.pValues[1]));
    assert(exact.confidenceIntervals(0.95).field == [1.0, 0, 1, 0]);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;

    // One slope, unit standard error and 9999 residual degrees of
    // freedom. At |t| = 1e-8 the central probability is 2|t| times
    // the t density at zero to within O(|t|^3). The density follows
    // from the half-integer gamma recurrence.
    enum n = 10_000;
    auto x = new double[n];
    auto y = new double[n];
    x[] = y[] = 0;
    x[0] = 1;
    y[0] = -1e-8;
    y[1] = sqrt(double(n - 1));
    auto model = ols!("~ . - 1", OlsStorage.compact)(x, y);
    enum expected = 0.9999999920213539;
    assert(fabs(model.pValues[0] - expected) <= double.epsilon);
    assert(fabs(model.fTest.pValue - expected) <= double.epsilon);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.regression;
    import std.math: fabs, isNaN;
    import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // A duplicate or a sum can vanish at a training observation.
        // Roundoff in either triangular block must not reject that row.
        T[12] duplicate = [0, 1, 0, -1, 0, 0, 0, 1, 0, 1, 0, -1];
        T[12] sum = [-2, -1, 0, 1, 1, -1, 1, 1, -1, -2, 1, 2];
        T[4] y = [0, 1, 2, 3];
        foreach (include; [true, false])
        {
            auto design = (include ? duplicate[] : sum[]).sliced(3, 4);
            auto model = include ? ols(design, y[]) : ols!(Intercept.exclude)(design, y[]);
            assert(model.rankDeficient);
            auto points = model.predict(design);
            auto mean = model.meanConfidenceIntervals(design, 0.95);
            auto future = model.predictionIntervals(design, 0.95);
            foreach (i; 0 .. y.length)
            {
                const expected = model.fittedValues[i];
                assert(fabs(points[i] - expected) < 64 * T.epsilon);
                assert(mean[0, i] <= expected && expected <= mean[1, i]);
                assert(future[0, i] <= expected && expected <= future[1, i]);
            }
            design[2, 2] += 1;
            assert(isNaN(model.predict(design)[2]));
        }

        // A huge, independent coordinate leaves only subnormal range
        // for the duplicate pair. Check both agreement and disagreement
        // in one batch, including the t(1) half-width of about four.
        T[9] x = [1, 0, 0, 0, 1, 0, 0, 1, 0];
        T[3] response = [0, 1, T.min_normal];
        const lo = T.min_normal / 4;
        T[9] data = [0, T.max, T.max, 1, lo, lo, 1, lo, 2 * lo];
        auto train = x[].sliced(3, 3);
        auto input = data[].sliced(3, 3);
        auto fit = ols!(Intercept.exclude)(train, response[]);
        auto predicted = fit.predict(input);
        assert(predicted[0] == 1 && predicted[1] == lo && isNaN(predicted[2]));
        auto mean = fit.meanConfidenceIntervals(input, 0.5);
        auto future = fit.predictionIntervals(input, 0.5);
        foreach (i; 0 .. 2)
        {
            const expected = i ? T(4) : T(-4);
            assert(fabs(mean[i, 1] - expected) < 512 * T.epsilon && isNaN(mean[i, 2]));
            assert(fabs(future[i, 1] - expected) < 512 * T.epsilon && isNaN(future[i, 2]));
        }

        // A point needs no common scale or triangular solve. Intervals
        // still fail atomically if the leverage solve loses a coordinate.
        T[3] output = 42;
        T[6] bounds = 42;
        T[12] scratch;
        foreach (unit; [T(1.5), T(2)])
        {
            x[4] = x[7] = unit;
            if (unit == 2) data[4] = data[7] = T.min_normal * T.epsilon;
            auto scaled = ols!(Intercept.exclude)(train, response[]);
            auto status = scaled.tryPredictWithWorkspace(input, output[], scratch[]);
            assert(status == RegressionStatus.success);
            assert(fabs(output[0] - 1/unit) <= T.epsilon && isNaN(output[2]));
            assert(output[1] == data[4]/unit);
            status = scaled.tryMeanConfidenceIntervalsWithWorkspace(input, bounds[], scratch[], 0.5);
            assert(status == RegressionStatus.numericalFailure);
            foreach (v; bounds) assert(v == 42);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.regression;
    import std.math: fabs, ldexp, sqrt;
    import std.meta: AliasSeq;

    // With zero rank tolerance the last diagonal of R can be the
    // smallest subnormal, even when all nonzero inputs are normal.
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (e; [0, T.max_exp - 1])
        {
            const q = e ? ldexp(T(1), T.min_exp - T.mant_dig + e) : T.min_normal * T.epsilon;
            T[12] x = [1.875, 0, 0, 0, 0, 1.5, 0, 0, ldexp(T(1), e), 0, q, 0];
            T[4] y = [0, 0, 0, 1];
            auto design = x[].sliced(3, 4);
            assert(tryOls!("~ . - 1", OlsStorage.standard, RankPolicy.requireFull)(
                design, y[]).status == RegressionStatus.rankDeficient);
            auto model = ols!"~ . - 1"(design, y[], 0);
            // The point is the sum of the second and third observations.
            // Its leverage is two and the 50% t(1) critical value is one.
            T[3] point = [0, 1.5, q];
            auto input = point[].sliced(3, 1);
            auto mean = model.meanConfidenceIntervals(input, 0.5);
            auto future = model.predictionIntervals(input, 0.5);
            assert(fabs(mean[1, 0] - sqrt(T(2))) < 128 * T.epsilon);
            assert(fabs(future[1, 0] - sqrt(T(3))) < 128 * T.epsilon);
            assert(mean[0, 0] == -mean[1, 0] && future[0, 0] == -future[1, 0]);
            point[1] = 12;
            auto wider = model.meanConfidenceIntervals(input, 0.5);
            assert(fabs(wider[1, 0] - sqrt(T(65))) < 512 * T.epsilon);

            // No common scale can keep both components normal.
            point[1] = T.max;
            T[2] output = 42;
            T[8] scratch;
            auto status = model.tryPredictionIntervalsWithWorkspace(input, output[], scratch[], 0.5);
            assert(status == RegressionStatus.numericalFailure);
            assert(output[0] == 42 && output[1] == 42);
        }
        // A contrast of one divided by the last pivot can overflow.
        // Its product with the residual scale is still exactly one.
        foreach (q; [T.min_normal * T.epsilon, ldexp(T(1), T.min_exp + T.mant_dig / 2)])
        {
            T[6] x = [1.875, 0, 0, 1.25, q, 0];
            T[3] y = [0, 0, q];
            T[2] point = [0, 1];
            auto model = ols!"~ . - 1"(x[].sliced(2, 3), y[], 0);
            auto input = point[].sliced(2, 1);
            auto mean = model.meanConfidenceIntervals(input, 0.5);
            auto future = model.predictionIntervals(input, 0.5);
            assert(fabs(mean[1, 0] - 1) < 128 * T.epsilon);
            assert(fabs(future[0, 0] + 1) < 128 * T.epsilon);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    alias S = RegressionStatus;
    enum hc = CovarianceEstimator.hc3;
    double[4] x = [0, 1, 2, 3], y = [1, 2, -1, 4];
    auto fit = tryRcOls(x[], y[]).value;
    auto full = tryRcOls!(OlsStorage.comprehensive)(x[], y[]).value;
    auto small = tryRcOls!(OlsStorage.compact)(x[], y[]).value;
    static assert(!__traits(compiles, small.standardErrors!hc(x[])));
    static assert(!__traits(compiles, small.covarianceMatrixWorkspaceSize!hc));
    static assert(!__traits(compiles, fit.covarianceMatrix!hc));
    static assert(!__traits(compiles, fit.standardErrors!hc(y[0])));
    static assert(!__traits(compiles, fit.standardErrors!(C.classical)(x[])));
    double[4] v;
    double[18] work;
    assert(fit.tryCovarianceMatrixWorkspaceSize!hc.value == work.length);
    assert(full.tryStandardErrorsWorkspaceSize!hc.value == 12);
    assert(small.tryStandardErrorsWorkspaceSize.value == 4);
    auto rows = x[].sliced(4, 1).byDim!0;
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(rows, v[], work[]) == S.success);
    auto expected = full.tryRcCovarianceMatrix!hc;
    assert(expected.status == S.success && v[] == expected.value.field);
    assert(full.tryCovarianceMatrixWithWorkspace!hc(v[], work[]) == S.success);
    assert(v[] == expected.value.field);
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(x[], v[], work[1 .. $]) == S.insufficientWorkspace);
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(x[], v[1 .. $], work[]) == S.invalidStorage);
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(x[], x[], work[]) == S.invalidStorage);
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(x[], work[0 .. 4], work[]) == S.invalidStorage);
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(x[1 .. $], v[], work[]) == S.invalidDimensions);
    assert(fit.tryRcStandardErrors!hc(x[].sliced(2, 2)).status == S.invalidDimensions);
    x[3] = double.nan;
    assert(fit.tryCovarianceMatrixWithWorkspace!hc(x[], v[], work[]) == S.nonfiniteInput);
    assert(v[] == expected.value.field);
    assert(full.tryRcCovarianceMatrix!hc.value == expected.value);
    fit = typeof(fit).init;
    assert(fit.tryStandardErrorsWorkspaceSize!hc.status == S.uninitialized);
    assert(fit.tryRcStandardErrors!hc(x[]).status == S.uninitialized);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    enum hc = CovarianceEstimator.hc3;
    double[4] x = [0, 1, 2, 3], y = [1, 3, 2, 5];
    auto fit = ols(x[], y[]);
    auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
    auto t = fit.tStatistics!hc(x[]);
    auto p = full.pValues!hc;
    auto ci = fit.confidenceIntervals!hc(x[], 0.95);
    // R lm, HC3, pt and qt with two residual degrees of freedom.
    assert(fabs(t[0] - 1.6255517648356963) < 1e-13);
    assert(fabs(t[1] - 1.7023070998987206) < 1e-13);
    assert(fabs(p[0] - 0.24555313549544022) < 1e-14);
    assert(fabs(p[1] - 0.23080722883684099) < 1e-14);
    assert(fabs(ci[0, 0] + 1.8115763060321806) < 1e-12);
    assert(fabs(ci[1, 1] - 3.8802962244626684) < 1e-12);
    assert(full.confidenceIntervals!hc(0.95) == ci);
    assert(fit.tryConfidenceIntervals!hc(x[], 1).status == RegressionStatus.invalidConfidenceLevel);
    double[4] output;
    double[14] work;
    assert(fit.confidenceIntervalsWorkspaceSize!hc == work.length);
    fit.confidenceIntervalsWithWorkspace!hc(x[], output[], work[], 0.95);
    assert(output[] == ci.field);
    full.confidenceIntervalsWithWorkspace!hc(output[], work[], 0.95);
    assert(output[] == ci.field);
    assert(full.pValuesWorkspaceSize!hc == 12 && fit.tStatisticsWorkspaceSize!hc == 12);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, isNaN;
    double[8] rows = [0, 1, 2, 3, 0, 1, 2, 3];
    double[4] y = [1, 3, 2, 5];
    auto x = rows[].sliced(2, 4);
    auto fit = ols(x, y[]);
    auto simple = ols(rows[0 .. 4], y[]);
    auto v = fit.covarianceMatrix!(C.hc1)(x);
    auto reference = simple.covarianceMatrix!(C.hc1)(rows[0 .. 4]);
    auto ci = fit.confidenceIntervals!(C.hc1)(x, 0.9);
    auto se = fit.standardErrors!(C.hc1)(x);
    foreach (i; 1 .. 3)
    {
        if (fit.isAliased(i))
        {
            assert(isNaN(se[i]));
            assert(isNaN(ci[0, i]) && isNaN(ci[1, i]));
            foreach (j; 0 .. 3) assert(isNaN(v[i, j]) && isNaN(v[j, i]));
        }
        else
        {
            assert(fabs(v[i, i] - reference[1, 1]) < 1e-14);
            assert(fabs(v[0, i] - reference[0, 1]) < 1e-14);
        }
    }
    auto flat = ols!("~ 1", OlsStorage.comprehensive)(x, y[]);
    // HC1 and HC2 both reduce to the usual variance of the sample mean.
    assert(fabs(flat.standardErrors!(C.hc2)[0] / flat.standardErrors[0] - 1) < 1e-14);
    auto saturated = ols(rows[0 .. 2], y[0 .. 2]);
    assert(isNaN(saturated.standardErrors!(C.hc0)(rows[0 .. 2])[0]));
    rows[1] = double.infinity;
    assert(saturated.tryStandardErrors!(C.hc0)(rows[0 .. 2]).status == RegressionStatus.nonfiniteInput);
    rows[] = 0;
    auto zero = ols!(Intercept.exclude)(rows[0 .. 4], y[]);
    assert(isNaN(zero.pValues!(C.hc1)(rows[0 .. 4])[0]));
    rows[0] = 1;
    auto unit = ols(rows[0 .. 4], y[]);
    assert(isNaN(unit.covarianceMatrix!(C.hc2)(rows[0 .. 4])[0, 0]));
    assert(!isNaN(unit.standardErrors!(C.hc0)(rows[0 .. 4])[0]));

    y[] = 3;
    auto exact = ols!("~ 1", OlsStorage.comprehensive)(x, y[]);
    assert(exact.tStatistics!(C.hc3)[0] == double.infinity);
    assert(exact.pValues!(C.hc3)[0] == 0);
    assert(exact.confidenceIntervals!(C.hc3)(0.95).field == [3.0, 3.0]);

    // A finite SE and test can survive an unrepresentable variance.
    foreach (scale; [0x1p600, 0x1p-600])
    {
        double[4] a = [0, 1, 2, 3], b = [scale, 3*scale, 2*scale, 5*scale];
        auto model = ols(a[], b[]);
        auto covariance = model.covarianceMatrix!(C.hc3)(a[]);
        assert(covariance[0, 0] == (scale > 1 ? double.infinity : 0));
        assert(fabs(model.tStatistics!(C.hc3)(a[])[0] - 1.6255517648356963) < 1e-13);
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal, map;
    import std.math: fabs, sqrt;
    // Force the scaled solves. Both coefficients have sensitivity
    // 1/(2*d) in magnitude to the two opposing unit residuals.
    enum d = 0x1p-1000;
    double[8] tiny = [1, 0, 0, 0, 1, d, d, 0];
    double[4] errors = [0, 1, -1, 1];
    auto z = tiny[].sliced(2, 4);
    auto f = ols!(Intercept.exclude)(z, errors[], 0);
    auto se = f.standardErrors!(C.hc0)(z);
    foreach (v; se.field) assert(fabs(v*d - sqrt(0.5)) < 1e-14);

    // Exercise the predictor offsets, physical row stride and permutation.
    const double[18] rows = [101, 102, 104, 106, 107, 109, 0, 0, 0,
                             3, 0, 1, 1, -1, 2, 0, 0, 0];
    const double[12] columns = [101, 3, 102, 0, 104, 1, 106, 1, 107, -1, 109, 2];
    const double[6] y = [0, 1, 5, -2, 1, 6];
    auto x = rows[].sliced(2, 9)[0 .. 2, 0 .. 6];
    auto xt = columns[].sliced(6, 2).universal.transposed;
    auto fit = ols(x, y[]);
    auto v = fit.covarianceMatrix!(C.hc3)(x);
    assert(fit.covarianceMatrix!(C.hc3)(xt) == v);
    assert(fit.covarianceMatrix!(C.hc3)(xt.map!"a") == v);
    auto report = fit.summary!(C.hc3)(x);
    assert(report.tStatistics == fit.tStatistics!(C.hc3)(xt));
    assert(report.pValues == fit.summary!(C.hc3)(xt.map!"a").pValues);
    auto shifted = x[0].map!"a - 100";
    double[12] centered;
    foreach (i; 0 .. 6)
    {
        centered[i] = shifted[i];
        centered[i+6] = x[1, i];
    }
    auto center = centered[].sliced(2, 6);
    auto base = ols(center, y[]).covarianceMatrix!(C.hc3)(center);
    const expected = base[0, 0] - 200 * base[0, 1] + 10000 * base[1, 1];
    assert(fabs(v[0, 0] / expected - 1) < 1e-13);
}
