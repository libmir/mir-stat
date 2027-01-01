/++
Training diagnostics for ordinary least squares.

Use a comprehensive fit directly. For compact or standard storage, pass
the original predictors in the original observation order as for prediction.
Include aliased predictors and omit the implicit intercept. The library
checks dimensions and finiteness but cannot verify the identity or order
of the observations. Computed predictors must be repeatable. A leverage
close to one can require additional passes over the design.

Results use the independent columns of the fitted model. Leverage is the
diagonal of the projection onto those columns and sums to the numerical
rank up to rounding. Near the rank tolerance, reconstructing the projection
from the supplied design can differ from using the stored reflectors.

Standard and comprehensive fits also support residual diagnostics.
For residual e, residual standard error s and leverage h, standardized
residuals are e/(s sqrt(1-h)) and deleted residuals are e/(1-h).
Deletion uses the fitted independent subspace. When deletion removes
a direction, both residual diagnostics are NaN for that row and PRESS
is NaN. At zero residual scale, standardized residuals are undefined.
An unresolved complement at the rounding scale of the factor is treated
as zero for residual diagnostics. The reported leverage can still round
to one when its complement is recoverable. A single retained predictor
without an intercept permits direct recovery from the other observations.
If their residual contributions nearly cancel, recovery uses the original
response when retained or supplied. Otherwise the affected residual
diagnostics and PRESS are NaN.

Deleted residual variances use (RSS - e²/(1-h))/(df - 1), where df
is the residual degrees of freedom. Externally studentized residuals
use the deleted standard error in place of s. Both require df >= 2.
A resolved zero deleted scale gives signed infinity for a nonzero
residual and NaN for zero over zero.

For these calculations a standard fit accepts (X) or (X, y). Pass the
original, repeatable response in observation order to recover small
deleted variances when subtraction loses precision. Without y, an
unresolved residual update gives NaN for that row. Comprehensive fits
already retain y. Recovery can require additional passes over the data.

Cook's distance is z² h/(rank (1-h)), where z is the internally
studentized residual. It requires positive rank and residual scale,
and can be defined with one residual degree of freedom. DFFITS is
the externally studentized residual multiplied by sqrt(h/(1-h)).
At zero leverage DFFITS is zero for finite studentization and NaN
for an infinite or undefined studentized residual.

Ordinary results use GC storage. The rc variants share ownership. Pass a
custom allocator immediately after the fit to a make variant. Dispose an
individual vector's field once after its final use. Release a combined
result with disposeOlsDiagnostics or disposeOlsInfluence. makePress releases its own scratch.
Allocations must be aligned and disjoint. Disposal must not throw.
Checked variants return a status or
RegressionResult. Exceptions from input evaluation or allocation propagate.

Workspace calls use flat output and scratch buffers, in that order. Only
scratch may change on failure. The used buffers must be disjoint from each
other, the fit and all inputs, including those hidden by computed iterators.
With ordinary arrays the native workspace calls allocate no memory.
Workspace size queries cover all supported argument lists. In addition
to staging the output, deleted scale recovery uses up to two vectors of
observation length with stored reflectors or four vectors of rank length
for projection recovery. The same scratch is reused for both.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.diagnostics;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.regression.coefficients: regressionBuffer;
import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.fit: OlsStorage;
import mir.stat.regression.inference: isFit, Scalar;
import mir.stat.regression.internal.ols: compatibleOls, validatePrediction, validateResult;
import mir.stat.regression.internal.diagnostics: visitLeverage;

private enum Diagnostic { leverage, standardized, deleted, press, all, variance, studentized, cook, dffits, influence }

/++
Results of one pass over the training leverages. Vectors share a single
allocation and remain valid independently of the original fit. RC views
share ownership. Custom and caller-owned views require the original
storage to remain alive and unchanged.
+/
struct OlsDiagnostics(T, Allocation allocation = Allocation.gc, bool callerOwned = false)
{
    /// Whether the result borrows the caller's output.
    enum borrowed = callerOwned;

    private AllocatedSlice!(allocation, T, 1) values;
    private T score;

    /// Number of observations in each vector.
    @property size_t observations() const { return values.length / 3; }
    /// Diagonal of the fitted projection.
    @property auto leverage() const { return values.lightConst[0 .. observations]; }
    /// Internally studentized residuals.
    @property auto standardizedResiduals() const { return values.lightConst[observations .. 2*observations]; }
    /// Leave-one-out residuals.
    @property auto deletedResiduals() const { return values.lightConst[2*observations .. $]; }
    /// Predicted residual sum of squares.
    @property T press() const { return score; }
}

/// Release a custom result once after all copies and views are finished.
void disposeOlsDiagnostics(A, T)(auto ref A allocator, ref OlsDiagnostics!(T, Allocation.custom) result)
{
    import std.experimental.allocator: dispose;
    if (!result.observations) return;
    allocator.dispose(result.values.field);
    result = typeof(result).init;
}

/++
Results of one pass over the training leverages. Vectors share a single
allocation and remain valid independently of the original fit. RC views
share ownership. Custom and caller-owned views require the original
storage to remain alive and unchanged.
+/
struct OlsInfluence(T, Allocation allocation = Allocation.gc, bool callerOwned = false)
{
    /// Whether the result borrows the caller's output.
    enum borrowed = callerOwned;

    private AllocatedSlice!(allocation, T, 1) values;
    private T score;

    /// Number of observations in each vector.
    @property size_t observations() const { return values.length / 7; }
    /// Diagonal of the fitted projection.
    @property auto leverage() const { return values.lightConst[0 .. observations]; }
    /// Internally studentized residuals.
    @property auto standardizedResiduals() const { return values.lightConst[observations .. 2*observations]; }
    /// Leave-one-out residuals.
    @property auto deletedResiduals() const { return values.lightConst[2*observations .. 3*observations]; }
    /// Residual variance with each observation omitted.
    @property auto deletedResidualVariances() const { return values.lightConst[3*observations .. 4*observations]; }
    /// Externally studentized residuals.
    @property auto studentizedResiduals() const { return values.lightConst[4*observations .. 5*observations]; }
    /// Cook's distance based on numerical rank.
    @property auto cooksDistance() const { return values.lightConst[5*observations .. 6*observations]; }
    /// Change in fitted value relative to its deleted standard error.
    @property auto dffits() const { return values.lightConst[6*observations .. $]; }
    /// Predicted residual sum of squares.
    @property T press() const { return score; }
}

/// Release a custom result once after all copies and views are finished.
void disposeOlsInfluence(A, T)(auto ref A allocator, ref OlsInfluence!(T, Allocation.custom) result)
{
    import std.experimental.allocator: dispose;
    if (!result.observations) return;
    allocator.dispose(result.values.field);
    result = typeof(result).init;
}

private enum needsDeletedScale(Diagnostic what) = what == Diagnostic.influence ||
    what == Diagnostic.variance || what == Diagnostic.studentized || what == Diagnostic.dffits;

private struct Collector(Diagnostic what, T)
{
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
    import mir.stat.regression.internal.ols: restoreScale;
    import std.math: frexp;

    static if (is(T == float)) alias Wide = double;
    else alias Wide = T;
    enum influence = what == Diagnostic.influence;
    // The traversal borrows a single collector and updates it in place.
    @disable this(this);
    T[] output;
    static if (needsDeletedScale!what)
    {
        import mir.stat.regression.internal.influence: deletedNorm, Deletion;
        import std.math: sqrt;
        // Access the supplied response without retaining or copying its view.
        static bool responseAt(M, X, Y)(size_t i, out Wide value,
            scope ref const M model, scope ref X input, scope ref Y response, scope ref T[] scratch)
        {
            static if (is(Y == typeof(null))) return false;
            else
            {
                value = response[i];
                return true;
            }
        }

        RegressionStatus finish(M, X, Y)(size_t i, Wide weight, Wide root, Wide e, int a,
            scope ref const M model, scope ref X input, scope ref Y response, scope T[] scratch)
        {
            auto sample = Deletion!Wide(root, e, a);
            auto status = deletedNorm(model, input, response, i, scratch, sample);
            const norm = sample.norm;
            if (status != RegressionStatus.success) return status;
            const df = model.residualDegreesOfFreedom;
            static if (influence || what == Diagnostic.variance)
                output[influence ? 3*residuals.length + i : i] =
                    df < 2 ? T.nan : cast(T) norm.residualScale(df - 1, true);
            static if (what != Diagnostic.variance)
            {
                int b;
                const c = frexp(sample.root, b);
                const t = df < 2 || !c ? Wide.nan :
                    sample.e * sqrt(Wide(df - 1)) / (norm.fraction * c);
                const shift = sample.exponent - b - norm.exponent;
                static if (influence || what == Diagnostic.studentized)
                    output[influence ? 4*residuals.length + i : i] = cast(T) restoreScale(t, shift);
                static if (influence || what == Diagnostic.dffits)
                {
                    int p;
                    const f = frexp(weight, p);
                    output[influence ? 6*residuals.length + i : i] =
                        cast(T) restoreScale(t * f / c, shift - b + p);
                }
            }
            return RegressionStatus.success;
        }
    }
    enum all = influence || what == Diagnostic.all;
    enum standardized = all || what == Diagnostic.standardized;
    enum press = all || what == Diagnostic.press;
    static if (what != Diagnostic.leverage) const(T)[] residuals;
    enum cook = influence || what == Diagnostic.cook;
    static if (cook) size_t rank;
    static if (standardized || cook)
    {
        Wide sigma;
        int scale;
    }
    static if (press) ScaledSquares!(Wide, true) squares;

    RegressionStatus put(F, Args...)(size_t i, T h, F root, F weight, scope ref Args args)
    {
        static if (what == Diagnostic.leverage)
        {
            output[i] = h;
            return RegressionStatus.success;
        }
        else
        {
            int a;
            const e = frexp(Wide(residuals[i]), a);
            return putScaled(i, h, root, weight, e, a, args);
        }
    }

    static if (what != Diagnostic.leverage)
    {
        RegressionStatus putScaled(Args...)(size_t i, T h, Wide root, Wide weight, Wide e, int a,
            scope ref Args args)
        {
            static if (all) output[i] = h;
            // Divide significands before restoring exponents. The squared
            // complement, RSS and variance can individually underflow.
            int b;
            const c = frexp(root, b);
            static if (standardized)
                output[all ? residuals.length + i : i] = !c || !sigma ? T.nan
                    : cast(T) restoreScale(e / (sigma * c), a - scale - b);
            static if (cook)
            {
                import std.math: sqrt;
                // Square only after dividing by sqrt(rank). Keep both
                // powers of sqrt(1-h) separate from the exponent.
                const distance = !rank || !c || !sigma ? Wide.nan :
                    restoreScale(e * weight / (sqrt(Wide(rank)) * sigma * c * c), a - scale - 2*b);
                output[influence ? 5*residuals.length + i : i] = cast(T) (distance * distance);
            }
            static if (press || what == Diagnostic.deleted)
            {
                const d = !c ? Wide.nan : restoreScale(e / (c * c), a - 2*b);
                static if (press) squares.put(d);
                static if (what != Diagnostic.press)
                    output[all ? 2*residuals.length + i : i] = cast(T) d;
            }
            static if (needsDeletedScale!what) return finish(i, weight, root, e, a, args);
            else return RegressionStatus.success;
        }
    }
}

private RegressionResult!size_t bufferSize(T)(size_t n, size_t rows, size_t scratch)
{
    alias Result = RegressionResult!size_t;
    if (rows && n > (size_t.max / T.sizeof - scratch) / rows)
        return Result(RegressionStatus.invalidDimensions);
    return Result(RegressionStatus.success, rows*n + scratch);
}

private template API(Diagnostic what)
{
    import mir.stat.internal.linearAlgebra.types: isObservationSelection, observationColumns;
    import mir.ndslice.slice: toSlice;

    enum influence = what == Diagnostic.influence;
    static if (influence) alias Report = OlsInfluence;
    else alias Report = OlsDiagnostics;
    enum deletion = needsDeletedScale!what;
    enum combined = influence || what == Diagnostic.all;
    enum scalar = what == Diagnostic.press;
    enum rows = influence ? 7 : combined ? 3 : scalar ? 0 : 1;
    enum available(M) = isFit!M && (what == Diagnostic.leverage || M.storage != OlsStorage.compact);
    enum accepts(M, X, Y = typeof(null)) = available!M && (is(X == typeof(null))
        ? M.storage == OlsStorage.comprehensive : compatibleOls!(X, Scalar!M[])) &&
        (is(Y == typeof(null)) || (deletion && !is(X == typeof(null)) && compatibleOls!(X, Y)));

    size_t workspaceSize(M)(scope auto ref const M fit) if (available!M)
    {
        return checkedSize(fit).orThrow();
    }

    RegressionResult!size_t checkedSize(M)(scope auto ref const M fit) if (available!M)
    {
        return required!(M.storage == OlsStorage.comprehensive, true)(fit);
    }

    private auto required(bool reflectors, bool supplied, M)(scope ref const M fit)
    {
        import std.algorithm.comparison: max;
        if (!fit.coefficientCount) return RegressionResult!size_t(RegressionStatus.uninitialized);
        // A comprehensive fit already owns at least two n-element vectors.
        const basis = reflectors ? (scalar || deletion ? 2 : 1) * fit.observations : 0;
        const solves = deletion ? max(size_t(1), 4*fit.rank)
            : supplied ? max(size_t(1), 2*fit.rank) : 0;
        return bufferSize!(Scalar!M)(fit.observations, rows, max(basis, solves));
    }

    auto get(M, X = typeof(null), Y = typeof(null))(scope auto ref const M fit,
        scope auto ref X x = X.init, scope auto ref Y y = Y.init)
        if (accepts!(M, X, Y))
    {
        return checked(fit, x, y).orThrow();
    }

    auto checked(M, X = typeof(null), Y = typeof(null))(scope auto ref const M fit,
        scope auto ref X x = X.init, scope auto ref Y y = Y.init)
        if (accepts!(M, X, Y))
    {
        int unused;
        return allocate!(Allocation.gc)(fit, unused, x, y);
    }

    auto rc(M, X = typeof(null), Y = typeof(null))(scope auto ref const M fit,
        scope auto ref X x = X.init, scope auto ref Y y = Y.init)
        if (accepts!(M, X, Y))
    {
        return checkedRc(fit, x, y).orThrow();
    }

    auto checkedRc(M, X = typeof(null), Y = typeof(null))(scope auto ref const M fit,
        scope auto ref X x = X.init, scope auto ref Y y = Y.init)
        if (accepts!(M, X, Y))
    {
        int unused;
        return allocate!(Allocation.rc)(fit, unused, x, y);
    }

    auto make(M, A, X = typeof(null), Y = typeof(null))(scope auto ref const M fit, auto ref A allocator,
        scope auto ref X x = X.init, scope auto ref Y y = Y.init)
        if (accepts!(M, X, Y))
    {
        return checkedMake(fit, allocator, x, y).orThrow();
    }

    auto checkedMake(M, A, X = typeof(null), Y = typeof(null))(scope auto ref const M fit, auto ref A allocator,
        scope auto ref X x = X.init, scope auto ref Y y = Y.init)
        if (accepts!(M, X, Y))
    {
        return allocate!(Allocation.custom)(fit, allocator, x, y);
    }

    private RegressionStatus shape(M, X, Y)(scope ref const M fit, scope ref X input, scope ref Y response)
    {
        static if (!is(X == typeof(null)))
        {
            size_t n;
            auto status = fit.predictionShape(input, n);
            if (status != RegressionStatus.success) return status;
            if (n != fit.observations) return RegressionStatus.invalidDimensions;
            static if (!is(Y == typeof(null)))
            {
                import std.math: isFinite;
                if (response.length != n) return RegressionStatus.invalidDimensions;
                foreach (i; 0 .. n)
                    if (!isFinite(response[i])) return RegressionStatus.nonfiniteInput;
            }
        }
        return RegressionStatus.success;
    }

    private RegressionStatus check(M, X, Y, T)(scope ref const M fit, scope ref X input, scope ref Y response,
        scope T[] output, scope T[] work)
    {
        auto data = fit.values.lightScope.field;
        auto order = fit.order.lightScope.field;
        static if (is(X == typeof(null))) return validateResult(data, order, output, work);
        else
        {
            auto status = validatePrediction(input, data, order, output, work);
            static if (!is(Y == typeof(null)))
                if (status == RegressionStatus.success)
                    return validatePrediction(response, data, order, output, work);
            return status;
        }
    }

    private RegressionStatus compute(M, X, Y, T)(scope ref const M fit, scope ref X input, scope ref Y response,
        scope T[] output, scope T[] work, out T score)
    {
        import std.math: sqrt;
        auto sink = Collector!(what, T)(output);
        static if (deletion) auto scratch = work;
        const n = fit.observations;
        static if (what != Diagnostic.leverage)
            sink.residuals = fit.values.lightScope.field[fit.state.layout.vectors .. fit.state.layout.vectors+n];
        static if (sink.cook) sink.rank = fit.rank;
        static if (sink.standardized || sink.cook)
        {
            alias F = typeof(sink.sigma);
            const df = fit.residualDegreesOfFreedom;
            sink.sigma = df ? F(fit.state.residual.fraction) / sqrt(F(df)) : F.nan;
            sink.scale = fit.state.residual.exponent;
        }
        static if (is(X == typeof(null)))
        {
            static if (scalar)
            {
                auto h = work[0 .. n];
                work = work[n .. $];
            }
            else auto h = output[0 .. n];
            work = work[0 .. n];
        }
        else T[] h;
        static if (deletion)
            auto status = visitLeverage(fit, input, h, work, sink, fit, input, response, scratch);
        else auto status = visitLeverage(fit, input, h, work, sink);
        static if (sink.press) score = cast(T) sink.squares.squaredNorm;
        return status;
    }

    private auto allocate(Allocation policy, M, A, X, Y)(scope ref const M model,
        ref A allocator, scope ref X x, scope ref Y y)
    {
        static if (policy == Allocation.custom) import std.experimental.allocator: dispose;
        alias T = Scalar!M;
        static if (combined) alias Value = Report!(T, policy);
        else static if (scalar) alias Value = T;
        else alias Value = AllocatedSlice!(policy, T, 1);
        alias Result = RegressionResult!Value;
        scope auto fit = model;
        enum stored = is(X == typeof(null)) ||
            (deletion && M.storage == OlsStorage.comprehensive && is(Y == typeof(null)));
        auto size = required!(stored, !is(X == typeof(null)))(fit);
        if (size.status != RegressionStatus.success) return Result(size.status);
        static if (is(X == typeof(null))) alias input = x;
        else static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        static if (is(Y == typeof(null))) alias response = y;
        else auto response = y.toSlice;
        auto status = shape(fit, input, response);
        if (status != RegressionStatus.success) return Result(status);
        const count = rows * fit.observations;
        static if (!scalar)
        {
            auto output = regressionBuffer!(policy, T)(allocator, count,
                RegressionStatus.insufficientStorage, status);
            if (status != RegressionStatus.success) return Result(status);
            static if (policy == Allocation.custom) bool transferred;
        }
        scope(exit) static if (!scalar && policy == Allocation.custom)
            if (!transferred) allocator.dispose(output.field);
        auto work = regressionBuffer!(policy, T)(allocator, size.value - count,
            RegressionStatus.insufficientWorkspace, status);
        if (status != RegressionStatus.success) return Result(status);
        scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
        static if (scalar) T[] outData;
        else auto outData = output.lightScope.field;
        static if (policy == Allocation.custom)
        {
            static if (scalar) status = check(fit, input, response, work.field, outData);
            else status = check(fit, input, response, outData, work.field);
            if (status != RegressionStatus.success) return Result(status);
        }
        T score;
        status = compute(fit, input, response, outData, work.lightScope.field, score);
        if (status != RegressionStatus.success) return Result(status);
        static if (!scalar && policy == Allocation.custom) transferred = true;
        static if (combined) return Result(status, Value(output, score));
        else static if (scalar) return Result(status, score);
        else return Result(status, output);
    }

    private RegressionStatus into(M, X, T, Y = typeof(null))(scope ref const M model, scope ref X x,
        scope T[] output, scope T[] work, out T score, scope auto ref Y y = Y.init)
    {
        scope auto fit = model;
        enum stored = is(X == typeof(null)) ||
            (deletion && M.storage == OlsStorage.comprehensive && is(Y == typeof(null)));
        auto size = required!(stored, !is(X == typeof(null)))(fit);
        if (size.status != RegressionStatus.success) return size.status;
        static if (is(X == typeof(null))) alias input = x;
        else static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        static if (is(Y == typeof(null))) alias response = y;
        else auto response = y.toSlice;
        auto status = shape(fit, input, response);
        if (status != RegressionStatus.success) return status;
        const count = rows * fit.observations;
        if (output.length != count) return RegressionStatus.invalidStorage;
        if (work.length < size.value) return RegressionStatus.insufficientWorkspace;
        static if (scalar) status = check(fit, input, response, work[0 .. size.value], output);
        else status = check(fit, input, response, output, work[0 .. size.value]);
        if (status != RegressionStatus.success) return status;
        auto stage = work[0 .. count];
        status = compute(fit, input, response, stage, work[count .. size.value], score);
        static if (!scalar) if (status == RegressionStatus.success) output[] = stage[];
        return status;
    }

    static if (scalar)
    {
        auto checkedWorkspace(M, X, T)(scope auto ref const M fit, scope auto ref X x, scope T[] work)
            if (accepts!(M, X) && is(T == Scalar!M))
        {
            T score;
            auto status = into(fit, x, T[].init, work, score);
            return RegressionResult!T(status, status == RegressionStatus.success ? score : T.init);
        }
        auto checkedWorkspace(M, T)(scope auto ref const M fit, scope T[] work)
            if (accepts!(M, typeof(null)) && is(T == Scalar!M))
        {
            return checkedWorkspace(fit, null, work);
        }
        T workspace(M, T)(scope auto ref const M fit, scope T[] work)
            if (accepts!(M, typeof(null)) && is(T == Scalar!M))
        {
            return checkedWorkspace(fit, work).orThrow();
        }
        T workspace(M, X, T)(scope auto ref const M fit, scope auto ref X x, scope T[] work)
            if (accepts!(M, X) && is(T == Scalar!M))
        {
            return checkedWorkspace(fit, x, work).orThrow();
        }
    }
    else
    {
        static if (combined)
        {
            auto workspace(M, T)(scope auto ref const M fit, return scope T[] output, scope T[] work)
                if (accepts!(M, typeof(null)) && is(T == Scalar!M))
            {
                return checkedWorkspace(fit, output, work).orThrow();
            }

            auto workspace(M, X, T)(scope auto ref const M fit, scope auto ref X x,
                return scope T[] output, scope T[] work) if (accepts!(M, X) && is(T == Scalar!M))
            {
                return checkedWorkspace(fit, x, output, work).orThrow();
            }
        }
        else
        {
            void workspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work)
                if (accepts!(M, typeof(null)) && is(T == Scalar!M))
            {
                checkedWorkspace(fit, output, work).orThrow();
            }

            void workspace(M, X, T)(scope auto ref const M fit, scope auto ref X x,
                scope T[] output, scope T[] work) if (accepts!(M, X) && is(T == Scalar!M))
            {
                checkedWorkspace(fit, x, output, work).orThrow();
            }
        }

        static if (deletion)
        {
            auto workspace(M, X, Y, T)(scope auto ref const M fit, scope auto ref X x, scope auto ref Y y,
                return scope T[] output, scope T[] work) if (accepts!(M, X, Y) && is(T == Scalar!M))
            {
                return checkedWorkspace(fit, x, y, output, work).orThrow();
            }

            auto checkedWorkspace(M, X, Y, T)(scope auto ref const M fit, scope auto ref X x,
                scope auto ref Y y, return scope T[] output, scope T[] work)
                if (accepts!(M, X, Y) && is(T == Scalar!M))
            {
                T score;
                auto status = into(fit, x, output, work, score, y);
                return publish(status, output, score);
            }
        }

        auto checkedWorkspace(M, T)(scope auto ref const M fit,
            return scope T[] output, scope T[] work) if (accepts!(M, typeof(null)) && is(T == Scalar!M))
        {
            return checkedWorkspace(fit, null, output, work);
        }

        auto checkedWorkspace(M, X, T)(scope auto ref const M fit, scope auto ref X x,
            return scope T[] output, scope T[] work) if (accepts!(M, X) && is(T == Scalar!M))
        {
            T score;
            auto status = into(fit, x, output, work, score);
            return publish(status, output, score);
        }

        private auto publish(T)(RegressionStatus status, return scope T[] output, T score)
        {
            static if (combined)
            {
                import mir.ndslice.slice: sliced;
                alias Value = Report!(T, Allocation.gc, true);
                alias Result = RegressionResult!Value;
                if (status != RegressionStatus.success) return Result(status);
                return Result(status, Value(output.sliced, score));
            }
            else return status;
        }
    }
}

/// Training leverage in observation order. Supply the original design unless comprehensive.
alias leverage = API!(Diagnostic.leverage).get;
///
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    double[3] x = [-1, 0, 1], y = [1, 2, 4];
    auto fit = ols(x[], y[]);
    auto h = fit.leverage(x[]);
    assert(fabs(h[0] - 5.0/6) < 1e-14);
    assert(fabs(h[1] - 1.0/3) < 1e-14);
    auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
    assert(fabs(full.leverage[2] - h[2]) < 1e-14);
    static assert(!__traits(compiles, fit.leverage));
}

/// Checked GC-owned leverage.
alias tryLeverage = API!(Diagnostic.leverage).checked;
/// Reference-counted leverage.
alias rcLeverage = API!(Diagnostic.leverage).rc;
/// Checked reference-counted leverage.
alias tryRcLeverage = API!(Diagnostic.leverage).checkedRc;
/// Custom-allocated leverage.
alias makeLeverage = API!(Diagnostic.leverage).make;
/// Checked custom-allocated leverage.
alias tryMakeLeverage = API!(Diagnostic.leverage).checkedMake;
/// Scratch elements required by leverageWithWorkspace.
alias leverageWorkspaceSize = API!(Diagnostic.leverage).workspaceSize;
/// Checked scratch size.
alias tryLeverageWorkspaceSize = API!(Diagnostic.leverage).checkedSize;
/// Supply observations output elements and at least leverageWorkspaceSize scratch elements.
alias leverageWithWorkspace = API!(Diagnostic.leverage).workspace;
/// Checked caller-owned leverage.
alias tryLeverageWithWorkspace = API!(Diagnostic.leverage).checkedWorkspace;

/// Internally studentized residuals using the full-model residual scale.
alias standardizedResiduals = API!(Diagnostic.standardized).get;
/// Checked calculation.
alias tryStandardizedResiduals = API!(Diagnostic.standardized).checked;
/// Reference-counted result.
alias rcStandardizedResiduals = API!(Diagnostic.standardized).rc;
/// Checked reference-counted result.
alias tryRcStandardizedResiduals = API!(Diagnostic.standardized).checkedRc;
/// Custom-allocated vector.
alias makeStandardizedResiduals = API!(Diagnostic.standardized).make;
/// Checked custom calculation.
alias tryMakeStandardizedResiduals = API!(Diagnostic.standardized).checkedMake;
/// Required scratch length in elements.
alias standardizedResidualsWorkspaceSize = API!(Diagnostic.standardized).workspaceSize;
/// Checked scratch length.
alias tryStandardizedResidualsWorkspaceSize = API!(Diagnostic.standardized).checkedSize;
/// Supply one output element per observation and scratch.
alias standardizedResidualsWithWorkspace = API!(Diagnostic.standardized).workspace;
/// Checked caller-storage calculation.
alias tryStandardizedResidualsWithWorkspace = API!(Diagnostic.standardized).checkedWorkspace;

/// Leave-one-out residuals in the original response units.
alias deletedResiduals = API!(Diagnostic.deleted).get;
/// Checked calculation.
alias tryDeletedResiduals = API!(Diagnostic.deleted).checked;
/// Reference-counted result.
alias rcDeletedResiduals = API!(Diagnostic.deleted).rc;
/// Checked reference-counted result.
alias tryRcDeletedResiduals = API!(Diagnostic.deleted).checkedRc;
/// Custom-allocated vector.
alias makeDeletedResiduals = API!(Diagnostic.deleted).make;
/// Checked custom calculation.
alias tryMakeDeletedResiduals = API!(Diagnostic.deleted).checkedMake;
/// Required scratch length in elements.
alias deletedResidualsWorkspaceSize = API!(Diagnostic.deleted).workspaceSize;
/// Checked scratch length.
alias tryDeletedResidualsWorkspaceSize = API!(Diagnostic.deleted).checkedSize;
/// Supply one output element per observation and scratch.
alias deletedResidualsWithWorkspace = API!(Diagnostic.deleted).workspace;
/// Checked caller-storage calculation.
alias tryDeletedResidualsWithWorkspace = API!(Diagnostic.deleted).checkedWorkspace;

/// Sum of squared deleted residuals. Only temporary scratch is allocated.
alias press = API!(Diagnostic.press).get;
/// Checked calculation.
alias tryPress = API!(Diagnostic.press).checked;
/// Use a custom allocator for temporary workspace.
alias makePress = API!(Diagnostic.press).make;
/// Checked custom calculation.
alias tryMakePress = API!(Diagnostic.press).checkedMake;
/// Required scratch length in elements.
alias pressWorkspaceSize = API!(Diagnostic.press).workspaceSize;
/// Checked scratch length.
alias tryPressWorkspaceSize = API!(Diagnostic.press).checkedSize;
/// Supply scratch only. The score is returned directly.
alias pressWithWorkspace = API!(Diagnostic.press).workspace;
/// Checked caller-storage calculation.
alias tryPressWithWorkspace = API!(Diagnostic.press).checkedWorkspace;

/// Residual variance after omitting each observation. Optionally pass y after X.
alias deletedResidualVariances = API!(Diagnostic.variance).get;
/// Checked calculation.
alias tryDeletedResidualVariances = API!(Diagnostic.variance).checked;
/// Reference-counted result.
alias rcDeletedResidualVariances = API!(Diagnostic.variance).rc;
/// Checked reference-counted result.
alias tryRcDeletedResidualVariances = API!(Diagnostic.variance).checkedRc;
/// Custom-allocated vector.
alias makeDeletedResidualVariances = API!(Diagnostic.variance).make;
/// Checked custom calculation.
alias tryMakeDeletedResidualVariances = API!(Diagnostic.variance).checkedMake;
/// Required scratch length in elements.
alias deletedResidualVariancesWorkspaceSize = API!(Diagnostic.variance).workspaceSize;
/// Checked scratch length.
alias tryDeletedResidualVariancesWorkspaceSize = API!(Diagnostic.variance).checkedSize;
/// Supply one output element per observation and scratch.
alias deletedResidualVariancesWithWorkspace = API!(Diagnostic.variance).workspace;
/// Checked caller-storage calculation.
alias tryDeletedResidualVariancesWithWorkspace = API!(Diagnostic.variance).checkedWorkspace;

/// Externally studentized residuals. Optionally pass y after X.
alias studentizedResiduals = API!(Diagnostic.studentized).get;
/// Checked calculation.
alias tryStudentizedResiduals = API!(Diagnostic.studentized).checked;
/// Reference-counted result.
alias rcStudentizedResiduals = API!(Diagnostic.studentized).rc;
/// Checked reference-counted result.
alias tryRcStudentizedResiduals = API!(Diagnostic.studentized).checkedRc;
/// Custom-allocated vector.
alias makeStudentizedResiduals = API!(Diagnostic.studentized).make;
/// Checked custom calculation.
alias tryMakeStudentizedResiduals = API!(Diagnostic.studentized).checkedMake;
/// Required scratch length in elements.
alias studentizedResidualsWorkspaceSize = API!(Diagnostic.studentized).workspaceSize;
/// Checked scratch length.
alias tryStudentizedResidualsWorkspaceSize = API!(Diagnostic.studentized).checkedSize;
/// Supply one output element per observation and scratch.
alias studentizedResidualsWithWorkspace = API!(Diagnostic.studentized).workspace;
/// Checked caller-storage calculation.
alias tryStudentizedResidualsWithWorkspace = API!(Diagnostic.studentized).checkedWorkspace;

/// Cook's distance using the numerical rank and full-model residual scale.
alias cooksDistance = API!(Diagnostic.cook).get;
/// Checked calculation.
alias tryCooksDistance = API!(Diagnostic.cook).checked;
/// Reference-counted result.
alias rcCooksDistance = API!(Diagnostic.cook).rc;
/// Checked reference-counted result.
alias tryRcCooksDistance = API!(Diagnostic.cook).checkedRc;
/// Custom-allocated vector.
alias makeCooksDistance = API!(Diagnostic.cook).make;
/// Checked custom calculation.
alias tryMakeCooksDistance = API!(Diagnostic.cook).checkedMake;
/// Required scratch length in elements.
alias cooksDistanceWorkspaceSize = API!(Diagnostic.cook).workspaceSize;
/// Checked scratch length.
alias tryCooksDistanceWorkspaceSize = API!(Diagnostic.cook).checkedSize;
/// Supply one output element per observation and scratch.
alias cooksDistanceWithWorkspace = API!(Diagnostic.cook).workspace;
/// Checked caller-storage calculation.
alias tryCooksDistanceWithWorkspace = API!(Diagnostic.cook).checkedWorkspace;

/// Change in fitted value in units of deleted standard error times sqrt(leverage).
alias dffits = API!(Diagnostic.dffits).get;
/// Checked calculation.
alias tryDffits = API!(Diagnostic.dffits).checked;
/// Reference-counted result.
alias rcDffits = API!(Diagnostic.dffits).rc;
/// Checked reference-counted result.
alias tryRcDffits = API!(Diagnostic.dffits).checkedRc;
/// Custom-allocated vector.
alias makeDffits = API!(Diagnostic.dffits).make;
/// Checked custom calculation.
alias tryMakeDffits = API!(Diagnostic.dffits).checkedMake;
/// Required scratch length in elements.
alias dffitsWorkspaceSize = API!(Diagnostic.dffits).workspaceSize;
/// Checked scratch length.
alias tryDffitsWorkspaceSize = API!(Diagnostic.dffits).checkedSize;
/// Supply one output element per observation and scratch.
alias dffitsWithWorkspace = API!(Diagnostic.dffits).workspace;
/// Checked caller-storage calculation.
alias tryDffitsWithWorkspace = API!(Diagnostic.dffits).checkedWorkspace;

/// Compute all three vectors and PRESS together, sharing the leverage calculation.
alias olsDiagnostics = API!(Diagnostic.all).get;
/// Checked calculation.
alias tryOlsDiagnostics = API!(Diagnostic.all).checked;
/// Reference-counted result.
alias rcOlsDiagnostics = API!(Diagnostic.all).rc;
/// Checked reference-counted result.
alias tryRcOlsDiagnostics = API!(Diagnostic.all).checkedRc;
/// Custom result. Release once with disposeOlsDiagnostics.
alias makeOlsDiagnostics = API!(Diagnostic.all).make;
/// Checked custom calculation.
alias tryMakeOlsDiagnostics = API!(Diagnostic.all).checkedMake;
/// Required scratch length in elements.
alias olsDiagnosticsWorkspaceSize = API!(Diagnostic.all).workspaceSize;
/// Checked scratch length.
alias tryOlsDiagnosticsWorkspaceSize = API!(Diagnostic.all).checkedSize;
/// Supply 3*n output elements and scratch. The result borrows the output.
alias olsDiagnosticsWithWorkspace = API!(Diagnostic.all).workspace;
/// Checked caller-storage calculation.
alias tryOlsDiagnosticsWithWorkspace = API!(Diagnostic.all).checkedWorkspace;

/// Compute all seven vectors and PRESS together, sharing the leverage calculation.
alias olsInfluence = API!(Diagnostic.influence).get;
/// Calculate all influence measures in a single leverage traversal.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    double[5] x = [0, 1, 2, 3, 4], y = [0, 1, 0, 4, 6];
    auto fit = ols(x[], y[]);
    auto report = fit.olsInfluence(x[], y[]);
    assert(report.observations == 5);
    assert(report.cooksDistance == fit.cooksDistance(x[]));
    assert(report.studentizedResiduals == fit.studentizedResiduals(x[], y[]));
    auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
    auto direct = full.olsInfluence;
    assert(direct.dffits == full.dffits);
    assert(direct.press == full.press);
}

/// Checked calculation.
alias tryOlsInfluence = API!(Diagnostic.influence).checked;
/// Reference-counted result.
alias rcOlsInfluence = API!(Diagnostic.influence).rc;
/// Checked reference-counted result.
alias tryRcOlsInfluence = API!(Diagnostic.influence).checkedRc;
/// Custom result. Release once with disposeOlsInfluence.
alias makeOlsInfluence = API!(Diagnostic.influence).make;
/// Checked custom calculation.
alias tryMakeOlsInfluence = API!(Diagnostic.influence).checkedMake;
/// Required scratch length in elements.
alias olsInfluenceWorkspaceSize = API!(Diagnostic.influence).workspaceSize;
/// Checked scratch length.
alias tryOlsInfluenceWorkspaceSize = API!(Diagnostic.influence).checkedSize;
/++
Supply 7*n output elements followed by scratch. The borrowed vectors are
ordered as leverage, standardized residuals, deleted residuals,
deleted residual variances, externally studentized residuals, Cook's distance
and DFFITS. PRESS is returned by value.
+/
alias olsInfluenceWithWorkspace = API!(Diagnostic.influence).workspace;
/// Checked caller-storage calculation.
alias tryOlsInfluenceWithWorkspace = API!(Diagnostic.influence).checkedWorkspace;

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    alias S = RegressionStatus;
    double[4] x = [0, 1, 2, 3], y = [0, 1, 3, 6];
    double[40] values;
    double[64] scratch;
    size_t[4] order;
    double[4] h;
    static foreach (policy; [OlsStorage.compact, OlsStorage.standard, OlsStorage.comprehensive])
    {{
        auto size = tryOlsWorkspaceSize!(double, policy)(1, 4).value;
        auto res = tryOlsWithWorkspace!policy(x[], y[], values[0 .. size.result], scratch[], order[]);
        assert(res.status == S.success);
        auto fit = res.value;
        assert(fit.tryLeverageWorkspaceSize.value == 8);
        static if (policy == OlsStorage.comprehensive)
            assert(fit.tryLeverageWithWorkspace(h[], scratch[]) == S.success);
        else
            assert(fit.tryLeverageWithWorkspace(x[], h[], scratch[]) == S.success);
        foreach (i, expected; [0.7, 0.3, 0.3, 0.7])
            assert(fabs(h[i] - expected) < 1e-14);
    }}
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim, map;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import std.math: fabs;
    import std.exception: assertThrown;
    alias S = RegressionStatus;
    const double[10] data = [1, 3, 2, 5, 3, 7, 4, 9, 5, 11];
    double[5] y = [2, 5, 5, 8, 9];
    auto x = data[].sliced(5, 2);
    auto rows = x.byDim!0;
    auto model = rcOls!(OlsStorage.comprehensive)(rows, y[]);
    auto rc = model.rcLeverage;
    assert(model.rank == 2);
    double[5] result;
    double[11] work;
    model.leverageWithWorkspace(result[], work[]);
    foreach (i, expected; [0.6, 0.3, 0.2, 0.3, 0.6])
        assert(fabs(rc[i] - expected) < 1e-14 && result[i] == rc[i]);
    auto fit = ols(rows, y[]);
    auto view = x.universal.transposed;
    fit.leverageWithWorkspace(rows, result[], work[]);
    assert(result[] == fit.leverage(view).field);
    assert(fit.tryLeverage(view[0 .. 1, 0 .. 5]).status == S.invalidDimensions);
    assert(fit.tryLeverage(view[0 .. 2, 0 .. 4]).status == S.invalidDimensions);
    assert(fit.tryLeverageWithWorkspace(rows, result[0 .. 4], work[]) == S.invalidStorage);
    assert(fit.tryLeverageWithWorkspace(rows, result[], work[0 .. 2]) == S.insufficientWorkspace);
    assert(model.tryLeverageWithWorkspace(work[0 .. 5], work[]) == S.invalidStorage);
    size_t reads;
    double read(double v)
    {
        model = typeof(model).init;
        ++reads;
        return reads == 10 ? double.nan : v;
    }
    result[] = 42;
    assert(model.tryLeverageWithWorkspace(view.map!read, result[], work[]) == S.nonfiniteInput);
    foreach (v; result) assert(v == 42);
    assert(reads == 10 && rc[2] > 0);
    assert(model.tryLeverage.status == S.uninitialized);
    assert(model.tryLeverageWithWorkspace(result[], work[]) == S.uninitialized);
    assertThrown!RegressionException(model.leverage);
}

version(mir_stat_test_regression)
unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.exception: assertThrown;
    alias S = RegressionStatus;
    static struct Stack
    {
        void[][2] blocks;
        size_t live;
        size_t stop = 2;
        void[] allocate(size_t bytes)
        {
            if (live == stop) return null;
            return blocks[live++] = Mallocator.instance.allocate(bytes);
        }
        bool deallocate(void[] b) nothrow
        {
            assert(live && blocks[live-1] is b);
            --live;
            return Mallocator.instance.deallocate(b);
        }
    }
    Stack stack;
    double[3] x = [-1, 0, 1], y = [1, 2, 3];
    auto fit = ols(x[], y[]);
    auto h = fit.makeLeverage(stack, x[]);
    assert(stack.live == 1 && h[0] > 0);
    stack.dispose(h.field);
    stack.stop = 0;
    assert(fit.tryMakeLeverage(stack, x[]).status == S.insufficientStorage);
    stack.stop = 1;
    assert(fit.tryMakeLeverage(stack, x[]).status == S.insufficientWorkspace);
    assert(!stack.live);
    stack.stop = 2;
    double fail(double v) { throw new Exception("computed predictor"); }
    auto report = fit.makeOlsInfluence(stack, x[], y[]);
    assert(stack.live == 1 && report.leverage[0] > 0);
    disposeOlsInfluence(stack, report);
    disposeOlsInfluence(stack, report);
    assert(!report.observations && !stack.live);
    assertThrown!Exception(cast(void) fit.tryMakeOlsInfluence(stack, x[].sliced.map!fail, y[]));
    assert(!stack.live);
    assertThrown!Exception(cast(void) fit.tryMakeLeverage(stack, x[].sliced.map!fail));
    assert(!stack.live);
    x[1] = double.infinity;
    assert(fit.tryMakeLeverage(stack, x[]).status == S.nonfiniteInput);
    assert(fit.tryMakeOlsInfluence(stack, x[], y[]).status == S.nonfiniteInput);
    assert(!stack.live);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    double[3] x = [-1, 0, 1], y = [1, 2, 4];
    auto fit = ols(x[], y[]);
    auto d = fit.olsDiagnostics(x[]);
    assert(d.observations == 3);
    // With one residual degree of freedom, each standardized
    // residual has magnitude one. Leave-one-out fits are exact.
    foreach (i, expected; [1.0, -0.5, 1.0])
    {
        assert(fabs(d.deletedResiduals[i] - expected) < 1e-14);
        assert(fabs(d.standardizedResiduals[i] - (i == 1 ? -1 : 1)) < 1e-14);
    }
    assert(fabs(d.press - 2.25) < 1e-14);
    assert(d.press == fit.press(x[]));
    assert(d.leverage.field == fit.leverage(x[]).field);
    assert(d.deletedResiduals.field == fit.deletedResiduals(x[]).field);
    assert(d.standardizedResiduals.field == fit.standardizedResiduals(x[]).field);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, isNaN, sqrt, ldexp;
    import std.meta: AliasSeq;
    alias S = RegressionStatus;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Check every deletion against an independent fit that omits
        // both the held-out observation and a redundant predictor.
        T[18] data = [1, 2, 0, 4, -1, 1, 0, -1, 1, 3, 2, 3, 1, 2, 0, 4, -1, 1];
        T[6] y = [2, 1, 7, 3, 5, 3];
        auto x = data[].sliced(3, 6);
        auto fit = ols(x, y[]);
        auto full = ols!(OlsStorage.comprehensive)(x, y[]);
        auto a = fit.olsDiagnostics(x);
        auto b = full.olsDiagnostics;
        assert(fit.rank == 3 && full.rankDeficient);
        T trace = 0, score = 0;
        foreach (i; 0 .. y.length)
        {
            T[10] predictors;
            T[5] response;
            size_t m;
            foreach (j; 0 .. y.length) if (i != j)
            {
                predictors[m] = x[0, j];
                predictors[5+m] = x[1, j];
                response[m++] = y[j];
            }
            auto reduced = ols(predictors[].sliced(2, 5), response[]);
            const expected = y[i] - reduced.predict(x[0 .. 2, i .. i+1])[0];
            score += expected * expected;
            const h = a.leverage[i];
            trace += h;
            assert(h >= 0 && h <= 1);
            assert(fabs(h - b.leverage[i]) < 128*T.epsilon);
            assert(fabs(a.deletedResiduals[i] - expected) < 512*T.epsilon);
            assert(fabs(b.deletedResiduals[i] - expected) < 512*T.epsilon);
            const z = fit.residuals[i] / (fit.residualStandardError * sqrt(1-h));
            assert(fabs(z - b.standardizedResiduals[i]) < 128*T.epsilon);
        }
        assert(fabs(trace - 3) < 64*T.epsilon);
        assert(fabs(a.press / score - 1) < 256*T.epsilon);
        assert(fabs(full.press / score - 1) < 256*T.epsilon);

        T[3] single = [1, 0, 0], obs = [0, 1, 1];
        auto unit = ols!(Intercept.exclude)(single[], obs[]);
        auto singular = unit.olsDiagnostics(single[]);
        assert(isNaN(singular.deletedResiduals[0]) && isNaN(singular.standardizedResiduals[0]));
        assert(singular.deletedResiduals[1] == 1 && isNaN(singular.press));
        const d = ldexp(T(1), 3 - T.mant_dig);
        single[1] = d;
        auto near = ols!(Intercept.exclude, OlsStorage.comprehensive)(single[], obs[]);
        assert(near.leverage[0] == 1);
        assert(fabs(near.deletedResiduals[0] * d + 1) < 16*T.epsilon);
        assert(fabs(near.press * d * d - 1) < 16*T.epsilon);

        single[] = 0;
        auto zero = ols!(Intercept.exclude, OlsStorage.comprehensive)(single[], obs[]);
        assert(zero.rank == 0 && zero.press == 2 && zero.leverage[0] == 0);
        auto intercept = ols!"~ 1"(single[], obs[]);
        assert(intercept.leverage(single[])[0] == T(1)/3);
        auto perfect = ols!"~ 1"(single[], single[]);
        assert(perfect.press(single[]) == 0 && isNaN(perfect.standardizedResiduals(single[])[0]));
        single[0] = 1;
        auto saturated = ols(single[0 .. 2], obs[0 .. 2]);
        assert(saturated.leverage(single[0 .. 2])[1] == 1 && isNaN(saturated.press(single[0 .. 2])));
        auto small = ols!(OlsStorage.compact)(x, y[]);
        static assert(!__traits(compiles, small.olsDiagnostics(x)));
        static assert(!__traits(compiles, small.press(x)));
        assert(bufferSize!T(size_t.max / T.sizeof, 3, 2).status == S.invalidDimensions);
    }}
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    alias S = RegressionStatus;
    double[3] x = [-1, 0, 1], y = [1, 2, 4];
    enum sizes = olsWorkspaceSize!(double, OlsStorage.comprehensive)(1, 3);
    double[sizes.result] values;
    double[sizes.work] scratch;
    size_t[sizes.order] order;
    auto model = tryOlsWithWorkspace!(OlsStorage.comprehensive)(x[], y[], values[], scratch[], order[]);
    assert(model.status == S.success);
    auto fit = model.value;
    double[9] output = 42;
    double[14] work = 17;
    assert(fit.tryOlsDiagnosticsWorkspaceSize.value == 13);
    assert(fit.tryOlsDiagnosticsWithWorkspace(output[], work[0 .. 11]).status == S.insufficientWorkspace);
    assert(fit.tryOlsDiagnosticsWithWorkspace(work[0 .. 9], work[]).status == S.invalidStorage);
    assert(fit.tryOlsDiagnosticsWithWorkspace(values[0 .. 9], work[]).status == S.invalidStorage);
    foreach (v; output) assert(v == 42);
    auto result = fit.tryOlsDiagnosticsWithWorkspace(output[], work[]);
    assert(result.status == S.success && work[12] == 17);
    auto d = result.value;
    static assert(d.borrowed);
    assert(d.leverage.field is output[0 .. 3] && d.deletedResiduals.field is output[6 .. 9]);
    auto p = fit.tryPressWithWorkspace(work[]);
    assert(p.status == S.success && p.value == d.press);
    assert(fit.tryPressWorkspaceSize.value == 6);
    assert(fit.tryPressWithWorkspace(x[], work[0 .. 4]).status == S.success);
    assert(fit.tryPressWithWorkspace(x[], work[0 .. 3]).status == S.insufficientWorkspace);
    double[3] z;
    assert(fit.tryStandardizedResidualsWithWorkspace(z[], work[]) == S.success);
    assert(z[] == d.standardizedResiduals.field);
    auto owned = fit.tryRcOlsDiagnostics;
    assert(owned.status == S.success);
    work[] = 0;
    values[] = 0;
    assert(owned.value.deletedResiduals == d.deletedResiduals);
    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape(OlsFit!(double, OlsStorage.comprehensive) f) @safe
        {
            double[9] data;
            double[13] temp;
            return f.tryOlsDiagnosticsWithWorkspace(data[], temp[]);
        }
    }));
}

version(mir_stat_test_regression)
unittest
{
    import mir.stat.regression;
    import std.experimental.allocator.mallocator: Mallocator;
    alias S = RegressionStatus;
    double[4] x = [0, 1, 2, 4], y = [1, 3, 7, 8];
    auto model = rcOls(x[], y[]);
    auto rc = model.rcOlsDiagnostics(x[]);
    auto retained = rc.deletedResiduals;
    auto copy = rc;
    rc = typeof(rc).init;
    assert(copy.deletedResiduals == retained);
    copy = typeof(copy).init;
    auto custom = model.makeOlsDiagnostics(Mallocator.instance, x[]);
    assert(custom.deletedResiduals == retained);
    assert(custom.press == model.makePress(Mallocator.instance, x[]));
    double[12] output;
    double[16] work;
    auto d = model.olsDiagnosticsWithWorkspace(x[], output[], work[]);
    assert(d.press == model.pressWithWorkspace(x[], work[]) && d.press == custom.press);
    assert(d.deletedResiduals == retained);
    disposeOlsDiagnostics(Mallocator.instance, custom);
    disposeOlsDiagnostics(Mallocator.instance, custom);
    assert(!custom.observations);
    x[3] = 1e5;
    output[] = 42;
    assert(model.tryOlsDiagnosticsWithWorkspace(x[], output[], work[]).status == S.numericalFailure);
    foreach (v; output) assert(v == 42);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, ldexp;
    // Put the dominant row second. The orthogonal reconstruction can
    // lose its residual entirely, even for a representable deletion.
    foreach (e; [-55, -100, -700])
    {
        const d = ldexp(1.0, e);
        const scale = e == -700 ? d : 1.0;
        double[3] x = [d, 1, 0], y = [scale, 0, scale];
        auto fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        foreach (report; [fit.olsDiagnostics, fit.olsDiagnostics(x[])])
        {
            assert(report.leverage[1] == 1);
            assert(fabs(report.deletedResiduals[1] / (scale / d) + 1) < 1e-14);
            assert(fabs(report.standardizedResiduals[1] + 1) < 1e-14);
        }
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: isNaN, ldexp;
    // Deleting observation zero leaves identical columns. A small
    // surviving pivot amplifies roundoff in the projection column.
    foreach (e; [-30, -32])
    {
        double[8] x = [1, 2, 3, 4, 1 + ldexp(1.0, e), 2, 3, 4];
        double[4] y = [1, 5, 3, 4];
        auto design = x[].sliced(2, 4);
        auto fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(design, y[]);
        assert(fit.rank == 2);
        foreach (d; [fit.olsDiagnostics, fit.olsDiagnostics(design)])
        {
            assert(isNaN(d.deletedResiduals[0]) && isNaN(d.press));
            assert(!isNaN(d.deletedResiduals[1]));
        }
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, ldexp;
    // A second direction forces projection-column recovery. The retained
    // coefficient associated with the first observation is pivoted.
    const d = ldexp(1.0, -20);
    double[8] data = [1, d, 0, 0, 0, 0, 1, 1];
    double[4] y = [0, 1, 0, 1];
    auto x = data[].sliced(2, 4);
    auto model = ols!(Intercept.exclude, OlsStorage.comprehensive)(x, y[]);
    assert(model.permutation[0] == 1);
    foreach (report; [model.olsDiagnostics, model.olsDiagnostics(x)])
    {
        assert(fabs(report.deletedResiduals[0] * d + 1) < 1e-9);
        assert(fabs(report.deletedResiduals[2] + 1) < 1e-12);
    }
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    alias S = RegressionStatus;
    const double d = 0x1p-60;
    double[4] x = 0, y = [1, 0, d, -d], result;
    double[48] values, scratch;
    size_t[2] order;
    static foreach (storage; [OlsStorage.standard, OlsStorage.comprehensive])
    {{
        auto size = tryOlsWorkspaceSize!(double, "~ 1", storage)(1, 4).value;
        auto res = tryOlsWithWorkspace!("~ 1", storage)(x[], y[], values[0 .. size.result], scratch[], order[]);
        assert(res.status == S.success);
        auto fit = res.value;
        assert(fit.tryStudentizedResidualsWithWorkspace(x[], y[], result[], scratch[]) == S.success);
        assert(fabs(result[0]*d - sqrt(0.75)) < 1e-14);
        static if (storage == OlsStorage.comprehensive)
        {
            assert(fit.tryDeletedResidualVariancesWithWorkspace(result[], scratch[]) == S.success);
            assert(fabs(result[0]/(d*d) - 1) < 1e-14);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: isNaN, fabs;
    alias S = RegressionStatus;
    double[5] x = [0, 1, 2, 3, 4], y = [0, 1, 0, 4, 6], result;
    auto fit = ols(x[], y[]);
    auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
    auto compact = ols!(OlsStorage.compact)(x[], y[]);
    static assert(!__traits(compiles, compact.studentizedResiduals(x[])));
    static assert(!__traits(compiles, fit.deletedResidualVariances));
    auto variance = full.deletedResidualVariances;
    auto external = fit.studentizedResiduals(x[], y[]);
    auto work = new double[fit.studentizedResidualsWorkspaceSize];
    fit.studentizedResidualsWithWorkspace(x[], y[], result[], work);
    assert(result[] == external.field);
    auto direct = full.studentizedResiduals;
    foreach (i; 0 .. 5)
    {
        double[4] z, v;
        size_t k;
        foreach (j; 0 .. 5)
            if (j != i) { z[k] = x[j]; v[k++] = y[j]; }
        auto deleted = ols(z[], v[]);
        assert(fabs(variance[i] - deleted.residualVariance) < 1e-13);
        assert(fabs(external[i] - direct[i]) < 1e-13);
    }
    result[] = 12;
    assert(fit.tryStudentizedResiduals(x[], y[0 .. 4]).status == S.invalidDimensions);
    assert(fit.tryStudentizedResidualsWithWorkspace(x[], y[], y[], work) == S.invalidStorage);
    assert(fit.tryStudentizedResidualsWithWorkspace(x[], y[], result[], work[1 .. $]) == S.insufficientWorkspace);
    y[4] = double.nan;
    assert(fit.tryStudentizedResidualsWithWorkspace(x[], y[], result[], work) == S.nonfiniteInput);
    foreach (value; result) assert(value == 12);
    y[] = [1, 0, 0, 0, 0];
    fit = ols!"~ 1"(x[], y[]);
    assert(isNaN(fit.studentizedResiduals(x[])[0]));
    assert(fit.studentizedResiduals(x[], y[])[0] == double.infinity);
    assert(fit.deletedResidualVariances(x[], y[])[0] == 0);
}

version(mir_stat_test_regression)
unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.exception: assertThrown;
    import std.math: fabs;
    const float[4] x = [1, 2, 3, 4], y = [1, 0, 0.001, -0.001];
    auto fit = rcOls!("~ 1", OlsStorage.comprehensive)(x[], y[]);
    auto response = y[].sliced.map!"a";
    auto result = fit.rcStudentizedResiduals(x[], response);
    auto v = fit.makeDeletedResidualVariances(Mallocator.instance, x[], response);
    assert(fabs(v[0] - 1e-6) < 1e-12);
    Mallocator.instance.dispose(v.field);
    assert(fabs(fit.rcDeletedResidualVariances[0] - 1e-6) < 1e-12);
    assertThrown!RegressionException(fit.studentizedResiduals(x[], y[0 .. 3]));
    fit = typeof(fit).init;
    assert(fabs(result[0] - 866.0254) < 1e-3);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: sqrt, fabs, isNaN;
    double[12] design = [0, 1, 2, 3, 4, 5, 0, 2, 4, 6, 8, 10];
    double[6] y = [0, 1, 0, 4, 6, 3];
    auto x = design[].sliced(2, 6);
    auto fit = ols!(OlsStorage.comprehensive)(x, y[]);
    assert(fit.rank == 2 && fit.rankDeficient);
    static assert(!__traits(compiles, fit.cooksDistance(x, y[])));
    auto h = fit.leverage;
    auto cook = fit.cooksDistance;
    auto change = fit.dffits(x, y[]);
    auto t = fit.studentizedResiduals;
    foreach (i; 0 .. 6)
    {
        double[5] z, v;
        size_t k;
        foreach (j; 0 .. 6)
            if (j != i) { z[k] = design[j]; v[k++] = y[j]; }
        auto deleted = ols(z[], v[]);
        auto predictions = deleted.predict(design[0 .. 6]);
        double sum = 0;
        foreach (j, p; predictions.field)
        {
            const diff = fit.fittedValues[j] - p;
            sum += diff*diff;
        }
        const diff = fit.fittedValues[i] - predictions[i];
        assert(fabs(cook[i] - sum/(2*fit.residualVariance)) < 1e-12);
        assert(fabs(change[i] - diff/sqrt(h[i]*deleted.residualVariance)) < 1e-12);
        assert(fabs(t[i] - (y[i] - predictions[i])*sqrt((1-h[i])/deleted.residualVariance)) < 1e-12);
    }
    auto one = ols(design[0 .. 3], y[0 .. 3]);
    assert(one.cooksDistance(design[0 .. 3])[1] > 0);
    assert(isNaN(one.dffits(design[0 .. 3])[1]));
    assert(isNaN(one.deletedResidualVariances(design[0 .. 3])[1]));
    auto saturated = ols(design[0 .. 2], y[0 .. 2]);
    assert(isNaN(saturated.cooksDistance(design[0 .. 2])[0]));
    assert(isNaN(saturated.dffits(design[0 .. 2])[0]));
    y[] = 2;
    auto exact = ols!(OlsStorage.comprehensive)(x, y[]);
    assert(isNaN(exact.cooksDistance[0]) && isNaN(exact.dffits[0]));
    assert(exact.deletedResidualVariances[0] == 0);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, isNaN, sqrt;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[4] x = [1, 0, 0, 0], y = [0, -1, 0, 0];
        auto fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        assert(isNaN(fit.cooksDistance[0]));
        assert(isNaN(fit.dffits[0]));
        assert(fit.studentizedResiduals[1] == -T.infinity && isNaN(fit.dffits[1]));
        assert(fit.cooksDistance[1] == 0 && fit.dffits[2] == 0);
        x[] = 0;
        y[] = [1, 2, 3, 4];
        fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        assert(!fit.rank && isNaN(fit.cooksDistance[0]) && fit.dffits[0] == 0);
        y[] = [1, 0, 0, 0];
        fit = ols!("~ 1", OlsStorage.comprehensive)(x[], y[]);
        assert(fit.dffits[0] == T.infinity);
        const d = T.epsilon / 32;
        x[] = [d, 1, 0, 0];
        y[] = [1, 0, d, d];
        fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        assert(fit.leverage[1] == 1);
        assert(fabs(fit.dffits[1]*d*d + 1) < 50*T.epsilon);
        assert(fabs(fit.cooksDistance[1]*d*d - 3) < 50*T.epsilon);
    }}
    const double tiny = 0x1p-600;
    double[3] small = [tiny, 1, 0], noise = [1, 0, tiny];
    auto dominant = ols!(Intercept.exclude, OlsStorage.comprehensive)(small[], noise[]);
    assert(dominant.leverage[0] == 0);
    assert(fabs(dominant.dffits[0] - 1) < 1e-14);
    assert(fabs(dominant.dffits(small[], noise[])[0] - 1) < 1e-14);

    double[2] zeros = 0, response = [0x1p900, 0x1p-300];
    auto zero = ols!(Intercept.exclude)(zeros[], response[]);
    assert(zero.deletedResidualVariances(zeros[])[0] == 0x1p-600);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    alias S = RegressionStatus;
    double[5] x = [0, 1, 2, 3, 4], y = [0, 1, 0, 4, 6];
    double[35] output;
    double[64] values, scratch;
    size_t[4] order;
    static foreach (storage; [OlsStorage.standard, OlsStorage.comprehensive])
    {{
        auto size = tryOlsWorkspaceSize!(double, storage)(1, 5).value;
        auto res = tryOlsWithWorkspace!storage(x[], y[], values[0 .. size.result], scratch[], order[]);
        assert(res.status == S.success);
        auto fit = res.value;
        auto count = fit.tryOlsInfluenceWorkspaceSize.value;
        assert(count == (storage == OlsStorage.standard ? 43 : 45));
        auto work = scratch[0 .. count];
        auto checked = fit.tryOlsInfluenceWithWorkspace(x[], y[], output[], work);
        assert(checked.status == S.success);
        auto report = checked.value;
        static assert(report.borrowed);
        assert(report.leverage.field is output[0 .. 5]);
        assert(report.standardizedResiduals.field is output[5 .. 10]);
        assert(report.deletedResiduals.field is output[10 .. 15]);
        assert(report.deletedResidualVariances.field is output[15 .. 20]);
        assert(report.studentizedResiduals.field is output[20 .. 25]);
        assert(report.cooksDistance.field is output[25 .. 30]);
        assert(report.dffits.field is output[30 .. 35]);
        output[] = 7;
        assert(fit.tryOlsInfluenceWithWorkspace(x[], y[], output[], work[0 .. 42]).status
            == S.insufficientWorkspace);
        assert(fit.tryOlsInfluenceWithWorkspace(x[], output[0 .. 15], work).status == S.invalidStorage);
        assert(fit.tryOlsInfluenceWithWorkspace(x[], y[], output[], values[]).status == S.invalidStorage);
        foreach (e; output) assert(e == 7);
        static if (storage == OlsStorage.comprehensive)
            assert(fit.tryOlsInfluenceWithWorkspace(output[], work).status == S.success);
    }}
    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape(OlsFit!double fit, double[] x, double[] y) @safe
        {
            double[35] data;
            double[45] temp;
            return fit.tryOlsInfluenceWithWorkspace(x, y, data[], temp[]);
        }
    }));
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim, map;
    const double[10] data = [1, 3, 2, 5, 3, 7, 4, 9, 5, 11];
    const double[5] y = [2, 5, 5, 8, 9];
    auto rows = data[].sliced(5, 2).byDim!0;
    auto model = rcOls(rows, y[]);
    auto report = model.rcOlsInfluence(rows, y[].sliced.map!"a");
    auto copy = report;
    auto residuals = report.studentizedResiduals;
    report = typeof(report).init;
    auto old = model.olsDiagnostics(rows);
    assert(old.press == copy.press);
    assert(old.leverage == copy.leverage && old.standardizedResiduals == copy.standardizedResiduals);
    assert(old.deletedResiduals == copy.deletedResiduals);
    assert(model.deletedResidualVariances(rows) == copy.deletedResidualVariances);
    double[35] output;
    auto work = new double[model.olsInfluenceWorkspaceSize];
    auto borrowed = model.olsInfluenceWithWorkspace(rows, y[], output[], work);
    assert(borrowed.dffits == copy.dffits && borrowed.cooksDistance == copy.cooksDistance);
    copy = typeof(copy).init;
    model = typeof(model).init;
    assert(residuals == borrowed.studentizedResiduals);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    const double d = 0x1p-30, noise = 0x1p-70;
    double[3] x = [1, d, 0];
    // After deleting either outlier only one nonzero predictor remains.
    // The residual norm must not include the squared predictor ratio.
    foreach (i; 0 .. 2)
    {
        double[3] y = [1, 1, noise];
        if (!i) y[0] = 0;
        auto full = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        auto fit = ols!(Intercept.exclude)(x[], y[]);
        assert(fabs(full.deletedResidualVariances[i] / (noise*noise) - 1) < 1e-14);
        assert(fabs(fit.deletedResidualVariances(x[], y[])[i] / (noise*noise) - 1) < 1e-14);
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    // Normalizing two equal surviving entries by sqrt(2) twice can
    // swamp the residual at the observation with a zero predictor.
    foreach (scale; [1.0, 0x1p-600, 0x1p600])
    foreach (noise; [0.0, 0x1p-70])
    {
        double[4] x = [scale, scale, scale, 0], y = [3, 1, 1, noise];
        auto full = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        auto standard = ols!(Intercept.exclude)(x[], y[]);
        auto direct = full.olsInfluence;
        auto supplied = standard.olsInfluence(x[], y[]);
        foreach (report; [direct, supplied])
        {
            assert(report.deletedResidualVariances[0] == noise*noise/2);
            if (noise) assert(fabs(report.dffits[0]*noise - 2*sqrt(2.0/3)) < 1e-14);
            else assert(report.studentizedResiduals[0] == double.infinity);
        }
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    // The first entry of the first reflector can lose nearly all its
    // significant bits in 1 - tau, even when h is a normal number.
    foreach (d; [1.2e-16, 3e-16, 1e-12])
    {
        double[3] x = [d, 1, 0], y = [1, 0, d];
        auto fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        auto report = fit.olsInfluence;
        assert(fabs(report.leverage[0] / (d*d) - 1) < 1e-14);
        assert(fabs(report.dffits[0] - 1) < 1e-14);
        assert(fabs(report.cooksDistance[0] / (2*d*d) - 1) < 1e-14);
        assert(report.dffits == fit.dffits);
        assert(fabs(fit.dffits(x[], y[])[0] - 1) < 1e-14);
    }

    // With five residual degrees of freedom, 5 * 2^-152 rounds to
    // the smallest float even though the published leverage is zero.
    float[6] x = [1, 0x1p-76f, 0, 0, 0, 0], y = [0, 1, 0, 0, 0, 0];
    auto fit = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
    assert(fit.leverage[1] == 0);
    assert(fit.cooksDistance[1] == 0x1p-149f);
    assert(fit.cooksDistance(x[])[1] == 0x1p-149f);
    assert(fit.olsInfluence.cooksDistance[1] == 0x1p-149f);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    import std.meta: AliasSeq;
    // The observation at the extreme end of x absorbs almost all of
    // the RSS. Deleting it leaves five points with a small middle error.
    static foreach (T; AliasSeq!(float, double))
    {{
        T[6] x = [T(T.sizeof == 4 ? 1e4 : 1e11), 1, 2, 3, 4, 5];
        T[6] y = [0, 1, 2, T(3.001), 4, 5];
        const error = y[3] - 3;
        const expected = 4*error*error/15;
        // The deleted line has slope 1, intercept error/5 and Sxx = 10.
        const dx = x[0] - 3;
        const root = 1 / sqrt(1.2 + dx*dx/10);
        const t = -(x[0] + error/5) * root / sqrt(expected);
        const change = t * sqrt(1-root*root) / root;
        auto full = ols!(OlsStorage.comprehensive)(x[], y[]);
        auto fit = ols(x[], y[]);
        auto refit = ols(x[1 .. $], y[1 .. $]);
        const tolerance = T.sizeof == 4 ? 0.002 : 1e-10;
        assert(fabs(refit.residualVariance / expected - 1) < tolerance);
        foreach (report; [full.olsInfluence, fit.olsInfluence(x[], y[]), fit.olsInfluence(x[])])
        {
            assert(fabs(report.deletedResidualVariances[0] / expected - 1) < tolerance);
            assert(fabs(report.studentizedResiduals[0] / t - 1) < tolerance);
            assert(fabs(report.dffits[0] / change - 1) < tolerance);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    // Four independent directions in six observations need more
    // projection scratch than the two vectors used for reflectors.
    const double d = 0x1p-32;
    double[24] rows = [
        0, 0, 0, 1, 0, 0,
        1, d, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0,
        0, 0, 0, 0, 0, 1];
    double[6] y = [0, 1, 0.001, 0, 0, 0];
    auto x = rows[].sliced(4, 6);
    auto full = ols!(Intercept.exclude, OlsStorage.comprehensive)(x, y[]);
    auto standard = ols!(Intercept.exclude)(x, y[]);
    double[6] output;
    double[22] work;
    assert(full.deletedResidualVariancesWorkspaceSize == work.length);
    full.deletedResidualVariancesWithWorkspace(output[], work[]);
    assert(fabs(output[0] / 1e-6 - 1) < 1e-12);
    standard.deletedResidualVariancesWithWorkspace(x, output[], work[]);
    assert(fabs(output[0] / 1e-6 - 1) < 1e-12);
    assert(fabs(full.deletedResidualVariances[0] / 1e-6 - 1) < 1e-12);

    // h rounds to one, but the complementary term is larger than
    // the remaining noise and must survive the projection.
    y[2] = 0x1p-74;
    full = ols!(Intercept.exclude, OlsStorage.comprehensive)(x, y[]);
    standard = ols!(Intercept.exclude)(x, y[]);
    assert(full.deletedResidualVariances[0] == 0x1p-148);
    assert(standard.deletedResidualVariances(x, y[])[0] == 0x1p-148);
}
