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

Ordinary results use GC storage. The rc variants share ownership. Pass a
custom allocator immediately after the fit to a make variant and dispose
the result field once after its final use. Allocations must be aligned and
disjoint and disposal must not throw. Checked variants return a status or
RegressionResult. Exceptions from input evaluation or allocation propagate.

Workspace calls use flat output and scratch buffers, in that order. Only
scratch may change on failure. The used buffers must be disjoint from each
other, the fit and all inputs, including those hidden by computed iterators.
With ordinary arrays the native workspace calls allocate no memory.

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

private enum Diagnostic { leverage }

private struct Collector(Diagnostic what, T)
{
    T[] output;

    void put(F)(size_t i, T h, F root)
    {
        output[i] = h;
    }
}

private template API(Diagnostic what)
{
    import mir.stat.internal.linearAlgebra.types: isObservationSelection, observationColumns;
    import mir.ndslice.slice: toSlice;

    enum accepts(M, X) = isFit!M && (is(X == typeof(null))
        ? M.storage == OlsStorage.comprehensive : compatibleOls!(X, Scalar!M[]));

    size_t workspaceSize(M)(scope auto ref const M fit) if (isFit!M)
    {
        return checkedSize(fit).orThrow();
    }

    RegressionResult!size_t checkedSize(M)(scope auto ref const M fit) if (isFit!M)
    {
        alias Result = RegressionResult!size_t;
        if (!fit.coefficientCount) return Result(RegressionStatus.uninitialized);
        import std.algorithm.comparison: max;
        const scratch = M.storage == OlsStorage.comprehensive
            ? max(fit.observations, 2*fit.rank) : 2*fit.coefficientCount;
        if (fit.observations > size_t.max / Scalar!M.sizeof - scratch)
            return Result(RegressionStatus.invalidDimensions);
        return Result(RegressionStatus.success, fit.observations + scratch);
    }

    auto get(M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(M, X))
    {
        return checked(fit, x).orThrow();
    }

    auto checked(M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(M, X))
    {
        int unused;
        return allocate!(Allocation.gc)(fit, unused, x);
    }

    auto rc(M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(M, X))
    {
        return checkedRc(fit, x).orThrow();
    }

    auto checkedRc(M, X = typeof(null))(scope auto ref const M fit, scope auto ref X x = X.init)
        if (accepts!(M, X))
    {
        int unused;
        return allocate!(Allocation.rc)(fit, unused, x);
    }

    auto make(M, A, X = typeof(null))(scope auto ref const M fit, auto ref A allocator,
        scope auto ref X x = X.init) if (accepts!(M, X))
    {
        return checkedMake(fit, allocator, x).orThrow();
    }

    auto checkedMake(M, A, X = typeof(null))(scope auto ref const M fit, auto ref A allocator,
        scope auto ref X x = X.init) if (accepts!(M, X))
    {
        return allocate!(Allocation.custom)(fit, allocator, x);
    }

    private RegressionStatus shape(M, X)(scope ref const M fit, scope ref X input)
    {
        static if (!is(X == typeof(null)))
        {
            size_t n;
            auto status = fit.predictionShape(input, n);
            if (status != RegressionStatus.success) return status;
            if (n != fit.observations) return RegressionStatus.invalidDimensions;
        }
        return RegressionStatus.success;
    }

    private RegressionStatus check(M, X, T)(scope ref const M fit, scope ref X input,
        scope T[] output, scope T[] work)
    {
        auto data = fit.values.lightScope.field;
        auto order = fit.order.lightScope.field;
        static if (is(X == typeof(null))) return validateResult(data, order, output, work);
        else return validatePrediction(input, data, order, output, work);
    }

    private RegressionStatus compute(M, X, T)(scope ref const M fit, scope ref X input,
        scope T[] output, scope T[] work)
    {
        auto sink = Collector!(what, T)(output);
        static if (is(X == typeof(null))) work = work[0 .. fit.observations];
        return visitLeverage(fit, input, output, work, sink);
    }

    private auto allocate(Allocation policy, M, A, X)(scope ref const M model,
        ref A allocator, scope ref X x)
    {
        static if (policy == Allocation.custom) import std.experimental.allocator: dispose;
        alias T = Scalar!M;
        alias Result = RegressionResult!(AllocatedSlice!(policy, T, 1));
        scope auto fit = model;
        auto size = checkedSize(fit);
        if (size.status != RegressionStatus.success) return Result(size.status);
        static if (is(X == typeof(null))) alias input = x;
        else static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        auto status = shape(fit, input);
        if (status != RegressionStatus.success) return Result(status);
        const count = fit.observations;
        auto output = regressionBuffer!(policy, T)(allocator, count,
            RegressionStatus.insufficientStorage, status);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom) bool transferred;
        scope(exit) static if (policy == Allocation.custom)
            if (!transferred) allocator.dispose(output.field);
        auto work = regressionBuffer!(policy, T)(allocator, size.value - count,
            RegressionStatus.insufficientWorkspace, status);
        if (status != RegressionStatus.success) return Result(status);
        scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
        static if (policy == Allocation.custom)
        {
            status = check(fit, input, output.field, work.field);
            if (status != RegressionStatus.success) return Result(status);
        }
        status = compute(fit, input, output.lightScope.field, work.lightScope.field);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom) transferred = true;
        return Result(status, output);
    }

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

    RegressionStatus checkedWorkspace(M, T)(scope auto ref const M fit,
        scope T[] output, scope T[] work) if (accepts!(M, typeof(null)) && is(T == Scalar!M))
    {
        return checkedWorkspace(fit, null, output, work);
    }

    RegressionStatus checkedWorkspace(M, X, T)(scope auto ref const M model, scope auto ref X x,
        scope T[] output, scope T[] work) if (accepts!(M, X) && is(T == Scalar!M))
    {
        scope auto fit = model;
        auto size = checkedSize(fit);
        if (size.status != RegressionStatus.success) return size.status;
        static if (is(X == typeof(null))) alias input = x;
        else static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        auto status = shape(fit, input);
        if (status != RegressionStatus.success) return status;
        const count = fit.observations;
        if (output.length != count) return RegressionStatus.invalidStorage;
        if (work.length < size.value) return RegressionStatus.insufficientWorkspace;
        status = check(fit, input, output, work[0 .. size.value]);
        if (status != RegressionStatus.success) return status;
        auto stage = work[0 .. count];
        status = compute(fit, input, stage, work[count .. size.value]);
        if (status == RegressionStatus.success) output[] = stage[];
        return status;
    }
}

/// Training leverage in observation order. Supply the original design unless comprehensive.
alias leverage = API!(Diagnostic.leverage).get;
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
    assertThrown!Exception(cast(void) fit.tryMakeLeverage(stack, x[].sliced.map!fail));
    assert(!stack.live);
    x[1] = double.infinity;
    assert(fit.tryMakeLeverage(stack, x[]).status == S.nonfiniteInput);
    assert(!stack.live);
}
