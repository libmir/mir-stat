/++
Ordinary least squares coefficient estimation.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.coefficients;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.types: Element, isObservationSelection, observationColumns;
import mir.stat.internal.linearAlgebra.allocation: Allocation;
import mir.stat.regression.errors: RegressionStatus, RegressionResult;
import mir.stat.regression.internal.formula: OlsSpec;
import mir.stat.regression.internal.ols: compatibleOls, OlsDimensions, validate, solve;

/// How estimation handles dependent columns after pivoted QR.
enum RankPolicy
{
    /// Estimate the independent subset and report excluded entries as NaN.
    allowAliased,
    /// Fail with RegressionStatus.rankDeficient unless every column is independent.
    requireFull
}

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
        to omit it. Alternatively supply a compile-time formula. `"~ ."`
        and `"~ . + 1"` include a constant, `"~ . - 1"` and `"~ . + 0"`
        omit it, and `"~ 1"` fits only a constant. The dot denotes all
        supplied predictors. Spaces are optional. The response is always
        supplied separately. No other formula terms are supported.
    rankPolicy = Require full rank by default. With `RankPolicy.allowAliased`,
        report NaN for columns excluded by the pivoted solve. The policy
        can also replace the first template argument for a default intercept.
    x = Real matrix with predictors in rows and observations in columns.
        A vector supplies a single predictor. A zero-row matrix fits a
        constant alone. A rectangular `byDim` or `alongDim` selection
        supplies one observation per selected vector, in selection order.
        For observations in rows, use `x.byDim!0` or `x.alongDim!1`.
        Orientation is never inferred from the dimensions.
    y = Response vector with one entry per observation. Both inputs must
        have the same element type, `float`, `double` or `real`.
    tolerance = Relative rank tolerance, at least zero and below one.
        The default (-1) uses the number of coefficients times machine
        epsilon. Zero tests for exact zeros on the computed diagonal.
        A positive tolerance must remain positive and below one in the
        input precision.

The design must have at least as many observations as coefficients.
With a constant, tightly clustered values of the same sign are shifted
to reduce loss of precision. Predictors are scaled by
powers of two before pivoting. Rank is estimated on this transformed design
using the reciprocal condition of leading triangular blocks.

Returns: A GC-owned contiguous vector in original units, with the optional
    intercept first and slopes in input row order.
Throws: `RegressionException` for invalid input, deficient rank or numerical
    failure, including destructive underflow during predictor scaling or
    reflector storage or scaled substitution, or a nonzero slope that
    rounds to zero in its original units.
    Exceptions from computed inputs propagate.
+/
auto ordinaryLeastSquaresCoefficients(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y))
{
    return tryOrdinaryLeastSquaresCoefficients!(intercept, rankPolicy)(x, y, tolerance).orThrow();
}

/// Short name for ordinaryLeastSquaresCoefficients.
alias olsCoefficients = ordinaryLeastSquaresCoefficients;

/++
Checked counterpart to `ordinaryLeastSquaresCoefficients`. On failure
`status` describes the error and `value` is an empty slice. Exceptions
from input evaluation and allocation failures propagate.
+/
auto tryOrdinaryLeastSquaresCoefficients(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y))
{
    int unused;
    return estimate!(Allocation.gc, intercept, rankPolicy)(unused, x, y, tolerance);
}

/// Short name for tryOrdinaryLeastSquaresCoefficients.
alias tryOlsCoefficients = tryOrdinaryLeastSquaresCoefficients;

/++
Estimate coefficients using reference-counted result and scratch storage.
Inputs and rank handling match `ordinaryLeastSquaresCoefficients`. Copies
of the returned slice share the coefficients. Keep an owning copy alive
while using any borrowed views.
+/
auto rcOrdinaryLeastSquaresCoefficients(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y))
{
    return tryRcOrdinaryLeastSquaresCoefficients!(intercept, rankPolicy)(x, y, tolerance).orThrow();
}

/// Short name for rcOrdinaryLeastSquaresCoefficients.
alias rcOlsCoefficients = rcOrdinaryLeastSquaresCoefficients;

/// Checked reference-counted estimation. On failure the result slice is empty.
auto tryRcOrdinaryLeastSquaresCoefficients(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y))
{
    int unused;
    return estimate!(Allocation.rc, intercept, rankPolicy)(unused, x, y, tolerance);
}

/// Short name for tryRcOrdinaryLeastSquaresCoefficients.
alias tryRcOlsCoefficients = tryRcOrdinaryLeastSquaresCoefficients;

/++
Estimate coefficients using the supplied allocator for the result and scratch.
Inputs and rank handling match `ordinaryLeastSquaresCoefficients`.
Release the returned slice's entire `field` once with the same allocator
after the last use of all copies. Keep the allocator and its backing storage
alive until then.
+/
auto makeOrdinaryLeastSquaresCoefficients(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, A, X, Y)(
    auto ref A allocator, scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y))
{
    return tryMakeOrdinaryLeastSquaresCoefficients!(intercept, rankPolicy)(allocator, x, y, tolerance).orThrow();
}

/// Short name for makeOrdinaryLeastSquaresCoefficients.
alias makeOlsCoefficients = makeOrdinaryLeastSquaresCoefficients;

/++
Checked custom allocation. A successful result transfers ownership of
`value.field` to the caller. Failure returns an empty slice. Allocator and
input exceptions propagate. Scratch is released in reverse allocation
order on every return and on exception. The allocator must support
nonthrowing disposal and supply disjoint blocks of exactly the requested
size. Short result and scratch allocations report `insufficientStorage`
and `insufficientWorkspace` respectively. Oversized or misaligned blocks
report `invalidStorage`. The conversion of raw storage to a typed slice
requires system code.
+/
auto tryMakeOrdinaryLeastSquaresCoefficients(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, A, X, Y)(
    auto ref A allocator, scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y))
{
    return estimate!(Allocation.custom, intercept, rankPolicy)(allocator, x, y, tolerance);
}

/// Short name for tryMakeOrdinaryLeastSquaresCoefficients.
alias tryMakeOlsCoefficients = tryMakeOrdinaryLeastSquaresCoefficients;

// dimensions has already checked all byte counts. As in qrBuffer, validate
// the entire raw block before converting it, leaving safety inference intact.
package auto regressionBuffer(Allocation policy, T, A)(ref A allocator,
    size_t count, RegressionStatus tooShort, ref RegressionStatus status)
{
    static if (policy != Allocation.custom)
    {
        import mir.stat.internal.linearAlgebra.allocation: allocate;
        return allocate!(policy, T)(allocator, [count]);
    }
    else
    {
        import mir.ndslice.slice: sliced;
        const bytes = count * T.sizeof;
        auto block = allocator.allocate(bytes);
        if (block.length != bytes || block.ptr is null || cast(size_t) block.ptr % T.alignof)
        {
            if (block.length && block.ptr !is null) allocator.deallocate(block);
            status = block.length < bytes ? tooShort : RegressionStatus.invalidStorage;
            return T[].init.sliced;
        }
        return (cast(T[]) block).sliced;
    }
}

private auto estimate(Allocation policy, alias intercept, RankPolicy rankPolicy, A, X, Y)(
    ref A allocator, scope ref X x, scope ref Y y, real tolerance)
{
    import mir.stat.internal.linearAlgebra.allocation: AllocatedSlice;
    import mir.ndslice.slice: toSlice;
    static if (policy == Allocation.custom)
        import std.experimental.allocator: dispose;

    alias T = Element!Y;
    alias Result = RegressionResult!(AllocatedSlice!(policy, T, 1));
    alias Spec = OlsSpec!(intercept, rankPolicy);
    enum constant = Spec.constant;
    OlsDimensions dims;
    T threshold;
    // Keep both descriptors (and any slice owners) stable across lazy
    // input evaluation. Validate the views that the solver actually reads.
    static if (isObservationSelection!X) auto predictors = observationColumns(x);
    else auto predictors = x.toSlice;
    auto response = y.toSlice;
    auto status = validate!(constant, Spec.only)(predictors, response, tolerance, dims, threshold);
    if (status != RegressionStatus.success) return Result(status);

    // Keep the result below both temporary allocations on a stack allocator.
    auto beta = regressionBuffer!(policy, T)(allocator, dims.coefficients,
        RegressionStatus.insufficientStorage, status);
    if (status != RegressionStatus.success) return Result(status);
    static if (policy == Allocation.custom) bool transferred;
    scope(exit) static if (policy == Allocation.custom)
        if (!transferred) allocator.dispose(beta.field);
    auto work = regressionBuffer!(policy, T)(allocator, dims.workspace,
        RegressionStatus.insufficientWorkspace, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
    auto order = regressionBuffer!(policy, size_t)(allocator, dims.coefficients,
        RegressionStatus.insufficientWorkspace, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (policy == Allocation.custom) allocator.dispose(order.field);
    static if (policy == Allocation.custom)
    {
        import mir.stat.regression.internal.ols: validateStorage;
        status = validateStorage(predictors, response, dims, beta.field, work.field, order.field);
        if (status != RegressionStatus.success) return Result(status);
    }
    status = solve!constant(predictors, response, dims, threshold,
        beta.lightScope.field, work.lightScope.field, order.lightScope.field,
        Spec.allowAliased);
    if (status != RegressionStatus.success) return Result(status);
    static if (policy == Allocation.custom) transferred = true;
    return Result(status, beta);
}

/// Keep the intercept and exclude a redundant constant predictor.
version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: fabs, isNaN;
    double[3] x = [2, 2, 2], y = [1, 2, 3];
    auto beta = olsCoefficients!(RankPolicy.allowAliased)(x[], y[]);
    assert(fabs(beta[0] - 2) < 1e-14 && isNaN(beta[1]));
    static assert(!__traits(compiles, olsCoefficients!(cast(RankPolicy) 99)(x[], y[])));
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs, isNaN;
    enum allow = RankPolicy.allowAliased;
    double[10] data = [1, 2, 3, 4, 5, 3, 6, 9, 12, 15];
    double[5] y = [2, 5, 5, 8, 9];
    double[olsCoefficientsWorkspaceSize!(double, "~ .", allow)(2, 5)] work;
    double[3] beta;
    size_t[3] order;
    auto x = data[].sliced(2, 5);
    auto status = tryOlsCoefficientsWithWorkspace!("~ .", allow)(x, y[], beta[], work[], order[]);
    assert(status == RegressionStatus.success && isNaN(beta[1]));
    assert(fabs(beta[0] - 0.7) < 1e-13 && fabs(beta[2] - 1.7 / 3) < 1e-14);
    // The reduced Q' y overflows before back substitution. Leave
    // the caller's coefficients untouched even when aliases are allowed.
    double[6] duplicate = [1, 1, 0, 1, 1, 0];
    double[3] huge = [double.max, double.max, double.min_normal];
    beta[] = 42;
    status = tryOlsCoefficientsWithWorkspace!(Intercept.exclude, allow)(
        duplicate[].sliced(2, 3), huge[], beta[0 .. 2], work[], order[]);
    assert(status == RegressionStatus.numericalFailure && beta[0] == 42 && beta[1] == 42);
    data[] = 0;
    status = tryOlsCoefficientsWithWorkspace!(Intercept.exclude, allow)(
        x, y[], beta[0 .. 2], work[], order[]);
    assert(status == RegressionStatus.success && isNaN(beta[0]) && isNaN(beta[1]));
}

/// Release a custom allocation after reading the coefficients.
version(mir_stat_test_regression)
@system nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    const double[3] x = [1, 2, 3], y = [2, 4, 6];
    auto result = tryMakeOlsCoefficients!(Intercept.exclude)(Mallocator.instance, x[], y[]);
    assert(result.status == RegressionStatus.success);
    scope(exit) Mallocator.instance.dispose(result.value.field);
    assert(fabs(result.value[0] - 2) < 1e-14);
}

/// The owning slice keeps the coefficients alive after the result goes out of scope.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    auto estimateLine()
    {
        double[3] x = [0, 1, 2], y = [1, 3, 5];
        auto result = tryRcOlsCoefficients(x[], y[]);
        assert(result.status == RegressionStatus.success);
        return result.value;
    }
    auto beta = estimateLine();
    assert(fabs(beta[0] - 1) < 1e-14 && fabs(beta[1] - 2) < 1e-14);
}

// Copying the entire checked result must retain its coefficient storage.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import std.math: fabs;
    double[3] x = [0, 1, 2], y = [1, 3, 5];
    auto original = tryRcOlsCoefficients(x[], y[]);
    assert(original.status == RegressionStatus.success);
    auto copy = original;
    original = typeof(original).init;
    assert(copy.status == RegressionStatus.success && copy.value.length == 2);
    assert(fabs(copy.value[0] - 1) < 1e-14 && fabs(copy.value[1] - 2) < 1e-14);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import mir.stat.regression.errors: RegressionException;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    alias S = RegressionStatus;

    // Require exactly the same block, length and release order as a stack.
    static struct Stack
    {
        void[][3] blocks;
        size_t live, calls;
        size_t failAt = size_t.max;
        Exception error;
        void[] allocate(size_t bytes)
        {
            if (calls++ == failAt) throw error;
            auto block = Mallocator.instance.allocate(bytes);
            blocks[live++] = block;
            return block;
        }
        bool deallocate(void[] block) nothrow
        {
            assert(live && blocks[live - 1] is block);
            --live;
            return Mallocator.instance.deallocate(block);
        }
    }

    double[3] x = [0, 1, 2], y = [1, 3, 5];
    Stack stack;
    auto invalid = tryMakeOlsCoefficients(stack, x[], y[0 .. 2]);
    assert(invalid.status == S.invalidDimensions && !stack.calls);
    auto beta = makeOlsCoefficients(stack, x[], y[]);
    assert(stack.calls == 3 && stack.live == 1);
    assert(fabs(beta[0] - 1) < 1e-14 && fabs(beta[1] - 2) < 1e-14);
    stack.dispose(beta.field);
    assert(!stack.live);

    auto error = new Exception("test allocator or input");
    stack.error = error;
    foreach (i; 0 .. 3)
    {
        stack.failAt = stack.calls + i;
        try
        {
            cast(void) tryMakeOlsCoefficients(stack, x[], y[]);
            assert(0);
        }
        catch (Exception e) assert(e is error && !stack.live);
    }
    stack.failAt = size_t.max;
    double fail(double) { throw error; }
    try
    {
        cast(void) makeOlsCoefficients(stack, x[], y[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is error && !stack.live);

    auto rc = rcOlsCoefficients(x[], y[]);
    x[] = 1;
    y[] = 0;
    assert(fabs(rc[0] - 1) < 1e-14 && fabs(rc[1] - 2) < 1e-14);
    auto failed = tryRcOlsCoefficients(x[], y[]);
    assert(failed.status == S.rankDeficient && !failed.value.length);
    auto result = tryMakeOlsCoefficients(stack, x[], y[]);
    assert(result.status == S.rankDeficient && !result.value.length && !stack.live);
    try
    {
        cast(void) makeOlsCoefficients(stack, x[], y[]);
        assert(0);
    }
    catch (RegressionException e) assert(e.status == S.rankDeficient && !stack.live);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.stat.regression.errors: RegressionException;
    alias S = RegressionStatus;
    enum Failure { empty, shortBlock, oversized, misaligned }
    static struct Arena
    {
        double[32][3] slots;
        size_t live, failAt;
        Failure failure;
        void[] allocate(size_t bytes) scope return @safe nothrow @nogc
        {
            void[] block = slots[live][];
            if (live == failAt)
            {
                final switch (failure)
                {
                    case Failure.empty: return null;
                    case Failure.shortBlock: --bytes; break;
                    case Failure.oversized: ++bytes; break;
                    case Failure.misaligned: block = block[1 .. $]; break;
                }
            }
            ++live;
            return block[0 .. bytes];
        }
        bool deallocate(scope void[] block) scope @safe nothrow @nogc
        {
            assert(live);
            --live;
            void[] expected = slots[live][];
            if (live == failAt && failure == Failure.misaligned) expected = expected[1 .. $];
            assert(block.ptr == expected.ptr);
            return true;
        }
    }
    static assert(!__traits(compiles, () @safe {
        Arena local;
        double[3] x, y;
        return tryMakeOlsCoefficients(local, x[], y[]);
    }));

    double[3] x = [0, 1, 2], y = [1, 3, 5];
    foreach (i; 0 .. 3)
    foreach (failure; [Failure.empty, Failure.shortBlock, Failure.oversized, Failure.misaligned])
    {
        Arena arena;
        arena.failAt = i;
        arena.failure = failure;
        const expected = failure == Failure.empty || failure == Failure.shortBlock
            ? (i ? S.insufficientWorkspace : S.insufficientStorage) : S.invalidStorage;
        auto result = tryMakeOlsCoefficients(arena, x[], y[]);
        assert(result.status == expected && !result.value.length && !arena.live);
        try
        {
            cast(void) makeOlsCoefficients(arena, x[], y[]);
            assert(0);
        }
        catch (RegressionException e) assert(e.status == expected && !arena.live);
    }
}

/++
Number of floating-point elements required by `olsCoefficientsWithWorkspace`.
Pass the predictor count before adding any intercept, then the observation
count. The separate permutation buffer needs one `size_t` per coefficient.
Throws: `RegressionException` for invalid or unrepresentable dimensions.
+/
size_t ordinaryLeastSquaresCoefficientsWorkspaceSize(T, alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull)(
    size_t predictors, size_t observations)
    if (OlsSpec!(intercept, rankPolicy).valid && (is(T == float) || is(T == double) || is(T == real)))
{
    return tryOrdinaryLeastSquaresCoefficientsWorkspaceSize!(T, intercept, rankPolicy)(
        predictors, observations).orThrow();
}

/// Short name for ordinaryLeastSquaresCoefficientsWorkspaceSize.
alias olsCoefficientsWorkspaceSize = ordinaryLeastSquaresCoefficientsWorkspaceSize;

/// Checked sizing query. The returned size is zero on failure.
RegressionResult!size_t tryOrdinaryLeastSquaresCoefficientsWorkspaceSize(T,
    alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull)(size_t predictors, size_t observations)
    @safe pure nothrow @nogc
    if (OlsSpec!(intercept, rankPolicy).valid && (is(T == float) || is(T == double) || is(T == real)))
{
    import mir.stat.regression.internal.ols: dimensions;
    OlsDimensions dims;
    auto status = dimensions!(OlsSpec!(intercept, rankPolicy).constant, T)(
        OlsSpec!(intercept, rankPolicy).only ? 0 : predictors, observations, observations, dims);
    return RegressionResult!size_t(status, dims.workspace);
}

/// Short name for tryOrdinaryLeastSquaresCoefficientsWorkspaceSize.
alias tryOlsCoefficientsWorkspaceSize = tryOrdinaryLeastSquaresCoefficientsWorkspaceSize;

/++
Estimate coefficients in caller storage. The input layout, rank tolerance,
and coefficient order match `ordinaryLeastSquaresCoefficients`.

Params:
    intercept = Whether to include a constant term.
    rankPolicy = As for `ordinaryLeastSquaresCoefficients`.
    x = Predictor matrix or single predictor vector.
    y = Response vector.
    output = Writable array with exactly one element per coefficient.
    work = Writable array with at least `olsCoefficientsWorkspaceSize` elements.
    order = Writable permutation scratch with at least one entry per coefficient.
    tolerance = Relative rank tolerance.

Only the required prefixes of the scratch arrays are used. These prefixes
and the output must be disjoint from each other and both inputs. Overlap is
checked for pointer-backed inputs, including strided views. Callers must
ensure disjointness for storage hidden by computed iterators.

Output is written only on success. After validation the scratch contents
are unspecified, including on failure. No storage is retained.
Throws: `RegressionException` for regression errors. Input exceptions propagate.
+/
void ordinaryLeastSquaresCoefficientsWithWorkspace(alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, X, Y, T)(
    scope auto ref X x, scope auto ref Y y, scope T[] output,
    scope T[] work, scope size_t[] order, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y) && is(T == Element!Y))
{
    tryOrdinaryLeastSquaresCoefficientsWithWorkspace!(intercept, rankPolicy)(
        x, y, output, work, order, tolerance).orThrow();
}

/// Short name for ordinaryLeastSquaresCoefficientsWithWorkspace.
alias olsCoefficientsWithWorkspace = ordinaryLeastSquaresCoefficientsWithWorkspace;

/++
Checked caller-storage operation. Returns a `RegressionStatus` directly.
The native D implementation allocates no memory for ordinary array inputs.
External BLAS libraries may allocate internally. User-defined input
conversions and iterators may allocate or throw.
+/
RegressionStatus tryOrdinaryLeastSquaresCoefficientsWithWorkspace(
    alias intercept = Intercept.include,
    RankPolicy rankPolicy = RankPolicy.requireFull, X, Y, T)(
    scope auto ref X x, scope auto ref Y y, scope T[] output,
    scope T[] work, scope size_t[] order, real tolerance = -1)
    if (OlsSpec!(intercept, rankPolicy).valid && compatibleOls!(X, Y) && is(T == Element!Y))
{
    import mir.ndslice.slice: toSlice;
    import mir.stat.regression.internal.ols: validateStorage;
    alias Spec = OlsSpec!(intercept, rankPolicy);
    enum constant = Spec.constant;
    static if (isObservationSelection!X) auto predictors = observationColumns(x);
    else auto predictors = x.toSlice;
    auto response = y.toSlice;
    OlsDimensions dims;
    T threshold;
    auto status = validate!(constant, Spec.only)(predictors, response, tolerance, dims, threshold);
    if (status != RegressionStatus.success) return status;
    status = validateStorage(predictors, response, dims, output, work, order);
    if (status != RegressionStatus.success) return status;
    return solve!constant(predictors, response, dims, threshold, output, work, order,
        Spec.allowAliased);
}

/// Short name for tryOrdinaryLeastSquaresCoefficientsWithWorkspace.
alias tryOlsCoefficientsWithWorkspace = tryOrdinaryLeastSquaresCoefficientsWithWorkspace;

/// Select observations in rows without copying or transposing the input.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim, alongDim;
    import std.math: fabs;
    const double[8] data = [0, 0, 1, 0, 0, 1, 1, 1];
    const double[4] y = [2, 5, 1, 4];
    auto rows = data[].sliced(4, 2);
    auto beta = olsCoefficients(rows.byDim!0, y[]);
    assert(beta == olsCoefficients(rows.alongDim!1, y[]));
    assert(fabs(beta[0] - 2) < 1e-14 && fabs(beta[1] - 3) < 1e-14);
    assert(fabs(beta[2] + 1) < 1e-14);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim, alongDim, universal;
    import mir.ndslice.dynamic: reversed;
    alias S = RegressionStatus;
    double[8] data = [0, 1, 0, 1, 0, 0, 1, 1];
    const double[4] y = [2, 5, 1, 4];
    auto x = data[].sliced(2, 4);
    const observations = x.byDim!1;
    auto expected = tryRcOlsCoefficients(observations, y[]);
    assert(expected.status == S.success);
    double[3] beta;
    double[olsCoefficientsWorkspaceSize!double(2, 4)] work;
    size_t[3] order;
    auto status = tryOlsCoefficientsWithWorkspace(x.alongDim!0,
        y[], beta[], work[], order[]);
    assert(status == S.success && expected.value == beta[]);
    status = tryOlsCoefficientsWithWorkspace(observations, y[], data[1 .. 4], work[], order[]);
    assert(status == S.invalidStorage);
    auto rev = tryRcOlsCoefficients(x.byDim!1.universal.reversed, y[].sliced.universal.reversed);
    assert(rev.status == S.success);
    import std.math: fabs;
    foreach (i; 0 .. 3) assert(fabs(rev.value[i] - beta[i]) < 1e-14);
    assert(tryRcOlsCoefficients(x.byDim!0, y[]).status == S.invalidDimensions);
    static assert(!__traits(compiles, olsCoefficients(observations, [1f, 2f, 3f, 4f])));
}

/// Reuse stack storage across responses to the same predictor.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    const double[3] x = [-1, 0, 1];
    double[3] y = [2, 1, 6];
    double[2] beta;
    double[olsCoefficientsWorkspaceSize!double(1, 3)] work;
    size_t[2] order;
    auto status = tryOlsCoefficientsWithWorkspace(x[], y[], beta[], work[], order[]);
    assert(status == RegressionStatus.success);
    assert(fabs(beta[0] - 3) < 1e-14 && fabs(beta[1] - 2) < 1e-14);
    y[] = 4;
    status = tryOlsCoefficientsWithWorkspace(x[], y[], beta[], work[], order[]);
    assert(status == RegressionStatus.success);
    assert(beta[0] == 4 && beta[1] == 0);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: reversed, transposed;
    import mir.ndslice.topology: universal, map;
    import std.math: fabs;
    import std.meta: AliasSeq;
    alias S = RegressionStatus;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        enum omit = Intercept.exclude;
        enum need = olsCoefficientsWorkspaceSize!(T, omit)(2, 3);
        T[6] data = [1, 0, 0, 1, 1, 1];
        const T[3] y = [2, 3, 5];
        T[2] beta;
        T[need + 1] work;
        size_t[3] order;
        work[need] = 123;
        order[2] = 42;
        auto x = data[].sliced(3, 2).universal.transposed.reversed!1;
        auto response = y[].sliced.universal.reversed;
        auto status = tryOlsCoefficientsWithWorkspace!omit(x, response, beta[], work[], order[]);
        assert(status == S.success && work[need] == 123 && order[2] == 42);
        assert(fabs(beta[0] - 2) < 32 * T.epsilon && fabs(beta[1] - 3) < 32 * T.epsilon);
        status = tryOlsCoefficientsWithWorkspace!omit(x.map!"a * 2", response,
            beta[], work[], order[]);
        assert(status == S.success);
        assert(fabs(beta[0] - 1) < 32 * T.epsilon && fabs(beta[1] - 1.5) < 32 * T.epsilon);
        static assert(!__traits(compiles, tryOlsCoefficientsWithWorkspace!omit(
            x, response, y[0 .. 2], work[], order[])));
    }}
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: reversed;
    import mir.ndslice.topology: universal;
    import std.math: fabs;
    alias S = RegressionStatus;
    alias run = tryOlsCoefficientsWithWorkspace;
    enum need = olsCoefficientsWorkspaceSize!double(1, 3);
    assert(tryOlsCoefficientsWorkspaceSize!double(2, 2).status == S.insufficientObservations);
    auto overflow = tryOlsCoefficientsWorkspaceSize!double(size_t.max, 3);
    assert(overflow.status == S.invalidDimensions && overflow.value == 0);

    double[3] x = [0, 1, 2], y = [1, 3, 5];
    double[need + 2] storage;
    storage[] = 42;
    size_t[2] order = [8, 9];
    auto work = storage[0 .. need];
    auto beta = storage[need .. $];
    assert(run(x[], y[], beta[0 .. 1], work, order[]) == S.invalidStorage);
    assert(run(x[], y[], storage[], work, order[]) == S.invalidStorage);
    assert(run(x[], y[], beta, work[1 .. $], order[]) == S.insufficientWorkspace);
    assert(run(x[], y[], beta, work, order[0 .. 1]) == S.insufficientWorkspace);
    assert(run(x[], y[], beta, work, order[], 1) == S.invalidTolerance);
    assert(run(x[], y[], storage[need - 1 .. need + 1], work, order[]) == S.invalidStorage);
    assert(run(x[], y[], y[1 .. $], work, order[]) == S.invalidStorage);
    assert(run(x[].sliced.universal.reversed, y[], x[0 .. 2], work, order[]) == S.invalidStorage);
    assert(run(storage[need - 1 .. $], y[], beta, work, order[]) == S.invalidStorage);
    assert(run(x[], storage[0 .. 3], beta, work, order[]) == S.invalidStorage);
    // The permutation uses a different element type. Check overlap in bytes.
    union Shared
    {
        double[need] values;
        size_t[2] indices;
    }
    Shared sharedBuffer;
    assert(run(x[], y[], beta, sharedBuffer.values[], sharedBuffer.indices[]) == S.invalidStorage);
    assert(run(x[], y[], sharedBuffer.values[0 .. 2], work, sharedBuffer.indices[]) ==
        S.invalidStorage);
    assert(run(x[], sharedBuffer.values[0 .. 3], beta, work, sharedBuffer.indices[]) ==
        S.invalidStorage);
    foreach (v; storage) assert(v == 42);
    assert(order[0] == 8 && order[1] == 9);
    assert(x[0] == 0 && x[1] == 1 && x[2] == 2 && y[0] == 1 && y[1] == 3 && y[2] == 5);

    x[] = 1;
    assert(run(x[], y[], beta, work, order[]) == S.rankDeficient);
    x[1] = double.infinity;
    assert(run(x[], y[], beta, work, order[]) == S.nonfiniteInput);
    assert(beta[0] == 42 && beta[1] == 42);

    // Both the transformed response and the slope exceed double.max.
    double[3] half = [0.5, 0.5, 0], huge = [double.max, double.max, double.min_normal];
    assert(run!(Intercept.exclude)(half[], huge[], beta[0 .. 1], work, order[]) ==
        S.numericalFailure);
    assert(beta[0] == 42);

    const empty = x[0 .. 0].sliced(0, 3);
    assert(run(empty, y[], beta[0 .. 1], work, order[]) == S.success);
    assert(fabs(beta[0] - 3) < 1e-14 && beta[1] == 42);

    // Padding is inside the matrix address span, but outside its elements.
    double[8] padded = [1, 0, 99, 99, 0, 1, 99, 99];
    auto design = padded[].sliced(2, 4)[0 .. 2, 0 .. 2].universal.reversed!0;
    double[olsCoefficientsWorkspaceSize!(double, Intercept.exclude)(2, 2)] scratch;
    assert(run!(Intercept.exclude)(design, y[0 .. 2], padded[3 .. 5], scratch[], order[]) ==
        S.invalidStorage);
    assert(run!(Intercept.exclude)(design, y[0 .. 2], padded[2 .. 4], scratch[], order[]) ==
        S.success);
    assert(fabs(padded[2] - 3) < 1e-14 && fabs(padded[3] - 1) < 1e-14);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression.errors: RegressionException;
    import std.math: fabs;
    alias S = RegressionStatus;
    double[3] x = [-1, 0, 1], y = [1, 2, 3];
    double[2] beta;
    double[olsCoefficientsWorkspaceSize!double(1, 3)] work;
    size_t[2] order;
    try
    {
        cast(void) olsCoefficientsWorkspaceSize!double(3, y.length);
        assert(0);
    }
    catch (RegressionException e) assert(e.status == S.insufficientObservations);
    olsCoefficientsWithWorkspace(x[], y[], beta[], work[], order[]);
    assert(fabs(beta[0] - 2) < 1e-14 && fabs(beta[1] - 1) < 1e-14);
    foreach (overlap; [false, true])
    {
        try
        {
            olsCoefficientsWithWorkspace(x[], y[], overlap ? x[0 .. 2] : beta[],
                work[], order[0 .. overlap + 1]);
            assert(0);
        }
        catch (RegressionException e)
            assert(e.status == (overlap ? S.invalidStorage : S.insufficientWorkspace));
    }

    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    auto failure = new Exception("response evaluation");
    double fail(double) { throw failure; }
    beta[] = 42;
    try
    {
        cast(void) tryOlsCoefficientsWithWorkspace(x[], y[].sliced.map!fail, beta[], work[], order[]);
        assert(0);
    }
    catch (Exception e) assert(e is failure);
    assert(beta[0] == 42 && beta[1] == 42);
}

/// The formula selects the intercept at compile time.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    const double[3] x = [1, 2, 3], y = [2, 4, 6];
    auto slope = tryRcOlsCoefficients!"~ . - 1"(x[], y[]);
    assert(slope.status == RegressionStatus.success);
    assert(fabs(slope.value[0] - 2) < 1e-14);
    assert(slope.value == tryRcOlsCoefficients!(Intercept.exclude)(x[], y[]).value);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: fabs;
    double[3] x = [1, 2, 3], y = [2, 4, 6];
    assert(olsCoefficients!"~ ."(x[], y[]) == olsCoefficients(x[], y[]));
    assert(olsCoefficients!"~ . + 1"(x[], y[]) == olsCoefficients!"~1+."(x[], y[]));
    assert(olsCoefficients!"~ . + 0"(x[], y[]) == olsCoefficients!"~0+."(x[], y[]));
    double[olsCoefficientsWorkspaceSize!(double, "~ 1")(1, 3)] work;
    double[1] beta;
    size_t[1] order;
    x[] = double.nan;
    olsCoefficientsWithWorkspace!"~ 1"(x[], y[], beta[], work[], order[]);
    assert(fabs(beta[0] - 4) < 1e-14);
    assert(tryOlsCoefficients!"~1"(x[], y[1 .. $]).status == RegressionStatus.invalidDimensions);
    static assert(!__traits(compiles, olsCoefficients!"~ . - age"(x[], y[])));
    static assert(!__traits(compiles, olsCoefficients!"~0"(x[], y[])));
    static assert(!__traits(compiles, olsCoefficients!true(x[], y[])));
}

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
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    import std.meta: AliasSeq;
    alias S = RegressionStatus;
    enum omit = Intercept.exclude;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[olsCoefficientsWorkspaceSize!(T, omit)(2, 2)] work;
        size_t[2] order;

        // Lift the response before dividing tiny by the scaled diagonal
        // 1.5. Without headroom, rounding back to tiny would report 1/2
        // instead of 1/3, so the unscaled solve must still fail.
        const T tiny = T.min_normal * T.epsilon;
        T[4] diagonal = [3 * tiny, 0, 0, 1];
        T[2] response = [tiny, 1], slopes = [42, 42];
        assert(tryOlsCoefficientsWithWorkspace!omit(diagonal[].sliced(2, 2),
            response[], slopes[], work[], order[]) == S.success);
        assert(slopes[0] == T(1) / 3 && slopes[1] == 1);
        response[1] = ldexp(T(1), T.max_exp - 4);
        slopes[] = 42;
        assert(tryOlsCoefficientsWithWorkspace!omit(diagonal[].sliced(2, 2),
            response[], slopes[], work[], order[]) == S.numericalFailure);
        assert(slopes[0] == 42 && slopes[1] == 42);
        response[1] = 1;
        diagonal[0] = 2 * tiny;
        assert(tryOlsCoefficientsWithWorkspace!omit(diagonal[].sliced(2, 2),
            response[], slopes[], work[], order[]) == S.success);
        assert(slopes[0] == T(0.5) && slopes[1] == 1);

        // Rounding up to min_normal can lose a bit during reflector
        // storage (leading 1) or predictor scaling (leading 2).
        foreach (leading; [1, 2])
        {
            T[4] x = [leading, 2 * T.min_normal - tiny, 0, tiny];
            T[2] y = [leading, 2 * T.min_normal];
            slopes[] = 42;
            assert(tryOlsCoefficientsWithWorkspace!omit(x[].sliced(2, 2),
                y[], slopes[], work[], order[]) == S.numericalFailure);
            assert(slopes[0] == 42 && slopes[1] == 42);
            x[1] = 2 * T.min_normal;
            assert(tryOlsCoefficientsWithWorkspace!omit(x[].sliced(2, 2),
                y[], slopes[], work[], order[]) == S.success);
            assert(slopes[0] == 1 && slopes[1] == 0);
        }

        // All entries survive predictor scaling. The first reflector must
        // store half of k times the smallest subnormal. Both slopes are 1.
        const T v = ldexp(T(1), T.max_exp - 4);
        const T u = ldexp(T(1), T.max_exp - 4 + T.min_exp - T.mant_dig);
        foreach (k; 1 .. 5)
        {
            T[4] data = [v, k * u, 0, u];
            T[2] y = [v, (k + 1) * u], beta = [42, 42];
            auto status = tryOlsCoefficientsWithWorkspace!omit(
                data[].sliced(2, 2), y[], beta[], work[], order[]);
            if (k % 2)
            {
                assert(status == S.numericalFailure);
                assert(beta[0] == 42 && beta[1] == 42);
            }
            else
            {
                assert(status == S.success);
                assert(beta[0] == 1 && beta[1] == 1);
            }
        }

        // An intercept-only model with a large response scale and zero mean.
        T[4] centered = [0, v, -v, 0];
        assert(tryOlsCoefficientsWithWorkspace(centered[0 .. 0].sliced(0, 4),
            centered[], slopes[0 .. 1], work[], order[]) == S.success);
        assert(slopes[0] == 0);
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
