/++
Design preparation and pivoted QR shared by ordinary least squares callers.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.ols;

import mir.stat.regression.errors: RegressionStatus;
import mir.stat.internal.linearAlgebra.types: Element, matrix, vector, asView;
import mir.stat.internal.linearAlgebra.types: isObservationSelection, ObservationColumns;
import mir.ndslice.slice: isSlice, sliced;
import std.math: fabs, frexp, isFinite, ldexp;

package(mir.stat.regression):

enum compatibleOls(X, Y) = vector!Y &&
    (((vector!X || (isSlice!X && matrix!X)) && is(Element!X == Element!Y)) ||
     (isObservationSelection!X && is(Element!(ObservationColumns!X) == Element!Y)));

// The input dimensions are always predictors by observations. A single
// predictor may also be supplied as a vector.
struct OlsDimensions
{
    size_t observations;
    size_t coefficients;
    size_t workspace;
}

RegressionStatus dimensions(bool intercept, T)(size_t p, size_t n,
    size_t responses, out OlsDimensions dims) @safe pure nothrow @nogc
{
    if (n != responses || p > size_t.max - intercept)
        return RegressionStatus.invalidDimensions;
    const k = p + intercept;
    if (!k) return RegressionStatus.invalidDimensions;
    if (n < k) return RegressionStatus.insufficientObservations;

    // k columns of n values, the response, k reflector weights, two
    // k-element transformations and 2k rank scratch reused for the solve.
    enum limit = size_t.max / T.sizeof;
    if (n > limit || k > size_t.max / size_t.sizeof ||
        k > (limit - n) / (n + 5))
        return RegressionStatus.invalidDimensions;
    dims = OlsDimensions(n, k, n + k * (n + 5));
    return RegressionStatus.success;
}

RegressionStatus validate(bool intercept, bool only = false, X, Y, T)(scope auto ref X predictors,
    scope auto ref Y response, real tolerance, out OlsDimensions dims, out T threshold)
{
    static if (vector!X)
        auto status = dimensions!(intercept, T)(only ? 0 : 1, predictors.length, response.length, dims);
    else
        auto status = dimensions!(intercept, T)(only ? 0 : predictors.length!0, predictors.length!1,
            response.length, dims);
    if (status != RegressionStatus.success) return status;
    if (tolerance == -1) tolerance = dims.coefficients * T.epsilon;
    if (!(tolerance >= 0 && tolerance < 1)) return RegressionStatus.invalidTolerance;
    threshold = cast(T) tolerance;
    if (threshold == 1 || (tolerance && !threshold)) return RegressionStatus.invalidTolerance;
    return RegressionStatus.success;
}

// Compare byte addresses only. All ranges are nonempty, validated slices.
// Use inclusive endpoints so an end address never has to point past storage.
private struct ByteRange
{
    size_t first;
    size_t last;

    bool overlaps()(ByteRange other) const @safe pure nothrow @nogc
    {
        return first <= other.last && other.first <= last;
    }
}

private ByteRange bytes(T)(scope T[] buffer) @safe pure nothrow @nogc
{
    return ByteRange(cast(size_t) &buffer[0], cast(size_t) &buffer[$ - 1] + T.sizeof - 1);
}

// A negative stride puts the lowest address at the last logical index.
// For disjoint spans the check takes constant time. Resolve any ambiguous
// overlap element by element so padding between rows is usable as storage.
private bool overlapsInput(A, size_t N)(scope ref A input, ByteRange[N] buffers)
{
    import std.traits: isPointer;
    auto view = input.lightScope;
    alias T = Element!A;
    static if (isPointer!(typeof(view._iterator)))
    {
        const start = cast(size_t) view._iterator;
        size_t lo = start, hi = start;
        static foreach (d; 0 .. A.N)
        {
            if (!view.length!d) return false;
            if (view._stride!d < 0)
                lo += view._stride!d * (view.length!d - 1) * T.sizeof;
            else
                hi += view._stride!d * (view.length!d - 1) * T.sizeof;
        }
        const span = ByteRange(lo, hi + T.sizeof - 1);
        foreach (buffer; buffers)
        {
            if (!span.overlaps(buffer)) continue;
            foreach (i; 0 .. view.length!0)
            {
                const row = start + i * view._stride!0 * T.sizeof;
                static if (A.N == 1)
                {
                    if (ByteRange(row, row + T.sizeof - 1).overlaps(buffer)) return true;
                }
                else foreach (j; 0 .. view.length!1)
                {
                    const p = row + j * view._stride!1 * T.sizeof;
                    if (ByteRange(p, p + T.sizeof - 1).overlaps(buffer)) return true;
                }
            }
        }
    }
    // Computed iterators can hide their inputs. Evaluating them here would
    // violate single evaluation and still wouldn't prove disjointness.
    return false;
}

// Empty outputs return before constructing any byte ranges.
RegressionStatus validateResult(T)(scope const(T)[] values,
    scope const(size_t)[] order, scope T[] output, scope T[] scratch = null)
{
    const data = bytes(values);
    const indices = bytes(order);
    auto result = bytes(output);
    if (result.overlaps(data) || result.overlaps(indices)) return RegressionStatus.invalidStorage;
    if (scratch.length)
    {
        auto work = bytes(scratch);
        if (work.overlaps(result) || work.overlaps(data) || work.overlaps(indices))
            return RegressionStatus.invalidStorage;
    }
    return RegressionStatus.success;
}

RegressionStatus validatePrediction(X, T)(scope ref X x, scope const(T)[] values,
    scope const(size_t)[] order, scope T[] output, scope T[] scratch = null)
{
    auto status = validateResult(values, order, output, scratch);
    if (status != RegressionStatus.success) return status;
    const overlap = scratch.length ? overlapsInput(x, [bytes(output), bytes(scratch)])
                                  : overlapsInput(x, [bytes(output)]);
    return overlap ? RegressionStatus.invalidStorage : RegressionStatus.success;
}

RegressionStatus validateStorage(X, Y, T)(scope ref X x, scope ref Y y,
    OlsDimensions dims, scope T[] output, scope T[] work, scope size_t[] order)
{
    return validateBuffers(x, y, output, work, order, dims.coefficients, dims.workspace, dims.coefficients);
}

RegressionStatus validateBuffers(X, Y, T)(scope ref X x, scope ref Y y,
    scope T[] output, scope T[] work, scope size_t[] order,
    size_t retained, size_t scratch, size_t indices)
{
    if (output.length != retained) return RegressionStatus.invalidStorage;
    if (work.length < scratch || order.length < indices)
        return RegressionStatus.insufficientWorkspace;
    ByteRange[3] buffers = [bytes(output), bytes(work[0 .. scratch]), bytes(order[0 .. indices])];
    if (buffers[0].overlaps(buffers[1]) || buffers[0].overlaps(buffers[2]) ||
        buffers[1].overlaps(buffers[2]) || overlapsInput(x, buffers) || overlapsInput(y, buffers))
        return RegressionStatus.invalidStorage;
    return RegressionStatus.success;
}

// Pack each input exactly once. When values share a large common offset,
// shift them by the endpoint nearest zero. Within a factor of two this
// subtraction is exact. Shifting is valid only for models with an intercept.
// A power-of-two divisor puts columns in comparable units for rank testing.
private RegressionStatus prepare(bool intercept, bool response, V, T)(scope V input, scope T[] dest,
    out T origin, out T unit, scope T[] original = null)
{
    import std.algorithm.comparison: min, max;
    T lo = T.infinity, hi = -T.infinity;
    static if (response) T smallest = T.infinity;
    foreach (i; 0 .. dest.length)
    {
        const value = input[i];
        if (!isFinite(value)) return RegressionStatus.nonfiniteInput;
        dest[i] = value;
        lo = min(lo, value);
        hi = max(hi, value);
        static if (response) if (value) smallest = min(smallest, fabs(value));
    }
    if (original.length) original[] = dest[];
    origin = 0;
    static if (intercept)
    {
        if (lo > 0 && hi / 2 <= lo) origin = lo;
        else if (hi < 0 && lo / 2 >= hi) origin = hi;
    }
    const magnitude = max(fabs(lo - origin), fabs(hi - origin));
    int exponent = magnitude ? exponentOf(magnitude) : 0;
    static if (response)
    {
        // A response can span thousands of binary exponents. Scaling the
        // maximum to unity must not discard a smaller observation. After
        // shifting, all nonzero differences are within a significand's range.
        if (!origin && smallest < T.min_normal &&
            exponent < T.max_exp - T.mant_dig - int(size_t.sizeof * 8) - 8)
        {
            // Bring subnormal observations into normal range before the
            // reflectors mix them. Leave room for a full vector reduction.
            exponent = min(exponent, exponentOf(smallest) - (T.min_exp - 1) - 4);
        }
        else if (exponent > 0 && !origin)
            exponent = min(exponent, max(0, exponentOf(smallest) - (T.min_exp - 1)));
    }
    unit = ldexp(T(1), exponent);
    // A tiny predictor entry can determine a different coefficient even
    // when it is negligible in its own column. Detect lost bits on entry
    // to the subnormal range before solving a different problem.
    if (unit > 1 && !origin)
    {
        foreach (ref value; dest)
        {
            const T scaled = value / unit;
            if (fabs(scaled) <= T.min_normal && scaled * unit != value)
                return RegressionStatus.numericalFailure;
            value = scaled;
        }
    }
    else if (unit != 1 || origin != 0)
        foreach (ref value; dest) value = (value - origin) / unit;
    return RegressionStatus.success;
}

// Preserve exact zero and avoid runtimes that truncate ldexp underflow.
// Let a final multiplication round the subnormal result instead.
T restoreScale(T)(T value, int shift) @safe pure nothrow @nogc
{
    if (!value) return value;
    const result = ldexp(value, shift);
    if (shift < 0 && fabs(result) <= T.min_normal)
        return ldexp(value, shift - (T.min_exp - 1)) * T.min_normal;
    return result;
}

private int exponentOf(T)(T unit)
{
    int e;
    frexp(unit, e);
    return e - 1;
}

// If a later observation nearly spans the only predictor direction,
// the first reflector nearly swaps two coordinates. Rounding its weight
// to one can erase the entire residual of the first observation. Remove
// the dominant fitted component before QR, leaving the residual unchanged.
private T removeDominantSlope(T)(scope const(T)[] x, scope T[] y)
{
    import std.math: sqrt;
    const limit = sqrt(T.epsilon);
    if (!x[0] || x[0]*x[0] > limit) return 0;
    size_t pivot;
    T rest = x[0]*x[0];
    foreach (i; 1 .. x.length)
    {
        // The power-of-two scaling puts the largest magnitude in [1, 2).
        if (!pivot && fabs(x[i]) >= 1) pivot = i;
        else if ((rest += x[i]*x[i]) > limit) return 0;
    }
    if (!pivot || !y[pivot]) return 0;
    const slope = y[pivot] / x[pivot];
    foreach (i; 0 .. y.length) y[i] -= x[i] * slope;
    return slope;
}

// The first column, when present, is fixed during pivoting. The QR solve
// restores predictor order before we undo the changes of units.
RegressionStatus solve(bool intercept, X, Y, T, Capture = typeof(null))(scope auto ref X predictors,
    scope auto ref Y response, OlsDimensions dims, T tolerance,
    scope T[] output, scope T[] work, scope size_t[] permutation,
    bool allowAliased = false, scope auto ref Capture fit = Capture.init)
{
    import mir.math.sum: Summator, Summation;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import mir.stat.internal.linearAlgebra.qr: qrStorage, tryQrDecomposeInPlace,
        qrRank, tryQrSolveInto;

    const n = dims.observations;
    const k = dims.coefficients;
    auto columns = work[0 .. n*k].sliced(k, n);
    auto rhs = work[n*k .. n*k + n];
    auto tail = work[n*k + n .. dims.workspace];
    auto tau = tail[0 .. k];
    auto origins = tail[k .. 2*k];
    auto units = tail[2*k .. 3*k];
    auto scratch = tail[3*k .. 5*k];
    auto x = predictors.asView;
    enum fitting = !is(Capture == typeof(null));
    static if (fitting)
    {
        // A comprehensive fit already owns a copy of the observations.
        // Other policies need a temporary copy only for computed inputs.
        scope T[] saved;
        static if (Capture.full)
            saved = fit.design(work, output, k-intercept);
        else if (fit.layout.snapshot)
            saved = work[fit.layout.snapshot .. fit.layout.work];
    }
    static if (intercept)
    {
        columns[0][] = 1;
        static if (fitting)
        {
            origins[0] = 0;
            units[0] = 1;
        }
    }
    foreach (j; size_t(intercept) .. k)
    {
        static if (vector!X) auto row = x;
        else auto row = x[j - intercept];
        static if (fitting)
            auto raw = saved.length ? saved[(j-intercept)*n .. (j-intercept+1)*n] : null;
        else enum raw = null;
        auto status = prepare!(intercept, false)(row, columns[j].field, origins[j], units[j], raw);
        if (status != RegressionStatus.success) return status;
    }
    T yOrigin, yUnit;
    static if (fitting && Capture.full)
        auto rawResponse = fit.original(work, output, k - intercept);
    else static if (fitting && Capture.retainVectors)
        auto rawResponse = n == k ? work[dims.workspace + n .. dims.workspace + 2*n] : null;
    else enum rawResponse = null;
    auto responseStatus = prepare!(intercept, true)(response.asView, rhs, yOrigin, yUnit, rawResponse);
    if (responseStatus != RegressionStatus.success) return responseStatus;

    static if (!intercept)
    {
        const first = k == 1 ? columns[0, 0] : T(0);
        const shift = k == 1 ? removeDominantSlope(columns[0].field, rhs) : T(0);
    }
    else enum first = T(0);

    auto factor = qrStorage(columns.universal.transposed, tau.sliced, permutation[0 .. k].sliced);
    if (tryQrDecomposeInPlace(factor, intercept)) return RegressionStatus.numericalFailure;
    const rank = qrRank(factor, tolerance, scratch);
    if (rank != k && !allowAliased) return RegressionStatus.rankDeficient;
    static if (fitting) if (rank && rank < k)
    {
        import mir.stat.regression.internal.dependencies: dependencies;
        auto residual = work[dims.workspace .. dims.workspace + n];
        auto equations = fit.equations(work, output);
        if (saved.length)
        {
            auto rows = saved.sliced(k-intercept, n);
            if (!dependencies!intercept(factor, rank, rows, origins, units, equations, residual, scratch))
                return RegressionStatus.numericalFailure;
        }
        else if (!dependencies!intercept(factor, rank, x, origins, units, equations, residual, scratch))
            return RegressionStatus.numericalFailure;
    }
    auto beta = scratch[0 .. k];
    static if (fitting) auto projected = work[dims.workspace .. dims.workspace + rank];
    else enum projected = null;
    if (rank == k)
    {
        if (!tryQrSolveInto(factor, rhs.sliced, beta.sliced, projected))
            return RegressionStatus.numericalFailure;
    }
    else
    {
        // Reuse the second half of the rank scratch for the reduced solution.
        auto leading = factor.leading(rank);
        auto active = scratch[k .. k + rank];
        if (!tryQrSolveInto(leading, rhs.sliced, active.sliced, projected))
            return RegressionStatus.numericalFailure;
        beta[] = 0;
        foreach (i, value; active) beta[permutation[i]] = value;
    }
    static if (!intercept) if (shift)
    {
        beta[0] += shift;
        static if (fitting) projected[0] = columns[0, 0] * beta[0];
    }
    static if (fitting) scratch[k .. $] = beta[];

    const yExponent = exponentOf(yUnit);
    static if (intercept)
    {
        static if (is(T == float)) alias F = double;
        else alias F = T;
        Summator!(F, Summation.kbn) constant;
        // Reconstruct the intercept in response units. An individual
        // origin times its restored slope can overflow before cancellation.
        constant.put(F(yOrigin) / yUnit);
        constant.put(beta[0]);
    }
    foreach (j; size_t(intercept) .. k)
    {
        // Avoid ldexp(0, largeExponent) on affected LDC runtimes.
        if (!beta[j]) continue;
        static if (intercept) constant.put(-(F(origins[j]) / units[j]) * beta[j]);
        const slope = restoreScale(beta[j], yExponent - exponentOf(units[j]));
        if (!isFinite(slope) || !slope) return RegressionStatus.numericalFailure;
        beta[j] = slope;
    }
    static if (intercept)
    {
        beta[0] = cast(T) restoreScale(constant.sum, yExponent);
        if (!isFinite(beta[0])) return RegressionStatus.numericalFailure;
    }
    static if (fitting)
    {
        if (!fit.finish!intercept(factor, work, output, rhs, origins, units, scratch[k .. $],
            yOrigin, yUnit, rank, first))
            return RegressionStatus.numericalFailure;
    }
    // Keep omitted terms zero during back-transformation and prediction.
    // Mark only the published estimates as unavailable.
    foreach (j; permutation[rank .. k]) beta[j] = T.nan;
    output[0 .. k] = beta[];
    return RegressionStatus.success;
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import std.math: fabs;
    alias S = RegressionStatus;
    OlsDimensions dims;
    assert(dimensions!(true, double)(size_t.max, 2, 2, dims) == S.invalidDimensions);
    assert(dimensions!(false, double)(2, size_t.max / 8, size_t.max / 8, dims) ==
        S.invalidDimensions);
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    double tolerance;
    assert(validate!true(x, y, -1, dims, tolerance) == S.success);
    assert(dims.observations == 3 && dims.coefficients == 2 && dims.workspace == 19);
    double[19] scratch;
    size_t[2] order;
    double[2] beta;
    assert(solve!true(x, y, dims, tolerance, beta[], scratch[], order[]) == S.success);
    assert(fabs(beta[0] - 3) < 1e-14 && fabs(beta[1] - 2) < 1e-14);
    x[] = 1;
    beta[] = 42;
    assert(solve!true(x, y, dims, tolerance, beta[], scratch[], order[]) == S.rankDeficient);
    assert(beta[0] == 42 && beta[1] == 42);
}
