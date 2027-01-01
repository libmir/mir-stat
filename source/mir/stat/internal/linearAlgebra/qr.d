/++
Compact real QR factorization. For an m by n matrix use an m by n
writable matrix and min(m,n) scalar weights. R occupies the upper
trapezoid. The strict lower triangle and the weights describe Q.
Provide a zero-based permutation buffer to enable column pivoting.
Then A_original[:, permutation] = Q R. Without the buffer, A_original = Q R.
A transposed n by m row-major backing makes each logical column contiguous.

Caller buffers must be mutually disjoint, with nonoverlapping writable
elements. Into also requires disjoint input. The caller keeps borrowed
buffers alive and must finish using a factor before reusing its storage.
Shape preconditions use assertions. Numerical failures can leave partial
output. Computed input exceptions propagate.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.internal.linearAlgebra.qr;

version(mir_stat_test) version = mir_stat_test_qr;
version(mir_stat_test_linearAlgebra) version = mir_stat_test_qr;
version(mir_stat_test_blas) version = mir_stat_test_qr;

import mir.stat.internal.linearAlgebra.types: Element, matrix, vector;
import mir.stat.internal.linearAlgebra.householder: householderInPlace, applyHouseholder;
import mir.ndslice.slice: isSlice;
import mir.ndslice.topology: universal;
import mir.ndslice.dynamic: transposed;
import std.algorithm.comparison: min;
import std.math: isFinite;

/// Storage for a compact factor. Only valid for use after successful
/// decomposition. Read-only accessors retain an RC owner when present.
package(mir.stat) struct QrFactor(A, W, P)
{
    private A data;
    private W weights;
    private P order;

    static if (!is(P == typeof(null)))
    {
        /// Original column index at each factor position.
        @property auto permutation() const { return order.lightConst; }
    }

    /// Logical m by n matrix containing both R and the reflector tails.
    @property auto storage() const { return data.lightConst; }
    /// One scalar per reflector, including zero for identity operations.
    @property auto tau() const { return weights.lightConst; }
    /++
    View the first count factor columns and their reflectors without copying.
    A solve on this view returns count entries in pivot order. For a pivoted
    factor, scatter them using the parent permutation after the solve.
    +/
    auto leading(size_t count) const return scope
    {
        assert(count <= weights.length);
        auto a = data.lightConst[0 .. data.length!0, 0 .. count];
        auto w = weights.lightConst[0 .. count];
        return QrFactor!(typeof(a), typeof(w), typeof(null))(a, w);
    }

    /// Leading square triangular block. The full R can have extra columns.
    @property auto upper() const
    {
        import mir.stat.internal.linearAlgebra.views: triangularView;
        const k = weights.length;
        return triangularView(data.lightConst[0 .. k, 0 .. k]);
    }
}

/// Borrow an existing compact factor for orthogonal updates. Its columns
/// are already in pivot order. The view never reorders a solve result.
package(mir.stat) auto qrView(A, W)(return scope A a, return scope W tau)
    if (matrix!A && isSlice!A && vector!W && isSlice!W && is(Element!A == Element!W))
{
    assert(tau.length == min(a.length!0, a.length!1));
    auto data = a.lightConst;
    auto weights = tau.lightConst;
    return QrFactor!(typeof(data), typeof(weights), typeof(null))(data, weights);
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    // First reflector interchanges the first two axes with a sign change.
    const double[6] a = [3, 2, 1, 4, 0, 1];
    const double[2] w = [1, 1];
    auto factor = qrView(a[].sliced(3, 2), w[].sliced);
    static assert(!__traits(compiles, tryQrDecomposeInPlace(factor)));
    auto first = factor.leading(1);
    double[3] x = [1, 0, 0];
    assert(tryQrApplyInPlace!false(first, x[].sliced));
    assert(x[] == [0, -1, 0]);
    assert(tryQrApplyInPlace!true(factor, x[].sliced));
    assert(x[] == [1, 0, 0]);
    auto empty = factor.leading(0);
    assert(tryQrApplyInPlace!true(empty, x[].sliced));
    assert(x[] == [1, 0, 0]);
}

/// Group the writable buffers without copying their elements.
package(mir.stat) auto qrStorage(A, W, P = typeof(null))(return scope A a, return scope W tau,
    return scope P permutation = P.init)
    if (matrix!A && isSlice!A && vector!W && isSlice!W &&
        is(Element!A == Element!W) &&
        (is(P == typeof(null)) || (isSlice!P && P.N == 1 &&
            is(Element!P == size_t) && __traits(compiles, (permutation[0] = size_t(0))))) &&
        __traits(compiles, (a[0, 0] = Element!A(0))) &&
        __traits(compiles, (tau[0] = Element!W(0))))
{
    assert(tau.length == min(a.length!0, a.length!1));
    static if (!is(P == typeof(null))) assert(permutation.length == a.length!1);
    return QrFactor!(A, W, P)(a, tau, permutation);
}

/++
Factor writable storage without allocating. Return zero on success
(including deficient rank), or the one-based failed step. A nonfinite
input reports its one-based original column capped at min(m,n), before
any pivoting. With a permutation buffer,
keep the first fixedLeading columns in place and pivot the remainder.
+/
package(mir.stat) size_t tryQrDecomposeInPlace(A, W, P)(
    scope QrFactor!(A, W, P) factor, size_t fixedLeading = 0)
{
    auto columns = factor.data.lightScope.universal.transposed;
    auto tau = factor.weights.lightScope;
    if (!tau.length)
    {
        initializeOrder(factor.order, factor.data.length!1, fixedLeading);
        return 0;
    }
    // Identity reflectors can leave upper entries entirely untouched.
    foreach (j; 0 .. columns.length)
        foreach (value; columns[j])
            if (!isFinite(value)) return min(j + 1, tau.length);
    return factorColumns(columns, tau, factor.order, fixedLeading);
}

private void initializeOrder(P)(scope P order, size_t n, size_t fixedLeading)
{
    assert(fixedLeading <= n);
    static if (!is(P == typeof(null)))
        foreach (j; 0 .. n) order[j] = j;
}

// Recompute trailing norms rather than downdating nearly equal squares.
// Ties keep the first remaining column in the current order.
private size_t pivotColumn(C)(scope C columns, size_t j)
{
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
    alias T = Element!C;
    static if (is(T == float)) alias F = double;
    else alias F = T;
    ScaledSquares!(F, true) largest;
    size_t selected = j;
    foreach (k; j .. columns.length)
    {
        ScaledSquares!(F, true) squares;
        foreach (value; columns[k][j .. $]) squares.put(value);
        if (squares.largerThan(largest))
        {
            largest = squares;
            selected = k;
        }
    }
    return selected;
}

private size_t factorColumns(C, W, P)(scope C columns, scope W tau, scope P order,
    size_t fixedLeading)
{
    initializeOrder(order, columns.length, fixedLeading);
    foreach (j; 0 .. tau.length)
    {
        static if (!is(P == typeof(null)))
        // A wide matrix can still have several candidates at the last reflector.
        if (j >= fixedLeading && j + 1 < columns.length)
        {
            import std.algorithm.mutation: swap;
            const selected = pivotColumn(columns, j);
            if (selected != j)
            {
                // Include already reduced rows so R follows the permutation.
                foreach (i; 0 .. columns.length!1)
                    swap(columns[j, i], columns[selected, i]);
                swap(order[j], order[selected]);
            }
        }
        auto v = columns[j][j .. $];
        tau[j] = householderInPlace(v);
        if (!isFinite(tau[j])) return j + 1;
        foreach (k; j + 1 .. columns.length)
            if (!applyHouseholder(v, tau[j], columns[k][j .. $])) return j + 1;
    }
    return 0;
}

/// Preserve the input and prepare the supplied factor. Each input entry
/// is read once, including for computed and general-stride ndslices.
package(mir.stat) size_t tryQrDecomposeInto(X, A, W, P)(scope auto ref X x,
    scope QrFactor!(A, W, P) factor, size_t fixedLeading = 0)
    if (matrix!X && isSlice!X && is(Element!X == Element!A))
{
    assert(x.shape == factor.data.shape);
    auto tau = factor.weights.lightScope;
    if (!tau.length)
    {
        initializeOrder(factor.order, factor.data.length!1, fixedLeading);
        return 0;
    }
    auto columns = factor.data.lightScope.universal.transposed;
    foreach (j; 0 .. x.length!1)
        foreach (i; 0 .. x.length!0)
        {
            const value = x[i, j];
            if (!isFinite(value)) return min(j + 1, tau.length);
            columns[j, i] = value;
        }
    return factorColumns(columns, tau, factor.order, fixedLeading);
}

/// Factor the supplied matrix in place, throwing on numerical failure.
package(mir.stat) void qrDecomposeInPlace(A, W, P)(
    scope QrFactor!(A, W, P) factor, size_t fixedLeading = 0)
{
    import mir.exception: enforce;
    enforce!"QR decomposition failed"(tryQrDecomposeInPlace(factor, fixedLeading) == 0);
}

/// Copy into separate storage and throw on numerical failure.
package(mir.stat) void qrDecomposeInto(X, A, W, P)(scope auto ref X x,
    scope QrFactor!(A, W, P) factor, size_t fixedLeading = 0)
    if (__traits(compiles, tryQrDecomposeInto(x, factor)))
{
    import mir.exception: enforce;
    enforce!"QR decomposition failed"(tryQrDecomposeInto(x, factor, fixedLeading) == 0);
}

/// A tall matrix stored by columns, with the first reflector [1, 0, 1/2].
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;
    import mir.ndslice.dynamic: transposed;
    import std.math: fabs;
    const double[6] values = [3, 0, 0, 2, 4, 5];
    double[6] data;
    double[2] tau;
    auto factor = qrStorage(data[].sliced(2, 3).universal.transposed, tau[].sliced);
    auto a = values[].sliced(3, 2);
    assert(tryQrDecomposeInto(a, factor) == 0);
    assert(factor.storage[2, 0] == 0.5);
    assert(fabs(factor.tau[0] - 1.6) < 1e-15);
    auto r = factor.upper;
    assert(r[0, 0] == -5 && r[0, 1] == -4 && r[1, 0] == 0);
    assert(fabs(r[1, 1] + 3.605551275463989) < 1e-14);
    assert(a[0, 0] == 3 && a[2, 1] == 5);
    static assert(!__traits(compiles, qrStorage(a, tau[].sliced)));
    static assert(!__traits(compiles, qrStorage(data[].sliced(3, 2), factor.tau)));
    static assert(!__traits(compiles, (factor.storage[0, 0] = 1)));
    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape() @safe
        {
            double[4] local;
            double[2] weights;
            return qrStorage(local[].sliced(2, 2), weights[].sliced);
        }
    }));
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[6] data = [3, 0, 1, 4, 0, 2];
        T[6] buffer;
        T[2] tau;
        auto factor = qrStorage(buffer[].sliced(2, 3), tau[].sliced);
        assert(tryQrDecomposeInto(data[].sliced(2, 3).map!"a * 2", factor) == 0);
        assert(buffer[0] == -10 && buffer[4] == 0);
        data[4] = T.nan;
        assert(tryQrDecomposeInto(data[].sliced(2, 3), factor) != 0);
        data[] = 0;
        data[2] = T.infinity;
        assert(tryQrDecomposeInto(data[].sliced(2, 3), factor) != 0);
        auto empty = data[0 .. 0].sliced(0, 3);
        assert(tryQrDecomposeInPlace(qrStorage(empty, tau[0 .. 0].sliced)) == 0);
        assert(tryQrDecomposeInPlace(qrStorage(empty.universal.transposed, tau[0 .. 0].sliced)) == 0);
    }}
}

/++
Overwrite a vector or each column of a matrix with Q times that vector,
or Q transpose times it when transpose is true. RHS storage must have m
rows and be disjoint from the factor. Supply finite entries. Identity
reflectors skip their inputs, so success does not certify finiteness.
No scratch or explicit Q is needed. Return false on an unrepresentable
update, leaving partial output.
+/
package(mir.stat) bool tryQrApplyInPlace(bool transpose, A, W, P, B)(
    scope ref const QrFactor!(A, W, P) factor, scope auto ref B rhs)
    if (is(Element!A == Element!B) &&
        ((vector!B && __traits(compiles, (rhs[0] = Element!B(0)))) ||
         (matrix!B && __traits(compiles, (rhs[0, 0] = Element!B(0))))))
{
    import mir.stat.internal.linearAlgebra.types: asView;
    assert(rhs.length == factor.data.length!0);
    auto columns = factor.data.lightScope.universal.transposed;
    auto tau = factor.weights.lightScope;
    static if (matrix!B) auto targets = rhs.asView.universal.transposed;
    else auto x = rhs.asView;
    // Q = H0 H1 ... Hk-1. Applying Q transpose starts with H0.
    foreach (step; 0 .. tau.length)
    {
        const j = transpose ? step : tau.length - 1 - step;
        auto v = columns[j][j .. $];
        static if (matrix!B)
        {
            foreach (k; 0 .. targets.length)
                if (!applyHouseholder(v, tau[j], targets[k][j .. $])) return false;
        }
        else if (!applyHouseholder(v, tau[j], x[j .. $])) return false;
    }
    return true;
}

/// Throw on an unrepresentable orthogonal update.
package(mir.stat) void qrApplyInPlace(bool transpose, A, W, P, B)(
    scope ref const QrFactor!(A, W, P) factor, scope auto ref B rhs)
    if (__traits(compiles, tryQrApplyInPlace!transpose(factor, rhs)))
{
    import mir.exception: enforce;
    enforce!"QR transformation failed"(tryQrApplyInPlace!transpose(factor, rhs));
}

/// Apply Q transpose to the original columns to recover [R; 0].
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[12] original = [2, -3, 1, 4, 0, 6, 5, 7, 8, -1, 2, -3];
        auto data = original;
        T[3] tau;
        auto factor = qrStorage(data[].sliced(4, 3), tau[].sliced);
        assert(tryQrDecomposeInPlace(factor) == 0);
        auto saved = data;
        auto b = original;
        auto rhs = b[].sliced(4, 3);
        assert(tryQrApplyInPlace!true(factor, rhs));
        foreach (i; 0 .. 4)
            foreach (j; 0 .. 3)
                assert(fabs(rhs[i, j] - (i <= j ? data[3*i + j] : T(0))) < 80 * T.epsilon);
        assert(tryQrApplyInPlace!false(factor, rhs));
        foreach (i; 0 .. b.length)
            assert(fabs(b[i] - original[i]) < 160 * T.epsilon);
        T[4] vector = [1, -2, 3, 4];
        auto y = vector;
        assert(tryQrApplyInPlace!false(factor, y[]));
        assert(tryQrApplyInPlace!true(factor, y[]));
        foreach (i; 0 .. y.length) assert(fabs(y[i] - vector[i]) < 80 * T.epsilon);
        assert(data == saved);
        const readOnly = rhs;
        static assert(!__traits(compiles, tryQrApplyInPlace!true(factor, readOnly)));
    }}
}

/// Preserve the first column and recover the original order from a pivoted factor.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;
    import mir.ndslice.dynamic: transposed;
    import std.math: fabs;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T[12] a = [1, 1, 1, 1, 0, 1, 0, 1, 2, 6, -4, 8];
        auto input = a[].sliced(3, 4).universal.transposed;
        T[12] storage;
        T[3] tau;
        size_t[3] order;
        auto factor = qrStorage(storage[].sliced(4, 3), tau[].sliced, order[].sliced);
        assert(tryQrDecomposeInto(input, factor) == 0);
        assert(order[0] == 2);
        assert(tryQrDecomposeInto(input, factor, 1) == 0);
        assert(order[0] == 0 && order[1] == 2 && order[2] == 1);
        T[12] reconstructed;
        auto b = reconstructed[].sliced(4, 3);
        foreach (j; 0 .. 3)
            foreach (i; 0 .. 4)
                b[i, j] = i <= j ? factor.storage[i, j] : T(0);
        assert(tryQrApplyInPlace!false(factor, b));
        foreach (j; 0 .. 3)
            foreach (i; 0 .. 4)
                assert(fabs(b[i, j] - input[i, factor.permutation[j]]) < 64 * T.epsilon);
        assert(tryQrDecomposeInto(input, factor, 3) == 0);
        assert(order[0] == 0 && order[1] == 1 && order[2] == 2);

        storage[] = 0;
        storage[0] = T.min_normal;
        storage[1] = storage[2] = T.min_normal * 2;
        assert(tryQrDecomposeInPlace(factor) == 0);
        assert(order[0] == 1 && order[1] == 0 && order[2] == 2);
        storage[] = 0;
        storage[0] = storage[1] = storage[4] = T.min_normal * T.epsilon;
        assert(tryQrDecomposeInPlace(factor) == 0);
        assert(order[0] == 1);
        auto empty = qrStorage(storage[0 .. 0].sliced(0, 3), tau[0 .. 0].sliced, order[].sliced);
        assert(tryQrDecomposeInPlace(empty) == 0);
        assert(order[0] == 0 && order[1] == 1 && order[2] == 2);
    }}
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[2] tau;
    size_t[3] order;

    // After a fixed leading column, the sole remaining column still needs a reflector.
    double[6] tall = [1, 2, 0, 3, 0, 4];
    auto a = qrStorage(tall[].sliced(3, 2), tau[].sliced, order[0 .. 2].sliced);
    assert(tryQrDecomposeInPlace(a, 1) == 0);
    assert(order[0] == 0 && order[1] == 1);
    assert(tall[3] == -5 && tau[1] != 0);

    // With two candidates in the last row, pivot and swap the entire columns.
    double[6] wide = [1, 2, 4, 0, 3, -5];
    auto b = qrStorage(wide[].sliced(2, 3), tau[].sliced, order[].sliced);
    assert(tryQrDecomposeInPlace(b, 1) == 0);
    assert(order[0] == 0 && order[1] == 2 && order[2] == 1);
    assert(wide == [1, 4, 2, 0, -5, 3]);
}

// Extend an approximate right singular vector of the previous R transpose.
// Restricted to [old direction, new coordinate], the enlarged operator is
// [sigma, 0; dot, diagonal]. A plane rotation gives the new direction.
private T extendEstimate(bool largest, T, R)(scope R r, size_t j, T scale,
    T sigma, scope T[] direction)
{
    import mir.math.sum: Summation, Summator;
    import std.math: fabs, hypot, sqrt;
    import std.algorithm.comparison: max;

    Summator!(T, Summation.kbn) sum;
    foreach (i; 0 .. j)
        sum.put(direction[i] * (r[i, j] / scale));
    const dot = sum.sum;
    const diagonal = r[j, j] / scale;
    const unit = max(sigma, fabs(dot), fabs(diagonal));
    if (unit == 0) return 0;
    const s = sigma / unit;
    const d = diagonal / unit;
    const a = dot / unit;
    const high = (hypot(s + d, a) + hypot(s - d, a)) / 2;

    // Use the larger component as the denominator to avoid cancellation.
    const delta = (s - d) * (s + d) + a * a;
    const off = 2 * a * d;
    const divisor = fabs(delta) + hypot(delta, off);
    const tangent = divisor == 0 ? T(0) : off / divisor;
    const cosine = 1 / sqrt(1 + tangent * tangent);
    const sine = tangent * cosine;
    const first = delta >= 0 ? cosine : sine;
    const last = delta >= 0 ? sine : cosine;
    foreach (i; 0 .. j)
        direction[i] *= largest ? first : -last;
    direction[j] = largest ? last : first;

    static if (largest) return unit * high;
    // The product of the singular values is the absolute determinant.
    else return min(sigma, fabs(diagonal)) * (max(s, fabs(d)) / high);
}

/// Number of floating-point scratch elements for a rank estimate.
package(mir.stat) size_t qrRankWorkspaceLength(size_t rows, size_t columns)
    @safe pure nothrow @nogc
{
    const k = min(rows, columns);
    return k > size_t.max / 2 ? size_t.max : 2 * k;
}

/++
Estimate the largest leading triangular block whose estimated reciprocal
condition number exceeds tolerance. Intended for pivoted factors. An
unpivoted or fixed deficient prefix can hide later independent columns.
This is an incremental estimate, not a singular value decomposition.
Pass a nonnegative relative tolerance below one and disjoint scratch of at least
qrRankWorkspaceLength(m,n) elements. Zero tests only the stored diagonal.
+/
package(mir.stat) size_t qrRank(A, W, P, T)(scope ref const QrFactor!(A, W, P) factor,
    T tolerance, scope T[] work)
    if (is(T == Element!A))
{
    import std.math: fabs;
    import std.algorithm.comparison: max;
    auto r = factor.data.lightScope;
    const k = factor.weights.length;
    assert(tolerance >= 0 && tolerance < 1);
    assert(work.length >= qrRankWorkspaceLength(r.length!0, r.length!1));
    if (!k || !r[0, 0]) return 0;
    auto low = work[0 .. k];
    auto high = work[k .. k * 2];
    low[0] = high[0] = 1;
    T smallest = 1, largest = 1, scale = fabs(r[0, 0]);
    foreach (j; 1 .. k)
    {
        if (!r[j, j]) return j;
        if (tolerance == 0) continue;
        const previous = scale;
        foreach (i; 0 .. j + 1) scale = max(scale, fabs(r[i, j]));
        const ratio = previous / scale;
        smallest = extendEstimate!false(r, j, scale, smallest * ratio, low);
        largest = extendEstimate!true(r, j, scale, largest * ratio, high);
        if (!(smallest / largest > tolerance)) return j;
    }
    return k;
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[4] data, work;
        T[2] tau;
        size_t[2] order;
        auto factor = qrStorage(data[].sliced(2, 2), tau[].sliced, order[].sliced);
        foreach (scale; [T(1), T.min_normal * 16, T.max / 4])
        {
            // [1, 1; 0, 1] has reciprocal condition (3 - sqrt(5))/2.
            data[0] = data[1] = data[3] = scale;
            data[2] = 0;
            assert(tryQrDecomposeInPlace(factor, 1) == 0);
            assert(qrRank(factor, T(0.38), work[]) == 2);
            assert(qrRank(factor, T(0.39), work[]) == 1);
            data[3] = scale * T.epsilon;
            assert(tryQrDecomposeInPlace(factor) == 0);
            assert(qrRank(factor, T(8 * T.epsilon), work[]) == 1);
            assert(qrRank(factor, T(0), work[]) == 2);
            data[0] = data[1] = scale;
            data[2] = data[3] = 0;
            assert(tryQrDecomposeInPlace(factor) == 0);
            assert(qrRank(factor, T(0), work[]) == 1);
        }
        data[] = 0;
        data[0] = 1;
        data[3] = T(0.5);
        assert(tryQrDecomposeInPlace(factor) == 0);
        assert(qrRank(factor, T(0.5), work[]) == 1);
        assert(qrRank(factor, T(0.5) - T.epsilon, work[]) == 2);
        data[] = 0;
        assert(tryQrDecomposeInPlace(factor) == 0);
        assert(qrRank(factor, T(0), work[]) == 0);
    }}
    assert(qrRankWorkspaceLength(3, 2) == 4);
    assert(qrRankWorkspaceLength(size_t.max, size_t.max) == size_t.max);
}

/// A dependent combination survives until the third pivot. Keep the
/// independent columns even after scaling the whole design.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    const double[12] input = [1, 0, 1, 0, 1, 2, 1, 1, 3, 1, -1, -1];
    double[12] data;
    double[3] tau;
    double[6] work;
    size_t[3] order;
    auto f = qrStorage(data[].sliced(4, 3), tau[].sliced, order[].sliced);
    foreach (scale; [1e-290, 1.0, 1e290])
    {
        foreach (i; 0 .. data.length) data[i] = input[i] * scale;
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(order[0] == 2);
        assert(qrRank(f, 1e-12, work[]) == 2);
    }
}

private int binaryExponent(T)(T value)
{
    import std.math: frexp;
    int e;
    frexp(value, e);
    return e;
}

// Track small products along substitution paths and bound the sum of
// absolute solution entries across the rows already solved. For multiple
// RHS columns use the largest magnitude in each row.
package(mir.stat) bool needsScaledSolve(R, X)(scope R r, scope X x)
{
    import std.algorithm.comparison: min, max;
    import std.math: fabs;
    alias T = Element!R;
    int low = int.max;
    T total = 0;
    foreach_reverse (i; 0 .. r.length)
    {
        // BLAS may form 1 / diagonal even when the entire RHS row is zero.
        const diagonal = fabs(r[i, i]);
        if (diagonal < T.min_normal) return true;
        T smallest = T.infinity, largest = 0;
        void include(T value)
        {
            if (value)
            {
                smallest = min(smallest, fabs(value));
                largest = max(largest, fabs(value));
            }
        }
        static if (X.N == 1) include(x[i]);
        else foreach (j; 0 .. x.length!1) include(x[i, j]);
        const right = largest;
        int rowLow = right ? binaryExponent(smallest) - 1 : int.max;
        int rowHigh = right ? binaryExponent(right) : int.min;
        largest = 0;
        if (total)
        {
            smallest = T.infinity;
            foreach (j; i + 1 .. r.length) include(r[i, j]);
            if (largest)
            {
                rowLow = min(rowLow, low + binaryExponent(smallest) - 1);
                // Every partial dot product is bounded by largest * total.
                // Reserve another bit when adding a nonzero RHS.
                const dotHigh = binaryExponent(total) + binaryExponent(largest);
                rowHigh = right ? max(rowHigh, dotHigh) + 1 : dotHigh;
            }
        }
        if (rowHigh == int.min) continue;
        const e = binaryExponent(diagonal);
        low = min(low, rowLow - e);
        if (min(low, rowLow) < T.min_exp || max(rowHigh - e + 1, rowHigh) >= T.max_exp - 1 ||
            rowHigh - rowLow >= T.max_exp)
            return true;
        // Check exponents before evaluating the bound itself. Leave room
        // to add the next quotient without overflowing the running total.
        total += (right + largest * total) / diagonal;
        if (total > T.max / 2) return true;
    }
    return false;
}

// With extreme entries even a well-conditioned system can lose a term
// to underflow or overflow before division. Normalize each substitution
// equation, including products with the already solved entries, by a
// common power of two. No change to the shared factor is required.
package(mir.stat) bool scaledBackSubstitution(R, X)(scope R r, scope X x)
{
    import std.math: fabs, frexp, ldexp;
    import std.algorithm.comparison: max;
    import mir.math.sum: Summation, Summator;
    alias T = Element!R;
    foreach_reverse (i; 0 .. x.length)
    {
        int scale = x[i] ? binaryExponent(x[i]) : int.min;
        foreach (j; i + 1 .. x.length)
            if (r[i, j] && x[j])
                scale = max(scale, binaryExponent(r[i, j]) + binaryExponent(x[j]));
        if (scale == int.min) continue;
        int ceiling = int.max;
        T value = 0;
        for (;;)
        {
            // Keep small terms for a second pass if larger ones cancel.
            // Each pass has enough exponent room for normalized products.
            const floor = scale + T.min_exp + 2;
            int next = int.min;
            Summator!(T, Summation.kbn) sum;
            sum.put(value);
            void add(T mantissa, int exponent)
            {
                if (!mantissa || exponent >= ceiling) return;
                if (exponent < floor) next = max(next, exponent);
                else sum.put(ldexp(mantissa, exponent - scale));
            }
            int b;
            const right = frexp(x[i], b);
            add(right, b);
            foreach (j; i + 1 .. x.length)
            {
                int a, c;
                const product = frexp(r[i, j], a) * frexp(x[j], c);
                add(-product, a + c);
            }
            value = sum.sum;
            if (next == int.min) break;
            ceiling = floor;
            if (value)
            {
                // Rescale the uncancelled part as well. A term just below
                // the cutoff can still affect a small nonzero remainder.
                const remaining = scale + binaryExponent(value);
                if (remaining - next > T.mant_dig + cast(int) size_t.sizeof * 8 + 1) break;
                next = max(next, remaining);
                value = ldexp(value, scale - next);
            }
            scale = next;
        }
        int diagonal;
        const mantissa = frexp(r[i, i], diagonal);
        const T quotient = value / mantissa;
        const shift = scale - diagonal;
        // Some LDC runtimes return nonzero for ldexp(0, largeExponent).
        if (!quotient)
        {
            x[i] = quotient;
            continue;
        }
        const T solution = ldexp(quotient, shift);
        // A later row or the caller may magnify a tiny quotient. Check
        // for lost bits before using it in another substitution.
        if (!solution || !isFinite(solution) ||
            (fabs(solution) <= T.min_normal && ldexp(solution, -shift) != quotient))
            return false;
        x[i] = solution;
    }
    return true;
}

/++
Solve for one or more right-hand sides using a previously validated
full-column-rank factor (m >= n). Determine numerical rank separately
with qrRank. Supply a writable m-row RHS and a separate n-row output
with the same number of columns. Vectors represent one RHS. Both must
be disjoint from the factor. No additional scratch is needed.

On success the first n RHS rows hold the solution in factor order and
the remaining rows hold the orthogonal residual coordinates. Output is
in original column order. A zero diagonal, nonfinite result or destructive
underflow when rescaling a quotient returns false without writing output.
RHS may be partially overwritten. For a vector RHS, optional disjoint
scratch of length n receives the first n entries of Q' RHS before
substitution. Like RHS, this scratch is unspecified on failure.
+/
package(mir.stat) bool tryQrSolveInto(A, W, P, B, X, Z = typeof(null))(
    scope ref const QrFactor!(A, W, P) factor, scope auto ref B rhs, scope auto ref X output,
    scope Z projected = null)
    if ((is(Z == typeof(null)) || (B.N == 1 && is(Z == E[], E) && is(E == Element!A))) &&
        isSlice!B && isSlice!X && B.N == X.N &&
        is(Element!B == Element!A) && is(Element!X == Element!A) &&
        ((B.N == 1 && __traits(compiles, (rhs[0] = output[0] = Element!A(0)))) ||
         (B.N == 2 && __traits(compiles, (rhs[0, 0] = output[0, 0] = Element!A(0))))))
{
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    import mir.stat.internal.linearAlgebra.triangular: triangularVectorInPlace, triangularMatrixInPlace;
    auto data = factor.data.lightScope;
    const n = data.length!1;
    assert(data.length!0 >= n && rhs.length == data.length!0 && output.length == n);
    static if (B.N == 2) assert(rhs.length!1 == output.length!1);
    foreach (i; 0 .. n) if (!data[i, i]) return false;
    foreach (i; 0 .. rhs.length)
    {
        static if (B.N == 1)
        {
            if (!isFinite(rhs[i])) return false;
        }
        else foreach (j; 0 .. rhs.length!1) if (!isFinite(rhs[i, j])) return false;
    }
    if (!tryQrApplyInPlace!true(factor, rhs)) return false;
    static if (!is(Z == typeof(null)))
    {
        assert(projected.length == n);
        foreach (i; 0 .. n) projected[i] = rhs[i];
    }
    if (!n) return true;
    auto r = data[0 .. n, 0 .. n];
    auto x = rhs.lightScope[0 .. n];
    if (needsScaledSolve(r, x))
    {
        static if (B.N == 1)
        {
            if (!scaledBackSubstitution(r, x)) return false;
        }
        else foreach (j; 0 .. x.length!1)
            if (!scaledBackSubstitution(r, x.universal.transposed[j])) return false;
    }
    else static if (B.N == 1)
        triangularVectorInPlace!(true, TrianglePolicy.upper)(r, x);
    else
        triangularMatrixInPlace!(true, TrianglePolicy.upper)(r, x);

    foreach (i; 0 .. n)
        static if (B.N == 1)
        {
            if (!isFinite(x[i])) return false;
        }
        else foreach (j; 0 .. x.length!1) if (!isFinite(x[i, j])) return false;
    foreach (i; 0 .. n)
    {
        static if (is(P == typeof(null))) const dest = i;
        else const dest = factor.order[i];
        static if (B.N == 1) output[dest] = x[i];
        else foreach (j; 0 .. x.length!1) output[dest, j] = x[i, j];
    }
    return true;
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    // The third column pivots into the first position. The remaining
    // direction is excluded, so its reflector must not touch the RHS.
    double[9] a = [0, 0, 4, 0, 0, 0, 1, 0, 0];
    double[3] w;
    size_t[3] order;
    auto factor = qrStorage(a[].sliced(3, 3), w[].sliced, order[].sliced);
    assert(!tryQrDecomposeInPlace(factor));
    assert(order[0] == 2 && order[1] == 0);
    auto first = factor.leading(1);
    double[3] y = [8, 2, 3];
    double[1] x, projected;
    assert(tryQrSolveInto(first, y[].sliced, x[].sliced, projected[]));
    assert(x[0] == 2 && y[1] == 2 && y[2] == 3);
    assert(projected[0] == a[0] * x[0]);

    auto empty = factor.leading(0);
    assert(tryQrSolveInto(empty, y[].sliced, x[0 .. 0].sliced));
    assert(y[] == [2, 2, 3]);
}

/// Throw on a zero diagonal or a nonfinite solution.
package(mir.stat) void qrSolveInto(A, W, P, B, X)(
    scope ref const QrFactor!(A, W, P) factor, scope auto ref B rhs, scope auto ref X output)
    if (__traits(compiles, tryQrSolveInto(factor, rhs, output)))
{
    import mir.exception: enforce;
    enforce!"QR solve failed"(tryQrSolveInto(factor, rhs, output));
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] a = [2, 0, 0, 4];
    double[2] tau, b = [6, 8], x, projected;
    size_t[2] order;
    auto factor = qrStorage(a[].sliced(2, 2), tau[].sliced, order[].sliced);
    assert(!tryQrDecomposeInPlace(factor));
    auto transformed = b;
    assert(tryQrApplyInPlace!true(factor, transformed[].sliced));
    assert(tryQrSolveInto(factor, b[].sliced, x[].sliced, projected[]));
    assert(projected == transformed);
    assert(x[0] == 3 && x[1] == 2);
}

/// Reuse a factor for one and two right-hand sides, restoring column order.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    import std.math: fabs;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[6] data = [1, -2, 1, 0, 1, 2];
        T[2] tau;
        size_t[2] order;
        auto f = qrStorage(data[].sliced(3, 2), tau[].sliced, order[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0 && order[0] == 1);
        T[3] rhs = [0, 0, 6];
        T[2] x;
        assert(tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        assert(fabs(x[0] - 2) < 32 * T.epsilon && fabs(x[1] - T(1.5)) < 32 * T.epsilon);
        assert(fabs(rhs[2] * rhs[2] - 6) < 64 * T.epsilon);
        T[6] b = [0, 5, 0, 3, 6, 1];
        T[4] result;
        assert(tryQrSolveInto(f, b[].sliced(3, 2), result[].sliced(2, 2)));
        assert(fabs(result[0] - 2) < 32 * T.epsilon && fabs(result[1] - 3) < 32 * T.epsilon);
        assert(fabs(result[2] - T(1.5)) < 32 * T.epsilon && fabs(result[3] + 1) < 32 * T.epsilon);
        data[] = 0;
        assert(tryQrDecomposeInPlace(f) == 0);
        x[] = 42;
        assert(!tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        assert(x[0] == 42 && x[1] == 42);
        data[0] = data[3] = 1;
        assert(tryQrDecomposeInPlace(f) == 0);
        rhs[2] = T.nan;
        assert(!tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        assert(x[0] == 42 && x[1] == 42);
    }}
}

import mir.stat.internal.linearAlgebra.allocation: Allocation, allocate;

// Allocate only uninitialized arithmetic elements. The custom path checks
// the returned byte extent before creating a typed slice, even in release.
private auto qrBuffer(Allocation policy, T, Allocator, size_t N)(
    ref Allocator allocator, size_t[N] shape)
{
    static if (policy != Allocation.custom)
        return allocate!(policy, T)(allocator, shape);
    else
    {
        import mir.exception: enforce;
        import mir.ndslice.slice: sliced;
        size_t bytes = T.sizeof;
        foreach (length; shape)
        {
            enforce!"QR allocation size overflow"(!length || bytes <= size_t.max / length);
            bytes *= length;
        }
        if (!bytes) return T[].init.sliced(shape);
        auto block = allocator.allocate(bytes);
        scope(failure) if (block.length) allocator.deallocate(block);
        enforce!"Invalid QR allocation"(block.length == bytes && block.ptr !is null &&
            cast(size_t) block.ptr % T.alignof == 0);
        return (cast(T[]) block).sliced(shape);
    }
}

// Phobos dispose forwards empty arrays to deallocate. No allocation
// was made in this case, so a LIFO allocator has nothing to pop.
private void releaseQrBuffer(Allocator, T)(ref Allocator allocator, T[] buffer)
{
    import std.experimental.allocator: dispose;
    if (buffer.length) allocator.dispose(buffer);
}

private auto allocateFactor(Allocation policy, bool pivot, Allocator, X)(
    ref Allocator allocator, scope auto ref X x, size_t fixedLeading)
{
    alias T = Element!X;
    const m = x.length!0;
    const n = x.length!1;
    auto columns = qrBuffer!(policy, T)(allocator, [n, m]);
    scope(failure) static if (policy == Allocation.custom) releaseQrBuffer(allocator, columns.field);
    auto tau = qrBuffer!(policy, T)(allocator, [min(m, n)]);
    scope(failure) static if (policy == Allocation.custom) releaseQrBuffer(allocator, tau.field);
    static if (pivot)
    {
        auto order = qrBuffer!(policy, size_t)(allocator, [n]);
        scope(failure) static if (policy == Allocation.custom) releaseQrBuffer(allocator, order.field);
        auto factor = qrStorage(columns.universal.transposed, tau, order);
    }
    else auto factor = qrStorage(columns.universal.transposed, tau);
    qrDecomposeInto(x, factor, fixedLeading);
    return factor;
}

/// Copy and factor a real matrix in GC storage. Pivot by default.
package(mir.stat) auto qrDecompose(bool pivot = true, X)(scope auto ref X x, size_t fixedLeading = 0)
    if (isSlice!X && matrix!X)
{
    int unused;
    return allocateFactor!(Allocation.gc, pivot)(unused, x, fixedLeading);
}

/// Copy and factor in RC storage. Copies and returned views retain owners.
package(mir.stat) auto rcQrDecompose(bool pivot = true, X)(scope auto ref X x, size_t fixedLeading = 0)
    if (isSlice!X && matrix!X)
{
    int unused;
    return allocateFactor!(Allocation.rc, pivot)(unused, x, fixedLeading);
}

/// Factor in custom storage. Dispose once after all copies and views expire.
package(mir.stat) auto makeQrDecompose(bool pivot = true, Allocator, X)(
    auto ref Allocator allocator, scope auto ref X x, size_t fixedLeading = 0)
    if (isSlice!X && matrix!X)
{
    return allocateFactor!(Allocation.custom, pivot)(allocator, x, fixedLeading);
}

/// Release only a factor from makeQrDecompose, using the same allocator.
package(mir.stat) void disposeQr(Allocator, A, W, P)(
    auto ref Allocator allocator, ref QrFactor!(A, W, P) factor) @system
    if (is(typeof(A.init._iterator) == Element!A*))
{
    import mir.ndslice.topology: assumeContiguous;
    static if (!is(P == typeof(null))) releaseQrBuffer(allocator, factor.order.field);
    releaseQrBuffer(allocator, factor.weights.field);
    releaseQrBuffer(allocator, factor.data.transposed.assumeContiguous.field);
    factor = typeof(factor).init;
}

private auto allocateSolution(Allocation policy, Allocator, A, W, P, B)(
    ref Allocator allocator, scope ref const QrFactor!(A, W, P) factor, scope auto ref B b)
{
    alias T = Element!A;
    auto shape = b.shape;
    shape[0] = factor.data.length!1;
    auto result = qrBuffer!(policy, T)(allocator, shape);
    scope(failure) static if (policy == Allocation.custom) releaseQrBuffer(allocator, result.field);
    auto work = qrBuffer!(policy, T)(allocator, b.shape);
    scope(exit) static if (policy == Allocation.custom) releaseQrBuffer(allocator, work.field);
    work[] = b;
    qrSolveInto(factor, work, result);
    return result;
}

/// Solve from a full-column-rank factor, preserving the RHS. Return GC storage.
package(mir.stat) auto qrSolve(A, W, P, B)(scope ref const QrFactor!(A, W, P) factor,
    scope auto ref B b)
    if (isSlice!B && (B.N == 1 || B.N == 2) && is(Element!A == Element!B))
{
    int unused;
    return allocateSolution!(Allocation.gc)(unused, factor, b);
}

/// Solve into independently owned RC storage.
package(mir.stat) auto rcQrSolve(A, W, P, B)(scope ref const QrFactor!(A, W, P) factor,
    scope auto ref B b)
    if (isSlice!B && (B.N == 1 || B.N == 2) && is(Element!A == Element!B))
{
    int unused;
    return allocateSolution!(Allocation.rc)(unused, factor, b);
}

/// Solve into custom storage. Dispose result.field for nonempty results.
package(mir.stat) auto makeQrSolve(Allocator, A, W, P, B)(auto ref Allocator allocator,
    scope ref const QrFactor!(A, W, P) factor, scope auto ref B b)
    if (isSlice!B && (B.N == 1 || B.N == 2) && is(Element!A == Element!B))
{
    return allocateSolution!(Allocation.custom)(allocator, factor, b);
}

version(mir_stat_test_qr)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    double[6] a = [1, -2, 1, 0, 1, 2];
    const double[3] b = [0, 0, 6];
    auto f = qrDecompose!false(a[].sliced(3, 2));
    a[] = double.nan;
    auto x = qrSolve(f, b[].sliced);
    assert(fabs(x[0] - 2) < 1e-14 && fabs(x[1] - 1.5) < 1e-14);
    assert(b[2] == 6);
}

version(mir_stat_test_qr)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.exception: assertThrown;
    import std.math: fabs;
    const double[6] data = [1, -2, 1, 0, 1, 2];
    auto a = data[].sliced(3, 2);
    auto retained()
    {
        auto f = rcQrDecompose(a);
        auto copy = f;
        return copy.permutation;
    }
    auto retainedTriangle()
    {
        auto f = rcQrDecompose(a);
        return f.upper;
    }
    auto r = retainedTriangle();
    assert(fabs(r[0, 0]) > 2 && r[1, 0] == 0);
    auto order = retained();
    assert(order[0] == 1 && order[1] == 0);
    const f = rcQrDecompose(a);
    auto x = rcQrSolve(f, a);
    assert(fabs(x[0, 0] - 1) < 1e-14 && fabs(x[1, 1] - 1) < 1e-14);

    struct Stack
    {
        size_t depth, limit = 5;
        void*[5] live;
        void[] allocate(size_t bytes)
        {
            if (depth == limit) return null;
            auto memory = Mallocator.instance.allocate(bytes);
            live[depth++] = memory.ptr;
            return memory;
        }
        bool deallocate(void[] memory)
        {
            assert(depth && memory.ptr == live[depth - 1]);
            --depth;
            return Mallocator.instance.deallocate(memory);
        }
    }
    Stack allocator;
    foreach (limit; 0 .. 3)
    {
        allocator.limit = limit;
        assertThrown!Exception(makeQrDecompose(allocator, a));
        assert(allocator.depth == 0);
    }
    allocator.limit = 5;
    double fail(double x) { throw new Exception("computed input"); }
    assertThrown!Exception(makeQrDecompose(allocator, a.map!fail));
    assert(allocator.depth == 0);
    auto factor = makeQrDecompose(allocator, a);
    allocator.limit = 4;
    assertThrown!Exception(makeQrSolve(allocator, factor, a));
    assert(allocator.depth == 3);
    allocator.limit = 5;
    assertThrown!Exception(makeQrSolve(allocator, factor, a.map!fail));
    assert(allocator.depth == 3);
    auto noRhs = data[0 .. 0].sliced(3, 0);
    auto noResult = makeQrSolve(allocator, factor, noRhs);
    assert(!noResult.length!1 && allocator.depth == 3);
    auto result = makeQrSolve(allocator, factor, a);
    assert(allocator.depth == 4 && fabs(result[0, 0] - 1) < 1e-14);
    releaseQrBuffer(allocator, result.field);
    disposeQr(allocator, factor);
    assert(allocator.depth == 0);
    foreach (rows; [true, false])
    {
        auto zero = data[0 .. 0].sliced(rows ? 3 : 0, rows ? 0 : 3);
        auto empty = makeQrDecompose(allocator, zero);
        disposeQr(allocator, empty);
        assert(allocator.depth == 0);
    }
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T q = T.min_normal * T.epsilon;
        T[4] data = [3*q, q, 0, 2*q];
        T[2] tau, x;
        T[2] rhs = [q, q];
        auto f = qrStorage(data[].sliced(2, 2), tau[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        assert(fabs(x[0] - T(1)/6) < T.epsilon && x[1] == T(0.5));
        data[0] = T.max;
        data[1] = data[3] = T.max / 2;
        T[4] b = [T.max, 0, -T.max, 0];
        T[4] output;
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(tryQrSolveInto(f, b[].sliced(2, 2), output[].sliced(2, 2)));
        assert(output[0] == 2 && output[2] == -2 && output[1] == 0 && output[3] == 0);
        data[3] = q;
        rhs[] = T.max;
        x[] = 42;
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(!tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        assert(x[0] == 42 && x[1] == 42);
    }}
}

version(mir_stat_test_qr)
@system unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    struct InvalidAllocator
    {
        double[4] space;
        bool misalign;
        size_t releases;
        void[] allocate(size_t n) return scope
        {
            auto storage = cast(ubyte[]) space[];
            return misalign ? storage[1 .. n + 1] : storage[0 .. n - 1];
        }
        bool deallocate(void[] block) { ++releases; return true; }
    }
    InvalidAllocator allocator;
    double[1] a = [1];
    foreach (misalign; [false, true])
    {
        allocator.misalign = misalign;
        assertThrown!Exception(makeQrDecompose(allocator, a[].sliced(1, 1)));
    }
    assert(allocator.releases == 2);
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    foreach (e; [-450, 450])
    {
        double a = ldexp(1.0, e);
        double[4] data = [a, a, 0, 1/a];
        double[2] tau, output;
        double[2] b = [0, a];
        auto f = qrStorage(data[].sliced(2, 2), tau[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(tryQrSolveInto(f, b[].sliced, output[].sliced));
        assert(output[0] == -(a*a) && output[1] == a*a);
    }
}

/// General and reversed strides preserve logical column order. Reuse the
/// factor with strided weights, permutation, RHS and solution buffers.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;
    import mir.ndslice.dynamic: strided, reversed;
    import std.math: fabs;
    const double[9] a = [1, -2, 99, 1, 0, 99, 1, 2, 99];
    auto input = a[].sliced(3, 3)[0 .. 3, 0 .. 2];
    double[24] matrix;
    double[4] weights, answer;
    double[6] values = [6, 99, 0, 99, 0, 99];
    size_t[4] order;
    matrix[] = 99;
    weights[] = 99;
    answer[] = 99;
    order[] = 99;
    auto data = matrix[].sliced(6, 4).strided!(0, 1)(2, 2).reversed!(0, 1);
    auto factor = qrStorage(data, weights[].sliced.universal.strided(2),
        order[].sliced.universal.strided(2));
    assert(tryQrDecomposeInto(input, factor) == 0 && order[0] == 1 && order[2] == 0);
    auto rhs = values[].sliced.universal.strided(2).reversed;
    auto x = answer[].sliced.universal.strided(2);
    assert(tryQrSolveInto(factor, rhs, x));
    assert(fabs(x[0] - 2) < 1e-14 && fabs(x[1] - 1.5) < 1e-14);
    foreach (i; 0 .. matrix.length)
        if (i % 2 || (i / 4) % 2) assert(matrix[i] == 99);
    assert(weights[1] == 99 && order[1] == 99 && answer[1] == 99 && values[1] == 99);
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    foreach (e; [-230, 230])
    {
        const a = ldexp(1.0, e);
        double[9] data = [a, a, 0, 0, 1/a, a, 0, 0, 1/a];
        double[3] tau, x;
        double[3] b = [0, 0, a];
        auto f = qrStorage(data[].sliced(3, 3), tau[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(tryQrSolveInto(f, b[].sliced, x[].sliced));
        assert(x[0] == ldexp(1.0, 4*e) && x[1] == -x[0] && x[2] == a*a);
    }

    double[9] data = [1, 1, -1, 0, 1, 0, 0, 0, 1];
    double[3] tau, x;
    double[3] b = [ldexp(1.0, -900), ldexp(1.0, 900), ldexp(1.0, 900)];
    auto original = b;
    auto f = qrStorage(data[].sliced(3, 3), tau[].sliced);
    assert(tryQrDecomposeInPlace(f) == 0);
    assert(tryQrSolveInto(f, b[].sliced, x[].sliced));
    assert(x == original);
}

// Two terms on opposite sides of the scaling cutoff contribute after
// the leading products cancel. Carry the nonzero remainder into the retry.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    double[16] data = [1, 1, -1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    double[4] tau, x;
    double[4] b = [ldexp(1.0, -118), ldexp(1.0, 900), ldexp(1.0, 900), ldexp(1.0, -121)];
    const expected = b[0] - b[3];
    auto f = qrStorage(data[].sliced(4, 4), tau[].sliced);
    assert(tryQrDecomposeInPlace(f) == 0);
    assert(tryQrSolveInto(f, b[].sliced, x[].sliced));
    assert(x[0] == expected);
}

// The first numerator is -2^max_exp, but division by 16 gives -b.
// Every individual product fits. Check both triangular dispatch paths.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        enum n = 17;
        const T b = ldexp(T(1), T.max_exp - 4);
        T[n*n] data = 0;
        data[0 .. n] = 1;
        data[0] = 16;
        foreach (i; 1 .. n) data[i*n + i] = 1;
        T[n] tau, rhs, x;
        size_t[n] order;
        auto f = qrStorage(data[].sliced(n, n), tau[].sliced, order[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0);
        rhs[] = b;
        rhs[0] = 0;
        assert(tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        T[2*n] batch, result;
        foreach (i; 0 .. n)
        {
            assert(x[i] == (i ? b : -b));
            batch[2*i] = i ? b : 0;
            batch[2*i + 1] = i ? -b : 0;
        }
        assert(tryQrSolveInto(f, batch[].sliced(n, 2), result[].sliced(n, 2)));
        foreach (i; 0 .. n)
            assert(result[2*i] == x[i] && result[2*i + 1] == -x[i]);

        // The second row sums 15 terms and divides by 1/64. Its solution
        // fits, but multiplying that solution by 96 in the first row overflows.
        data[] = 0;
        data[0] = data[1] = 96;
        data[n + 1] = T(1) / 64;
        data[n + 2 .. 2*n] = 1;
        foreach (i; 2 .. n) data[i*n + i] = 1;
        assert(tryQrDecomposeInPlace(f, n) == 0);
        const T term = ldexp(T(1.5), T.max_exp - 17);
        rhs[0 .. 2] = 0;
        rhs[2 .. $] = term;
        assert(tryQrSolveInto(f, rhs[].sliced, x[].sliced));
        assert(x[0] == 960 * term && x[1] == -x[0]);
    }}
}

// A rounded quotient can corrupt an earlier row or a later change of units.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T tiny = T.min_normal * T.epsilon;
        T[1] data = [2], tau, rhs = [tiny], solution = [42];
        auto f = qrStorage(data[].sliced(1, 1), tau[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0);
        assert(!tryQrSolveInto(f, rhs[].sliced, solution[].sliced));
        assert(solution[0] == 42);
        // A half-ulp below the normal range rounds up to min_normal.
        rhs[0] = 2 * T.min_normal - tiny;
        assert(!tryQrSolveInto(f, rhs[].sliced, solution[].sliced));
        assert(solution[0] == 42);
        rhs[0] = 2 * T.min_normal;
        assert(tryQrSolveInto(f, rhs[].sliced, solution[].sliced));
        assert(solution[0] == T.min_normal);
        T[2] batch = [2 * tiny, 3 * tiny], output = [42, 42];
        assert(!tryQrSolveInto(f, batch[].sliced(1, 2), output[].sliced(1, 2)));
        assert(output[0] == 42 && output[1] == 42);
        batch[0] = 2 * tiny;
        batch[1] = 4 * tiny;
        assert(tryQrSolveInto(f, batch[].sliced(1, 2), output[].sliced(1, 2)));
        assert(output[0] == tiny && output[1] == 2 * tiny);

        // Exact cancellation in the first row must survive a large shift.
        T[4] upper = [tiny, 1, 0, 1];
        T[2] weights, b = [1, 1];
        auto g = qrStorage(upper[].sliced(2, 2), weights[].sliced);
        assert(tryQrDecomposeInPlace(g) == 0);
        assert(tryQrSolveInto(g, b[].sliced, output[].sliced));
        assert(output[0] == 0 && output[1] == 1);
    }}
}

// A triangular kernel may multiply by a precomputed reciprocal, even
// for a row of zeros. The quotients fit but the reciprocal does not.
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T small = T.min_normal / 256;
        const T b = T.min_normal * 256;
        T[4] data = [1, 0, 0, small];
        T[2] tau;
        auto f = qrStorage(data[].sliced(2, 2), tau[].sliced);
        assert(tryQrDecomposeInPlace(f) == 0);
        foreach (last; [T(0), b])
        {
            T[4] rhs = [1, 2, last, 0];
            T[4] x;
            assert(tryQrSolveInto(f, rhs[].sliced(2, 2), x[].sliced(2, 2)));
            assert(x[0] == 1 && x[1] == 2 && x[2] == (last ? 65536 : 0) && x[3] == 0);
        }
    }}
}
