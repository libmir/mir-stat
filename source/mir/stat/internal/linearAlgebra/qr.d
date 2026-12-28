/++
Compact real QR factorization. For an m by n matrix use an m by n
writable matrix and min(m,n) scalar weights. R occupies the upper
trapezoid. The strict lower triangle and the weights describe Q.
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
package(mir.stat) struct QrFactor(A, W)
{
    private A data;
    private W weights;

    /// Logical m by n matrix containing both R and the reflector tails.
    @property auto storage() const { return data.lightConst; }
    /// One scalar per reflector, including zero for identity operations.
    @property auto tau() const { return weights.lightConst; }
    /// Leading square triangular block. The full R can have extra columns.
    @property auto upper() const
    {
        import mir.stat.internal.linearAlgebra.views: triangularView;
        const k = weights.length;
        return triangularView(data.lightConst[0 .. k, 0 .. k]);
    }
}

/// Group the writable buffers without copying their elements.
package(mir.stat) auto qrStorage(A, W)(return scope A a, return scope W tau)
    if (matrix!A && isSlice!A && vector!W && isSlice!W &&
        is(Element!A == Element!W) &&
        __traits(compiles, a[0, 0] = Element!A(0)) &&
        __traits(compiles, tau[0] = Element!W(0)))
{
    assert(tau.length == min(a.length!0, a.length!1));
    return QrFactor!(A, W)(a, tau);
}

/++
Factor writable storage without allocating. Return zero on success
(including deficient rank), or the one-based step that encountered
nonfinite input or an unrepresentable result.
+/
package(mir.stat) size_t tryQrDecomposeInPlace(A, W)(scope QrFactor!(A, W) factor)
{
    auto columns = factor.data.lightScope.universal.transposed;
    auto tau = factor.weights.lightScope;
    if (!tau.length) return 0;
    // Identity reflectors can leave upper entries entirely untouched.
    foreach (j; 0 .. columns.length)
        foreach (value; columns[j])
            if (!isFinite(value)) return min(j + 1, tau.length);
    return factorColumns(columns, tau);
}

private size_t factorColumns(C, W)(scope C columns, scope W tau)
{
    foreach (j; 0 .. tau.length)
    {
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
package(mir.stat) size_t tryQrDecomposeInto(X, A, W)(scope auto ref X x,
    scope QrFactor!(A, W) factor)
    if (matrix!X && isSlice!X && is(Element!X == Element!A))
{
    assert(x.shape == factor.data.shape);
    auto tau = factor.weights.lightScope;
    if (!tau.length) return 0;
    auto columns = factor.data.lightScope.universal.transposed;
    foreach (j; 0 .. x.length!1)
        foreach (i; 0 .. x.length!0)
        {
            const value = x[i, j];
            if (!isFinite(value)) return min(j + 1, tau.length);
            columns[j, i] = value;
        }
    return factorColumns(columns, tau);
}

/// Factor the supplied matrix in place, throwing on numerical failure.
package(mir.stat) void qrDecomposeInPlace(A, W)(scope QrFactor!(A, W) factor)
{
    import mir.exception: enforce;
    enforce!"QR decomposition failed"(tryQrDecomposeInPlace(factor) == 0);
}

/// Copy into separate storage and throw on numerical failure.
package(mir.stat) void qrDecomposeInto(X, A, W)(scope auto ref X x,
    scope QrFactor!(A, W) factor)
    if (__traits(compiles, tryQrDecomposeInto(x, factor)))
{
    import mir.exception: enforce;
    enforce!"QR decomposition failed"(tryQrDecomposeInto(x, factor) == 0);
}

/// A tall matrix stored by columns, with the first reflector [1, 0, 1/2].
version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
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
    static assert(!__traits(compiles, factor.storage[0, 0] = 1));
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
rows and be disjoint from the factor. No scratch or explicit Q is needed.
Return false on an unrepresentable update, leaving partial output.
+/
package(mir.stat) bool tryQrApplyInPlace(bool transpose, A, W, B)(
    scope ref const QrFactor!(A, W) factor, scope auto ref B rhs)
    if (is(Element!A == Element!B) &&
        ((vector!B && __traits(compiles, rhs[0] = Element!B(0))) ||
         (matrix!B && __traits(compiles, rhs[0, 0] = Element!B(0)))))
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
package(mir.stat) void qrApplyInPlace(bool transpose, A, W, B)(
    scope ref const QrFactor!(A, W) factor, scope auto ref B rhs)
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
