/++
Real positive-definite Cholesky factorization and solves with explicit result ownership.

Only the selected triangle of the logical input view is read. Upper factors
satisfy `A = U.transpose * U`; lower factors satisfy `A = L * L.transpose`.
Successful results have zeros in the unused triangle. The selected input
entries must be finite; symmetry is assumed rather than checked. Singular and
indefinite matrices fail, without regularization or a pseudoinverse.

Float, double and real inputs, including computed and strided views, are
supported. LAPACK is optional and accelerates compatible native float/double
output layouts. Other layouts use an allocation-free native D kernel. Backend
and summation order can affect rounding and failure near singularity.

For a labeled covariance or precision matrix, the allocating and caller-output
decomposition overloads return a labeled factor with the same triangle. For
example, decomposing a lower precision view produces a lower Cholesky factor
of the precision matrix, ready for repeated multivariate normal evaluations.

`logDeterminantFromCholesky` computes the log-determinant from the factor diagonal.
The `choleskySolve` family reuses a factor for vector or matrix right-hand
sides, without forming an inverse. Choose GC, RC, custom, caller-output, or
in-place solution storage. Optional BLAS accelerates compatible native solves.

A diagonal view reads only its stored vector. Decomposition returns the same
dense factor type as ordinary input, with square roots on the diagonal and
zeros elsewhere. A supplied diagonal factor solves by coordinate scaling.
GC, RC, custom and caller-output forms are supported, as is in-place RHS
solution. The view itself is read-only: in-place factorization requires a
writable dense copy such as view.asSlice.slice.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.internal.linearAlgebra.cholesky;

// Include this module in both the full suite and the focused BLAS suite.
version(mir_stat_test) version = mir_stat_test_linearAlgebra;
version(mir_stat_test_blas) version = mir_stat_test_linearAlgebra;

import mir.stat.internal.linearAlgebra.views: diagonalView, DiagonalView, TriangularView;
import mir.stat.internal.linearAlgebra.packed: PackedInfo, isPacked;
import mir.stat.internal.linearAlgebra.allocation;
import mir.stat.internal.linearAlgebra.types: Scalar, numericSlice, TrianglePolicy, DiagonalPolicy;
import mir.stat.internal.linearAlgebra.backend: hasBlas, hasLapack, nativeSlice, blasMatrix, blasVector;
import mir.stat.internal.linearAlgebra.views: SymmetricView;
import std.traits: isFloatingPoint;
import mir.math.sum: Summation, Summator;

private import mir.stat.covariance_views: CovarianceMetric, CovarianceRepresentation, labelCovariance;

private enum unfactoredMetric(M) = is(M == CovarianceMetric!Args, Args...) &&
    (M.form == CovarianceRepresentation.covariance || M.form == CovarianceRepresentation.inverseCovariance);

private enum factorForm(M) = M.form == CovarianceRepresentation.covariance
    ? CovarianceRepresentation.covarianceCholesky : CovarianceRepresentation.inverseCovarianceCholesky;

/// Whether an input is a real floating-point matrix.
private enum matrix(A) = numericSlice!A && A.N == 2 && isFloatingPoint!(Scalar!A);

/++
Return the natural logarithm of the determinant of the positive-definite
matrix represented by an upper or lower Cholesky factor. Only the diagonal
is read. Its entries must be positive and finite. An empty factor gives zero.
The summation policy applies to the logarithms and defaults to compensated
Kahan-Babuska-Neumaier summation (`Summation.kbn`).
+/
package(mir.stat) Scalar!A logDeterminantFromCholesky(
    Summation summation = Summation.kbn, A)(scope auto ref A factor)
    if (matrix!A)
{
    assert(factor.length!0 == factor.length!1);
    return sumLogDiagonal!(summation, Scalar!A)(factor);
}

/// Accept an explicit upper or lower triangle; both use the same diagonal.
package(mir.stat) Scalar!A logDeterminantFromCholesky(
    TrianglePolicy triangle, Summation summation = Summation.kbn, A)(scope auto ref A factor)
    if (matrix!A)
{
    static assert(triangle == TrianglePolicy.upper || triangle == TrianglePolicy.lower);
    return logDeterminantFromCholesky!summation(factor);
}

/// Accumulate the diagonal logarithms using the selected policy, then double the sum.
private T sumLogDiagonal(Summation summation, T, A)(scope auto ref A factor)
{
    import std.math: log, isFinite;
    Summator!(T, summation) total;
    foreach (i; 0 .. factor.length!0)
    {
        const d = factor[i, i];
        assert(d > 0 && isFinite(d));
        total.put(log(d));
    }
    return 2 * total.sum;
}

/// A factor with diagonal [2, 3] represents a matrix with determinant 36.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import std.math: fabs, log;
    const double[4] storage = [2, 1, double.nan, 3];
    auto upper = storage[].sliced(2, 2);
    const expected = log(36.0);
    assert(fabs(logDeterminantFromCholesky(upper) - expected) < 4 * double.epsilon);
    assert(fabs(logDeterminantFromCholesky!(TrianglePolicy.lower)(upper.transposed) - expected) < 4 * double.epsilon);
}

version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: log, fabs;
    // The product of either pair overflows or underflows before taking its log.
    foreach (scale; [0x1p600, 0x1p-600])
    {
        double[4] data = [scale, double.nan, double.nan, scale];
        const expected = (scale > 1 ? 2400 : -2400) * log(2.0);
        assert(fabs(logDeterminantFromCholesky(data[].sliced(2, 2)) / expected - 1)
            <= 4 * double.epsilon);
        assert(logDeterminantFromCholesky(data[0..0].sliced(0, 0)) == 0);
    }
}

/// Evaluate a Cholesky factor stored as a diagonal vector.
package(mir.stat) Scalar!D logDeterminantFromCholesky(Summation summation = Summation.kbn, D)(
    scope auto ref const(DiagonalView!D) factor)
    if (isFloatingPoint!(Scalar!D))
{
    return sumLogDiagonal!(summation, Scalar!D)(factor);
}

/// Use the triangle and diagonal policies carried by the factor view.
/// An implicit unit diagonal gives zero without reading the stored entries.
package(mir.stat) Scalar!A logDeterminantFromCholesky(
    Summation summation = Summation.kbn, TrianglePolicy triangle, DiagonalPolicy diagonal, A)(
    scope auto ref const(TriangularView!(triangle, diagonal, A)) factor)
    if (isFloatingPoint!(Scalar!A))
{
    static if (diagonal == DiagonalPolicy.unit)
        return 0;
    else
        return sumLogDiagonal!(summation, Scalar!A)(factor);
}

/// Diagonal and triangular views can be passed directly, including unit factors.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy, DiagonalPolicy;
    import mir.stat.internal.linearAlgebra.views: diagonalView, triangularView;
    import mir.ndslice.slice: sliced;
    import std.math: log, fabs;
    double[2] entries = [2, 3];
    double[4] data = [2, double.nan, 1, 3];
    auto lower = triangularView!(TrianglePolicy.lower)(data[].sliced(2, 2));
    const result = logDeterminantFromCholesky(diagonalView(entries[].sliced));
    assert(fabs(result - log(36.0)) < 4 * double.epsilon);
    assert(logDeterminantFromCholesky(lower) == result);
    data[0] = data[3] = double.nan;
    auto unit = triangularView!(TrianglePolicy.lower, DiagonalPolicy.unit)(data[].sliced(2, 2));
    assert(logDeterminantFromCholesky(unit) == 0);
}

/// Read a complete packed Cholesky factor with a stored diagonal. The
/// direction of the stairs selects upper or lower storage without copying.
package(mir.stat) PackedInfo!S.Element logDeterminantFromCholesky(Summation summation = Summation.kbn, S)(
    scope auto ref S rows)
    if (isPacked!S && isFloatingPoint!(PackedInfo!S.Element))
{
    import mir.stat.internal.linearAlgebra.views: triangularView;
    return logDeterminantFromCholesky!summation(triangularView(rows));
}

/// Packed upper and lower factors give the same result as their dense counterpart.
version(mir_stat_test_linearAlgebra)
@system pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stairs;
    double[9] dense = [2, 1, 4, double.nan, 3, 5, double.nan, double.nan, 7];
    double[6] upper = [2, 1, 4, 3, 5, 7];
    double[6] lower = [2, 1, 3, 4, 5, 7];
    const expected = logDeterminantFromCholesky(dense[].sliced(3, 3));
    assert(logDeterminantFromCholesky(upper[].stairs!"-"(3)) == expected);
    assert(logDeterminantFromCholesky(lower[].stairs!"+"(3)) == expected);
}

/// Compensated summation retains a small log term between two cancelling terms.
version(mir_stat_test_linearAlgebra)
@system pure nothrow @nogc unittest
{
    import mir.math.sum: Summation, Summator;
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stairs;
    import mir.stat.internal.linearAlgebra.views: diagonalView, triangularView;
    import std.math: log;
    float[3] d = [0x1p100f, 1 + float.epsilon, 0x1p-100f];
    float[9] values = [d[0], 0, 0, 0, d[1], 0, 0, 0, d[2]];
    float[6] packed = [d[0], 0, d[1], 0, 0, d[2]];
    auto factor = values[].sliced(3, 3);
    Summator!(float, Summation.fast) fast;
    foreach (value; d)
        fast.put(log(value));
    const fastResult = 2 * fast.sum;
    // Older Phobos versions return real from log(float). Compare at the factor's precision.
    const smallTerm = cast(float)(2 * log(d[1]));
    assert(logDeterminantFromCholesky(factor) == smallTerm);
    assert(logDeterminantFromCholesky!(TrianglePolicy.lower, Summation.kbn)(factor) == smallTerm);
    assert(logDeterminantFromCholesky!(Summation.fast)(factor) == fastResult);
    assert(logDeterminantFromCholesky!(TrianglePolicy.lower, Summation.fast)(factor) == fastResult);
    assert(logDeterminantFromCholesky!(Summation.fast)(diagonalView(d[].sliced)) == fastResult);
    assert(logDeterminantFromCholesky!(Summation.fast)(triangularView(factor)) == fastResult);
    auto rows = packed[].stairs!"+"(3);
    assert(logDeterminantFromCholesky(rows) == smallTerm);
    assert(logDeterminantFromCholesky!(Summation.fast)(rows) == fastResult);
}

/++
Factor a real symmetric positive-definite matrix into GC-managed storage.
Params:
    triangle = Logical input triangle to read and output factor to produce.
    a = Square real matrix; its selected entries must be finite.
Returns:
    A factor of the same shape and element type as `a`. The unused triangle
    is zero. A zero-by-zero input produces an empty factor.
Throws:
    Exception if factorization fails. Shape and finite-input preconditions
    are checked with assertions. Input is never modified.
+/
package(mir.stat) AllocatedSlice!(Allocation.gc, Scalar!A, 2)
choleskyDecompose(TrianglePolicy triangle = TrianglePolicy.upper, A)(scope auto ref A a)
    if (matrix!A)
{
    int unused;
    return factor!(Allocation.gc, triangle)(unused, a);
}

/++
Symmetric-view overload. Uses the view's selected triangle and produces the
factor in that triangle. Positive definiteness is checked by factorization,
not implied by the view. Other requirements follow the plain-slice overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.gc, Scalar!A, 2)
choleskyDecompose(TrianglePolicy triangle, A)(scope auto ref const(SymmetricView!(triangle, A)) a)
    if (matrix!A)
{
    return choleskyDecompose!triangle(a.storage);
}

/// The unselected input triangle may contain NaNs.
version(mir_stat_test_linearAlgebra)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [4, 2, double.nan, 5];
    assert(choleskyDecompose(data[].sliced(2, 2)) == [[2, 1], [0, 2]]);
}

/++
Factor a labeled covariance or precision matrix into GC-managed storage.

Params:
    metric = Square covariance or precision view. Its selected triangle must
        contain finite entries representing a positive-definite matrix.
Returns:
    A GC-managed factor of the same shape, labeled with the input's
    statistical interpretation and triangle.
Throws:
    Exception if the selected matrix is not positive definite.
+/
package(mir.stat) auto choleskyDecompose(M)(scope auto ref M metric)
    if (unfactoredMetric!M)
{
    auto result = choleskyDecompose!(M.triangle)(metric.storage.lightScope);
    return labelCovariance!(factorForm!M, M.triangle)(result);
}

/// The default covariance view produces an upper Cholesky factor.
version(mir_stat_test_linearAlgebra)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: covarianceView, CovarianceRepresentation, TrianglePolicy;
    double[4] data = [4, 2, double.nan, 5];
    auto factor = choleskyDecompose(covarianceView(data[].sliced(2, 2)));
    static assert(factor.form == CovarianceRepresentation.covarianceCholesky);
    static assert(factor.triangle == TrianglePolicy.upper);
    static immutable expected = [[2.0, 1], [0.0, 2]];
    assert(factor.storage == expected);
    static assert(!__traits(compiles, choleskyDecompose(factor)));
}

/// Pass the same factor to multivariateNormalLPDF for two observations.
version(mir_stat_test_linearAlgebra)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: covarianceView;
    import mir.stat.distribution.multivariate_normal: multivariateNormalLPDF;
    import std.math: PI, fabs, log;
    double[4] data = [4, 2, double.nan, 5];
    double[2] mean = [0, 0], x = [2, 1];
    auto factor = choleskyDecompose(covarianceView(data[].sliced(2, 2)));
    const atMean = -log(8 * double(PI));
    assert(fabs(multivariateNormalLPDF(mean[], mean[], factor) - atMean) < 1e-14);
    assert(fabs(multivariateNormalLPDF(x[], mean[], factor) - (atMean - 0.5)) < 1e-14);
}

/++
Reference-counted variant of $(LINK2 #choleskyDecompose, choleskyDecompose).
The parameters and failure behavior are the same. Storage is released with
its last owning reference. Native numeric inputs support `@safe pure @nogc`.
+/
package(mir.stat) AllocatedSlice!(Allocation.rc, Scalar!A, 2)
rcCholeskyDecompose(TrianglePolicy triangle = TrianglePolicy.upper, A)(scope auto ref A a)
    if (matrix!A)
{
    int unused;
    return factor!(Allocation.rc, triangle)(unused, a);
}

/++
Symmetric-view overload. Uses the view's selected triangle and produces the
factor in that triangle. Positive definiteness is checked by factorization,
not implied by the view. Other requirements follow the plain-slice overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.rc, Scalar!A, 2)
rcCholeskyDecompose(TrianglePolicy triangle, A)(scope auto ref const(SymmetricView!(triangle, A)) a)
    if (matrix!A)
{
    return rcCholeskyDecompose!triangle(a.storage);
}

/// A lower factor reads only the lower triangle.
version(mir_stat_test_linearAlgebra)
@safe pure @nogc unittest
{
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    import mir.ndslice.slice: sliced;
    double[4] data = [4, double.nan, 2, 5];
    static immutable expected = [[2.0, 0], [1.0, 2]];
    assert(rcCholeskyDecompose!(TrianglePolicy.lower)(data[].sliced(2, 2)) == expected);
}

/++
Factor a labeled covariance or precision matrix into reference-counted storage.

Params:
    metric = Square covariance or precision view. Its selected triangle must
        contain finite entries representing a positive-definite matrix.
Returns:
    A reference-counted factor of the same shape, labeled with the input's
    statistical interpretation and triangle.
Throws:
    Exception if the selected matrix is not positive definite.
+/
package(mir.stat) auto rcCholeskyDecompose(M)(scope auto ref M metric)
    if (unfactoredMetric!M)
{
    auto result = rcCholeskyDecompose!(M.triangle)(metric.storage.lightScope);
    return labelCovariance!(factorForm!M, M.triangle)(result);
}

/// The returned factor retains its own storage.
version(mir_stat_test_linearAlgebra)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: precisionView, TrianglePolicy, CovarianceRepresentation;
    static auto retained()
    {
        double[4] data = [4, double.nan, 2, 5];
        return rcCholeskyDecompose(precisionView!(TrianglePolicy.lower)(data[].sliced(2, 2)));
    }
    auto factor = retained();
    static assert(factor.form == CovarianceRepresentation.inverseCovarianceCholesky);
    static assert(factor.triangle == TrianglePolicy.lower);
    static immutable expected = [[2.0, 0], [1.0, 2]];
    assert(factor.storage == expected);
}

/++
Custom-allocator variant of $(LINK2 #choleskyDecompose, choleskyDecompose).
`allocator` must support `makeUninitSlice` and `dispose`. Dispose `result.field`
with the same allocator after all views are finished. Failure releases result
storage before propagating the exception. No separate scratch buffer is used.
+/
package(mir.stat) AllocatedSlice!(Allocation.custom, Scalar!A, 2)
makeCholeskyDecompose(TrianglePolicy triangle = TrianglePolicy.upper, Allocator, A)(
    auto ref Allocator allocator, scope auto ref A a)
    if (matrix!A)
{
    return factor!(Allocation.custom, triangle)(allocator, a);
}

/++
Symmetric-view overload. Uses the view's selected triangle and produces the
factor in that triangle. Positive definiteness is checked by factorization,
not implied by the view. Other requirements follow the plain-slice overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.custom, Scalar!A, 2)
makeCholeskyDecompose(TrianglePolicy triangle, A, Allocator)(
    auto ref Allocator allocator,
    scope auto ref const(SymmetricView!(triangle, A)) a)
    if (matrix!A)
{
    return makeCholeskyDecompose!triangle(allocator, a.storage);
}

/// Dispose the custom factor with its allocator.
version(mir_stat_test_linearAlgebra)
@system @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[4] data = [4, 2, double.nan, 5];
    auto result = makeCholeskyDecompose(Mallocator.instance, data[].sliced(2, 2));
    scope(exit) Mallocator.instance.dispose(result.field);
    static immutable expected = [[2.0, 1], [0.0, 2]];
    assert(result == expected);
}

/++
Factor a labeled covariance or precision matrix into custom-allocated storage.

Params:
    allocator = Allocator used for the factor and its disposal.
    metric = Square covariance or precision view. Its selected triangle must
        contain finite entries representing a positive-definite matrix.
Returns:
    A custom-allocated factor of the same shape, labeled with the input's
    statistical interpretation and triangle. Dispose `result.storage.field` with
    the same allocator after all uses of the factor.
Throws:
    Exception if the selected matrix is not positive definite. The allocation
    is released on failure.
+/
package(mir.stat) auto makeCholeskyDecompose(Allocator, M)(auto ref Allocator allocator, scope auto ref M metric)
    if (unfactoredMetric!M)
{
    auto result = makeCholeskyDecompose!(M.triangle)(allocator, metric.storage.lightScope);
    return labelCovariance!(factorForm!M, M.triangle)(result);
}

/// Release the custom factor after its last use.
version(mir_stat_test_linearAlgebra)
@system @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: covarianceView;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    double[1] data = [9];
    auto factor = makeCholeskyDecompose(Mallocator.instance, covarianceView(data[].sliced(1, 1)));
    scope(exit) Mallocator.instance.dispose(factor.storage.field);
    assert(factor.storage[0, 0] == 3);
}

/// Allocate a factor, copy and decompose the selected triangle, and release custom storage on failure.
private AllocatedSlice!(policy, Scalar!A, 2)
factor(Allocation policy, TrianglePolicy triangle, Allocator, A)(
    ref Allocator allocator, scope auto ref A a)
{
    assert(a.length!0 == a.length!1, "Cholesky requires a square matrix");
    auto result = allocate!(policy, Scalar!A)(allocator, a.shape);
    scope(failure)
    {
        static if (policy == Allocation.custom)
        {
            import std.experimental.allocator: dispose;
            allocator.dispose(result.field);
        }
    }
    choleskyDecomposeInto!triangle(a, result);
    return result;
}

/++
Copy the selected triangle of `a` to caller-owned `output` and factor it.
Both matrices must be square and have the same shape and real element type.
Input and output must not overlap; output elements must not overlap each other.
Arbitrary strides are supported. No allocation is performed on success.
On numerical failure, throws an Exception and leaves a partial factorization
in output. Input iterator exceptions propagate. Overlap is not checked.
+/
package(mir.stat) void choleskyDecomposeInto(TrianglePolicy triangle = TrianglePolicy.upper, A, C)(
    scope auto ref A a, scope auto ref C output)
    if (matrix!A && matrix!C && is(Scalar!A == Scalar!C))
{
    import mir.exception: enforce;
    enforce!"Cholesky factorization failed"(tryCholeskyDecomposeInto!triangle(a, output) == 0);
}

/++
Symmetric-view overload. Uses the view's selected triangle and produces the
factor in that triangle. Positive definiteness is checked by factorization,
not implied by the view. Other requirements follow the plain-slice overload.
+/
package(mir.stat) void choleskyDecomposeInto(TrianglePolicy triangle, A, C)(
    scope auto ref const(SymmetricView!(triangle, A)) a,
    scope auto ref C output)
    if (matrix!A)
{
    choleskyDecomposeInto!triangle(a.storage, output);
}

/// Preserve the input and overwrite a separate output buffer.
version(mir_stat_test_linearAlgebra)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [4, 2, double.nan, 5], buffer;
    auto output = buffer[].sliced(2, 2);
    choleskyDecomposeInto(data[].sliced(2, 2), output);
    static immutable expected = [[2.0, 1], [0.0, 2]];
    assert(output == expected && data[0] == 4);
}

/++
Factor a labeled covariance or precision matrix into caller-supplied storage.

Params:
    metric = Square covariance or precision view with finite selected entries.
    output = Writable matrix of the same shape and element type. Its elements
        must be disjoint from one another and from the input.
Returns:
    A factor view over `output` with the input's triangle and statistical
    interpretation. Keep borrowed output storage alive while using the factor.
    Finish using the factor before modifying or reusing `output`, including
    for another factorization attempt.
Throws:
    Exception if factorization fails. The output may contain a partial factor.
+/
package(mir.stat) auto choleskyDecomposeInto(M, C)(scope auto ref M metric, return scope auto ref C output)
    if (unfactoredMetric!M && matrix!C && is(Scalar!(typeof(M.storage)) == Scalar!C))
{
    choleskyDecomposeInto!(M.triangle)(metric.storage.lightScope, output.lightScope);
    return labelCovariance!(factorForm!M, M.triangle)(output);
}

/// The factor references the supplied output.
version(mir_stat_test_linearAlgebra)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: covarianceView;
    double[1] data = [9], buffer;
    auto factor = choleskyDecomposeInto(covarianceView(data[].sliced(1, 1)), buffer[].sliced(1, 1));
    assert(factor.storage[0, 0] == 3);
    assert(factor.storage.ptr == buffer[].ptr);
}

/++
Factor a matrix into caller-owned storage, preserving the source on success and failure.

Params:
    triangle = Logical triangle to read and to store the factor in, upper by default.
    a = Square floating-point input ndslice. The selected entries must be finite.
        Read-only inputs are supported.
    output = Writable ndslice of the same shape and element type. Its elements
        must be disjoint from one another and from the input. On success the
        selected triangle holds the factor and the other triangle is zero.
        On failure output may contain a partial factorization.

Returns:
    Zero on success, including a matrix of order zero. A positive value is
    the one-based pivot position reporting numerical failure. Only use
    output as a factor after a zero result.

Throws:
    Exceptions from user-defined iterators propagate.
+/
package(mir.stat) size_t tryCholeskyDecomposeInto(TrianglePolicy triangle = TrianglePolicy.upper, A, C)(
    scope auto ref A a, scope auto ref C output)
    if (matrix!A && matrix!C && is(Scalar!A == Scalar!C))
{
    assert(a.length!0 == a.length!1, "Cholesky requires a square matrix");
    assert(a.shape == output.shape, "Incorrect Cholesky output shape");
    foreach (i; 0 .. a.length!0)
        foreach (j; 0 .. a.length!1)
            if (triangle == TrianglePolicy.upper ? j >= i : j <= i)
                output[i, j] = a[i, j];
    return tryCholeskyDecomposeInPlace!triangle(output);
}

/// Prepare a lower factor from a read-only covariance matrix.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    const double[4] covariance = [4, double.nan, 2, 5];
    double[4] storage;
    auto factor = storage[].sliced(2, 2);
    const failedPivot = tryCholeskyDecomposeInto!(TrianglePolicy.lower)(
        covariance[].sliced(2, 2), factor);
    assert(failedPivot == 0);
    assert(storage == [2, 0, 1, 2]);
}

/// Outcome of factoring a labeled matrix into caller-supplied storage.
package(mir.stat) struct CholeskyFactorResult(F)
{
    import std.typecons: Nullable;
    /// Zero on success, otherwise the one-based index of the first failing pivot.
    size_t failedPivot;
    /// The labeled factor on success, including order zero. Null on failure.
    Nullable!F factor;
}

/++
Attempt to factor a labeled covariance or precision matrix into caller-supplied storage.
Native numeric slices support `nothrow @nogc`.

Params:
    metric = Square covariance or precision view with finite selected entries.
    output = Writable matrix of the same shape and element type. Its elements
        must be disjoint from one another and from the input. A failed attempt
        may overwrite part of the output.
Returns:
    A $(LREF CholeskyFactorResult) containing either a factor over `output`
    or the one-based failed pivot. Keep borrowed output storage alive while
    using the factor. Finish using the factor before modifying or reusing
    `output`, including for another factorization attempt.
Throws:
    Exceptions from user-defined iterators propagate.
+/
package(mir.stat) auto tryCholeskyDecomposeInto(M, C)(scope auto ref M metric, return scope auto ref C output)
    if (unfactoredMetric!M && matrix!C && is(Scalar!(typeof(M.storage)) == Scalar!C))
{
    alias F = typeof(labelCovariance!(factorForm!M, M.triangle)(output));
    auto pivot = tryCholeskyDecomposeInto!(M.triangle)(metric.storage.lightScope, output.lightScope);
    if (pivot)
        return CholeskyFactorResult!F(pivot);
    import std.typecons: Nullable;
    return CholeskyFactorResult!F(0, Nullable!F(labelCovariance!(factorForm!M, M.triangle)(output)));
}

/// Inspect the lower precision factor on success and the failed pivot for a singular matrix.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: CovarianceRepresentation, precisionView, TrianglePolicy;
    double[4] data = [4, double.nan, 2, 2], buffer;
    auto metric = precisionView!(TrianglePolicy.lower)(data[].sliced(2, 2));
    auto output = buffer[].sliced(2, 2);
    auto result = tryCholeskyDecomposeInto(metric, output);
    assert(result.failedPivot == 0 && !result.factor.isNull);
    static assert(result.factor.get.form == CovarianceRepresentation.inverseCovarianceCholesky);
    static assert(result.factor.get.triangle == TrianglePolicy.lower);
    static immutable expected = [[2.0, 0], [1.0, 1]];
    assert(result.factor.get.storage == expected);

    data[3] = 1;
    auto failure = tryCholeskyDecomposeInto(metric, output);
    assert(failure.failedPivot == 2 && failure.factor.isNull);
}

/// Pass the prepared precision factor to multivariateNormalLPDFWithWorkspace.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: precisionView, TrianglePolicy;
    import mir.stat.distribution.multivariate_normal: multivariateNormalLPDFWithWorkspace;
    import std.math: fabs, log, PI;
    double[4] data = [4, double.nan, 2, 2], buffer;
    double[2] x = [1, 1], mean = [0, 0], scratch;
    auto metric = precisionView!(TrianglePolicy.lower)(data[].sliced(2, 2));
    auto output = buffer[].sliced(2, 2);
    auto result = tryCholeskyDecomposeInto(metric, output);
    assert(result.failedPivot == 0 && !result.factor.isNull);
    auto logDensity = multivariateNormalLPDFWithWorkspace(x[], mean[], result.factor.get, scratch[]);
    assert(fabs(logDensity + log(double(PI)) + 5) < 1e-14);
}

version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.covariance_views: covarianceView;
    double[] empty;
    auto zero = tryCholeskyDecomposeInto(covarianceView(empty.sliced(0, 0)), empty.sliced(0, 0));
    assert(zero.failedPivot == 0 && !zero.factor.isNull);

    import mir.stat.distribution.multivariate_normal: multivariateNormalLPDFBatchWithWorkspace;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    const double[1] covariance = [4], mean = [1];
    double[1] storage;
    double[2] x = [1, 3], values, scratch;
    auto result = tryCholeskyDecomposeInto(covarianceView(covariance[].sliced(1, 1)), storage[].sliced(1, 1));
    multivariateNormalLPDFBatchWithWorkspace(
        x[].sliced(1, 2), mean[], result.factor.get, values[], scratch[].sliced(1, 2));
    foreach (i; 0 .. x.length)
        assert(fabs(values[i] - normalLPDF(x[i], mean[0], 2.0)) < 1e-14);

    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        @safe auto escape()
        {
            double[1] input = [1], buffer;
            return tryCholeskyDecomposeInto(covarianceView(input[].sliced(1, 1)), buffer[].sliced(1, 1));
        }
    }));
}

version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: strided;
    import std.math: isNaN;
    double[4] data = [4, 2, double.nan, 1];
    auto input = data[].sliced(2, 2);
    double[16] storage;
    storage[] = -1;
    auto output = storage[].sliced(4, 4).strided!(0, 1)(2, 2);
    assert(tryCholeskyDecomposeInto(input, output) == 2);
    assert(data[0] == 4 && data[1] == 2 && isNaN(data[2]) && data[3] == 1);
    data[3] = 5;
    assert(tryCholeskyDecomposeInto(input, output) == 0);
    static immutable expected = [[2, 1], [0, 2]];
    assert(output == expected);
    assert(storage[1] == -1 && storage[4] == -1);
    auto empty = data[0 .. 0].sliced(0, 0);
    assert(tryCholeskyDecomposeInto(empty, empty) == 0);
    assert(tryCholeskyDecomposeInPlace(empty) == 0);
    const double[4] readOnlyData = [1, 0, 0, 1];
    auto readOnly = readOnlyData[].sliced(2, 2);
    static assert(!__traits(compiles, tryCholeskyDecomposeInPlace(readOnly)));
    static assert(!__traits(compiles, tryCholeskyDecomposeInto(input, readOnly)));

    float[4] floatData;
    auto floatInput = floatData[].sliced(2, 2);
    static assert(!__traits(compiles, tryCholeskyDecomposeInto(floatInput, output)));
}

/++
Factor writable storage in place without allocating. Returns zero on success,
or the one-based failed pivot index on numerical failure (including a nonfinite
computed factor). The matrix must be square, its selected entries finite, and
its elements nonoverlapping. General strides are supported. Preconditions use
assertions. Native inputs support `@safe pure nothrow @nogc`.

Success zeros the unused triangle. Failure leaves a partial factorization;
its precise contents depend on the backend and must not be used as a factor.
Only the selected triangle is read; no symmetry check is performed.
+/
package(mir.stat) size_t tryCholeskyDecomposeInPlace(TrianglePolicy triangle = TrianglePolicy.upper, A)(scope auto ref A a)
    if (matrix!A)
{
    import std.math: isFinite, sqrt;
    static assert(triangle == TrianglePolicy.upper || triangle == TrianglePolicy.lower);
    assert(a.length!0 == a.length!1, "Cholesky requires a square matrix");
    const n = a.length!0;
    if (!n) return 0;
    foreach (i; 0 .. n)
        foreach (j; 0 .. n)
            if (triangle == TrianglePolicy.upper ? j >= i : j <= i)
                assert(isFinite(a[i, j]), "Cholesky input must be finite");
    bool nativeDone;
    static if (hasLapack && nativeSlice!A &&
        (is(Scalar!A == float) || is(Scalar!A == double)))
    {
        import mir.lapack: potrf, lapackint;
        import mir.ndslice.topology: universal, assumeCanonical;
        import mir.ndslice.dynamic: transposed;
        if (n <= lapackint.max && a._stride!0 > 0 && a._stride!1 > 0 &&
            a._stride!0 <= lapackint.max && a._stride!1 <= lapackint.max &&
            ((a._stride!1 == 1 && a._stride!0 >= n) ||
             (a._stride!0 == 1 && a._stride!1 >= n)))
        {
            auto storage = a.lightScope.universal;
            bool rowMajor = a._stride!1 == 1;
            if (!rowMajor) storage = storage.transposed;
            // mir.lapack exposes Fortran column-major storage, so a row-major
            // logical view requires the opposite triangle.
            char uplo = (triangle == TrianglePolicy.upper) != rowMajor ? 'U' : 'L';
            auto info = potrf(uplo, storage.assumeCanonical);
            if (info) return info;
            nativeDone = true;
        }
    }
    if (!nativeDone)
    {
        foreach (j; 0 .. n)
        {
            auto pivot = a[j, j];
            foreach (k; 0 .. j)
            {
                auto value = triangle == TrianglePolicy.upper ? a[k, j] : a[j, k];
                pivot -= value * value;
            }
            if (!(pivot > 0) || !isFinite(pivot)) return j + 1;
            a[j, j] = sqrt(pivot);
            foreach (i; j + 1 .. n)
            {
                auto value = triangle == TrianglePolicy.upper ? a[j, i] : a[i, j];
                foreach (k; 0 .. j)
                    static if (triangle == TrianglePolicy.upper)
                        value -= a[k, j] * a[k, i];
                    else
                        value -= a[j, k] * a[i, k];
                static if (triangle == TrianglePolicy.upper) a[j, i] = value / a[j, j];
                else a[i, j] = value / a[j, j];
            }
        }
    }
    // Never report success for a nonfinite computed factor, even if the native
    // backend returned success after intermediate overflow.
    foreach (i; 0 .. n)
        foreach (j; 0 .. n)
            if (triangle == TrianglePolicy.upper ? j >= i : j <= i)
            {
                if (!isFinite(a[i, j])) return (i > j ? i : j) + 1;
            }
    foreach (i; 0 .. n)
        foreach (j; 0 .. n)
            if (triangle == TrianglePolicy.upper ? j < i : j > i)
                a[i, j] = 0;
    return 0;
}

/// A singular matrix reports the first failed leading minor.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [1, 1, double.nan, 1];
    auto a = data[].sliced(2, 2);
    assert(tryCholeskyDecomposeInPlace(a) == 2);
}

/++
Throwing variant of $(LINK2 #tryCholeskyDecomposeInPlace, tryCholeskyDecomposeInPlace).
The same preconditions and partial-output rules apply. No allocation is
performed on success; an Exception reports numerical failure.
+/
package(mir.stat) void choleskyDecomposeInPlace(TrianglePolicy triangle = TrianglePolicy.upper, A)(scope auto ref A a)
    if (matrix!A)
{
    import mir.exception: enforce;
    enforce!"Cholesky factorization failed"(tryCholeskyDecomposeInPlace!triangle(a) == 0);
}

/// Reuse writable storage for the factor.
version(mir_stat_test_linearAlgebra)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [4, 2, double.nan, 5];
    auto a = data[].sliced(2, 2);
    choleskyDecomposeInPlace(a);
    static immutable expected = [[2.0, 1], [0.0, 2]];
    assert(a == expected);
}

version(mir_stat_test_linearAlgebra)
{
    private import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double, real))
    static foreach (triangle; [TrianglePolicy.upper, TrianglePolicy.lower])
    @safe pure @nogc unittest
    {
        import std.math: fabs;
        import mir.ndslice.slice: sliced;
        import mir.ndslice.topology: universal, map;
        import mir.ndslice.dynamic: transposed, strided, reversed;
        import mir.ndslice.allocation: mininitRcslice;
        import mir.stat.internal.linearAlgebra.products: rcMtimes;

        T[9] data = [4, 2, 2, 2, 10, 4, 2, 4, 6];
        auto a = data[].sliced(3, 3);
        foreach (i; 0 .. 3) foreach (j; 0 .. 3)
            if (triangle == TrianglePolicy.upper ? j < i : j > i) a[i,j] = T.nan;
        auto factor = rcCholeskyDecompose!triangle(a);
        auto ft = factor.universal.transposed;
        static if (triangle == TrianglePolicy.upper) auto reconstructed = rcMtimes(ft, factor);
        else auto reconstructed = rcMtimes(factor, ft);
        static immutable expected = [[4,2,2],[2,10,4],[2,4,6]];
        foreach (i; 0 .. 3) foreach (j; 0 .. 3)
            assert(fabs(reconstructed[i,j] - expected[i][j]) <= 32 * T.epsilon);
        // General-stride output forces the native D kernel; transposed/padded
        // output exercises the optional native storage conversion separately.
        T[36] buffer;
        auto general = buffer[].sliced(6, 6).strided!(0,1)(2,2);
        choleskyDecomposeInto!triangle(a, general);
        assert(general == factor);
        auto backward = general.reversed!(0,1);
        choleskyDecomposeInto!triangle(a, backward);
        assert(backward == factor);
        T[15] padded;
        auto output = padded[].sliced(3,5)[0..3,0..3].universal.transposed;
        choleskyDecomposeInto!triangle(a, output);
        assert(output == factor);
        auto computed = a.map!((T value) { assert(value == value); return value; });
        assert(rcCholeskyDecompose!triangle(computed) == factor);
        auto inputOwner = mininitRcslice!T(3, 3);
        inputOwner[] = a;
        const ownedInput = inputOwner;
        assert(rcCholeskyDecompose!triangle(ownedInput) == factor);
        auto empty = mininitRcslice!T(0, 0);
        assert(tryCholeskyDecomposeInPlace!triangle(empty) == 0);
        assert(rcCholeskyDecompose!triangle(empty).shape == [0,0]);
        T[1] singleton = [9];
        auto one = singleton[].sliced(1,1);
        assert(tryCholeskyDecomposeInPlace!triangle(one) == 0 && singleton[0] == 3);
        T[4] indefinite = [1,2,2,1];
        auto bad = indefinite[].sliced(2,2);
        assert(tryCholeskyDecomposeInPlace!triangle(bad) == 2);
        T[1] zero = [0];
        auto z = zero[].sliced(1,1);
        assert(tryCholeskyDecomposeInPlace!triangle(z) == 1);
        zero[0] = -1;
        assert(tryCholeskyDecomposeInPlace!triangle(z) == 1);
        T[4] overflow = [T.min_normal, T.max / 2, T.max / 2, 1];
        auto overflowInput = overflow[].sliced(2, 2);
        assert(tryCholeskyDecomposeInPlace!triangle(overflowInput) != 0);
        T[4] fractional = [T(2), T(0.3), T(0.3), T(1.7)];
        auto fractionalInput = fractional[].sliced(2, 2);
        auto f = rcCholeskyDecompose!triangle(fractionalInput);
        static if (triangle == TrianglePolicy.upper)
            auto reconstruction = rcMtimes(f.universal.transposed, f);
        else
            auto reconstruction = rcMtimes(f, f.universal.transposed);
        foreach (i; 0 .. 2) foreach (j; 0 .. 2)
            assert(fabs(reconstruction[i, j] - fractionalInput[i, j]) < 64 * T.epsilon);
        // Small and large positive scales remain representable.
        foreach (scale; [T.min_normal, T.max / 4])
        {
            singleton[0] = scale;
            assert(tryCholeskyDecomposeInPlace!triangle(one) == 0);
            assert(fabs(singleton[0] * singleton[0] / scale - 1) < 16 * T.epsilon);
        }
    }
}

version(mir_stat_test_linearAlgebra)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    import std.exception: assertThrown;
    import core.exception: AssertError;
    struct CountingAllocator
    {
        size_t allocations, releases;
        /// Allocate test storage while counting allocation attempts.
        void[] allocate(size_t bytes) { ++allocations; return Mallocator.instance.allocate(bytes); }
        /// Release test storage while counting releases.
        bool deallocate(void[] memory) { ++releases; return Mallocator.instance.deallocate(memory); }
    }
    CountingAllocator allocator;
    double[4] data = [4,2,double.nan,5];
    auto a = data[].sliced(2,2);
    auto result = makeCholeskyDecompose(allocator, a);
    assert(result == [[2,1],[0,2]]);
    allocator.dispose(result.field);
    import mir.stat.covariance_views: precisionView;
    {
        CountingAllocator typedAllocator;
        double[4] indefinite = [1, 2, double.nan, 1];
        assertThrown!Exception(makeCholeskyDecompose(typedAllocator, precisionView(indefinite[].sliced(2, 2))));
        assert(typedAllocator.allocations == 1 && typedAllocator.releases == 1);
    }
    data[] = [1,2,double.nan,1];
    assertThrown!Exception(makeCholeskyDecompose(allocator, a));
    assert(allocator.allocations == 2 && allocator.releases == 2);
    auto failure = new Exception("input failed");
    /// Throw the test exception to verify cleanup after an input iterator fails.
    double fail(double value) { throw failure; }
    assertThrown!Exception(makeCholeskyDecompose(allocator, a.map!fail));
    assert(allocator.allocations == 3 && allocator.releases == 3);
    auto nonsquare = data[].sliced(1,4);
    assertThrown!AssertError(makeCholeskyDecompose(allocator, nonsquare));
    assert(allocator.allocations == 3);
    double[1] invalid = [double.infinity];
    auto nonfinite = invalid[].sliced(1,1);
    assertThrown!AssertError(tryCholeskyDecomposeInPlace(nonfinite));
    invalid[0] = double.nan;
    assertThrown!AssertError(tryCholeskyDecomposeInPlace(nonfinite));
    double[4] outData;
    auto output = outData[].sliced(1,4);
    assertThrown!AssertError(choleskyDecomposeInto(a, output));
}


/// Whether an input is a real floating-point vector or matrix.
private enum rightHandSide(B) = numericSlice!B && isFloatingPoint!(Scalar!B);

/++
Solve `A * X = B` using an existing Cholesky factor, returning GC storage.
Params:
    triangle = TrianglePolicy containing the factor, interpreted in its logical view.
    factor = Square real factor from a successful Cholesky decomposition with
        the same triangle. Upper factors represent `A = U.transpose * U`;
        lower factors represent `A = L * L.transpose`.
    b = Vector or matrix with the same element type and row count as the factor.
        Each matrix column is a separate right-hand side.
Returns:
    A solution with the shape and element type of `b`. Neither input is modified.

The factor is reused without copying, inversion, or rechecking positive
definiteness. Its unused triangle is never read. Invalid factors violate the
preconditions; nonfinite right-hand sides propagate through the arithmetic.
General strides and computed inputs are supported. Empty systems and matrices
with zero right-hand sides return empty results. Shape checks use assertions.
+/
package(mir.stat) AllocatedSlice!(Allocation.gc, Scalar!A, B.N)
choleskySolve(TrianglePolicy triangle = TrianglePolicy.upper, A, B)(
    scope auto ref A factor, scope auto ref B b)
    if (matrix!A && rightHandSide!B && is(Scalar!A == Scalar!B))
{
    int unused;
    return solve!(Allocation.gc, triangle)(unused, factor, b);
}

/// Factor once and solve without forming an inverse.
version(mir_stat_test_linearAlgebra)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [4, 2, double.nan, 5];
    double[2] rhs = [8, 12];
    auto factor = choleskyDecompose(data[].sliced(2, 2));
    assert(choleskySolve(factor, rhs[].sliced) == [1, 2]);
}

/++
Reference-counted variant of $(LINK2 #choleskySolve, choleskySolve).
Parameters and preconditions are the same. The owning solution releases its
storage with the last owning reference. Native inputs support
`@safe pure nothrow @nogc` calls.
+/
package(mir.stat) AllocatedSlice!(Allocation.rc, Scalar!A, B.N)
rcCholeskySolve(TrianglePolicy triangle = TrianglePolicy.upper, A, B)(
    scope auto ref A factor, scope auto ref B b)
    if (matrix!A && rightHandSide!B && is(Scalar!A == Scalar!B))
{
    int unused;
    return solve!(Allocation.rc, triangle)(unused, factor, b);
}

/// Multiple right-hand sides occupy columns.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [2, 1, double.nan, 2], rhs = [8, 4, 12, 2];
    auto result = rcCholeskySolve(data[].sliced(2, 2), rhs[].sliced(2, 2));
    static immutable expected = [[1.0, 1], [2.0, 0]];
    assert(result == expected);
}

/++
Custom-allocator variant of $(LINK2 #choleskySolve, choleskySolve).
`allocator` must support `makeUninitSlice` and `dispose`. Dispose `result.field`
with the same allocator after all solution views are finished. Exceptions from
input iterators release the allocated solution before propagating. No factor
copy or separate scratch allocation is needed.
+/
package(mir.stat) AllocatedSlice!(Allocation.custom, Scalar!A, B.N)
makeCholeskySolve(TrianglePolicy triangle = TrianglePolicy.upper, Allocator, A, B)(
    auto ref Allocator allocator, scope auto ref A factor, scope auto ref B b)
    if (matrix!A && rightHandSide!B && is(Scalar!A == Scalar!B))
{
    return solve!(Allocation.custom, triangle)(allocator, factor, b);
}

/// Choose ownership of the solution independently of the factor.
version(mir_stat_test_linearAlgebra)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[4] data = [2, 1, double.nan, 2];
    double[2] rhs = [8, 12];
    auto result = makeCholeskySolve(Mallocator.instance, data[].sliced(2, 2), rhs[].sliced);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [1, 2]);
}

/// Assert a square factor and a matching right-hand-side row count.
private void checkSolve(A, B)(scope auto ref A factor, scope auto ref B b)
{
    assert(factor.length!0 == factor.length!1, "Cholesky factor must be square");
    assert(factor.length!0 == b.length!0, "Incompatible Cholesky solve dimensions");
}

/// Allocate the solution and release custom storage if copying or substitution throws.
private AllocatedSlice!(policy, Scalar!A, B.N)
solve(Allocation policy, TrianglePolicy triangle, Allocator, A, B)(
    ref Allocator allocator, scope auto ref A factor, scope auto ref B b)
{
    checkSolve(factor, b);
    auto result = allocate!(policy, Scalar!A)(allocator, b.shape);
    scope(failure)
    {
        static if (policy == Allocation.custom)
        {
            import std.experimental.allocator: dispose;
            allocator.dispose(result.field);
        }
    }
    choleskySolveInto!triangle(factor, b, result);
    return result;
}

/++
Write the solution of $(LINK2 #choleskySolve, choleskySolve) into caller storage.
`output` must have the same shape and element type as `b`. Its elements must
not overlap each other or the factor. Output may be exactly the same logical
view as `b`; all other overlap with `b` is forbidden. Overlap is not checked.

Every output element is overwritten. No allocation is performed. Arbitrary
strides are supported. An input iterator exception may leave partial output.
+/
package(mir.stat) void choleskySolveInto(TrianglePolicy triangle = TrianglePolicy.upper, A, B, C)(
    scope auto ref A factor, scope auto ref B b, scope auto ref C output)
    if (matrix!A && rightHandSide!B && rightHandSide!C && B.N == C.N &&
        is(Scalar!A == Scalar!B) && is(Scalar!A == Scalar!C))
{
    checkSolve(factor, b);
    assert(b.shape == output.shape, "Incorrect Cholesky solution shape");
    static if (B.N == 1)
        foreach (i; 0 .. b.length) output[i] = b[i];
    else
    {
        if (output._stride!0 == 1 && output._stride!1 != 1)
            foreach (j; 0 .. b.length!1) foreach (i; 0 .. b.length!0)
                output[i, j] = b[i, j];
        else
            foreach (i; 0 .. b.length!0) foreach (j; 0 .. b.length!1)
                output[i, j] = b[i, j];
    }
    choleskySolveInPlace!triangle(factor, output);
}

/// Exact aliasing of the right-hand side and output is supported.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] data = [2, 1, double.nan, 2];
    double[2] rhs = [8, 12];
    auto b = rhs[].sliced;
    choleskySolveInto(data[].sliced(2, 2), b, b);
    assert(rhs == [1, 2]);
}

/++
Overwrite vector or matrix `x` with the solution using a read-only Cholesky
factor. Factor requirements follow $(LINK2 #choleskySolve, choleskySolve).
The row count and element type must match the factor. Output elements must
not overlap one another or the factor. No allocation is performed.

Compatible native layouts use two BLAS triangular solves when available;
other layouts and computed factors use built-in forward/back substitution.
Native inputs support `@safe pure nothrow @nogc` calls. Computed iterators may
throw and leave partial output. Backend and summation order affect rounding.
+/
package(mir.stat) void choleskySolveInPlace(TrianglePolicy triangle = TrianglePolicy.upper, A, X)(
    scope auto ref A factor, scope auto ref X x)
    if (matrix!A && rightHandSide!X && is(Scalar!A == Scalar!X))
{
    static assert(triangle == TrianglePolicy.upper || triangle == TrianglePolicy.lower);
    checkSolve(factor, x);
    if (!x.length!0) return;
    static if (X.N == 2)
        if (!x.length!1) return;
    static if (hasBlas && nativeSlice!A && nativeSlice!X &&
        (is(Scalar!A == float) || is(Scalar!A == double)))
    {
        static if (X.N == 1) bool nativeOutput = blasVector(x);
        else bool nativeOutput = blasMatrix(x);
        if (blasMatrix(factor) && nativeOutput)
        {
            import mir.blas: trsm, trsv, Side, Uplo;
            import cblas: Diag;
            import mir.ndslice.topology: universal;
            import mir.ndslice.dynamic: transposed;
            auto a = factor.lightScope.lightConst.universal;
            auto xt = x.lightScope;
            static if (triangle == TrianglePolicy.upper)
            {
                auto lower = a.transposed;
                auto upper = a;
            }
            else
            {
                auto lower = a;
                auto upper = a.transposed;
            }
            static if (X.N == 1)
            {
                trsv(Uplo.Lower, Diag.NonUnit, lower, xt);
                trsv(Uplo.Upper, Diag.NonUnit, upper, xt);
            }
            else
            {
                trsm(Side.Left, Uplo.Lower, Diag.NonUnit, Scalar!A(1), lower, xt);
                trsm(Side.Left, Uplo.Upper, Diag.NonUnit, Scalar!A(1), upper, xt);
            }
            return;
        }
    }
    static if (X.N == 1)
        solveVector!triangle(factor, x);
    else
        foreach (j; 0 .. x.length!1)
        {
            auto column = x[0 .. $, j];
            solveVector!triangle(factor, column);
        }
}

/// Lower factors use the same solve API with an explicit triangle.
version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    import mir.ndslice.slice: sliced;
    double[4] data = [2, double.nan, 1, 2];
    double[2] rhs = [8, 12];
    auto b = rhs[].sliced;
    choleskySolveInPlace!(TrianglePolicy.lower)(data[].sliced(2, 2), b);
    assert(rhs == [1, 2]);
}

/// Solve one right-hand side by forward and backward substitution using the selected factor triangle.
private void solveVector(TrianglePolicy triangle, A, X)(scope auto ref A factor, scope auto ref X x)
{
    foreach (i; 0 .. x.length)
    {
        auto value = x[i];
        foreach (k; 0 .. i)
            static if (triangle == TrianglePolicy.upper) value -= factor[k, i] * x[k];
            else value -= factor[i, k] * x[k];
        x[i] = value / factor[i, i];
    }
    foreach_reverse (i; 0 .. x.length)
    {
        auto value = x[i];
        foreach (k; i + 1 .. x.length)
            static if (triangle == TrianglePolicy.upper) value -= factor[i, k] * x[k];
            else value -= factor[k, i] * x[k];
        x[i] = value / factor[i, i];
    }
}

version(mir_stat_test_linearAlgebra)
{
    private import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double, real))
    static foreach (triangle; [TrianglePolicy.upper, TrianglePolicy.lower])
    @safe pure nothrow @nogc unittest
    {
        import std.math: fabs;
        import mir.ndslice.slice: sliced;
        import mir.ndslice.topology: universal, map;
        import mir.ndslice.dynamic: transposed, strided, reversed;
        import mir.ndslice.allocation: mininitRcslice;

        foreach (transposedFactor; [false, true])
        foreach (transposedOutput; [false, true])
        {
            T[15] factorData = T(-99);
            auto factor = factorData[].sliced(3,5)[0..3,0..3].universal;
            if (transposedFactor) factor = factor.transposed;
            static immutable upper = [[2,1,1],[0,3,1],[0,0,2]];
            foreach (i; 0 .. 3) foreach (j; 0 .. 3)
                factor[i,j] = (triangle == TrianglePolicy.upper ? j >= i : j <= i)
                    ? T(triangle == TrianglePolicy.upper ? upper[i][j] : upper[j][i]) : T.nan;
            // Independent dense matrix and known solutions determine the RHS.
            static immutable dense = [[4,2,2],[2,10,4],[2,4,6]];
            T[6] answers = [T(0.3), T(-2), T(0.5), T(3), T(-1), T(0.7)];
            T[6] rhsData;
            auto rhs = rhsData[].sliced(3,2);
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
            {
                T sum = 0;
                foreach (k; 0 .. 3) sum += dense[i][k] * answers[k*2+j];
                rhs[i,j] = sum;
            }
            T[15] storage = T(-99);
            auto output = storage[].sliced(3,5)
                [0..(transposedOutput ? 2 : 3),0..(transposedOutput ? 3 : 2)].universal;
            if (transposedOutput) output = output.transposed;
            choleskySolveInto!triangle(factor.lightConst, rhs, output);
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
                assert(fabs(output[i,j] - answers[i*2+j]) < 64 * T.epsilon);
            // Check A*X-B separately, using the original RHS.
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
            {
                T residual = -rhs[i,j];
                foreach (k; 0 .. 3) residual += dense[i][k] * output[k,j];
                assert(fabs(residual) < 256 * T.epsilon);
            }
            foreach (i; 0 .. 3) foreach (j; 0 .. 5)
                if (i >= (transposedOutput ? 2 : 3) || j >= (transposedOutput ? 3 : 2))
                    assert(storage[i*5+j] == T(-99));
            auto rc = rcCholeskySolve!triangle(factor.lightConst, rhs);
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
                assert(fabs(rc[i,j] - output[i,j]) < 64 * T.epsilon);
            // General output strides and reversed vectors select the native D path.
            T[24] generalStorage = T(-99);
            auto general = generalStorage[].sliced(6,4).strided!(0,1)(2,2);
            choleskySolveInto!triangle(factor, rhs, general);
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
                assert(fabs(general[i,j] - answers[i*2+j]) < 64 * T.epsilon);
            auto vector = rhs[0..$,0];
            T[6] vectorStorage;
            auto reversedOutput = vectorStorage[].sliced.universal.strided(2).reversed;
            choleskySolveInto!triangle(factor, vector, reversedOutput);
            foreach (i; 0 .. 3)
                assert(fabs(reversedOutput[i] - answers[i*2]) < 64 * T.epsilon);
            auto vectorResult = rcCholeskySolve!triangle(factor, vector);
            foreach (i; 0 .. 3)
                assert(fabs(vectorResult[i] - answers[i*2]) < 64 * T.epsilon);
            // Computed factors must never evaluate the unselected NaNs.
            auto computed = factor.map!((T value) { assert(value == value); return value; });
            auto mapped = rcCholeskySolve!triangle(computed, rhs);
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
                assert(fabs(mapped[i,j] - answers[i*2+j]) < 64 * T.epsilon);
            auto owner = mininitRcslice!T(3,3);
            owner[] = factor;
            const constOwner = owner;
            auto ownedResult = rcCholeskySolve!triangle(constOwner, rhs);
            foreach (i; 0 .. 3) foreach (j; 0 .. 2)
                assert(fabs(ownedResult[i,j] - answers[i*2+j]) < 64 * T.epsilon);
            auto noColumns = mininitRcslice!T(3,0);
            assert(rcCholeskySolve!triangle(factor, noColumns).shape == [3,0]);
            foreach (i; 0 .. 3) foreach (j; 0 .. 3)
                if (triangle == TrianglePolicy.upper ? j >= i : j <= i)
                    assert(factor[i,j] == T(triangle == TrianglePolicy.upper ? upper[i][j] : upper[j][i]));
        }
        auto empty = mininitRcslice!T(0,0);
        auto noRows = mininitRcslice!T(0,2);
        auto emptyVector = mininitRcslice!T(0);
        assert(rcCholeskySolve!triangle(empty, noRows).shape == [0,2]);
        assert(rcCholeskySolve!triangle(empty, emptyVector).length == 0);
    }
}

version(mir_stat_test_linearAlgebra)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    import std.exception: assertThrown;
    import core.exception: AssertError;
    struct CountingAllocator
    {
        size_t allocations, releases;
        /// Allocate test storage while counting allocation attempts.
        void[] allocate(size_t bytes) { ++allocations; return Mallocator.instance.allocate(bytes); }
        /// Release test storage while counting releases.
        bool deallocate(void[] memory) { ++releases; return Mallocator.instance.deallocate(memory); }
    }
    CountingAllocator allocator;
    double[4] factorData = [2,1,double.nan,2];
    double[2] rhsData = [8,12];
    auto factor = factorData[].sliced(2,2);
    auto rhs = rhsData[].sliced;
    auto custom = makeCholeskySolve(allocator, factor, rhs);
    assert(custom == [1,2]);
    allocator.dispose(custom.field);
    auto failure = new Exception("input failed");
    /// Throw the test exception to verify cleanup after an input iterator fails.
    double fail(double value) { throw failure; }
    assertThrown!Exception(makeCholeskySolve(allocator, factor.map!fail, rhs));
    assertThrown!Exception(makeCholeskySolve(allocator, factor, rhs.map!fail));
    assert(allocator.allocations == 3 && allocator.releases == 3);
    auto wrongFactor = factorData[].sliced(1,4);
    assertThrown!AssertError(makeCholeskySolve(allocator, wrongFactor, rhs));
    auto wrongRhs = rhs[0..1];
    assertThrown!AssertError(makeCholeskySolve(allocator, factor, wrongRhs));
    assert(allocator.allocations == 3);
    assertThrown!AssertError(choleskySolveInto(factor, rhs, wrongRhs));
}



/++
Diagonal factorization with gc result ownership.
Uses only the stored diagonal. The dense result has square roots on the diagonal and zeros elsewhere.
Contracts and custom disposal follow the ordinary choleskyDecompose overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.gc, Scalar!D, 2)
choleskyDecompose(TrianglePolicy triangle = TrianglePolicy.upper, D)(
    scope auto ref const(DiagonalView!D) a)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D))
{
    int allocator;

    auto result = allocate!(Allocation.gc, Scalar!D)(allocator, a.shape);

    choleskyDecomposeInto!triangle(a,result);
    return result;
}

/++
Diagonal factor solve with gc result ownership.
Uses only the stored diagonal. Two divisions avoid forming the squared factor diagonal.
Contracts and custom disposal follow the ordinary choleskySolve overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.gc, Scalar!D, B.N)
choleskySolve(TrianglePolicy triangle = TrianglePolicy.upper, D,B)(
    scope auto ref const(DiagonalView!D) a, scope auto ref B b)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D) && rightHandSide!B && is(Scalar!D == Scalar!B))
{
    int allocator;
    assert(a.length!0 == b.length!0);
    auto result = allocate!(Allocation.gc, Scalar!D)(allocator, b.shape);

    choleskySolveInto!triangle(a,b,result);
    return result;
}

/++
Diagonal factorization with rc result ownership.
Uses only the stored diagonal. The dense result has square roots on the diagonal and zeros elsewhere.
Contracts and custom disposal follow the ordinary rcCholeskyDecompose overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.rc, Scalar!D, 2)
rcCholeskyDecompose(TrianglePolicy triangle = TrianglePolicy.upper, D)(
    scope auto ref const(DiagonalView!D) a)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D))
{
    int allocator;

    auto result = allocate!(Allocation.rc, Scalar!D)(allocator, a.shape);

    choleskyDecomposeInto!triangle(a,result);
    return result;
}

/++
Diagonal factor solve with rc result ownership.
Uses only the stored diagonal. Two divisions avoid forming the squared factor diagonal.
Contracts and custom disposal follow the ordinary rcCholeskySolve overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.rc, Scalar!D, B.N)
rcCholeskySolve(TrianglePolicy triangle = TrianglePolicy.upper, D,B)(
    scope auto ref const(DiagonalView!D) a, scope auto ref B b)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D) && rightHandSide!B && is(Scalar!D == Scalar!B))
{
    int allocator;
    assert(a.length!0 == b.length!0);
    auto result = allocate!(Allocation.rc, Scalar!D)(allocator, b.shape);

    choleskySolveInto!triangle(a,b,result);
    return result;
}

/++
Diagonal factorization with custom result ownership.
Uses only the stored diagonal. The dense result has square roots on the diagonal and zeros elsewhere.
Contracts and custom disposal follow the ordinary makeCholeskyDecompose overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.custom, Scalar!D, 2)
makeCholeskyDecompose(TrianglePolicy triangle = TrianglePolicy.upper, D,Allocator)(
    auto ref Allocator allocator, scope auto ref const(DiagonalView!D) a)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D))
{


    auto result = allocate!(Allocation.custom, Scalar!D)(allocator, a.shape);
    scope(failure) { import std.experimental.allocator: dispose; allocator.dispose(result.field); }
    choleskyDecomposeInto!triangle(a,result);
    return result;
}

/++
Diagonal factor solve with custom result ownership.
Uses only the stored diagonal. Two divisions avoid forming the squared factor diagonal.
Contracts and custom disposal follow the ordinary makeCholeskySolve overload.
+/
package(mir.stat) AllocatedSlice!(Allocation.custom, Scalar!D, B.N)
makeCholeskySolve(TrianglePolicy triangle = TrianglePolicy.upper, D,B,Allocator)(
    auto ref Allocator allocator, scope auto ref const(DiagonalView!D) a, scope auto ref B b)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D) && rightHandSide!B && is(Scalar!D == Scalar!B))
{

    assert(a.length!0 == b.length!0);
    auto result = allocate!(Allocation.custom, Scalar!D)(allocator, b.shape);
    scope(failure) { import std.experimental.allocator: dispose; allocator.dispose(result.field); }
    choleskySolveInto!triangle(a,b,result);
    return result;
}

/++
Write a dense diagonal Cholesky factor. Output must be square, match the view,
and be disjoint from its diagonal storage. Finite inputs are required;
nonpositive entries throw. Failure may leave partial output, as for dense input.
+/
package(mir.stat) void choleskyDecomposeInto(TrianglePolicy triangle = TrianglePolicy.upper,D,C)(
    scope auto ref const(DiagonalView!D) a, scope auto ref C output)
    if (numericSlice!D && D.N == 1 && matrix!C && is(Scalar!D == Scalar!C))
{
    import mir.exception: enforce;
    enforce!"Cholesky factorization failed"(tryCholeskyDecomposeInto!triangle(a, output) == 0);
}

/// Write the dense diagonal factor, returning zero or the one-based nonpositive pivot.
package(mir.stat) size_t tryCholeskyDecomposeInto(TrianglePolicy triangle = TrianglePolicy.upper, D, C)(
    scope auto ref const(DiagonalView!D) a, scope auto ref C output)
    if (numericSlice!D && D.N == 1 && matrix!C && is(Scalar!D == Scalar!C))
{
    import mir.math.common: sqrt;
    import std.math: isFinite;
    static assert(triangle == TrianglePolicy.upper || triangle == TrianglePolicy.lower);
    assert(output.shape == a.shape);
    foreach(i; 0 .. a.length!0)
    {
        auto value = a[i,i];
        assert(isFinite(value), "Cholesky input must be finite");
        if (!(value > 0)) return i + 1;
        foreach(j; 0 .. a.length!0) output[i,j] = i == j ? sqrt(value) : Scalar!D(0);
    }
    return 0;
}

/++
Solve using a diagonal Cholesky factor, writing caller storage.
Output may exactly alias b, but must otherwise be disjoint from inputs and
have nonoverlapping elements. Factor entries must be finite and nonzero.
+/
package(mir.stat) void choleskySolveInto(TrianglePolicy triangle = TrianglePolicy.upper,D,B,C)(
    scope auto ref const(DiagonalView!D) factor, scope auto ref B b, scope auto ref C output)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D) && rightHandSide!B && rightHandSide!C &&
        B.N == C.N && is(Scalar!D == Scalar!B) && is(Scalar!D == Scalar!C))
{
    import std.math: isFinite;
    static assert(triangle == TrianglePolicy.upper || triangle == TrianglePolicy.lower);
    assert(factor.length!0 == b.length!0 && output.shape == b.shape);
    foreach(i; 0 .. b.length!0)
    {
        auto d = factor[i,i];
        assert(isFinite(d) && d != 0, "Cholesky factor diagonal must be finite and nonzero");
        static if (B.N == 1) output[i] = (b[i] / d) / d;
        else foreach(j; 0 .. b.length!1) output[i,j] = (b[i,j] / d) / d;
    }
}

/// Overwrite vector or matrix right-hand sides using a read-only diagonal factor.
package(mir.stat) void choleskySolveInPlace(TrianglePolicy triangle = TrianglePolicy.upper,D,X)(
    scope auto ref const(DiagonalView!D) factor, scope auto ref X x)
    if (numericSlice!D && D.N == 1 && isFloatingPoint!(Scalar!D) && rightHandSide!X && is(Scalar!D == Scalar!X))
{
    choleskySolveInto!triangle(factor,x,x);
}


/// Diagonal factorization returns a dense factor; a diagonal factor solves by scaling.
version(mir_stat_test_linearAlgebra)
@safe pure unittest
{
    import mir.stat.internal.linearAlgebra.views: diagonalView;
    import mir.ndslice.slice: sliced;
    double[2] ds=[4,9], roots=[2,3], rhs=[8,18];
    auto covariance=diagonalView(ds[].sliced);
    assert(choleskyDecompose(covariance)==[[2,0],[0,3]]);
    auto factor=diagonalView(roots[].sliced);
    assert(choleskySolve(factor,rhs[].sliced)==[2,2]);
    choleskySolveInPlace(factor,rhs[].sliced);
    assert(rhs==[2,2]);
}

version(mir_stat_test_linearAlgebra)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;
    import mir.ndslice.dynamic: transposed, reversed;
    import std.exception: assertThrown;
    import core.exception: AssertError;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[2] ds=[4,9], roots=[2,3];
    double[4] rhs=[8,12,18,27], output;
    auto a=diagonalView(ds[].sliced);
    auto factor=diagonalView(roots[].sliced);
    auto result=makeCholeskyDecompose(Mallocator.instance,a);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result==rcCholeskyDecompose!(TrianglePolicy.lower)(a));
    auto b=rhs[].sliced(2,2);
    auto solution=makeCholeskySolve(Mallocator.instance,factor,b);
    scope(exit) Mallocator.instance.dispose(solution.field);
    assert(solution==rcCholeskySolve(factor,b));
    auto outView=output[].sliced(2,2).universal.transposed.reversed!0;
    choleskySolveInto(factor,b,outView);
    assert(outView==[[2,3],[2,3]]);
    choleskyDecomposeInto(a,outView);
    assert(outView==[[2,0],[0,3]]);
    ds[1]=0;
    assert(tryCholeskyDecomposeInto(a, outView) == 2);
    assertThrown!Exception(choleskyDecomposeInto(a, outView));
    assertThrown!Exception(rcCholeskyDecompose(a));
    ds[1]=double.nan;
    assertThrown!AssertError(rcCholeskyDecompose(a));
    roots[0]=0;
    assertThrown!AssertError(choleskySolveInPlace(factor,b));
}

// Diagonal solves release custom output when a computed factor entry throws.
version(mir_stat_test_linearAlgebra)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    struct CountingAllocator
    {
        size_t allocations, releases;
        void[] allocated;
        /// Retain the allocated buffer identity for the cleanup check.
        void[] allocate(size_t bytes)
        {
            allocated = Mallocator.instance.allocate(bytes);
            assert(allocated.length == bytes);
            ++allocations;
            return allocated;
        }
        /// Reject duplicate releases or release of a different buffer.
        bool deallocate(void[] memory)
        {
            ++releases;
            assert(releases == 1);
            assert(memory.ptr == allocated.ptr && memory.length == allocated.length);
            return Mallocator.instance.deallocate(memory);
        }
    }
    CountingAllocator allocator;
    auto failure = new Exception("computed structural input failed");
    size_t reads;
    /// Fail after one successful read, after output allocation.
    double fail(double value)
    {
        if (++reads == 2) throw failure;
        return value;
    }
    Exception caught;
    double[2] diagonal = [2, 3], values = [8, 18];
    auto factor = diagonalView(diagonal[].sliced.map!fail);
    try { makeCholeskySolve(allocator, factor, values[].sliced); }
    catch (Exception error) { caught = error; }
    assert(caught is failure);
    assert(reads == 2);
    assert(allocator.allocations == 1 && allocator.releases == 1);
}
