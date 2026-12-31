/++
Real Householder reflectors for compact orthogonal factorizations.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.internal.linearAlgebra.householder;

version(mir_stat_test) version = mir_stat_test_qr;
version(mir_stat_test_linearAlgebra) version = mir_stat_test_qr;
version(mir_stat_test_blas) version = mir_stat_test_qr;

import mir.stat.internal.linearAlgebra.types: Element, vector;
import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
import std.math: fabs, isFinite;
import std.traits: isStaticArray;
import mir.math.sum: Summation, Summator;

// A long vector of float observations can exhaust a float accumulator.
private template Accumulator(T)
{
    static if (is(T == float)) alias Accumulator = double;
    else alias Accumulator = T;
}

/++
Replace x with [beta, v_tail] and return tau for H = I - tau v v',
where v[0] is implicitly one and H x_original = [beta, 0, ...].
An empty or already triangular column gives the identity. Return NaN for
nonfinite input, an unrepresentable diagonal or a reflector tail that
loses information through underflow. Failure may partially overwrite x.
+/
package Element!X householderInPlace(X)(scope X x)
    if (!isStaticArray!X && vector!X && __traits(compiles, (x[0] = Element!X(0))))
{
    alias T = Element!X;
    alias F = Accumulator!T;
    if (!x.length) return 0;
    const F alpha = x[0];
    if (!isFinite(alpha)) return T.nan;
    ScaledSquares!(F, true) squares;
    foreach (i; 1 .. x.length) squares.put(x[i]);
    if (squares.norm == 0) return 0;
    squares.put(alpha);
    F beta = squares.norm;
    if (!(beta <= T.max)) return T.nan;

    // For subnormals compute the reflector before rounding the norm back
    // into the subnormal range. The leading entry has the opposite sign
    // from beta, so tau is in [1, 2] even if alpha - beta would overflow.
    if (beta < F.min_normal)
    {
        const factor = 1 / F.min_normal;
        foreach (i; 0 .. x.length) x[i] *= factor;
        const tau = householderInPlace(x);
        x[0] /= factor;
        return tau;
    }
    if (alpha >= 0) beta = -beta;
    const tau = 1 - alpha / beta;
    foreach (i; 1 .. x.length)
    {
        const T original = x[i];
        const T tail = cast(T)(-(original / beta) / tau);
        if (fabs(tail) <= T.min_normal && original != 0)
        {
            // A tiny tail can multiply a large RHS. Check the stored value
            // in normal range so a second underflow cannot hide lost bits.
            enum scale = F(1) / T.epsilon;
            // Halve both sides to avoid overflow in alpha - beta and
            // avoid reconstructing that denominator from a rounded tau.
            const halfDenominator = alpha / 2 - beta / 2;
            if (tail * scale * halfDenominator != original * scale / 2)
                return T.nan;
        }
        x[i] = tail;
    }
    x[0] = cast(T) beta;
    return cast(T) tau;
}

/++
Apply one compact reflector to a separate writable vector. The stored
diagonal v[0] is never read. Return false if the transformed vector
is not representable. On failure x may be partially overwritten.
+/
package bool applyHouseholder(V, T, X)(scope V v, const T tau, scope X x)
    if (!isStaticArray!X && vector!V && vector!X && is(Element!X == Element!V) && is(T == Element!V) &&
        __traits(compiles, (x[0] = Element!X(0))))
{
    alias F = Accumulator!T;
    assert(v.length == x.length);
    if (tau == 0 || !x.length) return true;

    F dot(F multiplier)
    {
        Summator!(F, Summation.kbn) sum;
        sum.put(x[0] * multiplier);
        foreach (i; 1 .. x.length)
            sum.put((x[i] * multiplier) * v[i]);
        return sum.sum;
    }

    F projection = tau * dot(1);
    // A tiny dot can lose all its bits before multiplication by tau.
    // Rescale a uniformly tiny target, then round only the final entries.
    if (fabs(projection) < F.min_normal / F.epsilon)
    {
        F largest = 0;
        foreach (i; 0 .. x.length)
            if (fabs(x[i]) > largest) largest = fabs(x[i]);
        if (largest == 0) return true;
        if (largest < F.min_normal / F.epsilon)
        {
            const factor = 1 / F.min_normal;
            projection = tau * dot(factor);
            foreach (i; 0 .. x.length)
            {
                const change = i ? v[i] * projection : projection;
                x[i] = cast(T)((x[i] * factor - change) / factor);
            }
            return true;
        }
    }
    if (!isFinite(projection))
    {
        // The update can exceed the type's maximum even for finite
        // reflected entries. Apply its two halves separately.
        // Allow room for every intermediate partial sum, even when two
        // large groups cancel. Scale by a power of two before multiplying.
        F factor = F(0.25);
        for (size_t n = x.length; n > 1; n >>= 1) factor *= F(0.5);
        projection = (tau * dot(factor)) / (2 * factor);
        if (!isFinite(projection)) return false;
        foreach (i; 0 .. x.length)
        {
            const half = i ? v[i] * projection : projection;
            x[i] = cast(T)((x[i] - half) - half);
            if (!isFinite(x[i])) return false;
        }
    }
    else
    {
        x[0] = cast(T)(x[0] - projection);
        if (!isFinite(x[0])) return false;
        // Check every stored result without a loop exit on each element.
        // A failed update already permits partial output.
        bool finite = true;
        foreach (i; 1 .. x.length)
        {
            x[i] = cast(T)(x[i] - v[i] * projection);
            finite &= isFinite(x[i]);
        }
        return finite;
    }
    return true;
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: isNaN;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (scale; [T(1), T(-1), T.max / 8, T.min_normal / 16])
        {
            T[3] v = [3 * scale, 0, 4 * scale];
            auto x = v;
            const tau = householderInPlace(v[]);
            assert(fabs(tau - T(1.6)) <= 2 * T.epsilon);
            assert(fabs(v[0] / scale + 5) <= 8 * T.epsilon);
            v[0] = T.nan;
            assert(applyHouseholder(v[], tau, x[]));
            assert(fabs(x[0] / scale + 5) <= 32 * T.epsilon);
            assert(x[1] == 0 && fabs(x[2] / scale) <= 32 * T.epsilon);
            assert(applyHouseholder(v[], tau, x[]));
            assert(fabs(x[0] / scale - 3) <= 64 * T.epsilon);
            assert(fabs(x[2] / scale - 4) <= 64 * T.epsilon);
        }
        T[2] x = [-1, 0];
        static assert(!__traits(compiles, householderInPlace(x)));
        static assert(!__traits(compiles, applyHouseholder(x[], T(0), x)));
        assert(householderInPlace(x[]) == 0 && x[0] == -1);
        assert(householderInPlace(x[0 .. 0]) == 0);
        x[] = T.max;
        assert(isNaN(householderInPlace(x[])));
        x[1] = T.infinity;
        assert(isNaN(householderInPlace(x[])));
        const T tiny = T.min_normal * T.epsilon;
        T[2] target = [0, tiny];
        T[2] reflection = [T.nan, T(0.5)];
        assert(applyHouseholder(reflection[], T(1.6), target[]));
        assert(target[0] == -tiny && target[1] == tiny);
        T[2] v = [T.nan, 0];
        x[1] = 0;
        assert(applyHouseholder(v[], T(2), x[]) && x[0] == -T.max);

        // Only the middle entry overflows. The final finite entry must
        // not mask the failure, including after narrowing back to float.
        T[3] direction = [T.nan, T(0.5), 0];
        T[3] large = [-T.max, T.max, 1];
        assert(!applyHouseholder(direction[], T(1.6), large[]));
        assert(isFinite(large[0]) && large[1] == T.infinity);
    }}
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import std.math: isNaN;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T tiny = T.min_normal * T.epsilon;
        // With tau = 2 the tail rounds to zero or to a nonzero neighbor.
        foreach (k; [1, 3])
        {
            T[2] lost = [1, k * tiny];
            assert(isNaN(householderInPlace(lost[])));
        }
        // A subnormal reconstruction rounds 2.5 * tiny back to 2 * tiny.
        T[2] rounded = [1.25, 2 * tiny];
        assert(isNaN(householderInPlace(rounded[])));

        T[2] exact = [-1, 2 * tiny];
        assert(householderInPlace(exact[]) == 2);
        assert(exact[0] == 1 && exact[1] == -tiny);

        // The denominator is exactly 8, even though tau = 8/5 rounds.
        foreach (q; [3, 13])
        {
            T[3] v = [3, 4, 8 * q * tiny];
            assert(!isNaN(householderInPlace(v[])));
            assert(v[0] == -5 && v[2] == q * tiny);
        }
    }}
}

version(mir_stat_test_qr)
@safe pure nothrow @nogc unittest
{
    import std.math: ldexp;
    // Each small square is below half an ulp of the leading square.
    double[4098] v;
    v[0] = 0;
    v[1] = 1;
    v[2 .. $] = ldexp(1.0, -27);
    auto x = v;
    const tau = householderInPlace(v[]);
    assert(v[0] == -(1 + ldexp(1.0, -43)));
    assert(applyHouseholder(v[], tau, x[]));
    assert(fabs(x[1]) < 4 * double.epsilon);

    // The complete dot is zero even though its positive part exceeds max.
    double[257] reflector;
    reflector[0] = 0;
    reflector[1 .. $] = 1.0 / 16;
    assert(householderInPlace(reflector[]) == 1);
    double[257] target;
    target[0] = 0;
    target[1 .. 129] = double.max;
    target[129 .. $] = -double.max;
    auto original = target;
    assert(applyHouseholder(reflector[], 1.0, target[]));
    assert(target == original);
}
