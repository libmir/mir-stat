/++
Scaled sums of squares for real vectors.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.internal.linearAlgebra.norms;

version(mir_stat_test) version = mir_stat_test_linearAlgebra;
version(mir_stat_test_blas) version = mir_stat_test_linearAlgebra;

import mir.stat.internal.linearAlgebra.types: Element;
import std.traits: isFloatingPoint;

/++
Accumulate squares in units of the largest absolute entry. Retain the two
factors so the norm need not pass through a potentially unrepresentable
sum of squares. NaN takes precedence over infinity in either order.
+/
package(mir.stat) struct ScaledSquares(T, bool compensated = false) if (isFloatingPoint!T)
{
    private T scale = 0;
    private T sum = 1;
    static if (compensated)
    {
        private T correction = 0;

        // The ordered case assumes sum >= term. Only a change of scale
        // can reduce the running sum below one.
        private void add(bool ordered)(T term) @safe pure nothrow @nogc
        {
            const next = sum + term;
            static if (ordered)
                correction += (sum - next) + term;
            else
                correction += sum >= term ? (sum - next) + term : (term - next) + sum;
            sum = next;
        }
    }

    private T total() const @safe pure nothrow @nogc
    {
        static if (compensated) return sum + correction;
        else return sum;
    }

    void put(T value) @safe pure nothrow @nogc
    {
        import std.math: fabs, isFinite, isNaN;
        if (!isFinite(value))
        {
            // Preserve a previous NaN even when an infinity follows it.
            if (!isNaN(scale)) scale = fabs(value);
            return;
        }
        const v = fabs(value);
        if (v > scale)
        {
            const ratio = scale / v;
            static if (compensated)
            {
                sum = sum * ratio * ratio;
                correction = correction * ratio * ratio;
                add!false(1);
            }
            else sum = 1 + sum * ratio * ratio;
            scale = v;
        }
        else if (v != 0)
        {
            const ratio = v / scale;
            // Each new maximum contributes one, so sum >= 1 >= ratio * ratio.
            static if (compensated) add!true(ratio * ratio);
            else sum += ratio * ratio;
        }
    }

    /// Compare finite reductions in common units, even when both norms
    /// would round to the same subnormal or overflow.
    bool largerThan(ref const ScaledSquares other) const @safe pure nothrow @nogc
    {
        if (scale == other.scale)
            return scale != 0 && total > other.total;
        if (scale > other.scale)
        {
            const ratio = other.scale / scale;
            return total > other.total * ratio * ratio;
        }
        const ratio = scale / other.scale;
        return total * ratio * ratio > other.total;
    }

    T norm() const @safe pure nothrow @nogc
    {
        import std.math: sqrt;
        return scale * sqrt(total);
    }

    /// Return the significand and binary exponent without rounding the
    /// norm to a subnormal or overflowing when restoring the scale.
    T frexpNorm(out int exponent) const @safe pure nothrow @nogc
    {
        import std.math: frexp, sqrt;
        int extra;
        const fraction = frexp(frexp(scale, exponent) * sqrt(total), extra);
        exponent += extra;
        return fraction;
    }

    T squaredNorm() const @safe pure nothrow @nogc
    {
        return scale * (scale * total);
    }
}

/// Compute a norm or squared norm without first squaring the largest entry.
package(mir.stat) Element!W scaledNorm(bool squared, W)(scope W work)
{
    ScaledSquares!(Element!W) squares;
    foreach (i; 0 .. work.length)
    {
        squares.put(work[i]);
        if (squares.scale != squares.scale) return Element!W.nan;
    }
    static if (squared) return squares.squaredNorm;
    else return squares.norm;
}

version(mir_stat_test_linearAlgebra)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: isNaN;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[3] data = [3, 0, -4];
        assert(scaledNorm!false(data[]) == 5);
        assert(scaledNorm!true(data[]) == 25);
        assert(scaledNorm!false(data[0 .. 0]) == 0);
        assert(scaledNorm!true(data[1 .. 2]) == 0);
        import std.math: sqrt, ldexp;
        // Each square is 1/4 ulp for odd precision or 1/8 ulp for even.
        // Losing just the first correction would leave a tie at one.
        const small = ldexp(T(1), -(T.mant_dig / 2 + 1));
        enum count = T.mant_dig % 2 ? 3 : 5;
        foreach (first; 0 .. 2)
        {
            ScaledSquares!(T, true) squares;
            foreach (i; 0 .. count + 1) squares.put(i == first ? T(1) : small);
            assert(squares.squaredNorm == T(1) + T.epsilon);
        }
        ScaledSquares!(T, true) exceptional;
        exceptional.put(-T.infinity);
        exceptional.put(T.infinity);
        exceptional.put(1);
        assert(exceptional.norm == T.infinity);
        exceptional.put(T.nan);
        exceptional.put(T.infinity);
        assert(isNaN(exceptional.norm));
        foreach (unit; [T.min_normal * T.epsilon, ldexp(T(1), T.max_exp - 1)])
        {
            ScaledSquares!(T, true) squares;
            squares.put(unit);
            squares.put(-unit);
            int exponent;
            assert(squares.frexpNorm(exponent) == sqrt(T(0.5)));
            assert(exponent == (unit < 1 ? T.min_exp - T.mant_dig + 1 : T.max_exp));
            squares.put(unit);
            squares.put(unit);
            assert(squares.frexpNorm(exponent) == T(0.5));
            assert(exponent == (unit < 1 ? T.min_exp - T.mant_dig + 2 : T.max_exp + 1));
        }
        foreach (unit; [T.min_normal, T.max / 8])
        {
            data[0] = 3 * unit;
            data[2] = -4 * unit;
            assert(scaledNorm!false(data[]) == 5 * unit);
        }
        data[0] = T.infinity;
        data[1] = -T.infinity;
        data[2] = 1;
        assert(scaledNorm!false(data[]) == T.infinity);
        data[2] = T.nan;
        assert(isNaN(scaledNorm!true(data[])));
        data[0] = T.nan;
        data[2] = 1;
        assert(isNaN(scaledNorm!false(data[])));
    }}
}
