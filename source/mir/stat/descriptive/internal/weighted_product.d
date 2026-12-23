/++
Internal weight scaling and scale restoration for variance and covariance.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.descriptive.internal.weighted_product;

package(mir.stat.descriptive) template WeightScaling(T)
{
    import std.traits: CommonType;

    // Aim for a power of four as the largest normalized weight. This
    // leaves room for fractional products at the smallest representable
    // weight ratio, and square roots only shift the scaling exponent.
    enum T unit = (T.mant_dig % 2 ? 4 : 2) / T.epsilon;
    enum T minimum = T.min_normal * T.epsilon;
    // Bound the total by count * 2 * unit to allow for rounding a
    // subnormal divisor down by up to half a unit.
    enum T tinyMass = T.min_normal * size_t.max * (2 * unit);

    // Pair totals grow quadratically in count. With the extra scaling
    // they can exceed float range well before count reaches size_t.max.
    alias Pair = CommonType!(T, double);
}

// Normalize and restore units together, without losing a representable result
// to overflow or underflow in an intermediate quotient or product.
package(mir.stat.descriptive) T weightedRestoreProduct(T)(T value, T left, T right, T denominator)
{
    import std.math: fabs, frexp, ldexp;
    if (value == 0 || left == 0 || right == 0) return T(0);
    static if (is(T == float))
    {
        // Keep the final conversion out of the batch loop. The product
        // and quotient fit in double, but rounding to double can create
        // a false tie when the result is narrowed to a subnormal float.
        pragma(inline, false);
        const result = (cast(double) value * left) * right / denominator;
        if (!(fabs(result) < 2 * T.min_normal))
        {
            // A direct cast can retain excess precision in DMD's x87
            // return register even when this function is not inlined.
            T rounded = cast(T) result;
            return rounded;
        }
    }

    int ev, el, er, ed;
    const v = frexp(value, ev), l = frexp(left, el), r = frexp(right, er);
    const d = frexp(denominator, ed);
    const exponent = ev + el + er - ed;
    static if (is(T == float) || is(T == double))
    {
        enum unitExponent = T.min_exp - T.mant_dig;
        static if (is(T == double))
        {
            // The magnitude of the fraction is in [1/8, 2).
            const fraction = ((v * l) * r) / d;
            if (exponent > T.min_exp + 2)
                return ldexp(fraction, exponent);
            if (exponent >= T.min_exp &&
                !(ldexp(fabs(fraction), exponent - T.min_exp) < 1))
                return ldexp(fraction, exponent);
        }
        if (exponent < unitExponent - 1)
            return value < 0 ? -T(0) : T(0);
        const magnitude = roundSmallProduct(fabs(v), l, r, d, exponent - unitExponent);
        return value < 0 ? -magnitude : magnitude;
    }
    else
        return ldexp(((v * l) * r) / d, exponent);
}

// Values below 2 * min_normal have the same spacing on either side of
// min_normal. Compute the quotient and remainder in those units before rounding
// to even. Returning an integral number of units also avoids relying on
// an x87 return register to narrow the result to the requested precision.
private T roundSmallProduct(T)(T v, T l, T r, T d, int exponent)
{
    import mir.bignum.fixed: UInt;
    enum bits = T.mant_dig;
    enum scale = 1UL << bits;
    // Each frexp mantissa contributes at most 53 bits. The numerator needs
    // 3 * bits and the denominator at most 3 * bits + 1 since exponent >= -1.
    alias Wide = UInt!(is(T == float) ? 128 : 192);
    auto numerator = Wide(cast(ulong) (v * scale));
    numerator *= cast(ulong) (l * scale);
    numerator *= cast(ulong) (r * scale);
    const denominator = Wide(cast(ulong) (d * scale)) << (2 * bits - exponent);
    Wide remainder;
    ulong units;
    if (__ctfe)
    {
        // UInt.divMod reinterprets its storage, which CTFE cannot do.
        // The quotient is below 2^^(exponent + 1), so start at bit
        // exponent. For exponent == -1 only the remainder matters.
        remainder = numerator;
        foreach_reverse (i; 0 .. exponent + 1)
        {
            const divisor = denominator << i;
            if (remainder >= divisor)
            {
                remainder -= divisor;
                units |= 1UL << i;
            }
        }
    }
    else
    {
        remainder = denominator;
        units = cast(ulong) numerator.divMod(remainder);
    }
    const twice = remainder << 1;
    if (twice > denominator || (twice == denominator && (units & 1)))
        ++units;
    return units * (T.min_normal * T.epsilon);
}
