/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Cauchy_distribution, Cauchy Distribution).

The one-argument overloads use location zero and scale one. The other
overloads take a finite location and a positive finite scale. Location is
the median, not a mean: the Cauchy distribution has no finite mean or
variance. Scale is therefore not a standard deviation.

The special-value tables assume finite distribution parameters in the stated
domain. Finite expressions are subject to floating-point rounding and range
limits. Contract violations are not prescribed return values: disabling
contracts does not make an invalid input supported.

The extended-precision overloads use guarded significand arithmetic and carry
intermediate exponents separately. Universal correct rounding is unproven.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2023 Mir Stat Authors.

+/

module mir.stat.distribution.cauchy;

import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_probability: fpProbabilityValid;
import mir.stat.internal.standardize: standardize, logDistance;

import mir.internal.utility: isFloatingPoint;

/++
Computes the Cauchy probability density function (PDF).

Returns a density, which may exceed one; it is not a point probability.

This overload uses location zero and scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x == 0)) $(TD $(D 1 / PI)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate PDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Cauchy_distribution, Cauchy Distribution)
+/
@safe pure nothrow @nogc
T cauchyPDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.math.constant: M_1_PI;

    const T square = x * x;
    if (square == T.infinity)
        // 1/x^2 is negligible here, but the density can still be subnormal.
        return (T(M_1_PI) / x) / x;
    return T(M_1_PI) / (1 + square);
}

/++
Computes the standard Cauchy density with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.

Returns:
    The density in type T. Infinite observations return zero.
    NaN propagates. The density peaks at 1/pi and can underflow in the tails.
+/
@safe pure nothrow @nogc
T cauchyPDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return cauchyPDF(x, T(0), T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyPDF(T(double.infinity)) == T(0));
}

/++
Ditto, with location and scale parameters (by standardizing `x`).

Returns a density, which may exceed one; it is not a point probability.

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x == location)) $(TD $(D 1 / PI / scale)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate PDF
    location = finite location parameter
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T cauchyPDF(T)(const T x, const T location, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: fabs;
    import mir.math.constant: M_1_PI;

    const T density = cauchyPDF(standardize(x, location, scale));
    if (density < T.min_normal && scale < 1)
    {
        // In this tail, scale^2/distance^2 is below working precision.
        // Divide before multiplying to retain a density lost by squaring
        // the standardized observation or scaling a subnormal density.
        const T distance = fabs(x - location);
        return (scale / distance) * (T(M_1_PI) / distance);
    }
    return density / scale;
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    cauchyPDF(-3.0).shouldApprox == 0.03183099;
    cauchyPDF(-2.0).shouldApprox == 0.06366198;
    cauchyPDF(-1.0).shouldApprox == 0.1591549;
    cauchyPDF(0.0).shouldApprox == 0.3183099;
    cauchyPDF(1.0).shouldApprox == 0.1591549;
    cauchyPDF(2.0).shouldApprox == 0.06366198;
    cauchyPDF(3.0).shouldApprox == 0.03183099;

    // Can include location/scale
    cauchyPDF(-3.0, 1, 2).shouldApprox == 0.03183099;
    cauchyPDF(-2.0, 1, 2).shouldApprox == 0.04897075;
    cauchyPDF(-1.0, 1, 2).shouldApprox == 0.07957747;
    cauchyPDF(0.0, 1, 2).shouldApprox == 0.127324;
    cauchyPDF(1.0, 1, 2).shouldApprox == 0.1591549;
    cauchyPDF(2.0, 1, 2).shouldApprox == 0.127324;
    cauchyPDF(3.0, 1, 2).shouldApprox == 0.07957747;
}

/// The density tends to zero in both tails, including with a location and scale.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(cauchyPDF(-double.infinity) == 0);
    assert(cauchyPDF(double.infinity, 2.0, 3.0) == 0);
}

/++
Computes the location-scale Cauchy density with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.
    location = Finite location.
    scale = Positive finite scale.

Returns:
    The density in type T. Infinite observations return zero.
    NaN propagates. The peak density 1/(pi * scale) is finite for every supported scale.
    The density can underflow in the tails.
+/
@safe pure nothrow @nogc
T cauchyPDF(T)(const T x, const T location, const T scale)
    if (is(T == Fp!size, size_t size))
    in (!location.isSpecial && !scale.isSpecial && !scale.sign && !!scale.coefficient)
{
    import mir.stat.distribution.internal.fp_cauchy: cauchyDensity;
    return cauchyDensity!false(x, location, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyPDF(T(double.infinity), T(1), T(2)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent Gauss-Legendre pi at 220 decimal digits.
    {
        alias T = Fp!64;
        enum expected = T(false, -66, UInt!64.fromHexString("a2f9836e4e44152a"));
        assert(cauchyPDF(T(1)) == expected);
        assert(approxEqual(cauchyPDF(1.0), 0.15915494309189535, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -132, UInt!128.fromHexString("c8958e119b677c82716b7fc7552d5fb2"));
        assert(cauchyPDF(T(-2), T(1), T(2)) == expected);
        assert(approxEqual(cauchyPDF(-2.0, 1.0, 2.0), 0.04897075172058318, 8 * double.epsilon));
    }
    alias T = Fp!64;
    const least = T(false, long.min, UInt!64(1));
    // At distance 1/2, f rounds to (4/pi) least quanta; at 1 it rounds to zero.
    assert(cauchyPDF(T(0.5), T(0), least) == least);
    assert(cauchyPDF(T(1), T(0), least) == T(0));
    // Both squaring and the opposite-signed distance can exceed the Fp range.
    auto large = T(1);
    large.exponent = long.max - 1;
    T opposite = large;
    opposite.sign = true;
    // f = 1/(5*pi*large), below half a least quantum at this scale.
    assert(cauchyPDF(large, opposite, large) == T(0));
    large.exponent = long.max - 70;
    opposite.exponent = large.exponent;
    // Here f/u = 256/(5*pi), where u is the least positive quantum.
    assert(cauchyPDF(large, opposite, large) == T(false, long.min, UInt!64(16)));
    assert(cauchyPDF(T(double.nan)).isNaN);
}

/++
Computes the Cauchy cumulative distribution function (CDF).

Returns the lower-tail probability $(D P(X <= x)).

This overload uses location zero and scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x == 0)) $(TD $(D 0.5)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 1)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate CDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Cauchy_distribution, Cauchy Distribution)
+/
@safe pure nothrow @nogc
T cauchyCDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.math.constant: M_1_PI;
    import std.math.trigonometry: atan;

    // atan(x) approaches -pi/2 in the lower tail. Use its reciprocal
    // identity before adding one half can cancel the small probability.
    if (x < -1)
        return T(M_1_PI) * atan(-1 / x);
    return 0.5 + T(M_1_PI) * atan(x);
}

/++
Computes the standard Cauchy lower-tail probability with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.

Returns:
    The lower-tail probability in type T. Negative and positive infinity give zero and one, respectively.
    NaN propagates.
+/
@safe pure nothrow @nogc
T cauchyCDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return cauchyCDF(x, T(0), T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyCDF(T(0)) == T(0.5));
}

/++
Ditto, with location and scale parameters (by standardizing `x`).

Returns the lower-tail probability $(D P(X <= x)).

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x == location)) $(TD $(D 0.5)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 1)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate CDF
    location = finite location parameter
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T cauchyCDF(T)(const T x, const T location, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.constant: M_1_PI;
    import std.math.trigonometry: atan;

    const T z = standardize(x, location, scale);
    if (z < -1)
    {
        // Form the reciprocal from the original inputs: z may have
        // overflowed even when the tail probability is representable.
        const T distance = location - x;
        const T reciprocal = distance == T.infinity
            ? (scale / (location / 2 - x / 2)) / 2
            : scale / distance;
        return T(M_1_PI) * atan(reciprocal);
    }
    return cauchyCDF(z);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    cauchyCDF(-3.0).shouldApprox == 0.1024164;
    cauchyCDF(-2.0).shouldApprox == 0.1475836;
    cauchyCDF(-1.0).shouldApprox == 0.25;
    cauchyCDF(0.0).shouldApprox == 0.5;
    cauchyCDF(1.0).shouldApprox == 0.75;
    cauchyCDF(2.0).shouldApprox == 0.8524164;
    cauchyCDF(3.0).shouldApprox == 0.8975836;

    // Can include location/scale
    cauchyCDF(-3.0, 1, 2).shouldApprox == 0.1475836;
    cauchyCDF(-2.0, 1, 2).shouldApprox == 0.187167;
    cauchyCDF(-1.0, 1, 2).shouldApprox == 0.25;
    cauchyCDF(0.0, 1, 2).shouldApprox == 0.3524164;
    cauchyCDF(1.0, 1, 2).shouldApprox == 0.5;
    cauchyCDF(2.0, 1, 2).shouldApprox == 0.6475836;
    cauchyCDF(3.0, 1, 2).shouldApprox == 0.75;
}

/++
Computes the location-scale Cauchy lower-tail probability with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.
    location = Finite location.
    scale = Positive finite scale.

Returns:
    The lower-tail probability in type T. Negative and positive infinity give zero and one, respectively.
    NaN propagates.
+/
@safe pure nothrow @nogc
T cauchyCDF(T)(const T x, const T location, const T scale)
    if (is(T == Fp!size, size_t size))
    in (!location.isSpecial && !scale.isSpecial && !scale.sign && !!scale.coefficient)
{
    import mir.stat.distribution.internal.fp_cauchy: cauchyTail;
    return cauchyTail!false(x, location, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyCDF(T(0), T(0), T(2)) == T(0.5));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    {
        alias T = Fp!64;
        enum expected = T(false, -64, UInt!64.fromHexString("da37f5c4c419ef33"));
        assert(cauchyCDF(T(2.0)) == expected);
        assert(approxEqual(cauchyCDF(2.0), 0.8524163823495667, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -129, UInt!128.fromHexString("a02ba43910bd75f8a792cd67f6410397"));
        assert(cauchyCDF(T(-1.0), T(1), T(3)) == expected);
        assert(approxEqual(cauchyCDF(-1.0, 1.0, 3.0), 0.3128329581890012, 8 * double.epsilon));
    }
    alias T = Fp!64;
    const least = T(false, long.min, UInt!64(1));
    const twice = T(false, long.min, UInt!64(2));
    assert(cauchyCDF(T(-1), T(0), least) == T(0));
    assert(cauchyCDF(T(-1), T(0), twice) == least);
    assert(cauchyCDF(T(-1)) == T(0.25));
    assert(cauchyCDF(T(-double.infinity)) == T(0));
    assert(cauchyCDF(T(double.nan)).isNaN);
}

/++
Computes the Cauchy complementary cumulative distribution function (CCDF).

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.

This overload uses location zero and scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D 1)))
    $(TR $(TD $(D x == 0)) $(TD $(D 0.5)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate CCDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Cauchy_distribution, Cauchy Distribution)
+/
@safe pure nothrow @nogc
T cauchyCCDF(T)(const T x)
    if (isFloatingPoint!T)
{
    return cauchyCDF(-x);
}

/++
Computes the standard Cauchy strict upper-tail probability with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.

Returns:
    The strict upper-tail probability in type T. Negative and positive infinity give one and zero, respectively.
    NaN propagates.
+/
@safe pure nothrow @nogc
T cauchyCCDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return cauchyCCDF(x, T(0), T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyCCDF(T(0)) == T(0.5));
}

/++
Ditto, with location and scale parameters (by standardizing `x`).

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D 1)))
    $(TR $(TD $(D x == location)) $(TD $(D 0.5)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate CCDF
    location = finite location parameter
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T cauchyCCDF(T)(const T x, const T location, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    return cauchyCDF(location, x, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    cauchyCCDF(-3.0).shouldApprox == 0.8975836;
    cauchyCCDF(-2.0).shouldApprox == 0.8524164;
    cauchyCCDF(-1.0).shouldApprox == 0.75;
    cauchyCCDF(0.0).shouldApprox == 0.5;
    cauchyCCDF(1.0).shouldApprox == 0.25;
    cauchyCCDF(2.0).shouldApprox == 0.1475836;
    cauchyCCDF(3.0).shouldApprox == 0.1024164;

    // Can include location/scale
    cauchyCCDF(-3.0, 1, 2).shouldApprox == 0.8524164;
    cauchyCCDF(-2.0, 1, 2).shouldApprox == 0.812833;
    cauchyCCDF(-1.0, 1, 2).shouldApprox == 0.75;
    cauchyCCDF(0.0, 1, 2).shouldApprox == 0.6475836;
    cauchyCCDF(1.0, 1, 2).shouldApprox == 0.5;
    cauchyCCDF(2.0, 1, 2).shouldApprox == 0.3524164;
    cauchyCCDF(3.0, 1, 2).shouldApprox == 0.25;
}

/++
Computes the location-scale Cauchy strict upper-tail probability with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.
    location = Finite location.
    scale = Positive finite scale.

Returns:
    The strict upper-tail probability in type T. Negative and positive infinity give one and zero, respectively.
    NaN propagates.
+/
@safe pure nothrow @nogc
T cauchyCCDF(T)(const T x, const T location, const T scale)
    if (is(T == Fp!size, size_t size))
    in (!location.isSpecial && !scale.isSpecial && !scale.sign && !!scale.coefficient)
{
    import mir.stat.distribution.internal.fp_cauchy: cauchyTail;
    return cauchyTail!true(x, location, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyCCDF(T(0), T(0), T(2)) == T(0.5));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    {
        alias T = Fp!64;
        enum expected = T(false, -66, UInt!64.fromHexString("972028ecef984333"));
        assert(cauchyCCDF(T(2.0)) == expected);
        assert(approxEqual(cauchyCCDF(2.0), 0.14758361765043326, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -128, UInt!128.fromHexString("afea2de377a14503ac36994c04df7e34"));
        assert(cauchyCCDF(T(-1.0), T(1), T(3)) == expected);
        assert(approxEqual(cauchyCCDF(-1.0, 1.0, 3.0), 0.6871670418109989, 8 * double.epsilon));
    }
    alias T = Fp!64;
    const least = T(false, long.min, UInt!64(1));
    const twice = T(false, long.min, UInt!64(2));
    assert(cauchyCCDF(T(1), T(0), least) == T(0));
    assert(cauchyCCDF(T(1), T(0), twice) == least);
    assert(cauchyCCDF(T(1)) == T(0.25));
    assert(cauchyCCDF(T(double.infinity)) == T(0));
    assert(cauchyCCDF(T(double.nan)).isNaN);
}

version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!32;
    // atan(1/256)/pi, rounded from a 220-decimal-digit reference.
    enum expected = T(false, -41, UInt!32(0xa2f94d1b));
    assert(cauchyCCDF(T(256)) == expected);
    assert(cauchyCDF(T(-256)) == expected);
}

/++
Computes the Cauchy inverse cumulative distribution function (InvCDF).

Uses reciprocal tangents in the tails so small probabilities are not lost
by subtracting one half.

Returns the quantile at cumulative probability $(D p).

This overload uses location zero and scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D p == 0.5)) $(TD $(D 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate InvCDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Cauchy_distribution, Cauchy Distribution)
+/
@safe pure nothrow @nogc
T cauchyInvCDF(T)(const T p)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.constant: PI;
    import mir.math.common: fabs;
    import std.math.trigonometry: tan;

    if (p == T(0.25))
        return -1;
    if (p == T(0.75))
        return 1;
    const T centered = p - T(0.5);
    if (fabs(centered) <= T(0.25))
        return tan(T(PI) * centered);
    return cauchyInvCDF(p, T(0), T(1));
}

/++
Computes the standard Cauchy quantile with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    p = Finite probability in [0, 1].

Returns:
    The quantile in type T. Probabilities zero and one give negative and positive infinity.
    The median is zero.
+/
@safe pure nothrow @nogc
T cauchyInvCDF(T)(const T p)
    if (is(T == Fp!size, size_t size))
    in (fpProbabilityValid(p))
{
    return cauchyInvCDF(p, T(0), T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyInvCDF(T(0.5)) == T(0));
}

/++
Ditto, with location and scale parameters.

Returns the quantile at cumulative probability $(D p).

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D p == 0.5)) $(TD $(D location)))
    $(TR $(TD $(D p == 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate InvCDF
    location = finite location parameter
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T cauchyInvCDF(T)(const T p, const T location, const T scale)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.constant: PI, M_1_PI;
    import mir.math.common: fabs;
    import std.math.trigonometry: tan;

    // Exact quartiles avoid rounding tan(pi/4) above one before scaling.
    if (p == T(0.25))
        return location - scale;
    if (p == T(0.75))
        return location + scale;
    if (p >= T(0.25) && p <= T(0.75))
        return location + scale * tan(T(PI) * (p - T(0.5)));
    if (p == 0)
        return -T.infinity;
    if (p == 1)
        return T.infinity;
    if (p > 0 && p < 1)
    {
        if (p < T.min_normal)
        {
            // Avoid rounding pi*p to a subnormal before taking its inverse.
            // cot(pi*p) = 1/(pi*p) to far better than working precision here.
            const T ratio = scale / p;
            const T tail = ratio < T.infinity ? ratio * T(M_1_PI)
                : (scale * T(M_1_PI)) / p;
            if (tail == T.infinity && scale <= T.max && fabs(location) <= T.max)
            {
                const T halfTail = ((scale / 2) * T(M_1_PI)) / p;
                return (location / 2 - halfTail) * 2;
            }
            return location - tail;
        }
        const bool lower = p < T(0.25);
        const T denominator = tan(T(PI) * (lower ? p : 1 - p));
        const T tail = scale / denominator;
        if (tail == T.infinity && scale <= T.max && fabs(location) <= T.max)
        {
            // A finite location can cancel an offset larger than T.max.
            // Halve before division, combine the terms, then restore scale.
            const T halfTail = (scale / 2) / denominator;
            return (location / 2 + (lower ? -halfTail : halfTail)) * 2;
        }
        return lower ? location - tail : location + tail;
    }
    assert(0, "Should not be here");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    cauchyInvCDF(0.0).shouldApprox == -double.infinity;
    cauchyInvCDF(0.1).shouldApprox == -3.077684;
    cauchyInvCDF(0.2).shouldApprox == -1.376382;
    cauchyInvCDF(0.3).shouldApprox == -0.7265425;
    cauchyInvCDF(0.4).shouldApprox == -0.3249197;
    cauchyInvCDF(0.5).shouldApprox == 0.0;
    cauchyInvCDF(0.6).shouldApprox == 0.3249197;
    cauchyInvCDF(0.7).shouldApprox == 0.7265425;
    cauchyInvCDF(0.8).shouldApprox == 1.376382;
    cauchyInvCDF(0.9).shouldApprox == 3.077684;
    cauchyInvCDF(1.0).shouldApprox == double.infinity;

    // Can include location/scale
    cauchyInvCDF(0.2, 1, 2).shouldApprox == -1.752764;
    cauchyInvCDF(0.4, 1, 2).shouldApprox == 0.3501606;
    cauchyInvCDF(0.6, 1, 2).shouldApprox == 1.649839;
    cauchyInvCDF(0.8, 1, 2).shouldApprox == 3.752764;
}

/++
Computes the location-scale Cauchy quantile with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    p = Finite probability in [0, 1].
    location = Finite location.
    scale = Positive finite scale.

Returns:
    The quantile in type T. Probabilities zero and one give negative and positive infinity.
    The median equals the location. Cancellation beyond working precision can produce zero.
+/
@safe pure nothrow @nogc
T cauchyInvCDF(T)(const T p, const T location, const T scale)
    if (is(T == Fp!size, size_t size))
    in (fpProbabilityValid(p))
    in (!location.isSpecial && !scale.isSpecial && !scale.sign && !!scale.coefficient)
{
    import mir.stat.distribution.internal.fp_cauchy: cauchyQuantile;
    return cauchyQuantile(p, location, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyInvCDF(T(0.5), T(0), T(2)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    {
        alias T = Fp!64;
        enum expected = T(true, -62, UInt!64.fromHexString("9a827999fcef3242"));
        assert(cauchyInvCDF(T(0.125)) == expected);
        assert(approxEqual(cauchyInvCDF(0.125), -2.414213562373095, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -127, UInt!128.fromHexString("b2ebebc0aa62b00f7ae9b3a20ca321fb"));
        assert(cauchyInvCDF(T(0.5625), T(1), T(2)) == expected);
        assert(approxEqual(cauchyInvCDF(0.5625, 1.0, 2.0), 1.397824734759316, 8 * double.epsilon));
    }
    alias T = Fp!64;
    const least = T(false, long.min, UInt!64(1));
    // At the exponent floor, p*cot(pi*p) rounds to 1/pi.
    enum scaledTail = T(true, -65, UInt!64.fromHexString("a2f9836e4e44152a"));
    assert(cauchyInvCDF(least, T(0), least) == scaledTail);
    assert(cauchyInvCDF(T(0.25), T(3), T(3)) == T(0));
    assert(cauchyInvCDF(T(0.75), T(-3), T(3)) == T(0));
    assert(cauchyInvCDF(T(0)) == T(-double.infinity));
    assert(cauchyInvCDF(T(1)) == T(double.infinity));
    // At p=1/8 the unshifted offset is -(1+sqrt(2))*large.
    const large = T(false, long.max - 1, UInt!64(1) << 63);
    const shifted = T(true, long.max - 1, UInt!64(0xb504f333f9de6484UL));
    assert(cauchyInvCDF(T(0.125), T(0), large) == T(-double.infinity));
    assert(cauchyInvCDF(T(0.125), large, large) == shifted);
    // Adjacent inputs on both sides of the lower quartile and the median.
    {
        const p = T(false, -66, UInt!64(0xffffffffffffffffUL));
        enum expected = T(true, -127, UInt!64.fromHexString("c90fdaa22168c235"));
        assert(cauchyInvCDF(p, T(1), T(1)) == expected);
    }
    {
        const p = T(false, -65, UInt!64(0x8000000000000001UL));
        enum expected = T(false, -126, UInt!64.fromHexString("c90fdaa22168c234"));
        assert(cauchyInvCDF(p, T(1), T(1)) == expected);
    }
    {
        const p = T(false, -65, UInt!64(0xffffffffffffffffUL));
        enum expected = T(true, -127, UInt!64.fromHexString("c90fdaa22168c235"));
        assert(cauchyInvCDF(p, T(0), T(1)) == expected);
    }
    {
        const p = T(false, -64, UInt!64(0x8000000000000001UL));
        enum expected = T(false, -126, UInt!64.fromHexString("c90fdaa22168c235"));
        assert(cauchyInvCDF(p, T(0), T(1)) == expected);
    }
}

version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!32;
    // The quantile at 1/8 is -(1+sqrt(2)), rounded to 32 bits.
    auto p = T(1);
    p.exponent -= 3;
    enum expected = T(true, -30, UInt!32(0x9a82799a));
    assert(cauchyInvCDF(p) == expected);
}

/++
Computes the Cauchy log probability density function (LPDF).

Returns the natural logarithm of the density.

This overload uses location zero and scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == 0)) $(TD $(D -log(PI))))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate LPDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Cauchy_distribution, Cauchy Distribution)
+/
@safe pure nothrow @nogc
T cauchyLPDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.math.common: log, fabs;
    import mir.stat.constant: LOGPI;

    const T square = x * x;
    if (square == T.infinity)
        return -T(LOGPI) - 2 * log(fabs(x));
    return -T(LOGPI) - log(1 + square);
}

/++
Computes the standard Cauchy log-density with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.

Returns:
    The log-density in type T. Infinite observations return negative infinity.
    NaN propagates. The maximum log-density is -log(pi), attained at zero.
+/
@safe pure nothrow @nogc
T cauchyLPDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return cauchyLPDF(x, T(0), T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyLPDF(T(double.infinity)) == T(-double.infinity));
}

/++
Ditto, with location and scale parameters (by standardizing `x`).

Returns the natural logarithm of the density.

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == -T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == location)) $(TD $(D -log(PI) - log(scale))))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD NaN) $(TD NaN))
)

Params:
    x = value to evaluate LPDF
    location = finite location parameter
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T cauchyLPDF(T)(const T x, const T location, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: log, fabs;
    import mir.stat.constant: LOGPI;

    const T z = standardize(x, location, scale);
    if (fabs(z) == T.infinity && fabs(x) <= T.max && fabs(location) <= T.max)
        // The standardized ratio can overflow while its logarithm remains finite.
        return log(scale) - 2 * logDistance(x, location) - T(LOGPI);
    return cauchyLPDF(z) - log(scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: log;
    import mir.test: shouldApprox;

    cauchyLPDF(-3.0).shouldApprox == log(0.03183099);
    cauchyLPDF(-2.0).shouldApprox == log(0.06366198);
    cauchyLPDF(-1.0).shouldApprox == log(0.1591549);
    cauchyLPDF(0.0).shouldApprox == log(0.3183099);
    cauchyLPDF(1.0).shouldApprox == log(0.1591549);
    cauchyLPDF(2.0).shouldApprox == log(0.06366198);
    cauchyLPDF(3.0).shouldApprox == log(0.03183099);

    // Can include location/scale
    cauchyLPDF(-3.0, 1, 2).shouldApprox == log(0.03183099);
    cauchyLPDF(-2.0, 1, 2).shouldApprox == log(0.04897075);
    cauchyLPDF(-1.0, 1, 2).shouldApprox == log(0.07957747);
    cauchyLPDF(0.0, 1, 2).shouldApprox == log(0.127324);
    cauchyLPDF(1.0, 1, 2).shouldApprox == log(0.1591549);
    cauchyLPDF(2.0, 1, 2).shouldApprox == log(0.127324);
    cauchyLPDF(3.0, 1, 2).shouldApprox == log(0.07957747);
}

/++
Computes the location-scale Cauchy log-density with guarded extended precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation, including either infinity or NaN.
    location = Finite location.
    scale = Positive finite scale.

Returns:
    The log-density in type T. Infinite observations return negative infinity.
    NaN propagates. Cancellation near unit density can exhaust the working precision.
+/
@safe pure nothrow @nogc
T cauchyLPDF(T)(const T x, const T location, const T scale)
    if (is(T == Fp!size, size_t size))
    in (!location.isSpecial && !scale.isSpecial && !scale.sign && !!scale.coefficient)
{
    import mir.stat.distribution.internal.fp_cauchy: cauchyDensity;
    return cauchyDensity!true(x, location, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(cauchyLPDF(T(double.infinity), T(1), T(2)) == T(-double.infinity));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent Gauss-Legendre pi at 220 decimal digits.
    {
        alias T = Fp!64;
        enum expected = T(true, -63, UInt!64.fromHexString("eb3f8e4325f5a535"));
        assert(cauchyLPDF(T(1)) == expected);
        assert(approxEqual(cauchyLPDF(1.0), -1.8378770664093456, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(true, -126, UInt!128.fromHexString("c10edc7f36759db8995ae5f9bfff24fb"));
        assert(cauchyLPDF(T(-2), T(1), T(2)) == expected);
        assert(approxEqual(cauchyLPDF(-2.0, 1.0, 2.0), -3.0165320627509917, 8 * double.epsilon));
    }
    alias T = Fp!64;
    {
        const scale = T(false, -65, UInt!64(0xa2f9836e4e441529UL));
        enum expected = T(false, -127, UInt!64.fromHexString("c60a819b316a7f7a"));
        assert(cauchyLPDF(T(3), T(3), scale) == expected);
    }
    {
        const scale = T(false, -65, UInt!64(0xa2f9836e4e44152aUL));
        enum expected = T(true, -133, UInt!64.fromHexString("c15641bbff90aee8"));
        assert(cauchyLPDF(T(3), T(3), scale) == expected);
    }
    {
        const scale = T(false, -65, UInt!64(0xa2f9836e4e44152bUL));
        enum expected = T(true, -127, UInt!64.fromHexString("cc1533a9116704f0"));
        assert(cauchyLPDF(T(3), T(3), scale) == expected);
    }
    auto far = T(1);
    far.exponent += 1L << 62;
    enum tail = T(true, -1, UInt!64.fromHexString("b17217f7d1cf79ae"));
    assert(cauchyLPDF(far) == tail);
}

// Check both density functions at the native minimum coefficient width.
version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!32;
    enum pdf = T(false, -33, UInt!32.fromHexString("a2f9836e"));
    enum lpdf = T(true, -31, UInt!32.fromHexString("92868247"));
    assert(cauchyPDF(T(0)) == pdf);
    assert(cauchyLPDF(T(0)) == lpdf);
}

// Extreme tails retain densities and logarithms when squaring overflows.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: ldexp, nextUp;
    import mir.math.common: approxEqual, log;
    import mir.math.constant: M_1_PI;
    import mir.stat.constant: LOGPI;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T x = ldexp(T(1), T.max_exp / 2);
        // 1/x^2 is negligible; evaluating the divisions separately is safe.
        const T expected = (T(M_1_PI) / x) / x;
        assert(expected > 0);
        foreach (v; [x, -x])
        {
            assert(approxEqual(cauchyPDF(v), expected, 8 * T.epsilon, 2 * nextUp(T(0))));
            assert(approxEqual(cauchyLPDF(v), -T(LOGPI) - 2 * log(x), 8 * T.epsilon, T(0)));
        }
    }}
}

// Extreme probabilities retain tail and scaled quantiles.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: ldexp, nextUp, nextDown;
    import mir.math.common: approxEqual;
    import mir.math.constant: M_1_PI;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T p = T.epsilon * T.epsilon;
        assert(approxEqual(cauchyInvCDF(p), -T(M_1_PI) / p, 8 * T.epsilon, T(0)));
        const T upper = nextDown(T(1));
        assert(approxEqual(cauchyInvCDF(upper), T(M_1_PI) / (1 - upper), 8 * T.epsilon, T(0)));
        const T tiny = nextUp(T(0));
        assert(approxEqual(cauchyInvCDF(tiny, T(0), tiny), -T(M_1_PI), 8 * T.epsilon, T(0)));
        // scale/p overflows, but division by pi leaves a finite result.
        const T scaledTail = ldexp(T(M_1_PI), T.max_exp);
        assert(approxEqual(cauchyInvCDF(T.min_normal / 2, T(0), T(2)),
            -scaledTail, 8 * T.epsilon, T(0)));
        // The normal-probability tail path also preserves small scales.
        assert(approxEqual(cauchyInvCDF(T.min_normal, T(0), T.min_normal),
            -T(M_1_PI), 8 * T.epsilon, T(0)));
        assert(cauchyInvCDF(T(0)) == -T.infinity);
        assert(cauchyInvCDF(T(1)) == T.infinity);
        assert(cauchyInvCDF(T(.5)) == 0);
        foreach (cutoff; [T(.25), T(.75)])
        {
            const T at = cauchyInvCDF(cutoff);
            assert(approxEqual(at, cutoff == T(.25) ? T(-1) : T(1), 8 * T.epsilon, T(0)));
            assert(approxEqual(cauchyInvCDF(nextDown(cutoff)), at, 8 * T.epsilon, T(0)));
            assert(approxEqual(cauchyInvCDF(nextUp(cutoff)), at, 8 * T.epsilon, T(0)));
        }
    }}
}

// A finite standardized value survives an overflowing location subtraction.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual, fabs, log;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T scale = T.max * T(0.75);
        foreach (sign; [T(-1), T(1)])
        {
            const T x = sign * scale;
            const T location = -x;
            const T z = sign * 2;
            const T expected = cauchyPDF(z) / scale;
            const T actual = cauchyPDF(x, location, scale);
            assert(actual > 0);
            assert(fabs(actual - expected) <= 8 * T.min_normal * T.epsilon);
            assert(approxEqual(cauchyLPDF(x, location, scale),
                cauchyLPDF(z) - log(scale), 32 * T.epsilon, T(0)));
            assert(approxEqual(cauchyCDF(x, location, scale),
                cauchyCDF(z), 32 * T.epsilon, T(0)));
            assert(approxEqual(cauchyCCDF(x, location, scale),
                cauchyCCDF(z), 32 * T.epsilon, T(0)));
        }
    }}
}

// Reciprocal arctangents retain small tails without cancellation or ratio overflow.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: isNaN, nextDown, nextUp;
    import mir.math.common: fabs, approxEqual;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T inversePi = T(0.318309886183790671537767526745028724L);
        const T large = 1 / T.epsilon;
        // atan(1/large) differs from 1/large by less than working precision.
        const T expected = inversePi / large;
        assert(approxEqual(cauchyCDF(-large), expected, 4 * T.epsilon, T(0)));
        assert(cauchyCCDF(large) == cauchyCDF(-large));
        assert(cauchyCDF(-T.infinity) == 0);
        assert(cauchyCDF(T.infinity) == 1);
        assert(cauchyCCDF(T.infinity) == 0);
        assert(cauchyCCDF(-T.infinity) == 1);
        assert(cauchyCDF(T.nan).isNaN);
        assert(cauchyCCDF(T.nan).isNaN);
        assert(cauchyCDF(T(0)) == T(.5));
        assert(cauchyCDF(-T(0)) == T(.5));
        // Check both sides of the reciprocal-identity cutoff.
        foreach (x; [nextDown(T(-1)), T(-1), nextUp(T(-1))])
            assert(approxEqual(cauchyCDF(x), T(.25), 4 * T.epsilon, T(0)));

        const T unit = T.min_normal * T.epsilon;
        foreach (scale; [T.min_normal / 4, unit * 16])
        {
            const T tail = inversePi * scale;
            assert(cauchyCDF(T(-1), T(0), scale) > 0);
            assert(fabs(cauchyCDF(T(-1), T(0), scale) - tail) <= unit);
            assert(cauchyCCDF(T(1), T(0), scale) == cauchyCDF(T(-1), T(0), scale));
            assert(cauchyCDF(T(0), T(1), scale) == cauchyCDF(T(-1), T(0), scale));
            assert(cauchyCDF(-T.infinity, T(0), scale) == 0);
            assert(cauchyCCDF(T.infinity, T(0), scale) == 0);
        }
        // The distance also overflows; the reciprocal still fits.
        const T tail = ((inversePi / T.max) / 2) / 2;
        const T actual = cauchyCDF(-T.max, T.max, T(.5));
        assert(actual > 0);
        assert(fabs(actual - tail) <= 2 * unit);
        assert(cauchyCCDF(T.max, -T.max, T(.5)) == actual);
    }}
    // Independent arctangent reference, rounded from 100-digit arithmetic.
    assert(approxEqual(cauchyCCDF(1e20),
        3.18309886183790671537767526745028724e-21, 4 * double.epsilon, 0.0));
}

// Recover densities before dividing by a small scale can amplify underflow.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: ldexp, isNaN;
    import mir.math.common: fabs, log, approxEqual;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T inversePi = T(0.318309886183790671537767526745028724L);
        const T logPi = T(1.14472988584940017414342735135305871L);
        const T unit = T.min_normal * T.epsilon;
        // All references below neglect a relative correction smaller than epsilon.
        foreach (scale; [ldexp(T(1), -T.max_exp / 2 - 4), T.min_normal / 4, unit * 16])
        {
            const T expected = scale * inversePi;
            foreach (sign; [T(-1), T(1)])
            {
                const T actual = cauchyPDF(sign, T(0), scale);
                assert(actual > 0);
                assert(fabs(actual - expected) <= 4 * T.epsilon * expected + unit);
                assert(approxEqual(cauchyLPDF(sign, T(0), scale),
                    log(scale) - logPi, 8 * T.epsilon, T(0)));
            }
            assert(cauchyPDF(T(0), T(1), scale) == cauchyPDF(T(-1), T(0), scale));
            assert(cauchyPDF(T.infinity, T(0), scale) == 0);
            assert(cauchyLPDF(T.infinity, T(0), scale) == -T.infinity);
            assert(cauchyPDF(T.nan, T(0), scale).isNaN);
            assert(cauchyLPDF(T.nan, T(0), scale).isNaN);
        }
        // A subnormal standard density can scale back into the normal range.
        const T distance = ldexp(T(1), -T.max_exp / 4);
        const T expected = (unit / distance) * (inversePi / distance);
        assert(approxEqual(cauchyPDF(distance, T(0), unit), expected, 4 * T.epsilon, unit));
        // Overflowing subtraction still has a finite logarithmic density.
        const T expectedLog = log(T(.5)) - 2 * (log(T.max) +
            T(0.693147180559945309417232121458176568L)) - logPi;
        assert(approxEqual(cauchyLPDF(T.max, -T.max, T(.5)), expectedLog, 8 * T.epsilon, T(0)));
    }}
    // Independent 100-digit references for the represented double scale.
    assert(approxEqual(cauchyPDF(1.0, 0.0, 1e-200),
        3.183098861837906658401040881e-201, 4 * double.epsilon, 0.0));
    assert(approxEqual(cauchyLPDF(1.0, 0.0, double.min_normal / 4),
        -710.92744277923339701738912, 4 * double.epsilon, 0.0));
}

// A location can cancel an overflowing inverse-CDF offset.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual, fabs;
    import std.math: nextUp, nextDown;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T scale = T.max / 2;
        const T sqrtTwo = T(1.41421356237309504880168872420969808L);
        foreach (p; [T(.125), T(.875)])
        {
            const T sign = p < T(.5) ? T(-1) : T(1);
            const T location = -sign * scale;
            const T actual = cauchyInvCDF(p, location, scale);
            // cot(pi/8)=1+sqrt(2); the location removes the unit term.
            assert(approxEqual(actual / scale, sign * sqrtTwo, 16 * T.epsilon, T(0)));
            assert(approxEqual(cauchyCDF(actual, location, scale), p, 16 * T.epsilon, T(0)));
            assert(cauchyInvCDF(p, -location, scale) == sign * T.infinity);
            assert(cauchyInvCDF(p, T(0), scale) == sign * T.infinity);
        }
        // Halving cannot recover a quantile whose final magnitude exceeds max.
        assert(cauchyInvCDF(T(.03125), T.max, scale) == -T.infinity);
        assert(cauchyInvCDF(T(.96875), -T.max, scale) == T.infinity);
        const T tinyP = 16 * T.min_normal * T.epsilon;
        const T tinyScale = (tinyP * T.max) * 4;
        // cot(pi*p) ~ 1/(pi*p); reference is 1/2 - 4/pi.
        const T expected = T(-0.773239544735162686151070106980114896L);
        assert(approxEqual(cauchyInvCDF(tinyP, scale, tinyScale) / T.max,
            expected, 16 * T.epsilon, T(0)));
        assert(cauchyInvCDF(tinyP, -scale, tinyScale) == -T.infinity);
        assert(cauchyInvCDF(T(0), scale, tinyScale) == -T.infinity);
        assert(cauchyInvCDF(T(1), -scale, tinyScale) == T.infinity);
        assert(cauchyInvCDF(T(.25)) == -1);
        assert(cauchyInvCDF(T(.75)) == 1);
        assert(cauchyInvCDF(T(.25), T.max, T.max) == 0);
        assert(cauchyInvCDF(T(.75), -T.max, T.max) == 0);
        assert(cauchyInvCDF(T(.5), scale, T.max) == scale);
        foreach (p; [nextDown(T(.25)), nextUp(T(.25)), nextDown(T(.75)), nextUp(T(.75))])
            assert(approxEqual(cauchyInvCDF(p), p < T(.5) ? T(-1) : T(1),
                16 * T.epsilon, T(0)));
    }}
}
