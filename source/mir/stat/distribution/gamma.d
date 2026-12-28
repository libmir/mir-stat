/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Gamma_distribution, Gamma Distribution).

This module uses the shape/scale parameterization of the gamma distribution. To
use the shape/rate parameterization, pass $(D 1 / rate) as the scale parameter.

The shape and scale must be positive, and observations must satisfy $(D x >= 0).
The default scale is one. The mean is $(D shape * scale) and the variance is
$(D shape * scale * scale). The inverse CDF accepts both probability endpoints.

The special-value tables assume finite distribution parameters in the stated
domain. Finite expressions are subject to floating-point rounding and range
limits. Contract violations are not prescribed return values: disabling
contracts does not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: Ilia Ki, John Michael Hall

Copyright: 2022-3 Mir Stat Authors.

+/

module mir.stat.distribution.gamma;

version(mir_stat_test) version = mir_stat_test_gamma_integer_shape;

import mir.internal.utility: isFloatingPoint;
import mir.bignum.fp: Fp;
private import mir.stat.distribution.internal.fp_probability: fpProbabilityValid;

private @safe pure nothrow @nogc
T gammaPDFExp(T)(const T logDensity)
{
    import mir.math.common: exp;
    import mir.math.constant: LN2;

    // Older Windows UCRT exp implementations can skip the least subnormal.
    // Below log(2 * tiny), let multiplication round the final density.
    enum T cutoff = T((T.min_exp - T.mant_dig + 1) * LN2);
    if (logDensity < cutoff)
    {
        const T root = exp(logDensity / 2);
        return root * root;
    }
    return exp(logDensity);
}

/++
Computes the gamma probability density function (PDF).

`shape` values less than `1` are supported when it is a floating point type.

If `shape` is passed as a `size_t` type (or a type convertible to that), then the
direct PDF calculation uses the relationship with the Poisson distribution (i.e.
replacing the `gamma` function with the `factorial`).

Both overloads use a logarithmic fallback when the direct calculation overflows
or loses precision through underflow. The integer-shape overload retains the
integer shape and uses a log-factorial in that fallback. Its direct factorial
calculation is limited to shapes at most 32. Near the mean, both overloads use
a centered logarithmic calculation for shapes at least 32 to avoid subtracting
large, nearly equal terms.

Returns a density, which may exceed one; it is not a point probability.
The $(D shape < 1) row applies only to the floating-point shape overload.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0), $(D 0 < shape && shape < 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 0), $(D shape == 1)) $(TD $(D 1 / scale)))
    $(TR $(TD $(D x == 0), $(D shape > 1)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x < 0) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate PDF
    shape = positive shape parameter
    scale = positive scale parameter (default: one)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Gamma_distribution, Gamma Distribution)
+/
@safe pure nothrow @nogc
T gammaPDF(T)(const T x, const T shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: exp, pow, log, fabs;
    import mir.stat.distribution.internal.gamma: centeredGammaLPDF;
    import std.mathspecial: gamma, logGamma;
    
    if (x == 0) {
        if (shape > 1) {
            return 0;
        } else if (shape < 1) {
            return T.infinity;
        } else {
            return 1 / scale;
        }
    }

    const T x_scale = x / scale;
    if (shape >= 32 && shape < T.infinity && fabs(x_scale - shape) < shape * T(0.5))
        return gammaPDFExp(centeredGammaLPDF(shape, (x_scale - shape) / shape, log(scale)));
    const T decay = exp(-x_scale);
    const T density = decay * pow(x_scale, shape - 1) / cast(T) gamma(shape);
    // Keep the direct calculation when its intermediates retain precision.
    // A subnormal density can become significant after division by scale.
    if (x_scale >= T.min_normal && decay >= T.min_normal
        && density >= T.min_normal && density < T.infinity)
        return density / scale;

    if (x_scale == T.infinity && shape < T.infinity)
        return 0;
    // A subnormal x / scale may already have lost significant digits.
    const T logRatio = x_scale >= T.min_normal ? log(x_scale) : log(x) - log(scale);
    return gammaPDFExp((shape - 1) * logRatio - x_scale - cast(T) logGamma(shape) - log(scale));
}

/// ditto
@safe pure nothrow @nogc
T gammaPDF(T)(const T x, const size_t shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: exp, log, pow, fabs;
    import mir.stat.distribution.internal.gamma: centeredGammaLPDF;
    import mir.math.numeric: factorial;
    import mir.math.internal.log_binomial: logFactorial;

    if (x == 0) {
        if (shape > 1) {
            return 0;
        } else {
            return 1 / scale;
        }
    }

    const T x_scale = x / scale;
    if (shape >= 32)
    {
        const real d = gammaIntegerDeviation(cast(real) x / scale, shape);
        if (fabs(d) < 0.5L)
            return cast(T) gammaPDFExp(centeredGammaLPDF(
                cast(real) shape, d, log(cast(real) scale)));
    }
    // Bound the O(shape) factorial calculation, including when the direct
    // result would be discarded. Large shapes use the logarithmic paths.
    if (shape <= 32 && x_scale >= T.min_normal && x_scale < T.infinity)
    {
        const T decay = exp(-x_scale);
        const T density = decay * pow(x_scale, shape - 1) / cast(T) factorial(shape - 1);
        // Preserve the ordinary calculation while its intermediates are normal.
        // A subnormal density may lose digits that division by scale magnifies.
        if (decay >= T.min_normal && density >= T.min_normal && density < T.infinity)
            return density / scale;
    }

    if (x_scale == T.infinity)
        return 0;
    // Shape one is exponential. For a subnormal ratio exp(-x_scale) rounds
    // to one; keep the direct reciprocal rather than round-trip through logs.
    if (shape == 1 && x_scale < T.min_normal)
        return 1 / scale;

    // Include the scale before exponentiation so an unscaled density cannot
    // underflow before division restores a representable result. Reconstruct
    // the log-ratio when the division itself has lost significant digits.
    const real logRatio = x_scale >= T.min_normal
        ? log(cast(real) x_scale) : log(cast(real) x) - log(cast(real) scale);
    return cast(T) gammaPDFExp((shape - 1) * logRatio - cast(real) x_scale
        - logFactorial!real(shape - 1) - log(cast(real) scale));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    2.0.gammaPDF(3.0).shouldApprox == 0.2706706;
    2.0.gammaPDF(3.0, 4.0).shouldApprox == 0.01895408;
    // Calling with `size_t` uses factorial function instead of gamma, but
    // produces same results
    2.0.gammaPDF(3).shouldApprox == 2.0.gammaPDF(3.0);
    2.0.gammaPDF(3, 4.0).shouldApprox == 2.0.gammaPDF(3.0, 4.0);
}

//
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should, shouldApprox;

    // check integer, x = 0
    0.0.gammaPDF(2).should == 0;
    0.0.gammaPDF(1).should == 1;
    0.0.gammaPDF(1, 4).shouldApprox == 0.25;

    // check float, x = 0
    0.0.gammaPDF(2.0).should == 0;
    0.0.gammaPDF(1.0).should == 1;
    0.0.gammaPDF(0.5).should == double.infinity;
    0.0.gammaPDF(2.0, 4.0).should == 0;
    0.0.gammaPDF(1.0, 4.0).shouldApprox == 0.25;
    0.0.gammaPDF(0.5, 4.0).should == double.infinity;

    // check integer
    0.5.gammaPDF(3).shouldApprox == 0.07581633;
    3.5.gammaPDF(4, 2.5).shouldApprox == 0.0451108;

    // check float, shape >= 1
    1.25.gammaPDF(1.0).shouldApprox == 0.2865048;
    1.25.gammaPDF(1.0, 0.5).shouldApprox == 0.16417;
    1.5.gammaPDF(2.5, 0.5).shouldApprox == 0.3892174;

    // check float, shape < 1
    0.005.gammaPDF(0.01).shouldApprox == 1.898102;
    1.5.gammaPDF(0.25).shouldApprox == 0.04540553;
    3.0.gammaPDF(0.5, 2.0).shouldApprox == 0.05139344;
}

/// At zero, the shape determines the density; integer shape one has the same limit.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(gammaPDF(0.0, 0.5, 2.0) == double.infinity);
    assert(gammaPDF(0.0, 1.0, 2.0) == 0.5);
    assert(gammaPDF(0.0, 2.0, 2.0) == 0.0);
    assert(gammaPDF(0.0, size_t(1), 2.0) == 0.5);
}

/++
Computes the density of a gamma distribution using guarded extended precision.
Severe cancellation can reduce the number of accurate significand bits.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    I = integer shape type for the integer overload
    shape = finite positive shape, or an integer from 1 through $(D size_t.max)
    scale = finite positive scale (default: one)

Returns:
    The density as $(D T). At zero the result is positive infinity for
    shapes below one, the reciprocal scale for shape one, and
    zero for shapes above one. At positive infinity the result is
    zero.
+/
@safe pure nothrow @nogc
T gammaPDF(T)(const T x, const T shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size))
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)), "x must be nonnegative")
    in (!shape.sign && !!shape.coefficient && shape.exponent != long.max, "shape must be finite and positive")
    in (!scale.sign && !!scale.coefficient && scale.exponent != long.max, "scale must be finite and positive")
{
    import mir.stat.distribution.internal.fp_gamma: gammaDensity;
    return gammaDensity!false(x, shape, scale);
}

/// ditto
@safe pure nothrow @nogc
T gammaPDF(T, I = size_t)(const T x, const I shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size) && __traits(isIntegral, I))
    in (shape > 0, "shape must be positive")
    in (I.sizeof <= size_t.sizeof || shape <= size_t.max, "integer shape must fit size_t")
{
    import mir.bignum.fixed: UInt;
    return gammaPDF(x, T(UInt!(size_t.sizeof * 8)(cast(size_t)shape)), scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gammaPDF(T(0), 1, T(2)) == T(0.5));
    assert(gammaPDF(T(1), T(2)) == gammaPDF(T(1), 2));
}

version(mir_stat_test_gamma_integer_shape)
@system unittest
{
    checkGammaIntegerShape!gammaPDF();
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    alias U = UInt!64;
    const density = gammaPDF(T(1.5), T(0.75), T(2));
    assert(density == T(false, -66, U(0xd41483a1f7af20bfUL)));
    assert(approxEqual(cast(double)density, gammaPDF(1.5, 0.75, 2.0)));
    const x = T(false, 252, U(1));
    const shape = T(false, 189, U(0x8000000000000001UL));
    const scale = T(false, -63, U(0x7fffffffffffffffUL));
    assert(gammaPDF(x, shape, scale) == T(false, -192, U(0xf7c72c7198b9bb86UL)));
    assert(gammaPDF(T(1), 1, T(3)) == T(false, -66, U(0xf49376174c9c3362UL)));
    assert(gammaPDF(T(5), 64, T(0.25)) == T(false, -108, U(0xacbc6c6448baf92bUL)));
    assert(gammaPDF(T(0), T(0.5)).isInfinity);
    assert(!gammaPDF(T(0), 2).coefficient);
    const tiny = T(false, long.min, U(1));
    const huge = T(false, long.max - 1, U(4));
    // x*s = 1 and x/s is below the Fp floor: f rounds to 1/sqrt(pi).
    assert(gammaPDF(tiny, T(0.5), huge) == T(false, -64, U(0x906eba8214db688dUL)));
    assert(gammaPDF(T(false, long.min, U(3)), 2, T(2)) == tiny);
    assert(!gammaPDF(huge, 1, tiny).coefficient);
    assert(gammaPDF(huge, T(0.75), tiny) == T(0));
    assert(gammaPDF(tiny, tiny) == T(1));
    // MPFR references across the exact-product budget and shape limit.
    const high = U(1) << 63;
    assert(gammaPDF(T(1), 8, T(false, -63, high + 1)) ==
        T(false, -77, U(0x991341943d56bfefUL)));
    assert(gammaPDF(T(1), 8, T(false, -63, high + 4)) ==
        T(false, -77, U(0x991341943d56bfd6UL)));
    assert(gammaPDF(T(1), 32) == T(false, -178, U(0xeddf37ab0cf9bcabUL)));
    assert(gammaPDF(T(1), 33) == T(false, -183, U(0xeddf37ab0cf9bcabUL)));
    // At unit scale and x=k*sqrt(min), the shape-three prefactor
    // is k^2/2 subnormal units. The decay places odd k below the tie.
    foreach (uint k; 1 .. 32)
    {
        const rootScaled = T(false, long.min / 2, U(k));
        const expected = k*k / 2;
        const value = gammaPDF(rootScaled, 3);
        assert(value.coefficient == expected);
        if (expected) assert(value.exponent == long.min);
    }
    // The prefactor (4*k+2)/4 is exactly halfway on the subnormal
    // grid. Every positive observation has a strictly negative decay
    // exponent, so both midpoint parities round to k.
    foreach (uint k; 0 .. 16)
    {
        foreach (uint offset; 1 .. 4)
        {
            const xNear = T(false, long.min, U(4*k + offset));
            const expected = k + (offset == 3);
            const value = gammaPDF(xNear, T(2), T(2));
            assert(value.coefficient == expected);
            if (expected) assert(value.exponent == long.min);
        }
    }
}

/++
Computes the gamma cumulative distribution function (CDF).

Returns the lower-tail probability $(D P(X <= x)).

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 1)))
    $(TR $(TD $(D x < 0) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate CDF
    shape = positive shape parameter
    scale = positive scale parameter (default: one)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Gamma_distribution, Gamma Distribution)
+/
@safe pure nothrow @nogc
T gammaCDF(T)(const T x, const T shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import std.mathspecial: gammaIncomplete;
    import mir.math.common: exp;
    const T ratio = x / scale;
    if (x > 0 && ratio < T.min_normal && shape < T.infinity)
        return exp(gammaSmallRatioLogCDF(x, shape, scale));
    return gammaIncomplete(shape, ratio);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    2.0.gammaCDF(5).shouldApprox == 0.05265302;
    1.0.gammaCDF(5, 0.5).shouldApprox == 0.05265302;
}

// checking some more extreme values for shape and others
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;
    0.5.gammaCDF(2, 1.5).shouldApprox == 0.04462492;
    0.25.gammaCDF(0.5, 4).shouldApprox == 0.276326;
    0.0625.gammaCDF(0.5).shouldApprox == 0.276326;
    0.0625.gammaCDF(2).shouldApprox == 0.001873621;
    0.00007854393.gammaCDF(0.5).shouldApprox == 0.01;
    10.gammaCDF(2, 1.5).shouldApprox == 0.9902431;
    5.gammaCDF(0.5, 1.5).shouldApprox == 0.9901767;
    6.666666.gammaCDF(2).shouldApprox == 0.9902431;
    3.333333.gammaCDF(0.5).shouldApprox == 0.9901767;
}

/++
Evaluates the lower gamma tail using guarded incomplete-gamma arithmetic.

Params:
    T = extended-precision type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    I = integer shape type for the integer overload
    shape = finite positive shape, or an integer from 1 through $(D size_t.max)
    scale = finite positive scale (default: one)

Returns:
    The lower probability P(X <= x) as $(D T), including 0 at zero and
    1 at positive infinity. The series and continued fraction allow up
    to 32768 terms. For shapes of 65536 or more, integrate outward on a
    grid scaled to the local decay length. The transition allows up to
    $(D 4 * (bits + 128)) unit intervals for a $(D bits)-bit result. An
    exhausted evaluation returns NaN. Correct rounding is unproven.
+/
@safe pure nothrow @nogc
T gammaCDF(T)(const T x, const T shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size))
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)), "x must be nonnegative")
    in (!shape.sign && !!shape.coefficient && shape.exponent != long.max, "shape must be finite and positive")
    in (!scale.sign && !!scale.coefficient && scale.exponent != long.max, "scale must be finite and positive")
{
    import mir.stat.distribution.internal.fp_gamma: gammaTail;
    return gammaTail!false(x, shape, scale);
}

/// ditto
@safe pure nothrow @nogc
T gammaCDF(T, I = size_t)(const T x, const I shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size) && __traits(isIntegral, I))
    in (shape > 0, "shape must be positive")
    in (I.sizeof <= size_t.sizeof || shape <= size_t.max, "integer shape must fit size_t")
{
    import mir.bignum.fixed: UInt;
    return gammaCDF(x, T(UInt!(size_t.sizeof * 8)(cast(size_t)shape)), scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gammaCDF(T(0), 2) == T(0));
}

version(mir_stat_test_gamma_integer_shape)
@system unittest
{
    checkGammaIntegerShape!gammaCDF();
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    alias U = UInt!64;
    const x = 0.375;
    const a = 0.125;
    const ref64 = T(false, -64, U(0xe75dd33e5cae1771UL));
    assert(gammaCDF(T(x), T(a)) == ref64);
    assert(approxEqual(gammaCDF(x, a), cast(double)ref64));
    assert(gammaCDF(T(128), T(2)) == T(1));
    const floor = T(false, long.min, U(1));
    assert(gammaCDF(floor, T(1)) == floor);
    // z^2/2 is exactly 4.5 subnormal quanta. P(2,z) lies below it.
    const z = T(false, long.min / 2, U(3));
    assert(gammaCDF(z, T(2)) == T(false, long.min, U(4)));
    const wide = T(false, 300, U(1));
    assert(gammaCDF(wide, wide) == T(0.5));
    assert(gammaCDF(T(65535), T(65536)) == T(false, -65, U(18408414761497265564UL)));
    enum k = long.max - 200;
    assert(gammaCDF(T(false, -k, U(1)), T(0.5), T(false, k, U(1))) ==
        T(false, -k - 63, U(10407460856758233229UL)));
    assert(gammaCDF(T(1), wide) == T(0));
    assert(gammaCDF(T(false, long.max, U(0)), T(2)) == T(1));
    alias V = Fp!128;
    alias H = UInt!128;
    enum ref128 = H.fromHexString("85265be7694d845734eb3524b9d34d79");
    assert(gammaCDF(V(2.25), V(2.5)) == V(false, -128, ref128));
}

/++
Computes the gamma complementary cumulative distribution function (CCDF).

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x < 0) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate CCDF
    shape = positive shape parameter
    scale = positive scale parameter (default: one)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Gamma_distribution, Gamma Distribution)
+/
@safe pure nothrow @nogc
T gammaCCDF(T)(const T x, const T shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import std.mathspecial: gammaIncompleteCompl;
    import std.math: expm1;
    const T ratio = x / scale;
    if (x > 0 && ratio < T.min_normal && shape < T.infinity)
        return -expm1(gammaSmallRatioLogCDF(x, shape, scale));
    return gammaIncompleteCompl(shape, ratio);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    2.0.gammaCCDF(5).shouldApprox == 0.947347;
    1.0.gammaCCDF(5, 0.5).shouldApprox == 0.947347;
}

// checking some more extreme values for shape and others
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.5.gammaCCDF(2, 1.5).shouldApprox == 0.9553751;
    0.25.gammaCCDF(0.5, 4).shouldApprox == 0.7236736;
    0.0625.gammaCCDF(0.5).shouldApprox == 0.7236736;
    0.0625.gammaCCDF(2).shouldApprox == 0.9981264;
    0.00007854393.gammaCCDF(0.5).shouldApprox == 0.99;
    10.gammaCCDF(2, 1.5).shouldApprox == 0.009756859;
    5.gammaCCDF(0.5, 1.5).shouldApprox == 0.009823275;
    6.666666.gammaCCDF(2).shouldApprox == 0.009756865;
    3.333333.gammaCCDF(0.5).shouldApprox == 0.009823278;
}

/++
Evaluates the strict upper gamma tail using guarded incomplete-gamma arithmetic.

Params:
    T = extended-precision type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    I = integer shape type for the integer overload
    shape = finite positive shape, or an integer from 1 through $(D size_t.max)
    scale = finite positive scale (default: one)

Returns:
    The strict upper probability P(X > x) as $(D T), including 1 at zero and
    0 at positive infinity. The series and continued fraction allow up
    to 32768 terms. For shapes of 65536 or more, integrate outward on a
    grid scaled to the local decay length. The transition allows up to
    $(D 4 * (bits + 128)) unit intervals for a $(D bits)-bit result. An
    exhausted evaluation returns NaN. Correct rounding is unproven.
+/
@safe pure nothrow @nogc
T gammaCCDF(T)(const T x, const T shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size))
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)), "x must be nonnegative")
    in (!shape.sign && !!shape.coefficient && shape.exponent != long.max, "shape must be finite and positive")
    in (!scale.sign && !!scale.coefficient && scale.exponent != long.max, "scale must be finite and positive")
{
    import mir.stat.distribution.internal.fp_gamma: gammaTail;
    return gammaTail!true(x, shape, scale);
}

/// ditto
@safe pure nothrow @nogc
T gammaCCDF(T, I = size_t)(const T x, const I shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size) && __traits(isIntegral, I))
    in (shape > 0, "shape must be positive")
    in (I.sizeof <= size_t.sizeof || shape <= size_t.max, "integer shape must fit size_t")
{
    import mir.bignum.fixed: UInt;
    return gammaCCDF(x, T(UInt!(size_t.sizeof * 8)(cast(size_t)shape)), scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gammaCCDF(T(0), 2) == T(1));
}

version(mir_stat_test_gamma_integer_shape)
@system unittest
{
    checkGammaIntegerShape!gammaCCDF();
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    alias U = UInt!64;
    const x = 0.375;
    const a = 0.125;
    const ref64 = T(false, -67, U(0xc511660d1a8f4476UL));
    assert(gammaCCDF(T(x), T(a)) == ref64);
    assert(approxEqual(gammaCCDF(x, a), cast(double)ref64));
    assert(gammaCCDF(T(128), T(2)) == T(false, -241, U(0xa2b8bb3c118808f5UL)));
    const tiny = T(false, -800, U(1));
    assert(gammaCCDF(T(0.25), tiny) == T(false, -863, U(0x85ab0da95bb8d9cbUL)));
    const floor = T(false, long.min, U(1));
    assert(gammaCCDF(T(0.25), floor) == floor);
    assert(gammaCCDF(T(1), floor) == T(0));
    const inf = T(false, long.max, U(0));
    assert(gammaCCDF(inf, T(3)) == T(0));
    assert(gammaCCDF(T(1), T(1)) == T(false, -65, U(0xbc5ab1b16779be35UL)));
}

/++
Computes the gamma inverse cumulative distribution function (InvCDF).

Lower-tail probabilities are inverted directly, without first subtracting
them from one. If the unscaled quantile underflows, the scale is applied in
logarithmic form so a representable scaled result can be retained.

Very large shapes can be slow with Phobos versions before DMD 2.112.1, which
use a power series to evaluate the lower cumulative probability near the mean.

Returns the quantile at cumulative probability $(D p).

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate InvCDF
    shape = positive shape parameter
    scale = positive scale parameter (default: one)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Gamma_distribution, Gamma Distribution)
+/
@safe pure nothrow @nogc
T gammaInvCDF(T)(const T p, const T shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import std.mathspecial: gammaIncompleteComplInverse;
    if (p >= T(0.5))
    {
        const real x = gammaIncompleteComplInverse(shape, 1 - p);
        // Small shapes can have tiny quantiles even above the median. Recover
        // these in log space before applying a scale that may restore them.
        if (x >= T.min_normal || p == 1 || !(shape < 1))
            return cast(T) (x * scale);
    }
    return cast(T) gammaLowerInvCDF(p, shape, scale);
}

// Work in real, as does the complementary inverse used for the upper half.
// Keeping the lower probability avoids losing it in the subtraction 1-p.
private @safe pure nothrow @nogc
real gammaLowerInvCDF(const real p, const real shape, const real scale)
{
    import std.math: exp, log, log1p, fabs;
    import std.mathspecial: gammaIncomplete, logGamma;
    import std.numeric: findRoot;

    if (shape == real.infinity)
        return real.nan;
    if (p == 0)
        return 0 * scale;

    // Near the mean, solve in x rather than log(x). This avoids cancellation
    // in the logarithmic derivative for large shapes. Phobos 2.112.1 added a
    // faster incomplete-gamma implementation here; older versions can be slow.
    if (shape > 25 && p >= gammaIncomplete(shape, 0.8L * shape))
        return findRoot((real x) => gammaIncomplete(shape, x) - p,
            0.8L * shape, shape) * scale;

    const real logP = log(p);
    const real logGammaNext = shape < 1 ? logGamma(1 + shape)
        : logGamma(shape) + log(shape);
    // P(a,x) <= x^a/Gamma(a+1), so this is a lower bound on log(x).
    // For p < 1/2 the quantile is below the mean a, giving the upper bound.
    // The upper-half fallback is only used for a < 1: a unit-scale gamma
    // with this shape is stochastically smaller than a shape-one exponential,
    // whose quantile -log(1-p) supplies an upper bound instead.
    real low = (logP + logGammaNext) / shape;
    real high = p < 0.5L ? log(shape) : log(-log1p(-p));
    real y = low;
    if (y == -real.infinity)
        return exp(y + log(scale));

    foreach (iteration; 0 .. 128)
    {
        const real x = exp(y);
        // P(a,x) = exp(a*log(x)-x)/Gamma(a+1) * sum,
        // sum = 1 + x/(a+1) + x^2/((a+1)*(a+2)) + ... .
        real term = 1;
        real sum = 1;
        bool converged;
        foreach (n; 1 .. 100_000)
        {
            term *= x / (shape + n);
            sum += term;
            if (term <= real.epsilon * sum)
            {
                converged = true;
                break;
            }
        }
        if (!converged)
            return real.nan;

        const real residual = shape * y - x - logGammaNext + log(sum) - logP;
        // d(log(P))/d(log(x)) = a/sum. Newton steps therefore remain useful
        // even when x, P, or the ordinary density would underflow.
        const real step = residual / (shape / sum);
        if (fabs(step) <= 4 * real.epsilon * (1 + fabs(y)))
            break;
        if (residual > 0)
            high = y;
        else
            low = y;
        real next = y - step;
        if (!(next > low && next < high))
            next = low + (high - low) / 2;
        if (next == y)
            break;
        y = next;
        if (iteration == 127)
            return real.nan;
    }

    const real x = exp(y);
    if (x >= real.min_normal)
        return x * scale;
    // Apply the scale before exponentiation if the unscaled quantile is
    // subnormal or zero. A large scale may restore a representable result.
    return exp(y + log(scale));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.05.gammaInvCDF(5).shouldApprox == 1.97015;
    0.05.gammaInvCDF(5, 0.5).shouldApprox == 0.9850748;
}

// checking some more extreme values for shape and others
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;
    0.04.gammaInvCDF(2, 1.5).shouldApprox == 0.4703589;
    0.27.gammaInvCDF(0.5, 4).shouldApprox == 0.2382233;
    0.27.gammaInvCDF(0.5).shouldApprox == 0.05955582;
    0.002.gammaInvCDF(2).shouldApprox == 0.06461886;
    0.01.gammaInvCDF(0.5).shouldApprox == 0.00007854393;
    0.99.gammaInvCDF(2, 1.5).shouldApprox == 9.957528;
    0.99.gammaInvCDF(0.5, 1.5).shouldApprox == 4.976172;
    0.99.gammaInvCDF(2).shouldApprox == 6.638352;
    0.99.gammaInvCDF(0.5).shouldApprox == 3.317448;
}

// Lower probabilities and scaled quantiles survive intermediate underflow.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: log, nextDown, nextUp;
    import mir.math.common: approxEqual;
    import mir.math.constant: PI;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Shape one is exponential: -log(1-p) = p + O(p^2).
        const T p = T.epsilon * T.epsilon;
        assert(approxEqual(gammaInvCDF(p, T(1), 1 / p), T(1),
            16 * T.epsilon * (1 - log(p)), T(0)));

        // For shape 1/2, P(1/2,x) = erf(sqrt(x)), hence the small-p
        // quantile is pi*p^2/4 + O(p^4). Its unscaled value can underflow
        // even real, but the scaled result is normal in T.
        const T tinyP = 16 * T.min_normal;
        const T expected = T(PI / 4) * tinyP;
        assert(approxEqual(gammaInvCDF(tinyP, T(0.5), 1 / tinyP), expected,
            16 * T.epsilon * (1 - log(tinyP)), T(0)));
        assert(gammaInvCDF(T(0), T(2), T(3)) == 0);
        assert(gammaInvCDF(T(1), T(2), T(3)) == T.infinity);
        foreach (middle; [nextDown(T(0.5)), T(0.5), nextUp(T(0.5))])
            assert(approxEqual(gammaInvCDF(middle, T(1)), -log(1 - middle),
                32 * T.epsilon, T(0)));

        // Independent 80-decimal-digit incomplete-gamma inversion.
        assert(approxEqual(gammaInvCDF(T(1e-20L), T(200)),
            T(95.6946452213520086055421832734165936725L),
            128 * T.epsilon, T(0)));
    }}
    static foreach (T; AliasSeq!(double, real))
    {{
        // Logarithmic evaluation and input rounding are amplified in these
        // very small quantiles, especially for the nonexact shape 0.1.
        assert(approxEqual(gammaInvCDF(T(1e-20L), T(0.1L)),
            T(6.073048362407882531571435593407629104L * 1e-201L),
            4096 * T.epsilon, T(0)));
        assert(approxEqual(gammaInvCDF(T(1e-100L), T(2.5)),
            T(1.616703890291564173611661750815240370L * 1e-40L),
            512 * T.epsilon, T(0)));
    }}
}

// Tiny unscaled quantiles must remain recoverable on both sides of the median.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: ldexp, log, exp, nextDown, nextUp;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T shape = T(1) / (2 * T.max_exp);
        const T scale = ldexp(T(1), T.max_exp - 2);
        // Independent 80-digit references for the exact binary inputs.
        // At these tiny quantiles, P(a,x) = x^a/Gamma(a+1) has a
        // correction far smaller than the precision of the references.
        static if (T.max_exp == 128)
        {
            enum T median = T(4.138201387686505843786461287812758641L * 1e-40L);
            enum T upper = T(5.142350936910122516153090934962000723L * 1e-27L);
        }
        else static if (T.max_exp == 1024)
        {
            enum T median = T(7.811190683306037302813411142333638137L * 1e-310L);
            enum T upper = T(4.497757514169894067039631343546501935L * 1e-205L);
        }
        else
        {
            enum T median = T(1.179832546652321293867668997609491791L * 1e-4933L);
            enum T upper = T(1.728504354429892150970839311825448008L * 1e-3257L);
        }

        T previous = 0;
        foreach (p; [nextDown(T(0.5)), T(0.5), nextUp(T(0.5))])
        {
            const T value = gammaInvCDF(p, shape, scale);
            const T expected = median * exp(log(2 * p) / shape);
            assert(value > 0 && value >= previous);
            // Log-space error is amplified by 1/shape; the result is also
            // subnormal, so allow its final rounding error explicitly.
            assert(approxEqual(value, expected, 16 * T.epsilon / shape,
                2 * nextUp(T(0))));
            previous = value;
        }
        // A smaller shape also needs recovery well above the median.
        assert(approxEqual(gammaInvCDF(T(0.75), shape / 2, scale), upper,
            32 * T.epsilon / shape, T(0)));
    }}
}

version(mir_stat_test)
{
    // Phobos 2.112.1 fixed https://github.com/dlang/phobos/issues/10920.
    // __VERSION__ cannot distinguish 2.112.0 from 2.112.1, so automatic
    // tests conservatively start at 2.113. Explicit opt-in also runs these
    // on 2.112.1 and older frontends; versions without the fix can be slow.
    version(mir_stat_test_extreme_numerics)
        private enum testLargeGammaShapes = true;
    else
        private enum testLargeGammaShapes = __VERSION__ >= 2113;

    static if (testLargeGammaShapes)
    @safe pure nothrow @nogc
    unittest
    {
        import std.meta: AliasSeq;
        import std.math: sqrt;
        import mir.math.common: approxEqual;

        static foreach (T; AliasSeq!(float, double, real))
        {{
            // Independent 80-decimal-digit references.
            assert(approxEqual(gammaInvCDF(T(0.1), T(10000)),
                T(9872.060875049735778499556443787512518L),
                128 * T.epsilon, T(0)));
            assert(approxEqual(gammaInvCDF(T(1e-20L), T(1000000)),
                T(990765.903258275879702339899208327863L),
                128 * T.epsilon, T(0)));
            // At this shape, the first two normal-limit correction terms
            // locate the quantile well within one floating-point step.
            const T shape = T(1e20L);
            const T z = T(-9.262340089798407573717356977875325L);
            const T expected = shape + sqrt(shape) * z + (z * z - 1) / 3;
            assert(approxEqual(gammaInvCDF(T(1e-20L), shape), expected,
                8 * T.epsilon, T(0)));
        }}
    }
}

// confirming consistency with gammaCDF
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    2.0.gammaCDF(5).gammaInvCDF(5).shouldApprox == 2;
    1.0.gammaCDF(5, 0.5).gammaInvCDF(5, 0.5).shouldApprox == 1;
    0.5.gammaCDF(2, 1.5).gammaInvCDF(2, 1.5).shouldApprox == 0.5;
    0.5.gammaCDF(2, 1.5).gammaInvCDF(2, 1.5).shouldApprox == 0.5;
    0.25.gammaCDF(0.5, 4).gammaInvCDF(0.5, 4).shouldApprox == 0.25;
    0.0625.gammaCDF(0.5).gammaInvCDF(0.5).shouldApprox == 0.0625;
    0.0625.gammaCDF(2).gammaInvCDF(2).shouldApprox == 0.0625;
    0.00007854393.gammaCDF(0.5).gammaInvCDF(0.5).shouldApprox == 0.00007854393;
    10.gammaCDF(2, 1.5).gammaInvCDF(2, 1.5).shouldApprox == 10;
    5.gammaCDF(0.5, 1.5).gammaInvCDF(0.5, 1.5).shouldApprox == 5;
    6.666666.gammaCDF(2).gammaInvCDF(2).shouldApprox == 6.666666;
    3.333333.gammaCDF(0.5).gammaInvCDF(0.5).shouldApprox == 3.333333;
}

/++
Evaluates the gamma quantile by comparing guarded incomplete-gamma tails
at midpoints of the result grid, including the subnormal and overflow boundaries.

Params:
    T = extended-precision type with at most 512 significand bits
    p = represented cumulative probability in [0, 1]
    I = integer shape type for the integer overload
    shape = finite positive shape, or an integer from 1 through $(D size_t.max)
    scale = finite positive scale (default: one)

Returns:
    The quantile as $(D T), with zero at $(D p = 0) and positive infinity
    at $(D p = 1). An unresolved tail comparison returns NaN under the
    same work limits as $(D gammaCDF). Rounding is guarded.
+/
@safe pure nothrow @nogc
T gammaInvCDF(T)(const T p, const T shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size))
    in (fpProbabilityValid(p), "p must be in [0, 1]")
    in (!shape.sign && !!shape.coefficient && shape.exponent != long.max, "shape must be finite and positive")
    in (!scale.sign && !!scale.coefficient && scale.exponent != long.max, "scale must be finite and positive")
{
    import mir.stat.distribution.internal.fp_gamma: gammaQuantile;
    return gammaQuantile(p, shape, scale);
}

/// ditto
@safe pure nothrow @nogc
T gammaInvCDF(T, I = size_t)(const T p, const I shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size) && __traits(isIntegral, I))
    in (shape > 0, "shape must be positive")
    in (I.sizeof <= size_t.sizeof || shape <= size_t.max, "integer shape must fit size_t")
{
    import mir.bignum.fixed: UInt;
    return gammaInvCDF(p, T(UInt!(size_t.sizeof * 8)(cast(size_t)shape)), scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gammaInvCDF(T(0), 2) == T(0));
}

version(mir_stat_test_gamma_integer_shape)
@system unittest
{
    checkGammaIntegerShape!gammaInvCDF();
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    alias U = UInt!64;
    const p = 0.9375;
    const a = 0.0625;
    const reference = T(false, -65, U(9816628745057361628UL));
    assert(gammaInvCDF(T(p), T(a)) == reference);
    assert(approxEqual(gammaInvCDF(p, a), cast(double)reference));
    assert(gammaInvCDF(T(0.5), T(2)) == T(false, -63, U(15480018695859049449UL)));
    assert(gammaInvCDF(T(0.5), 1) == T(false, -64, U(0xb17217f7d1cf79acUL)));
    assert(gammaInvCDF(T(1), T(2)).isInfinity);
    assert(gammaInvCDF(T(0.5), T(false, -1000, U(1))) == T(0));
    enum k = long.max - 200;
    assert(gammaInvCDF(T(false, -k, U(1)), T(0.5), T(false, k, U(1))) ==
        T(false, -k - 64, U(14488038916154245685UL)));
    // The mean is a midpoint whose upper grid neighbor has the even
    // significand. The gamma median is strictly on its lower side.
    const large = T(false, 300, U(0x8000000000000001UL));
    assert(gammaInvCDF(T(0.5), large, T(1.5)) == T(false, 300, U(0xc000000000000001UL)));
    assert(gammaInvCDF(T(0.75), T(2), T(false, long.max - 1, U.max)).isInfinity);
}

/++
Computes the gamma log probability density function (LPDF).

`shape` values less than `1` are supported when it is a floating point type.

If `shape` is passed as a `size_t` type (or a type convertible to that), then the
LPDF uses the relationship with the Poisson distribution outside the centered
region (i.e. replacing the `logGamma` function with the `logFactorial`).

Near the mean, both overloads use a centered logarithmic calculation for shapes
at least 32 to avoid subtracting large, nearly equal terms.

Returns the natural logarithm of the density.
The $(D shape < 1) row applies only to the floating-point shape overload.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0), $(D 0 < shape && shape < 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 0), $(D shape == 1)) $(TD $(D -log(scale))))
    $(TR $(TD $(D x == 0), $(D shape > 1)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x < 0) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate LPDF
    shape = positive shape parameter
    scale = positive scale parameter (default: one)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Gamma_distribution, Gamma Distribution)
+/
@safe pure nothrow @nogc
T gammaLPDF(T)(const T x, const T shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: log, fabs;
    import mir.stat.distribution.internal.gamma: centeredGammaLPDF;
    import std.mathspecial: logGamma;

    if (x == 0) {
        if (shape > 1) {
            return -T.infinity;
        } else if (shape < 1) {
            return T.infinity;
        } else {
            return -log(scale);
        }
    }

    const T x_scale = x / scale;
    if (shape >= 32 && shape < T.infinity && fabs(x_scale - shape) < shape * T(0.5))
        return centeredGammaLPDF(shape, (x_scale - shape) / shape, log(scale));
    if (x_scale == T.infinity && shape < T.infinity)
        return -T.infinity;
    // Preserve log(x/scale) if division erases a positive finite argument.
    const T logRatio = x_scale >= T.min_normal ? log(x_scale) : log(x) - log(scale);
    return (shape - 1) * logRatio - x_scale - cast(T) logGamma(shape) - log(scale);
}

/// ditto
@safe pure nothrow @nogc
T gammaLPDF(T)(const T x, const size_t shape, const T scale = 1)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (shape > 0, "shape must be greater than zero")
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: log, fabs;
    import mir.stat.distribution.internal.gamma: centeredGammaLPDF;
    import mir.stat.distribution.poisson: poissonLPMF;

    if (x == 0) {
        if (shape > 1) {
            return -T.infinity;
        } else {
            return -log(scale);
        } // note: shape cannot be equal to zero or less than 1 because it is size_t
    }

    if (shape >= 32)
    {
        const real d = gammaIntegerDeviation(cast(real) x / scale, shape);
        if (fabs(d) < 0.5L)
            return cast(T) centeredGammaLPDF(cast(real) shape, d, log(cast(real) scale));
    }
    return poissonLPMF(shape - 1, x / scale) - log(scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    2.0.gammaLPDF(3.0).shouldApprox == -1.306853;
    2.0.gammaLPDF(3.0, 4.0).shouldApprox == -3.965736;
    // Calling with `size_t` uses log factorial function instead of log gamma,
    // but produces same results
    2.0.gammaLPDF(3).shouldApprox == 2.0.gammaLPDF(3.0);
    2.0.gammaLPDF(3, 4.0).shouldApprox == 2.0.gammaLPDF(3.0, 4.0);
}

// test floating point version
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: exp;
    import mir.test: shouldApprox;

    for (double x = 0; x <= 10; x = x + 0.5) {
        x.gammaLPDF(5.0).exp.shouldApprox == x.gammaPDF(5.0);
        x.gammaLPDF(5.0, 1.5).exp.shouldApprox == x.gammaPDF(5.0, 1.5);
        x.gammaLPDF(1.0).exp.shouldApprox == x.gammaPDF(1.0);
        x.gammaLPDF(1.0, 1.5).exp.shouldApprox == x.gammaPDF(1.0, 1.5);
        x.gammaLPDF(0.5).exp.shouldApprox == x.gammaPDF(0.5);
        x.gammaLPDF(0.5, 1.5).exp.shouldApprox == x.gammaPDF(0.5, 1.5);
    }
}

// test size_t version
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: exp;
    import mir.test: shouldApprox;

    for (double x = 0; x <= 10; x = x + 0.5) {
        x.gammaLPDF(5).exp.shouldApprox == x.gammaPDF(5);
        x.gammaLPDF(5, 1.5).exp.shouldApprox == x.gammaPDF(5, 1.5);
        x.gammaLPDF(1).exp.shouldApprox == x.gammaPDF(1);
        x.gammaLPDF(1, 1.5).exp.shouldApprox == x.gammaPDF(1, 1.5);
    }
}

/++
Computes the natural logarithm of the density of a gamma distribution using guarded extended precision.
Severe cancellation can reduce the number of accurate significand bits.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    I = integer shape type for the integer overload
    shape = finite positive shape, or an integer from 1 through $(D size_t.max)
    scale = finite positive scale (default: one)

Returns:
    The log-density as $(D T). At zero the result is positive infinity for
    shapes below one, minus the logarithm of the scale for shape one, and
    negative infinity for shapes above one. At positive infinity the result is
    negative infinity.
+/
@safe pure nothrow @nogc
T gammaLPDF(T)(const T x, const T shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size))
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)), "x must be nonnegative")
    in (!shape.sign && !!shape.coefficient && shape.exponent != long.max, "shape must be finite and positive")
    in (!scale.sign && !!scale.coefficient && scale.exponent != long.max, "scale must be finite and positive")
{
    import mir.stat.distribution.internal.fp_gamma: gammaDensity;
    return gammaDensity!true(x, shape, scale);
}

/// ditto
@safe pure nothrow @nogc
T gammaLPDF(T, I = size_t)(const T x, const I shape, const T scale = T(1))
    if (is(T == Fp!size, size_t size) && __traits(isIntegral, I))
    in (shape > 0, "shape must be positive")
    in (I.sizeof <= size_t.sizeof || shape <= size_t.max, "integer shape must fit size_t")
{
    import mir.bignum.fixed: UInt;
    return gammaLPDF(x, T(UInt!(size_t.sizeof * 8)(cast(size_t)shape)), scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gammaLPDF(T(0), 1, T(1)) == T(0));
    assert(gammaLPDF(T(1), T(2)) == gammaLPDF(T(1), 2));
}

version(mir_stat_test_gamma_integer_shape)
@system unittest
{
    checkGammaIntegerShape!gammaLPDF();
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    alias U = UInt!64;
    const tiny = T(false, -900, U(1));
    assert(gammaLPDF(tiny, tiny) == T(true, -954, U(0x9c1055f6d687edbeUL)));

    // x = 2^252, a = x*(1+2^-63), s = 1-2^-63. Rounding a*s to
    // the input precision loses the residual and half a log-density unit.
    const x = T(false, 252, U(1));
    const shape = T(false, 189, U(0x8000000000000001UL));
    const scale = T(false, -63, U(0x7fffffffffffffffUL));
    assert(gammaLPDF(x, shape, scale) == T(true, -57, U(0xb182ceb478d42710UL)));
    const logf = gammaLPDF(T(1.5), T(0.75), T(2));
    assert(logf == T(true, -63, U(0xc989772a7483e172UL)));
    assert(approxEqual(cast(double)logf, gammaLPDF(1.5, 0.75, 2.0)));
    assert(gammaLPDF(T(5), 64, T(0.25)) == T(true, -59, U(0xf7229698efba9cceUL)));
    assert(gammaLPDF(T(0), T(0.5)).isInfinity);
    const outside = gammaLPDF(T(false, long.max, U(0)), 1);
    assert(outside.sign && outside.isInfinity);
}


version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    alias U = UInt!128;
    enum center = U.fromHexString("d1c83332f02b0ddfb9c04f962728eb56");
    const shape = T(false, 300, U(1));
    assert(gammaLPDF(shape, shape) == T(true, -121, center));
    // Finite scale and observation with a ratio above the Fp ceiling.
    const smallest = T(false, long.min, U(1));
    const largest = T(false, long.max - 1, U.max);
    const far = gammaLPDF(largest, shape, smallest);
    assert(far.isInfinity && far.sign);
    const peak = gammaLPDF(largest, largest);
    assert(!peak.isInfinity && peak.coefficient && peak.sign);
    // At x = a, log(f)/a = log(a)-1+EulerGamma+O(a). Round once
    // at the final subnormal grid, after adding the gamma increment.
    const subnormal = T(false, long.min, U(3));
    enum coefficient = U.fromHexString("10a2b23f3bab73680");
    assert(gammaLPDF(subnormal, subnormal) == T(true, long.min, coefficient));
    // With scale=z^2/2 and x=z^3/2 the shape-three density is exp(-z).
    foreach (int n; [100, 300, 1000, 2000])
    {
        const observation = T(false, -3*n-1, U(1));
        const scale = T(false, -2*n-1, U(1));
        assert(gammaLPDF(observation, 3, scale) == T(true, -n-127, U(1) << 127));
        const below = T(false, -3*n-129, U.max);
        const above = T(false, -3*n-128, (U(1) << 127) + 1);
        if (n > 128)
        {
            assert(gammaLPDF(below, T(3), scale).sign);
            assert(!gammaLPDF(above, T(3), scale).sign);
        }
    }
    assert(gammaLPDF(T(false, -3001, U(27)), 3, T(false, -2001, U(9))) ==
        T(true, -1126, U(3) << 126));
    // For n=4, z=6*2^-1000 and scale=z^3/6, the prefactor is one.
    assert(gammaLPDF(T(false, -4000, U(216)), 4, T(false, -3000, U(36))) ==
        T(true, -1125, U(6) << 125));
    // For n=5 use z=6*2^-1000 and scale=z^4/24.
    assert(gammaLPDF(T(false, -5000, U(324)), T(5), T(false, -4000, U(54))) ==
        T(true, -1125, U(6) << 125));
}

// Finite densities survive overflow and underflow in the direct formula.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: ldexp, nextUp;
    import mir.math.common: approxEqual, sqrt, exp, log;
    import mir.math.constant: PI;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Reference: 200^199 * exp(-200) / 199!, evaluated at high precision.
        // The logarithmic terms are much larger than their difference.
        assert(approxEqual(gammaPDF(T(200), T(200)),
            T(0.028197727685920821798702062339363012L), 512 * T.epsilon, T(0)));

        const T tiny = nextUp(T(0));
        const T scale = ldexp(T(1), T.max_exp - 2);
        // For shape 1/2, x/scale is negligible and the density is
        // 1/sqrt(pi*x*scale), even when the ratio rounds to zero.
        const T expected = 1 / sqrt(T(PI) * (tiny * scale));
        assert(approxEqual(gammaPDF(tiny, T(0.5), scale), expected,
            8 * T.epsilon * log(scale), T(0)));

        // The ratio need not round all the way to zero to lose precision.
        const T subnormalX = 3 * tiny;
        const T expectedSubnormal = 1 / sqrt(T(PI)) / sqrt(subnormalX) / sqrt(T(2));
        assert(approxEqual(gammaPDF(subnormalX, T(0.5), T(2)), expectedSubnormal,
            8 * T.epsilon * -log(subnormalX), T(0)));

        // Shape one is exponential. Its unscaled density underflows, but
        // dividing by a small scale restores a representable result.
        const T smallScale = ldexp(T(1), -T.max_exp / 2);
        const T z = T.max_exp;
        assert(approxEqual(gammaPDF(z * smallScale, T(1), smallScale),
            exp(-z - log(smallScale)), 8 * T.epsilon * z, T(0)));
        assert(gammaPDF(T.infinity, T(2)) == 0);
    }}
}

// Round the final density across the first two subnormal steps.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.ieee: nextUp;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T tiny = nextUp(T(0));
        // For shape 2 and scale 2, the density is x/4 * exp(-x/2).
        // Avoid inputs where x/4 is a rounding midpoint.
        assert(gammaPDF(3 * tiny, T(2), T(2)) == tiny);
        static foreach (shape; AliasSeq!(size_t(2), T(2)))
        {
            assert(gammaPDF(tiny, shape, T(2)) == 0);
            assert(gammaPDF(4 * tiny, shape, T(2)) == tiny);
            assert(gammaPDF(5 * tiny, shape, T(2)) == tiny);
            assert(gammaPDF(7 * tiny, shape, T(2)) == 2 * tiny);
        }
    }}

    // Both centered paths. At 384-bit precision, 4865^7783 * exp(-4865)
    // divided by 7783! is 1.002967846324268 times the least double subnormal.
    assert(gammaPDF(4865.0, size_t(7784)) == nextUp(0.0));
    assert(gammaPDF(4865.0, 7784.0) == nextUp(0.0));
}

// Integer shapes must preserve representable densities when direct intermediates fail.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual, exp, log, sqrt;
    import mir.math.ieee: ldexp, nextUp;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // 100-digit references for x^(shape-1) * exp(-x) / (shape-1)!.
        assert(approxEqual(gammaPDF(T(200), size_t(200)),
            T(0.028197727685920821798702062339363012L), 1024 * T.epsilon, T(0)));
        assert(approxEqual(gammaPDF(T(2000), size_t(2000)),
            T(0.008920248895986241092471236388983900L), 8192 * T.epsilon, T(0)));

        const T tiny = nextUp(T(0));
        // The ratio rounds to zero, but the shape-one density rounds to 1/scale.
        assert(gammaPDF(tiny, size_t(1), T(4)) == T(0.25));
        // A subnormal ratio must not lose digits before the density is rescaled.
        assert(gammaPDF(3 * tiny, size_t(2), T(2)) == tiny);

        const T scale = ldexp(T(1), -T.max_exp / 2);
        const T boundary = -log(T.min_normal);
        foreach (offset; [T(-1), T(0), T(1)])
        {
            const T z = boundary + offset;
            // Split the exponential before scaling: both halves stay normal.
            // This checks both sides of the direct/fallback transition without
            // using a log-factorial or the fallback expression as the reference.
            const T halfDensity = exp(-z / 2) / sqrt(scale);
            const T expected = halfDensity * halfDensity;
            assert(approxEqual(gammaPDF(z * scale, size_t(1), scale), expected,
                16 * T.epsilon * z, T(0)));
            assert(approxEqual(gammaPDF(z * scale, size_t(2), scale), z * expected,
                16 * T.epsilon * z, T(0)));
        }
        assert(gammaPDF(T.infinity, size_t(2)) == 0);
        assert(gammaPDF(T.max, size_t(2), T.min_normal) == 0);
    }}

    // The direct unscaled density underflows to zero, but the scaled result does not.
    // Reference uses the actual binary double inputs, evaluated at 100 digits.
    assert(approxEqual(gammaPDF(1e-297, size_t(2), 1e-300),
        5.07595889754938266039615477309060459e-132, 2e-12, 0.0));
}

// For y=x/scale below the normal range, P(a,y)=y^a/Gamma(a+1)
// to working precision. Keep y in logarithms so a small positive shape can
// retain substantial probability even when the division rounds to zero.
private @safe pure nothrow @nogc
T gammaSmallRatioLogCDF(T)(const T x, const T shape, const T scale)
{
    pragma(inline, false);
    import mir.math.common: log;
    import std.mathspecial: logGamma;
    // Forming 1+a loses small shape bits even with an accurate logGamma.
    // For a*a <= epsilon, the quadratic expansion omits O(a^3), at most
    // O(epsilon*a), which is negligible relative to a*log(x/scale) here.
    const T logNext = shape * shape <= T.epsilon
        ? shape * (-T(0.577215664901532860606512090082402431L)
            + shape * T(0.822467033424113218236207583323012595L))
        : T(logGamma(1 + shape));
    return shape * (log(x) - log(scale)) - logNext;
}

// Endpoint limits and a scaled argument whose division underflows.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: nextUp;
    import mir.math.common: approxEqual, sqrt;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (a; [T(0.5), T(1), T(2)])
            assert(gammaLPDF(T.infinity, a, T(2)) == -T.infinity);
        const T tiny = nextUp(T(0));
        // erf(sqrt(x/2)) ~ sqrt(2/pi)*sqrt(x), without halving x first.
        const T expected = T(0.797884560802865355879892119868763737L) * sqrt(tiny);
        assert(approxEqual(gammaCDF(tiny, T(0.5), T(2)), expected,
            T(4096)*T.epsilon, T(0)));
        assert(gammaCCDF(tiny, T(0.5), T(2)) == 1);
        assert(gammaCDF(T(0), T(0.5), T(2)) == 0);
        assert(gammaCCDF(T(0), T(0.5), T(2)) == 1);
    }}
}

// Tiny shape retains a small complementary probability even when x/scale
// underflows. Reference uses the exact double shape and 100-digit arithmetic.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextUp;
    import mir.math.common: approxEqual;
    assert(approxEqual(gammaCCDF(nextUp(0.0), 1e-20, 2.0),
        7.445560034370396311546470242271865683e-18, 4e-15, 0.0));
}

// Subtract the integer shape before rounding it to real. Splitting into
// 32-bit pieces retains the low bits even when real has a 53-bit significand.
private @safe pure nothrow @nogc
real gammaIntegerDeviation(real z, size_t shape)
{
    const ulong n = shape;
    const real high = cast(real)(n >> 32) * 0x1p32L;
    const real low = cast(real)(n & 0xffff_ffffUL);
    return ((z - high) - low) / cast(real) shape;
}

// Independent Stirling references evaluated at 100 digits. The omitted term
// is below 1e-24 at shape 32. Inputs and scale factors are exact binary values.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: nextDown, nextUp;
    import mir.math.common: approxEqual, log, sqrt, fabs;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T[4][11] references = [
            [T(16), T(32), T(-8.1419731638820922636800257754968422L), T(0.00029106231760271036219248660517330410L)],
            [T(24), T(32), T(-3.5725548125289964223616191961020190L), T(0.028084012561923723427746583903197443L)],
            [T(32), T(32), T(-2.6544105665237876717458300102933686L), T(0.070340287368503172304907580012890685L)],
            [T(40), T(32), T(-3.7369604757832852429906822106884990L), T(0.023826414142882673214277625678006674L)],
            [T(48), T(32), T(-6.0849922151706918304274234308985454L), T(0.0022767820485455311295046027692904304L)],
            [T(48), T(64), T(-5.1236527120843981482390946229945173L), T(0.0059542340224259486528540672821358992L)],
            [T(64), T(64), T(-2.9996821476221997195682972453833891L), T(0.049802895821191956932606474954171698L)],
            [T(80), T(64), T(-4.9416384148269851062917065558638154L), T(0.0071428857699310740181210138706915467L)],
            [T(1046528), T(1048576), T(-9.8510633707752965007187524616521756L), T(0.000052691133003553922202295958145961184L)],
            [T(1048576), T(1048576), T(-7.8504104182769855364710749461596384L), T(0.00038959203974252935433477929103992296L)],
            [T(1050624), T(1048576), T(-9.8497612804880668302545870954184054L), T(0.000052759786302758226126897171497416334L)]
        ];
        foreach (row; references)
        {
            foreach (scale; [T(0.5), T(1), T(2)])
            {
                const T x = row[0] * scale;
                const T expectedLog = row[2] - log(scale);
                const T expectedPDF = row[3] / scale;
                const T tolerance = 256 * T.epsilon;
                assert(approxEqual(gammaLPDF(x, row[1], scale), expectedLog, tolerance, T(0)));
                assert(approxEqual(gammaPDF(x, row[1], scale), expectedPDF, tolerance, T(0)));
                assert(approxEqual(gammaLPDF(x, cast(size_t) row[1], scale), expectedLog, tolerance, T(0)));
                assert(approxEqual(gammaPDF(x, cast(size_t) row[1], scale), expectedPDF, tolerance, T(0)));
            }
        }
        // Shape selection and both edges of the centered region.
        foreach (shape; [nextDown(T(32)), T(32), nextUp(T(32))])
        {
            const T peak = T(-2.6544105665237876717458300102933686L);
            assert(approxEqual(gammaLPDF(shape, shape), peak, 256 * T.epsilon, T(0)));
        }
        foreach (x; [nextDown(T(16)), T(16), nextUp(T(16)),
                     nextDown(T(48)), T(48), nextUp(T(48))])
        {
            const T anchor = gammaLPDF(x < 32 ? T(16) : T(48), T(32));
            assert(approxEqual(gammaLPDF(x, T(32)), anchor, 256 * T.epsilon, T(0)));
        }
        // At maximum finite shape the Stirling correction is negligible.
        const T expectedLog = -log(T.max) / 2 - T(0.91893853320467274178032973640561764L);
        const T expectedPDF = T(0.39894228040143267793994605993438187L) / sqrt(T.max);
        assert(approxEqual(gammaLPDF(T.max, T.max), expectedLog, 16 * T.epsilon, T(0)));
        assert(approxEqual(gammaPDF(T.max, T.max), expectedPDF,
            16 * T.epsilon * fabs(log(T.max)), T(0)));
        assert(gammaPDF(T.infinity, T(64)) == 0);
        assert(gammaLPDF(T.infinity, T(64)) == -T.infinity);
        assert(gammaPDF(T(0), size_t(64)) == 0);
        assert(gammaLPDF(T(0), size_t(64)) == -T.infinity);
    }}
    static if (size_t.sizeof == 8)
    {
        assert(approxEqual(gammaLPDF(9007199388958720.0, size_t(9007199254740993UL)),
            -20.287338808109116099046036465950292L, 2e-14, 0.0));
        assert(approxEqual(gammaPDF(9007199388958720.0, size_t(9007199254740993UL)),
            1.5463959483218087322598998798700129e-9L, 2e-13, 0.0));
        assert(approxEqual(gammaLPDF(18446744082299486208.0, size_t(18446744073709551615UL)),
            -25.099648311433363501395644745938436L, 2e-14, 0.0));
        assert(approxEqual(gammaPDF(18446744082299486208.0, size_t(18446744073709551615UL)),
            1.2570751480857620474490095477975747e-11L, 2e-13, 0.0));
    }
}

// Large integer shapes must not attempt an O(shape) factorial calculation.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
        assert(gammaPDF(T(1), size_t(1_000_000_000)) == 0);
}

// Preserve small shape bits before evaluating logGamma(1+shape). References
// use the exact binary double inputs and high-precision gamma arithmetic.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextUp;
    import mir.math.common: approxEqual;
    assert(approxEqual(gammaCCDF(nextUp(0.0), 1e-8),
        7.438600896118198025322571949534157411e-6, 4e-15, 0.0));
    assert(approxEqual(gammaCDF(nextUp(0.0), 1e-8),
        0.999992561399103881801974677428050466, 4e-15, 0.0));
}

version(mir_stat_test_gamma_integer_shape)
private void checkGammaIntegerShape(alias evaluate)()
{
    import core.exception: AssertError;
    import mir.bignum.fixed: UInt;
    import std.exception: assertThrown;
    alias T = Fp!(size_t.sizeof * 8);
    alias U = UInt!(size_t.sizeof * 8);
    const half = T(false, -1, U(1));
    int shape = 2;
    assert(evaluate(half, shape) == evaluate(half, T(2)));
    const size_t largest = size_t.max;
    assert(evaluate(T(0), largest) == evaluate(T(0), T(U(largest))));
    static if (size_t.sizeof == 8)
    {
        // Narrowing this shape to 32 bits selects the shape-one formula.
        const size_t wideShape = (1UL << 63) + 1;
        static if (__traits(isSame, evaluate, gammaInvCDF))
        {
            // The full-shape median overflows at this scale; the exponential median is finite.
            const scale = T(false, long.max - 1, U.max);
            assert(evaluate(half, wideShape, scale).isInfinity);
        }
        else
        {
            assert(evaluate(half, wideShape) == evaluate(half, T(U(wideShape))));
        }
    }

    // Release unittests may retain assertions while disabling contracts.
    bool contractsEnabled;
    void probe() in { contractsEnabled = true; } do {}
    probe();
    if (contractsEnabled)
    {
        shape = -1;
        assertThrown!AssertError(evaluate(T(0), shape));
        static if (size_t.sizeof < ulong.sizeof)
        {
            // The low word is positive, so the range check must reject the input.
            ulong tooLarge = cast(ulong)size_t.max + 2;
            assertThrown!AssertError(evaluate(T(0), tooLarge));
        }
    }
}
