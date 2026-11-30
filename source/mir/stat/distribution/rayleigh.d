/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution).

The one-argument overloads use scale one. The other overloads take a
positive finite scale. The support is $(D x >= 0); negative observations
are outside the supported domain. The $(D Fp) forward functions check
this precondition and propagate NaN. The built-in forward functions leave
the precondition unchecked. Scale is not the standard deviation. The inverse
CDF accepts both probability endpoints.

The special-value tables assume finite distribution parameters in the stated
domain. Finite expressions are subject to floating-point rounding and range
limits. Contract violations are not prescribed return values: disabling
contracts does not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2023 Mir Stat Authors.

+/

module mir.stat.distribution.rayleigh;

import mir.internal.utility: isFloatingPoint;
import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_probability: fpProbabilityValid;

/++
Computes the Rayleigh probability density function (PDF).

Returns a density, which may exceed one; it is not a point probability.

This overload uses scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate PDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighPDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.math.common: exp;

    // At positive infinity, avoid the indeterminate product infinity * zero.
    if (x == T.infinity)
        return 0;
    return x * exp(-0.5 * x * x);
}

/++
Ditto, with scale parameter.

Normalizes the observation before squaring, avoiding overflow or underflow
from squaring the scale. Uses a logarithmic fallback when an underflowed
intermediate could hide a representable scaled density.

Returns a density, which may exceed one; it is not a point probability.

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate PDF
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T rayleighPDF(T)(const T x, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: exp, log;

    const T z = x / scale;
    if (z == T.infinity)
        return 0;
    const T decay = exp(-T(0.5) * z * z);
    const T density = z * decay;
    if (x > 0 && (decay < T.min_normal || density < T.min_normal))
        return exp(log(x) - 2 * log(scale) - T(0.5) * z * z);
    return density / scale;
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.0.rayleighPDF.shouldApprox == 0.0;
    0.5.rayleighPDF.shouldApprox == 0.4412485;
    1.0.rayleighPDF.shouldApprox == 0.6065307;
    2.0.rayleighPDF.shouldApprox == 0.2706706;

    // Can also provide scale parameter
    0.5.rayleighPDF(2.0).shouldApprox == 0.1211541;
    1.0.rayleighPDF(2.0).shouldApprox == 0.2206242;
    4.0.rayleighPDF(2.0).shouldApprox == 0.1353353;
}

/// The density is zero at both support endpoints.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(rayleighPDF(0.0) == 0);
    assert(rayleighPDF(double.infinity) == 0);
    assert(rayleighPDF(double.infinity, 2.0) == 0);
}

/++
Computes the probability density for the Rayleigh distribution with unit scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.

Returns:
    The probability density in type $(D T), using guarded evaluation.
    Zero and positive infinity give zero. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighPDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return rayleighPDF(x, T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighPDF(T(0)) == T(0));
}

/++
Computes the probability density for the Rayleigh distribution with the given scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.
    scale = Positive finite scale parameter.

Returns:
    The probability density in type $(D T), using guarded evaluation.
    Zero and positive infinity give zero. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighPDF(T)(const T x, const T scale)
    if (is(T == Fp!size, size_t size))
    in (validScale(scale), "scale must be finite and positive")
    in (validObservation(x), "x must be nonnegative")
{
    import mir.stat.distribution.internal.fp_rayleigh: rayleighDensity;
    return rayleighDensity(x, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighPDF(T(0), T(2)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;
    alias T = Fp!64;
    alias U = UInt!64;
    static foreach (R; AliasSeq!(float, double, real))
        assert(approxEqual(rayleighPDF(R(1.5), R(2)), R(0.2830648507458777514977551609690736852553500785384360L), 8 * R.epsilon));
    assert(rayleighPDF(T(1.5), T(2)) == T(false, -65, U(0x90ede049338a8378UL)));
    assert(rayleighPDF(T(double.nan)).isNaN);
    assert(rayleighPDF(T(double.infinity)) == T(0));
    // At z = 2^32 the decay alone underflows. Scaling recovers the density.
    const quantum = T(false, long.min, U(1));
    assert(rayleighPDF(T(false, long.min + 32, U(1)), quantum)
        == T(false, -4083141060989546715, U(0x98d3377e65eee9c8UL)));
    assert(rayleighPDF(quantum, quantum) == T(false, long.max - 63, U(0x9b4597e37cb04ff4UL)));
    assert(rayleighPDF(T(false, long.max - 1, U.max), quantum) == T(0));
}

/++
Computes the Rayleigh cumulative distribution function (CDF).

Returns the lower-tail probability $(D P(X <= x)).

This overload uses scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 1)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate CDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighCDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.stat.distribution.internal.one_minus_exp: oneMinusExpNeg;

    return oneMinusExpNeg(0.5 * x * x);
}

/++
Ditto, with scale parameter.

Returns the lower-tail probability $(D P(X <= x)).

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 1)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate CDF
    scale = positive finite scale parameter
+/
T rayleighCDF(T)(const T x, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    return rayleighCDF(x / scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.0.rayleighCDF.shouldApprox == 0.0;
    0.5.rayleighCDF.shouldApprox == 0.1175031;
    1.0.rayleighCDF.shouldApprox == 0.3934693;
    2.0.rayleighCDF.shouldApprox == 0.8646647;

    // Can also provide scale parameter
    0.5.rayleighCDF(2.0).shouldApprox == 0.03076677;
    1.0.rayleighCDF(2.0).shouldApprox == 0.1175031;
    4.0.rayleighCDF(2.0).shouldApprox == 0.8646647;
}

/++
Computes the lower-tail probability $(D P(X <= x)) for the Rayleigh distribution with unit scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.

Returns:
    The lower-tail probability $(D P(X <= x)) in type $(D T), using guarded evaluation.
    Zero gives zero and positive infinity gives one. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighCDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return rayleighCDF(x, T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighCDF(T(0)) == T(0));
}

/++
Computes the lower-tail probability $(D P(X <= x)) for the Rayleigh distribution with the given scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.
    scale = Positive finite scale parameter.

Returns:
    The lower-tail probability $(D P(X <= x)) in type $(D T), using guarded evaluation.
    Zero gives zero and positive infinity gives one. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighCDF(T)(const T x, const T scale)
    if (is(T == Fp!size, size_t size))
    in (validScale(scale), "scale must be finite and positive")
    in (validObservation(x), "x must be nonnegative")
{
    import mir.stat.distribution.internal.fp_rayleigh: rayleighTail;
    return rayleighTail!false(x, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighCDF(T(0), T(2)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;
    alias T = Fp!64;
    alias U = UInt!64;
    static foreach (R; AliasSeq!(float, double, real))
        assert(approxEqual(rayleighCDF(R(1.5), R(2)), R(0.2451603980109926626726529040824701726523997905641706L), 8 * R.epsilon));
    assert(rayleighCDF(T(1.5), T(2)) == T(false, -66, U(0xfb0b53ceed1d42d6UL)));
    assert(rayleighCDF(T(double.nan)).isNaN);
    assert(rayleighCDF(T(double.infinity)) == T(1));
    // exp(-128) is representable, but the lower tail rounds to one.
    assert(rayleighCDF(T(16)) == T(1));
    assert(!!rayleighCCDF(T(16)).coefficient);
    // q is half of the least subnormal, or 4.5 subnormal units.
    assert(rayleighCDF(T(false, long.min / 2, U(1))) == T(0));
    assert(rayleighCDF(T(false, long.min / 2, U(3))) == T(false, long.min, U(4)));
    assert(rayleighCDF(T(false, long.max - 1, U.max), T(false, long.min, U(1))) == T(1));
}

/++
Computes the Rayleigh complementary cumulative distribution function (CCDF).

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.

This overload uses scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate CCDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighCCDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.math.common: exp;

    return exp(-0.5 * x * x);
}

/++
Ditto, with scale parameter.

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate CCDF
    scale = positive finite scale parameter
+/
@safe pure nothrow @nogc
T rayleighCCDF(T)(const T x, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    return rayleighCCDF(x / scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.0.rayleighCCDF.shouldApprox == 1.0;
    0.5.rayleighCCDF.shouldApprox == 0.8824969;
    1.0.rayleighCCDF.shouldApprox == 0.6065307;
    2.0.rayleighCCDF.shouldApprox == 0.1353353;

    // Can also provide scale parameter
    0.5.rayleighCCDF(2.0).shouldApprox == 0.9692332;
    1.0.rayleighCCDF(2.0).shouldApprox == 0.8824969;
    4.0.rayleighCCDF(2.0).shouldApprox == 0.1353353;
}

/++
Computes the strict upper-tail probability $(D P(X > x)) for the Rayleigh distribution with unit scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.

Returns:
    The strict upper-tail probability $(D P(X > x)) in type $(D T), using guarded evaluation.
    Zero gives one and positive infinity gives zero. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighCCDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return rayleighCCDF(x, T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighCCDF(T(0)) == T(1));
}

/++
Computes the strict upper-tail probability $(D P(X > x)) for the Rayleigh distribution with the given scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.
    scale = Positive finite scale parameter.

Returns:
    The strict upper-tail probability $(D P(X > x)) in type $(D T), using guarded evaluation.
    Zero gives one and positive infinity gives zero. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighCCDF(T)(const T x, const T scale)
    if (is(T == Fp!size, size_t size))
    in (validScale(scale), "scale must be finite and positive")
    in (validObservation(x), "x must be nonnegative")
{
    import mir.stat.distribution.internal.fp_rayleigh: rayleighTail;
    return rayleighTail!true(x, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighCCDF(T(0), T(2)) == T(1));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;
    alias T = Fp!64;
    alias U = UInt!64;
    static foreach (R; AliasSeq!(float, double, real))
        assert(approxEqual(rayleighCCDF(R(1.5), R(2)), R(0.7548396019890073373273470959175298273476002094358294L), 8 * R.epsilon));
    assert(rayleighCCDF(T(1.5), T(2)) == T(false, -64, U(0xc13d2b0c44b8af4aUL)));
    assert(rayleighCCDF(T(double.nan)).isNaN);
    assert(rayleighCCDF(T(double.infinity)) == T(0));
    assert(rayleighCCDF(T(false, long.max - 1, U.max), T(false, long.min, U(1))) == T(0));
    assert(rayleighCCDF(T(false, long.min, U(1))) == T(1));
}

/++
Computes the Rayleigh inverse cumulative distribution function (InvCDF).

Returns the quantile at cumulative probability $(D p).

This overload uses scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate InvCDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighInvCDF(T)(const T p)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.internal.neg_log1m: negLog1m;

    return sqrt(2 * negLog1m(p));
}

/++
Ditto, with scale parameter.

Returns the quantile at cumulative probability $(D p).

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate InvCDF
    scale = positive finite scale parameter

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighInvCDF(T)(const T p, const T scale)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
    in (scale > 0, "scale must be greater than zero")
{
    return scale * rayleighInvCDF(p);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    rayleighInvCDF(0.0).shouldApprox == 0.0;
    rayleighInvCDF(0.25).shouldApprox == 0.7585276;
    rayleighInvCDF(0.5).shouldApprox == 1.17741;
    rayleighInvCDF(0.75).shouldApprox == 1.665109;
    rayleighInvCDF(1.0).shouldApprox == double.infinity;

    // Can also provide scale parameter
    rayleighInvCDF(0.2, 2).shouldApprox == 1.336094;
    rayleighInvCDF(0.4, 2).shouldApprox == 2.021535;
    rayleighInvCDF(0.6, 2).shouldApprox == 2.707457;
    rayleighInvCDF(0.8, 2).shouldApprox == 3.588245;
}

/++
Computes the quantile for the Rayleigh distribution with unit scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    p = Finite cumulative probability in [0, 1].

Returns:
    The quantile in type $(D T), using guarded evaluation.
    Zero gives zero and one gives positive infinity.
+/
@safe pure nothrow @nogc
T rayleighInvCDF(T)(const T p)
    if (is(T == Fp!size, size_t size))
{
    return rayleighInvCDF(p, T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighInvCDF(T(0)) == T(0));
}

/++
Computes the quantile for the Rayleigh distribution with the given scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    p = Finite cumulative probability in [0, 1].
    scale = Positive finite scale parameter.

Returns:
    The quantile in type $(D T), using guarded evaluation.
    Zero gives zero and one gives positive infinity.
+/
@safe pure nothrow @nogc
T rayleighInvCDF(T)(const T p, const T scale)
    if (is(T == Fp!size, size_t size))
    in (validScale(scale), "scale must be finite and positive")
    in (fpProbabilityValid(p), "p must be in [0, 1]")
{
    import mir.stat.distribution.internal.fp_rayleigh: rayleighQuantile;
    return rayleighQuantile(p, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighInvCDF(T(0), T(2)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;
    alias T = Fp!64;
    alias U = UInt!64;
    static foreach (R; AliasSeq!(float, double, real))
        assert(approxEqual(rayleighInvCDF(R(0.75), R(2)), R(3.330218444630791025412658579580804190522355409057764L), 8 * R.epsilon));
    assert(rayleighInvCDF(T(0.75), T(2)) == T(false, -62, U(0xd5224c8b0e6a3ce9UL)));
    assert(rayleighInvCDF(T(false, -2, U(4))) == T(double.infinity));
    // The leading quantile is half the least subnormal; -log(1-p) > p.
    assert(rayleighInvCDF(T(false, -2001, U(1)), T(false, long.min + 999, U(1)))
        == T(false, long.min, U(1)));
    assert(rayleighInvCDF(T(false, long.min, U(1)))
        == T(false, long.min / 2 - 63, U(0xb504f333f9de6484UL)));
    assert(rayleighInvCDF(T(0.75), T(false, long.max - 1, U.max)) == T(double.infinity));
}

version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    alias U = UInt!128;
    enum expected = T(false, -122, U.fromHexString("9fd9b9684acfadaed0f5cbfa93c19de7"));
    assert(rayleighInvCDF(T(false, -128, U.max), T(3)) == expected);
}

/++
Computes the Rayleigh log probability density function (LPDF).

Returns the natural logarithm of the density.

This overload uses scale one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate LPDF

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighLPDF(T)(const T x)
    if (isFloatingPoint!T)
{
    import mir.math.common: log;

    // The limiting log-density is negative infinity, not infinity - infinity.
    if (x == T.infinity)
        return -T.infinity;
    return log(x) - 0.5 * x * x;
}

/++
Ditto, with scale parameter.

Returns the natural logarithm of the density.

The table assumes finite parameters and a positive scale.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD NaN) $(TD NaN))
    $(TR $(TD $(D x < 0)) $(TD Outside the supported domain (not checked by a contract)))
)

Params:
    x = value to evaluate LPDF
    scale = positive finite scale parameter

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Rayleigh_distribution, Rayleigh Distribution)
+/
@safe pure nothrow @nogc
T rayleighLPDF(T)(const T x, const T scale)
    if (isFloatingPoint!T)
    in (scale > 0, "scale must be greater than zero")
{
    import mir.math.common: log;

    const T z = x / scale;
    if (z == T.infinity)
        return -T.infinity;
    return log(x) - 2 * log(scale) - T(0.5) * z * z;
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: log;
    import mir.test: shouldApprox;

    0.0.rayleighLPDF.shouldApprox == -double.infinity;
    0.5.rayleighLPDF.shouldApprox == log(0.4412485);
    1.0.rayleighLPDF.shouldApprox == log(0.6065307);
    2.0.rayleighLPDF.shouldApprox == log(0.2706706);

    // Can also provide scale parameter
    0.5.rayleighLPDF(2.0).shouldApprox == log(0.1211541);
    1.0.rayleighLPDF(2.0).shouldApprox == log(0.2206242);
    4.0.rayleighLPDF(2.0).shouldApprox == log(0.1353353);
}

/++
Computes the natural logarithm of the density for the Rayleigh distribution with unit scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.

Returns:
    The natural logarithm of the density in type $(D T), using guarded evaluation.
    Zero and positive infinity give negative infinity. Cancellation near a density-one crossing can reduce relative accuracy. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighLPDF(T)(const T x)
    if (is(T == Fp!size, size_t size))
{
    return rayleighLPDF(x, T(1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighLPDF(T(0)) == T(-double.infinity));
}

/++
Computes the natural logarithm of the density for the Rayleigh distribution with the given scale.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Nonnegative observation, including positive infinity, or NaN.
    scale = Positive finite scale parameter.

Returns:
    The natural logarithm of the density in type $(D T), using guarded evaluation.
    Zero and positive infinity give negative infinity. Cancellation near a density-one crossing can reduce relative accuracy. NaN propagates.
+/
@safe pure nothrow @nogc
T rayleighLPDF(T)(const T x, const T scale)
    if (is(T == Fp!size, size_t size))
    in (validScale(scale), "scale must be finite and positive")
    in (validObservation(x), "x must be nonnegative")
{
    import mir.stat.distribution.internal.fp_rayleigh: rayleighLogDensity;
    return rayleighLogDensity(x, scale);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(rayleighLPDF(T(0), T(2)) == T(-double.infinity));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;
    alias T = Fp!64;
    alias U = UInt!64;
    static foreach (R; AliasSeq!(float, double, real))
        assert(approxEqual(rayleighLPDF(R(1.5), R(2)), R(-1.262079253011726236856451127452003999579009845258017L), 8 * R.epsilon));
    assert(rayleighLPDF(T(1.5), T(2)) == T(true, -63, U(0xa18bd01e529ee1c6UL)));
    assert(rayleighLPDF(T(double.nan)).isNaN);
    assert(rayleighLPDF(T(double.infinity)) == T(-double.infinity));
    // x = scale^2 makes the logarithmic prefactor exactly zero.
    assert(rayleighLPDF(T(false, -4000, U(9)), T(false, -2000, U(3)))
        == T(true, -4061, U(9UL << 60)));
    assert(rayleighLPDF(T(false, long.max - 1, U.max), T(false, long.min, U(1)))
        == T(-double.infinity));
}

version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    alias U = UInt!128;
    // At x = scale the log density crosses zero at scale = exp(-1/2).
    enum below = T(false, -128, U.fromHexString("9b4597e37cb04ff3d675a35530cdd767"));
    enum belowResult = T(false, -255, U.fromHexString("bb5c6442b793cf41d490c8638ebca8e5"));
    assert(rayleighLPDF(below, below) == belowResult);
    enum above = T(false, -128, U.fromHexString("9b4597e37cb04ff3d675a35530cdd768"));
    enum aboveResult = T(true, -258, U.fromHexString("bd674171c508784e1375a7bf06ea9fa6"));
    assert(rayleighLPDF(above, above) == aboveResult);
}

// Preserve inverse-CDF values below machine epsilon, including scaled calls.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: nextUp;
    import mir.math.common: approxEqual, sqrt;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (p; [nextUp(T(0)), T.epsilon / 16, T.epsilon])
        {
            const T expected = sqrt(2 * p);
            assert(approxEqual(rayleighInvCDF(p) / expected, T(1), 4 * T.epsilon, T(0)));
            assert(approxEqual(rayleighInvCDF(p, T(3)) / (3 * expected), T(1),
                4 * T.epsilon, T(0)));
        }
        assert(rayleighInvCDF(T(0)) == 0);
        assert(rayleighInvCDF(T(1)) == T.infinity);
    }}
}

// Preserve lower-tail CDF probabilities and round trips below machine epsilon.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: nextUp;
    import mir.math.common: approxEqual, sqrt;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T p = T.epsilon / 16;
        const T x = rayleighInvCDF(p, T(3));
        assert(x > 0);
        assert(approxEqual(rayleighCDF(x, T(3)) / p, T(1), 32 * T.epsilon, T(0)));
        assert(approxEqual(rayleighCDF(sqrt(2 * p)) / p, T(1), 8 * T.epsilon, T(0)));
        const T smallest = nextUp(T(0));
        assert(rayleighCDF(sqrt(2 * smallest)) == smallest);
        assert(rayleighCDF(T(0)) == 0);
        assert(rayleighCDF(T.infinity) == 1);
    }}
}

// Scale normalization and tail underflow must retain finite densities.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: ldexp;
    import mir.math.common: approxEqual, exp, log, sqrt;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (scale; [ldexp(T(1), T.max_exp / 2 + 2),
                        ldexp(T(1), T.min_exp / 2 - T.mant_dig)])
        {
            // At x == scale, the standardized observation is exactly one.
            assert(approxEqual(rayleighPDF(scale, scale),
                T(0.606530659712633423603799534991180453L) / scale,
                8 * T.epsilon, T(0)));
            assert(approxEqual(rayleighLPDF(scale, scale),
                -T(0.5) - log(scale), 8 * T.epsilon, T(0)));
            assert(rayleighPDF(T(0), scale) == 0);
            assert(rayleighLPDF(T(0), scale) == -T.infinity);
        }
        const T smallScale = ldexp(T(1), -T.max_exp / 2);
        const T z = sqrt(T(2) * T.max_exp);
        const T expected = exp(log(z) - T(0.5) * z * z - log(smallScale));
        assert(approxEqual(rayleighPDF(z * smallScale, smallScale), expected,
            8 * T.epsilon * T.max_exp, T(0)));
        assert(rayleighPDF(T.infinity, T(1)) == 0);
        assert(rayleighLPDF(T.infinity, T(1)) == -T.infinity);
    }}
}

// Standard and scaled densities agree at the upper endpoint and propagate NaN.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: isNaN;

    static foreach (T; AliasSeq!(float, double, real))
    {
        assert(rayleighPDF(T.infinity) == 0);
        assert(rayleighLPDF(T.infinity) == -T.infinity);
        assert(rayleighPDF(T.max) == 0);
        assert(rayleighLPDF(T.max) == -T.infinity);
        assert(rayleighPDF(T.nan).isNaN);
        assert(rayleighLPDF(T.nan).isNaN);
        foreach (scale; [T(0.5), T(1), T(2)])
        {
            assert(rayleighPDF(T.infinity, scale) == 0);
            assert(rayleighLPDF(T.infinity, scale) == -T.infinity);
            assert(rayleighPDF(T.nan, scale).isNaN);
            assert(rayleighLPDF(T.nan, scale).isNaN);
        }
    }
}

private bool validScale(uint bits)(Fp!bits scale) @safe pure nothrow @nogc
{
    return !scale.isSpecial && !scale.sign && !!scale.coefficient;
}

private bool validObservation(uint bits)(Fp!bits x) @safe pure nothrow @nogc
{
    return x.isNaN || !x.sign || (!x.isSpecial && !x.coefficient);
}
