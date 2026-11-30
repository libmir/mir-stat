/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/F-distribution, F Distribution).

The positive parameters $(D df1) and $(D df2) are the numerator and denominator
degrees of freedom. They may be nonintegral. The distribution describes the
ratio of two independent chi-squared variables, each divided by its degrees
of freedom. Observations must be nonnegative. The inverse CDF accepts both
probability endpoints.

The $(D Fp) overloads support significands up to 512 bits. The two beta
coordinates and their logarithms retain separate exponents. General tail
evaluations allow up to 4096 iterations per expansion. The inverse compares
direct tails at F rounding midpoints. Unresolved evaluations, including a
general log density too close to zero to distinguish its significant bits,
return NaN. Universal correct rounding is unproven.

The special-value tables assume finite distribution parameters in the stated
domain. Finite expressions are subject to floating-point rounding and range
limits. Contract violations are not prescribed return values: disabling
contracts does not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2022-3 Mir Stat Authors.

+/

module mir.stat.distribution.f;

import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_location_scale: position;
import mir.internal.utility: isFloatingPoint;

/++
Computes the F probability density function (PDF).

Returns a density, which may exceed one; it is not a point probability.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0), $(D df1 < 2)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 0), $(D df1 == 2)) $(TD $(D 1)))
    $(TR $(TD $(D x == 0), $(D df1 > 2)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D 0)))
    $(TR $(TD $(D x < 0) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate PDF
    df1 = positive numerator degrees of freedom
    df2 = positive denominator degrees of freedom

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/F-distribution, F Distribution)
+/
@safe pure nothrow @nogc
T fPDF(T)(const T x, const T df1, const T df2)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (df1 > 0, "df1 must be greater than zero")
    in (df2 > 0, "df2 must be greater than zero")
{
    import mir.math.common: exp, pow;
    import std.mathspecial: beta;
    const T a = df1 * T(0.5), b = df2 * T(0.5);
    // Use the direct beta-density form only while its intermediates remain
    // normal. Large shapes need the centered logarithmic calculation.
    if (x > 0 && x < T.infinity && a < 32 && b < 32)
    {
        const T ratio = df1 / df2;
        const T r = ratio * x;
        if (ratio >= T.min_normal && ratio < T.infinity && r >= T.min_normal && r < T.infinity)
        {
            const T numerator = pow(r, a - 1);
            const T denominator = pow(1 + r, a + b) * T(beta(a, b));
            const T scaledNumerator = numerator * ratio;
            const T result = scaledNumerator / denominator;
            if (numerator >= T.min_normal && numerator < T.infinity
                && scaledNumerator >= T.min_normal && scaledNumerator < T.infinity
                && denominator >= T.min_normal && denominator < T.infinity
                && result >= T.min_normal && result < T.infinity)
                return result;
        }
    }
    return exp(fLPDF(x, df1, df2));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.50.fPDF(1, 1).shouldApprox == 0.3001054;
    0.75.fPDF(1, 2).shouldApprox == 0.2532039;
    0.25.fPDF(0.5, 4).shouldApprox == 0.4904035;
    0.10.fPDF(2, 1).shouldApprox == 0.7607258;
    0.00.fPDF(1, 3).shouldApprox == double.infinity;
}

/// At zero, the numerator degrees of freedom determine the density limit.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(fPDF(0.0, 1.0, 4.0) == double.infinity);
    assert(fPDF(0.0, 2.0, 4.0) == 1.0);
    assert(fPDF(0.0, 3.0, 4.0) == 0.0);
}

/++
Computes the F density in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    df1 = finite positive numerator degrees of freedom
    df2 = finite positive denominator degrees of freedom

Returns:
    The density as $(D T). At zero the density is infinity, one, or zero as df1 is below, equal to, or above two. At infinity it is zero.
    An unresolved guarded evaluation returns NaN.
+/
@safe pure nothrow @nogc
T fPDF(T)(const T x, const T df1, const T df2)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)))
    in (df1.exponent != long.max && !df1.sign && !!df1.coefficient)
    in (df2.exponent != long.max && !df2.sign && !!df2.coefficient)
{
    import mir.stat.distribution.internal.fp_f: fDensity;
    return fDensity!false(x, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(fPDF(T(1), T(2), T(2)) == T(0.25));
}

/++
Computes the F cumulative distribution function (CDF).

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
    df1 = positive numerator degrees of freedom
    df2 = positive denominator degrees of freedom

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/F-distribution, F Distribution)
+/
@safe pure nothrow @nogc
T fCDF(T)(const T x, const T df1, const T df2)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (df1 > 0, "df1 must be greater than zero")
    in (df2 > 0, "df2 must be greater than zero")
{
    return fProbability!(T, false)(x, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.50.fCDF(1, 1).shouldApprox == 0.3918266;
    0.75.fCDF(1, 2).shouldApprox == 0.522233;
    0.25.fCDF(0.5, 4).shouldApprox == 0.5183719;
    0.10.fCDF(2, 1).shouldApprox == 0.08712907;
}

/++
Computes the F lower-tail probability in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    df1 = finite positive numerator degrees of freedom
    df2 = finite positive denominator degrees of freedom

Returns:
    The lower-tail probability as $(D T). The result is zero at zero and one at positive infinity.
    An unresolved guarded evaluation returns NaN.
+/
@safe pure nothrow @nogc
T fCDF(T)(const T x, const T df1, const T df2)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)))
    in (df1.exponent != long.max && !df1.sign && !!df1.coefficient)
    in (df2.exponent != long.max && !df2.sign && !!df2.coefficient)
{
    import mir.stat.distribution.internal.fp_f: fTail;
    return fTail!false(x, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(fCDF(T(1), T(4), T(4)) == T(0.5));
}

/++
Computes the F complementary cumulative distribution function (CCDF).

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
    df1 = positive numerator degrees of freedom
    df2 = positive denominator degrees of freedom

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/F-distribution, F Distribution)
+/
@safe pure nothrow @nogc
T fCCDF(T)(const T x, const T df1, const T df2)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (df1 > 0, "df1 must be greater than zero")
    in (df2 > 0, "df2 must be greater than zero")
{
    return fProbability!(T, true)(x, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.50.fCCDF(1, 1).shouldApprox == 0.6081734;
    0.75.fCCDF(1, 2).shouldApprox == 0.477767;
    0.25.fCCDF(0.5, 4).shouldApprox == 0.4816281;
    0.10.fCCDF(2, 1).shouldApprox == 0.9128709;
}

/++
Computes the F strict upper-tail probability in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    df1 = finite positive numerator degrees of freedom
    df2 = finite positive denominator degrees of freedom

Returns:
    The strict upper-tail probability as $(D T). The result is one at zero and zero at positive infinity.
    An unresolved guarded evaluation returns NaN.
+/
@safe pure nothrow @nogc
T fCCDF(T)(const T x, const T df1, const T df2)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)))
    in (df1.exponent != long.max && !df1.sign && !!df1.coefficient)
    in (df2.exponent != long.max && !df2.sign && !!df2.coefficient)
{
    import mir.stat.distribution.internal.fp_f: fTail;
    return fTail!true(x, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(fCCDF(T(3), T(2), T(2)) == T(0.25));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias U = UInt!64;
    const infinity = T(false, long.max, U(0));
    assert(fCDF(T(0), T(3), T(4)) == T(0));
    assert(fCCDF(T(0), T(3), T(4)) == T(1));
    assert(fCDF(infinity, T(3), T(4)) == T(1));
    assert(fCCDF(infinity, T(3), T(4)) == T(0));
    // The exact square (2*x)^2 is a midpoint; (1+2*x)^2 lowers the CDF.
    const nearTie = T(false, -1033, U(0x100000001UL));
    assert(fCDF(nearTie, T(4), T(2)) == T(false, -2063, U(0x8000000100000000UL)));
    assert(fCCDF(T(0.5), T(4), T(2)) == T(0.75));
    assert(fCCDF(T(3), T(2), T(6)) == T(0.125));
    const huge = T(false, 2000, U(1));
    const tiny = T(false, -2063, U(1UL << 63));
    assert(fCDF(T(1), huge, T(false, 2001, U(1))).isNaN);
    assert(fCCDF(huge, T(2), T(2)) == tiny);
    // F(1,1) has survival (2/pi)*atan(1/sqrt(x)).
    assert(fCCDF(huge, T(1), T(1)) == T(false, -1064, U(0xa2f9836e4e44152aUL)));
    // For F(4,6), the upper tail is w^3*(4-3*w), w=3/(3+2*x).
    assert(fCCDF(huge, T(4), T(6)) == T(false, -6060, U(0xd800000000000000UL)));
    // Halving the denominator degrees puts the beta shape below the floor.
    const floor = T(false, long.min, U(1));
    assert(fCDF(floor, T(2), floor) == floor);
    assert(fCDF(tiny, T(2), T(2)) == tiny);
    assert(fCCDF(T(4), T(2), T(4)) == T(false, -67, U(0xe38e38e38e38e38eUL)));
    assert(fCDF(T(0.25), T(4), T(2)) == fCCDF(T(4), T(2), T(4)));
    // At x=3/2 the transformed Beta(2,3) argument is exactly one half.
    assert(fCDF(T(1.5), T(4), T(6)) == T(0.6875));
    assert(fCCDF(T(1.5), T(4), T(6)) == T(0.3125));
    assert(fCDF(1.5, 4.0, 6.0) == 0.6875);
}

/++
Computes the F inverse cumulative distribution function (InvCDF).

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
    df1 = positive numerator degrees of freedom
    df2 = positive denominator degrees of freedom

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/F-distribution, F Distribution)
+/
@safe pure nothrow @nogc
T fInvCDF(T)(const T p, const T df1, const T df2)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
    in (df1 > 0, "df1 must be greater than zero")
    in (df2 > 0, "df2 must be greater than zero")
{
    import mir.stat.distribution.beta: betaInvCDF;
    import mir.math.common: log, exp;
    import mir.math.internal.log1p: log1p;

    if (p == 0)
        return 0;
    if (p == 1)
        return T.infinity;
    const T a = df1 * T(0.5), b = df2 * T(0.5);
    bool reflected = p > T(0.5);
    T q = reflected ? betaInvCDF(1-p, b, a) : betaInvCDF(p, a, b);
    if (q > T(0.5) && (reflected || 1-p < 1))
    {
        // Unequal shapes can put even a lower-half probability near one.
        // Compute the small complementary quantile instead of subtracting,
        // but only if forming 1-p preserves a probability below one.
        reflected = !reflected;
        q = reflected ? betaInvCDF(1-p, b, a) : betaInvCDF(p, a, b);
    }
    const T odds = reflected ? (1-q)/q : q/(1-q);
    const T ratio = df2 / df1;
    const T result = odds * ratio;
    if (odds >= T.min_normal && odds < T.infinity
        && ratio >= T.min_normal && ratio < T.infinity
        && result >= T.min_normal && result < T.infinity)
        return result;
    // Apply the degree ratio before a separate odds value over/underflows.
    const T logOdds = reflected ? log1p(-q)-log(q) : log(q)-log1p(-q);
    return exp(logOdds + log(df2) - log(df1));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.3918266.fInvCDF(1, 1).shouldApprox == 0.50; 
    0.522233.fInvCDF(1, 2).shouldApprox == 0.75;
    0.5183719.fInvCDF(0.5, 4).shouldApprox == 0.25;
    0.08712907.fInvCDF(2, 1).shouldApprox == 0.10;
    0.0.fInvCDF(1, 1).shouldApprox == 0;
    1.0.fInvCDF(1, 1).shouldApprox == double.infinity;
}

/++
Computes the F quantile in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    p = cumulative probability in the closed unit interval
    df1 = finite positive numerator degrees of freedom
    df2 = finite positive denominator degrees of freedom

Returns:
    The quantile as $(D T). Zero probability gives zero and unit probability gives positive infinity.
    An unresolved guarded evaluation returns NaN.
+/
@safe pure nothrow @nogc
T fInvCDF(T)(const T p, const T df1, const T df2)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (p.exponent != long.max && (!p.sign || !p.coefficient) && position(p, T(1)) <= 0)
    in (df1.exponent != long.max && !df1.sign && !!df1.coefficient)
    in (df2.exponent != long.max && !df2.sign && !!df2.coefficient)
{
    import mir.stat.distribution.internal.fp_f: fQuantile;
    return fQuantile(p, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(fInvCDF(T(0.75), T(2), T(2)) == T(3));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    assert(fInvCDF(T(0), T(3), T(4)) == T(0));
    assert(fInvCDF(T(1), T(3), T(4)).isInfinity);
    assert(fInvCDF(T(0.5), T(3), T(3)) == T(1));
    // 2*p^2 is a midpoint; division by (1-p^2) rounds the quantile up.
    const nearTie = T(false, -1033, UInt!64(0x100000001UL));
    assert(fInvCDF(nearTie, T(1), T(2)) == T(false, -2064, UInt!64(0x8000000100000001UL)));
    assert(fInvCDF(T(0.5), T(1), T(2)) == T(false, -64, UInt!64(0xaaaaaaaaaaaaaaabUL)));
    // Beta(2,3) at one half is 11/16; exchanging degrees inverts F.
    assert(fInvCDF(T(0.6875), T(4), T(6)) == T(1.5));
    assert(fInvCDF(T(0.3125), T(6), T(4)) == T(false, -64, UInt!64(0xaaaaaaaaaaaaaaabUL)));
    assert(fInvCDF(T(0.94921875), T(4), T(6)) == T(4.5));
    const adjacent = T(false, -64, UInt!64.max);
    assert(fInvCDF(adjacent, T(2), T(2)) == T(false, 0, UInt!64.max));
    // ((1-p)^-32 - 1)/32 rounds to 2^2043.
    assert(fInvCDF(adjacent, T(2), T(0.0625)) == T(false, 1980, UInt!64(1UL << 63)));
}

/++
Computes the F log probability density function (LPDF).

Returns the natural logarithm of the density.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0), $(D df1 < 2)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 0), $(D df1 == 2)) $(TD $(D 0)))
    $(TR $(TD $(D x == 0), $(D df1 > 2)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == T.infinity)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x < 0) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate LPDF
    df1 = positive numerator degrees of freedom
    df2 = positive denominator degrees of freedom

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/F-distribution, F Distribution)
+/
@safe pure nothrow @nogc
T fLPDF(T)(const T x, const T df1, const T df2)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (df1 > 0, "df1 must be greater than zero")
    in (df2 > 0, "df2 must be greater than zero")
{
    import mir.math.common: log, exp, fabs;
    import mir.math.internal.log1p: log1p;
    import mir.math.internal.log_beta: logBeta;

    if (x == 0)
        return df1 < 2 ? T.infinity : df1 == 2 ? T(0) : -T.infinity;
    if (x == T.infinity)
        return -T.infinity;
    const T a = df1 * T(0.5), b = df2 * T(0.5);
    if (df1 == 2 && b > 0 && b < T.infinity)
    {
        const T ratio = x / b;
        if (ratio < T.min_normal)
            // Form the scale factor before multiplying a subnormal x;
            // x/b may round to zero even when its contribution matters.
            return -x * (1 + 1/b);
        if (ratio < T.infinity)
            return -(b + 1) * log1p(ratio);
        return -(b + 1) * (log(x) - log(b));
    }
    if (a >= 32 && b >= 32 && a < T.infinity && b < T.infinity)
        return fLargeShapeLPDF(x, a, b);

    // z=r/(1+r) is the beta argument, r=df1*x/df2. Evaluate both
    // logarithms independently: subtracting z from one loses the upper tail.
    const T degreeRatio = df1 / df2;
    const T r = degreeRatio * x;
    const bool usableRatio = degreeRatio >= T.min_normal && degreeRatio < T.infinity
        && r >= T.min_normal && r < T.infinity;
    const T logR = r >= T.min_normal && r < T.infinity
        ? log(r) : log(df1) - log(df2) + log(x);
    const T small = r >= T.min_normal && r < T.infinity
        ? (r <= 1 ? r : 1/r) : exp(-fabs(logR));
    const T correction = log1p(small);
    const T logZ = logR <= 0 ? logR - correction : -correction;
    const T logW = logR <= 0 ? -correction : -logR - correction;
    T normalization;
    const T smallShape = a < b ? a : b;
    const T largeShape = a < b ? b : a;
    if (largeShape >= 32 && largeShape < T.infinity)
    {
        // Only one shape is large here. Subtract its log-gamma terms
        // algebraically instead of forming two nearly equal large values.
        import std.mathspecial: logGamma;
        const T ratio = smallShape / largeShape;
        const T l = log1p(ratio);
        normalization = T(logGamma(smallShape)) - smallShape * log(largeShape)
            - (largeShape * l - smallShape) - (smallShape - T(0.5)) * l
            + fStirlingCorrection(1/largeShape)
            - fStirlingCorrection((1/largeShape)/(1+ratio));
    }
    else
        normalization = logBeta(a, b);
    return a * logZ + b * logW - log(x) - normalization;
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: log;
    import mir.test: shouldApprox;

    0.50.fLPDF(1, 1).shouldApprox == log(0.3001054);
    0.75.fLPDF(1, 2).shouldApprox == log(0.2532039);
    0.25.fLPDF(0.5, 4).shouldApprox == log(0.4904035);
    0.10.fLPDF(2, 1).shouldApprox == log(0.7607258);
    0.00.fLPDF(1, 3).shouldApprox == double.infinity;
}


/++
Computes the F natural logarithm of the density in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = nonnegative observation, including positive infinity
    df1 = finite positive numerator degrees of freedom
    df2 = finite positive denominator degrees of freedom

Returns:
    The natural logarithm of the density as $(D T). At zero the limit is positive infinity, zero, or negative infinity as df1 is below, equal to, or above two. At infinity it is negative infinity.
    An unresolved guarded evaluation returns NaN.
+/
@safe pure nothrow @nogc
T fLPDF(T)(const T x, const T df1, const T df2)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (!x.isNaN && (!x.sign || (!x.coefficient && !x.isInfinity)))
    in (df1.exponent != long.max && !df1.sign && !!df1.coefficient)
    in (df2.exponent != long.max && !df2.sign && !!df2.coefficient)
{
    import mir.stat.distribution.internal.fp_f: fDensity;
    return fDensity!true(x, df1, df2);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(fLPDF(T(0), T(2), T(4)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias U = UInt!64;
    const infinity = T(false, long.max, U(0));
    assert(fPDF(T(0), T(1), T(5)).isInfinity);
    assert(fPDF(T(0), T(2), T(5)) == T(1));
    assert(fPDF(T(0), T(3), T(5)) == T(0));
    assert(fLPDF(T(0), T(3), T(5)) == T(true, long.max, U(0)));
    assert(fPDF(infinity, T(4), T(5)) == T(0));
    assert(fLPDF(infinity, T(4), T(5)).sign);
    assert(fPDF(T(1.5), T(4), T(6)) == T(0.25));
    assert(fPDF(1.5, 4.0, 6.0) == 0.25);
    assert(fPDF(T(0.5), T(4), T(2)) == T(0.5));
    const floor = T(false, long.min, U(1));
    assert(fPDF(floor, T(2), floor) == T(false, -65, U(0xaaaaaaaaaaaaaaabUL)));
    // 3*x/2 is exactly halfway even on the normal grid; 3*log(1+x/2)
    // has the smaller magnitude. Exercise both sides of the tiny-r cutoff.
    foreach (int e; [-263, -293, -363])
    {
        const x = T(false, e, U(0x8000000000000001UL));
        assert(fLPDF(x, T(2), T(4)) == T(true, e, U(0xc000000000000001UL)));
    }
    // (b+1)*x/b = 1.5 units at the floor; log1p puts the result below the tie.
    assert(fLPDF(floor, T(2), T(4)) == T(true, long.min, U(1)));
    assert(fLPDF(floor, T(2), T(2)) == T(true, long.min, U(2)));
    // At x=a=2^-1000, log(a/x)=0 and the leading term is 2*a*log(a).
    const tiny = T(false, -1000, U(1));
    const degrees = T(false, -999, U(1));
    assert(fLPDF(tiny, degrees, T(2)) == T(true, -1053, U(0xad496b6802e49cd2UL)));
    const nearerZero = T(false, -1001, U(1));
    assert(fLPDF(nearerZero, degrees, degrees).isNaN);
    assert(fPDF(nearerZero, degrees, degrees) == T(1));
    // The height at one is 2^1000/sqrt(6*pi) to the displayed precision.
    assert(fPDF(T(1), T(false, 2000, U(1)), T(false, 2001, U(1))) ==
        T(false, 934, U(0xebdb7a97d62ad194UL)));
}

version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias U = UInt!64;
    // MPFR log-gamma normalization and independent integration of the
    // binomial series at the represented noninteger degrees. The target
    // lies between the CDFs at the two bounding F quantile midpoints.
    const x = T(false, -64, U(0xc000000000000001UL));
    const p = T(false, -65, U.max);
    const df1 = T(false, -61, U(0x9000000000000001UL));
    const df2 = T(false, -61, U(0x97ffffffffffffffUL));
    assert(fPDF(x, df1, df2) == T(false, -64, U(0x84478dc8908decb1UL)));
    assert(fLPDF(x, df1, df2) == T(true, -64, U(0xa906d15d65201996UL)));
    assert(fCDF(x, df1, df2) == T(false, -65, U(0xc6d404bfede9accbUL)));
    assert(fCCDF(x, df1, df2) == T(false, -64, U(0x9c95fda0090b299bUL)));
    assert(fInvCDF(p, df1, df2) == T(false, -64, U(0xfddab212c5d2cd86UL)));
    // tan(pi*p/2)^2 differs from (pi*p/2)^2 by O(p^4).
    assert(fInvCDF(T(false, -700, U(1)), T(1), T(1)) == T(false, -1462, U(0x9de9e64df22ef2d2UL)));
}

// For large degrees, remove cancellation between the beta normalization and
// density terms by centering at x=1. Keep all arithmetic in the input type.
private @safe pure nothrow @nogc
T fLargeShapeLPDF(T)(const T x, const T a, const T b)
{
    pragma(inline, false);
    import mir.math.common: log, fabs;
    import mir.math.internal.log1p: log1p;
    import mir.stat.constant: LOGSQRT2PI;
    const T small = a < b ? a : b;
    const T large = a < b ? b : a;
    const T ratio = small / large;
    const T logSum = log1p(ratio);
    const T p = a <= b ? ratio / (1 + ratio) : 1 / (1 + ratio);
    const T q = a <= b ? 1 / (1 + ratio) : ratio / (1 + ratio);
    const T d = x - 1;
    const T denominator = 1 + p * d;
    const T za = q * d / denominator;
    const T zb = -p * d / denominator;
    T centered;
    if (fabs(za) <= T(0.5) && fabs(zb) <= T(0.5))
        centered = a * fLog1pmx(za) + b * fLog1pmx(zb);
    else
    {
        // Away from the center use logarithms of the odds, avoiding x*a.
        const T logR = log(a) - log(b) + log(x);
        import mir.math.common: exp;
        const T correction = log1p(exp(-fabs(logR)));
        const T logZ = logR <= 0 ? logR - correction : -correction;
        const T logW = logR <= 0 ? -correction : -logR - correction;
        const T logP = a <= b ? log(small) - log(large) - logSum : -logSum;
        const T logQ = a <= b ? -logSum : log(small) - log(large) - logSum;
        centered = large * ((a / large) * (logZ - logP)
            + (b / large) * (logW - logQ));
    }
    return centered - log(x) + T(0.5) * (log(small) - logSum)
        - T(LOGSQRT2PI) - fStirlingCorrection(1/a)
        - fStirlingCorrection(1/b) + fStirlingCorrection((1/large)/(1+ratio));
}

// log(1+z)-z without subtracting nearly equal values, for |z|<=1/2.
private @safe pure nothrow @nogc
T fLog1pmx(T)(const T z)
{
    const T t = z / (2 + z), t2 = t*t;
    enum terms = (T.mant_dig + 2) / 3 + 2;
    T polynomial = T(1) / (2*terms + 1);
    static foreach (j; 0 .. terms-1)
        polynomial = T(1) / (2*(terms-j-1)+1) + t2*polynomial;
    return -z*t + 2*t*t2*polynomial;
}

// Stirling correction for shape>=32; the omitted term is below 1e-24.
private @safe pure nothrow @nogc
T fStirlingCorrection(T)(const T r)
{
    const T r2 = r*r;
    return r*(T(1)/12 + r2*(-T(1)/360 + r2*(T(1)/1260
        + r2*(-T(1)/1680 + r2*(T(1)/1188 + r2*(-T(691)/360360 + r2/156))))));
}

// Density endpoints and references evaluated independently with 100-digit arithmetic.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual, exp;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (df; [T(0.5), T(1), T(2), T(3), T(100)])
        {
            const T expected = df < 2 ? T.infinity : df == 2 ? T(1) : T(0);
            assert(fPDF(T(0), df, T(4)) == expected);
            assert(fLPDF(T(0), df, T(4)) == (df < 2 ? T.infinity : df == 2 ? T(0) : -T.infinity));
            assert(fPDF(T.infinity, df, T(4)) == 0);
            assert(fLPDF(T.infinity, df, T(4)) == -T.infinity);
        }
        assert(approxEqual(fPDF(T(1), T(100), T(100)),
            T(1.989730934679469037453176256054261535L), T(32)*T.epsilon));
        assert(approxEqual(fLPDF(T(1), T(1e10), T(1e10)),
            T(9.900839751180610368892395415558068497L), T(16)*T.epsilon));
        assert(approxEqual(fLPDF(T(1), T(1), T(1e10)),
            T(-1.418938533254672741779496403072284307L), T(128)*T.epsilon));
        // The df1=2 density approaches one at zero; its log approaches zero.
        assert(approxEqual(fLPDF(T(1e-20L), T(2), T(4)), T(-1.5e-20L),
            T(16)*T.epsilon, T(0)));
        foreach (x; [T(0.01), T(0.5), T(1), T(2), T(100)])
            assert(approxEqual(fPDF(x, T(5), T(7)), exp(fLPDF(x, T(5), T(7))),
                T(256)*T.epsilon, T(0)));
    }}
    // Tail powers overflow in the direct expression, but the log density is finite.
    assert(approxEqual(fLPDF(1e300, 2.0, 2.0), -1381.551055796427410461721857,
        4e-15));
    assert(approxEqual(fPDF(1e100, 2.0, 2.0), 1e-200, 2e-13, 0.0));
}


// Calculate the smaller beta argument directly, retaining the upper tail
// even when df1*x overflows or the larger argument would round to one.
private @safe pure nothrow @nogc
T fProbability(T, bool complement)(const T x, const T df1, const T df2)
{
    import mir.stat.distribution.beta: betaCDF, betaCCDF;
    import mir.math.common: log, exp;
    if (x == 0)
        return complement ? T(1) : T(0);
    if (x == T.infinity)
        return complement ? T(0) : T(1);
    const T ratio = df1 / df2;
    T r = ratio*x;
    if (!(ratio >= T.min_normal && ratio < T.infinity
        && r >= T.min_normal && r < T.infinity))
        r = exp(log(df1) - log(df2) + log(x));
    const T a = df1*T(0.5), b = df2*T(0.5);
    if (r <= 1)
    {
        const T z = r/(1+r);
        static if (complement)
            return betaCCDF(z, a, b);
        else
            return betaCDF(z, a, b);
    }
    // Divide first: 1/(1+r) would discard a representable tail when r
    // overflows. The logarithmic fallback is needed only in that case.
    const T inverse = r < T.infinity ? 1/r : exp(log(df2)-log(df1)-log(x));
    const T z = inverse/(1+inverse);
    static if (complement)
        return betaCDF(z, b, a);
    else
        return betaCCDF(z, b, a);
}

// F(2,2) has CDF x/(1+x), survival 1/(1+x), and quantile p/(1-p).
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.algorithm.comparison: max;
    import mir.math.common: approxEqual;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        assert(fCDF(T(0), T(2), T(2)) == 0);
        assert(fCCDF(T(0), T(2), T(2)) == 1);
        assert(fCDF(T.infinity, T(2), T(2)) == 1);
        assert(fCCDF(T.infinity, T(2), T(2)) == 0);
        // Phobos may evaluate this subnormal tail through exp(log(x)).
        // Allow for logarithmic rounding amplified by the exponent range:
        // https://github.com/dlang/phobos/issues/11111
        // Keep zero absolute tolerance so a lost tail still fails.
        const T tailTolerance = T(max(256, T.max_exp)) * T.epsilon;
        assert(approxEqual(fCCDF(T.max, T(2), T(2)), T(1)/T.max,
            tailTolerance, T(0)));
        foreach (p; [T(0.001), T(0.25), T(0.5), T(0.75), T(0.999)])
            assert(approxEqual(fInvCDF(p, T(2), T(2)), p/(1-p), T(128)*T.epsilon, T(0)));
    }}
    assert(approxEqual(fCCDF(1e308, 4.0, 2.0), cast(double)1e-308L, 4e-13, 0.0));
    // Independent cot(pi*(1-p)/2)^2 reference at the exact binary input p.
    assert(approxEqual(fInvCDF(1-1e-10, 1.0, 1.0),
        40528466750254081239.61589107317028169, 2e-13));
    assert(approxEqual(fCCDF(40528466750254081239.61589107317028169, 1.0, 1.0),
        1.000000082740371e-10, 2e-13, 0.0));
}

// Shape-one beta identities check unequal degrees and quantile reflection.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: expm1, log, log1p;
    import mir.math.common: approxEqual;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (df; [T(0.5), T(1), T(4), T(20)])
        foreach (p; [T(0.01), T(0.25), T(0.75), T(0.99)])
        {
            const T shape = df*T(0.5);
            const T expectedLower = shape * expm1(-log1p(-p)/shape);
            const T expectedUpper = 1 / (shape * expm1(-log(p)/shape));
            assert(approxEqual(fInvCDF(p, T(2), df), expectedLower, T(512)*T.epsilon, T(0)));
            assert(approxEqual(fInvCDF(p, df, T(2)), expectedUpper, T(512)*T.epsilon, T(0)));
        }
    }}
    assert(approxEqual(fInvCDF(0.25, 20.0, 2.0),
        0.672502395887257562679242875427350516, 2e-14));
}

// A tiny lower-tail p must not be replaced by a complementary probability
// that rounds to one, even when its beta quantile is above one half.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    import std.math: expm1, log;
    const double p = 1e-100;
    const double expected = 1 / (1000 * expm1(-log(p)/1000));
    assert(approxEqual(fInvCDF(p, 2000.0, 2.0), expected, 2e-14));
}
// These heavy-tail quantiles lie outside the double range; logarithmic
// odds scaling must preserve the appropriate overflow/underflow limits.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    assert(fInvCDF(0.99, 1.0, 0.01) == double.infinity);
    assert(fInvCDF(0.01, 0.01, 1.0) == 0);
}

// Independent 100-digit references for density fallbacks away from the peak.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    import std.math: nextUp;
    const double tiny = nextUp(0.0);
    assert(fLPDF(tiny, 2.0, 4.0) == -2*tiny);
    assert(approxEqual(fLPDF(tiny, 1.0, 1.0),
        371.075306074841230982910221871687758345, 4e-15));
    assert(approxEqual(fLPDF(1e308, 2.0, 0.5),
        -888.228128754107451634193619893926230543, 4e-15));
    assert(approxEqual(fLPDF(1e308, 1.0, 0.5),
        -888.325654114039056860965738764679150217, 4e-15));
    assert(approxEqual(fLPDF(0.01, 100.0, 64.0),
        -149.200721337238705029942855422958031302, 4e-15));
    assert(approxEqual(fLPDF(100.0, 64.0, 100.0),
        -158.411061709214888759771180495116846251, 4e-15));
    assert(approxEqual(fCDF(4.0, 2.0, 2.0), 0.8, 4e-15));
}
