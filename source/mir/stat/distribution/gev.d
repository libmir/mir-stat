/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Generalized_extreme_value_distribution, Generalized Extreme Value (GEV) Distribution).

The parameters are finite location $(D mu), positive finite scale $(D sigma),
and finite shape $(D xi). Positive scale is a requirement of the distribution
and is checked by the extended-precision overloads.

For $(D xi > 0), the support is $(D x >= b); for $(D xi < 0), it is
$(D x <= b), where $(D b = mu - sigma / xi). Shape zero gives the Gumbel
distribution on the whole real line. The forward functions check the
shape-dependent bounds with contracts rather than extending outside them.

The built-in implementation uses the Gumbel formulas when $(D fabs(xi) <= T.min_normal).
Tables for nonzero shape refer to shapes outside this approximation range.

The $(D Fp) overloads evaluate the represented arguments with guard bits
and a separate working exponent. They classify finite support boundaries
before rounding and retain nonzero shape in the Gumbel limit. Universal
correct rounding is unproven; cancellation beyond working precision may
produce zero in a log-density or quantile. Tests exercise 64-, 128-,
and 256-bit coefficients on x86-64 and 32-, 64-, and 128-bit coefficients
on x86.

The special-value tables assume parameters in the stated domain. Finite
expressions are subject to floating-point rounding and range limits.
Contract violations are not prescribed return values: disabling contracts
does not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: Ilia Ki, John Michael Hall

Copyright: 2022-3 Mir Stat Authors.

+/

module mir.stat.distribution.gev;

import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_gev: gevSupported;
import mir.stat.distribution.internal.fp_location_scale: position;
import mir.stat.internal.standardize: standardize;

import mir.internal.utility: isFloatingPoint;
import mir.stat.internal.shape_transform: log1pScaled, expm1Scaled;

import mir.math.common: fabs, exp, log;

/++
Computes the generalized extreme value (GEV) probability density function (PDF).

Returns a density, which may exceed one; it is not a point probability.
Here $(D b = mu - sigma / xi) denotes a finite support boundary.
Boundary formulas describe the limiting values; rounding the calculation of
$(D b) can place an observation slightly inside or outside the support.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == b), $(D xi > 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == b), $(D -1 < xi && xi < 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == b), $(D xi == -1)) $(TD $(D 1 / sigma)))
    $(TR $(TD $(D x == b), $(D xi < -1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == T.infinity), $(D xi >= 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == -T.infinity), $(D xi <= 0)) $(TD $(D 0)))
    $(TR $(TD Outside the support) $(TD Contract violation))
    $(TR $(TD NaN, $(D xi == 0)) $(TD NaN))
    $(TR $(TD NaN, $(D xi != 0)) $(TD Contract violation))
)

Params:
    x = value to evaluate
    mu = finite location
    sigma = positive finite scale
    xi = finite shape

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Generalized_extreme_value_distribution, Generalized Extreme Value (GEV) Distribution)
+/
@safe pure nothrow @nogc
T gevPDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (isFloatingPoint!T)
    in (xi >= 0 || x <= mu - sigma / xi, "if xi is less than zero, x must be less than or equal to mu - sigma / xi")
    in (xi <= 0 || x >= mu - sigma / xi, "if xi is greater than zero, xi must be greater than or equal to mu - sigma / xi")
{
    auto s = standardize(x, mu, sigma);
    if (xi.fabs <= T.min_normal)
    {
        auto t = exp(-s);
        if (t == T.infinity)
            return 0;
        return t * exp(-t) / sigma;
    }
    auto v = 1 + xi * s;
    if (v <= 0)
        return xi == -1 ? 1 / sigma : xi < -1 ? T.infinity : T(0);
    auto a = exp(-log1pScaled(s, xi));
    if (a == T.infinity)
        return 0;
    const T denominator = v * sigma;
    if (denominator == T.infinity && v <= T.max)
        // Both divisors are positive; their product can overflow even when
        // the final subnormal density is representable.
        return (a * exp(-a) / v) / sigma;
    return a * exp(-a) / denominator;
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    gevPDF(-3, 2, 3, -0.5).shouldApprox == 0.02120353011709564;
    gevPDF(-1, 2, 3, +0.5).shouldApprox == 0.04884170370329114;
    gevPDF(-1, 2, 3, 0.0).shouldApprox == 0.05979135957800574;
}

// Checking v <= 0 branch
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;
    gevPDF(-1.0, 0, 1, 1).should == 0;
}

/// The sign of the shape determines which quantile endpoint is finite.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(gevInvCDF(0.0, 0.0, 2.0, 0.5) == -4.0);
    assert(gevInvCDF(1.0, 0.0, 2.0, -0.5) == 4.0);
    assert(gevInvCDF(0.0, 0.0, 2.0, 0.0) == -double.infinity);
    assert(gevInvCDF(1.0, 0.0, 2.0, 0.0) == double.infinity);
}

/++
Evaluates the generalized extreme value density with guarded precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation on the support; shape zero also accepts NaN.
    mu = Finite location.
    sigma = Positive finite scale.
    xi = Finite shape. Shape zero gives the Gumbel distribution.

Returns:
    The density in type T. Zero at infinity and at a finite lower endpoint. At a finite upper endpoint the limit is zero, reciprocal scale, or positive infinity for shape above, equal to, or below minus one.
+/
@safe pure nothrow @nogc
T gevPDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (is(T == Fp!size, size_t size))
    in (!mu.isSpecial && !xi.isSpecial && !sigma.isSpecial && !sigma.sign && !!sigma.coefficient)
    in (gevSupported(x, mu, sigma, xi))
{
    import mir.stat.distribution.internal.fp_gev: gevDensity;
    return gevDensity!false(x, mu, sigma, xi);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gevPDF(T(2), T(0), T(2), T(-1)) == T(0.5));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent 380-digit decimal references at shared binary inputs.
    {
        alias T = Fp!64;
        enum expected = T(false, -67, UInt!64(0xdaef2fa7fce9f4aeUL));
        assert(gevPDF(T(-1.5), T(-0.5), T(3), T(-0.25)) == expected);
        assert(approxEqual(gevPDF(-1.5, -0.5, 3.0, -0.25),
            0.10690152388962292, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -130, UInt!128.fromHexString("8596166ec7ec758d1174974c8b7f7ee9"));
        assert(gevPDF(T(-1.5), T(-0.5), T(3), T(0.375)) == expected);
        assert(approxEqual(gevPDF(-1.5, -0.5, 3.0, 0.375),
            0.1304553513636901, 8 * double.epsilon));
    }
    alias T = Fp!64;
    assert(gevPDF(T(1), T(0), T(2), T(-2)) == T(double.infinity));
    assert(gevPDF(T(4), T(0), T(2), T(-0.5)) == T(0));
    assert(gevPDF(T(double.infinity), T(0), T(1), T(0)) == T(0));
    // Division by the scale recovers a density after the Gumbel upper
    // tail alone has rounded to zero (standardized observation 2^63).
    const scale = T(false, long.min + 256, UInt!64(1));
    const x = T(false, long.min + 319, UInt!64(1));
    assert(gevPDF(x, T(0), scale, T(0)) ==
        T(false, -4083141060989547003L, UInt!64(0x98d3377e65eee9c8UL)));
    assert(gevPDF(T(double.nan), T(0), T(1), T(0)).isNaN);
    assert(gevPDF(T(1000), T(0), T(1), T(1)).coefficient);
    assert(gevPDF(T(-1000), T(0), T(1), T(0)) == T(0));
}

/++
Computes the generalized extreme value (GEV) cumulative distribution function (CDF).

Returns the lower-tail probability $(D P(X <= x)).
Here $(D b = mu - sigma / xi) denotes a finite support boundary.
Boundary formulas describe the limiting values; rounding the calculation of
$(D b) can place an observation slightly inside or outside the support.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == b), $(D xi > 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == -T.infinity), $(D xi <= 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == b), $(D xi < 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == T.infinity), $(D xi >= 0)) $(TD $(D 1)))
    $(TR $(TD Outside the support) $(TD Contract violation))
    $(TR $(TD NaN, $(D xi == 0)) $(TD NaN))
    $(TR $(TD NaN, $(D xi != 0)) $(TD Contract violation))
)

Params:
    x = value to evaluate
    mu = finite location
    sigma = positive finite scale
    xi = finite shape

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Generalized_extreme_value_distribution, Generalized Extreme Value (GEV) Distribution)
+/
@safe pure nothrow @nogc
T gevCDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (isFloatingPoint!T)
    in (xi >= 0 || x <= mu - sigma / xi, "if xi is less than zero, x must be less than or equal to mu - sigma / xi")
    in (xi <= 0 || x >= mu - sigma / xi, "if xi is greater than zero, xi must be greater than or equal to mu - sigma / xi")
{
    auto s = standardize(x, mu, sigma);
    if (xi.fabs <= T.min_normal)
        return exp(-exp(-s));
    auto v = 1 + xi * s;
    if (v <= 0)
        return xi > 0 ? 0 : 1;
    auto a = exp(-log1pScaled(s, xi));
    return exp(-a);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    gevCDF(-3, 2, 3, -0.5).shouldApprox == 0.034696685646156494;
    gevCDF(-1, 2, 3, +0.5).shouldApprox == 0.01831563888873418;
    gevCDF(-1, 2, 3, 0.0).shouldApprox == 0.06598803584531254;
}

// Checking v <= 0 branch
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;
    gevCDF(-1.0, 0, 1, 1).should == 0;
    gevCDF(1.0, 0, 1, -1).should == 1;
}

/++
Evaluates the generalized extreme value lower-tail probability with guarded precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation on the support; shape zero also accepts NaN.
    mu = Finite location.
    sigma = Positive finite scale.
    xi = Finite shape. Shape zero gives the Gumbel distribution.

Returns:
    The lower-tail probability in type T. Zero at the lower endpoint and one at the upper endpoint.
+/
@safe pure nothrow @nogc
T gevCDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (is(T == Fp!size, size_t size))
    in (!mu.isSpecial && !xi.isSpecial && !sigma.isSpecial && !sigma.sign && !!sigma.coefficient)
    in (gevSupported(x, mu, sigma, xi))
{
    import mir.stat.distribution.internal.fp_gev: gevTail;
    return gevTail!false(x, mu, sigma, xi);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gevCDF(T(-1), T(0), T(1), T(1)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent 380-digit decimal references at shared binary inputs.
    {
        alias T = Fp!64;
        enum expected = T(false, -65, UInt!64(0x8125f8ec20343fb4UL));
        assert(gevCDF(T(-1.5), T(-0.5), T(3), T(-0.25)) == expected);
        assert(approxEqual(gevCDF(-1.5, -0.5, 3.0, -0.25),
            0.2522428310622691, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -130, UInt!128.fromHexString("f59c263950c0f2d53f197b5283755a2a"));
        assert(gevCDF(T(-1.5), T(-0.5), T(3), T(0.375)) == expected);
        assert(approxEqual(gevCDF(-1.5, -0.5, 3.0, 0.375),
            0.2398534748537608, 8 * double.epsilon));
    }
    alias T = Fp!64;
    assert(gevCDF(T(1000), T(0), T(1), T(0)) == T(1));
    assert(gevCDF(T(-1000), T(0), T(1), T(0)) == T(0));
    assert(gevCDF(T(double.nan), T(0), T(1), T(0)).isNaN);
    assert(gevCDF(T(-double.infinity), T(0), T(1), T(-1)) == T(0));
    // With xi=3 the lower endpoint -1/3 falls between these inputs.
    const inside = T(true, -65, UInt!64(0xaaaaaaaaaaaaaaaaUL));
    T outside = inside;
    outside.coefficient += 1;
    assert(gevSupported(inside, T(0), T(1), T(3)));
    assert(!gevSupported(outside, T(0), T(1), T(3)));
    assert(gevCDF(inside, T(0), T(1), T(3)) == T(false, -3812019, UInt!64(0xea35da55cfcb7719UL)));
}

/++
Computes the generalized extreme value (GEV) complementary cumulative distribution function (CCDF).

Evaluates the upper tail directly, rather than subtracting the CDF from one,
so small probabilities are retained.

Implementation_Notes:
    With $(D s = (x - mu) / sigma), computes the interior power through
    $(D h = log(1 + xi * s) / xi) and $(D exp(-h)). For float and double
    precision, uses $(D log1p) when $(D abs(xi * s) < 1.0 / 8) to avoid
    cancellation in the logarithm. Extended precision always uses $(D log1p).
    The choice follows $(D T.mant_dig), since $(D real) varies between targets.
    DMD 2.102 uses a compensated logarithm instead of its problematic
    $(D log1p) implementation.

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.
Here $(D b = mu - sigma / xi) denotes a finite support boundary.
Boundary formulas describe the limiting values; rounding the calculation of
$(D b) can place an observation slightly inside or outside the support.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == b), $(D xi > 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == -T.infinity), $(D xi <= 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == b), $(D xi < 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == T.infinity), $(D xi >= 0)) $(TD $(D 0)))
    $(TR $(TD Outside the support) $(TD Contract violation))
    $(TR $(TD NaN, $(D xi == 0)) $(TD NaN))
    $(TR $(TD NaN, $(D xi != 0)) $(TD Contract violation))
)

Params:
    x = value to evaluate
    mu = finite location
    sigma = positive finite scale
    xi = finite shape

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Generalized_extreme_value_distribution, Generalized Extreme Value (GEV) Distribution)
+/
@safe pure nothrow @nogc
T gevCCDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (isFloatingPoint!T)
    in (xi >= 0 || x <= mu - sigma / xi, "if xi is less than zero, x must be less than or equal to mu - sigma / xi")
    in (xi <= 0 || x >= mu - sigma / xi, "if xi is greater than zero, xi must be greater than or equal to mu - sigma / xi")
{
    import mir.stat.distribution.internal.one_minus_exp: oneMinusExpNeg;

    // Evaluate the tail before the CDF can round to one.
    const T s = standardize(x, mu, sigma);
    if (xi.fabs <= T.min_normal)
        return oneMinusExpNeg(exp(-s));
    const T u = xi * s;
    const T v = 1 + u;
    if (v <= 0)
        return xi > 0 ? 1 : 0;

    const T h = log1pScaled(s, xi);
    return oneMinusExpNeg(exp(-h));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    gevCCDF(-3, 2, 3, -0.5).shouldApprox == 0.965303314353844;
    gevCCDF(-1, 2, 3, +0.5).shouldApprox == 0.981684361111266;
    gevCCDF(-1, 2, 3, 0.0).shouldApprox == 0.934011964154687;
}

// Checking v <= 0 branch
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;
    gevCCDF(-1.0, 0, 1, 1).should == 1;
    gevCCDF(1.0, 0, 1, -1).should == 0;
}

// Direct tails retain small probabilities for zero, positive, and negative shapes.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T expected = T(4.248354255291588986304977843631582169098337L * 1e-18L);
        assert(approxEqual(gevCCDF(T(40), T(0), T(1), T(0)) / expected,
            T(1), 8 * T.epsilon, T(0)));
        assert(approxEqual(gevCCDF(T(122), T(2), T(3), T(0)) / expected,
            T(1), 8 * T.epsilon, T(0)));

        const T x = T(1e20);
        // Exponentiation amplifies error in the logarithm by its magnitude.
        assert(approxEqual(gevCCDF(x, T(0), T(1), T(1)) / (1 / x),
            T(1), 4 * T.epsilon * log(x), T(0)));
        const T nearUpper = 4 * (1 - T.epsilon);
        const T tiny = T.epsilon * T.epsilon * T.epsilon * T.epsilon;
        assert(approxEqual(gevCCDF(nearUpper, T(0), T(1), T(-0.25)) / tiny,
            T(1), 4 * T.epsilon * fabs(log(tiny)), T(0)));

        assert(gevCCDF(T(4), T(0), T(1), T(-0.25)) == 0);
        assert(gevCCDF(T(-4), T(0), T(1), T(0.25)) == 1);
        assert(gevCCDF(T.infinity, T(0), T(1), T(0)) == 0);
        assert(gevCCDF(-T.infinity, T(0), T(1), T(0)) == 1);
        assert(gevCCDF(T.infinity, T(0), T(1), T(1)) == 0);
        assert(gevCCDF(-T.infinity, T(0), T(1), T(-1)) == 1);

        foreach (xi; [T(-2), T(-1), T(-0.5), T(0), T(0.25), T(1)])
            assert(approxEqual(gevCDF(T(0.125), T(0), T(2), xi)
                + gevCCDF(T(0.125), T(0), T(2), xi), T(1), 8 * T.epsilon, T(0)));
    }}
}

// Small shapes approach the Gumbel limit without rounding 1 + xi * s to one.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: nextUp;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T expected = T(0.30779937244465364613457800281721023851L);
        foreach (xi; [T.epsilon / 16, -T.epsilon / 16,
            2 * T.min_normal, -2 * T.min_normal])
            assert(approxEqual(gevCCDF(T(1), T(0), T(1), xi),
                expected, 8 * T.epsilon, T(0)));

        // The product can be subnormal or round to zero.
        const T atLocation = T(0.63212055882855767840447622983853913255L);
        assert(approxEqual(gevCCDF(nextUp(T(0)), T(0), T(1), 2 * T.min_normal),
            atLocation, 8 * T.epsilon, T(0)));

        // Overflow of a finite product does not imply a zero tail probability.
        assert(approxEqual(gevCCDF(T(2), T(0), T(1), T.max),
            atLocation, 8 * T.epsilon, T(0)));
        assert(approxEqual(gevCCDF(T(-2), T(0), T(1), -T.max),
            atLocation, 8 * T.epsilon, T(0)));
    }}
}

// Both sides of the logarithm cutoff agree with independent reference values.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: nextDown, nextUp;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T[2][2] cases = [
            [T(0.125), T(0.32277000913152354465704295941556212577L)],
            [T(-0.125), T(0.29079376683063948552877145237498560910L)]];
        foreach (entry; cases)
            foreach (s; [nextDown(T(1)), T(1), nextUp(T(1))])
                // Moving s by one ULP changes the probability by O(epsilon).
                assert(approxEqual(gevCCDF(s, T(0), T(1), entry[0]),
                    entry[1], 16 * T.epsilon, T(0)));
    }}
}

/++
Evaluates the generalized extreme value strict upper-tail probability with guarded precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation on the support; shape zero also accepts NaN.
    mu = Finite location.
    sigma = Positive finite scale.
    xi = Finite shape. Shape zero gives the Gumbel distribution.

Returns:
    The strict upper-tail probability in type T. One at the lower endpoint and zero at the upper endpoint. Small upper tails are evaluated directly.
+/
@safe pure nothrow @nogc
T gevCCDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (is(T == Fp!size, size_t size))
    in (!mu.isSpecial && !xi.isSpecial && !sigma.isSpecial && !sigma.sign && !!sigma.coefficient)
    in (gevSupported(x, mu, sigma, xi))
{
    import mir.stat.distribution.internal.fp_gev: gevTail;
    return gevTail!true(x, mu, sigma, xi);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gevCCDF(T(-1), T(0), T(1), T(1)) == T(1));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent 380-digit decimal references at shared binary inputs.
    {
        alias T = Fp!64;
        enum expected = T(false, -64, UInt!64(0xbf6d0389efe5e026UL));
        assert(gevCCDF(T(-1.5), T(-0.5), T(3), T(-0.25)) == expected);
        assert(approxEqual(gevCCDF(-1.5, -0.5, 3.0, -0.25),
            0.7477571689377309, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -128, UInt!128.fromHexString("c298f671abcfc34ab039a12b5f22a976"));
        assert(gevCCDF(T(-1.5), T(-0.5), T(3), T(0.375)) == expected);
        assert(approxEqual(gevCCDF(-1.5, -0.5, 3.0, 0.375),
            0.7601465251462391, 8 * double.epsilon));
    }
    alias T = Fp!64;
    // For Gumbel at 1000, the strict upper tail rounds to exp(-1000).
    enum tinyTail = T(false, -1506, UInt!64(0x9e210cf20c4aa07aUL));
    assert(gevCCDF(T(1000), T(0), T(1), T(0)) == tinyTail);
    assert(gevCCDF(T(double.infinity), T(0), T(1), T(0)) == T(0));
    assert(gevCCDF(T(-1000), T(0), T(1), T(0)) == T(1));
    const least = T(false, long.min, UInt!64(1));
    assert(gevCCDF(T(1), least, T(1), T(-1)) == least);
    // a = 1.5 least quanta. The strict upper tail is just below a.
    assert(gevCCDF(T(2), T(false, long.min, UInt!64(3)), T(2), T(-1)) == least);
    auto huge = T(1);
    huge.exponent += 100;
    assert(gevCCDF(huge, T(0), T(1), T(0)) == T(0));
    huge.sign = true;
    assert(gevCCDF(huge, T(0), T(1), T(0)) == T(1));
    assert(!gevSupported(T(-double.infinity), T(0), T(1), T(1)));
    assert(!gevSupported(T(double.nan), T(0), T(1), T(1)));
    // At shape one the denominator and the exponential both perturb
    // half a least quantum. Moving the location by four quanta changes
    // which side wins. Reflection preserves the standardized distance.
    const four = T(false, long.min, UInt!64(4));
    assert(gevCCDF(T(2), T(0), least, T(1)) == T(0));
    assert(gevCCDF(T(2), four, least, T(1)) == least);
    assert(gevCCDF(T(4), T(2), least, T(1)) == T(0));
    assert(gevCCDF(T(true, long.min, UInt!64(4)), T(-2), least, T(1)) == least);
    // l = 3*sigma/2 cancels the quadratic term; the cubic is negative.
    const two = T(false, long.min, UInt!64(2));
    const three = T(false, long.min, UInt!64(3));
    assert(gevCCDF(T(4), three, two, T(1)) == T(0));
    assert(gevCCDF(T(4), four, two, T(1)) == least);
    // Both small nonzero shapes change the representable tail at z=1000.
    auto nearZero = T(1);
    nearZero.exponent -= 64;
    assert(gevCCDF(T(1000), T(0), T(1), nearZero) ==
        T(false, -1506, UInt!64(0x9e210cf20c4f56e7UL)));
    nearZero.sign = true;
    assert(gevCCDF(T(1000), T(0), T(1), nearZero) ==
        T(false, -1506, UInt!64(0x9e210cf20c45ea0cUL)));
}

/++
Computes the generalized extreme value (GEV) inverse cumulative distribution function (InvCDF).

Uses $(D expm1) to retain the zero-shape limit for small nonzero shapes.

Returns the quantile at cumulative probability $(D p).
Here $(D b = mu - sigma / xi) denotes a finite support boundary.
Boundary formulas describe the limiting values; rounding the calculation of
$(D b) can place an observation slightly inside or outside the support.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0), $(D xi > 0)) $(TD $(D b)))
    $(TR $(TD $(D p == 0), $(D xi <= 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D p == 1), $(D xi < 0)) $(TD $(D b)))
    $(TR $(TD $(D p == 1), $(D xi >= 0)) $(TD $(D T.infinity)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate
    mu = finite location
    sigma = positive finite scale
    xi = finite shape

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Generalized_extreme_value_distribution, Generalized Extreme Value (GEV) Distribution)
+/
@safe pure nothrow @nogc
T gevInvCDF(T)(const T p, const T mu, const T sigma, const T xi)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    auto logp = log(p);
    if (xi.fabs <= T.min_normal)
        return mu - sigma * log(-logp);
    return mu + sigma * expm1Scaled(-log(-logp), xi);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    gevInvCDF(0.034696685646156494, 2, 3, -0.5).shouldApprox == -3;
    gevInvCDF(0.01831563888873418, 2, 3, +0.5).shouldApprox == -1;
    gevInvCDF(0.06598803584531254, 2, 3, 0.0).shouldApprox == -1;
}

/++
Evaluates the generalized extreme value quantile with guarded precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    p = Cumulative probability in [0, 1].
    mu = Finite location.
    sigma = Positive finite scale.
    xi = Finite shape. Shape zero gives the Gumbel distribution.

Returns:
    The quantile in type T. Zero and unit probability give the lower and upper support endpoints, rounded to the result type.
+/
@safe pure nothrow @nogc
T gevInvCDF(T)(const T p, const T mu, const T sigma, const T xi)
    if (is(T == Fp!size, size_t size))
    in (!mu.isSpecial && !xi.isSpecial && !sigma.isSpecial && !sigma.sign && !!sigma.coefficient)
    in (!p.isSpecial && position(p, T(0)) >= 0 && position(p, T(1)) <= 0)
{
    import mir.stat.distribution.internal.fp_gev: gevQuantile;
    return gevQuantile(p, mu, sigma, xi);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gevInvCDF(T(1), T(0), T(2), T(-1)) == T(2));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent 380-digit decimal references at shared binary inputs.
    {
        alias T = Fp!64;
        enum expected = T(false, -63, UInt!64(0xc834ed0275529d82UL));
        assert(gevInvCDF(T(0.625), T(-0.5), T(3), T(-0.25)) == expected);
        assert(approxEqual(gevInvCDF(0.625, -0.5, 3.0, -0.25),
            1.564115167808855, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(false, -126, UInt!128.fromHexString("87910ac206cffad22b01ae9dbf745169"));
        assert(gevInvCDF(T(0.625), T(-0.5), T(3), T(0.375)) == expected);
        assert(approxEqual(gevInvCDF(0.625, -0.5, 3.0, 0.375),
            2.1182276625434038, 8 * double.epsilon));
    }
    alias T = Fp!64;
    // Adjacent represented probabilities straddle exp(-1).
    assert(gevInvCDF(T(false, -65, UInt!64(0xbc5ab1b16779be35UL)), T(0), T(1), T(0)) ==
        T(true, -128, UInt!64(0xa006a027f5f2dc06UL)));
    assert(gevInvCDF(T(false, -65, UInt!64(0xbc5ab1b16779be36UL)), T(0), T(1), T(0)) ==
        T(false, -128, UInt!64(0xbbea08894f83b930UL)));
    assert(gevInvCDF(T(0), T(2), T(3), T(0.5)) == T(-4));
    assert(gevInvCDF(T(0), T(0), T(1), T(0)) == T(-double.infinity));
    assert(gevInvCDF(T(1), T(0), T(1), T(0)) == T(double.infinity));
    // The upper endpoint is 1.5 least quanta. Its rounded value is
    // two; an interior probability approaches the same tie from below.
    const scale = T(false, long.min, UInt!64(3072));
    const least = T(false, long.min, UInt!64(1));
    assert(gevInvCDF(T(0.5), T(0), scale, T(-2048)) == least);
    assert(gevInvCDF(T(1), T(0), scale, T(-2048)) == T(false, long.min, UInt!64(2)));
    // With a still larger shape the positive displacement is too
    // small to materialize even in the separate-exponent calculation.
    auto farShape = T(-1);
    farShape.exponent += 100;
    const farScale = T(false, long.min + 99, UInt!64(3));
    assert(gevInvCDF(T(0.5), T(0), farScale, farShape) == least);
    T cancelScale = farShape;
    cancelScale.sign = false;
    assert(gevInvCDF(T(0.5), T(-1), cancelScale, farShape) == T(0));
    // Mirror the construction at a finite lower endpoint on the normal grid.
    auto normalScale = T(3);
    normalScale.exponent -= 53;
    auto inward = T(-1), endpoint = T(-1);
    inward.coefficient += 1;
    endpoint.coefficient += 2;
    assert(gevInvCDF(T(0.25), T(-1), normalScale, T(2048)) == inward);
    assert(gevInvCDF(T(0), T(-1), normalScale, T(2048)) == endpoint);
    // mu=-1 and sigma=-xi give a zero upper endpoint. The quantile
    // is exactly -(-log(p))^1024 even when the displacement rounds to one.
    assert(gevInvCDF(T(0.75), T(-1), T(1024), T(-1024)) ==
        T(true, -1904, UInt!64(0xa9e0d72879f87cbeUL)));
    auto huge = T(1), tiny = T(1);
    huge.exponent += 100;
    tiny.exponent -= 1000;
    assert(gevInvCDF(T(0.75), T(0), T(1), huge) == T(double.infinity));
    assert(gevInvCDF(T(0.25), T(0), huge, huge) == T(-1));
    assert(gevInvCDF(T(0.75), T(0), T(1), tiny) == gevInvCDF(T(0.75), T(0), T(1), T(0)));
    assert(gevInvCDF(T(0.5), T(-1), T(2), T(-1)) ==
        T(true, -65, UInt!64(0xc5c85fdf473de6afUL)));
    assert(gevInvCDF(T(0.5), T(-1), T(2), T(1)) ==
        T(true, -67, UInt!64(0xeab89ad47d01e888UL)));
}

/++
Computes the generalized extreme value (GEV) log probability density function (LPDF).

Returns the natural logarithm of the density.
Here $(D b = mu - sigma / xi) denotes a finite support boundary.
Boundary formulas describe the limiting values; rounding the calculation of
$(D b) can place an observation slightly inside or outside the support.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == b), $(D xi > 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == b), $(D -1 < xi && xi < 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == b), $(D xi == -1)) $(TD $(D -log(sigma))))
    $(TR $(TD $(D x == b), $(D xi < -1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == T.infinity), $(D xi >= 0)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == -T.infinity), $(D xi <= 0)) $(TD $(D -T.infinity)))
    $(TR $(TD Outside the support) $(TD Contract violation))
    $(TR $(TD NaN, $(D xi == 0)) $(TD NaN))
    $(TR $(TD NaN, $(D xi != 0)) $(TD Contract violation))
)

Params:
    x = value to evaluate
    mu = finite location
    sigma = positive finite scale
    xi = finite shape

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Generalized_extreme_value_distribution, Generalized Extreme Value (GEV) Distribution)
+/
@safe pure nothrow @nogc
T gevLPDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (isFloatingPoint!T)
    in (xi >= 0 || x <= mu - sigma / xi, "if xi is less than zero, x must be less than or equal to mu - sigma / xi")
    in (xi <= 0 || x >= mu - sigma / xi, "if xi is greater than zero, xi must be greater than or equal to mu - sigma / xi")
{
    import mir.math.common: log;

    auto s = standardize(x, mu, sigma);
    if (xi.fabs <= T.min_normal)
    {
        auto t = exp(-s);
        if (t == T.infinity)
            return -T.infinity;
        // Avoid underflow in exp(-s) followed by log, even for finite s.
        return -s - t - log(sigma);
    }
    auto v = 1 + xi * s;
    if (v <= 0)
        return xi == -1 ? -log(sigma) : xi < -1 ? T.infinity : -T.infinity;
    // Keep the logarithm even when the corresponding power underflows.
    const T h = log1pScaled(s, xi);
    const T a = exp(-h);
    if (a == T.infinity)
        return -T.infinity;
    return -(1 + xi) * h - a - log(sigma);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    gevLPDF(-3, 2, 3, -0.5).shouldApprox == -3.85358759620891;
    gevLPDF(-1, 2, 3, +0.5).shouldApprox == -3.01917074698827;
    gevLPDF(-1, 2, 3, 0.0).shouldApprox == -2.81689411712715;
}

// Checking v <= 0 branch
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;
    gevLPDF(-1.0, 0, 1, 1).shouldApprox == -double.infinity;
}

// Nonzero-shape log-densities remain finite after intermediate underflow or overflow.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // The power is below even the extended-precision subnormal range.
        const T expected = T(-21217.038044136922491357270448038231720304588745L);
        assert(approxEqual(gevLPDF(T(1e12), T(0), T(1), T(1) / 1024),
            expected, 8 * T.epsilon, T(0)));

        // v == 2, but v * sigma would overflow for this finite scale.
        const T sigma = T.max * T(0.75);
        const T expectedScaled = -2 * log(T(2)) - T(0.5) - log(sigma);
        assert(approxEqual(gevLPDF(sigma, T(0), sigma, T(1)),
            expectedScaled, 8 * T.epsilon, T(0)));

        foreach (xi; [T(-2), T(-1), T(-0.5), T(0.25), T(1)])
        {
            // Ordinary interior values still agree with the density.
            const T x = T(0.125);
            assert(approxEqual(gevLPDF(x, T(0), T(2), xi),
                log(gevPDF(x, T(0), T(2), xi)), 16 * T.epsilon, 16 * T.epsilon));
        }
        assert(gevLPDF(T.infinity, T(0), T(1), T(1)) == -T.infinity);
        assert(gevLPDF(-T.infinity, T(0), T(1), T(-1)) == -T.infinity);
    }}
}

// Zero shape retains the density scaling of the general distribution.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: exp, log, approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (sigma; [T(0.25), T(1), T(3)])
        {
            const T mu = 2;
            const T z = 1;
            const T x = mu + sigma * z;
            const T standard = gevPDF(z, T(0), T(1), T(0));
            assert(approxEqual(gevPDF(x, mu, sigma, T(0)), standard / sigma,
                32 * T.epsilon, T(0)));
            assert(approxEqual(gevLPDF(x, mu, sigma, T(0)),
                gevLPDF(z, T(0), T(1), T(0)) - log(sigma),
                32 * T.epsilon, 32 * T.epsilon));
            const T expectedLog = -z - exp(-z) - log(sigma);
            assert(approxEqual(gevLPDF(x, mu, sigma, T(0)), expectedLog,
                32 * T.epsilon, 32 * T.epsilon));
            assert(approxEqual(gevPDF(x, mu, sigma, T(0)), exp(expectedLog),
                32 * T.epsilon, T(0)));
        }
    }}
}

// The upper support endpoint has a shape-dependent density limit.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: log, approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T mu = 2;
        const T sigma = 3;
        assert(gevPDF(mu + sigma, mu, sigma, T(-1)) == 1 / sigma);
        assert(gevLPDF(mu + sigma, mu, sigma, T(-1)) == -log(sigma));
        assert(gevPDF(mu + 2 * sigma, mu, sigma, T(-0.5)) == 0);
        assert(gevLPDF(mu + 2 * sigma, mu, sigma, T(-0.5)) == -T.infinity);
        assert(gevPDF(mu + sigma / 2, mu, sigma, T(-2)) == T.infinity);
        assert(gevLPDF(mu + sigma / 2, mu, sigma, T(-2)) == T.infinity);
        assert(gevPDF(mu - sigma, mu, sigma, T(1)) == 0);
        assert(gevLPDF(mu - sigma, mu, sigma, T(1)) == -T.infinity);

        // Finite log-densities survive PDF underflow in the Gumbel upper tail.
        const T x = 1000;
        assert(approxEqual(gevLPDF(x, T(0), T(1), T(0)), -x,
            8 * T.epsilon, T(0)));
        assert(gevPDF(T.infinity, T(0), T(1), T(0)) == 0);
        assert(gevLPDF(T.infinity, T(0), T(1), T(0)) == -T.infinity);
        assert(gevPDF(-T.infinity, T(0), T(1), T(0)) == 0);
        assert(gevLPDF(-T.infinity, T(0), T(1), T(0)) == -T.infinity);

        // A positive shape can also overflow the intermediate power near its lower endpoint.
        const T xi = T(1) / 512;
        const T lowerTail = -512 + T.epsilon * 512;
        assert(gevPDF(lowerTail, T(0), T(1), xi) == 0);
        assert(gevLPDF(lowerTail, T(0), T(1), xi) == -T.infinity);
    }}
}

/++
Evaluates the generalized extreme value natural logarithm of the density with guarded precision.

Params:
    T = Represented $(D Fp) type, inferred from the arguments.
    x = Observation on the support; shape zero also accepts NaN.
    mu = Finite location.
    sigma = Positive finite scale.
    xi = Finite shape. Shape zero gives the Gumbel distribution.

Returns:
    The natural logarithm of the density in type T. The logarithm of the limiting density at either endpoint, including infinite limits.
+/
@safe pure nothrow @nogc
T gevLPDF(T)(const T x, const T mu, const T sigma, const T xi)
    if (is(T == Fp!size, size_t size))
    in (!mu.isSpecial && !xi.isSpecial && !sigma.isSpecial && !sigma.sign && !!sigma.coefficient)
    in (gevSupported(x, mu, sigma, xi))
{
    import mir.stat.distribution.internal.fp_gev: gevDensity;
    return gevDensity!true(x, mu, sigma, xi);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(gevLPDF(T(0), T(0), T(1), T(0)) == T(-1));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    // Independent 380-digit decimal references at shared binary inputs.
    {
        alias T = Fp!64;
        enum expected = T(true, -62, UInt!64(0x8f181ee0e8e95e3bUL));
        assert(gevLPDF(T(-1.5), T(-0.5), T(3), T(-0.25)) == expected);
        assert(approxEqual(gevLPDF(-1.5, -0.5, 3.0, -0.25),
            -2.2358472057709573, 8 * double.epsilon));
    }
    {
        alias T = Fp!128;
        enum expected = T(true, -126, UInt!128.fromHexString("8259b0a6c87e2662c50d35c23d477f7b"));
        assert(gevLPDF(T(-1.5), T(-0.5), T(3), T(0.375)) == expected);
        assert(approxEqual(gevLPDF(-1.5, -0.5, 3.0, 0.375),
            -2.036724245905108, 8 * double.epsilon));
    }
    alias T = Fp!64;
    assert(gevLPDF(T(1), T(0), T(2), T(-2)) == T(double.infinity));
    assert(gevLPDF(T(-1), T(0), T(1), T(1)) == T(-double.infinity));
    assert(gevLPDF(T(1), T(0), T(1), T(-1)) == T(0));
    const least = T(false, long.min, UInt!64(1));
    // At xi=-1 and unit scale log f is exactly the negative residual.
    assert(gevLPDF(T(1), least, T(1), T(-1)) == T(true, long.min, UInt!64(1)));
    auto huge = T(1);
    huge.exponent += 100;
    T negative = huge;
    negative.sign = true;
    assert(gevLPDF(huge, T(0), T(1), T(0)) == negative);
    assert(gevLPDF(negative, T(0), T(1), T(0)) == T(-double.infinity));
    assert(gevLPDF(T(1), T(0), T(1), T(1)) ==
        T(true, -63, UInt!64(0xf17217f7d1cf79acUL)));
    assert(gevLPDF(T(-1000), T(0), T(1), T(0)) ==
        T(true, 1379, UInt!64(0xcf391bcd76b9d6c0UL)));
    assert(gevLPDF(T(3), T(0), T(0.5), T(-0.125)) ==
        T(true, -60, UInt!64(0x902cc3795a7892dcUL)));
}

// Smallest supported coefficient on 32-bit targets.
version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!32;
    auto probability = T(3);
    probability.exponent -= 2;
    assert(gevCDF(T(1), T(0), T(2), T(1)) ==
        T(false, -32, UInt!32(0x836f4de7U)));
    assert(gevCCDF(T(1), T(0), T(2), T(1)) ==
        T(false, -33, UInt!32(0xf9216431U)));
    assert(gevPDF(T(1), T(0), T(2), T(1)) ==
        T(false, -35, UInt!32(0xe9a96e0dU)));
    assert(gevLPDF(T(1), T(0), T(2), T(1)) ==
        T(true, -30, UInt!32(0x8aed7882U)));
    assert(gevInvCDF(probability, T(0), T(2), T(1)) ==
        T(false, -29, UInt!32(0x9e77c240U)));
}

// Forward functions and quantiles retain the zero-shape limit.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (xi; [T.epsilon / 64, -T.epsilon / 64])
        {
            assert(approxEqual(gevCDF(T(1), T(0), T(1), xi),
                T(0.69220062755534635386542199718278976149L), 16 * T.epsilon, T(0)));
            assert(approxEqual(gevPDF(T(1), T(0), T(1), xi),
                gevPDF(T(1), T(0), T(1), T(0)), 16 * T.epsilon, T(0)));
            assert(approxEqual(gevLPDF(T(1), T(0), T(1), xi),
                gevLPDF(T(1), T(0), T(1), T(0)), 16 * T.epsilon, T(0)));
            foreach (p; [T(.25), T(.5), T(.75)])
                assert(approxEqual(gevInvCDF(p, T(0), T(1), xi),
                    gevInvCDF(p, T(0), T(1), T(0)), 16 * T.epsilon, T(0)));
        }
        foreach (xi; [T(-.5), T(0), T(.5)])
        {
            foreach (p; [T(.125), T(.5), T(.875)])
                assert(approxEqual(gevCDF(gevInvCDF(p, T(2), T(3), xi), T(2), T(3), xi),
                    p, 32 * T.epsilon, T(0)));
            assert(gevInvCDF(T(0), T(2), T(3), xi) == (xi > 0 ? T(-4) : -T.infinity));
            assert(gevInvCDF(T(1), T(2), T(3), xi) == (xi < 0 ? T(8) : T.infinity));
        }
        assert(approxEqual(gevInvCDF(T(.5), T(0), T(1), T(1)),
            T(0.44269504088896340735992468100189213743L), 16 * T.epsilon, T(0)));
        assert(approxEqual(gevInvCDF(T(.5), T(0), T(1), T(-1)),
            T(0.30685281944005469058276787854182343192L), 16 * T.epsilon, T(0)));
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
            const T expected = gevPDF(z, T(0), T(1), T(0)) / scale;
            const T actual = gevPDF(x, location, scale, T(0));
            assert(actual > 0);
            assert(fabs(actual - expected) <= 8 * T.min_normal * T.epsilon);
            assert(approxEqual(gevLPDF(x, location, scale, T(0)),
                gevLPDF(z, T(0), T(1), T(0)) - log(scale), 32 * T.epsilon, T(0)));
            assert(approxEqual(gevCDF(x, location, scale, T(0)),
                gevCDF(z, T(0), T(1), T(0)), 32 * T.epsilon, T(0)));
            assert(approxEqual(gevCCDF(x, location, scale, T(0)),
                gevCCDF(z, T(0), T(1), T(0)), 32 * T.epsilon, T(0)));
            foreach (xi; [T(-.25), T(.25)])
            {
                assert(approxEqual(gevCDF(x, location, scale, xi),
                    gevCDF(z, T(0), T(1), xi), 32 * T.epsilon, T(0)));
                assert(approxEqual(gevCCDF(x, location, scale, xi),
                    gevCCDF(z, T(0), T(1), xi), 32 * T.epsilon, T(0)));
                assert(approxEqual(gevLPDF(x, location, scale, xi),
                    gevLPDF(z, T(0), T(1), xi) - log(scale),
                    32 * T.epsilon, T(0)));
            }
        }
    }}
}

// The shape factor and scale can overflow only when multiplied together.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: fabs;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T scale = T.max * T(.75);
        // Shape one, z=2: exp(-1/3)/(9*sigma), from a 100-digit reference.
        const T expected = T(0.07961459006375436115840045521393107416145689553571990634898557856970045302610026434542123210168610513L) / scale;
        const T actual = gevPDF(scale, -scale, scale, T(1));
        assert(actual > 0);
        assert(fabs(actual - expected) <= 4 * T.min_normal * T.epsilon);
        // Negative shape with negative z reaches the same finite denominator factor.
        const T reflected = gevPDF(-scale, scale, scale, T(-1));
        const T reflectedExpected = T(0.0497870683678639429793424156500617766L) / scale;
        assert(reflected > 0);
        assert(fabs(reflected - reflectedExpected) <= 4 * T.min_normal * T.epsilon);
    }}
}
