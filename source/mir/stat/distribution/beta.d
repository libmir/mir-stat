/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Beta_distribution, Beta Distribution).

An alternate parameterization of this distribution is provided in $(MREF mir,stat,distribution,beta_proportion).

Both shape parameters must be positive. Observations must lie in the closed
interval $(D [0, 1]); the forward functions do not extend outside it. The
shape $(D alpha) controls the density limit at zero, while $(D beta) controls
the limit at one. The inverse CDF accepts both probability endpoints.

The special-value tables assume finite distribution parameters in the stated
domain. Finite expressions are subject to floating-point rounding and range
limits. Contract violations are not prescribed return values: disabling
contracts does not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2022-3 Mir Stat Authors.

+/

module mir.stat.distribution.beta;

import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_location_scale: position;
import mir.internal.utility: isFloatingPoint;

/++
Computes the beta probability density function (PDF).

The direct calculation is retained when its intermediate values remain
finite and normal. Otherwise, a logarithmic fallback avoids losing a
representable density through intermediate overflow or underflow. Its
accuracy follows $(LREF betaLPDF), including the limits for smaller shapes.

Returns a density, which may exceed one; it is not a point probability.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0), $(D alpha < 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 0), $(D alpha == 1)) $(TD $(D beta)))
    $(TR $(TD $(D x == 0), $(D alpha > 1)) $(TD $(D 0)))
    $(TR $(TD $(D x == 1), $(D beta < 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 1), $(D beta == 1)) $(TD $(D alpha)))
    $(TR $(TD $(D x == 1), $(D beta > 1)) $(TD $(D 0)))
    $(TR $(TD Outside $(D [0, 1]) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate PDF
    alpha = positive shape controlling the lower endpoint
    beta = positive shape controlling the upper endpoint

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Beta_distribution, Beta Distribution)
+/
@safe pure nothrow @nogc
T betaPDF(T)(const T x, const T alpha, const T beta)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (x <= 1, "x must be less than or equal to 1")
    in (alpha > 0, "alpha must be greater than zero")
    in (beta > 0, "beta must be greater than zero")
{
    import mir.math.common: pow, exp;
    import std.mathspecial: betaFunc = beta;

    // Evaluate endpoint limits directly, including shape=1 where the
    // density equals the opposite shape even if the beta function underflows.
    if (x == 0)
        return alpha < 1 ? T.infinity : alpha > 1 ? T(0) : beta;
    if (x == 1)
        return beta < 1 ? T.infinity : beta > 1 ? T(0) : alpha;
    const T left = pow(x, alpha - 1);
    const T right = pow(1 - x, beta - 1);
    const T numerator = left * right;
    const denominator = betaFunc(alpha, beta);
    // A normal quotient alone is not enough: a subnormal power or product
    // may already have lost precision before division restores its scale.
    if (left >= T.min_normal && right >= T.min_normal
        && numerator >= T.min_normal && numerator < T.infinity
        && denominator >= T.min_normal && denominator < T.infinity)
        return numerator / denominator;

    // Keep the logarithm and exponential in real until the final conversion;
    // rounding a large-magnitude log density to T can lose relative accuracy.
    return cast(T) exp(betaLPDF(cast(real) x, cast(real) alpha, cast(real) beta));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    assert(0.5.betaPDF(1, 1) == 1);
    assert(0.75.betaPDF(1, 2).approxEqual(0.5));
    assert(0.25.betaPDF(0.5, 4).approxEqual(0.9228516));
}

// Recover densities lost by the direct powers and beta normalization.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: sqrt, log, nextUp;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Independent 380-digit beta-density references.
        assert(approxEqual(betaPDF(T(0.5), T(1000), T(1000)),
            T(35.67802229170864146047613447641492876937L), 128 * T.epsilon));
        assert(approxEqual(betaPDF(T(0.5), T(1e20L), T(1e20L)),
            T(11283791670.95512573894748429162675780971L), 128 * T.epsilon));
        // For double, the direct numerator and denominator are subnormal.
        assert(approxEqual(betaPDF(T(0.5), T(530), T(530)),
            T(25.97111325938743245428429197134466467901L), 128 * T.epsilon));
        // Both direct intermediates underflow even with 80-bit real, but
        // their quotient is representable (zero remains correct for float).
        enum real tail = 6.212155979696773806263160451679998014417e-279L;
        const T tailTolerance = cast(T) (8 * real.epsilon * (1 - log(tail))
            + 4 * T.epsilon);
        assert(approxEqual(betaPDF(T(0.375), T(10000), T(10000)),
            T(tail), tailTolerance, T(0)));
        // Symmetric shapes have peak density asymptotic to 2*sqrt(a/pi).
        const T huge = T.max / 2 + T.max / 4;
        const T peak = cast(T) (2 * sqrt(cast(real) huge)
            / sqrt(3.141592653589793238462643383279502884197L));
        // Exponentiation magnifies log-density rounding. Allow a few ULPs
        // of the real logarithm, plus the final conversion to T.
        const T peakTolerance = cast(T) (8 * real.epsilon
            * (1 + log(cast(real) peak)) + 4 * T.epsilon);
        assert(approxEqual(betaPDF(T(0.5), huge, huge), peak, peakTolerance));
        assert(betaPDF(T(0.25), huge, huge) == 0); // genuine result underflow
        assert(betaPDF(T(0), T(1), T.max) == T.max);
        assert(betaPDF(T(1), T.max, T(1)) == T.max);

        foreach (a; [T(0.5), T(1), T(2), T(1000)])
        foreach (b; [T(0.5), T(1), T(2), T(1000)])
        {
            assert(betaPDF(T(0), a, b) == (a < 1 ? T.infinity : a > 1 ? T(0) : b));
            assert(betaPDF(T(1), a, b) == (b < 1 ? T.infinity : b > 1 ? T(0) : a));
        }
        // With beta=1 and alpha=2 the exact density is 2*x, even when x
        // itself is subnormal. Use an absolute allowance for final rounding.
        const T tiny = nextUp(T(0));
        assert(approxEqual(betaPDF(tiny, T(2), T(1)), 2 * tiny,
            128 * T.epsilon, tiny));
    }}
}

/// Each shape controls one endpoint; a shape of one gives a finite endpoint density.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(betaPDF(0.0, 0.5, 2.0) == double.infinity);
    assert(betaPDF(0.0, 1.0, 2.0) == 2.0);
    assert(betaPDF(0.0, 2.0, 2.0) == 0.0);
    assert(betaPDF(1.0, 2.0, 1.0) == 2.0);
}

/++
Computes the beta density in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The density as $(D T). At zero the density limit is infinity, beta, or zero
    for alpha below, equal to, or above one. At one the shapes exchange roles.
+/
@safe pure nothrow @nogc
T betaPDF(T)(const T x, const T alpha, const T beta)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (x.exponent != long.max && (!x.sign || !x.coefficient) && position(x, T(1)) <= 0)
    in (alpha.exponent != long.max && !alpha.sign && !!alpha.coefficient)
    in (beta.exponent != long.max && !beta.sign && !!beta.coefficient)
{
    import mir.stat.distribution.internal.fp_beta: betaDensity;
    return betaDensity!false(x, alpha, beta);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(betaPDF(T(0.5), T(2), T(1)) == T(1));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    const half = T(0.5);
    assert(betaPDF(T(0), half, T(2)).isInfinity);
    assert(betaPDF(T(1), half, T(2)) == T(0));
    assert(betaPDF(T(0), T(1), T(3)) == T(3));
    assert(betaPDF(T(1), T(4), T(1)) == T(4));
    assert(betaPDF(half, T(1), T(1)) == T(1));
    // For Beta(3/2, 1), f(x) = (3/2)*sqrt(x).
    assert(betaPDF(T(0.25), T(1.5), T(1)) == T(0.75));
    // 3*x^2 lies halfway between adjacent outputs; the upper one is even.
    const x = T(false, -32, UInt!64(3000000009UL));
    const reflected = T(false, -32, UInt!64((1UL << 32) - 3000000009UL));
    const density = T(false, -63, UInt!64(13500000081000000122UL));
    assert(betaPDF(x, T(3), T(1)) == density);
    assert(betaPDF(reflected, T(1), T(3)) == density);
    // (a+b-1) * binom(a+b-2,a-1) * x^(a-1) * (1-x)^(b-1).
    assert(betaPDF(T(0.25), T(4096), T(12288)) == T(false, -57, UInt!64(0xebda25e9febb8b92UL)));
    assert(betaPDF(T(0.25), T(3), T(5)) == T(2.076416015625));
    assert(betaPDF(0.25, 3.0, 5.0) == 2.076416015625);
    const floor = T(false, long.min, UInt!64(1));
    assert(betaPDF(floor, T(2), T(1)) == T(false, long.min, UInt!64(2)));
    assert(betaPDF(floor, T(3), T(1)) == T(0));
    assert(betaPDF(half, T(2), T(false, 1000, UInt!64(1))) == T(0));
}

// 2*(u-log1p(u))/u^2, including its limiting value at zero.
private @safe pure nothrow @nogc real betaDevianceRatio(real u)
{
    import std.math : fabs, log1p, sqrt;
    if (fabs(u) < sqrt(real.epsilon))
        return 1 - (2.0L / 3) * u;
    const remainder = fabs(u) <= 0.5L ? betaLog1pmx(u) : log1p(u) - u;
    return -2 * remainder / (u * u);
}

// Lower beta tail near the mean for two large finite shapes. The caller supplies
// lambda = a - (a+b)*x, evaluated in the precision of the original coordinates.
// Reflection exchanges a and b for a query on the other side of the mean.
//
// Use the signed likelihood coordinate t of DLMF 8.18.9-10 (Temme).
// The coefficient recurrence below follows directly from the beta density.
// See https://dlmf.nist.gov/8.18.ii .
private real betaLargeShapeCDF(real a, real b, real lambda)
    @safe pure nothrow @nogc
{
    import std.math : sqrt, exp, PI;
    import std.mathspecial : erfc;

    assert(useLargeShapeBeta(a, b));
    const small = a < b ? a : b;
    const large = a < b ? b : a;
    const ratio = small / large;
    const minorShare = ratio / (1 + ratio);
    const majorShare = 1 / (1 + ratio);
    const mean = a < b ? minorShare : majorShare;
    const complement = a < b ? majorShare : minorShare;
    const massScale = sqrt(small / (1 + ratio)); // sqrt(ab/(a+b))
    const v = -lambda / massScale;
    assert(v >= -10 && v <= 0);
    if (lambda == 0 && a == b) return 0.5L;

    const t = v * sqrt(complement * betaDevianceRatio(-lambda / a) +
        mean * betaDevianceRatio(lambda / b));
    const gaussian = erfc(-t / sqrt(2.0L)) / 2;
    const density = exp(-t * t / 2) / sqrt(2.0L * PI);

    // In the t coordinate the beta density is proportional to exp(-t^2/2)*h,
    // with h=t/v. Differentiating the defining logarithms gives
    // t*h' = h - h^3 - c*t*h^2 + d*t^2*h. Equate powers of t with h(0)=1.
    const c = (complement - mean) / massScale;
    const d = (1 / large) / (1 + ratio);
    // With the smaller shape >= 2^16 and |v| <= 10, retain through t^18.
    enum degree = 18;
    real[degree + 1] h = 0, square = 0;
    h[0] = square[0] = 1;
    real integral = gaussian, normalization = 1;
    real evenMoment = gaussian, oddMoment = -density, fullEvenMoment = 1;
    real boundary = density;
    foreach (j; 1 .. degree + 1)
    {
        real pairs = 0, triples = 0;
        foreach (i; 1 .. j)
        {
            pairs += h[i] * h[j - i];
            triples += h[i] * square[j - i];
        }
        h[j] = ((j > 1 ? d * h[j - 2] : 0) - c * square[j - 1]
            - pairs - triples) / (j + 2);
        square[j] = 2 * h[j] + pairs;

        // Integrate the Taylor terms against the Gaussian. Integration by
        // parts gives M_j=(j-1)*M_(j-2)-t^(j-1)*density for the lower tail.
        if (j & 1)
        {
            if (j > 1) oddMoment = (j - 1) * oddMoment - boundary;
            integral += h[j] * oddMoment;
        }
        else
        {
            evenMoment = (j - 1) * evenMoment - boundary;
            fullEvenMoment *= j - 1;
            integral += h[j] * evenMoment;
            normalization += h[j] * fullEvenMoment;
        }
        boundary *= t;
    }
    return integral / normalization;
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.algorithm : max;
    import std.math : fabs;

    // Independently integrate the beta density in its linear coordinate using
    // 56-decimal-digit arithmetic. The tolerance grows with distance because
    // rounding the Gaussian argument affects the relative tail probability.
    void check(real a, real b, real lambda, real expected, uint ulps)
    {
        const actual = betaLargeShapeCDF(a, b, lambda);
        assert(fabs(actual / expected - 1) <= max(1e-18L, ulps * real.epsilon));
    }
    assert(betaLargeShapeCDF(real.max, real.max, 0) == 0.5L);
    check(0x1p52L, 0x1p52L, 0x1p25L, 0.239750061093476734207516212971532929L, 8);
    // Mean of a skewed beta and lower tails at almost ten standard deviations.
    check(65536, 983040, 0, 0.500469430553497186597804990092176308L, 8);
    check(65536, 65536, 1810, 7.55699397408840858828517562792874e-24L, 128);
    check(65536, 0x1p52L, 2559, 2.07652327712260390412851471806317e-24L, 128);
    check(0x1p52L, 65536, 2559, 2.80346415680074867598867637648909e-23L, 128);
}

// Lower tail beyond the centered expansion. lambda=a*(1-x)-b*x is
// supplied independently because the distance from the mean can be much
// more precise than the rounded mass coordinate x.
private @safe pure nothrow @nogc
real betaLargeShapeOuterCDF(real x, real a, real b, real lambda)
{
    import std.math : exp, sqrt, PI;
    assert(x >= 0 && x <= 1 && useLargeShapeBeta(a, b) && lambda >= 0);
    const small = a < b ? a : b;
    const large = a < b ? b : a;
    const ratio = small / large;
    const scale = sqrt(small / (1 + ratio));
    const v = lambda / scale;
    assert(v >= 10);

    // Chernoff's bound is exp(-D), where D is the sum of the two positive
    // log-deviance terms. Either relative displacement reaching 3/4 gives
    // D >= 65536*(0.75-log1p(0.75)), beyond the binary128 underflow limit.
    const left = lambda / a, right = lambda / b;
    if (left >= 0.75L || right >= 0.75L) return 0;
    const minor = ratio / (1 + ratio), major = 1 / (1 + ratio);
    const deviance = (v / 2) * v * ((a < b ? major : minor) * betaDevianceRatio(-left)
        + (a < b ? minor : major) * betaDevianceRatio(right));
    const likelihood = exp(-deviance);
    if (likelihood == 0) return 0;

    // Pair the terms of the beta continued fraction (DLMF 8.17.22-23)
    // and multiply denominator j by a+2*j+1. The resulting positive
    // fraction has diagonals lambda+1+2*j*(1+(b-j)*x/(a+2*j-1)).
    // Evaluate backwards so the near cancellation in 1-(a+b)*x/(a+1)
    // never occurs. Keep products of shapes in ratio form.
    // Adjacent convergents bracket the integral. Each backwards step
    // attenuates the relative terminal error by at most about (j+1)/v^2:
    // the denominator is at least lambda, and b*x <= ab/(a+b).
    // At v=10 the products 28!/100^28 and 52!/100^52 are below the
    // respective significand precisions, including the factors (aj+3)/(aj+2).
    enum depth = real.mant_dig <= 64 ? 28 : 52;
    real denominator = lambda + 1;
    foreach_reverse (j; 0 .. depth)
    {
        const aj = a + 2 * j;
        const weight = (b - j) * x;
        const diagonal = lambda + 1 + 2 * j * (1 + weight / (aj - 1));
        const coupling = ((a + j) / aj) * ((a - lambda + j * x) / (aj + 1))
            * ((aj + 3) / (aj + 2)) * (j + 1);
        denominator = diagonal + coupling * (((b - j - 1) * x) / denominator);
    }
    const correction = betaStirlingCorrection((1 / large) / (1 + ratio))
        - betaStirlingCorrection(1 / a) - betaStirlingCorrection(1 / b);
    return likelihood * ((scale / denominator) * (1 + 1 / a) *
        (exp(correction) / sqrt(2.0L * PI)));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs, nextDown, nextUp;

    // The ten-unit boundary is dyadic for these shapes. Compare the two
    // methods on adjacent input probabilities and against the beta integral.
    const a = 0x1p43L;
    const x = 0.5L - 5 * 0x1p-22L;
    real displacement(real y) { return (0.5L - y) * (2 * a); }
    const outer = betaLargeShapeOuterCDF(nextDown(x), a, a, displacement(nextDown(x)));
    const atSwitch = betaLargeShapeCDF(a, a, displacement(x));
    const inner = betaLargeShapeCDF(a, a, displacement(nextUp(x)));
    assert(outer < atSwitch && atSwitch < inner);
    const same = betaLargeShapeOuterCDF(x, a, a, displacement(x));
    assert(fabs(same / atSwitch - 1) < 256 * real.epsilon + 1e-21L);

    // Reference integrals evaluated independently in 56-digit arithmetic.
    void check(real a, real b, real lambda, real expected)
    {
        const x = (a - lambda) / (a + b);
        const result = betaLargeShapeOuterCDF(x, a, b, lambda);
        assert(fabs(result / expected - 1) < 2048 * real.epsilon + 1e-20L);
    }
    check(65536, 65536, 1811, 7.14660492214507260881649617721637e-24L);
    check(983040, 65536, 6941, 1.88270843079123603375071922698556e-162L);
    check(0x1p52L, 0x1p52L, 521984461, 1.91065954475313302574224004724586e-28L);
    // This probability is 13.3632... units of the smallest binary64 subnormal.
    static if (real.mant_dig == 53 && real.min_exp == -1021)
    {
        const subnormalX = (0x1p31L - 1258291) / 0x1p32L;
        assert(betaLargeShapeOuterCDF(subnormalX, 0x1p31L, 0x1p31L, 1258291) ==
            13 * (real.min_normal * real.epsilon));
    }
    // A relative displacement above 1/2 can still have a representable tail
    // on targets with extended exponent range.
    static if (real.min_exp <= -16381)
    {
        const skewedX = (0x1p30L - 35000) / (0x1p30L + 65536);
        const result = betaLargeShapeOuterCDF(skewedX, 0x1p30L, 65536, 35000);
        assert(fabs(result / 1.699040904240259467115181016737e-3024L - 1)
            < 32768 * real.epsilon + 1e-18L);
    }
    assert(betaLargeShapeOuterCDF(0.125L, 65536, 65536, 49152) == 0);
}

private enum betaLargeShapeMinimum = 65_536;

private bool useLargeShapeBeta(T)(T a, T b)
    @safe pure nothrow @nogc
{
    return a >= betaLargeShapeMinimum && b >= betaLargeShapeMinimum &&
        a <= T.max && b <= T.max;
}

// The mixed-shape prefactor uses Stirling's correction. Its first omitted
// term at 128 is below binary128 precision as well.
private enum betaMixedShapeMinimum(T) = T.mant_dig <= 64 ? 16 : 128;

private bool useLargeShapeBetaTail(T)(T a, T b)
    @safe pure nothrow @nogc
{
    return (a >= betaLargeShapeMinimum || b >= betaLargeShapeMinimum) &&
        a >= betaMixedShapeMinimum!T && b >= betaMixedShapeMinimum!T &&
        a <= T.max && b <= T.max;
}

private @safe pure nothrow @nogc
real betaMixedShapeCDF(real x, real a, real b, real lambda, real scale)
{
    import std.math : exp, fabs, log, log1p, sqrt, PI;

    const left = lambda / a, right = lambda / b;
    // Near the lower endpoint 1-left can round to zero. Form x/mean
    // directly there. Near the mean retain both quadratic remainders.
    const logLeft = left > 0.5L ? log(x + (b * x) / a) + left : betaLog1pmx(-left);
    const logRight = right > 0.5L ? log1p(right) - right : betaLog1pmx(right);
    const small = a < b ? a : b, large = a < b ? b : a;
    const correction = betaStirlingCorrection((1 / large) / (1 + small / large))
        - betaStirlingCorrection(1 / a) - betaStirlingCorrection(1 / b);
    const likelihood = exp(a * logLeft + b * logRight + correction);
    if (likelihood == 0) return 0;

    // Evaluate the paired fraction used by betaLargeShapeOuterCDF forwards
    // with Lentz's recurrence. Scaling each diagonal by lambda+1 gives
    // an initial denominator of one. Near the mean the depth varies.
    const norm = lambda + 1;
    real denominator = 1, c = 1, d = 0;
    foreach (j; 1 .. 4097)
    {
        const prev = a + 2 * (j - 1);
        const weight = (b - j) * x;
        const diagonal = 1 + (2.0L * j / norm) * (1 + weight / (prev + 1));
        const coupling = ((a + (j - 1)) / prev) *
            ((a * x + b * x + (j - 1) * x) / (prev + 1)) * ((prev + 3) / (prev + 2)) * j;
        const term = (coupling / norm) * (weight / norm);
        d = 1 / (diagonal + term * d);
        c = diagonal + term / c;
        const step = c * d;
        denominator *= step;
        if (term == 0 || fabs(step - 1) <= 2 * real.epsilon)
            return likelihood * (scale / norm / denominator) * ((1 + 1 / a) / sqrt(2.0L * PI));
    }
    // Signal exhaustion so the public entry point can use its general path.
    return real.nan;
}

// Evaluate the tail on the same side of the mean as x. Take its complement
// only when the caller requested the other side.
private real betaLargeShapeTailAt(bool upper)(real x, real a, real b)
    @safe pure nothrow @nogc
{
    import std.math : frexp, ldexp, sqrt;
    if (x == 0) return upper ? 1 : 0;
    if (x == 1) return upper ? 0 : 1;

    const large = a > b ? a : b;
    const small = a > b ? b : a;
    int exponent;
    frexp(large, exponent);
    const scaled = betaScaledDisplacement(x, ldexp(a, -exponent), ldexp(b, -exponent));
    // LDC 1.43 can turn an exact zero into a nonzero value in ldexp (ldc-developers/ldc#5302).
    const displacement = scaled == 0 ? 0.0L : ldexp(scaled, exponent);
    const reflect = displacement < 0;
    if (reflect)
    {
        x = 1 - x;
        const originalA = a;
        a = b;
        b = originalA;
    }
    const lambda = reflect ? -displacement : displacement;
    const scale = sqrt(small / (1 + small / large));
    const tail = small < betaLargeShapeMinimum ? betaMixedShapeCDF(x, a, b, lambda, scale)
        : lambda / scale <= 10 ? betaLargeShapeCDF(a, b, lambda)
        : betaLargeShapeOuterCDF(x, a, b, lambda);
    return upper == reflect ? tail : 1 - tail;
}

// Round the complement once to the requested result type. At a midpoint
// created by the wider subtraction, recover its residual before narrowing.
private T betaTailComplement(T)(real tail)
    @safe pure nothrow @nogc
{
    const wide = 1 - tail;
    const rounded = cast(T) wide;
    static if (T.mant_dig < real.mant_dig)
    {
        import std.math : nextDown, nextUp;
        if (tail < 0.5L && wide != rounded && 1 - wide != tail)
        {
            const other = wide > rounded ? nextUp(rounded) : nextDown(rounded);
            if (wide - rounded == other - wide)
                return ((1 - wide > tail) == (other > rounded)) ? other : rounded;
        }
    }
    return rounded;
}

// Mixed-shape continued-fraction updates can accumulate several ulps of
// rounding error on nearby inputs. Interpolate between shared dyadic
// endpoints so those updates do not determine the order within a cell.
private real betaLargeShapeTail(bool upper, T)(real x, real a, real b)
    @safe pure nothrow @nogc
{
    import std.math : floor, frexp, ldexp;
    if ((a >= betaLargeShapeMinimum && b >= betaLargeShapeMinimum) || x == 0 || x == 1)
        return betaLargeShapeTailAt!upper(x, a, b);
    if (x > 0.5L)
        return betaLargeShapeTail!(!upper, T)(1 - x, b, a);

    int exponent;
    const significand = frexp(x, exponent);
    // A cell spans 256 ulps of the smaller endpoint coordinate. Reflection
    // keeps that spacing relative to the distance from the nearest endpoint.
    // Inputs with eight spare significand bits already lie on the grid.
    enum bits = real.mant_dig - 8;
    const position = ldexp(significand, bits);
    const index = floor(position);
    const fraction = position - index;
    const xLo = fraction == 0 ? x : ldexp(index, exponent - bits);
    // Use the same tail throughout the cell. Near one its complement
    // retains the information lost by rounding the two large endpoints.
    const useUpper = b * xLo > a * (1 - xLo);
    real tail = useUpper ? betaLargeShapeTailAt!true(xLo, a, b)
                         : betaLargeShapeTailAt!false(xLo, a, b);
    if (fraction != 0)
    {
        const xHi = ldexp(index + 1, exponent - bits);
        const hi = useUpper ? betaLargeShapeTailAt!true(xHi, a, b)
                            : betaLargeShapeTailAt!false(xHi, a, b);
        tail += fraction * (hi - tail);
    }
    return upper == useUpper ? tail : betaTailComplement!T(tail);
}

/++
Computes the beta cumulative distribution function (CDF).

Returns the lower-tail probability $(D P(X <= x)). For finite shapes both at
least 65,536, a centered expansion evaluates probabilities near the mean and
a continued fraction evaluates the outer tail. Both use a compensated distance
from the mean. When only one shape reaches 65,536, an adaptive continued
fraction handles smaller shapes down to 16 (128 for binary128 results).
Between nearby dyadic inputs, linear interpolation limits the effect of
continued-fraction rounding on differences between adjacent probabilities.
Other inputs and unconverged fractions use Phobos, whose accuracy can
deteriorate for very unequal shapes.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 0)))
    $(TR $(TD $(D x == 1)) $(TD $(D 1)))
    $(TR $(TD Outside $(D [0, 1]) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate CDF
    alpha = positive shape controlling the lower endpoint
    beta = positive shape controlling the upper endpoint

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Beta_distribution, Beta Distribution)
+/
@safe pure nothrow @nogc
T betaCDF(T)(const T x, const T alpha, const T beta)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (x <= 1, "x must be less than or equal to 1")
    in (alpha > 0, "alpha must be greater than zero")
    in (beta > 0, "beta must be greater than zero")
{
    import std.mathspecial: betaIncomplete;

    if (useLargeShapeBetaTail(alpha, beta))
    {
        const tail = betaLargeShapeTail!(false, T)(x, alpha, beta);
        if (tail >= 0 && tail <= 1) return cast(T) tail;
    }
    return betaIncomplete(alpha, beta, x);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    assert(0.5.betaCDF(1, 1).approxEqual(0.5));
    assert(0.75.betaCDF(1, 2).approxEqual(0.9375));
    assert(0.25.betaCDF(0.5, 4).approxEqual(0.8588867));
}

/++
Computes the guarded lower beta tail in extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    $(D P(X <= x)) as $(D T), including zero at zero and one at one.
    An unresolved continued fraction or interval series returns NaN after at most 4096 iterations per expansion.
+/
@safe pure nothrow @nogc
T betaCDF(T)(const T x, const T alpha, const T beta)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (x.exponent != long.max && (!x.sign || !x.coefficient) && position(x, T(1)) <= 0)
    in (alpha.exponent != long.max && !alpha.sign && !!alpha.coefficient)
    in (beta.exponent != long.max && !beta.sign && !!beta.coefficient)
{
    import mir.stat.distribution.internal.fp_beta: betaTail;
    return betaTail!false(x, alpha, beta);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(betaCDF(T(0.5), T(2), T(3)) == T(0.6875));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    // The binomial sum for shapes (2,3) at 1/2 is dyadic.
    assert(approxEqual(betaCDF(0.5, 2.0, 3.0), 0.6875));
    assert(betaCDF(T(0), T(3), T(7)) == T(0));
    assert(betaCDF(T(1), T(3), T(7)) == T(1));
    const x = T(false, -1000, UInt!64(1));
    assert(position(betaCDF(x, T(2), T(1)), T(false, -2000, UInt!64(1))) == 0);
}

/++
Computes the beta complementary cumulative distribution function (CCDF).

For small $(D x), forming $(D 1 - x) can discard significant digits. Simply
subtracting the CDF from one is also inaccurate when the remaining upper tail
is tiny. For $(D x < 1.0 / 16), $(D alpha <= 1), and $(D beta <= 128), a
fallback can instead add the probability between $(D x) and an interior
point to the upper tail starting at that point. In the large-shape regimes
described in $(LREF betaCDF), the native calculation evaluates the upper tail by reflection for inputs above the mean. Other regimes use
Phobos's complementary incomplete-beta function, whose accuracy depends on
the installed Phobos version. Versions without that function use the reflected
calculation with the subtraction performed in $(D real).

Returns the upper-tail probability $(D P(X > x)). Use this function directly
when the upper tail is small, rather than subtracting the CDF from one.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0)) $(TD $(D 1)))
    $(TR $(TD $(D x == 1)) $(TD $(D 0)))
    $(TR $(TD Outside $(D [0, 1]) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate CCDF
    alpha = positive shape controlling the lower endpoint
    beta = positive shape controlling the upper endpoint

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Beta_distribution, Beta Distribution)
+/
@safe pure nothrow @nogc
T betaCCDF(T)(const T x, const T alpha, const T beta)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (x <= 1, "x must be less than or equal to 1")
    in (alpha > 0, "alpha must be greater than zero")
    in (beta > 0, "beta must be greater than zero")
{
    static import std.mathspecial;

    if (useLargeShapeBetaTail(alpha, beta))
    {
        const tail = betaLargeShapeTail!(true, T)(x, alpha, beta);
        if (tail >= 0 && tail <= 1) return cast(T) tail;
    }
    if (x < T(0.0625) && alpha <= 1 && beta <= 128)
        return cast(T) betaSmallInputCCDF(x, alpha, beta);
    static if (__traits(hasMember, std.mathspecial, "betaIncompleteCompl"))
        return std.mathspecial.betaIncompleteCompl(alpha, beta, x);
    else
        // Older Phobos has no complement API. Promote before subtracting so
        // float inputs retain their displacement from one.
        return std.mathspecial.betaIncomplete(beta, alpha, 1 - cast(real) x);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    assert(0.5.betaCCDF(1, 1).approxEqual(0.5));
    assert(0.75.betaCCDF(1, 2).approxEqual(0.0625));
    assert(0.25.betaCCDF(0.5, 4).approxEqual(0.1411133));
}

// Public large-shape CDF and CCDF regressions. The numerical references
// integrate the beta density at the represented input coordinates.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs, nextDown, nextUp;

    const a = 0x1p52;
    const center = 0.5 - 0x1p-28;
    const expected = 0.239750061093476734207516212971532929;
    assert(fabs(betaCDF(center, a, a) - expected) < 2 * double.epsilon);
    assert(fabs(betaCCDF(1 - center, a, a) - expected) < 2 * double.epsilon);
    // The displacement at the nearest binary64 value to 1/3 is nonzero.
    assert(fabs(betaCDF(1.0 / 3, a, 2 * a) - 0.49999999898878544589107) < 2 * double.epsilon);

    // A small right-tail probability survives even when the lower CDF rounds to one.
    const outer = 0x1.fffffc76e73ffp-2;
    const upper = 1 - outer;
    const lowerTail = betaCDF(outer, a, a);
    assert(fabs(lowerTail / 7.61985241002206360926217624875e-24 - 1) < 256 * double.epsilon);
    assert(betaCDF(upper, a, a) == 1);
    // Rounding 1-outer changes its exact displacement on binary64.
    assert(fabs(betaCCDF(upper, a, a) / 7.61985322077974829268971786450e-24 - 1)
        < 256 * double.epsilon);
    const inner = nextUp(outer);
    assert(lowerTail < betaCDF(inner, a, a));
    assert(betaCCDF(nextDown(upper), a, a) > betaCCDF(upper, a, a));

    // 1-x rounds to one on binary64. Both tails still resolve the skewed mean.
    const x = 0x1p-64, b = 0x1p80;
    assert(fabs(betaCCDF(x, 65536.0, b) - 0.499480543861693956765) < 4 * double.epsilon);
    assert(betaCDF(x, 65536.0, b) + betaCCDF(x, 65536.0, b) == 1);
    // At and just above the smaller-shape cutoff, keep the displacement
    // for the represented shapes, including exact zero for the first pair.
    const threshold = 65536.0;
    assert(fabs(betaCDF(0.0625, threshold, 983040.0) - 0.5004694305534971866) < 4 * double.epsilon);
    assert(fabs(betaCDF(0.0625, nextUp(threshold), 983040.0) - 0.5004694305534752294) < 4 * double.epsilon);
    assert(fabs(betaCDF(0.0625f, 65536f, 983040f) - 0.50046943f) <= float.epsilon);
    assert(betaCDF(0.5L, real.max, real.max) == 0.5L);
    assert(betaCCDF(0.5L, real.max, real.max) == 0.5L);
    assert(betaCDF(0f, float.max, float.max) == 0 && betaCCDF(0f, float.max, float.max) == 1);
    assert(betaCDF(1f, float.max, float.max) == 1 && betaCCDF(1f, float.max, float.max) == 0);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs, nextDown;
    const threshold = 65536.0;
    // The last representable smaller shape below the centered expansion.
    const below = nextDown(threshold);
    const mean = below / (below + 0x1p52);
    assert(fabs(betaCDF(mean, below, 0x1p52) - 0.500519456138294699) < 12 * double.epsilon);
    assert(fabs(betaCCDF(mean, below, 0x1p52) - 0.499480543861705301) < 12 * double.epsilon);
    static assert(useLargeShapeBetaTail(16f, 65536f));
    static assert(useLargeShapeBetaTail(65536.0, 16.0));
    static assert(useLargeShapeBetaTail(16.0L, 65536.0L) == (real.mant_dig <= 64));
    static assert(useLargeShapeBetaTail(128.0L, 65536.0L));
    assert(!useLargeShapeBetaTail(nextDown(16.0), threshold));
    assert(!useLargeShapeBetaTail(below, below));

    // Integer shapes give an independent finite binomial sum for the tail.
    assert(fabs(betaCDF(0x1p-12, 16.0, threshold) - 0.533630567222694112)
        < 4 * double.epsilon);
    const upper = 7.97836670235764718e-37;
    assert(fabs(betaCCDF(0x1p-9, 16.0, threshold) / upper - 1) < 128 * double.epsilon);
    assert(fabs(betaCDF(1 - 0x1p-9, threshold, 16.0) / upper - 1) < 128 * double.epsilon);

    // A finite binomial sum gives distinct, ordered tails at adjacent inputs.
    // Subtracting these CDFs gives the mass used by Harrell-Davis quantiles.
    const x0 = 0x1.ff007fc01fef8p-10, x1 = 0x1.ff007fc01fef9p-10;
    const lo0 = betaCDF(x0, 128.0, threshold), lo1 = betaCDF(x1, 128.0, threshold);
    const hi0 = betaCCDF(x0, 128.0, threshold), hi1 = betaCCDF(x1, 128.0, threshold);
    assert(lo0 < lo1 && hi0 > hi1);
    assert(fabs(lo0 - 0.511720076976447088) < 4 * double.epsilon);
    assert(fabs(hi1 - 0.488279923023552410) < 4 * double.epsilon);

    // The binomial upper tail lies just above half the spacing below one.
    const nearOne = 0x1.295d807581580p-10;
    assert(betaCDF(nearOne, 16.0, threshold) == nextDown(1.0));
    assert(betaCCDF(nearOne, 16.0, threshold) > 0x1p-54);

    // The power of two is a grid endpoint at every native real precision.
    // Its immediate neighbors exercise interpolation in the two adjoining cells.
    import std.math : nextUp;
    const x = 0x1p-9L;
    const left = nextDown(x), right = nextUp(x);
    const lower = betaCDF(x, 128.0L, 65536.0L);
    const upperAtX = betaCCDF(x, 128.0L, 65536.0L);
    assert(betaCDF(left, 128.0L, 65536.0L) < lower && lower < betaCDF(right, 128.0L, 65536.0L));
    assert(betaCCDF(left, 128.0L, 65536.0L) > upperAtX && upperAtX > betaCCDF(right, 128.0L, 65536.0L));
    assert(fabs(betaCDF(x, 128.0L, 65536.0L)
        - 0.5205291000064540333546022771317536690103321L) < 16 * real.epsilon);
    assert(fabs(betaCCDF(x, 128.0L, 65536.0L)
        - 0.4794708999935459666453977228682463309896679L) < 16 * real.epsilon);
}

/++
Computes the guarded strict upper beta tail in extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    $(D P(X > x)) as $(D T), including one at zero and zero at one.
    An unresolved continued fraction or interval series returns NaN after at most 4096 iterations per expansion.
+/
@safe pure nothrow @nogc
T betaCCDF(T)(const T x, const T alpha, const T beta)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (x.exponent != long.max && (!x.sign || !x.coefficient) && position(x, T(1)) <= 0)
    in (alpha.exponent != long.max && !alpha.sign && !!alpha.coefficient)
    in (beta.exponent != long.max && !beta.sign && !!beta.coefficient)
{
    import mir.stat.distribution.internal.fp_beta: betaTail;
    return betaTail!true(x, alpha, beta);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(betaCCDF(T(0.5), T(2), T(3)) == T(0.3125));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.math.common: approxEqual;
    alias T = Fp!64;
    // The binomial sum for shapes (2,3) at 1/2 is dyadic.
    assert(approxEqual(betaCCDF(0.5, 2.0, 3.0), 0.3125));
    assert(betaCCDF(T(0), T(3), T(7)) == T(1));
    assert(betaCCDF(T(1), T(3), T(7)) == T(0));
    const x = T(false, -1000, UInt!64(1));
    assert(betaCCDF(x, T(2), T(1)) == T(1));
}

// Compute the area to the right of x as two pieces:
//
//     x -------- c ---------------- 1
//       interval      upper tail
//
// Q(x) = integral(x..c, density) + Q(c). Neither piece is obtained by
// subtracting a probability close to one. This helper is deliberately bounded
// to alpha <= 1 and beta <= 128; it is not a replacement incomplete-beta API.
// A compile-time limit lets tests exercise exhaustion without invalid inputs.
private @safe pure nothrow @nogc
real betaSmallInputCCDF(int seriesLimit = 10_000)(real x, real a, real b)
{
    import std.math: exp, expm1, log, fabs;
    import std.mathspecial: betaIncomplete, gamma;

    if (x == 0)
        return 1;

    // Choose a power-of-two anchor so 1-c is exact. Requiring b*c <= 1
    // also keeps the interval's binomial-series coefficients manageable.
    // In this parameter range c is at least 1/128.
    real c = 0.5L;
    while (b * c > 1)
        c *= 0.5L;
    if (x >= c)
        return betaIncomplete(b, a, 1 - x);

    // With subnormal b the distribution's endpoint mass dominates. This
    // ratio also handles both shapes being subnormal without overflowing B.
    // For these small x, the omitted correction is below real precision.
    if (b < real.min_normal)
        return a / (a + b);

    // 1/B(a,b) = a * b/(a+b) * Gamma(1+a+b)/Gamma(1+a)/Gamma(1+b).
    // Shifted gamma arguments avoid Gamma(a) overflow for tiny a. The shape
    // bounds keep these gamma values representable even in double precision.
    const real gammaRatio = gamma(1 + a + b) / gamma(1 + b) / gamma(1 + a);
    const real logRatio = log(x) - log(c);

    // Expand (1-t)^(b-1) and integrate each term from x to c. Factor a out
    // of the entire result: intermediate series terms then stay representable
    // even when the final probability is subnormal.
    // The first term is (1-(x/c)^a)/a. expm1 preserves it when a is tiny;
    // its limit -log(x/c) avoids division of an already rounded subnormal.
    real sum = fabs(a * logRatio) < real.epsilon
        ? -logRatio : -expm1(a * logRatio) / a;
    real ratioPower = exp(a * logRatio);
    const real ratio = x / c;
    real coefficient = 1;
    foreach (n; 1 .. seriesLimit)
    {
        coefficient *= (n - b) * c / n;
        ratioPower *= ratio;
        const real term = coefficient / (a + n) * (1 - ratioPower);
        sum += term;
        if (fabs(term) > real.epsilon * fabs(sum))
            continue;

        real anchorPerA;
        if (a <= real.epsilon && b <= real.epsilon)
        {
            // Here c=1/2. The limiting tail is a/(a+b); the first-order
            // correction at one half vanishes. Avoid a fragile Phobos call.
            anchorPerA = 1 / (a + b);
        }
        else if (a < real.min_normal)
        {
            // Evaluate the anchor with a normal surrogate, then restore the
            // endpoint-mass ratio. Changing this tiny shape has negligible
            // higher-order effect, but avoids overflow inside Phobos.
            const real normalA = 16 * real.min_normal;
            anchorPerA = betaIncomplete(b, normalA, 1 - c) / normalA
                * ((normalA + b) / (a + b));
        }
        else
            anchorPerA = betaIncomplete(b, a, 1 - c) / a;

        const real result = a * (anchorPerA
            + exp(a * log(c)) * gammaRatio * (b / (a + b)) * sum);
        // The two pieces may round slightly outside the probability bounds.
        return result > 1 ? 1 : result < 0 ? 0 : result;
    }
    // Do not silently return an unconverged probability.
    return real.nan;
}

// Exhaustion must report failure rather than return a partial probability.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: isNaN, fabs;

    // For alpha=1, beta=2 the series needs its second (zero) term to
    // establish convergence. Stop after the first, nonzero term instead.
    assert(isNaN(betaSmallInputCCDF!2(0.03125L, 1.0L, 2.0L)));
    const real expected = (1 - 0.03125L) * (1 - 0.03125L);
    assert(fabs(betaSmallInputCCDF(0.03125L, 1.0L, 2.0L) - expected)
        < 32 * real.epsilon);
}

// Recover small-input upper tails without rounding away tiny probabilities.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: exp, expm1, log, log1p, nextUp, nextDown;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // For beta=1, Q(x) = 1-x^alpha, evaluated independently with expm1.
        foreach (a; [T(0.01), T.epsilon * T.epsilon])
        foreach (x; [T(1e-20L), nextDown(T(0.0625)), T(0.0625),
            nextUp(T(0.0625)), T(0.25), nextDown(T(1))])
        {
            const T expected = -expm1(a * log(x));
            const T value = betaCCDF(x, a, T(1));
            assert(value >= 0 && value <= 1);
            assert(approxEqual(value, expected, 512 * T.epsilon, T(0)));
        }
        // The result itself may be subnormal; allow its final rounding step.
        const T tiny = nextUp(T(0));
        const T expected = -expm1(tiny * log(T(1e-20L)));
        assert(approxEqual(betaCCDF(T(1e-20L), tiny, T(1)), expected,
            512 * T.epsilon, 2 * tiny));
        assert(approxEqual(betaCCDF(T(1e-20L), tiny, tiny), T(0.5),
            512 * T.epsilon, T(0)));
        assert(betaCCDF(T(0), T(0.01), T(3)) == 1);
        assert(betaCCDF(T(1), T(0.01), T(3)) == 0);

        // Independent 380-digit incomplete-beta references; decimal input
        // rounding in T is included in the error allowance.
        assert(approxEqual(betaCCDF(T(1e-20L), T(0.03), T(7.25)),
            T(0.7295273104045321893412536502921225024L),
            1024 * T.epsilon, T(0)));
        assert(approxEqual(betaCCDF(T(0.001), T(0.1), T(128)),
            T(0.1540456317238734585412937362254863490L),
            1024 * T.epsilon, T(0)));
        // For alpha=1, Q(x)=(1-x)^beta. Check the anchor and shape-bound
        // transitions, including the unchanged path outside the fallback.
        foreach (b; [nextDown(T(128)), T(128), nextUp(T(128))])
        foreach (x; [nextDown(T(0.0078125)), T(0.0078125), nextUp(T(0.0078125))])
            // Evaluate the identity in real: older Phobos float/double
            // log1p implementations are inaccurate near this boundary.
            assert(approxEqual(betaCCDF(x, T(1), b),
                cast(T) exp(cast(real) b * log1p(-cast(real) x)),
                1024 * T.epsilon, T(0)));
    }}
}

/++
Computes the beta inverse cumulative distribution function (InvCDF).

For lower-half probabilities whose quantiles are near one, a bounded search
keeps the original probability intact instead of subtracting it from one.
Its accuracy remains limited by the underlying incomplete beta calculation.

Returns the quantile at cumulative probability $(D p).

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D 1)))
    $(TR $(TD $(D p < 0) or $(D p > 1) or NaN) $(TD Contract violation))
)

Params:
    p = value to evaluate InvCDF
    alpha = positive shape controlling the lower endpoint
    beta = positive shape controlling the upper endpoint

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Beta_distribution, Beta Distribution)
+/
@safe pure nothrow @nogc
T betaInvCDF(T)(const T p, const T alpha, const T beta)
    if (isFloatingPoint!T)
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
    in (alpha > 0, "alpha must be greater than zero")
    in (beta > 0, "beta must be greater than zero")
{
    import std.mathspecial: betaIncompleteInverse, betaIncomplete;

    // Phobos can lose a small p by switching to 1-p when its lower search
    // bound exceeds .95: https://github.com/dlang/phobos/issues/11103.
    // For alpha <= beta the median is <= .5, so this cannot affect p <= .5.
    if (p > 0 && p <= 0.5 && alpha > beta
        && betaIncomplete(alpha, beta, 0.95L) < p)
        return cast(T) betaInverseLowerTail(p, alpha, beta);

    return betaIncompleteInverse(alpha, beta, p);
}

// The caller has established F(.95) < p <= .5. Maintain a bracket around
// the quantile and compare against p throughout; never form its complement.
// The default compile-time budget is unchanged when testing early exhaustion.
private real betaInverseLowerTail(int iterationLimit = 3 * real.mant_dig + 4)
    (real p, real a, real b)
    @safe pure nothrow @nogc
{
    import std.mathspecial: betaIncomplete, logGamma;
    import std.math: log, log1p, exp, fabs, isFinite, nextUp, nextDown;

    real lower = 0.95L, upper = 1;
    real x = lower + (upper - lower) / 2;
    real previous = upper - lower;
    const normalizer = logGamma(a + b) - logGamma(a) - logGamma(b);
    // After a bounded number of Newton attempts, use only bisection.
    // This also handles an unusable derivative without changing the target.
    foreach (iteration; 0 .. iterationLimit)
    {
        const y = betaIncomplete(a, b, x);
        if (y < p)
            lower = x;
        else
            upper = x;
        if (y == p)
            return x;

        real next = lower + (upper - lower) / 2;
        if (iteration < 2 * real.mant_dig)
        {
            const density = exp((a - 1) * log(x) + (b - 1) * log1p(-x)
                + normalizer);
            if (density > 0 && isFinite(density))
            {
                const step = (y - p) / density;
                // A tiny estimated step is insufficient if the derivative
                // is inaccurate. Check that a neighboring value brackets p.
                if (fabs(step) <= real.epsilon * x)
                {
                    const neighbor = y < p ? nextUp(x) : nextDown(x);
                    const neighborY = betaIncomplete(a, b, neighbor);
                    if (y < p ? neighborY >= p : neighborY <= p)
                        return x;
                }
                const proposed = x - step;
                // Reject overshoots and steps that do not shrink promptly.
                if (proposed > lower && proposed < upper
                    && fabs(step) < previous / 2)
                    next = proposed;
            }
        }
        previous = fabs(next - x);
        if (next == lower || next == upper)
            return next;
        x = next;
    }
    return lower + (upper - lower) / 2;
}

// An exhausted search returns the midpoint of its updated bracket.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: fabs, pow;

    // F(.975)=.975^1000 is below .5, so one iteration raises the lower
    // bound to the initial midpoint while the upper bound remains one.
    const real first = 0.95L + (1 - 0.95L) / 2;
    const real expected = first + (1 - first) / 2;
    assert(betaInverseLowerTail!1(0.5L, 1000.0L, 1.0L) == expected);
    // The normal budget still resolves the quantile, not this coarse estimate.
    assert(fabs(betaInverseLowerTail(0.5L, 1000.0L, 1.0L)
        - pow(0.5L, 1.0L / 1000)) < 32 * real.epsilon);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    assert(0.5.betaInvCDF(1, 1).approxEqual(0.5));
    assert(0.9375.betaInvCDF(1, 2).approxEqual(0.75));
    assert(0.8588867.betaInvCDF(0.5, 4).approxEqual(0.25));
}

// Preserve small lower-tail probabilities near one (Phobos #11103).
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: pow, fabs;
    import std.meta: AliasSeq;

    // A representable quantile can already give exactly the requested CDF.
    // Exercise that early return at the initial midpoint of the search, using
    // real throughout so conversion of p does not change the target value.
    const real midpoint = 0.95L + (1 - 0.95L) / 2;
    const real midpointP = betaCDF(midpoint, 1000.0L, 1.0L);
    assert(midpointP > 0 && midpointP < 0.5L);
    assert(betaInvCDF(midpointP, 1000.0L, 1.0L) == midpoint);
    // Independently check the shape-one identity, rather than relying only
    // on agreement between the forward and inverse special functions.
    assert(fabs(pow(midpointP, 1.0L / 1000) - midpoint) < 32 * real.epsilon);

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Allow final T rounding and the error of the underlying real CDF.
        const tolerance = 4 * T.epsilon + 32 * real.epsilon;
        foreach (p; [T(1e-30L), T(1e-20L), T(1e-10L), T(0.1L), T(0.5L)])
        {
            const expected = pow(cast(real) p, 1.0L / 1000);
            assert(fabs(betaInvCDF(p, T(1000), T(1)) - expected) < tolerance);
        }
        // Independent 120-decimal-digit mpmath inverse references; these
        // exercise non-unit shapes as well as the exact power identity.
        assert(fabs(betaInvCDF(T(1e-20L), T(1000), T(0.5L))
            - 0.95734473886760864595377827077806545919L) < tolerance);
        assert(fabs(betaInvCDF(T(1e-20L), T(1000), T(2))
            - 0.95126906395568540596314010302548721432L) < tolerance);
        assert(fabs(betaInvCDF(T(1e-30L), T(10000), T(2))
            - 0.99268854321259998873544195239523927870L) < tolerance);

        // Cross the .95 search boundary using the exact F(x)=x^1000 case.
        T previous = 0;
        foreach (x; [0.9499L, 0.95L, 0.9501L])
        {
            const p = cast(T) pow(x, 1000.0L);
            const actual = betaInvCDF(p, T(1000), T(1));
            assert(actual >= previous);
            assert(fabs(actual - pow(cast(real) p, 1.0L / 1000)) < tolerance);
            previous = actual;
        }
        assert(betaInvCDF(T(0), T(1000), T(2)) == 0);
        assert(betaInvCDF(T(1), T(1000), T(2)) == 1);
        assert(fabs(betaInvCDF(T(0.75L), T(2), T(1))
            - pow(0.75L, 0.5L)) < tolerance);
        // Do not force a quantile below one when its true value rounds to one.
        static if (real.mant_dig < 100)
            assert(betaInvCDF(T(0.5L), T(1), T(0.01L)) == 1);
    }}
}

/++
Computes the beta quantile using guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    p = cumulative probability in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The quantile as $(D T), with zero and one at the probability endpoints.
    For general shapes, unresolved tail evaluations or midpoint comparisons return NaN.
    Rounding of the guarded calculation is not certified.
+/
@safe pure nothrow @nogc
T betaInvCDF(T)(const T p, const T alpha, const T beta)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (p.exponent != long.max && (!p.sign || !p.coefficient) && position(p, T(1)) <= 0)
    in (alpha.exponent != long.max && !alpha.sign && !!alpha.coefficient)
    in (beta.exponent != long.max && !beta.sign && !!beta.coefficient)
{
    import mir.stat.distribution.internal.fp_beta: betaQuantile;
    return betaQuantile(p, alpha, beta);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(betaInvCDF(T(0.25), T(2), T(1)) == T(0.5));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias U = UInt!64;
    assert(betaInvCDF(T(0), T(2), T(3)) == T(0));
    assert(betaInvCDF(T(1), T(2), T(3)) == T(1));
    assert(betaInvCDF(T(0.25), T(1), T(1)) == T(0.25));
    assert(betaInvCDF(T(0.5), T(20), T(20)) == T(0.5));
    assert(betaInvCDF(T(0.75), T(1), T(2)) == T(0.5));
    assert(betaInvCDF(T(0.25), T(0.5), T(1)) == T(0.0625));
    // F(1/4) = (1/4)^(3/2) = 1/8.
    assert(betaInvCDF(T(0.125), T(1.5), T(1)) == T(0.25));
    // The exact square is a midpoint with an even lower neighbor.
    const p = T(false, -33, U(4294967301UL));
    assert(betaInvCDF(p, T(0.5), T(1)) == T(false, -65, U(9223372058329612300UL)));
    // At the exponent floor, 1-sqrt(1-p) lies just above p/2.
    const floor = T(false, long.min, U(1));
    assert(betaInvCDF(floor, T(1), T(2)) == floor);
    assert(betaInvCDF(T(0.5), floor, T(1)) == T(0));
    // Bound the median with the exact polynomial 6*x^2-8*x^3+3*x^4
    // evaluated at adjacent rounding midpoints.
    assert(betaInvCDF(T(0.5), T(2), T(3)) == T(false, -65, U(0xc57e157496a4a5adUL)));
}

version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias U = UInt!64;
    const T[3] p = [T(false, -65, U.max), T(false, -64, U(0x8000000000000001UL)), T(false, -64, U.max)];
    const T[3] q = [T(false, -65, U(0xc57e157496a4a5acUL)), T(false, -65, U(0xc57e157496a4a5aeUL)),
        T(false, -64, U(0xfffffbfffffc0000UL))];
    foreach (i, probability; p) assert(betaInvCDF(probability, T(2), T(3)) == q[i]);
    assert(betaInvCDF(T(false, -1000, U(1)), T(2), T(3)) ==
        T(false, -565, U(0xd105eb806161efe0UL)));
    alias V = Fp!128;
    enum expected = UInt!128.fromHexString("c57e157496a4a5ac90922039230dfde2");
    assert(betaInvCDF(V(0.5), V(2), V(3)) == V(false, -129, expected));
    // For shapes (3/2,2), the median solves (5-3*x)^2*x^3 = 1.
    assert(betaInvCDF(T(0.5), T(1.5), T(2)) == T(false, -65, U(0xd3c6fb9760305d96UL)));
}

/++
Computes the beta log probability density function (LPDF).

When both shapes are at least 16, a centered calculation avoids subtracting
large, nearly equal logarithms near the peak. When only one shape is large,
the beta normalization is evaluated without subtracting large gamma logarithms.
Two small normal shapes retain the direct normalization and its accuracy limits;
subnormal shapes use the gamma recurrence to keep that normalization finite.

Returns the natural logarithm of the density.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D x == 0), $(D alpha < 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 0), $(D alpha == 1)) $(TD $(D log(beta))))
    $(TR $(TD $(D x == 0), $(D alpha > 1)) $(TD $(D -T.infinity)))
    $(TR $(TD $(D x == 1), $(D beta < 1)) $(TD $(D T.infinity)))
    $(TR $(TD $(D x == 1), $(D beta == 1)) $(TD $(D log(alpha))))
    $(TR $(TD $(D x == 1), $(D beta > 1)) $(TD $(D -T.infinity)))
    $(TR $(TD Outside $(D [0, 1]) or NaN) $(TD Contract violation))
)

Params:
    x = value to evaluate LPDF
    alpha = positive shape controlling the lower endpoint
    beta = positive shape controlling the upper endpoint

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Beta_distribution, Beta Distribution)
+/
@safe pure nothrow @nogc
T betaLPDF(T)(const T x, const T alpha, const T beta)
    if (isFloatingPoint!T)
    in (x >= 0, "x must be greater than or equal to 0")
    in (x <= 1, "x must be less than or equal to 1")
    in (alpha > 0, "alpha must be greater than zero")
    in (beta > 0, "beta must be greater than zero")
{
    import mir.math.internal.log_beta: logBeta;
    import mir.math.internal.xlogy: xlogy, xlog1py;

    if (alpha >= 16 && beta >= 16 && alpha < T.infinity && beta < T.infinity)
        return cast(T) betaLargeShapeLPDF(x, alpha, beta);
    return xlogy(alpha - 1, x) + xlog1py(beta - 1, -x) - logBeta(alpha, beta);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, log;

    assert(0.5.betaLPDF(1, 1).approxEqual(log(betaPDF(0.5, 1, 1))));
    assert(0.75.betaLPDF(1, 2).approxEqual(log(betaPDF(0.75, 1, 2))));
    assert(0.25.betaLPDF(0.5, 4).approxEqual(log(betaPDF(0.25, 0.5, 4))));
}

// A unit shape exposes normalization loss directly, including near an endpoint.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: log, log1p, nextDown;
    import mir.math.common: approxEqual;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        foreach (a; [T(16), T(1e10), T(1e16), T.max / 4])
        {
            assert(approxEqual(betaLPDF(T(1), a, T(1)), log(a),
                64 * T.epsilon, T(0)));
            assert(approxEqual(betaLPDF(T(0), T(1), a), log(a),
                64 * T.epsilon, T(0)));
            const T x = nextDown(T(1));
            // B(a,1)=1/a, so log density is log(a)+(a-1)*log(x).
            const T expected = log(a) + (a - 1) * log1p(x - 1);
            assert(approxEqual(betaLPDF(x, a, T(1)), expected,
                64 * T.epsilon, T(0)));
        }
    }}
}

/++
Computes the natural logarithm of the beta density in guarded extended precision.

Params:
    T = supported $(D Fp) type with at most 512 significand bits
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The log density as $(D T). At zero the density limit is infinity, beta, or zero
    for alpha below, equal to, or above one. At one the shapes exchange roles.
    A general log density unresolved near zero returns NaN.
+/
@safe pure nothrow @nogc
T betaLPDF(T)(const T x, const T alpha, const T beta)
    if (is(T == Fp!size, size_t size) && size <= 512)
    in (x.exponent != long.max && (!x.sign || !x.coefficient) && position(x, T(1)) <= 0)
    in (alpha.exponent != long.max && !alpha.sign && !!alpha.coefficient)
    in (beta.exponent != long.max && !beta.sign && !!beta.coefficient)
{
    import mir.stat.distribution.internal.fp_beta: betaDensity;
    return betaDensity!true(x, alpha, beta);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    assert(betaLPDF(T(0.5), T(2), T(1)) == T(0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    auto endpoint = betaLPDF(T(1), T(2), T(3));
    assert(endpoint.isInfinity && endpoint.sign);
    endpoint = betaLPDF(T(0), T(0.5), T(3));
    assert(endpoint.isInfinity && !endpoint.sign);
    assert(betaLPDF(T(0), T(1), T(1)) == T(0));
    const tiny = T(false, -1200, UInt!64(1));
    assert(betaLPDF(tiny, tiny, T(1)) == T(true, -1254, UInt!64(0xcff1b41669df2295UL)));
    // For b=2 the extra log(1+a)+log(1-x) nearly cancels as well.
    assert(betaLPDF(tiny, tiny, T(2)).isNaN);
    assert(betaPDF(tiny, tiny, T(2)) == T(1));
    // The predecessor of 1/2 gives log(1-2^-64) for Beta(2,1).
    assert(betaLPDF(T(false, -65, UInt!64.max), T(2), T(1)) ==
        T(true, -127, UInt!64(0x8000000000000000UL)));
    alias V = Fp!128;
    enum expected = UInt!128.fromHexString("98a4507ad6bae4a2382c9a96ef96ec29");
    assert(betaLPDF(V(0.25), V(4096), V(12288)) == V(false, -125, expected));
}

// Stirling's log-gamma correction, with r=1/z and z>=16. The first omitted
// term is smaller than 2e-23 at z=16, below double/80-bit real precision.
private @safe pure nothrow @nogc
real betaStirlingCorrection(real r)
{
    const r2 = r * r;
    return r * (1.0L / 12 + r2 * (-1.0L / 360 + r2 * (1.0L / 1260
        + r2 * (-1.0L / 1680 + r2 * (1.0L / 1188 + r2 * (-691.0L / 360360
        + r2 * (1.0L / 156 + r2 * (-3617.0L / 122400
        + r2 * (43867.0L / 244188)))))))));
}

// Recover rounding discarded by a*b. Splitting each operand into two parts
// also works on DMD, whose std.math.fma need not provide a fused operation.
// Callers scale the operands into [0,1], so splitting cannot overflow.
private @safe pure nothrow @nogc
real betaProductError(real a, real b, real product)
{
    enum real splitter = (1UL << ((real.mant_dig + 1) / 2)) + 1.0L;
    const ca = splitter * a;
    const ah = ca - (ca - a);
    const al = a - ah;
    const cb = splitter * b;
    const bh = cb - (cb - b);
    const bl = b - bh;
    return ((ah * bh - product) + ah * bl + al * bh) + al * bl;
}

// Return scaledA*(1-x) - scaledB*x in the caller's power-of-two scale.
// x and the scaled shapes are in [0,1]. For x >= 1/2, 1-x is exact.
// Keep the low parts of the products and of 1-x when the leading terms cancel.
private @safe pure nothrow @nogc
real betaScaledDisplacement(real x, real scaledA, real scaledB)
{
    const q = 1 - x;
    const aq = scaledA * q;
    const bx = scaledB * x;
    return (aq - bx) + (betaProductError(scaledA, q, aq)
        - betaProductError(scaledB, x, bx) + scaledA * ((1 - q) - x));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    // The two rounded products coincide; the exact first product is smaller.
    const e = real.epsilon;
    assert(betaScaledDisplacement(0.25L, 0.25L + e / 4, 0.75L + e) == -e / 16);
    // At this x, 1-x rounds to one and its residual determines the sign.
    const x = e / 8;
    assert(betaScaledDisplacement(x, x, 1) == -x * x);
}

// log(1+z)-z for |z|<=1/2, without subtracting its nearly equal linear term.
// With t=z/(2+z), log(1+z)=2*(t+t^3/3+t^5/5+...), and 2*t-z=-z*t.
// Here |t|<=1/3, so the series converges rapidly even at the boundary.
private @safe pure nothrow @nogc
real betaLog1pmx(real z)
{
    const t = z / (2 + z);
    const t2 = t * t;
    real power = t * t2;
    real sum = 0;
    foreach (n; 0 .. 100)
    {
        const term = power / (3 + 2 * n);
        const next = sum + term;
        if (next == sum)
            break;
        sum = next;
        power *= t2;
    }
    return -z * t + 2 * sum;
}

// For large shapes, the usual formula subtracts huge log-gamma terms to
// recover a comparatively small log-density. Center the calculation at
// p=a/(a+b) instead: a*log(x/p)+b*log((1-x)/(1-p)), plus normalization.
// Near p, the two linear terms cancel mathematically. Remove them before
// evaluation rather than asking floating-point subtraction to cancel them.
private @safe pure nothrow @nogc
real betaLargeShapeLPDF(real x, real a, real b)
{
    import std.math: log, log1p, fabs, frexp, ldexp;

    if (x == 0 || x == 1)
        return -real.infinity;
    // Reflection keeps x<=1/2; its complement can then be compensated below.
    if (x > 0.5L)
    {
        x = 1 - x;
        const tmp = a;
        a = b;
        b = tmp;
    }
    const small = a < b ? a : b;
    const large = a < b ? b : a;
    const ratio = small / large;
    const logRatioSum = log1p(ratio);

    // d=a*(1-x)-b*x measures the displacement from p without rounding p
    // first. That matters when a very narrow peak lies between adjacent
    // floating-point values. Power-of-two scaling avoids overflow, and the
    // product residuals preserve the displacement when the products agree.
    int exponent;
    frexp(large, exponent);
    const scaledA = ldexp(a, -exponent);
    const scaledB = ldexp(b, -exponent);
    const d = betaScaledDisplacement(x, scaledA, scaledB);
    const za = -d / scaledA;
    const zb = d / scaledB;
    real centered;
    if (fabs(za) <= 0.5L && fabs(zb) <= 0.5L)
        centered = a * betaLog1pmx(za) + b * betaLog1pmx(zb);
    else
    {
        // Away from the peak, ordinary logarithms avoid rounding 1+z to
        // zero in an extreme tail. Cancellation is no longer severe here.
        const logSmallRatio = log(small) - log(large) - logRatioSum;
        const logP = a < b ? logSmallRatio : -logRatioSum;
        const logQ = a < b ? -logRatioSum : logSmallRatio;
        // Combine before restoring the scale: an individual negative term
        // can overflow even when the combined log-density is representable.
        centered = large * ((a / large) * (log(x) - logP)
            + (b / large) * (log1p(-x) - logQ));
    }
    // Stirling normalization, rearranged so a+b is never formed. In
    // particular, a*b/(a+b) = small/(1+small/large), without a*b overflow.
    return centered - log(x) - log1p(-x)
        + 0.5L * (log(small) - logRatioSum)
        - 0.9189385332046727417803297364056176398614L // log(sqrt(2*pi))
        - betaStirlingCorrection(1 / a) - betaStirlingCorrection(1 / b)
        + betaStirlingCorrection((1 / large) / (1 + ratio));
}

// Large-shape log densities must retain the small result after normalization.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: log, log1p, nextUp, nextDown, isFinite;
    import mir.math.common: approxEqual;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Independent 380-digit mpmath references, including a skewed peak.
        assert(approxEqual(betaLPDF(T(0.5), T(1000), T(1000)),
            T(3.574534877131522080143340146965737860325L), 64 * T.epsilon));
        assert(approxEqual(betaLPDF(T(0.5), T(1e20L), T(1e20L)),
            T(23.14663316757570206252418299262528928826L), 64 * T.epsilon));
        const T shape = T(1e20L);
        // Powers of two preserve the exact 1:3 ratio in every tested type.
        const T skewShape = T(0x1p64L);
        assert(approxEqual(betaLPDF(T(0.25), skewShape, 3 * skewShape),
            T(22.79190664205935824212027792802960787739L), 64 * T.epsilon));
        assert(approxEqual(betaLPDF(T(0.01), T(1000), T(1e6L)),
            T(-6740.101350546231158367374280582065411379L), 64 * T.epsilon));

        // At the symmetric peak, log density approaches log(2*sqrt(a/pi)).
        // This remains finite even when a+a overflows the result type.
        const T huge = T.max / 2 + T.max / 4;
        const real peak = log(2.0L) + (log(cast(real) huge)
            - log(3.141592653589793238462643383279502884197L)) / 2;
        assert(approxEqual(betaLPDF(T(0.5), huge, huge), cast(T) peak,
            64 * T.epsilon));
        assert(betaLPDF(T(0), huge, huge) == -T.infinity);
        assert(betaLPDF(T(1), huge, huge) == -T.infinity);
        // A far-tail term may overflow before combining with the other term.
        const T far = betaLPDF(T(0.75), huge, huge);
        assert(isFinite(far));
        const real tailPerShape = log(0.75L);
        assert(approxEqual(far / huge, cast(T) tailPerShape, 64 * T.epsilon));

        // Check either side of the centered-series and large-shape switches.
        foreach (a; [nextDown(T(16)), T(16), nextUp(T(16))])
        foreach (x; [nextDown(T(0.25)), T(0.25), nextUp(T(0.25))])
        {
            const real center = betaLPDF(0.5L, cast(real) a, cast(real) a);
            const real delta = cast(real) x - 0.5L;
            const T expected = cast(T) (center
                + (cast(real) a - 1) * log1p(-4 * delta * delta));
            assert(approxEqual(betaLPDF(x, a, a), expected, 1024 * T.epsilon));
        }
        // Adjacent values near a narrow peak exercise compensated products.
        foreach (x; [nextDown(T(0.5)), nextUp(T(0.5))])
        {
            const real delta = cast(real) x - 0.5L;
            const real expected = betaLPDF(0.5L, cast(real) shape, cast(real) shape)
                + (cast(real) shape - 1) * log1p(-4 * delta * delta);
            assert(approxEqual(betaLPDF(x, shape, shape), cast(T) expected,
                64 * T.epsilon));
        }
        // The peak at 1/3 is not representable. These independent references
        // use the exact stored input, not the mathematical value 1/3.
        static if (T.mant_dig == 24)
            enum T offPeak = -844424921743325.2414846717984407322334L;
        else static if (T.mant_dig == 53)
            enum T offPeak = 35.03683565001478463916689363816247455347L;
        else static if (T.mant_dig == 64)
            enum T offPeak = 35.03976533681629268049036671728932642385L;
        static if (T.mant_dig == 24 || T.mant_dig == 53 || T.mant_dig == 64)
            assert(approxEqual(betaLPDF(T(1) / 3, T(0x1p100L), T(0x1p101L)),
                offPeak, 64 * T.epsilon));
    }}
}

// Keep the original float input when delegating outside the bounded fallback.
// Forming 1-x in float rounds both inputs to one. References were computed
// independently with high-precision incomplete-beta arithmetic.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    assert(approxEqual(betaCCDF(0x1p-30f, 0.5f, 129f),
        0.999609267860570611262336622325055137f, 4 * float.epsilon, 0.0f));
    assert(approxEqual(betaCCDF(0x1p-30f, 0.125f, 1000.5f),
        0.812841910175758869528918774417910939f, 4 * float.epsilon, 0.0f));
}
