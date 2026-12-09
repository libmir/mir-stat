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
import mir.stat.distribution.internal.beta_large_shape: betaLargeShapeLPDF, betaLargeShapeTail, useLargeShapeBetaTail;
import mir.stat.distribution.internal.fp_location_scale: position;
import mir.internal.utility: isFloatingPoint;

/// Algorithm for native beta density, tail, and quantile evaluations.
enum BetaAlgo
{
    /// Use the default beta calculation.
    direct,
    /// Use a normal distribution with the beta mean and variance.
    approxNormal,
    /// Wise (1960), equation (4), for finite shapes of at least two.
    wise,
    /// Peizer and Pratt (1968), for finite shapes of at least one.
    peizerPratt,
}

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
Evaluates the beta density with the selected algorithm. For interior
observations, $(D approxNormal) uses the normal distribution with the same
mean and variance. Accuracy is best near the center when both shapes are large.
For $(D wise), both shapes must be at least two. The interior density is the
derivative of Wise's approximate CDF in $(LREF betaCDF).

$(D peizerPratt) differentiates the Peizer-Pratt CDF for shapes of at least one.

The arguments and result share the same native floating-point type.

Params:
    algorithm = $(D direct), $(D approxNormal), $(D wise), or $(D peizerPratt), as a $(D BetaAlgo) or string
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The density as $(D T). At zero and one all algorithms return the
    beta endpoint value, which can differ from the interior approximation's limit.
+/
template betaPDF(BetaAlgo algorithm)
{
    @safe nothrow @nogc
    T betaPDF(T)(T x, T alpha, T beta)
        if (isFloatingPoint!T)
        in (x >= 0 && x <= 1)
        in (alpha > 0 && alpha < T.infinity && beta > 0 && beta < T.infinity)
        in (algorithm != BetaAlgo.wise || (alpha >= 2 && beta >= 2))
        in (algorithm != BetaAlgo.peizerPratt || (alpha >= 1 && beta >= 1))
    {
        static if (algorithm == BetaAlgo.direct)
            return .betaPDF!T(x, alpha, beta);
        else
        {
            import std.math : exp;
            if (x == 0 || x == 1) return .betaPDF!T(x, alpha, beta);
            static if (algorithm == BetaAlgo.wise)
                return cast(T) exp(WiseBeta(alpha, beta).logDensity(x));
            else static if (algorithm == BetaAlgo.peizerPratt)
                return cast(T) exp(peizerPrattAt!true(x, alpha, beta));
            else
            {
                static assert(algorithm == BetaAlgo.approxNormal);
                return cast(T) exp(betaNormalLogDensity(x, alpha, beta));
            }
        }
    }
}

/// ditto
template betaPDF(string algorithm)
{
    alias betaPDF = .betaPDF!(__traits(getMember, BetaAlgo, algorithm));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common : approxEqual;
    // Beta(4, 4) has mean 1/2 and standard deviation 1/6.
    assert(betaPDF!"approxNormal"(0.5, 4.0, 4.0).approxEqual(2.393653682408596));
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

// Older Phobos releases lose accuracy for Beta(1, 2^53 - 1).
// Phobos 2.113.0 includes the fix (https://github.com/dlang/phobos/pull/10909).
// With one unit shape, one tail is a power and the other is its complement.
// Work in real so narrowing occurs only after the requested tail is formed.
private real unitShapeBetaTail(bool upper)(real x, real a, real b)
    @safe pure nothrow @nogc
{
    import std.math : exp, expm1, log, log1p;

    if (x == 0) return upper ? 1 : 0;
    if (x == 1) return upper ? 0 : 1;
    if (a == 1 && b == 1) return upper ? 1 - x : x;
    const logPower = a == 1 ? b * (x <= 0.5L ? log1p(-x) : log(1 - x))
                            : a * (x <= 0.5L ? log(x) : log1p(x - 1));
    return upper == (a == 1) ? exp(logPower) : -expm1(logPower);
}

// Wise (1960), Biometrika 47, 173-175, equation (4).
// Use the original orientation when the shapes are equal.
private struct WiseBeta
{
    bool reflected;
    real p, q, rootQ, scale, correction;

    @safe nothrow @nogc:
    this(real a, real b) pure
    {
        import std.math : sqrt;
        reflected = a < b;
        p = reflected ? b : a;
        q = reflected ? a : b;
        rootQ = sqrt(q);
        correction = (1.0L / 9) / q;
        // N = p + (q-1)/2. Form q/K with N and K scaled by p,
        // where K = N - (q-1)*(q+1/3)/(12*N).
        const ratio = q / p;
        const n = 1 + ((q - 1) / p) / 2;
        scale = ratio / (n - ((q - 1) / p) * ((q + 1.0L / 3) / p) / (12 * n));
    }

    real logCoordinate(real x) const pure
    {
        import std.math : log, log1p;
        return reflected ? -log1p(-x) : -log(x);
    }

    // Compute t*K/q - 1 before converting back to native precision.
    // Separate the leading difference t*p - q from the smaller terms of K.
    private real centeredRatio(real x) const pure
    {
        import mir.stat.distribution.internal.fp_shape_transform : ShapeTransform;
        alias B = ShapeTransform!64;
        alias S = B.S;
        alias W = Fp!(B.work);
        alias Input = Fp!(B.work - 192);
        const one = S.from(W(1)), two = S.from(W(2)), three = S.from(W(3));
        const a = S.from(Input(p)), b = S.from(Input(q));
        const t = reflected ? B.L.complement(Input(x)) : B.L.probability(Input(x));

        auto difference(S lhs, S rhs)
        {
            return B.combine(B.Term(lhs, false, true), B.Term(rhs, true, true));
        }
        // Separate the first two terms of -log(1-x) when subtracting x
        // would consume over half the working bits. In particular p*x
        // may equal q exactly while p*x*x/2 still changes the score.
        const tiny = reflected && x < 0x1p-224L;
        const leading = tiny ? S.from(Input(x)) : t;
        const product = leading.multiply(a);
        auto residual = difference(product, b);
        if (tiny)
            residual = B.combine(residual, B.Term(product.multiply(leading).divide(two), false, true));

        const qm1 = difference(b, one).value;
        const n = a.add(qm1.divide(two));
        const adjustment = difference(one, b.add(one.divide(three)).divide(n.multiply(S.from(W(6))))).value;
        const remainder = t.multiply(qm1).multiply(adjustment).divide(two);
        const centered = B.combine(residual, B.Term(remainder, false, true));
        if (!centered.present) return 0;
        const magnitude = cast(real) centered.value.divide(b).finish!256;
        return centered.negative ? -magnitude : magnitude;
    }

    real score()(real x, real t) const
    {
        import std.math : cbrt, fabs, sqrt;
        const ratio = t / scale;
        const root = ratio == real.infinity ? cbrt(t) / cbrt(scale) : cbrt(ratio);
        // Rationalize the cube-root difference near one.
        // When sqrt(q) exceeds the inverse square root of machine epsilon,
        // native rounding of either coordinate can dominate a central score.
        const centered = rootQ > 1 / sqrt(real.epsilon) && fabs(ratio - 1) < 0.125L;
        const delta = centered ? centeredRatio(x) / (root * root + root + 1) :
            ratio > 0.5L && ratio < 2 ?
            ((t - scale) / scale) / (root * root + root + 1) : root - 1;
        return 3 * rootQ * (delta + correction);
    }

    real logDensity()(real x) const
    {
        import mir.stat.distribution.normal : normalLPDF;
        import std.math : log;
        const t = logCoordinate(x);
        // |dy/dx| = sqrt(q) * exp(t) / (scale^(1/3) * t^(2/3)).
        return normalLPDF(score(x, t)) + log(rootQ) + t - (log(scale) + 2 * log(t)) / 3;
    }
}

// One contribution to the squared scale in Peizer and Pratt's normal score.
// With r = shape / expected, this is 2*(r*log(r)-r+1)/(r-1)^2 / expected.
private real peizerPrattScaleTerm(real shape, real n, real x) @safe pure nothrow @nogc
{
    import std.math : fabs, log;
    const expected = n * x;
    if (shape > 2 * expected)
    {
        const inverse = expected / shape;
        // A subnormal product can lose a large fraction of n*x before
        // taking the log. Both factors still carry their full information.
        const logRatio = expected < real.min_normal ? (log(shape) - log(n)) - log(x) :
            inverse > real.min_normal ? -log(inverse) : log(shape) - log(expected);
        const diff = 1 - inverse;
        return (2 * (logRatio - diff) / (diff * diff)) / shape;
    }
    const r = shape / expected;
    const d = r - 1;
    if (fabs(d) < 0.125L)
    {
        // Taylor series at r=1, including its removable singularity.
        real sum = 1, power = 2;
        for (int k = 1; ; ++k)
        {
            power *= -d;
            const next = sum + power / ((k + 1) * (k + 2));
            if (next == sum) return sum / expected;
            sum = next;
        }
    }
    return 2 * ((r == 0 ? 0 : r * log(r)) - d) / (d * d) / expected;
}

// At fixed shape s the term is 2*(v-log(1+v))/(s*v^2), v=(e-s)/s.
// Differentiate its series with respect to e for |v| <= 1/2.
private real peizerPrattScaleDerivative(real shape, real difference) @safe pure nothrow @nogc
{
    const v = difference / shape;
    real sum = 1.0L / 3, power = 1;
    for (int k = 1; ; ++k)
    {
        power *= -v;
        const next = sum + power * (k + 1) / (k + 3);
        if (next == sum) return (-2 * sum / shape) / shape;
        sum = next;
    }
}

private real peizerPrattAt(bool logDensity = false, bool halfStep = false)(real x, real a, real b) @safe pure nothrow @nogc
{
    import std.math : frexp, ldexp, sqrt;
    import mir.stat.distribution.internal.beta_large_shape : betaScaledDisplacement;
    const y = 1 - x;
    const large = a > b ? a : b;
    real displacement;
    static if (halfStep)
    {
        // x holds the smallest positive real. At x/2 the complement
        // rounds to one; halve the shapes before multiplying by x.
        displacement = (x * (b / 2) + x * (a / 2)) - a;
    }
    else
    {
        int exponent;
        frexp(large, exponent);
        const sa = ldexp(a, -exponent), sb = ldexp(b, -exponent);
        displacement = sa < real.min_normal || sb < real.min_normal ?
            x * b - y * a : -ldexp(betaScaledDisplacement(x, sa, sb), exponent);
    }
    const invTotal = (1 / large) / (a / large + b / large);
    const offset = (y - x) / 3 + 0.02L * (x / b - y / a + (x - 0.5L) * invTotal);
    // Evaluate with half shapes if a+b-1 exceeds the native range.
    const h = a + (b - 1);
    const half = h == real.infinity;
    const n = half ? a / 2 + b / 2 : h;
    const factor = half ? 0.5L : 1.0L;
    const left = peizerPrattScaleTerm((a - 0.5L) * factor, halfStep ? n / 2 : n, x);
    const right = peizerPrattScaleTerm((b - 0.5L) * factor, n, y);
    const correction = 1 / (1 + (factor / 6) / n);
    const scale = sqrt(((left + right) * factor) * correction);
    const score = (displacement + offset) * scale;
    static if (!logDensity)
        return score;
    else
    {
        import std.math : fabs, log;
        import mir.stat.distribution.normal : normalLPDF;
        // Write the score as (u+c)*scale with u=h*x-(a-1/2).
        const u = displacement + (0.5L - x);
        const dc = 1.0L / 3 + 0.02L * (1 / a + 1 / b + invTotal);
        real logSlope;
        if (fabs(u) <= 0.25L)
        {
            // Differentiate the two scale terms directly near u=0.
            const dl = peizerPrattScaleDerivative((a - 0.5L) * factor, u * factor);
            const dr = peizerPrattScaleDerivative((b - 0.5L) * factor, -u * factor);
            const relative = 1 + dc * factor / n
                + ((displacement + offset) * factor / 2) * ((dl - dr) / (left + right));
            logSlope = log(n) - log(factor) + log(scale) + log(relative);
        }
        else
        {
            // u*scale is the signed square root of the scaled binomial
            // deviance. Its derivative is correction/(x*y*scale).
            const c = (x - 0.5L) / 3 + 0.02L * (x / b - y / a + (x - 0.5L) * invTotal);
            const ratio = (n * x) * (y * left) + (n * y) * (x * right);
            const relative = 1 + (c / u) * (1 - ratio) + (dc * factor / n) * ratio;
            logSlope = log(correction * relative) - log(x) - log(y) - log(scale);
        }
        return normalLPDF(score) + logSlope;
    }
}

// Work on the half containing the solution (after reflection if needed).
// Compare normal scores, so small tail probabilities never require 1-p.
private real peizerPrattInverseHalf(real target, real a, real b, real middle)
    @safe pure nothrow @nogc
{
    import std.math : fabs, nextUp;
    import std.numeric : findRoot;
    const smallest = nextUp(0.0L);
    real residual(real x) { return peizerPrattAt(x, a, b) - target; }
    const low = residual(smallest);
    if (low == 0) return smallest;
    if (low > 0)
    {
        // Round between zero and the smallest real at the half-unit
        // score. An exact midpoint rounds to the even endpoint, zero.
        const midpoint = peizerPrattAt!(false, true)(smallest, a, b);
        return target > midpoint ? smallest : 0;
    }
    const bracket = findRoot(&residual, smallest, 0.5L, low, middle - target);
    return fabs(bracket[2]) <= fabs(bracket[3]) ? bracket[0] : bracket[1];
}

// Standardize without forming a*b, a+b, or a rounded mean. For a very
// narrow distribution, rounding the mean first can move a tail by O(1).
private real betaNormalScore(real x, real a, real b) @safe pure nothrow @nogc
{
    import std.math : frexp, ldexp, sqrt;
    import mir.stat.distribution.internal.beta_large_shape : betaScaledDisplacement;
    const small = a < b ? a : b;
    const large = a < b ? b : a;
    if (large < 1)
    {
        const ratio = sqrt(a) / sqrt(b);
        return (x / ratio - (1 - x) * ratio) * sqrt(1 + a + b);
    }
    real displacement;
    if (small < 1)
        displacement = x * b - (1 - x) * a;
    else
    {
        int exponent;
        frexp(large, exponent);
        const scaled = betaScaledDisplacement(x, ldexp(a, -exponent), ldexp(b, -exponent));
        if (scaled == 0) return 0;
        displacement = -ldexp(scaled, exponent);
    }
    return displacement / sqrt(small) * sqrt(1 + small / large + 1 / large);
}

private real betaNormalLogDensity(real x, real a, real b) @safe pure nothrow @nogc
{
    import mir.stat.distribution.normal : normalLPDF;
    import std.math : log, log1p;

    // variance = r / ((1+r)^2 * (1+a+b)), where r = small/large.
    // Keep the log scale finite even if the variance underflows.
    const small = a < b ? a : b;
    const large = a < b ? b : a;
    const r = small / large;
    const logRatio = r >= real.min_normal ? log(r) : log(small) - log(large);
    const logTotal = large < 1 ? log1p(a + b) : log(large) + log1p(r + 1 / large);
    return normalLPDF(betaNormalScore(x, a, b)) + (logTotal - logRatio) / 2 + log1p(r);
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
For finite shapes with one equal to one, the two tails follow directly
from a power of $(D x) or $(D 1 - x).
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

    if ((alpha == 1 || beta == 1) && alpha < T.infinity && beta < T.infinity)
        return cast(T) unitShapeBetaTail!false(x, alpha, beta);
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
Evaluates the lower beta tail with the selected algorithm. The normal
approximation matches the beta mean and variance. It is most useful near
the center when both shapes are large. Skew and small tail probabilities
can give substantial relative errors.

$(D wise) uses equation (4) of $(LINK2 https://doi.org/10.1093/biomet/47.1-2.173, Wise 1960).
Both shapes must be at least two. Wise assessed central probabilities
from 0.05 to 0.95. For large equal shapes it can lose accuracy even at
the median: at $(D x = 0.5) and $(D alpha = beta = 1_000_000), Wise gives
about 0.113 while the beta CDF is 0.5.

$(D peizerPratt) uses the corrected normal score of
$(LINK2 https://doi.org/10.1080/01621459.1968.10480938, Peizer and Pratt 1968)
with the 0.02 correction. Both shapes must be at least one. This tail
approximation is intended for large shapes.

The arguments and result share the same native floating-point type.

Params:
    algorithm = $(D BetaAlgo.direct) for the usual beta calculation or
        $(D BetaAlgo.approxNormal) for the normal approximation. The
        names $(D "direct"), $(D "approxNormal"), $(D "wise"), and $(D "peizerPratt") are also accepted.
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The lower probability $(D P(X <= x)) as $(D T), with exact endpoint
    results of 0 at zero and 1 at one.
+/
template betaCDF(BetaAlgo algorithm)
{
    @safe nothrow @nogc
    T betaCDF(T)(T x, T alpha, T beta)
        if (isFloatingPoint!T)
        in (x >= 0 && x <= 1)
        in (alpha > 0 && alpha < T.infinity && beta > 0 && beta < T.infinity)
        in (algorithm != BetaAlgo.wise || (alpha >= 2 && beta >= 2))
        in (algorithm != BetaAlgo.peizerPratt || (alpha >= 1 && beta >= 1))
    {
        static if (algorithm == BetaAlgo.direct)
            return .betaCDF!T(x, alpha, beta);
        else
        {
            import mir.stat.distribution.normal : normalCDF;
            if (x == 0) return 0;
            if (x == 1) return 1;
            static if (algorithm == BetaAlgo.wise)
            {
                const fit = WiseBeta(alpha, beta);
                const y = fit.score(x, fit.logCoordinate(x));
                return cast(T) normalCDF(fit.reflected ? y : -y);
            }
            else static if (algorithm == BetaAlgo.peizerPratt)
                return cast(T) normalCDF(peizerPrattAt(x, alpha, beta));
            else
            {
                static assert(algorithm == BetaAlgo.approxNormal);
                return cast(T) normalCDF(betaNormalScore(x, alpha, beta));
            }
        }
    }
}

/// ditto
template betaCDF(string algorithm)
{
    alias betaCDF = .betaCDF!(__traits(getMember, BetaAlgo, algorithm));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    assert(betaCDF!"approxNormal"(0.5, 100.0, 100.0) == 0.5);
    assert(betaCDF!(BetaAlgo.direct)(0.25, 2.0, 3.0) == betaCDF(0.25, 2.0, 3.0));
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
described in $(LREF betaCDF), the native calculation evaluates the upper tail
by reflection for inputs above the mean. For finite shapes with one equal
to one, it evaluates the closed-form power or its complement. Other regimes use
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

    if ((alpha == 1 || beta == 1) && alpha < T.infinity && beta < T.infinity)
        return cast(T) unitShapeBetaTail!true(x, alpha, beta);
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

/++
Evaluates the upper beta tail with the selected algorithm. The normal
approximation matches the beta mean and variance. It is most useful near
the center when both shapes are large. Skew and small tail probabilities
can give substantial relative errors.

$(D wise) uses equation (4) of $(LINK2 https://doi.org/10.1093/biomet/47.1-2.173, Wise 1960).
Both shapes must be at least two. Wise assessed central probabilities
from 0.05 to 0.95. For large equal shapes it can lose accuracy even at
the median: at $(D x = 0.5) and $(D alpha = beta = 1_000_000), the Wise
upper tail is about 0.887 while the beta upper tail is 0.5.

$(D peizerPratt) uses the corrected normal score of
$(LINK2 https://doi.org/10.1080/01621459.1968.10480938, Peizer and Pratt 1968)
with the 0.02 correction. Both shapes must be at least one. This tail
approximation is intended for large shapes.

The arguments and result share the same native floating-point type.

Params:
    algorithm = $(D BetaAlgo.direct) for the usual beta calculation or
        $(D BetaAlgo.approxNormal) for the normal approximation. The
        names $(D "direct"), $(D "approxNormal"), $(D "wise"), and $(D "peizerPratt") are also accepted.
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The upper probability $(D P(X > x)) as $(D T), with exact endpoint
    results of 1 at zero and 0 at one.
+/
template betaCCDF(BetaAlgo algorithm)
{
    @safe nothrow @nogc
    T betaCCDF(T)(T x, T alpha, T beta)
        if (isFloatingPoint!T)
        in (x >= 0 && x <= 1)
        in (alpha > 0 && alpha < T.infinity && beta > 0 && beta < T.infinity)
        in (algorithm != BetaAlgo.wise || (alpha >= 2 && beta >= 2))
        in (algorithm != BetaAlgo.peizerPratt || (alpha >= 1 && beta >= 1))
    {
        static if (algorithm == BetaAlgo.direct)
            return .betaCCDF!T(x, alpha, beta);
        else
        {
            import mir.stat.distribution.normal : normalCCDF;
            if (x == 0) return 1;
            if (x == 1) return 0;
            static if (algorithm == BetaAlgo.wise)
            {
                const fit = WiseBeta(alpha, beta);
                const y = fit.score(x, fit.logCoordinate(x));
                return cast(T) normalCCDF(fit.reflected ? y : -y);
            }
            else static if (algorithm == BetaAlgo.peizerPratt)
                return cast(T) normalCCDF(peizerPrattAt(x, alpha, beta));
            else
            {
                static assert(algorithm == BetaAlgo.approxNormal);
                return cast(T) normalCCDF(betaNormalScore(x, alpha, beta));
            }
        }
    }
}

/// ditto
template betaCCDF(string algorithm)
{
    alias betaCCDF = .betaCCDF!(__traits(getMember, BetaAlgo, algorithm));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    assert(betaCCDF!"approxNormal"(0.5, 100.0, 100.0) == 0.5);
    assert(betaCCDF!(BetaAlgo.direct)(0.25, 2.0, 3.0) == betaCCDF(0.25, 2.0, 3.0));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.distribution.normal : normalCDF;
    import std.math : fabs, nextUp, sqrt;
    import std.meta : AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        alias lower = betaCDF!(BetaAlgo.approxNormal);
        alias upper = betaCCDF!"approxNormal";
        static assert(is(typeof(lower(T(0), T(2), T(3))) == T));
        assert(lower(T(0), T(2), T(3)) == 0 && upper(T(0), T(2), T(3)) == 1);
        assert(lower(T(1), T(2), T(3)) == 1 && upper(T(1), T(2), T(3)) == 0);
        assert(lower(T(0.25), T(64), T(192)) == T(0.5));
        // Beta(1/4, 3/4) has mean 1/4 and variance 3/32.
        assert(fabs(lower(T(0.5), T(0.25), T(0.75)) -
            normalCDF(1 / sqrt(1.5L))) <= T.epsilon);
        assert(upper(T(0.75), T(256), T(256)) > 0);
        assert(lower(T(0.75), T(256), T(256)) == 1);
    }}
    assert(betaCDF!"approxNormal"(0.5L, real.max, real.max) == 0.5L);
    assert(betaCCDF!"approxNormal"(nextUp(0.5L), real.max, real.max) == 0);
    assert(betaCDF!"approxNormal"(0.5L, 0.5L, 1.5L) ==
        betaCCDF!"approxNormal"(0.5L, 1.5L, 0.5L));
}

// Table 2 reports the reference CDF and approximation error separately,
// each rounded to four decimal places. Allow their combined rounding.
///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    // The exact upper probability for Beta(120,100) is about 0.05104232.
    assert(fabs(betaCCDF!"peizerPratt"(0.6, 120, 100) - 0.05104232) < 3e-7);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs, nextUp;
    alias lower = betaCDF!(BetaAlgo.peizerPratt);
    alias upper = betaCCDF!"peizerPratt";
    static assert(is(typeof(lower(0.5f, 2, 2)) == float));
    assert(lower(0.0, 1, 4) == 0 && upper(0.0, 1, 4) == 1);
    assert(lower(1.0, 4, 1) == 1 && upper(1.0, 4, 1) == 0);
    // Independent evaluations of the corrected normal score.
    assert(fabs(lower(0.45, 100, 100) - 0.0783878833611795) < 2e-15);
    assert(fabs(lower(0.125, 4, 20) - 0.3225542907500476) < 2e-15);
    assert(lower(0.125, 4, 20) == upper(0.875, 20, 4));
    // The lower probability rounds to one while the upper tail is representable.
    assert(fabs(upper(0.8, 100, 100) / 1.9396538170085764e-21 - 1) < 5e-14);
    assert(lower(0.5L, real.max, real.max) == 0.5L);
    assert(lower(nextUp(0.5L), real.max, real.max) == 1);
    // At the smallest binary64 x, n*x rounds up for b=1.5 and down
    // for b=1.25. The published score gives normal, nonzero tails.
    const least = nextUp(0.0);
    assert(fabs(lower(least, 1, 1.5) / 1.4363153885770915e-279 - 1) < 1e-12);
    assert(fabs(lower(least, 1, 1.25) / 1.4382694297580206e-274 - 1) < 1e-12);
}

version(mir_stat_test)
@safe nothrow @nogc unittest
{
    import std.math : fabs;
    static immutable int[6] p = [2, 5, 5, 12, 12, 12];
    static immutable int[6] q = [2, 2, 4, 2, 6, 10];
    static immutable double[6][4] x = [[0.14, 0.42, 0.29, 0.68, 0.48, 0.37], [0.36, 0.64, 0.47, 0.82, 0.61, 0.49],
              [0.64, 0.82, 0.65, 0.92, 0.73, 0.60], [0.86, 0.94, 0.81, 0.97, 0.83, 0.71]];
    static immutable int[6][4] rounded = [[486, 495, 469, 466, 499, 446], [2919, 2996, 2964, 2914, 2905, 2948],
                    [7091, 7079, 7094, 7238, 7030, 6936], [9452, 9516, 9527, 9415, 9456, 9467]];
    foreach (i, row; x)
        foreach (j, value; row)
        {
            const lower = betaCDF!"wise"(value, p[j], q[j]);
            assert(fabs(lower - rounded[i][j] / 10000.0) <= 0.0001);
            assert(fabs(lower + betaCCDF!(BetaAlgo.wise)(value, p[j], q[j]) - 1) <= double.epsilon);
            if (p[j] != q[j])
                assert(fabs(lower - betaCCDF!"wise"(1 - value, q[j], p[j])) <= 8 * double.epsilon);
        }

    assert(betaCDF!"wise"(0.0, 2, 5) == 0 && betaCCDF!"wise"(1.0, 2, 5) == 0);
    assert(betaCDF!"wise"(1.0, 5, 2) == 1 && betaCCDF!"wise"(0.0, 5, 2) == 1);
    assert(betaCDF!"wise"(0.5f, 2, 2) > 0.5f);
    assert(betaCCDF!"wise"(0.5L, 2, 2) < 0.5L);
}

version(mir_stat_test)
@safe nothrow @nogc unittest
{
    import std.math : fabs;
    // Equation (4) evaluated at the represented dyadic x with 110-digit
    // decimal arithmetic. Rounding the log and scale separately gives 0.5.
    const binary64 = betaCDF!"wise"(0x1.00370a306e5f9p-1, 0x1p106, 0x1p106);
    assert(fabs(binary64 - 0.36080243923215477) < 2e-15);
    // With p*x=q and sqrt(q)*x=1, the two quadratic corrections each
    // contribute 1/2 to the reflected normal score.
    assert(fabs(betaCDF!"wise"(0x1p-260, 0x1p520, 0x1p780) - 0.8413447460685429) < 2e-15);
    static if (real.mant_dig >= 64)
    {
        const x = 0x1.00370a306e5f91fap-1L;
        assert(fabs(betaCDF!"wise"(x, 0x1p128L, 0x1p128L) - 0.7064365759526263L) < 2e-15L);
        assert(fabs(betaCCDF!"wise"(x, 0x1p128L, 0x1p128L) - 0.2935634240473737L) < 2e-15L);
    }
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

    // Below the mean, both grid endpoints use the lower tail. The
    // reference is P(Binomial(65663, 1/550) >= 128).
    assert(fabs(betaCDF(1.0L / 550, 128.0L, 65536.0L)
        - 0.22661317638237484727591938684312957672398726L) < 16 * real.epsilon);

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

// At x=2^-53 the large-shape power and its complement both have
// substantial mass. Reflection is exact for these dyadic inputs.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    enum real x = 0x1p-53L, n = (1UL << 53) - 1;
    assert(betaCDF(-0.0L, 1.0L, n) is 0.0L && betaCCDF(0.0L, n, 1.0L) == 1);
    assert(betaCDF(1.0L, n, 1.0L) == 1 && betaCCDF(1.0L, 1.0L, n) == 0);
    assert(betaCDF(x, 1.0L, 1.0L) == x && betaCCDF(x, 1.0L, 1.0L) == 1 - x);
    // (1-x)^n, rounded from a high-precision evaluation.
    enum real power = 0.36787944117144234201693506390001396295190600L;
    assert(fabs(betaCDF(x, 1.0L, n) - (1 - power)) < 8 * real.epsilon);
    assert(fabs(betaCCDF(x, 1.0L, n) - power) < 8 * real.epsilon);
    assert(fabs(betaCDF(1 - x, n, 1.0L) - power) < 8 * real.epsilon);
    assert(fabs(betaCCDF(1 - x, n, 1.0L) - (1 - power)) < 8 * real.epsilon);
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
        // For alpha=1, Q(x)=(1-x)^beta on both sides of the general
        // small-input fallback threshold.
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
    // Match the forward function used for equality inside betaInverseLowerTail.
    import std.mathspecial : betaIncomplete;
    const real midpointP = betaIncomplete(1000.0L, 1.0L, midpoint);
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
Evaluates the beta quantile with the selected algorithm. For interior
probabilities, $(D approxNormal) takes the quantile of the normal
distribution with the beta mean and variance and clamps it to the unit
interval. Accuracy is best near the center when both shapes are large.

$(D wise) inverts equation (4) used by $(LREF betaCDF) for shapes of at
least two. An interior probability beyond the range of the transformed
normal coordinate maps to the nearest beta endpoint.

$(D peizerPratt) numerically inverts the normal score used by $(LREF betaCDF)
for shapes of at least one.

The arguments and result share the same native floating-point type.

Params:
    algorithm = $(D direct), $(D approxNormal), $(D wise), or $(D peizerPratt), as a $(D BetaAlgo) or string
    p = cumulative probability in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The quantile as $(D T), with zero at probability zero and one at
    probability one. Clamping can also give zero or one at an interior
    probability.
+/
template betaInvCDF(BetaAlgo algorithm)
{
    @safe pure nothrow @nogc
    T betaInvCDF(T)(T p, T alpha, T beta)
        if (isFloatingPoint!T)
        in (p >= 0 && p <= 1)
        in (alpha > 0 && alpha < T.infinity && beta > 0 && beta < T.infinity)
        in (algorithm != BetaAlgo.wise || (alpha >= 2 && beta >= 2))
        in (algorithm != BetaAlgo.peizerPratt || (alpha >= 1 && beta >= 1))
    {
        static if (algorithm == BetaAlgo.direct)
            return .betaInvCDF!T(p, alpha, beta);
        else static if (algorithm == BetaAlgo.peizerPratt)
        {
            import mir.stat.distribution.normal : normalInvCDF;
            if (p == 0 || p == 1) return p;
            const target = normalInvCDF(cast(real) p);
            const middle = peizerPrattAt(0.5L, alpha, beta);
            if (target == middle) return T(0.5);
            if (target < middle)
                return cast(T) peizerPrattInverseHalf(target, alpha, beta, middle);
            return cast(T)(1 - peizerPrattInverseHalf(-target, beta, alpha, -middle));
        }
        else static if (algorithm == BetaAlgo.wise)
        {
            import mir.stat.distribution.normal : normalInvCDF;
            import std.math : exp, expm1;

            if (p == 0) return 0;
            if (p == 1) return 1;
            const fit = WiseBeta(alpha, beta);
            const z = normalInvCDF(cast(real) p);
            const root = 1 + ((fit.reflected ? z : -z) / (3 * fit.rootQ) - fit.correction);
            if (root <= 0) return fit.reflected ? 0 : 1;
            const t = fit.scale * (root * root * root);
            return cast(T)(fit.reflected ? -expm1(-t) : exp(-t));
        }
        else
        {
            static assert(algorithm == BetaAlgo.approxNormal);
            import mir.stat.distribution.normal : normalInvCDF;
            import std.algorithm : clamp;
            import std.math : sqrt;

            if (p == 0) return 0;
            if (p == 1) return 1;

            const real large = alpha > beta ? alpha : beta;
            const real small = alpha > beta ? beta : alpha;
            const ratio = small / large;
            const sum = 1 + ratio;
            // Work in units of the larger shape. The shifted numerator
            // and its complement then share a denominator of 1 + ratio.
            const rootTotal = large < 1 ? sqrt(1 + small + large) :
                sqrt(large) * sqrt(sum + 1 / large);
            const z = normalInvCDF(cast(real) p);
            if (ratio < real.min_normal && large >= 1)
            {
                // The scaled mean and shift can each round to zero while
                // their sum is representable. Combine them in shape units.
                const offset = z * sqrt(small) * (sqrt(large) / rootTotal);
                const near = (alpha < beta ? small + offset : small - offset) / large;
                return cast(T) clamp(alpha < beta ? near : 1 - near, 0.0L, 1.0L);
            }
            const shift = (z * sqrt(small) / sqrt(large)) / rootTotal;
            const lower = alpha / large + shift;
            const upper = beta / large - shift;
            const x = lower <= upper ? lower / sum : 1 - upper / sum;
            return cast(T) clamp(x, 0.0L, 1.0L);
        }
    }
}

/// ditto
template betaInvCDF(string algorithm)
{
    alias betaInvCDF = .betaInvCDF!(__traits(getMember, BetaAlgo, algorithm));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common : approxEqual;
    // Beta(4, 4) has mean 1/2 and standard deviation 1/6.
    assert(betaInvCDF!"approxNormal"(0.975, 4.0, 4.0).approxEqual(0.826660664090009));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs, sqrt;
    import std.meta : AliasSeq;
    alias inverse = betaInvCDF!(BetaAlgo.approxNormal);
    static foreach (T; AliasSeq!(float, double, real))
    {{
        static assert(is(typeof(inverse(T(0.5), T(2), T(3))) == T));
        assert(inverse(T(0), T(4), T(4)) == 0 && inverse(T(1), T(4), T(4)) == 1);
        assert(inverse(T(0.01), T(1), T(1)) == 0 && inverse(T(0.99), T(1), T(1)) == 1);
        assert(inverse(T(0.5), T(64), T(192)) == T(0.25));
        const x = inverse(T(0.25), T(0.25), T(0.75));
        // Standard normal lower quartile, evaluated independently.
        const expected = 0.25L - 0.67448975019608174320L * sqrt(3.0L / 32);
        const tolerance = 8 * (T.epsilon + double.epsilon);
        assert(fabs(x - expected) <= tolerance);
        assert(fabs(inverse(T(0.75), T(0.75), T(0.25)) - (1 - expected)) <= tolerance);
        assert(fabs(betaCDF!"approxNormal"(x, T(0.25), T(0.75)) - 0.25L) <= tolerance);
        assert(betaInvCDF!"direct"(T(0.5), T(2), T(2)) == betaInvCDF(T(0.5), T(2), T(2)));
    }}
    assert(inverse(0.5L, real.max, real.max) == 0.5L);
    // With a=1/4 and b near real.max the variance underflows, but both
    // the mean and the positive displacement remain observable in x*b.
    // Half a subnormal spacing plus a positive shift must round up.
    import std.math : ldexp, nextUp;
    const least = nextUp(0.0L);
    const large = ldexp(1.0L, real.max_exp - 1);
    const small = (large * least) / 2;
    assert(inverse(0.5L + sqrt(small) / 8, small, large) == least);
    const scaled = inverse(0.75L, 0.25L, real.max) * real.max;
    assert(fabs(scaled - (0.25L + 0.67448975019608174320L / 2)) < 8 * double.epsilon);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common : approxEqual;
    // Invert the Table 2 approximation at x = 0.68, p = 12, q = 2.
    assert(betaInvCDF!"wise"(0.04655522274407165, 12, 2).approxEqual(0.68));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs, nextDown;
    alias inverse = betaInvCDF!"peizerPratt";
    alias lower = betaCDF!(BetaAlgo.peizerPratt);
    alias upper = betaCCDF!(BetaAlgo.peizerPratt);
    assert(inverse(0.0, 1, 2) == 0 && inverse(1.0, 2, 1) == 1);
    assert(inverse(0.5f, 4, 4) == 0.5f);
    assert(fabs(inverse(0.3225542907500476, 4, 20) - 0.125) < 1e-15);
    foreach (p; [1e-200, 1e-20, 0.05, 0.5, 0.9, nextDown(1.0)])
    {
        const x = inverse(p, 4, 20);
        assert(x > 0 && x < 1);
        if (p <= 0.5) assert(fabs(lower(x, 4, 20) / p - 1) < 5e-12);
        else assert(fabs(upper(x, 4, 20) / (1 - p) - 1) < 5e-13);
    }
    // For equal unit shapes these probabilities put the quantile below
    // half a binary64 subnormal unit and at about three quarters of it.
    import std.math : nextUp;
    assert(inverse(1e-267, 1, 1) == 0);
    assert(inverse(1.9916718469472825e-267, 1, 1) == nextUp(0.0));
    const tiny = inverse(0.5, 2, 1e250);
    assert(tiny > 0 && fabs(lower(tiny, 2, 1e250) - 0.5) < 2e-14);
    assert(inverse(0.5, 1e250, 2) == 1);
    assert(inverse(0.75L, real.max, real.max) == 0.5L);
}

version(mir_stat_test)
@safe nothrow @nogc unittest
{
    import std.math : fabs;
    alias inverse = betaInvCDF!(BetaAlgo.wise);
    assert(inverse(0.0f, 2, 5) == 0 && inverse(1.0f, 5, 2) == 1);
    assert(inverse(1e-8, 2, 5) == 0 && inverse(1 - 1e-8, 5, 2) == 1);
    foreach (p; [0.05L, 0.25L, 0.5L, 0.75L, 0.95L])
    {
        const x = inverse(p, 12, 2);
        assert(fabs(betaCDF!"wise"(x, 12, 2) - p) < 8 * double.epsilon);
        assert(fabs(inverse(1 - p, 2, 12) - (1 - x)) < 8 * double.epsilon);
    }
    // The reflected quantile survives even when exp(-t) rounds to one.
    const tiny = inverse(0.5, 2, 1e100);
    assert(tiny > 0 && fabs(betaCDF!"wise"(tiny, 2, 1e100) - 0.5) < 8 * double.epsilon);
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
Evaluates the beta log-density with the selected algorithm. For interior
observations, $(D approxNormal) uses the normal distribution with the same
mean and variance. Accuracy is best near the center when both shapes are large.
For $(D wise), both shapes must be at least two. The interior density is the
derivative of Wise's approximate CDF in $(LREF betaCDF).

$(D peizerPratt) differentiates the Peizer-Pratt CDF for shapes of at least one.

The arguments and result share the same native floating-point type.

Params:
    algorithm = $(D direct), $(D approxNormal), $(D wise), or $(D peizerPratt), as a $(D BetaAlgo) or string
    x = observation in the closed unit interval
    alpha = finite positive lower-endpoint shape
    beta = finite positive upper-endpoint shape

Returns:
    The log-density as $(D T). At zero and one all algorithms return the
    beta endpoint value, which can differ from the interior approximation's limit.
+/
template betaLPDF(BetaAlgo algorithm)
{
    @safe nothrow @nogc
    T betaLPDF(T)(T x, T alpha, T beta)
        if (isFloatingPoint!T)
        in (x >= 0 && x <= 1)
        in (alpha > 0 && alpha < T.infinity && beta > 0 && beta < T.infinity)
        in (algorithm != BetaAlgo.wise || (alpha >= 2 && beta >= 2))
        in (algorithm != BetaAlgo.peizerPratt || (alpha >= 1 && beta >= 1))
    {
        static if (algorithm == BetaAlgo.direct)
            return .betaLPDF!T(x, alpha, beta);
        else
        {
            import std.math : log;
            if (x == 0 || x == 1) return log(.betaPDF!T(x, alpha, beta));
            static if (algorithm == BetaAlgo.wise)
                return cast(T) WiseBeta(alpha, beta).logDensity(x);
            else static if (algorithm == BetaAlgo.peizerPratt)
                return cast(T) peizerPrattAt!true(x, alpha, beta);
            else
            {
                static assert(algorithm == BetaAlgo.approxNormal);
                return cast(T) betaNormalLogDensity(x, alpha, beta);
            }
        }
    }
}

/// ditto
template betaLPDF(string algorithm)
{
    alias betaLPDF = .betaLPDF!(__traits(getMember, BetaAlgo, algorithm));
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common : approxEqual;
    // Beta(4, 4) has mean 1/2 and standard deviation 1/6.
    assert(betaLPDF!"approxNormal"(0.5, 4.0, 4.0).approxEqual(0.8728209360233823));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.distribution.normal : normalLPDF;
    import std.math : fabs, log, sqrt;
    import std.meta : AliasSeq;
    alias pdf = betaPDF!(BetaAlgo.approxNormal);
    alias lpdf = betaLPDF!(BetaAlgo.approxNormal);
    static foreach (T; AliasSeq!(float, double, real))
    {{
        static assert(is(typeof(pdf(T(0), T(1), T(1))) == T));
        static assert(is(typeof(lpdf(T(0), T(1), T(1))) == T));
        foreach (shape; [T(0.5), T(1), T(2)])
        {
            const density = betaPDF(T(0), shape, T(4));
            assert(pdf(T(0), shape, T(4)) == density && pdf(T(1), T(4), shape) == density);
            const T logDensity = log(density);
            assert(lpdf(T(0), shape, T(4)) == logDensity && lpdf(T(1), T(4), shape) == logDensity);
        }
        // Beta(1/4, 3/4) has variance 3/32. Check the interior away from the mode.
        const expected = normalLPDF(0.5L, 0.25L, sqrt(3.0L / 32));
        assert(fabs(lpdf(T(0.5), T(0.25), T(0.75)) - expected) <= 4 * T.epsilon);
        assert(betaPDF!"direct"(T(0.5), T(2), T(3)) == betaPDF(T(0.5), T(2), T(3)));
        assert(betaLPDF!"direct"(T(0.5), T(2), T(3)) == betaLPDF(T(0.5), T(2), T(3)));
    }}
    assert(pdf(0.75L, 100000.0L, 100000.0L) == 0);
    const far = lpdf(0.75L, 100000.0L, 100000.0L);
    assert(far > -real.infinity && far < -20000);
    // At x=1/b, a=1/4 and b=real.max, the standardized distance rounds
    // close to 1.5 while the variance is too small to represent.
    const b = real.max;
    const expected = normalLPDF(1.5L) + log(b) + log(2.0L);
    assert(fabs(lpdf(1 / b, 0.25L, b) - expected) <= 4 * real.epsilon * expected);
    const peak = lpdf(0.5L, real.max, real.max);
    assert(peak > 0 && peak < real.infinity);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : exp, fabs, log, nextUp;
    alias pdf = betaPDF!(BetaAlgo.peizerPratt);
    alias lpdf = betaLPDF!"peizerPratt";
    // Differentiate the published score independently at high precision.
    assert(fabs(lpdf(0.125, 4, 20) - 1.699676578218152) < 3e-14);
    assert(fabs(lpdf(0.3, 2, 4) - 0.723838765064276) < 3e-14);
    assert(fabs(lpdf(0.5, 100, 100) - 2.4221186234270746) < 3e-14);
    assert(fabs(lpdf(1e-100, 1, 1) - 38.474799432434374) < 2e-13);
    assert(fabs(pdf(0.875, 20, 4) - exp(1.699676578218152)) < 5e-14);
    assert(pdf(0.0f, 1, 2) == 2 && lpdf(1.0, 2, 2) == -double.infinity);
    // The density underflows when rounded to its binary64 result type.
    const double density = pdf(0.9, 10000, 10000);
    assert(density is 0.0);
    const logDensity = lpdf(0.9, 10000, 10000);
    assert(logDensity > -double.infinity && logDensity < -1000);
    assert(fabs(lpdf(0.5L, real.max, real.max) - log(real.max) / 2) < 1);
    assert(lpdf(nextUp(0.0L), 1.0L, 1.0L) < real.infinity);
}

version(mir_stat_test)
@safe nothrow @nogc unittest
{
    import std.math : fabs;
    alias pdf = betaPDF!"wise";
    alias lpdf = betaLPDF!(BetaAlgo.wise);
    // Differentiate equation (4) at the (12, 2) observation in Table 2.
    assert(fabs(pdf(0.68, 12, 2) - 0.70402537742146) < 2e-14);
    assert(fabs(lpdf(0.32, 2, 12) - (-0.35094087600012447)) < 2e-14);
    const x = 0.68, h = 1e-6;
    const slope = (betaCDF!"wise"(x + h, 12, 2) - betaCDF!"wise"(x - h, 12, 2)) / (2 * h);
    assert(fabs(pdf(x, 12, 2) - slope) < 1e-9);
    assert(pdf(0.0f, 2, 5) == 0 && pdf(1.0f, 2, 5) == 0);
    assert(lpdf(0.0L, 5, 2) == -real.infinity && lpdf(1.0L, 5, 2) == -real.infinity);
    assert(pdf(0.0001, 10000, 10000) == 0);
    // The same equation (4) displacement enters the derivative.
    assert(fabs(lpdf(0x1.00370a306e5f9p-1, 0x1p106, 0x1p106) - 36.81441441508152) < 2e-14);
    const tail = lpdf(0.0001, 10000, 10000);
    assert(tail > -double.infinity && tail < -1000);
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
