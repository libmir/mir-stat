/++
Native large-shape beta probabilities and log density.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2022-2026 Mir Stat Authors.
+/
module mir.stat.distribution.internal.beta_large_shape;

// 2*(u-log1p(u))/u^2, including its limiting value at zero.
private @safe pure nothrow @nogc real betaDevianceRatio(real u)
{
    import std.math : fabs, log1p, sqrt;
    if (fabs(u) < sqrt(real.epsilon))
        return 1 - (2.0L / 3) * u;
    const remainder = fabs(u) <= 0.5L ? betaLog1pmx(u) : log1p(u) - u;
    return -2 * remainder / (u * u);
}

// The central expansion depends on the ordered shapes, not the boundary.
// Reflection can exchange a and b during a sequence of tail evaluations.
package(mir.stat) struct BetaShapeSeries
{
    version (mir_stat_test) size_t preparations;

private:
    // With the smaller shape >= 2^16 and |v| <= 10, retain through t^18.
    enum degree = 18;
    real[degree + 1] h;
    real normalization;
    real alpha = 0, beta = 0;

    void prepare(real a, real b, real c, real d) @safe pure nothrow @nogc
    {
        if (alpha == a && beta == b) return;
        version (mir_stat_test) ++preparations;
        alpha = a;
        beta = b;

        // In the t coordinate the beta density is proportional to exp(-t^2/2)*h,
        // with h=t/v. Differentiating the defining logarithms gives
        // t*h' = h - h^3 - c*t*h^2 + d*t^2*h. Equate powers of t with h(0)=1.
        real[degree + 1] square = 0;
        h[0] = square[0] = 1;
        normalization = 1;
        real fullEvenMoment = 1;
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
            if (!(j & 1))
            {
                fullEvenMoment *= j - 1;
                normalization += h[j] * fullEvenMoment;
            }
        }
    }
}

private real betaLargeShapeCDF(real a, real b, real lambda)
    @safe pure nothrow @nogc
{
    BetaShapeSeries series;
    return betaLargeShapeCDF(a, b, lambda, series);
}

// Lower beta tail near the mean for two large finite shapes. The caller supplies
// lambda = a - (a+b)*x, evaluated in the precision of the original coordinates.
// Reflection exchanges a and b for a query on the other side of the mean.
//
// Use the signed likelihood coordinate t of DLMF 8.18.9-10 (Temme).
// BetaShapeSeries computes the coefficients from the beta density.
// See https://dlmf.nist.gov/8.18.ii .
private real betaLargeShapeCDF(real a, real b, real lambda, ref BetaShapeSeries series)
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

    series.prepare(a, b, (complement - mean) / massScale, (1 / large) / (1 + ratio));
    real integral = gaussian, evenMoment = gaussian, oddMoment = -density;
    real boundary = density;
    foreach (j; 1 .. BetaShapeSeries.degree + 1)
    {
        // Integrate the Taylor terms against the Gaussian. Integration by
        // parts gives M_j=(j-1)*M_(j-2)-t^(j-1)*density for the lower tail.
        if (j & 1)
        {
            if (j > 1) oddMoment = (j - 1) * oddMoment - boundary;
            integral += series.h[j] * oddMoment;
        }
        else
        {
            evenMoment = (j - 1) * evenMoment - boundary;
            integral += series.h[j] * evenMoment;
        }
        boundary *= t;
    }
    return integral / series.normalization;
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

package(mir.stat) bool useLargeShapeBeta(T)(T a, T b)
    @safe pure nothrow @nogc
{
    return a >= betaLargeShapeMinimum && b >= betaLargeShapeMinimum &&
        a <= T.max && b <= T.max;
}

// The mixed-shape prefactor uses Stirling's correction. Its first omitted
// term at 128 is below binary128 precision as well.
private enum betaMixedShapeMinimum(T) = T.mant_dig <= 64 ? 16 : 128;

package(mir.stat) bool useLargeShapeBetaTail(T)(T a, T b)
    @safe pure nothrow @nogc
{
    return (a >= betaLargeShapeMinimum || b >= betaLargeShapeMinimum) &&
        a >= betaMixedShapeMinimum!T && b >= betaMixedShapeMinimum!T &&
        a <= T.max && b <= T.max;
}

private @safe pure nothrow @nogc
real betaMixedShapeCDF(real x, real a, real b, real lambda, real scale, int iterationLimit = 4096)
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
    foreach (j; 1 .. iterationLimit + 1)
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

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : isNaN, sqrt;

    const real a = 128, b = 65536, x = 1.0L / 550;
    const lambda = a - (a + b) * x;
    const scale = sqrt(a / (1 + a / b));
    assert(betaMixedShapeCDF(x, a, b, lambda, scale, 1).isNaN);
}

// Evaluate the tail on the same side of the mean as x. Take its complement
// only when the caller requested the other side.
package(mir.stat) real betaLargeShapeTailAt(bool upper, Series = typeof(null))(real x, real a, real b,
    auto ref Series series = Series.init)
    @safe pure nothrow @nogc
{
    import std.math : frexp, ldexp;
    if (x == 0) return upper ? 1 : 0;
    if (x == 1) return upper ? 0 : 1;

    const large = a > b ? a : b;
    int exponent;
    frexp(large, exponent);
    const scaled = betaScaledDisplacement(x, ldexp(a, -exponent), ldexp(b, -exponent));
    // LDC 1.43 can turn an exact zero into a nonzero value in ldexp (ldc-developers/ldc#5302).
    const displacement = scaled == 0 ? 0.0L : ldexp(scaled, exponent);
    return betaTailAtDisplacement!upper(x, a, b, displacement, series);
}

// The caller can supply a more accurate a - (a+b)*x from count coordinates.
package(mir.stat) real betaTailAtDisplacement(bool upper, Series = typeof(null))(real x, real a, real b,
    real displacement, auto ref Series series = Series.init)
    @safe pure nothrow @nogc
{
    import std.math : sqrt;
    const large = a > b ? a : b;
    const small = a > b ? b : a;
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
    real tail;
    if (small < betaLargeShapeMinimum)
        tail = betaMixedShapeCDF(x, a, b, lambda, scale);
    else if (lambda / scale <= 10)
    {
        static if (is(Series == BetaShapeSeries))
            tail = betaLargeShapeCDF(a, b, lambda, series);
        else
            tail = betaLargeShapeCDF(a, b, lambda);
    }
    else
        tail = betaLargeShapeOuterCDF(x, a, b, lambda);
    return upper == reflect ? tail : 1 - tail;
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp, sqrt;

    // The first shape is exactly at the large-shape threshold. Cross the
    // mean in both directions and visit both sides of the outer-tail switch.
    enum a = 65_536.0L, b = 196_608.0L;
    const limit = 10 * sqrt(a / (1 + a / b));
    BetaShapeSeries series;
    foreach (delta; [nextUp(limit), nextDown(limit), 2.0L, 1.0L, 0.0L,
                     -1.0L, -2.0L, -nextDown(limit), -nextUp(limit), 1.0L])
    {
        const x = (a - delta) / (a + b);
        static foreach (upper; [false, true])
        {{
            const expected = betaTailAtDisplacement!upper(x, a, b, delta);
            assert(betaTailAtDisplacement!upper(x, a, b, delta, series) is expected);
        }}
    }
    // Prepare once, once after reflection, and once on returning.
    assert(series.preparations == 3);
    assert(series.alpha == a && series.beta == b);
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
package(mir.stat.distribution) real betaLargeShapeTail(bool upper, T)(real x, real a, real b)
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
package(mir.stat.distribution) @safe pure nothrow @nogc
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
package(mir.stat) @safe pure nothrow @nogc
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
package(mir.stat.distribution) @safe pure nothrow @nogc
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
