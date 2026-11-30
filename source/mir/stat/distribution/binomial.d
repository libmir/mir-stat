/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution).

The count $(D k) is the number of successes in $(D n) independent trials with
success probability $(D p). Counts use $(D size_t), with $(D k <= n), and
$(D p) must be finite and in $(D [0, 1]). Forward functions reject counts
outside this interval rather than extending their tails beyond the support.

PMF and LPMF accept $(D Fp) probabilities. The Fp PMF is also available
as $(LREF fp_binomialPMF). CDF, CCDF, and inverse CDF accept built-in
floating-point probabilities. $(LREF binomialTailsChecked) computes both
Fp tails with explicit work limits. $(LREF binomialInvCDFChecked) provides
a bounded exact inverse for Fp probabilities.
LPMF has no algorithm selector. Normal and Poisson approximations trade
accuracy for speed and do not promise the direct algorithm's interior
probabilities, although their point masses and boundary returns are handled
explicitly.

Tables assume valid parameters except where an invalid input is listed.
Finite expressions are subject to floating-point rounding and range limits.
Contract violations are not prescribed return values: disabling contracts does
not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2022-3 Mir Stat Authors.

+/

module mir.stat.distribution.binomial;

import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_probability: fpProbabilityValid;
import mir.internal.utility: isFloatingPoint;
import mir.stat.distribution.poisson: PoissonAlgo;

/++
Algorithms used to calculate binomial distribution.

`BinomialAlgo.direct` can be more time-consuming for large values of the number
of events (`k`) or the number of trials (`n`). Additional algorithms are
provided to the user to choose the trade-off between running time and accuracy.

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
enum BinomialAlgo {
    /++
    Direct
    +/
    direct,
    /++
    Approximates binomial distribution with normal distribution. Generally a better approximation when
    `n > 20` and `p` is far from 0 or 1, but a variety of rules of thumb can help determine when it is 
    appropriate to use.
    +/
    approxNormal,
    /++
    Approximates binomial distribution with normal distribution (including continuity correction). More 
    accurate than `BinomialAlgo.approxNormal`.
    +/
    approxNormalContinuityCorrection,
    /++
    Approximates binomial distribution with poisson distribution (also requires specifying poissonAlgo). 
    Generally a better approximation when `n >= 20` and `p <= 0.05` or when `n >= 100` and `np <= 10`.
    +/
    approxPoisson
}

private
@safe pure nothrow @nogc
T binomialPMFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.direct)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: exp, pow;
    import mir.combinatorics: binomial;

    // All coefficients through n=64 fit in ulong. Near an endpoint, also try
    // the short direct product, checking the coefficient's overflow sentinel.
    // Limit trial counts too: raising rounded (1-p) to a large power can
    // amplify its rounding error even when the coefficient fits.
    if (n <= 64 || (n <= 1024 && (k < 32 || n - k < 32)))
    {
        const ulong coefficient = binomial(n, k);
        const T successes = pow(p, k);
        const T failures = pow(1 - p, n - k);
        if (coefficient != 0 && successes >= T.min_normal && failures >= T.min_normal)
            return coefficient * successes * failures;
    }
    return cast(T) exp(binomialLogMass(k, n, cast(real) p));
}

// The correction to Stirling's log-factorial formula, used only for n>=32.
// The first omitted term is below 1e-24 at that boundary.
private @safe pure nothrow @nogc
real binomialStirlingCorrection(real n)
{
    const real inv = 1 / n;
    const real inv2 = inv * inv;
    return inv * (1.0L / 12 + inv2 * (-1.0L / 360
        + inv2 * (1.0L / 1260 + inv2 * (-1.0L / 1680
        + inv2 * (1.0L / 1188 + inv2 * (-691.0L / 360360 + inv2 / 156))))));
}

// x*log(x/mean)+mean-x is small near x=mean. Evaluate a convergent
// series there instead of subtracting terms much larger than the answer.
private @safe pure nothrow @nogc
real binomialDeviance(real x, real mean)
{
    import mir.math.common: fabs, log;
    const real delta = x - mean;
    if (fabs(delta) < x * 0.5L)
    {
        const real v = delta / (x + mean);
        const real vv = v * v;
        real sum = delta * v;
        real term = 2 * x * v;
        // |v|<1/3. Stop once the next term no longer changes the sum.
        for (uint j = 1; j < 64; ++j)
        {
            term *= vv;
            const real next = sum + term / (2 * j + 1);
            if (next == sum)
                break;
            sum = next;
        }
        return sum;
    }
    // Separate logs also avoid overflow in x/mean for very small means.
    return x * (log(x) - log(mean)) + mean - x;
}

// Shared by the PMF fallback and large-count LPMF. Counts stay in size_t:
// narrowing k before exploiting symmetry can silently change the distribution.
private @safe pure nothrow @nogc
real binomialLogMass(size_t k, size_t n, real p)
{
    return binomialLogMassCounts(k, n - k, p);
}

// Separate counts also support negative-binomial masses when their sum exceeds
// size_t. Form the total in floating point only when integer addition would wrap.
package(mir.stat) @safe pure nothrow @nogc
real binomialLogMassCounts(size_t k, size_t failureCount, real p)
{
    import mir.math.common: log;
    import std.math: log1p;
    import std.math.constants: PI;
    if (p == 0)
        return k == 0 ? 0 : -real.infinity;
    if (p == 1)
        return failureCount == 0 ? 0 : -real.infinity;
    if (k == 0)
        return cast(real) failureCount * log1p(-p);
    if (failureCount == 0)
        return cast(real) k * log(p);

    const bool fits = k <= size_t.max - failureCount;
    const real total = fits ? cast(real)(k + failureCount) : cast(real)k + failureCount;
    const size_t smaller = k < failureCount ? k : failureCount;
    if (smaller < 32)
    {
        // Only a few factors are needed near either endpoint. This avoids
        // subtracting almost equal log-factorials when n is very large.
        real logCoefficient = 0;
        foreach (i; 0 .. smaller)
            logCoefficient += log(fits ? cast(real)(k + failureCount - i) : total - i)
                - log(cast(real)(i + 1));
        return logCoefficient + cast(real) k * log(p)
            + cast(real)failureCount * log1p(-p);
    }

    // Center the log mass on the expected successes and failures. The usual
    // log(coefficient)+k*log(p)+(n-k)*log(1-p) subtracts large terms near the
    // mode; this form keeps the small deviations separate from normalization.
    const real successes = k;
    const real failures = failureCount;
    return binomialStirlingCorrection(total)
        - binomialStirlingCorrection(successes) - binomialStirlingCorrection(failures)
        - binomialDeviance(successes, total * p)
        - binomialDeviance(failures, total * (1 - p))
        - 0.5L * (log(2 * PI) + log(successes) + log(failures) - log(total));
}

private
@safe pure nothrow @nogc
T binomialPMFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.approxNormal)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalPDF;

    return normalPDF(k, n * p, sqrt(n * p * (1 - p)));
}

private
@safe pure nothrow @nogc
T binomialPMFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalCDF;

    return normalCDF(cast(T) k + 0.5, n * p, sqrt(n * p * (1 - p))) - normalCDF(cast(T) k - 0.5, n * p, sqrt(n * p * (1 - p)));
}

private
@safe pure nothrow @nogc
T binomialPMFImpl(T, BinomialAlgo binomialAlgo, PoissonAlgo poissonAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.approxPoisson)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.stat.distribution.poisson: poissonPMF;

    return poissonPMF!poissonAlgo(k, n * p);
}

/++
Computes the binomial probability mass function (PMF).

The direct algorithm retains its coefficient-and-powers calculation for small
trial counts when the intermediate values retain precision. Otherwise it uses
a logarithmic calculation, avoiding coefficient overflow and premature underflow.

Additional algorithms may be provided for calculating PMF that allow trading off
time and accuracy. If `approxPoisson` is provided, the default is `PoissonAlgo.gamma`

All algorithms return the exact point mass when `n = 0`, `p = 0`, or `p = 1`.

Returns the point probability $(D P(X == k)). The table applies to all
$(D BinomialAlgo) choices.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D n == 0) (so $(D k == 0))) $(TD $(D 1)))
    $(TR $(TD $(D p == 0)) $(TD $(D 1) at $(D k == 0); otherwise $(D 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D 1) at $(D k == n); otherwise $(D 0)))
    $(TR $(TD $(D k > n)) $(TD Contract violation))
    $(TR $(TD $(D p < 0), $(D p > 1), or NaN) $(TD Contract violation))
)

Params:
    binomialAlgo = algorithm for calculating PMF (default: BinomialAlgo.direct)
    poissonAlgo = algorithm for poisson approximation (default: PoissonAlgo.gamma)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
@safe pure nothrow @nogc
template binomialPMF(BinomialAlgo binomialAlgo = BinomialAlgo.direct,
                     PoissonAlgo poissonAlgo = PoissonAlgo.gamma)
{
    /++
    Params:
    k = value to evaluate PMF (e.g. number of "heads")
    n = number of trials
    p = per-trial success probability in $(D [0, 1])
    +/
    T binomialPMF(T)(const size_t k, const size_t n, const T p)
        if (isFloatingPoint!T)
        in (k <= n, "k must be less than or equal to n")
        in (p >= 0, "p must be greater than or equal to 0")
        in (p <= 1, "p must be less than or equal to 1")
    {
        static if (binomialAlgo != BinomialAlgo.direct) {
            // A point mass has no variance and needs no approximation.
            if (n == 0 || p == 0)
                return k == 0 ? 1 : 0;
            if (p == 1)
                return k == n ? 1 : 0;
        }
        static if (binomialAlgo != BinomialAlgo.approxPoisson)
            return binomialPMFImpl!(T, binomialAlgo)(k, n, p);
        else
            return binomialPMFImpl!(T, binomialAlgo, poissonAlgo)(k, n, p);
    }

    /++
    Extended-range and extended-precision PMF; see $(LREF fp_binomialPMF)
    for supported widths, rounding, and range limitations.
    Only the direct algorithm accepts an $(D Fp) probability.
    +/
    T binomialPMF(T)(const size_t k, const size_t n, const T p)
        if (is(T == Fp!size, size_t size) && binomialAlgo == BinomialAlgo.direct)
    {
        return fp_binomialPMF(k, n, p);
    }
}

/// ditto
@safe pure nothrow @nogc
template binomialPMF(string binomialAlgo, string poissonAlgo = "gamma")
{
    mixin("alias binomialPMF = .binomialPMF!(BinomialAlgo." ~ binomialAlgo ~ ", PoissonAlgo." ~ poissonAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, pow;

    assert(4.binomialPMF(6, 2.0 / 3).approxEqual(15.0 * pow(2.0 / 3, 4) * pow(1.0 / 3, 2)));
    // For large values of `n` with `p` not too extreme, can approximate with normal distribution
    assert(550_000.binomialPMF!"approxNormal"(1_000_000, 0.55).approxEqual(0.0008019042));
    // Or closer with continuity correction
    assert(550_000.binomialPMF!"approxNormalContinuityCorrection"(1_000_000, 0.55).approxEqual(0.000801904));
    // Poisson approximation is better when `p` is low
    assert(10_000.binomialPMF!"approxPoisson"(1_000_000, 0.01).approxEqual(0.00398939));
}

// test multiple
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, pow;
    import mir.combinatorics: binomial;

    for (size_t i; i <= 5; i++) {
        assert(i.binomialPMF(5, 0.25).approxEqual(binomial(5, i) * pow(0.25, i) * pow(0.75, 5 - i)));
        assert(i.binomialPMF(5, 0.50).approxEqual(binomial(5, i) * pow(0.50, 5)));
        assert(i.binomialPMF(5, 0.75).approxEqual(binomial(5, i) * pow(0.75, i) * pow(0.25, 5 - i)));
    }
}

// Coefficient overflow must not erase ordinary central probabilities.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Independent 100-digit references; probabilities here are exactly 1/2.
        assert(approxEqual(binomialPMF(100, 200, T(0.5)),
            T(0.0563484790092564222472452641429001498014L), 64 * T.epsilon, T(0)));
        assert(approxEqual(binomialPMF(1000, 2000, T(0.5)),
            T(0.01783901114585432073023806723820746438468L), 64 * T.epsilon, T(0)));
        foreach (n; [size_t(0), size_t(65), size_t.max])
        {
            assert(binomialPMF(0, n, T(0)) == 1);
            assert(binomialPMF(n, n, T(1)) == 1);
            if (n != 0)
            {
                assert(binomialPMF(1, n, T(0)) == 0);
                assert(binomialPMF(0, n, T(1)) == 0);
            }
        }
    }}
    // p^32 is subnormal, but multiplying by the coefficient restores a normal
    // result. Reject the imprecise direct intermediate, not just a zero result.
    assert(approxEqual(binomialPMF(32, 64, 1e-10),
        1.832624135078195428602296825521737138147e-302,
        512 * double.epsilon, 0.0));
    static if (size_t.sizeof == 8)
    {
        // 1-p rounds to 1 in double, but its large power is measurably below 1.
        assert(approxEqual(binomialPMF(0, 1UL << 40, 0x1p-60),
            0.9999990463261383409563257953301640312839, 16 * double.epsilon, 0.0));
        assert(approxEqual(binomialPMF(1, 1UL << 40, 0x1p-60),
            0.0000009536734069119819086300723134406561437, 64 * double.epsilon, 0.0));
    }
}

// test BinomialAlgo.approxNormal / approxNormalContinuityCorrection / approxPoisson
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, sqrt;
    import mir.stat.distribution.normal: normalCDF, normalPDF;
    import mir.stat.distribution.poisson: poissonPMF;
    
    for (size_t i; i < 5; i++) {
        assert(i.binomialPMF!"approxNormal"(5, 0.75).approxEqual(normalPDF(i, 5.0 * 0.75, sqrt(5.0 * 0.75 * 0.25))));
        assert(i.binomialPMF!"approxNormalContinuityCorrection"(5, 0.75).approxEqual(normalCDF(i + 0.5, 5.0 * 0.75, sqrt(5.0 * 0.75 * 0.25)) - normalCDF(i - 0.5, 5.0 * 0.75, sqrt(5.0 * 0.75 * 0.25))));
        assert(i.binomialPMF!"approxPoisson"(5, 0.75).approxEqual(poissonPMF!"gamma"(i, 5 * 0.75)));
        assert(i.binomialPMF!("approxPoisson", "direct")(5, 0.75).approxEqual(poissonPMF(i, 5 * 0.75)));
    }
}

/++
Computes the binomial PMF with extended-range and extended-precision $(D Fp)
arithmetic. Equivalent to $(D binomialPMF(k, n, p)) for an $(D Fp) probability;
this entry point is retained for compatibility.

Probability validation, complements, coefficients, and powers avoid conversions
through hardware floating point. Tested widths are $(D Fp!64), $(D Fp!128),
and $(D Fp!256). Complements, coefficient products, and powers use 128 extra
significand bits, followed by one conversion to the requested result width.
This reserves 64 bits for error amplification by full-width counts and another
64 guard bits. The coefficient ratio uses integer division with a further 64
guard bits. Intermediate operations still round: this substantially reduces
accumulated error, but does not guarantee a correctly rounded result for every
input, especially near rounding midpoints. Greater width does not make the
calculation exact.

For probabilities so small that $(D (n*p)^^2) is below half the smallest
$(D Fp) quantum, a separate path avoids exponent-floor widening and multiplication:
it returns one at zero successes, rounds an exact integer product for one
success, and returns zero for larger success counts. Midpoint rounding accounts
for the strictly negative correction to $(D n*p).

Both counts retain their full $(D size_t) range. Coefficient construction takes
$(D O(min(k, n-k))) iterations; powers take logarithmic time. Large counts are
practical near the endpoints, while central masses with enormous counts are
expensive. Intermediate products must fit the finite $(D Fp) exponent range.
The underlying multiplication can underflow near its exponent floor before
normalization, even when the final mathematical result is representable.
Use $(LREF binomialLPMF) to compute a log probability directly, including
at Fp precision and when the PMF would underflow.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D n == 0) and $(D k == 0)) $(TD $(D 1)))
    $(TR $(TD $(D p == 0)) $(TD Unit mass at $(D k == 0)))
    $(TR $(TD $(D p == 1)) $(TD Unit mass at $(D k == n)))
    $(TR $(TD $(D k > n)) $(TD Contract violation))
    $(TR $(TD Invalid or nonfinite $(D p)) $(TD Contract violation))
)

Params:
    k = value to evaluate PMF (e.g. number of "heads")
    n = number of trials
    p = per-trial success probability in $(D [0, 1])

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
@safe pure nothrow @nogc
T fp_binomialPMF(T)(const size_t k, const size_t n, const T p)
    if (is(T == Fp!size, size_t size))
    in (k <= n, "k must be less than or equal to n")
    in (fpProbabilityValid(p), "p must be finite and between zero and one")
{
    import mir.math.internal.fp_powi: fp_powi;
    import mir.stat.distribution.internal.fp_probability: fpProbabilityComplement, fpProbabilityCoefficient;
    enum bits = typeof(p.coefficient).sizeof * 8;

    if (n == 0)
        return T(1);
    if (!p.coefficient)
        return T(k == 0 ? 1 : 0);
    // Preserve the one-trial identity even at the exponent floor.
    if (n == 1 && k == 1)
        return p;
    // Here n*p < 2^(long.min/2-1), even for a full-width size_t count.
    // Thus (n*p)^2 < 2^(long.min-2), below half the smallest Fp quantum.
    // Avoid widening or multiplying a probability near the exponent floor.
    if (p.exponent < long.min / 2 - cast(long)bits - 64) {
        if (k == 0)
            return T(1);
        if (k > 1)
            return T(0);
        import mir.stat.distribution.internal.fp_binomial_tails: roundedBinomialProductBelow;
        return roundedBinomialProductBelow(n, p);
    }
    // Keep the extra precision through the entire expression, including the
    // complement: rounding 1-p at the output width can lose count-amplified bits.
    enum workBits = bits + 128;
    alias W = Fp!workBits;
    const W probability = cast(W)p;
    if (k == n)
        return cast(T)fp_powi(probability, k);
    const W complement = fpProbabilityComplement(probability);
    if (!complement.coefficient)
        return T(0);
    if (k == 0)
        return cast(T)fp_powi(complement, n);
    return cast(T)(fpProbabilityCoefficient!workBits(k, n - k)
        * fp_powi(probability, k) * fp_powi(complement, n - k));
}

// Tiny probabilities must not assert during widening or lose a representable
// k=1 mass. Compare exact integer products without Fp multiplication.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    static foreach (bits; [64u, 128u, 256u]) {{
        alias T = Fp!bits;
        foreach (offset; [0L, 64L, 127L, 128L, 255L, 512L]) {
            T p = T(1);
            p.exponent = long.min + offset;
            T expected = p;
            ++expected.exponent; // 2*p, with a correction too small to round.
            const mass = binomialPMF(1, 2, p);
            assert(mass.coefficient == expected.coefficient);
            assert(mass.exponent == expected.exponent);
            assert(cast(double)binomialPMF(0, size_t.max, p) == 1);
            assert(!binomialPMF(2, size_t.max, p).coefficient);
        }
        // Full-width counts, including the largest exponent entering this path.
        foreach (exponent; [long.min, long.min / 2 - cast(long)bits - 65]) {
            T p = T(1);
            p.exponent = exponent;
            T expected = T(size_t.max);
            expected.exponent += exponent + bits - 1;
            const mass = binomialPMF(1, size_t.max, p);
            assert(mass.coefficient == expected.coefficient);
            assert(mass.exponent == expected.exponent);
            assert(!binomialPMF(2, size_t.max, p).coefficient);
        }
        // A subnormal whose normalization would cross long.min.
        const T subnormal = T(false, long.min, UInt!bits(1));
        const T doubled = binomialPMF(1, 2, subnormal);
        assert(doubled.exponent == long.min && doubled.coefficient == UInt!bits(2));
        // 3*m ends in binary ...11: discarding its low bit is a midpoint
        // whose upper neighbor is even. The negative correction selects down.
        UInt!bits m = UInt!bits(1);
        m <<= bits - 1;
        m += 1;
        const T midpoint = T(false, long.min + 512, m);
        auto exact = m.toSize!(bits + 64);
        exact *= UInt!(bits + 64)(3);
        exact >>= 1;
        const T rounded = binomialPMF(1, 3, midpoint);
        assert(rounded.coefficient == exact.toSize!bits);
        assert(rounded.exponent == midpoint.exponent + 1);
    }}
}

/// The probability type selects the extended-precision implementation.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    auto mass = binomialPMF(1, 2, Fp!128(0.5));
    static assert(is(typeof(mass) == Fp!128));
    assert(cast(double)mass == 0.5);
    static assert(is(typeof(binomialPMF(1, 2, 0.5)) == double));
    static assert(is(typeof(binomialPMF!"direct"(1, 2, Fp!128(0.5))) == Fp!128));
    static assert(!__traits(compiles, binomialPMF!"approxNormal"(1, 2, Fp!128(0.5))));
}

// Check contracts against the represented probability, including values which
// would round into [0,1] if validated through hardware floating point.
version(mir_stat_test)
@system unittest // Catching AssertError is @system; the PMF itself remains @safe.
{
    // -unittest keeps test assertions enabled even with -release, while
    // function contracts can be disabled independently. Probe the latter
    // before supplying out-of-contract inputs to the PMF.
    bool contractsEnabled;
    void probe() in { contractsEnabled = true; } do {}
    probe();
    if (contractsEnabled)
    {
        import core.exception: AssertError;
        import std.exception: assertThrown;
        import mir.bignum.fixed: UInt;
        alias T = Fp!128;
        UInt!128 allOnes;
        allOnes.data[] = size_t.max;
        foreach (p; [T(true, -2000, allOnes), T(false, -127, allOnes),
                     T(double.infinity), T(double.nan)]) {
            assertThrown!AssertError(binomialPMF(1, 2, p));
            assertThrown!AssertError(fp_binomialPMF(1, 2, p));
        }
        assertThrown!AssertError(binomialPMF(3, 2, T(0.5)));
    }
}

// Exact integer/dyadic references compare the significand, not a double cast.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    static foreach (bits; [64u, 128u, 256u]) {{
        alias T = Fp!bits;
        UInt!bits allOnes;
        allOnes.data[] = size_t.max;
        const T p = T(false, -cast(long)bits, allOnes); // 1 - 2^-bits
        const T mass = binomialPMF(1, 2, p); // 2*p*(1-p)
        assert(mass.coefficient == p.coefficient);
        assert(mass.exponent == 1 - 2 * cast(long)bits);
        assert(!mass.sign);
        const T legacy = fp_binomialPMF(1, 2, p);
        assert(legacy.coefficient == mass.coefficient && legacy.exponent == mass.exponent);

        // C(14,4)*(1/4)^4*(3/4)^10 = 59108049/2^28 exactly.
        T expected = T(59108049);
        expected.exponent -= 28;
        const T dyadic = binomialPMF(4, 14, T(0.25));
        assert(dyadic.coefficient == expected.coefficient && dyadic.exponent == expected.exponent);

        // C(200,100)/2^200. Integer reference obtained by exact combinatorics.
        enum exact = UInt!256("90548514656103281165404177077484163874504589675413336841320");
        T centralExpected = T(exact);
        centralExpected.exponent -= 200;
        const T central = binomialPMF(100, 200, T(0.5));
        assert(central.exponent == centralExpected.exponent);
        assert(central.coefficient == centralExpected.coefficient);

        foreach (probability; [T(0), T(1), T(0.5)])
            assert(cast(double)binomialPMF(0, 0, probability) == 1);
        assert(cast(double)binomialPMF(0, size_t.max, T(0)) == 1);
        assert(cast(double)binomialPMF(size_t.max, size_t.max, T(1)) == 1);
        assert(!binomialPMF(1, 2, T(0)).coefficient);
        assert(!binomialPMF(1, 2, T(1)).coefficient);

        T tiny = T(1);
        tiny.exponent = -2000;
        const identity = binomialPMF(1, 1, tiny);
        assert(identity.coefficient == tiny.coefficient && identity.exponent == tiny.exponent);
        tiny.exponent = long.min;
        const floorIdentity = binomialPMF(1, 1, tiny);
        assert(floorIdentity.coefficient == tiny.coefficient && floorIdentity.exponent == tiny.exponent);
        // An exact tail that underflows double, but retains its Fp significand.
        T tailExpected = T(1);
        tailExpected.exponent -= 2000;
        const tail = binomialPMF(0, 2000, T(0.5));
        assert(tail.coefficient == tailExpected.coefficient && tail.exponent == tailExpected.exponent);

        static if (size_t.sizeof == 8) {
            // k exceeds uint.max; symmetry makes the coefficient cheap.
            enum size_t n = 4_294_967_298UL;
            T largeExpected = T(n);
            largeExpected.exponent -= n;
            foreach (k; [size_t(1), n - 1]) {
                const large = binomialPMF(k, n, T(0.5));
                assert(large.coefficient == largeExpected.coefficient);
                assert(large.exponent == largeExpected.exponent);
            }
        }
    }}
}

// BEGIN exact binomial references (tools/generate_fp_binomial_reference.py)
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    struct Reference { size_t k, n; string input; int scale; string coefficient; long exponent; }
    {
        alias T = Fp!64;
        static foreach (c; [
            Reference(17, 70, "6148914691236517205", 64, "16733388697873911521", -69),
            Reference(23, 200, "3602879701896397", 55, "10230625927903023421", -67),
            Reference(500, 1000, "1", 1, "14890222546908570619", -69),
            Reference(1, 200, "18446744073709551615", 64, "14411518807585587199", -12792),
            Reference(199, 200, "18446744073709551615", 64, "14411518807585587045", -120),
            Reference(0, 10000, "1", 65, "18446744073709546616", -64),
            Reference(0, 1, "1", 65, "9223372036854775808", -63),
            Reference(10000, 10000, "18446744073709551615", 64, "18446744073709541616", -64),
            Reference(73, 211, "9223372036854788153", 64, "10609862016950127203", -82)
        ]) {{
            enum input = UInt!64(c.input);
            enum expected = UInt!64(c.coefficient);
            T p = T(input);
            p.exponent -= c.scale;
            const actual = binomialPMF(c.k, c.n, p);
            assert(!actual.sign);
            assert(actual.exponent == c.exponent);
            assert(actual.coefficient == expected);
        }}
    }
    {
        alias T = Fp!128;
        static foreach (c; [
            Reference(17, 70, "113427455640312821154458202477256070485", 128, "308676538795583967883201033362326941131", -133),
            Reference(23, 200, "3602879701896397", 55, "188721738205884379767494546975556810049", -131),
            Reference(500, 1000, "1", 1, "274676124523402021009046115289447739942", -133),
            Reference(1, 200, "340282366920938463463374607431768211455", 128, "265845599156983174580761412056068915199", -25592),
            Reference(199, 200, "340282366920938463463374607431768211455", 128, "265845599156983174580761412056068915045", -248),
            Reference(0, 10000, "1", 129, "340282366920938463463374607431768206456", -128),
            Reference(0, 1, "1", 129, "170141183460469231731687303715884105728", -127),
            Reference(10000, 10000, "340282366920938463463374607431768211455", 128, "340282366920938463463374607431768201456", -128),
            Reference(73, 211, "170141183460469231731687303715884118073", 128, "195717409284067856491917390569949726042", -146)
        ]) {{
            enum input = UInt!128(c.input);
            enum expected = UInt!128(c.coefficient);
            T p = T(input);
            p.exponent -= c.scale;
            const actual = binomialPMF(c.k, c.n, p);
            assert(!actual.sign);
            assert(actual.exponent == c.exponent);
            assert(actual.coefficient == expected);
        }}
    }
    {
        alias T = Fp!256;
        static foreach (c; [
            Reference(17, 70, "38597363079105398474523661669562635951089994888546854679819194669304376546645", 256, "105037183234324200288561499843774761503107551648074383090466587478109325941529", -261),
            Reference(23, 200, "3602879701896397", 55, "64218679766132039475189973950717947873717832431603277521197531359611118099977", -259),
            Reference(500, 1000, "1", 1, "93467441789493670146796325644877583094735607217692095428279460550916380027012", -261),
            Reference(1, 200, "115792089237316195423570985008687907853269984665640564039457584007913129639935", 256, "90462569716653277674664832038037428010367175520031690655826237506182132531199", -51192),
            Reference(199, 200, "115792089237316195423570985008687907853269984665640564039457584007913129639935", 256, "90462569716653277674664832038037428010367175520031690655826237506182132531045", -504),
            Reference(0, 10000, "1", 257, "115792089237316195423570985008687907853269984665640564039457584007913129634936", -256),
            Reference(0, 1, "1", 257, "57896044618658097711785492504343953926634992332820282019728792003956564819968", -255),
            Reference(10000, 10000, "115792089237316195423570985008687907853269984665640564039457584007913129639935", 256, "115792089237316195423570985008687907853269984665640564039457584007913129629936", -256),
            Reference(73, 211, "57896044618658097711785492504343953926634992332820282019728792003956564832313", 256, "66599183278816666490719969379627519090704857053655328512939303056219464395352", -274)
        ]) {{
            enum input = UInt!256(c.input);
            enum expected = UInt!256(c.coefficient);
            T p = T(input);
            p.exponent -= c.scale;
            const actual = binomialPMF(c.k, c.n, p);
            assert(!actual.sign);
            assert(actual.exponent == c.exponent);
            assert(actual.coefficient == expected);
        }}
    }
}
// END exact binomial references

/// fp_binomialPMF preserves the range of small probabilities for large `n`.
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc
unittest
{
    import mir.bignum.fp: Fp, fp_log;
    import mir.math.common: approxEqual;

    assert(1.fp_binomialPMF(1_000_000, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(1, 1_000_000, 0.75)));
}

// more values to test
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc
unittest
{
    import mir.bignum.fp: Fp, fp_log;
    import mir.math.common: approxEqual;

    enum size_t val = 1_000_000;

    assert(0.fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(0, val + 5, 0.75)));
    assert(1.fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(1, val + 5, 0.75)));
    assert(2.fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(2, val + 5, 0.75)));
    assert(5.fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(5, val + 5, 0.75)));
    assert((val / 2).fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(val / 2, val + 5, 0.75)));
    assert((val - 5).fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(val - 5, val + 5, 0.75)));
    assert((val - 2).fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(val - 2, val + 5, 0.75)));
    assert((val - 1).fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(val - 1, val + 5, 0.75)));
    assert((val - 0).fp_binomialPMF(val + 5, Fp!128(0.75)).fp_log!double.approxEqual(binomialLPMF(val, val + 5, 0.75)));
}

// using Fp!128
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.conv: to;
    import mir.math.common: approxEqual;

    for (size_t i; i <= 5; i++) {
        assert(i.fp_binomialPMF(5, Fp!128(0.50)).to!double.approxEqual(binomialPMF(i, 5, 0.50)));
        assert(i.fp_binomialPMF(5, Fp!128(0.75)).to!double.approxEqual(binomialPMF(i, 5, 0.75)));
    }
}

/*
Evaluate the tail on the side of the mean containing k. This avoids forming a
small probability by subtracting an almost-one probability, and keeps p intact
instead of reflecting it through the rounded value of 1-p.

For n <= 64, start at the boundary mass and walk away from the mean using the
ratio of adjacent masses. All coefficients fit in ulong in this range, and a
short recurrence avoids repeated powers. Accumulate float inputs in double.
Larger counts retain direct PMF summation; no incomplete-beta fallback is used.
*/
private @safe pure nothrow @nogc
T binomialDirectTail(bool upper, T)(size_t k, size_t n, T p)
{
    import mir.math.common: exp;
    import std.math: log1p, expm1;

    if (k == n || p == 0)
        return upper ? 0 : 1;
    if (p == 1)
        return upper ? 1 : 0;
    if (k == 0) {
        const real logMass = cast(real)n * log1p(-cast(real)p);
        static if (upper)
            return cast(T) -expm1(logMass);
        else
            return cast(T) exp(logMass);
    }

    static if (is(T == float))
        alias F = double;
    else
        alias F = T;

    const bool lower = k < cast(real)n * p;
    size_t j = lower ? k : k + 1;
    F sum = 0;
    if (n <= 64) {
        const F probability = p;
        const F complement = 1 - probability;
        F term = binomialPMFImpl!(F, BinomialAlgo.direct)(j, n, probability);
        sum = term;
        if (lower) {
            const F ratio = complement / probability;
            while (j > 0) {
                term *= cast(F)j / (n - j + 1) * ratio;
                sum += term;
                --j;
            }
        } else {
            const F ratio = probability / complement;
            while (j < n) {
                term *= cast(F)(n - j) / (j + 1) * ratio;
                sum += term;
                ++j;
            }
        }
    } else {
        // Test the endpoint before incrementing: n + 1 can overflow size_t.
        while (true) {
            const F mass = binomialPMFImpl!(F, BinomialAlgo.direct)(j, n, cast(F)p);
            sum += mass;
            // Stop explicitly at the support boundary before estimating the
            // remaining tail or stepping an unsigned index past its endpoint.
            if (lower ? j == 0 : j == n)
                break;
            // Ratios decrease as we move away from the mean. The geometric
            // series bounds all remaining masses, avoiding a long walk through
            // negligible terms for a large n and a strongly skewed distribution.
            const real ratio = lower
                ? (cast(real)j / (cast(real)(n - j) + 1)) * ((1 - cast(real)p) / p)
                : (cast(real)(n - j) / (cast(real)j + 1)) * (p / (1 - cast(real)p));
            if (ratio < 1 && cast(real)mass * ratio <= F.epsilon * sum * (1 - ratio))
                break;
            if (lower) {
                --j;
            } else {
                ++j;
            }
        }
    }
    return cast(T)(upper == lower ? 1 - sum : sum);
}

/// Outcome of $(LREF binomialTailsChecked).
enum BinomialTailStatus
{
    /// The general calculation exceeds a work limit. The tail fields are unused.
    workLimit,
    /// Both tail fields contain their rounded probabilities.
    found,
}

/// Checked Fp probabilities. Read the tails when status is found.
struct BinomialTailResult(T)
    if (is(T == Fp!bits, uint bits))
{
    /// Default initialization denotes an unresolved result.
    BinomialTailStatus status = BinomialTailStatus.workLimit;
    /// Probability of observing at most k successes.
    T cdf;
    /// Probability of observing strictly more than k successes.
    T ccdf;
}

/++
Computes the binomial CDF and strict CCDF for the represented $(D Fp)
probability, independently rounded to nearest with ties to even.

Use this function when extended-precision tails with a correct-rounding guarantee
are required. The checked calculation reports $(D found) only when both tails
are resolved; read neither probability field otherwise. Each tail is rounded
independently, preserving a small tail even when the other rounds to one.

For built-in floating-point types, use $(LREF binomialCDF) and
$(LREF binomialCCDF) separately. Calling the CCDF avoids subtracting an
already-rounded CDF from one. Those functions retain their documented numerical
and approximation behavior; simply returning their results as a pair would not
provide this checked function's rounding guarantee.

Params:
    k = observed number of successes, at most n
    n = number of trials
    p = finite success probability in [0, 1]
    maxTerms = maximum number of masses to sum (default 256, ceiling 1024)
    maxScale = maximum exponent of the common power-of-two denominator
        (default 16384, ceiling 65536)

Returns:
    The general calculation sums $(D min(k + 1, n - k)) integer weights.
    For $(D p = a / 2^^s) in lowest terms, the common denominator is
    $(D 2^^(n*s)). When either budget is exceeded it returns $(D workLimit).
    Endpoints and certain extreme tails can be resolved even with zero
    budgets. This includes zero successes when 1-p is an exact power of two,
    and the strict upper tail at n-1 when p is an exact power of two.
    For odd n, p=1/2 and k=n/2 also give exactly equal tails of 1/2 with zero budgets.
    Workspace is allocated on the stack according to the scale.
+/
@safe pure nothrow @nogc
BinomialTailResult!T binomialTailsChecked(T)(size_t k, size_t n, const T p,
    size_t maxTerms = 256, size_t maxScale = 16384)
    if (is(T == Fp!bits, uint bits))
    in (k <= n, "k must be less than or equal to n")
    in (fpProbabilityValid(p), "p must be finite and between zero and one")
{
    import mir.stat.distribution.internal.fp_binomial_tails: exactBinomialTails;
    return exactBinomialTails(k, n, p, maxTerms, maxScale);
}

/// Recover a small strict upper tail even when the rounded CDF is one.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    const result = binomialTailsChecked(99, 100, T(0.5));
    assert(result.status == BinomialTailStatus.found && result.cdf == T(1));
    assert(result.ccdf == T(false, -163, UInt!64(1UL << 63)));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias evaluate = binomialTailsChecked!T;
    alias S = BinomialTailStatus;
    const certain = BinomialTailResult!T(S.found, T(1), T(0));
    const impossible = BinomialTailResult!T(S.found, T(0), T(1));
    assert(evaluate(4, 4, T(0.75), 0, 0) == certain);
    assert(evaluate(1, 4, T(0), 0, 0) == certain);
    assert(evaluate(1, 4, T(1), 0, 0) == impossible);
    assert(evaluate(0, 1, T(0.25), 0, 0) == BinomialTailResult!T(S.found, T(0.75), T(0.25)));
    assert(evaluate(1, 3, T(false, long.min, UInt!64(1)), 0, 0) == certain);

    // P(X <= 1) = (n+1)*2^-n still needs the full denominator scale.
    foreach (n; [4097, 16385]) {
        assert(evaluate(1, n, T(0.5), 2, n - 1).status == S.workLimit);
        const tails = evaluate(1, n, T(0.5), 2, n);
        auto expected = T(n + 1);
        expected.exponent -= n;
        assert(tails == BinomialTailResult!T(S.found, expected, T(1)));
    }

    enum rawThreeQuarters = T(false, -4, UInt!64(12));
    auto small = T(1);
    small.exponent -= 200000;
    assert(evaluate(0, 100000, rawThreeQuarters, 0, 0)
        == BinomialTailResult!T(S.found, small, T(1)));
    enum nearOne = T(false, -64, UInt!64(ulong.max));
    assert(evaluate(0, 2, nearOne, 0, 0)
        == BinomialTailResult!T(S.found, T(false,-191,UInt!64(1UL << 63)), T(1)));
    assert(evaluate(0, 2, T(false,-64,UInt!64(ulong.max-2)), 0, 0).status == S.workLimit);
    static if (size_t.sizeof == 8) {
        enum atFloor = size_t(1) << 62;
        assert(evaluate(0, atFloor, rawThreeQuarters, 0, 0)
            == BinomialTailResult!T(S.found, T(false,long.min,UInt!64(1)), T(1)));
        assert(evaluate(0, atFloor + 1, rawThreeQuarters, 0, 0) == impossible);
        assert(evaluate(0, (size_t(1) << 63) + 1, T(0.5), 0, 0) == impossible);
    }

    // P(X <= 1) = (3^4 + 4*3^3)/4^4. The opposite endpoint gives P(X > 2).
    const lower = evaluate(1, 4, T(0.25), 2, 8);
    assert(lower.status == S.found && lower.cdf == T(189.0 / 256) && lower.ccdf == T(67.0 / 256));
    const upper = evaluate(2, 4, T(0.25));
    assert(upper.status == S.found && upper.ccdf == T(13.0 / 256));
    assert(evaluate(1, 4, T(0.25), 1, 8).status == S.workLimit);
    assert(evaluate(1, 4, T(false, -8, UInt!64(64)), 2, 7).status == S.workLimit);
    // 1 - 2^-65 is exactly halfway between one and its Fp!64 predecessor.
    const midpoint = evaluate(0, 65, T(0.5));
    assert(midpoint.status == S.found && midpoint.cdf == T(false, -128, UInt!64(1UL << 63)));
    assert(midpoint.ccdf == T(1));
    const tiny = T(false, -40000, UInt!64(1));
    assert(evaluate(0, 2, tiny, 0, 0).ccdf == T(false, -40062, UInt!64(1UL << 63)));
    assert(evaluate(1, 3, tiny, size_t.max, size_t.max).status == S.workLimit);
    const quantum = T(false, long.min, UInt!64(1));
    assert(evaluate(1, 2, T(false, long.min / 2, UInt!64(1))).ccdf == quantum);
    assert(evaluate(1, 2, T(false, long.min / 2 - 1, UInt!64(1))).ccdf == T(0));
}


private
@safe pure nothrow @nogc
T binomialCDFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.direct)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    return binomialDirectTail!(false, T)(k, n, p);
}

private
@safe pure nothrow @nogc
T binomialCDFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T &&
        (binomialAlgo == BinomialAlgo.approxNormal || 
         binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection))
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalCDF;

    T l = k;
    static if (binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection) {
        l += 0.5;
    }
    return normalCDF(l, n * p, sqrt(n * p * (1 - p)));
}

private
@safe pure nothrow @nogc
T binomialCDFImpl(T, BinomialAlgo binomialAlgo, PoissonAlgo poissonAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.approxPoisson)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.stat.distribution.poisson: poissonCDF;

    return poissonCDF!poissonAlgo(k, n * p);
}

/++
Computes the binomial cumulative distribution function (CDF).

Additional algorithms may be provided for calculating CDF that allow trading off
time and accuracy. If `approxPoisson` is provided, the default is `PoissonAlgo.gamma`

All algorithms handle `p = 0` and `p = 1` exactly and return one at `k = n`,
including when `n = 0`. Interior approximations are not renormalized.

Returns the inclusive lower-tail probability $(D P(X <= k)). The boundary
returns below apply to every algorithm choice.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D k == n)) $(TD $(D 1)))
    $(TR $(TD $(D p == 0)) $(TD $(D 1)))
    $(TR $(TD $(D p == 1) and $(D k < n)) $(TD $(D 0)))
    $(TR $(TD $(D k > n)) $(TD Contract violation))
    $(TR $(TD $(D p < 0), $(D p > 1), or NaN) $(TD Contract violation))
)

Params:
    binomialAlgo = algorithm for calculating CDF (default: BinomialAlgo.direct)
    poissonAlgo = algorithm for poisson approximation (default: PoissonAlgo.gamma)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
@safe pure nothrow @nogc
template binomialCDF(BinomialAlgo binomialAlgo = BinomialAlgo.direct,
                     PoissonAlgo poissonAlgo = PoissonAlgo.gamma)
{
    /++
    Params:
    k = value to evaluate CDF (e.g. number of "heads")
    n = number of trials
    p = per-trial success probability in $(D [0, 1])
    +/
    T binomialCDF(T)(const size_t k, const size_t n, const T p)
        if (isFloatingPoint!T)
        in (k <= n, "k must be less than or equal to n")
        in (p >= 0, "p must be greater than or equal to 0")
        in (p <= 1, "p must be less than or equal to 1")
    {
        static if (binomialAlgo != BinomialAlgo.direct) {
            if (k == n || p == 0)
                return 1;
            if (p == 1)
                return 0;
        }
        static if (binomialAlgo != BinomialAlgo.approxPoisson)
            return binomialCDFImpl!(T, binomialAlgo)(k, n, p);
        else
            return binomialCDFImpl!(T, binomialAlgo, poissonAlgo)(k, n, p);
    }
}

/// ditto
@safe pure nothrow @nogc
template binomialCDF(string binomialAlgo, string poissonAlgo = "gamma")
{
    mixin("alias binomialCDF = .binomialCDF!(BinomialAlgo." ~ binomialAlgo ~ ", PoissonAlgo." ~ poissonAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, pow;

    assert(4.binomialCDF(6, 2.0 / 3).approxEqual(binomialPMF(0, 6, 2.0 / 3) + binomialPMF(1, 6, 2.0 / 3) + binomialPMF(2, 6, 2.0 / 3) + binomialPMF(3, 6, 2.0 / 3) + binomialPMF(4, 6, 2.0 / 3)));
    // For large values of `n` with `p` not too extreme, can approximate with normal distribution
    assert(550_000.binomialCDF!"approxNormal"(1_000_000, 0.55).approxEqual(0.5));
    // Or closer with continuity correction
    assert(550_000.binomialCDF!"approxNormalContinuityCorrection"(1_000_000, 0.55).approxEqual(0.500401));
    // Poisson approximation is better when `p` is low
    assert(10_000.binomialCDF!"approxPoisson"(1_000_000, 0.01).approxEqual(0.5026596));
}

// test multiple direct
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    
    static double sumOfbinomialPMFs(T)(size_t k, size_t n, T p) {
        double result = 0.0;
        for (size_t i; i <= k; i++) {
            result += binomialPMF(i, n, p);
        }
        return result;
    }

    // n = 5
    for (size_t i; i <= 5; i++) {
        assert(i.binomialCDF(5, 0.25).approxEqual(sumOfbinomialPMFs(i, 5, 0.25)));
        assert(i.binomialCDF(5, 0.50).approxEqual(sumOfbinomialPMFs(i, 5, 0.50)));
        assert(i.binomialCDF(5, 0.75).approxEqual(sumOfbinomialPMFs(i, 5, 0.75)));
    }

    // n = 6
    for (size_t i; i <= 6; i++) {
        assert(i.binomialCDF(6, 0.25).approxEqual(sumOfbinomialPMFs(i, 6, 0.25)));
        assert(i.binomialCDF(6, 0.5).approxEqual(sumOfbinomialPMFs(i, 6, 0.5)));
        assert(i.binomialCDF(6, 0.75).approxEqual(sumOfbinomialPMFs(i, 6, 0.75)));
    }
}

// test BinomialAlgo.approxNormal / approxNormalContinuityCorrection / approxPoisson
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, sqrt;
    import mir.stat.distribution.normal: normalCDF;
    import mir.stat.distribution.poisson: poissonCDF;
    
    for (size_t i; i < 5; i++) {
        assert(i.binomialCDF!"approxNormal"(5, 0.75).approxEqual(normalCDF(i, 5.0 * 0.75, sqrt(5.0 * 0.75 * 0.25))));
        assert(i.binomialCDF!"approxNormalContinuityCorrection"(5, 0.75).approxEqual(normalCDF(i + 0.5, 5.0 * 0.75, sqrt(5.0 * 0.75 * 0.25))));
        assert(i.binomialCDF!"approxPoisson"(5, 0.75).approxEqual(poissonCDF!"gamma"(i, 5 * 0.75)));
        assert(i.binomialCDF!("approxPoisson", "direct")(5, 0.75).approxEqual(poissonCDF(i, 5 * 0.75)));
    }
}

private
@safe pure nothrow @nogc
T binomialCCDFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.direct)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    return binomialDirectTail!(true, T)(k, n, p);
}

private
@safe pure nothrow @nogc
T binomialCCDFImpl(T, BinomialAlgo binomialAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T &&
        (binomialAlgo == BinomialAlgo.approxNormal || 
         binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection))
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalCCDF;

    T l = k;
    static if (binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection) {
        l += 0.5;
    }
    return normalCCDF(l, n * p, sqrt(n * p * (1 - p)));
}

private
@safe pure nothrow @nogc
T binomialCCDFImpl(T, BinomialAlgo binomialAlgo, PoissonAlgo poissonAlgo)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.approxPoisson)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.stat.distribution.poisson: poissonCCDF;

    return poissonCCDF!poissonAlgo(k, n * p);
}

/++
Computes the binomial complementary cumulative distribution function (CCDF).

Additional algorithms may be provided for calculating CCDF that allow trading off
time and accuracy. If `approxPoisson` is provided, the default is `PoissonAlgo.gamma`

All algorithms handle `p = 0` and `p = 1` exactly and return zero at `k = n`,
including when `n = 0`. Interior approximations are not renormalized.

Returns the strict upper-tail probability $(D P(X > k)). The boundary
returns below apply to every algorithm choice.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D k == n)) $(TD $(D 0)))
    $(TR $(TD $(D p == 0)) $(TD $(D 0)))
    $(TR $(TD $(D p == 1) and $(D k < n)) $(TD $(D 1)))
    $(TR $(TD $(D k > n)) $(TD Contract violation))
    $(TR $(TD $(D p < 0), $(D p > 1), or NaN) $(TD Contract violation))
)

Params:
    binomialAlgo = algorithm for calculating CCDF (default: BinomialAlgo.direct)
    poissonAlgo = algorithm for poisson approximation (default: PoissonAlgo.gamma)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
@safe pure nothrow @nogc
template binomialCCDF(BinomialAlgo binomialAlgo = BinomialAlgo.direct,
                      PoissonAlgo poissonAlgo = PoissonAlgo.gamma)
{
    /++
    Params:
    k = value to evaluate CCDF (e.g. number of "heads")
    n = number of trials
    p = per-trial success probability in $(D [0, 1])
    +/
    T binomialCCDF(T)(const size_t k, const size_t n, const T p)
        if (isFloatingPoint!T)
        in (k <= n, "k must be less than or equal to n")
        in (p >= 0, "p must be greater than or equal to 0")
        in (p <= 1, "p must be less than or equal to 1")
    {
        static if (binomialAlgo != BinomialAlgo.direct) {
            if (k == n || p == 0)
                return 0;
            if (p == 1)
                return 1;
        }
        static if (binomialAlgo != BinomialAlgo.approxPoisson)
            return binomialCCDFImpl!(T, binomialAlgo)(k, n, p);
        else
            return binomialCCDFImpl!(T, binomialAlgo, poissonAlgo)(k, n, p);
    }
}

/// ditto
@safe pure nothrow @nogc
template binomialCCDF(string binomialAlgo, string poissonAlgo = "gamma")
{
    mixin("alias binomialCCDF = .binomialCCDF!(BinomialAlgo." ~ binomialAlgo ~ ", PoissonAlgo." ~ poissonAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, pow;

    assert(4.binomialCCDF(6, 2.0 / 3).approxEqual(binomialPMF(5, 6, 2.0 / 3) + binomialPMF(6, 6, 2.0 / 3)));
    // For large values of `n` with `p` not too extreme, can approximate with normal distribution
    assert(550_000.binomialCCDF!"approxNormal"(1_000_000, 0.55).approxEqual(0.5));
    // Or closer with continuity correction
    assert(550_000.binomialCCDF!"approxNormalContinuityCorrection"(1_000_000, 0.55).approxEqual(0.499599));
    // Poisson approximation is better when `p` is low
    assert(10_000.binomialCCDF!"approxPoisson"(1_000_000, 0.01).approxEqual(0.4973404));
}

// test multiple
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    // n = 5
    for (size_t i; i <= 5; i++) {
        assert(i.binomialCCDF(5, 0.25).approxEqual(1 - binomialCDF(i, 5, 0.25)));
        assert(i.binomialCCDF(5, 0.50).approxEqual(1 - binomialCDF(i, 5, 0.50)));
        assert(i.binomialCCDF(5, 0.75).approxEqual(1 - binomialCDF(i, 5, 0.75)));
    }

    // n = 6
    for (size_t i; i <= 6; i++) {
        assert(i.binomialCCDF(6, 0.25).approxEqual(1 - binomialCDF(i, 6, 0.25)));
        assert(i.binomialCCDF(6, 0.5).approxEqual(1 - binomialCDF(i, 6, 0.5)));
        assert(i.binomialCCDF(6, 0.75).approxEqual(1 - binomialCDF(i, 6, 0.75)));
    }
}

// test approxNormal / approxNormalContinuityCorrection / approxPoisson
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    for (size_t i; i <= 5; i++) {
        assert(i.binomialCCDF!"approxNormal"(5, 0.25).approxEqual(1 - binomialCDF!"approxNormal"(i, 5, 0.25)));
        assert(i.binomialCCDF!"approxNormalContinuityCorrection"(5, 0.25).approxEqual(1 - binomialCDF!"approxNormalContinuityCorrection"(i, 5, 0.25)));
        assert(i.binomialCCDF!"approxPoisson"(5, 0.25).approxEqual(1 - binomialCDF!"approxPoisson"(i, 5, 0.25)));
        assert(i.binomialCCDF!("approxPoisson", "direct")(5, 0.25).approxEqual(1 - binomialCDF!("approxPoisson", "direct")(i, 5, 0.25)));
    }
}

/*
For a close quantile comparison, floating-point rounding can turn an exact
equality into a crossing. Binary floating-point inputs are exact fractions:
p = a / 2^b. Compute integer probability numerators over the common denominator
2^(b*n), then compare with the exact fraction represented by q.

Limit the denominator to 8192 bits. The twice-as-wide stack storage also holds
intermediate products before division. This is a bounded fallback, not an
arbitrary-precision quantile algorithm. Unsupported inputs retain the precision
of the floating-point CDF/CCDF calculation.
*/
package(mir.stat) @safe pure nothrow @nogc
bool binomialExactQuantileReached(T)(size_t k, size_t n, T p, T q,
    out bool supported, bool complement = false)
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.integer: BigInt;
    import mir.stat.distribution.internal.fp_probability: splitBinaryProbability;

    enum maxBits = 8192;
    alias Integer = BigInt!(2 * maxBits / 64);
    supported = false;
    static if (T.mant_dig > 64) {
        return false;
    } else {
        static Integer power(Integer value, size_t exponent) {
            Integer result = Integer(1);
            while (exponent) {
                if (exponent & 1)
                    result *= value;
                exponent >>= 1;
                if (exponent)
                    value *= value;
            }
            return result;
        }

        int b, qExponent;
        auto a = splitBinaryProbability(p, b);
        auto qNumerator = splitBinaryProbability(q, qExponent);
        if (b <= 0 || b > maxBits || n > maxBits / cast(uint)b || qExponent > maxBits)
            return false;
        supported = true;

        Integer failureNumerator = Integer(1);
        failureNumerator <<= b;
        auto numerator = BigInt!1(a);
        failureNumerator -= numerator; // 1-p = (2^b-a) / 2^b.
        Integer term = power(failureNumerator, n);
        Integer sum = Integer(0);
        foreach (j; 0 .. k + 1) {
            sum += term;
            if (j < k) {
                // Adjacent binomial numerators: C(n,j) * a^j * (2^b-a)^(n-j).
                // Both divisions are exact, including division by j+1 first.
                term *= n - j;
                term *= UInt!64(a);
                term /= cast(uint)(j + 1);
                // Scalar division leaves leading zero limbs in the buffer.
                term.normalize;
                term /= failureNumerator;
            }
        }
        Integer target = Integer(qNumerator);
        // Negative-binomial CDFs are binomial upper tails. Form 1-q in
        // integer arithmetic rather than rounding away a tiny query.
        if (complement) {
            Integer one = Integer(1);
            one <<= qExponent;
            one -= target;
            target = one;
        }
        const int exponent = cast(int)n * b;
        if (qExponent > exponent)
            sum <<= qExponent - exponent;
        else
            target <<= exponent - qExponent;
        return complement ? sum <= target : sum >= target;
    }
}

private @safe pure nothrow @nogc
bool binomialQuantileReached(T)(size_t k, size_t n, T p, T q, bool upper, T value)
{
    import std.math: abs;

    const T target = upper ? 1 - q : q;
    // A conservative screen for close comparisons, not a tolerance that changes
    // the quantile inequality. Exact equality belongs to the lower integer.
    // Subnormal tails have less relative precision. Adding min_normal supplies
    // an absolute allowance based on the smallest subnormal spacing, so rounding
    // cannot erase the screen precisely where an exact comparison is needed.
    if (n <= 8192 && abs(value - target) <=
        128 * (n + 1) * T.epsilon * (abs(value) + target + T.min_normal)) {
        bool supported;
        const bool reached = binomialExactQuantileReached(k, n, p, q, supported);
        if (supported)
            return reached;
        return upper
            ? binomialCCDF(k, n, cast(real)p) <= 1 - cast(real)q
            : binomialCDF(k, n, cast(real)p) >= q;
    }
    return upper ? value <= target : value >= target;
}

/// Outcome of $(LREF binomialInvCDFChecked).
enum BinomialInverseStatus
{
    /// The exact comparison exceeds a work limit. The count field is unused.
    workLimit,
    /// The count satisfies the quantile or endpoint convention.
    found,
}

/// Read count when status is found. Default initialization denotes an unresolved query.
struct BinomialInverseResult
{
    /// Outcome of the query.
    BinomialInverseStatus status = BinomialInverseStatus.workLimit;
    /// Quantile or endpoint value when found.
    size_t count;
}

/++
Computes a checked binomial inverse CDF for represented Fp probabilities.
For an interior query, returns the least count whose exact CDF reaches $(D q).
Cumulative integer weights are compared before any probability is rounded.

Params:
    q = finite cumulative probability in [0,1]
    n = number of trials
    p = finite success probability in [0,1], with the same Fp width as q
    maxTerms = maximum number of masses visited (default 256, ceiling 1024)
    maxScale = maximum exponent of the common power-of-two denominator
        (default 16384, ceiling 65536)

Returns:
    Returns zero when q is zero, p is zero, or n is zero. Otherwise q equal to
    one or p equal to one returns n. These cases ignore the work budgets.

    At p=q=1/2, returns n/2 (rounded down) by symmetry, ignoring the budgets.

    Two endpoint comparisons also ignore the budgets. When 1-p is a power
    of two, q at or below (1-p)^n selects zero. When p is a power of two,
    q equal to 1-p^n selects n-1 and q above it selects n.

    Other queries use the same denominator budget as $(LREF binomialTailsChecked).
    The search starts at zero for q at most one half, and at n otherwise.
    If the denominator exceeds its limit, or the selected search cannot resolve
    the count within the term budget, returns $(D workLimit). Increasing either
    budget up to its ceiling may resolve the query. The integer workspace is
    allocated on the stack.
+/
@safe pure nothrow @nogc
BinomialInverseResult binomialInvCDFChecked(uint bits)(
    Fp!bits q, size_t n, Fp!bits p, size_t maxTerms = 256, size_t maxScale = 16384)
    in (fpProbabilityValid(q), "q must be a finite probability in [0,1]")
    in (fpProbabilityValid(p), "p must be a finite probability in [0,1]")
{
    import mir.stat.distribution.internal.fp_binomial_tails: exactBinomialInverse;
    return exactBinomialInverse(q, n, p, maxTerms, maxScale);
}

/// An exact CDF jump and the next represented probability select different counts.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    const q = T(0.75);
    T above = q;
    above.coefficient += UInt!64(1);
    const tie = binomialInvCDFChecked(q, 2, T(0.5));
    const next = binomialInvCDFChecked(above, 2, T(0.5));
    assert(tie.status == BinomialInverseStatus.found && tie.count == 1);
    assert(next.status == BinomialInverseStatus.found && next.count == 2);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    alias S = BinomialInverseStatus;
    alias R = BinomialInverseResult;
    alias evaluate = binomialInvCDFChecked!64;
    assert(R.init.status == S.workLimit);
    assert(evaluate(T(0), size_t.max, T(1), 0, 0) == R(S.found, 0));
    assert(evaluate(T(1), size_t.max, T(0), 0, 0) == R(S.found, 0));
    assert(evaluate(T(1), 0, T(1), 0, 0) == R(S.found, 0));
    assert(evaluate(T(1), size_t.max, T(0.5), 0, 0) == R(S.found, size_t.max));
    assert(evaluate(T(0.25), size_t.max, T(1), 0, 0) == R(S.found, size_t.max));
    assert(evaluate(T(0.375), 4, T(0.5), 2).status == S.workLimit);
    assert(evaluate(T(0.375), 4, T(0.5), 3) == R(S.found, 2));
    assert(evaluate(T(0.75), 4, T(0.5), 1).status == S.workLimit);
    assert(evaluate(T(0.75), 4, T(0.5), 2) == R(S.found, 3));
    assert(evaluate(T(0.375), 2, T(0.5), 0).status == S.workLimit);
    assert(evaluate(T(0.375), 2, T(0.5), 2, 1).status == S.workLimit);
    assert(evaluate(T(0.5), 2, T(false, -8, UInt!64(128)), 2, 2) == R(S.found, 1));
    const tiny = T(false, long.min, UInt!64(1));
    assert(evaluate(tiny, 2, T(0.5), 1) == R(S.found, 0));
    assert(evaluate(T(0.5), 2, tiny, size_t.max, size_t.max).status == S.workLimit);
    // The term ceiling still applies when the caller supplies size_t.max.
    assert(evaluate(T(false, -64, UInt!64((1UL << 63) + 1)), 2048, T(0.5), size_t.max, size_t.max).status == S.workLimit);
    assert(evaluate(T(0.5), 2047, T(0.5), 1024) == R(S.found, 1023));
    // The rounded CDF equals q, but the exact CDF lies just below it.
    T p = T(0.5);
    p.coefficient += UInt!64(1);
    T q = T(0.75);
    q.coefficient -= UInt!64(1);
    assert(binomialTailsChecked(1, 2, p).cdf == q);
    assert(evaluate(q, 2, p) == R(S.found, 2));
    auto firstMass = T(1);
    firstMass.exponent -= 200000;
    const rawThreeQuarters = T(false, -4, UInt!64(12));
    assert(evaluate(firstMass, 100000, rawThreeQuarters, 0, 0) == R(S.found, 0));
    auto next = firstMass;
    next.coefficient += UInt!64(1);
    assert(evaluate(next, 100000, rawThreeQuarters, 0, 0).status == S.workLimit);
    assert(evaluate(T(0.5), 4, T(0.125), 0, 0).status == S.workLimit);

    const lastBoundary = T(false, -4, UInt!64(15));
    assert(evaluate(lastBoundary, 2, T(0.25), 0, 0) == R(S.found, 1));
    auto aboveLast = T(0.9375);
    aboveLast.coefficient += UInt!64(1);
    assert(evaluate(aboveLast, 2, T(0.25), 0, 0) == R(S.found, 2));
    const predecessor = T(false, -64, UInt!64(ulong.max));
    assert(evaluate(predecessor, 64, T(0.5), 0, 0) == R(S.found, 63));
    assert(evaluate(predecessor, 65, T(0.5), 0, 0).status == S.workLimit);
    static if (size_t.sizeof == 8) {
        const atFloor = size_t(1) << 62;
        assert(evaluate(tiny, atFloor, rawThreeQuarters, 0, 0) == R(S.found, 0));
        assert(evaluate(tiny, atFloor + 1, rawThreeQuarters, 0, 0).status == S.workLimit);
    }

    // Exercise each larger workspace at the second cumulative mass.
    foreach (n; [4097, 16385]) {
        const query = T(false, -cast(long)n, UInt!64(n + 1));
        assert(evaluate(query, n, T(0.5), 2, n) == R(S.found, 1));
        assert(evaluate(query, n, T(0.5), 2, n-1).status == S.workLimit);
    }
}


private
@safe pure nothrow @nogc
size_t binomialInvCDFImpl(T, BinomialAlgo binomialAlgo)(const T q, const size_t n, const T p)
    if (isFloatingPoint!T && binomialAlgo == BinomialAlgo.direct)
    in (q >= 0, "q must be greater than or equal to 0")
    in (q <= 1, "q must be less than or equal to 1")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import std.math: abs;

    if (q == 0 || p == 0 || n == 0) {
        return 0;
    } else if (q == 1 || p == 1) {
        return n;
    }

    static if (is(T == float))
        alias F = double;
    else
        alias F = T;
    const F probability = p;
    const F quantile = q;
    const bool upper = q > 0.5;
    const F target = upper ? 1 - quantile : quantile;
    bool reached(size_t k, F value) {
        return binomialQuantileReached(k, n, probability, quantile, upper, value);
    }
    F evaluate(size_t k) {
        return upper ? binomialCCDF(k, n, probability) : binomialCDF(k, n, probability);
    }

    // Short distributions need only one endpoint mass and an adjacent-mass
    // recurrence. Do not seed it with an underflowed or subnormal probability.
    if (n <= 64) {
        size_t k = upper ? n : 0;
        F term = binomialPMF(k, n, probability);
        if (term >= F.min_normal) {
            F sum = upper ? 0 : term;
            if (upper) {
                while (k > 0) {
                    const F next = sum + term;
                    if (!reached(k - 1, next))
                        return k;
                    sum = next;
                    term *= cast(F)k / (n - k + 1) * ((1 - probability) / probability);
                    --k;
                }
            } else {
                while (k < n && !reached(k, sum)) {
                    term *= cast(F)(n - k) / (k + 1) * (probability / (1 - probability));
                    sum += term;
                    ++k;
                }
            }
            return k;
        }
    }

    size_t guess = p > 0.5 ? n : 0;
    if ((n > 20 && (probability > 0.25 && probability < 0.75)) ||
        (n * probability > 9 * (1 - probability) && n * (1 - probability) > 9 * probability) ||
        (n * probability >= 5 && n * (1 - probability) >= 5)) {
        guess = binomialInvCDFImpl!(F, BinomialAlgo.approxNormalContinuityCorrection)(quantile, n, probability);
    } else if ((n >= 20 && probability <= 0.05) ||
               (n >= 100 && n * probability <= 10)) {
        guess = binomialInvCDFImpl!(F, BinomialAlgo.approxPoisson, PoissonAlgo.approxNormalContinuityCorrection)(quantile, n, probability);
    }
    F value = evaluate(guess);
    if (reached(guess, value)) {
        while (guess > 0) {
            const F mass = binomialPMF(guess, n, probability);
            F next = upper ? value + mass : value - mass;
            // Re-evaluate after substantial cancellation or a close comparison
            // instead of propagating subtraction error through later steps.
            if (next < value * 0.5 || abs(next - target) <= 64 * F.epsilon * (abs(value) + mass + target))
                next = evaluate(guess - 1);
            if (!reached(guess - 1, next))
                break;
            --guess;
            value = next;
        }
    } else {
        while (guess < n) {
            ++guess;
            const F mass = binomialPMF(guess, n, probability);
            F next = upper ? value - mass : value + mass;
            if (next < value * 0.5 || abs(next - target) <= 64 * F.epsilon * (abs(value) + mass + target))
                next = evaluate(guess);
            value = next;
            if (reached(guess, value))
                break;
        }
    }
    return guess;
}

private
@safe pure nothrow @nogc
size_t binomialInvCDFImpl(T, BinomialAlgo binomialAlgo)(const T q, const size_t n, const T p)
    if (isFloatingPoint!T &&
        (binomialAlgo == BinomialAlgo.approxNormal || 
         binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection))
    in (q >= 0, "q must be greater than or equal to 0")
    in (q <= 1, "q must be less than or equal to 1")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: floor, sqrt;
    import mir.stat.distribution.normal: normalCDF, normalInvCDF;

    T mu = n * p;
    T std = sqrt(mu * (1 - p));

    // Handles case where q is small or large, better than just using probLowerBound = 0 or probUpperBound = 0
    T probLowerBound = 0;
    T probUpperBound = 1;
    T lowerValue = 0;
    T upperValue = n;
    static if (binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection) {
        lowerValue += 0.5;
        upperValue -= 0.5;
    }
    probLowerBound = normalCDF(lowerValue, mu, std);
    probUpperBound = normalCDF(upperValue, mu, std);
    if (q <= probLowerBound) {
        return 0;
    } else if (q >= probUpperBound) {
        return n;
    }

    auto result = normalInvCDF(q, mu, std);
    static if (binomialAlgo == BinomialAlgo.approxNormalContinuityCorrection) {
        result = result - 0.5;
    }
    // Check in floating point before converting: large counts can round up
    // beyond size_t.max, and a negative approximation must not wrap unsigned.
    if (result <= 0)
        return 0;
    if (result >= n)
        return n;
    return cast(size_t) floor(result);
}

private
@safe pure nothrow @nogc
size_t binomialInvCDFImpl(T, BinomialAlgo binomialAlgo, PoissonAlgo poissonAlgo)(const T q, const size_t n, const T p)
    if (isFloatingPoint!T &&
        binomialAlgo == BinomialAlgo.approxPoisson && poissonAlgo != PoissonAlgo.gamma)
    in (q >= 0, "q must be greater than or equal to 0")
    in (q <= 1, "q must be less than or equal to 1")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.stat.distribution.poisson: poissonInvCDF;

    const size_t result = poissonInvCDF!poissonAlgo(q, n * p);
    // A Poisson distribution is unbounded; the binomial support ends at n.
    return result < n ? result : n;
}

/++
Computes the binomial inverse cumulative distribution function (InvCDF).

All algorithms return zero for `q = 0`, `p = 0`, or `n = 0`; otherwise
`q = 1` or `p = 1` returns `n`. Approximate quantiles are limited to `[0, n]`.

The direct algorithm seeks the smallest `k` whose CDF is at least `q`.
Upper-half probabilities are compared using the CCDF
so that subtracting a small tail from one does not lose the comparison.
Close comparisons use exact integer arithmetic when the binary probability
fractions fit a bounded workspace. Outside that bound, the result remains
subject to the accuracy of the floating-point tail calculation.

Additional algorithms may be provided for calculating InvCDF that allow trading off
time and accuracy. If `approxPoisson` is provided, the default is
`PoissonAlgo.direct`, which is different from `binomialPMF` and `binomialCDF`
`PoissonAlgo.gamma` is not supported.

Zero queries and the point mass at zero take precedence over upper-endpoint
returns, for every algorithm choice. A zero query returns zero even when
$(D p == 1) puts all mass at $(D n).

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D q == 0), $(D p == 0), or $(D n == 0)) $(TD $(D 0)))
    $(TR $(TD $(D q == 1) with $(D p > 0) and $(D n > 0)) $(TD $(D n)))
    $(TR $(TD $(D p == 1) and $(D q > 0)) $(TD $(D n)))
    $(TR $(TD $(D q < 0), $(D q > 1), or NaN) $(TD Contract violation))
    $(TR $(TD $(D p < 0), $(D p > 1), or NaN) $(TD Contract violation))
)

Params:
    binomialAlgo = algorithm for calculating InvCDF (default: BinomialAlgo.direct)
    poissonAlgo = algorithm for poisson approximation (default: PoissonAlgo.direct)

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
@safe pure nothrow @nogc
template binomialInvCDF(BinomialAlgo binomialAlgo = BinomialAlgo.direct,
                        PoissonAlgo poissonAlgo = PoissonAlgo.direct)
    if (poissonAlgo != PoissonAlgo.gamma)
{
    /++
    Params:
    q = cumulative probability in $(D [0, 1])
    n = number of trials
    p = per-trial success probability in $(D [0, 1])
    +/
    size_t binomialInvCDF(T)(const T q, const size_t n, const T p)
        if (isFloatingPoint!T)
        in (q >= 0, "q must be greater than or equal to 0")
        in (q <= 1, "q must be less than or equal to 1")
        in (p >= 0, "p must be greater than or equal to 0")
        in (p <= 1, "p must be less than or equal to 1")
    {
        static if (binomialAlgo != BinomialAlgo.direct) {
            if (q == 0 || n == 0 || p == 0)
                return 0;
            if (q == 1 || p == 1)
                return n;
        }
        static if (binomialAlgo != BinomialAlgo.approxPoisson)
            return binomialInvCDFImpl!(T, binomialAlgo)(q, n, p);
        else
            return binomialInvCDFImpl!(T, binomialAlgo, poissonAlgo)(q, n, p);
    }
}

/// ditto
@safe pure nothrow @nogc
template binomialInvCDF(string binomialAlgo, string poissonAlgo = "direct")
{
    mixin("alias binomialInvCDF = .binomialInvCDF!(BinomialAlgo." ~ binomialAlgo ~ ", PoissonAlgo." ~ poissonAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(0.15.binomialInvCDF(6, 2.0 / 3) == 3);
    // For large values of `n` with `p` not too extreme, can approximate with normal distribution
    assert(0.5.binomialInvCDF!"approxNormal"(1_000_000, 0.55) == 550_000);
    // Or closer with continuity correction
    assert(0.500401.binomialInvCDF!"approxNormalContinuityCorrection"(1_000_000, 0.55) == 550_000);
    // Poisson approximation is better when `p` is low
    // The Poisson CDF at 10,000 is approximately 0.5026595812190076.
    assert(0.5026595.binomialInvCDF!"approxPoisson"(1_000_000, 0.01) == 10_000);
    assert(0.5026596.binomialInvCDF!"approxPoisson"(1_000_000, 0.01) == 10_001);
}

// test BinomialAlgo.direct
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(0.binomialInvCDF(5, 0.6) == 0);
    assert(1.binomialInvCDF(5, 0.6) == 5);
    for (double x = 0.05; x < 1; x = x + 0.05) {
        size_t value = x.binomialInvCDF(5, 0.6);
        assert(value.binomialCDF(5, 0.6) >= x);
        assert((value - 1).binomialCDF(5, 0.6) < x);
    }
}

// Degenerate distributions and bounded searches at the support endpoints.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double, real)) {{
        foreach (n; [size_t(0), size_t(20), size_t.max]) {
            assert(binomialInvCDF(T(0.5), n, T(0)) == 0);
            assert(binomialInvCDF(T(1), n, T(0)) == 0);
            assert(binomialInvCDF(T(0), n, T(1)) == 0);
            assert(binomialInvCDF(T(0.5), n, T(1)) == n);
            assert(binomialInvCDF(T(1), n, T(1)) == n);
        }
        assert(binomialInvCDF(T(0.5), 0, T(0.5)) == 0);
        assert(binomialInvCDF(T(1), 100, T(0.5)) == 100);
        // The endpoint mass used by the short recurrence underflows here.
        assert(binomialInvCDF(T(0.9), 64, T(1e-8L)) == 0);
        assert(binomialInvCDF(T(0.1), 64, T(1) - T(1e-8L)) == 64);
    }}
}

// Exact ties belong to the lower integer, rather than the next observation.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown, nextUp;
    import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double, real)) {{
        // Binomial(5, 1/4) has exact CDF numerators over 4^5 = 1024.
        // These references come from integer binomial coefficients, not CDF().
        foreach (k, numerator; [243, 648, 918, 1008, 1023]) {
            const T q = T(numerator) / 1024;
            assert(binomialInvCDF(nextDown(q), 5, T(0.25)) == k);
            assert(binomialInvCDF(q, 5, T(0.25)) == k);
            assert(binomialInvCDF(nextUp(q), 5, T(0.25)) == k + 1);
        }
        // Symmetry gives an exact half at the middle of odd-sized support.
        // Check both sides of the short-distribution cutoff.
        foreach (n; [size_t(63), size_t(65)]) {
            assert(binomialInvCDF(nextDown(T(0.5)), n, T(0.5)) == n / 2);
            assert(binomialInvCDF(T(0.5), n, T(0.5)) == n / 2);
            assert(binomialInvCDF(nextUp(T(0.5)), n, T(0.5)) == n / 2 + 1);
        }
    }}
}

// Tiny upper tails must not be reconstructed by subtracting a rounded CDF.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown;

    // For Binomial(64, 1/2), P(X>61)=2081/2^64 and P(X>62)=65/2^64.
    // The target tail is 2^-53, between these two exact probabilities.
    assert(binomialInvCDF(nextDown(1.0), 64, 0.5) == 62);
    // Independently checked by summing masses with 100-decimal precision for
    // the exact binary value of 0.01f. The old search could step past n.
    assert(binomialInvCDF(nextDown(1.0f), 200, 0.01f) == 13);
}

// Subnormal lower tails still distinguish queries on either side of a CDF step.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown, nextUp;

    // Exact integer sums of binomial coefficients over 2^1500 put CDF(79)
    // strictly between nextDown(q) and q, and CDF(80) above nextUp(q).
    // A purely relative comparison screen could underflow and return 79 for q.
    const double q = 0x0.0000000010cbep-1022;
    assert(binomialInvCDF(nextDown(q), 1500, 0.5) == 79);
    assert(binomialInvCDF(q, 1500, 0.5) == 80);
    assert(binomialInvCDF(nextUp(q), 1500, 0.5) == 80);
}

// Exact comparisons have a fixed arithmetic budget and never silently truncate.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown, nextUp;

    bool supported;
    // For p = 1/2 + 2^-53, P(X <= 1) in two trials is
    // 3/4 - 2^-53 - 2^-106, just below the first double below 3/4.
    const p = nextUp(0.5);
    const q = nextDown(0.75);
    assert(!binomialExactQuantileReached(1, 2, p, q, supported));
    assert(supported);
    assert(binomialExactQuantileReached(1, 2, p, nextDown(q), supported));
    assert(supported);
    assert(!binomialExactQuantileReached(0, 8192, 0.5, 0.5, supported));
    assert(supported);
    assert(!binomialExactQuantileReached(0, 8193, 0.5, 0.5, supported));
    assert(!supported);
    // A probability with a long binary denominator can exceed the same budget
    // with far fewer trials. The ordinary floating-point comparison remains.
    assert(!binomialExactQuantileReached(60, 200, 0.3, 0.5, supported));
    assert(!supported);
    assert(binomialInvCDF(0.5, 200, 0.3) == 60);
    // For the exact double value of p=0.3, a 100-decimal reference gives
    // CDF(60) = 0.5348091761606989177271863599018766395... .
    // Nearby queries exercise the floating-point fallback outside the budget.
    assert(binomialInvCDF(0.5348091761606, 200, 0.3) == 60);
    assert(binomialInvCDF(0.5348091761608, 200, 0.3) == 61);
    // The lower-half fallback must distinguish either side of CDF(59) too:
    // 0.4733474593659296238141304129738303866... for the same binary p.
    assert(binomialInvCDF(0.4733474593658, 200, 0.3) == 59);
    assert(binomialInvCDF(0.4733474593660, 200, 0.3) == 60);
}

// A skewed distribution can start at n and require several downward steps.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    // Exact rational binomial sums for the binary double p=0.95 establish
    // these quantiles. Exercise both lower-CDF and upper-CCDF searches.
    assert(binomialInvCDF(0.1, 65, 0.95) == 59);
    assert(binomialInvCDF(0.6, 65, 0.95) == 62);
}

// test Binomial.direct, alternate guess paths
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    static immutable int[] ns =    [  25,  37,  34,    25,     25,   105];
    static immutable double[] ps = [0.55, 0.2, 0.15, 0.05, 1.0e-8, 0.025];

    size_t value;
    for (size_t i; i < 6; i++) {
        for (double x = 0.05; x < 1; x = x + 0.05) {
            value = x.binomialInvCDF(ns[i], ps[i]);
            assert(value.binomialCDF(ns[i], ps[i]) >= x);
            if (value > 1)
                assert((value - 1).binomialCDF(ns[i], ps[i]) < x);
        }
    }
}

// test Binomial.direct, detailed alternate guess paths
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    static immutable int[] ns =    [  25,  37,  34,    25,     25,   105];
    static immutable double[] ps = [0.55, 0.2, 0.15, 0.05, 1.0e-8, 0.025];

    size_t value;
    for (size_t i; i < 6; i++) {
        for (double x = 0.01; x < 1; x = x + 0.01) {
            value = x.binomialInvCDF(ns[i], ps[i]);
            assert(value.binomialCDF(ns[i], ps[i]) >= x);
            if (value > 1)
                assert((value - 1).binomialCDF(ns[i], ps[i]) < x);
        }
    }
}

// test Binomial.approxNormal / approxNormalContinuityCorrection
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: floor, sqrt;
    import mir.stat.distribution.normal: normalInvCDF;

    assert(0.binomialInvCDF!"approxNormal"(1000, 0.55) == 0);
    assert(0.binomialInvCDF!"approxNormalContinuityCorrection"(1000, 0.55) == 0);
    assert(1.binomialInvCDF!"approxNormal"(1000, 0.55) == 1_000);
    assert(1.binomialInvCDF!"approxNormalContinuityCorrection"(1000, 0.55) == 1_000);
    double checkValue;
    for (double x = 0.05; x < 1; x = x + 0.05) {
        checkValue = normalInvCDF(x, 1_000 * 0.55, sqrt(1000 * 0.55 * 0.45));
        assert(x.binomialInvCDF!"approxNormal"(1_000, 0.55) == floor(checkValue));
        assert(x.binomialInvCDF!"approxNormalContinuityCorrection"(1_000, 0.55) == floor(checkValue - 0.5));
    }
}

// Approximation choices preserve point masses and the finite binomial support.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: nextDown;

    static foreach (T; AliasSeq!(float, double, real)) {{
        static foreach (algo; ["approxNormal", "approxNormalContinuityCorrection", "approxPoisson"]) {{
            assert(binomialPMF!algo(0, 0, T(0.3)) == 1);
            assert(binomialCDF!algo(0, 0, T(0.3)) == 1);
            assert(binomialCCDF!algo(0, 0, T(0.3)) == 0);
            assert(binomialInvCDF!algo(T(0.5), 0, T(0.3)) == 0);
            foreach (n; [size_t(5), size_t.max]) {
                assert(binomialPMF!algo(0, n, T(0)) == 1);
                assert(binomialPMF!algo(1, n, T(0)) == 0);
                assert(binomialPMF!algo(n, n, T(1)) == 1);
                assert(binomialPMF!algo(n - 1, n, T(1)) == 0);
                assert(binomialCDF!algo(0, n, T(0)) == 1);
                assert(binomialCDF!algo(n - 1, n, T(1)) == 0);
                assert(binomialCCDF!algo(0, n, T(0)) == 0);
                assert(binomialCCDF!algo(n - 1, n, T(1)) == 1);
                foreach (p; [T(0), T(0.25), T(1)]) {
                    assert(binomialCDF!algo(n, n, p) == 1);
                    assert(binomialCCDF!algo(n, n, p) == 0);
                    assert(binomialInvCDF!algo(T(0), n, p) == 0);
                }
                assert(binomialInvCDF!algo(T(1), n, T(0.25)) == n);
                assert(binomialInvCDF!algo(T(1), n, T(0)) == 0);
                assert(binomialInvCDF!algo(T(0.5), n, T(0)) == 0);
                assert(binomialInvCDF!algo(T(0.5), n, T(1)) == n);
            }
            assert(binomialInvCDF!algo(nextDown(T(1)), 20, T(0.25)) <= 20);
        }}
    }}
}

// Rounding near the normal lower cutoff must not wrap a negative count.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextUp, sqrt;
    import std.meta: AliasSeq;
    import mir.stat.distribution.normal: normalCDF;

    static foreach (T; AliasSeq!(float, double, real)) {{
        static foreach (algo; ["approxNormal", "approxNormalContinuityCorrection"]) {{
            foreach (n; [size_t(2), size_t(5)]) {
                foreach (p; [T(0.25), T(0.5), T(0.75)]) {
                    const T lower = algo == "approxNormal" ? 0 : 0.5;
                    const T q = nextUp(normalCDF(lower, n * p, sqrt(n * p * (1 - p))));
                    // Just above this cutoff, the continuous result (after
                    // continuity correction, if any) is near zero: floor to 0.
                    assert(binomialInvCDF!algo(q, n, p) == 0);
                }
            }
        }}
    }}
    // Here the lower-cutoff CDF underflows to zero. The normal quantile of
    // the smallest positive double is still negative and must be clipped.
    assert(binomialInvCDF!"approxNormal"(nextUp(0.0), 1000, 0.5) == 0);
    assert(binomialInvCDF!"approxNormalContinuityCorrection"(nextUp(0.0), 1000, 0.5) == 0);
    // A small positive query below a nonzero lower cutoff also returns zero.
    assert(binomialInvCDF!"approxNormal"(0.01, 2, 0.25) == 0);
    assert(binomialInvCDF!"approxNormalContinuityCorrection"(0.01, 2, 0.25) == 0);
}

// A query below the normal upper cutoff can still round back to that endpoint.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown, sqrt;
    import std.meta: AliasSeq;
    import mir.stat.distribution.normal: normalCDF;

    static foreach (T; AliasSeq!(float, double, real)) {{
        const T p = T(0.99);
        const T mu = 2 * p;
        const T deviation = sqrt(mu * (1 - p));
        const T q = nextDown(normalCDF(T(2), mu, deviation));
        const size_t result = binomialInvCDF!"approxNormal"(q, 2, p);
        // The continuous quantile is just below 2. Depending on rounding,
        // flooring gives 1 or the endpoint guard returns 2.
        assert(result == 1 || result == 2);
    }}
}

// The Poisson sub-algorithm must not change endpoint handling or return k > n.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown;

    static foreach (algo; ["direct", "gamma", "approxNormal", "approxNormalContinuityCorrection"]) {
        assert(binomialPMF!("approxPoisson", algo)(0, 20, 0.0) == 1);
        assert(binomialCDF!("approxPoisson", algo)(0, 20, 0.0) == 1);
        assert(binomialCCDF!("approxPoisson", algo)(0, 20, 0.0) == 0);
        static if (algo != "gamma") {
            assert(binomialInvCDF!("approxPoisson", algo)(0.5, 20, 0.0) == 0);
            assert(binomialInvCDF!("approxPoisson", algo)(1.0, 20, 0.25) == 20);
            assert(binomialInvCDF!("approxPoisson", algo)(nextDown(1.0), 20, 0.25) == 20);
        }
    }
}

// test Binomial.approxPoisson
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.distribution.poisson: poissonInvCDF;

    assert(0.binomialInvCDF!"approxPoisson"(20, 0.25) == 0);
    for (double x = 0.05; x < 1; x = x + 0.05) {
        assert(x.binomialInvCDF!"approxPoisson"(20, 0.25) == poissonInvCDF(x, 20 * 0.25));
        assert(x.binomialInvCDF!("approxPoisson", "approxNormalContinuityCorrection")(1_000, 0.55) == poissonInvCDF!"approxNormalContinuityCorrection"(x, 1000 * 0.55));
    }
}

/// Count successes in a fixed number of trials and distinguish the two tails.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    assert(binomialPMF(1, 2, 0.5) == 0.5);
    assert(approxEqual(binomialCDF(1, 2, 0.5), 0.75));
    assert(approxEqual(binomialCCDF(1, 2, 0.5), 0.25));
    assert(binomialInvCDF(0.75, 2, 0.5) == 1);
    assert(binomialInvCDF(0.0, 2, 1.0) == 0);
    assert(binomialInvCDF(1.0, 2, 1.0) == 2);
}

/++
Computes the binomial log probability mass function (LPMF).

Large counts use a centered calculation to avoid cancellation near the mode.
Counts retain their full `size_t` width, including near either endpoint.

The $(D Fp) overload returns the same Fp type. It combines guarded logarithms,
Stirling corrections, and a centered deviance series without converting through
hardware floating point. Endpoint logs retain a separate exponent until final
rounding, preserving tiny values of $(D n * log(1-p)). This is guarded evaluation,
not a universal correctly-rounded guarantee.

Returns the natural logarithm of $(D P(X == k)).

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D n == 0) (so $(D k == 0))) $(TD $(D 0)))
    $(TR $(TD $(D p == 0)) $(TD $(D 0) at $(D k == 0); otherwise negative infinity))
    $(TR $(TD $(D p == 1)) $(TD $(D 0) at $(D k == n); otherwise negative infinity))
    $(TR $(TD $(D k > n)) $(TD Contract violation))
    $(TR $(TD $(D p < 0), $(D p > 1), or NaN) $(TD Contract violation))
)

Params:
    k = value to evaluate LPMF (e.g. number of "heads")
    n = number of trials
    p = per-trial success probability in $(D [0, 1])

See_also:
    $(LINK2 https://en.wikipedia.org/wiki/Binomial_distribution, Binomial Distribution)
+/
T binomialLPMF(T)(const size_t k, const size_t n, const T p)
    if (isFloatingPoint!T)
    in (k <= n, "k must be less than or equal to n")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.internal.xlogy: xlogy, xlog1py;
    import mir.math.internal.log_binomial: logBinomialCoefficient;

    // Keep the existing result-type arithmetic for ordinary small counts.
    if (n <= 64)
        return logBinomialCoefficient(n, cast(const uint) k)
            + xlogy(k, p) + xlog1py((n - k), -p);
    return cast(T) binomialLogMass(k, n, cast(real) p);
}

/// ditto
@safe pure nothrow @nogc
T binomialLPMF(T)(const size_t k, const size_t n, const T p)
    if (is(T == Fp!bits, uint bits))
    in (k <= n, "k must be less than or equal to n")
    in (fpProbabilityValid(p), "p must be a finite probability in [0, 1]")
{
    import mir.stat.distribution.internal.fp_probability: fpProbabilityLess;
    if (!n) return T(0);
    if (!p.coefficient) return T(k ? -double.infinity : 0);
    if (!fpProbabilityLess(p,T(1))) return T(k == n ? 0 : -double.infinity);
    enum bits = typeof(T.init.coefficient).sizeof * 8;
    if (!k || k == n)
    {
        import mir.stat.distribution.internal.fp_probability_log: ProbabilityLog;
        alias L = ProbabilityLog!bits;
        // Keep the exponent separate so tiny log(1-p) survives multiplication
        // by the full count, including when p is an Fp subnormal.
        auto logarithm = k ? L.probability(p) : L.complement(p);
        logarithm = logarithm.multiply(L.S.from(Fp!(bits + 192)(n)));
        const top = bits - p.coefficient.ctlz;
        if (!k && p.exponent <= -cast(long)bits - 256 - top)
        {
            // Here the log helper returns p, but -log(1-p) is strictly
            // greater. The exact n*p product needs at most bits+64 bits,
            // leaving at least 128 zero low bits in the working fraction.
            // One sticky bit breaks output midpoints upward without moving
            // a non-midpoint across a rounding boundary, even at long.min.
            logarithm.fraction.coefficient += 1;
        }
        auto result = logarithm.finish!bits;
        result.sign = true;
        return result;
    }
    import mir.stat.distribution.internal.fp_binomial_log: BinomialLog;
    return BinomialLog!bits.mass(k,n,p);
}

/// Preserve tiny endpoint logs without rounding the complement to one.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    auto p = Fp!128(1);
    p.exponent -= 2000;
    const value = binomialLPMF(1,2,p);
    assert(value.sign && value.exponent != long.max);
    // At this scale log((1-p)^2) rounds to -2*p.
    auto expected = p;
    ++expected.exponent;
    expected.sign = true;
    assert(binomialLPMF(0,2,p) == expected);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual, exp;

    for (size_t i; i <= 5; i++) {
        assert(i.binomialLPMF(5, 0.5).exp.approxEqual(binomialPMF(i, 5, 0.5)));
        assert(i.binomialLPMF(5, 0.75).exp.approxEqual(binomialPMF(i, 5, 0.75)));
    }
}

// Check centered log masses, helper transitions, and full-width observation counts.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual, exp;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        assert(approxEqual(binomialLPMF(31, 65, T(0.5)),
            T(-2.385031079372598900724141513641103501569L), 128 * T.epsilon, T(0)));
        assert(approxEqual(binomialLPMF(32, 65, T(0.5)),
            T(-2.324406457556164058143535381600683238283L), 64 * T.epsilon, T(0)));
        assert(approxEqual(binomialLPMF(1000, 2000, T(0.5)),
            T(-4.026367582410560281327866338545531330554L), 64 * T.epsilon, T(0)));
        foreach (p; [T(0.125), T(0.25), T(0.5), T(0.75), T(0.875)])
        {
            assert(approxEqual(binomialLPMF(32, 64, p), binomialLPMF(32, 64, 1-p),
                128 * T.epsilon, T(0)));
            assert(approxEqual(exp(binomialLPMF(32, 65, p)), binomialPMF(32, 65, p),
                128 * T.epsilon, T(0)));
        }
        assert(binomialLPMF(0, size_t.max, T(0)) == 0);
        assert(binomialLPMF(size_t.max, size_t.max, T(1)) == 0);
        assert(binomialLPMF(1, size_t.max, T(0)) == -T.infinity);
        assert(binomialLPMF(0, size_t.max, T(1)) == -T.infinity);
    }}
    static if (size_t.sizeof == 8)
    {
        // The probability is the exact binary double used for the reference.
        const double p = 0.99999999883584678173065185546875;
        assert(approxEqual(binomialLPMF(4_294_967_296UL, 4_294_967_301UL, p),
            -1.740302180029467515858762710331235197724, 128 * double.epsilon, 0.0));
        assert(approxEqual(binomialLPMF(500_000_000_000UL, 1_000_000_000_000UL, 0.5),
            -14.04130191060925153647104634305362631735, 32 * double.epsilon, 0.0));
    }
}

/// Accurate values for large values of `n`
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc
unittest
{
    import mir.bignum.fp: Fp, fp_log;
    import mir.math.common: approxEqual;

    assert(1.binomialLPMF(1_000_000, 0.75).approxEqual(fp_binomialPMF(1, 1_000_000, Fp!128(0.75)).fp_log!double));
}

// more values to test
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc
unittest
{
    import mir.bignum.fp: Fp, fp_log;
    import mir.math.common: approxEqual;

    enum size_t val = 1_000_000;

    assert(0.binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(0, val + 5, Fp!128(0.75)).fp_log!double));
    assert(1.binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(1, val + 5, Fp!128(0.75)).fp_log!double));
    assert(2.binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(2, val + 5, Fp!128(0.75)).fp_log!double));
    assert(5.binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(5, val + 5, Fp!128(0.75)).fp_log!double));
    assert((val / 2).binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(val / 2, val + 5, Fp!128(0.75)).fp_log!double));
    assert((val - 5).binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(val - 5, val + 5, Fp!128(0.75)).fp_log!double));
    assert((val - 2).binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(val - 2, val + 5, Fp!128(0.75)).fp_log!double));
    assert((val - 1).binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(val - 1, val + 5, Fp!128(0.75)).fp_log!double));
    assert((val - 0).binomialLPMF(val + 5, 0.75).approxEqual(fp_binomialPMF(val, val + 5, Fp!128(0.75)).fp_log!double));
}

// Direct tails: degenerate distributions, cancellation, and recurrence boundaries.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import std.math: abs;

    static foreach (T; AliasSeq!(float, double, real)) {{
        foreach (n; [size_t(0), size_t(10), size_t.max]) {
            assert(binomialCDF(n, n, T(0)) == 1);
            assert(binomialCCDF(n, n, T(1)) == 0);
            if (n != 0) {
                assert(binomialCDF(n - 1, n, T(0)) == 1);
                assert(binomialCCDF(n - 1, n, T(0)) == 0);
                assert(binomialCDF(n - 1, n, T(1)) == 0);
                assert(binomialCCDF(n - 1, n, T(1)) == 1);
            }
        }
        const T tiny = T(1e-20L);
        // The quadratic correction is negligible at this input precision.
        assert(abs(binomialCCDF(0, 10, tiny) / (10 * tiny) - 1) < 16 * T.epsilon);
        assert(abs(binomialCCDF(1, 10, tiny) / (45 * tiny * tiny) - 1) <
            (is(T == float) ? T(1e-4) : T(1e-13)));

        // Check bounds, monotonicity, and complement agreement across n=64/65.
        const T tolerance = is(T == float) ? T(2e-6) : T(2e-13);
        foreach (n; [size_t(64), size_t(65)]) {
            T previous = 0;
            foreach (k; 0 .. n + 1) {
                const T c = binomialCDF(k, n, T(0.25));
                const T s = binomialCCDF(k, n, T(0.25));
                assert(c >= 0 && c <= 1 && s >= 0 && s <= 1);
                assert(c + tolerance >= previous);
                assert(abs(c + s - 1) <= tolerance);
                previous = c;
            }
        }
        // Independent finite binomial sums evaluated with mpmath at 100 digits.
        assert(abs(binomialCCDF(32, 64, T(0.25)) /
            T(0.00000458614953167524842111188594734398354L) - 1) < tolerance);
        assert(abs(binomialCCDF(32, 65, T(0.25)) /
            T(0.00000708105513203867121233649993116407543L) - 1) < tolerance);
        assert(abs(binomialCDF(31, 64, T(0.75)) /
            T(0.00000458614953167524842111188594734398354L) - 1) < tolerance);
        // The old reflected calculation loses this small upper tail.
        assert(abs(binomialCCDF(1, 65, tiny) / (2080 * tiny * tiny) - 1) <
            (is(T == float) ? T(1e-4) : T(1e-12)));
    }}
    // A large, sparse distribution should not require traversing n masses.
    assert(abs(binomialCCDF(1, 1_000_000, 1e-20) / 4.999995e-29 - 1) < 1e-12);
    // Only one upper-tail mass is needed, even when n+1 is unrepresentable.
    const double p = 1 - double.epsilon / 2;
    const double expected = binomialPMF(size_t.max, size_t.max, p);
    assert(binomialCCDF(size_t.max - 1, size_t.max, p) == expected);
}
// BEGIN public binomial log references
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    {
        alias T = Fp!64;
        struct Reference { ulong k; ulong n; T p; T value; }
        enum references = [
            Reference(0UL,1UL,T(false,long.min,UInt!64.fromHexString("1")),T(true,long.min,UInt!64.fromHexString("1"))),
            Reference(0UL,1UL,T(false,-2000,UInt!64.fromHexString("1")),T(true,-2063,UInt!64.fromHexString("8000000000000000"))),
            Reference(0UL,1UL,T(false,-1,UInt!64.fromHexString("1")),T(true,-64,UInt!64.fromHexString("b17217f7d1cf79ac"))),
            Reference(0UL,1UL,T(false,-64,UInt!64.fromHexString("ffffffffffffffff")),T(true,-58,UInt!64.fromHexString("b17217f7d1cf79ac"))),
            Reference(0UL,3UL,T(false,long.min,UInt!64.fromHexString("1")),T(true,long.min,UInt!64.fromHexString("3"))),
            Reference(0UL,3UL,T(false,-2000,UInt!64.fromHexString("1")),T(true,-2062,UInt!64.fromHexString("c000000000000000"))),
            Reference(0UL,3UL,T(false,-1,UInt!64.fromHexString("1")),T(true,-62,UInt!64.fromHexString("851591f9dd5b9b41"))),
            Reference(0UL,3UL,T(false,-528,UInt!64.fromHexString("8000000000000003")),T(true,-527,UInt!64.fromHexString("c000000000000005"))),
            Reference(0UL,3UL,T(false,-64,UInt!64.fromHexString("ffffffffffffffff")),T(true,-56,UInt!64.fromHexString("851591f9dd5b9b41"))),
            Reference(0UL,18446744073709551615UL,T(false,long.min,UInt!64.fromHexString("1")),T(true,long.min,UInt!64.fromHexString("ffffffffffffffff"))),
            Reference(0UL,18446744073709551615UL,T(false,-2000,UInt!64.fromHexString("1")),T(true,-2000,UInt!64.fromHexString("ffffffffffffffff"))),
            Reference(0UL,18446744073709551615UL,T(false,-1,UInt!64.fromHexString("1")),T(true,0,UInt!64.fromHexString("b17217f7d1cf79ab"))),
            Reference(0UL,18446744073709551615UL,T(false,-64,UInt!64.fromHexString("ffffffffffffffff")),T(true,6,UInt!64.fromHexString("b17217f7d1cf79ab"))),
            Reference(1UL,1UL,T(false,long.min,UInt!64.fromHexString("1")),T(true,-1,UInt!64.fromHexString("b17217f7d1cf79ac"))),
            Reference(1UL,1UL,T(false,-2000,UInt!64.fromHexString("1")),T(true,-53,UInt!64.fromHexString("ad496b6802e49cd2"))),
            Reference(1UL,1UL,T(false,-1,UInt!64.fromHexString("1")),T(true,-64,UInt!64.fromHexString("b17217f7d1cf79ac"))),
            Reference(1UL,1UL,T(false,-64,UInt!64.fromHexString("ffffffffffffffff")),T(true,-127,UInt!64.fromHexString("8000000000000000"))),
            Reference(1UL,2UL,T(false,-1,UInt!64.fromHexString("1")),T(true,-64,UInt!64.fromHexString("b17217f7d1cf79ac"))),
            Reference(1UL,18446744073709551615UL,T(false,-64,UInt!64.fromHexString("1")),T(true,-64,UInt!64.fromHexString("ffffffffffffffff"))),
            Reference(2UL,7UL,T(false,-3,UInt!64.fromHexString("3")),T(true,-63,UInt!64.fromHexString("a2321bfb31d6bbff"))),
            Reference(3UL,3UL,T(false,long.min,UInt!64.fromHexString("1")),T(true,1,UInt!64.fromHexString("851591f9dd5b9b41"))),
            Reference(3UL,3UL,T(false,-2000,UInt!64.fromHexString("1")),T(true,-51,UInt!64.fromHexString("81f7108e022b759d"))),
            Reference(3UL,3UL,T(false,-1,UInt!64.fromHexString("1")),T(true,-62,UInt!64.fromHexString("851591f9dd5b9b41"))),
            Reference(3UL,3UL,T(false,-64,UInt!64.fromHexString("ffffffffffffffff")),T(true,-126,UInt!64.fromHexString("c000000000000000"))),
            Reference(9223372036854775807UL,18446744073709551614UL,T(false,-1,UInt!64.fromHexString("1")),T(true,-59,UInt!64.fromHexString("b34083aa2c70ab08"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,long.min,UInt!64.fromHexString("1")),T(true,63,UInt!64.fromHexString("b17217f7d1cf79ab"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-2000,UInt!64.fromHexString("1")),T(true,11,UInt!64.fromHexString("ad496b6802e49cd1"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-1,UInt!64.fromHexString("1")),T(true,0,UInt!64.fromHexString("b17217f7d1cf79ab"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-64,UInt!64.fromHexString("ffffffffffffffff")),T(true,-64,UInt!64.fromHexString("ffffffffffffffff"))),
        ];
        foreach (r; references) {
            if (r.n > size_t.max) continue;
            assert(binomialLPMF(cast(size_t)r.k,cast(size_t)r.n,r.p) == r.value);
        }
    }
    {
        alias T = Fp!128;
        struct Reference { ulong k; ulong n; T p; T value; }
        enum references = [
            Reference(0UL,1UL,T(false,long.min,UInt!128.fromHexString("1")),T(true,long.min,UInt!128.fromHexString("1"))),
            Reference(0UL,1UL,T(false,-2000,UInt!128.fromHexString("1")),T(true,-2127,UInt!128.fromHexString("80000000000000000000000000000000"))),
            Reference(0UL,1UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-128,UInt!128.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af"))),
            Reference(0UL,1UL,T(false,-128,UInt!128.fromHexString("ffffffffffffffffffffffffffffffff")),T(true,-121,UInt!128.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af"))),
            Reference(0UL,3UL,T(false,long.min,UInt!128.fromHexString("1")),T(true,long.min,UInt!128.fromHexString("3"))),
            Reference(0UL,3UL,T(false,-2000,UInt!128.fromHexString("1")),T(true,-2126,UInt!128.fromHexString("c0000000000000000000000000000000"))),
            Reference(0UL,3UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-126,UInt!128.fromHexString("851591f9dd5b9b40d76ac6b202f63903"))),
            Reference(0UL,3UL,T(false,-656,UInt!128.fromHexString("80000000000000000000000000000003")),T(true,-655,UInt!128.fromHexString("c0000000000000000000000000000005"))),
            Reference(0UL,3UL,T(false,-128,UInt!128.fromHexString("ffffffffffffffffffffffffffffffff")),T(true,-119,UInt!128.fromHexString("851591f9dd5b9b40d76ac6b202f63903"))),
            Reference(0UL,18446744073709551615UL,T(false,long.min,UInt!128.fromHexString("1")),T(true,long.min,UInt!128.fromHexString("ffffffffffffffff"))),
            Reference(0UL,18446744073709551615UL,T(false,-2000,UInt!128.fromHexString("1")),T(true,-2064,UInt!128.fromHexString("ffffffffffffffff0000000000000000"))),
            Reference(0UL,18446744073709551615UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-64,UInt!128.fromHexString("b17217f7d1cf79ab18719ba032237d03"))),
            Reference(0UL,18446744073709551615UL,T(false,-128,UInt!128.fromHexString("ffffffffffffffffffffffffffffffff")),T(true,-57,UInt!128.fromHexString("b17217f7d1cf79ab18719ba032237d03"))),
            Reference(1UL,1UL,T(false,long.min,UInt!128.fromHexString("1")),T(true,-65,UInt!128.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af"))),
            Reference(1UL,1UL,T(false,-2000,UInt!128.fromHexString("1")),T(true,-117,UInt!128.fromHexString("ad496b6802e49cd1c3285d6273db44e7"))),
            Reference(1UL,1UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-128,UInt!128.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af"))),
            Reference(1UL,1UL,T(false,-128,UInt!128.fromHexString("ffffffffffffffffffffffffffffffff")),T(true,-255,UInt!128.fromHexString("80000000000000000000000000000000"))),
            Reference(1UL,2UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-128,UInt!128.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af"))),
            Reference(1UL,18446744073709551615UL,T(false,-64,UInt!128.fromHexString("1")),T(true,-128,UInt!128.fromHexString("ffffffffffffffff8000000000000000"))),
            Reference(2UL,7UL,T(false,-3,UInt!128.fromHexString("3")),T(true,-127,UInt!128.fromHexString("a2321bfb31d6bbfea7bb219dfc30f61a"))),
            Reference(3UL,3UL,T(false,long.min,UInt!128.fromHexString("1")),T(true,-63,UInt!128.fromHexString("851591f9dd5b9b40d76ac6b202f63903"))),
            Reference(3UL,3UL,T(false,-2000,UInt!128.fromHexString("1")),T(true,-115,UInt!128.fromHexString("81f7108e022b759d525e4609d6e473ad"))),
            Reference(3UL,3UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-126,UInt!128.fromHexString("851591f9dd5b9b40d76ac6b202f63903"))),
            Reference(3UL,3UL,T(false,-128,UInt!128.fromHexString("ffffffffffffffffffffffffffffffff")),T(true,-254,UInt!128.fromHexString("c0000000000000000000000000000000"))),
            Reference(9223372036854775807UL,18446744073709551614UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-123,UInt!128.fromHexString("b34083aa2c70ab080a3a7a7b4df427fb"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,long.min,UInt!128.fromHexString("1")),T(true,-1,UInt!128.fromHexString("b17217f7d1cf79ab18719ba032237d03"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-2000,UInt!128.fromHexString("1")),T(true,-53,UInt!128.fromHexString("ad496b6802e49cd115def1fa70f6a815"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-1,UInt!128.fromHexString("1")),T(true,-64,UInt!128.fromHexString("b17217f7d1cf79ab18719ba032237d03"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-128,UInt!128.fromHexString("ffffffffffffffffffffffffffffffff")),T(true,-192,UInt!128.fromHexString("ffffffffffffffff0000000000000000"))),
        ];
        foreach (r; references) {
            if (r.n > size_t.max) continue;
            assert(binomialLPMF(cast(size_t)r.k,cast(size_t)r.n,r.p) == r.value);
        }
    }
    {
        alias T = Fp!256;
        struct Reference { ulong k; ulong n; T p; T value; }
        enum references = [
            Reference(0UL,1UL,T(false,long.min,UInt!256.fromHexString("1")),T(true,long.min,UInt!256.fromHexString("1"))),
            Reference(0UL,1UL,T(false,-2000,UInt!256.fromHexString("1")),T(true,-2255,UInt!256.fromHexString("8000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(0UL,1UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-256,UInt!256.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2c"))),
            Reference(0UL,1UL,T(false,-256,UInt!256.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-248,UInt!256.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2c"))),
            Reference(0UL,3UL,T(false,long.min,UInt!256.fromHexString("1")),T(true,long.min,UInt!256.fromHexString("3"))),
            Reference(0UL,3UL,T(false,-2000,UInt!256.fromHexString("1")),T(true,-2254,UInt!256.fromHexString("c000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(0UL,3UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-254,UInt!256.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba1"))),
            Reference(0UL,3UL,T(false,-912,UInt!256.fromHexString("8000000000000000000000000000000000000000000000000000000000000003")),T(true,-911,UInt!256.fromHexString("c000000000000000000000000000000000000000000000000000000000000005"))),
            Reference(0UL,3UL,T(false,-256,UInt!256.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-246,UInt!256.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba1"))),
            Reference(0UL,18446744073709551615UL,T(false,long.min,UInt!256.fromHexString("1")),T(true,long.min,UInt!256.fromHexString("ffffffffffffffff"))),
            Reference(0UL,18446744073709551615UL,T(false,-2000,UInt!256.fromHexString("1")),T(true,-2192,UInt!256.fromHexString("ffffffffffffffff000000000000000000000000000000000000000000000000"))),
            Reference(0UL,18446744073709551615UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-192,UInt!256.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe"))),
            Reference(0UL,18446744073709551615UL,T(false,-256,UInt!256.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-184,UInt!256.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe"))),
            Reference(1UL,1UL,T(false,long.min,UInt!256.fromHexString("1")),T(true,-193,UInt!256.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2c"))),
            Reference(1UL,1UL,T(false,-2000,UInt!256.fromHexString("1")),T(true,-245,UInt!256.fromHexString("ad496b6802e49cd1c3285d6273db44e7256d8f938be921e878d0c8cf6664f84f"))),
            Reference(1UL,1UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-256,UInt!256.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2c"))),
            Reference(1UL,1UL,T(false,-256,UInt!256.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-511,UInt!256.fromHexString("8000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(1UL,2UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-256,UInt!256.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2c"))),
            Reference(1UL,18446744073709551615UL,T(false,-64,UInt!256.fromHexString("1")),T(true,-256,UInt!256.fromHexString("ffffffffffffffff7fffffffffffffffd5555555555555554000000000000000"))),
            Reference(2UL,7UL,T(false,-3,UInt!256.fromHexString("3")),T(true,-255,UInt!256.fromHexString("a2321bfb31d6bbfea7bb219dfc30f619af81dbb88ef690d9295672d3d0e3bc51"))),
            Reference(3UL,3UL,T(false,long.min,UInt!256.fromHexString("1")),T(true,-191,UInt!256.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba1"))),
            Reference(3UL,3UL,T(false,-2000,UInt!256.fromHexString("1")),T(true,-243,UInt!256.fromHexString("81f7108e022b759d525e4609d6e473ad5c122baea8eed96e5a9c969b8ccbba3b"))),
            Reference(3UL,3UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-254,UInt!256.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba1"))),
            Reference(3UL,3UL,T(false,-256,UInt!256.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-510,UInt!256.fromHexString("c000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(9223372036854775807UL,18446744073709551614UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-251,UInt!256.fromHexString("b34083aa2c70ab080a3a7a7b4df427fae1692d89a79e1cd689b2e3b9493af305"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,long.min,UInt!256.fromHexString("1")),T(true,-129,UInt!256.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-2000,UInt!256.fromHexString("1")),T(true,-181,UInt!256.fromHexString("ad496b6802e49cd115def1fa70f6a81562453231180ddd015363393bda7bd666"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-1,UInt!256.fromHexString("1")),T(true,-192,UInt!256.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-256,UInt!256.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-448,UInt!256.fromHexString("ffffffffffffffff000000000000000000000000000000000000000000000000"))),
        ];
        foreach (r; references) {
            if (r.n > size_t.max) continue;
            assert(binomialLPMF(cast(size_t)r.k,cast(size_t)r.n,r.p) == r.value);
        }
    }
    {
        alias T = Fp!512;
        struct Reference { ulong k; ulong n; T p; T value; }
        enum references = [
            Reference(0UL,1UL,T(false,long.min,UInt!512.fromHexString("1")),T(true,long.min,UInt!512.fromHexString("1"))),
            Reference(0UL,1UL,T(false,-2000,UInt!512.fromHexString("1")),T(true,-2511,UInt!512.fromHexString("80000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(0UL,1UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-512,UInt!512.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2be7b876206debac98559552fb4afa1b10ed2eae35c138214427573b291169b825"))),
            Reference(0UL,1UL,T(false,-512,UInt!512.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-503,UInt!512.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2be7b876206debac98559552fb4afa1b10ed2eae35c138214427573b291169b825"))),
            Reference(0UL,3UL,T(false,long.min,UInt!512.fromHexString("1")),T(true,long.min,UInt!512.fromHexString("3"))),
            Reference(0UL,3UL,T(false,-2000,UInt!512.fromHexString("1")),T(true,-2510,UInt!512.fromHexString("c0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(0UL,3UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-510,UInt!512.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba0edca58985270c172402ffe3c783b944cb1e302a850ea18f31d816c5ecd0f4a1c"))),
            Reference(0UL,3UL,T(false,-1424,UInt!512.fromHexString("80000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003")),T(true,-1423,UInt!512.fromHexString("c0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000005"))),
            Reference(0UL,3UL,T(false,-512,UInt!512.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-501,UInt!512.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba0edca58985270c172402ffe3c783b944cb1e302a850ea18f31d816c5ecd0f4a1c"))),
            Reference(0UL,18446744073709551615UL,T(false,long.min,UInt!512.fromHexString("1")),T(true,long.min,UInt!512.fromHexString("ffffffffffffffff"))),
            Reference(0UL,18446744073709551615UL,T(false,-2000,UInt!512.fromHexString("1")),T(true,-2448,UInt!512.fromHexString("ffffffffffffffff0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(0UL,18446744073709551615UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-448,UInt!512.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe5dab5ec4e240b26c6ddcdcdadd0e6e7897995b3a763e06333a288cf3503196e1"))),
            Reference(0UL,18446744073709551615UL,T(false,-512,UInt!512.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-439,UInt!512.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe5dab5ec4e240b26c6ddcdcdadd0e6e7897995b3a763e06333a288cf3503196e1"))),
            Reference(1UL,1UL,T(false,long.min,UInt!512.fromHexString("1")),T(true,-449,UInt!512.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2be7b876206debac98559552fb4afa1b10ed2eae35c138214427573b291169b825"))),
            Reference(1UL,1UL,T(false,-2000,UInt!512.fromHexString("1")),T(true,-501,UInt!512.fromHexString("ad496b6802e49cd1c3285d6273db44e7256d8f938be921e878d0c8cf6664f84ee04a235bab58268cc393d30967383e6e879f96207eb0d07c8e6b2fc61b013dd4"))),
            Reference(1UL,1UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-512,UInt!512.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2be7b876206debac98559552fb4afa1b10ed2eae35c138214427573b291169b825"))),
            Reference(1UL,1UL,T(false,-512,UInt!512.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-1023,UInt!512.fromHexString("80000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(1UL,2UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-512,UInt!512.fromHexString("b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2be7b876206debac98559552fb4afa1b10ed2eae35c138214427573b291169b825"))),
            Reference(1UL,18446744073709551615UL,T(false,-64,UInt!512.fromHexString("1")),T(true,-512,UInt!512.fromHexString("ffffffffffffffff7fffffffffffffffd5555555555555553ffffffffffffffff3333333333333332aaaaaaaaaaaaaaaa4924924924924924492492492492492"))),
            Reference(2UL,7UL,T(false,-3,UInt!512.fromHexString("3")),T(true,-511,UInt!512.fromHexString("a2321bfb31d6bbfea7bb219dfc30f619af81dbb88ef690d9295672d3d0e3bc50c7b3e04c4da524039ab098c9d344c830cff156e167a91bc9a5f53b028756ed08"))),
            Reference(3UL,3UL,T(false,long.min,UInt!512.fromHexString("1")),T(true,-447,UInt!512.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba0edca58985270c172402ffe3c783b944cb1e302a850ea18f31d816c5ecd0f4a1c"))),
            Reference(3UL,3UL,T(false,-2000,UInt!512.fromHexString("1")),T(true,-499,UInt!512.fromHexString("81f7108e022b759d525e4609d6e473ad5c122baea8eed96e5a9c969b8ccbba3b28379a84c0821ce992aede470d6a2ed2e5b7b0985f049c5d6ad063d49440ee5f"))),
            Reference(3UL,3UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-510,UInt!512.fromHexString("851591f9dd5b9b40d76ac6b202f6390370b6725cd5f288a22789d184a8c03ba0edca58985270c172402ffe3c783b944cb1e302a850ea18f31d816c5ecd0f4a1c"))),
            Reference(3UL,3UL,T(false,-512,UInt!512.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-1022,UInt!512.fromHexString("c0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))),
            Reference(9223372036854775807UL,18446744073709551614UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-507,UInt!512.fromHexString("b34083aa2c70ab080a3a7a7b4df427fae1692d89a79e1cd689b2e3b9493af3056f842f5b697cc3698e54cb2cc051c2530ebf959643803e8459b3c27770a18870"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,long.min,UInt!512.fromHexString("1")),T(true,-385,UInt!512.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe5dab5ec4e240b26c6ddcdcdadd0e6e7897995b3a763e06333a288cf3503196e1"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-2000,UInt!512.fromHexString("1")),T(true,-437,UInt!512.fromHexString("ad496b6802e49cd115def1fa70f6a81562453231180ddd015363393bda7bd66667795a8c44f32e3de349afadbbe017e1c40bc3171778920e06cb99a59c506d58"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-1,UInt!512.fromHexString("1")),T(true,-448,UInt!512.fromHexString("b17217f7d1cf79ab18719ba032237d03770f8f8e6ea5bf7e4919d435191243fe5dab5ec4e240b26c6ddcdcdadd0e6e7897995b3a763e06333a288cf3503196e1"))),
            Reference(18446744073709551615UL,18446744073709551615UL,T(false,-512,UInt!512.fromHexString("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")),T(true,-960,UInt!512.fromHexString("ffffffffffffffff0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))),
        ];
        foreach (r; references) {
            if (r.n > size_t.max) continue;
            assert(binomialLPMF(cast(size_t)r.k,cast(size_t)r.n,r.p) == r.value);
        }
    }
}
// END public binomial log references

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    import mir.stat.distribution.bernoulli: bernoulliLPMF;
    import std.meta: AliasSeq;
    foreach (bits; AliasSeq!(64u,128u,256u,512u))
    {
        alias T = Fp!bits;
        const p = T(0.25);
        static assert(is(typeof(binomialLPMF(1,3,p)) == T));
        assert(binomialLPMF(0,1,p) == bernoulliLPMF(false,p));
        assert(binomialLPMF(1,1,p) == bernoulliLPMF(true,p));
        assert(binomialLPMF(1,3,p) == binomialLPMF(2,3,T(0.75)));
        foreach (zero; [T(0),T(-0.0)])
        {
            assert(binomialLPMF(0,size_t.max,zero) == T(0));
            assert(!binomialLPMF(0,size_t.max,zero).sign);
            assert(binomialLPMF(1,size_t.max,zero) == T(-double.infinity));
        }
        foreach (one; [T(1),T(false,0,UInt!bits(1))])
        {
            assert(binomialLPMF(size_t.max,size_t.max,one) == T(0));
            assert(!binomialLPMF(size_t.max,size_t.max,one).sign);
            assert(binomialLPMF(0,size_t.max,one) == T(-double.infinity));
        }
        foreach (probability; [T(0),p,T(1)])
        {
            assert(binomialLPMF(0,0,probability) == T(0));
            assert(!binomialLPMF(0,0,probability).sign);
        }
        debug
        {
            import core.exception: AssertError;
            import std.exception: assertThrown;
            assertThrown!AssertError(binomialLPMF(3,2,p));
            foreach (bad; [T(-0.5),T(2),T(double.nan),T(double.infinity)])
            {
                assertThrown!AssertError(binomialLPMF(1,2,bad));
                assertThrown!AssertError(binomialLPMF(0,0,bad));
            }
        }
    }
}

// Shared dyadic reference cases exercise scalar and checked APIs together.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: fabs, log;
    enum uint[3][5] references = [[1,1,15],[4,5,11],[6,11,5],[4,15,1],[1,16,0]];
    static foreach (T; AliasSeq!(float, double, real, Fp!64)) {{
        foreach (k, row; references) {
            const expectedMass = row[0] / 16.0;
            const expectedCDF = row[1] / 16.0;
            const expectedCCDF = row[2] / 16.0;
            const q = T(expectedCDF);
            enum tolerance = is(T == float) ? 2e-6 : 2e-14;
            assert(fabs(cast(double)binomialPMF(k, 4, T(0.5)) - expectedMass) <= tolerance);
            assert(fabs(cast(double)binomialLPMF(k, 4, T(0.5)) - log(expectedMass)) <= tolerance);
            static if (isFloatingPoint!T) {
                assert(fabs(cast(double)binomialCDF(k, 4, T(0.5)) - expectedCDF) <= tolerance);
                assert(fabs(cast(double)binomialCCDF(k, 4, T(0.5)) - expectedCCDF) <= tolerance);
                assert(binomialInvCDF(q, 4, T(0.5)) == k);
            } else {
                const tails = binomialTailsChecked(k, 4, T(0.5));
                assert(tails.status == BinomialTailStatus.found);
                assert(tails.cdf == T(expectedCDF) && tails.ccdf == T(expectedCCDF));
                const inverse = binomialInvCDFChecked(q, 4, T(0.5));
                assert(inverse.status == BinomialInverseStatus.found && inverse.count == k);
            }
        }
    }}
}

// Qualified probabilities infer the same value result as mutable probabilities.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(Fp!64, Fp!128))
    {{
        T p = T(0.5);
        const T constP = p;
        immutable T immutableP = T(0.5);
        static assert(is(typeof(binomialTailsChecked(1, 4, p)) == BinomialTailResult!T));
        static assert(is(typeof(binomialTailsChecked(1, 4, constP)) == BinomialTailResult!T));
        static assert(is(typeof(binomialTailsChecked(1, 4, immutableP)) == BinomialTailResult!T));
        const expected = BinomialTailResult!T(BinomialTailStatus.found, T(0.3125), T(0.6875));
        assert(binomialTailsChecked(1, 4, p) == expected);
        assert(binomialTailsChecked(1, 4, constP) == expected);
        assert(binomialTailsChecked(1, 4, immutableP) == expected);
        assert(binomialTailsChecked!T(1, 4, constP) == expected);
        assert(binomialTailsChecked(1, 4, T(0.5)) == expected);
        assert(binomialTailsChecked(1, 4, constP, 0, 0).status == BinomialTailStatus.workLimit);
    }}
}

// Exact symmetry remains available beyond the integer workspace budgets.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    static foreach (bits; [64, 128]) {{
        alias T = Fp!bits;
        enum half = T(false, -cast(long)bits, UInt!bits(1) << (bits - 1));
        enum rawHalf = T(false, -3, UInt!bits(4));
        auto coefficient = half.coefficient;
        coefficient += 1;
        auto above = T(false, half.exponent, coefficient);
        coefficient = UInt!bits.max;
        auto below = T(false, half.exponent - 1, coefficient);
        foreach (n; [size_t(3), size_t(4097), size_t.max]) {
            const tails = binomialTailsChecked(n / 2, n, rawHalf, 0, 0);
            assert(tails.status == BinomialTailStatus.found);
            assert(tails.cdf == half && tails.ccdf == half);
        }
        foreach (n; [size_t(1), size_t(2), size_t(4096), size_t(4097), size_t.max - 1, size_t.max]) {
            const result = binomialInvCDFChecked(rawHalf, n, rawHalf, 0, 0);
            assert(result.status == BinomialInverseStatus.found && result.count == n / 2);
        }
        foreach (p; [below, above]) {
            assert(binomialTailsChecked(2048, 4097, p, 0, 0).status == BinomialTailStatus.workLimit);
            assert(binomialInvCDFChecked(half, 4097, p, 0, 0).status == BinomialInverseStatus.workLimit);
            assert(binomialInvCDFChecked(p, 4097, half, 0, 0).status == BinomialInverseStatus.workLimit);
        }
        assert(binomialTailsChecked(2047, 4097, half, 0, 0).status == BinomialTailStatus.workLimit);
        assert(binomialTailsChecked(2048, 4096, half, 0, 0).status == BinomialTailStatus.workLimit);
        // At even n the median CDF exceeds half; the previous CDF is below it.
        foreach (n; [size_t(2), size_t(3)]) {
            import mir.stat.distribution.internal.fp_probability: fpProbabilityLess;
            const prior = binomialTailsChecked(n / 2 - 1, n, half);
            const current = binomialTailsChecked(n / 2, n, half);
            assert(prior.status == BinomialTailStatus.found && current.status == BinomialTailStatus.found);
            assert(fpProbabilityLess(prior.cdf, half) && !fpProbabilityLess(current.cdf, half));
        }
    }}
}
