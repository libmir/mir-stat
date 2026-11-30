/++
This module contains algorithms for the $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution).

There are multiple alternative parameterizations of the Hypergeometric Distribution.
The formulation in this module measures the number of draws (`k`) with a
specific feature in `n` total draws without replacement from a population of
size `N` such that `K` of these have the feature of interest.

Hypergeometric distribution functions can utilize different algorithms. The 
default is `HypergeometricAlgo.direct`, which can be more time-consuming for
large values of the parameters. Additional algorithms are provided to the user
to choose the trade-off between running time and accuracy.

All counts use $(D size_t), with $(D K <= N) and $(D n <= N).
Write $(D lower = max(0, n - (N - K))) and $(D upper = min(n, K)) for the
mathematical support bounds. Compute the lower bound with a conditional
subtraction when using unsigned integers. PMF, LPMF, CDF, and CCDF require
$(D lower <= k && k <= upper); they reject observations outside the support
rather than extending the tails there.

The default result type is $(D double); built-in floating-point result types
can be selected explicitly. The direct PMF and the LPMF support explicit $(D Fp) results,
for example $(D hypergeometricLPMF!(Fp!128)). The PMF also retains the
compatibility name $(D fp_hypergeometricPMF). Inverse CDF returns $(D size_t).
$(LREF hypergeometricInvCDFChecked) accepts an Fp probability for bounded support.
$(LREF hypergeometricTailsChecked) returns both Fp tails for bounded support.
Approximations retain the explicitly handled support boundaries and
deterministic outcomes, but their interior probabilities need not equal
the direct algorithm's results.

Tables assume valid parameters except where an invalid input is listed.
Finite expressions are subject to floating-point rounding and range limits.
Contract violations are not prescribed return values: disabling contracts does
not make an invalid input supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2023 Mir Stat Authors.

+/

module mir.stat.distribution.hypergeometric;

import mir.bignum.fp: Fp;
import mir.internal.utility: isFloatingPoint;
import mir.stat.distribution.internal.fp_probability: fpProbabilityValid;

/++
Algorithms used to calculate hypergeometric distribution.

`HypergeometricAlgo.direct` can be more time-consuming for large values of the
parameters. Additional algorithms are provided to the user to choose the
trade-off between running time and accuracy.
+/
enum HypergeometricAlgo {
    /++
    Direct
    +/
    direct,
    /++
    Approximates hypergeometric distribution with binomial distribution.
    +/
    approxBinomial,
    /++
    Approximates hypergeometric distribution with poisson distribution (uses gamma approximation, except for inverse CDF).
    +/
    approxPoisson,
    /++
    Approximates hypergeometric distribution with normal distribution.
    +/
    approxNormal,
    /++
    Approximates hypergeometric distribution with normal distribution (including continuity correction).
    +/
    approxNormalContinuityCorrection,
}

private
@safe pure @nogc nothrow
T hypergeometricPMFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.direct)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.combinatorics: binomial;
    // Inline both dispatch layers so fixed parameters can be optimized;
    // the extended-precision fallback remains out of line.
    pragma(inline, true);
    const numerator = binomial(K, k) * binomial(N - K, n - k);
    const denominator = binomial(N, n);
    if (denominator != 0)
        return cast(T) numerator / denominator;
    return hypergeometricLargePMF!T(k, N, K, n);
}

private
@safe pure @nogc nothrow
T hypergeometricPMFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxBinomial)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.stat.distribution.binomial: binomialPMF;

    return binomialPMF(k, n, cast(T) K / N);
}

private
@safe pure @nogc nothrow
T hypergeometricPMFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxPoisson)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.stat.distribution.poisson: poissonPMF, PoissonAlgo;

    return poissonPMF!(PoissonAlgo.gamma)(k, cast(T) n * K / N);
}

private
@safe pure @nogc nothrow
T hypergeometricPMFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && 
        hypergeometricAlgo == HypergeometricAlgo.approxNormal)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalPDF;

    T l = k;
    return normalPDF(l, (cast(T) n * K) / N, sqrt(n * (cast(T) K / N) * (cast(T) (N - K) / N) * (cast(T) (N - n) / (N - 1))));
}

private
@safe pure @nogc nothrow
T hypergeometricPMFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && 
        hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalCDF, normalCCDF;

    T location = (cast(T) n * K) / N;
    T scale = sqrt(n * (cast(T) K / N) * (cast(T) (N - K) / N) * (cast(T) (N - n) / (N - 1)));
    // Right-tail CDFs can both round to one. Subtract their complementary
    // probabilities to preserve the same continuity-corrected interval mass.
    if (k > location)
        return normalCCDF(k - 0.5, location, scale) - normalCCDF(k + 0.5, location, scale);
    return normalCDF(k + 0.5, location, scale) - normalCDF(k - 0.5, location, scale);
}

/++
Computes the hypergeometric probability mass function (PMF).

The direct algorithm uses integer coefficients where they fit, and extended
precision otherwise. Request `hypergeometricPMF!(Fp!128)` to retain an extended
precision result instead of converting to a built-in floating-point type.

Additional algorithms may be provided for calculating PMF that allow trading off
time and accuracy. If `approxPoisson` is provided, `PoissonAlgo.gamma` is assumed.

Returns $(D P(X == k)). The deterministic cases below apply to every
algorithm, at the sole allowed observation.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D n == 0) or $(D K == 0) (so $(D k == 0))) $(TD $(D 1)))
    $(TR $(TD $(D n == N) (so $(D k == K))) $(TD $(D 1)))
    $(TR $(TD $(D K == N) (so $(D k == n))) $(TD $(D 1)))
    $(TR $(TD $(D K > N) or $(D n > N)) $(TD Contract violation))
    $(TR $(TD $(D k < lower) or $(D k > upper)) $(TD Contract violation))
)

Params:
    k = value to evaluate PMF (e.g. number of correct draws of object of interest)
    N = total population size
    K = number of relevant objects in population
    n = number of draws

See_also: $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution)
+/
@safe pure @nogc nothrow
T hypergeometricPMF(T, HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    pragma(inline, true);
    if (n == 0 || K == 0 || n == N || K == N)
        return 1;
    return hypergeometricPMFImpl!(T, hypergeometricAlgo)(k, N, K, n);
}

/// ditto
template hypergeometricPMF(HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
{
    alias hypergeometricPMF = hypergeometricPMF!(double, hypergeometricAlgo);
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricPMF(T, string hypergeometricAlgo)
{
    mixin("alias hypergeometricPMF = .hypergeometricPMF!(T, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricPMF(string hypergeometricAlgo)
{
    mixin("alias hypergeometricPMF = .hypergeometricPMF!(double, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.hypergeometricPMF(7, 4, 3).shouldApprox == 0.02857143;
    1.hypergeometricPMF(7, 4, 3).shouldApprox == 0.3428571;
    2.hypergeometricPMF(7, 4, 3).shouldApprox == 0.5142857;
    3.hypergeometricPMF(7, 4, 3).shouldApprox == 0.1142857;

    // can also provide a template argument to change output type
    static assert(is(typeof(hypergeometricPMF!float(3, 7, 4, 3)) == float));
}

// Check n=0 condition
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.hypergeometricPMF(7, 4, 0).shouldApprox == 1.0;
}

/// Alternate algorithms
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;
    import mir.math.common: exp;

    // Can approximate hypergeometric with binomial distribution
    20.hypergeometricPMF!"approxBinomial"(750_000, 250_000, 50).shouldApprox == exp(hypergeometricLPMF(20, 750_000, 250_000, 50));
    // Can approximate hypergeometric with poisson distribution
    20.hypergeometricPMF!"approxPoisson"(100_000, 100, 5_000).shouldApprox == exp(hypergeometricLPMF(20, 100_000, 100, 5_000));
    // Can approximate hypergeometric with normal distribution
    3_500.hypergeometricPMF!"approxNormal"(10_000, 7_500, 5_000).shouldApprox == exp(hypergeometricLPMF(3_500, 10_000, 7_500, 5_000));
    // Can approximate hypergeometric with normal distribution (with continuity correction)
    3_500.hypergeometricPMF!"approxNormalContinuityCorrection"(10_000, 7_500, 5_000).shouldApprox == exp(hypergeometricLPMF(3_500, 10_000, 7_500, 5_000));
}

/++
Compatibility name for the extended-precision $(LREF hypergeometricPMF)
overload. New code can request `hypergeometricPMF!(Fp!128)` explicitly.
The default precision of this wrapper remains `Fp!128`.

Params:
    k = value to evaluate PMF (e.g. number of correct draws of object of interest)
    N = total population size
    K = number of relevant objects in population
    n = number of draws

See_also: $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution)
+/
@safe pure @nogc nothrow
T fp_hypergeometricPMF(T = Fp!128)(const size_t k, const size_t N, const size_t K, const size_t n)
    if (is(T == Fp!size, size_t size))
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    return hypergeometricPMF!T(k, N, K, n);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.bignum.fp: Fp, fp_log;
    import mir.test: shouldApprox;

    enum size_t val = 1_000_000;
    size_t N = val + 5;
    size_t K = val / 2;
    size_t n = val / 100;
    0.fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(0, N, K, n);
    1.fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(1, N, K, n);
    2.fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(2, N, K, n);
    5.fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(5, N, K, n);
    (n / 2).fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(n / 2, N, K, n);
    (n - 5).fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(n - 5, N, K, n);
    (n - 2).fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(n - 2, N, K, n);
    (n - 1).fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(n - 1, N, K, n);
    n.fp_hypergeometricPMF(N, K, n).fp_log!double.shouldApprox == hypergeometricLPMF(n, N, K, n);
}

/++
Computes the direct PMF at the explicitly requested `Fp` precision.
Coefficient products and division retain extended precision; counts are not
narrowed to `uint`. Cost grows with the smaller side of each binomial
coefficient, so very large central counts may still be expensive.

The support requirements and deterministic outcomes are the same as for
the built-in floating-point PMF.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D n == 0) or $(D K == 0) (so $(D k == 0))) $(TD $(D 1)))
    $(TR $(TD $(D n == N) or $(D K == N) (at the sole allowed outcome)) $(TD $(D 1)))
    $(TR $(TD $(D K > N) or $(D n > N)) $(TD Contract violation))
    $(TR $(TD $(D k < lower) or $(D k > upper)) $(TD Contract violation))
)

Params:
    k = number of successes drawn
    N = population size
    K = successes in the population
    n = number of draws
+/
@safe pure nothrow @nogc
T hypergeometricPMF(T)(const size_t k, const size_t N, const size_t K, const size_t n)
    if (is(T == Fp!bits, uint bits))
    in (K <= N)
    in (n <= N)
    in (k <= n)
    in (k <= K)
    in (n - k <= N - K)
{
    // Extra coefficient bits absorb intermediate rounding. Do not use Fp's
    // division operator: it currently converts through hardware real.
    static if (is(T == Fp!bits, uint bits)) {
        const numerator = hypergeometricCoefficient!(bits + 64)(K, k) *
            hypergeometricCoefficient!(bits + 64)(N - K, n - k);
        const denominator = hypergeometricCoefficient!(bits + 64)(N, n);
        return cast(T) hypergeometricDivide(numerator, denominator);
    }
}

private @safe pure nothrow @nogc
Fp!bits hypergeometricDivide(uint bits)(Fp!bits numerator, Fp!bits denominator)
{
    import mir.bignum.fixed: UInt;
    UInt!(2 * bits + 64) quotient = numerator.coefficient.toSize!(2 * bits + 64);
    quotient <<= bits + 64;
    quotient /= denominator.coefficient;
    auto result = Fp!bits(quotient);
    result.exponent += numerator.exponent - denominator.exponent - cast(long)bits - 64;
    return result;
}

private @safe pure nothrow @nogc
Fp!bits hypergeometricCoefficient(uint bits)(size_t n, size_t k)
{
    import mir.math.numeric: factorial;
    if (k > n - k) k = n - k;
    if (k == 0) return Fp!bits(1);
    return hypergeometricDivide(factorial!bits(k, n - k + 1), factorial!bits(k));
}

/// Select extended precision explicitly, or retain the compatibility name.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;

    static foreach (bits; [64u, 128u, 256u]) {{
        alias T = Fp!bits;
        auto mass = hypergeometricPMF!T(1, 4, 2, 2);
        static assert(is(typeof(mass) == T));
        assert(cast(double)mass == 2.0 / 3);
        assert(mass == fp_hypergeometricPMF!T(1, 4, 2, 2));
        // 1/(2^32+1) = (2^32-1)/(2^64-1). Its repeating binary
        // expansion exercises precision beyond hardware floating point.
        static if (size_t.sizeof == 8) {
            import mir.bignum.fixed: UInt;
            const result = hypergeometricPMF!T(0x100000000UL, 0x100000001UL,
                0x100000000UL, 0x100000000UL);
            UInt!(bits + 128) scaled = UInt!(bits + 128)(1);
            scaled <<= bits + 96;
            scaled /= UInt!64(0x100000001UL);
            auto expected = T(scaled);
            expected.exponent -= bits + 96;
            assert(result.exponent == expected.exponent);
            assert(result.coefficient == expected.coefficient);
        }
    }}
}

// Exact integer combinations give the rounded 128-bit coefficient below.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    enum expected = UInt!128("215582029535793405898658859699468210548");
    const mass = hypergeometricPMF!(Fp!128)(25, 100, 50, 50);
    assert(mass.exponent == -130);
    assert(mass.coefficient == expected);
}

// Keep extended-precision machinery out of the ordinary integer fast path.
private @safe pure nothrow @nogc
T hypergeometricLargePMF(T)(size_t k, size_t N, size_t K, size_t n)
{
    pragma(inline, false);
    return hypergeometricToFloat!T(hypergeometricPMF!(Fp!128)(k, N, K, n));
}

// Continuity correction preserves representable normal-approximation tails.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: abs;
    import std.meta: AliasSeq;

    // 100-digit mpmath normal integrals over [k-1/2,k+1/2], using
    // mean=500 and variance=1000*(1/2)*(1/2)*9000/9999.
    // These reference the approximation itself, not the exact hypergeometric PMF.
    static foreach (T; AliasSeq!(float, double, real)) {{
        alias pmf = hypergeometricPMF!(T, HypergeometricAlgo.approxNormalContinuityCorrection);
        const T middle = 0.02658989853189438668076460428291362448L;
        const T tail = 5.250180007593334009264374940772430523e-24L;
        assert(abs(pmf(500, 10000, 5000, 1000) / middle - 1) < 128 * T.epsilon);
        assert(abs(pmf(650, 10000, 5000, 1000) / tail - 1) < 128 * T.epsilon);
        assert(abs(pmf(350, 10000, 5000, 1000) / tail - 1) < 128 * T.epsilon);
    }}
    const double farTail = 6.899585649237641167195415473071995941e-41;
    assert(abs(hypergeometricPMF!(double, HypergeometricAlgo.approxNormalContinuityCorrection)
        (700, 10000, 5000, 1000) / farTail - 1) < 128 * double.epsilon);
}

// Normalize before conversion so a very small Fp exponent is not narrowed
// inside a floating-point cast. ldexp performs the final subnormal scaling.
private @safe pure nothrow @nogc
T hypergeometricToFloat(T)(Fp!128 value)
{
    import std.math: ldexp;
    const exponent = value.exponent + 128;
    if (exponent < T.min_exp - T.mant_dig)
        return 0;
    value.exponent = -128;
    // Some runtime ldexp implementations truncate subnormal results. Keep
    // both factors normal and let hardware multiplication round the result.
    if (exponent < T.min_exp)
        return ldexp(cast(T)value, T.min_exp) * ldexp(T(1), cast(int)exponent - T.min_exp);
    return ldexp(cast(T)value, cast(int)exponent);
}

private @safe pure nothrow @nogc
T hypergeometricTail(T, bool upper)(size_t k, size_t N, size_t K, size_t n)
{
    import mir.combinatorics: binomial;
    const lower = n > N - K ? n - (N - K) : 0;
    const last = n < K ? n : K;
    static if (upper) {
        if (k == last) return 0;
        ++k;
    }
    const denominator = binomial(N, n);
    T sum = 0;
    if (denominator != 0) {
        // Every numerator is at most the denominator, so its product fits too.
        static if (upper) {
            for (size_t i = k;; ++i) {
                sum += cast(T)(binomial(K, i) * binomial(N - K, n - i)) / denominator;
                if (i == last) break;
            }
        } else {
            for (size_t i = lower;; ++i) {
                sum += cast(T)(binomial(K, i) * binomial(N - K, n - i)) / denominator;
                if (i == k) break;
            }
        }
    } else {
        // Relative terms shrink as we move away from the mean. Keep the
        // initial mass in Fp until after summation: an individual mass can
        // underflow even when the sum of the tail is representable.
        const initial = hypergeometricPMF!(Fp!128)(k, N, K, n);
        T term = 1;
        sum = 1;
        size_t i = k;
        while (true) {
            static if (upper) {
                if (i == last) break;
                term *= (cast(T)(K - i) / (i + 1)) *
                    (cast(T)(n - i) / ((N - K) - (n - i) + 1));
                ++i;
            } else {
                if (i == lower) break;
                term *= (cast(T)i / (K - i + 1)) *
                    (cast(T)((N - K) - (n - i)) / (n - i + 1));
                --i;
            }
            const next = sum + term;
            if (next == sum) break;
            sum = next;
        }
        sum = hypergeometricToFloat!T(initial * Fp!128(sum));
    }
    return sum > 1 ? T(1) : sum;
}

private
@safe pure @nogc nothrow
T hypergeometricCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.direct)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    // Sum the tail on its own side of the mean. Using n/2 instead can
    // subtract a tiny probability from a CDF already rounded to one.
    if (k < cast(T)n * (cast(T)K / N))
        return hypergeometricTail!(T, false)(k, N, K, n);
    return 1 - hypergeometricTail!(T, true)(k, N, K, n);
}

private
@safe pure @nogc nothrow
T hypergeometricCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxBinomial)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.stat.distribution.binomial: binomialCDF;

    return binomialCDF(k, n, cast(T) K / N);
}

private
@safe pure @nogc nothrow
T hypergeometricCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxPoisson)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.stat.distribution.poisson: poissonCDF, PoissonAlgo;

    return poissonCDF!(PoissonAlgo.gamma)(k, cast(T) n * K / N);
}

private
@safe pure @nogc nothrow
T hypergeometricCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && 
        (hypergeometricAlgo == HypergeometricAlgo.approxNormal || 
         hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection))
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalCDF;

    T l = k;
    static if (hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection) {
        l += 0.5;
    }
    return normalCDF(l, (cast(T) n * K) / N, sqrt(n * (cast(T) K / N) * (cast(T) (N - K) / N) * (cast(T) (N - n) / (N - 1))));
}

/// Outcome of $(LREF hypergeometricTailsChecked).
enum HypergeometricTailStatus
{
    /// The support exceeds the requested budget. The tail fields are unused.
    supportLimit,
    /// Both tail fields contain their independently rounded probabilities.
    found
}

/// Checked Fp probabilities. Read the tail fields only when status is found.
struct HypergeometricTailResult(T)
    if (is(T == Fp!bits, uint bits))
{
    /// Default initialization denotes an unresolved result.
    HypergeometricTailStatus status = HypergeometricTailStatus.supportLimit;
    /// Probability of observing at most k successes.
    T cdf;
    /// Probability of observing strictly more than k successes.
    T ccdf;
}

/++
Computes both hypergeometric tails for an explicit $(D Fp) result type.
Counts and support bounds follow $(LREF hypergeometricCDF). On success, each
tail is rounded from its exact rational probability to nearest, ties to even.

Use this function when extended-precision tails with a correct-rounding guarantee
are required. The checked calculation reports $(D found) only when both tails
are resolved; read neither probability field otherwise. Each tail is rounded
independently, preserving a small tail even when the other rounds to one.

For built-in floating-point types, use $(LREF hypergeometricCDF) and
$(LREF hypergeometricCCDF) separately. Calling the CCDF avoids subtracting an
already-rounded CDF from one. Those functions retain their documented numerical
and approximation behavior; simply returning their results as a pair would not
provide this checked function's rounding guarantee.

Params:
    k = observed number of successes, within the support
    N = population size
    K = successes in the population
    n = number of draws without replacement
    maxSupport = inclusive budget for the number of possible outcomes, from
        zero through 1024 (default 256)

Returns:
    At the upper support endpoint, returns $(D found) with tails one and zero
    for any budget. If exactly half the population consists of successes and n
    is odd, both tails at k = n/2 (integer division) are exactly one half,
    also for any budget. The same holds with n and K exchanged.
    For other queries the support contains
    $(D 1 + min(n, N-n, K, N-K)) outcomes. If this exceeds $(D maxSupport),
    returns $(D supportLimit). Increasing the budget may resolve the request.

    The calculation uses stack storage and integer weights. At most one half
    of the support is summed, and the other tail numerator is obtained by
    exact subtraction. Larger budgets allow larger integer workspaces.
+/
@safe pure nothrow @nogc
HypergeometricTailResult!T hypergeometricTailsChecked(T)(
    size_t k, size_t N, size_t K, size_t n, size_t maxSupport = 256)
    if (is(T == Fp!bits, uint bits))
    in (K <= N && n <= N, "population margins must fit N")
    in (k <= K && k <= n && n-k <= N-K, "k must lie within the support")
    in (maxSupport <= 1024, "maxSupport must be at most 1024")
{
    import mir.stat.distribution.internal.fp_hypergeometric_tails: exactHypergeometricTails;
    enum bits = typeof(T.init.coefficient).sizeof * 8;
    return exactHypergeometricTails!bits(k,N,K,n,maxSupport);
}

/// Obtain both tails even when the rounded CDF is one.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    alias T = Fp!64;
    const result = hypergeometricTailsChecked!T(15, size_t.max, 16, 16);
    assert(result.status == HypergeometricTailStatus.found);
    assert(result.cdf == T(1) && result.ccdf.coefficient != 0);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias T = Fp!128;
    alias evaluate = hypergeometricTailsChecked!T;
    alias S = HypergeometricTailStatus;
    assert(HypergeometricTailResult!T.init.status == S.supportLimit);

    // A population margin may equal size_t.max; the budget counts outcomes.
    auto result = evaluate(size_t.max, size_t.max, size_t.max, size_t.max, 0);
    assert(result.status == S.found && result.cdf == T(1) && result.ccdf == T(0));
    assert(evaluate(0, size_t.max, 1, 1, 1).status == S.supportLimit);
    assert(evaluate(0, size_t.max, 1, 1, 2).status == S.found);
    assert(evaluate(0, size_t.max, size_t.max/2, size_t.max/2).status == S.supportLimit);
    assert(evaluate(0, 512, 256, 256).status == S.supportLimit);
    assert(evaluate(0, 2048, 1024, 1024, 1024).status == S.supportLimit);

    // Balanced populations and odd draw counts split the mass exactly in half.
    foreach (n; [63, 255, 1023]) {
        result = evaluate(n/2, 2*n, n, n, n+1);
        assert(result.status == S.found && result.cdf == T(0.5) && result.ccdf == T(0.5));
        assert(evaluate(n/2-1, 2*n, n, n, n).status == S.supportLimit);
    }
    // Reflection and transposition preserve the strict upper-tail convention.
    foreach (params; [cast(size_t[3])[1,2,7], cast(size_t[3])[1,7,2]]) {
        result = evaluate(params[0], 8, params[1], params[2]);
        assert(result.cdf == T(0.25) && result.ccdf == T(0.75));
    }
    result = evaluate(5, 8, 6, 7);
    assert(result.cdf == T(0.75) && result.ccdf == T(0.25));
    debug {
        import core.exception: AssertError;
        import std.exception: assertThrown;
        assertThrown!AssertError(evaluate(0, 0, 0, 0, 1025));
        assertThrown!AssertError(evaluate(0, 3, 4, 2));
        assertThrown!AssertError(evaluate(0, 3, 2, 4));
        assertThrown!AssertError(evaluate(3, 4, 3, 2));
        assertThrown!AssertError(evaluate(3, 4, 2, 3));
        assertThrown!AssertError(evaluate(0, 4, 3, 3));
    }
}

// A two-term lower tail and a two-term upper tail with a large population.
// References use sum(C(K,i)*C(N-K,n-i))/C(N,n), rounded from integers.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    {
        const p = hypergeometricTailsChecked!T(1, cast(size_t)4294967295UL, cast(size_t)1431655765UL, 4);
        enum cdf = T(false, -128, UInt!128.fromHexString("97b425ed097b425ef684bda1ed097b45"));
        enum ccdf = T(false, -129, UInt!128.fromHexString("d097b425ed097b4212f684bc25ed0976"));
        assert(p.status == HypergeometricTailStatus.found && p.cdf == cdf && p.ccdf == ccdf);
    }
    {
        const p = hypergeometricTailsChecked!T(2, cast(size_t)4294967295UL, cast(size_t)1431655765UL, 4);
        enum cdf = T(false, -128, UInt!128.fromHexString("e38e38e4000000015555555955555561"));
        enum ccdf = T(false, -131, UInt!128.fromHexString("e38e38dffffffff555555535555554f5"));
        assert(p.status == HypergeometricTailStatus.found && p.cdf == cdf && p.ccdf == ccdf);
    }
    {
        static if (size_t.sizeof == 8) {
            const p = hypergeometricTailsChecked!T(1, cast(size_t)18446744073709551615UL, cast(size_t)6148914691236517205UL, 4);
            enum cdf = T(false, -128, UInt!128.fromHexString("97b425ed097b425ed097b425ed097b43"));
            enum ccdf = T(false, -129, UInt!128.fromHexString("d097b425ed097b425ed097b425ed097b"));
            assert(p.status == HypergeometricTailStatus.found && p.cdf == cdf && p.ccdf == ccdf);
        }
    }
    {
        static if (size_t.sizeof == 8) {
            const p = hypergeometricTailsChecked!T(2, cast(size_t)18446744073709551615UL, cast(size_t)6148914691236517205UL, 4);
            enum cdf = T(false, -128, UInt!128.fromHexString("e38e38e38e38e38eaaaaaaaaaaaaaaac"));
            enum ccdf = T(false, -131, UInt!128.fromHexString("e38e38e38e38e38aaaaaaaaaaaaaaaa0"));
            assert(p.status == HypergeometricTailStatus.found && p.cdf == cdf && p.ccdf == ccdf);
        }
    }
}

// At k=15 the strict upper tail is exactly 1/C(N,16). Both sides are
// rounded independently; the CDF is one for the tested widths below.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    {
        alias T = Fp!64;
        const p = hypergeometricTailsChecked!T(15, cast(size_t)4294967295UL, 16, 16);
        assert(p.status == HypergeometricTailStatus.found && p.cdf == T(1));
        enum expected = T(false, -531, UInt!64.fromHexString("983bbbfcdfbbca98"));
        assert(p.ccdf == expected);
    }
    {
        alias T = Fp!128;
        const p = hypergeometricTailsChecked!T(15, cast(size_t)4294967295UL, 16, 16);
        assert(p.status == HypergeometricTailStatus.found && p.cdf == T(1));
        enum expected = T(false, -595, UInt!128.fromHexString("983bbbfcdfbbca983c68c88b76b2a873"));
        assert(p.ccdf == expected);
    }
    {
        alias T = Fp!256;
        const p = hypergeometricTailsChecked!T(15, cast(size_t)4294967295UL, 16, 16);
        assert(p.status == HypergeometricTailStatus.found && p.cdf == T(1));
        enum expected = T(false, -723, UInt!256.fromHexString("983bbbfcdfbbca983c68c88b76b2a872ee590e3cc542afbbf1e41379a398340d"));
        assert(p.ccdf == expected);
    }
    {
        // At 512 bits use 20 draws so this 32-bit population also rounds the CDF to one.
        alias T = Fp!512;
        const p = hypergeometricTailsChecked!T(19, uint.max, 20, 20);
        assert(p.status == HypergeometricTailStatus.found && p.cdf == T(1));
        enum expected = T(false, -1090, UInt!512.fromHexString("870d9e60d3fbc0f26ae19d9a61229419afeea6fe90444d8f32563e14d6e5275bb076efba8db4ab95351700f7fd7fc342b52e2fa16ba786e283e728259bad7da8"));
        assert(p.ccdf == expected);
    }
    static if (size_t.sizeof == 8) {
        alias T = Fp!512;
        const p = hypergeometricTailsChecked!T(15, cast(size_t)18446744073709551615UL, 16, 16);
        assert(p.status == HypergeometricTailStatus.found && p.cdf == T(1));
        enum expected = T(false, -1491, UInt!512.fromHexString("983bbbac00000050dfbbb360000017383c6400100004c87b75e7d98000cacef2d1a3c5381cb549012a0cecc39b35c292645131598d92d75ac57197aede258ab7"));
        assert(p.ccdf == expected);
    }
}

/++
Computes the hypergeometric cumulative distribution function (CDF).

Additional algorithms may be provided for calculating CDF that allow trading off
time and accuracy. If `approxPoisson` is provided, `PoissonAlgo.gamma` is assumed.

Setting `hypergeometricAlgo = HypergeometricAlgo.direct` results in direct
summation being used, which can result in significant slowdowns for large values
of `k`. 

Returns the inclusive lower-tail probability $(D P(X <= k)). All algorithms
return one at the upper support boundary. For direct evaluation, the CDF at
$(D lower) is the mass at that outcome, not generally zero.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D k == upper)) $(TD $(D 1)))
    $(TR $(TD $(D k == lower) (direct)) $(TD $(D hypergeometricPMF(lower, N, K, n))))
    $(TR $(TD $(D K > N) or $(D n > N)) $(TD Contract violation))
    $(TR $(TD $(D k < lower) or $(D k > upper)) $(TD Contract violation))
)

Params:
    k = value to evaluate CDF (e.g. number of correct draws of object of interest)
    N = total population size
    K = number of relevant objects in population
    n = number of draws

See_also: $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution)
+/
@safe pure @nogc nothrow
T hypergeometricCDF(T, HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    if (k == n || k == K || n == 0)
        return 1;
    return hypergeometricCDFImpl!(T, hypergeometricAlgo)(k, N, K, n);
}

/// ditto
template hypergeometricCDF(HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
{
    alias hypergeometricCDF = hypergeometricCDF!(double, hypergeometricAlgo);
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricCDF(T, string hypergeometricAlgo)
{
    mixin("alias hypergeometricCDF = .hypergeometricCDF!(T, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricCDF(string hypergeometricAlgo)
{
    mixin("alias hypergeometricCDF = .hypergeometricCDF!(double, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.hypergeometricCDF(7, 4, 3).shouldApprox == 0.02857143;
    1.hypergeometricCDF(7, 4, 3).shouldApprox == 0.3714286;
    2.hypergeometricCDF(7, 4, 3).shouldApprox == 0.8857143;
    3.hypergeometricCDF(7, 4, 3).shouldApprox == 1.0;

    // can also provide a template argument to change output type
    static assert(is(typeof(hypergeometricCDF!float(3, 7, 4, 3)) == float));
}

// Check n=0 condition
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.hypergeometricCDF(7, 4, 0).shouldApprox == 1.0;
}

/// Alternate algorithms
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    // Can approximate hypergeometric with binomial distribution
    20.hypergeometricCDF!"approxBinomial"(750_000, 250_000, 50).shouldApprox(1e-2) == 0.8740839;
    // Can approximate hypergeometric with poisson distribution
    8.hypergeometricCDF!"approxPoisson"(100_000, 100, 5_000).shouldApprox(1e-2) == 0.9370063;
    // Can approximate hypergeometric with normal distribution
    3_750.hypergeometricCDF!"approxNormal"(10_000, 7_500, 5_000).shouldApprox(2e-2) == 0.5092122;
    // Can approximate hypergeometric with normal distribution
    3_750.hypergeometricCDF!"approxNormalContinuityCorrection"(10_000, 7_500, 5_000).shouldApprox(1e-2) == 0.5092122;
}

private
@safe pure @nogc nothrow
T hypergeometricCCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.direct)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    // The upper tail starts at k+1. Compare that first included count with
    // the mean: k can be below the mean even when P(X>k) is extremely small.
    // The public endpoint check guarantees k+1 cannot overflow here.
    if (k + 1 < cast(T)n * (cast(T)K / N))
        return 1 - hypergeometricTail!(T, false)(k, N, K, n);
    return hypergeometricTail!(T, true)(k, N, K, n);
}

private
@safe pure @nogc nothrow
T hypergeometricCCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxBinomial)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.stat.distribution.binomial: binomialCCDF;

    return binomialCCDF(k, n, cast(T) K / N);
}

private
@safe pure @nogc nothrow
T hypergeometricCCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxPoisson)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.stat.distribution.poisson: poissonCCDF, PoissonAlgo;

    return poissonCCDF!(PoissonAlgo.gamma)(k, cast(T) n * K / N);
}

private
@safe pure @nogc nothrow
T hypergeometricCCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && 
        (hypergeometricAlgo == HypergeometricAlgo.approxNormal || 
         hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection))
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.math.common: sqrt;
    import mir.stat.distribution.normal: normalCCDF;

    T l = k;
    static if (hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection) {
        l += 0.5;
    }
    return normalCCDF(l, (cast(T) n * K) / N, sqrt(n * (cast(T) K / N) * (cast(T) (N - K) / N) * (cast(T) (N - n) / (N - 1))));
}

/++
Computes the hypergeometric complementary cumulative distribution function (CCDF).

Additional algorithms may be provided for calculating CCDF that allow trading off
time and accuracy. If `approxPoisson` is provided, `PoissonAlgo.gamma` is assumed.

Setting `hypergeometricAlgo = HypergeometricAlgo.direct` results in direct
summation being used, which can result in significant slowdowns for large values
of `k`. 

Returns the strict upper-tail probability $(D P(X > k)). All algorithms
return zero at the upper support boundary.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D k == upper)) $(TD $(D 0)))
    $(TR $(TD $(D lower == upper) and $(D k == lower)) $(TD $(D 0)))
    $(TR $(TD $(D K > N) or $(D n > N)) $(TD Contract violation))
    $(TR $(TD $(D k < lower) or $(D k > upper)) $(TD Contract violation))
)

Params:
    k = value to evaluate CCDF (e.g. number of correct draws of object of interest)
    N = total population size
    K = number of relevant objects in population
    n = number of draws

See_also: $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution)
+/
@safe pure @nogc nothrow
T hypergeometricCCDF(T, HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
        (const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    if (k == n || k == K || n == 0)
        return 0;
    return hypergeometricCCDFImpl!(T, hypergeometricAlgo)(k, N, K, n);
}

/// ditto
template hypergeometricCCDF(HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
{
    alias hypergeometricCCDF = hypergeometricCCDF!(double, hypergeometricAlgo);
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricCCDF(T, string hypergeometricAlgo)
{
    mixin("alias hypergeometricCCDF = .hypergeometricCCDF!(T, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricCCDF(string hypergeometricAlgo)
{
    mixin("alias hypergeometricCCDF = .hypergeometricCCDF!(double, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.hypergeometricCCDF(7, 4, 3).shouldApprox == 0.9714286;
    1.hypergeometricCCDF(7, 4, 3).shouldApprox == 0.6285714;
    2.hypergeometricCCDF(7, 4, 3).shouldApprox == 0.1142857;
    3.hypergeometricCCDF(7, 4, 3).shouldApprox == 0.0;

    // can also provide a template argument to change output type
    static assert(is(typeof(hypergeometricCCDF!float(3, 7, 4, 3)) == float));
}

// Check n=0 condition
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;

    0.hypergeometricCCDF(7, 4, 0).shouldApprox == 0.0;
}

/// Alternate algorithms
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;
    import mir.math.common: exp;

    // Can approximate hypergeometric with binomial distribution
    20.hypergeometricCCDF!"approxBinomial"(750_000, 250_000, 50).shouldApprox(1e-2) == 0.1259161;
    // Can approximate hypergeometric with poisson distribution
    8.hypergeometricCCDF!"approxPoisson"(100_000, 100, 5_000).shouldApprox(1e-1) == 0.0629937;
    // Can approximate hypergeometric with normal distribution
    3_750.hypergeometricCCDF!"approxNormal"(10_000, 7_500, 5_000).shouldApprox(2e-2) == 0.4907878;
    // Can approximate hypergeometric with normal distribution
    3_750.hypergeometricCCDF!"approxNormalContinuityCorrection"(10_000, 7_500, 5_000).shouldApprox(1e-2) == 0.4907878;
}

// Resolve a close inverse comparison exactly when C(N,n) fits in ulong.
// Each term and their sum fit too. A 128-bit significand holds the exact
// product of this denominator and any supported hardware probability.
private @safe pure nothrow @nogc
bool hypergeometricExactQuantileReached(T)(size_t k, size_t N, size_t K,
    size_t n, T p, bool fallback)
{
    pragma(inline, false);
    import mir.combinatorics: binomial;

    static if (T.mant_dig > 64) {
        return fallback;
    } else {
        const denominator = binomial(N, n);
        if (denominator == 0)
            return fallback;
        const lower = n > N - K ? n - (N - K) : 0;
        ulong sum;
        for (size_t i = lower;; ++i) {
            sum += binomial(K, i) * binomial(N - K, n - i);
            if (i == k) break;
        }
        const left = Fp!128(sum);
        const right = Fp!128(p) * Fp!128(denominator);
        // Both positive coefficients are normalized, so exponents order them
        // first; only equal exponents require comparing the significands.
        return left.exponent != right.exponent
            ? left.exponent > right.exponent
            : left.coefficient >= right.coefficient;
    }
}

private @safe pure nothrow @nogc
bool hypergeometricQuantileReached(T)(size_t k, size_t N, size_t K,
    size_t n, T p, bool upper, T value)
{
    import std.math: abs;

    const T target = upper ? 1 - p : p;
    const reached = upper ? value <= target : value >= target;
    const lower = n > N - K ? n - (N - K) : 0;
    const last = n < K ? n : K;
    // This screen selects an exact comparison; it does not relax the quantile
    // inequality. Include subnormal spacing and accumulated summation error.
    if (abs(value - target) <= 32 * (T(last - lower) + 1) * T.epsilon *
        (abs(value) + target + T.min_normal))
        return hypergeometricExactQuantileReached(k, N, K, n, p, reached);
    return reached;
}

private
@safe pure nothrow @nogc
size_t hypergeometricInvCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const T p, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.direct)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    const lower = n > N - K ? n - (N - K) : 0;
    const upper = n < K ? n : K;
    size_t guess = lower;
    if (n < 0.1 * N) {
        if ((cast(T) n * K > 9 * cast(T)(N - K)) &&
            (cast(T) n * (N - K) > 9 * cast(T) K)) {
            guess = hypergeometricInvCDFImpl!(T, HypergeometricAlgo.approxNormalContinuityCorrection)(p, N, K, n);
        } else if (K < 0.1 * N) {
            guess = hypergeometricInvCDFImpl!(T, HypergeometricAlgo.approxPoisson)(p, N, K, n);
        } else {
            guess = hypergeometricInvCDFImpl!(T, HypergeometricAlgo.approxBinomial)(p, N, K, n);
        }
    }
    if (guess < lower) guess = lower;
    if (guess > upper) guess = upper;
    bool reached(size_t k, bool upperTail, T value) {
        return hypergeometricQuantileReached(k, N, K, n, p, upperTail, value);
    }
    if (p > T(0.5)) {
        // Compare the remaining probability directly. Adding masses to a CDF
        // near one can discard the tail and move the quantile to an endpoint.
        if (n < 0.1 * N) {
            // The approximation is usually within a few counts of the answer.
            // Re-evaluate each tail instead of subtracting nearly equal masses.
            if (reached(guess, true, hypergeometricCCDF!T(guess, N, K, n))) {
                while (guess > lower &&
                    reached(guess - 1, true, hypergeometricCCDF!T(guess - 1, N, K, n)))
                    --guess;
            } else {
                while (guess < upper) {
                    ++guess;
                    if (reached(guess, true, hypergeometricCCDF!T(guess, N, K, n)))
                        break;
                }
            }
            return guess;
        }
        size_t left = lower, right = upper;
        while (left < right) {
            const middle = left + (right - left) / 2;
            if (reached(middle, true, hypergeometricCCDF!T(middle, N, K, n)))
                right = middle;
            else
                left = middle + 1;
        }
        return left;
    }
    T cdfGuess = hypergeometricCDF!(T, hypergeometricAlgo)(guess, N, K, n);
    if (reached(guess, false, cdfGuess)) {
        while (guess > lower) {
            const previous = cdfGuess - hypergeometricPMF!(T, hypergeometricAlgo)(guess, N, K, n);
            if (!reached(guess - 1, false, previous)) break;
            --guess;
            cdfGuess = previous;
        }
    } else {
        while (guess < upper && !reached(guess, false, cdfGuess)) {
            ++guess;
            cdfGuess += hypergeometricPMF!(T, hypergeometricAlgo)(guess, N, K, n);
        }
    }
    return guess;
}

private
@safe pure @nogc nothrow
size_t hypergeometricInvCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const T p, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxBinomial)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.stat.distribution.binomial: binomialInvCDF;

    return binomialInvCDF(p, n, cast(T) K / N);
}

private
@safe pure @nogc nothrow
size_t hypergeometricInvCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const T p, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && hypergeometricAlgo == HypergeometricAlgo.approxPoisson)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.stat.distribution.poisson: poissonInvCDF, PoissonAlgo;

    // Using PoissonAlgo.direct because PoissonAlgo.gamma does not return the
    // same result
    return poissonInvCDF!(PoissonAlgo.direct)(p, cast(T) n * K / N);
}

private
@safe pure @nogc nothrow
size_t hypergeometricInvCDFImpl(T, HypergeometricAlgo hypergeometricAlgo)
        (const T p, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T && 
        (hypergeometricAlgo == HypergeometricAlgo.approxNormal || 
         hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection))
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    import mir.math.common: floor, sqrt;
    import mir.stat.distribution.normal: normalCDF, normalInvCDF;

    T location = (cast(T) n * K) / N;
    T scale = sqrt(n * (cast(T) K / N) * (cast(T) (N - K) / N) * (cast(T) (N - n) / (N - 1)));

    // Handles case where p is small or large, better than just using pLowerBound = 0 or pUpperBound = 1
    T pLowerBound = 0;
    T pUpperBound = 1;
    T lowerValue = 0;
    T upperValue = K;
    static if (hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection) {
        lowerValue += 0.5;
        upperValue -= 0.5;
    }
    pLowerBound = normalCDF(lowerValue, location, scale);
    pUpperBound = normalCDF(upperValue, location, scale);
    if (p <= pLowerBound) {
        return 0;
    } else if (p >= pUpperBound) {
        return K;
    }

    auto result = normalInvCDF(p, location, scale);
    static if (hypergeometricAlgo == HypergeometricAlgo.approxNormalContinuityCorrection) {
        result = result - 0.5;
    }
    return cast(size_t) floor(result);
}

/// Outcome of $(LREF hypergeometricInvCDFChecked).
enum HypergeometricInverseStatus
{
    /// The support exceeds the evaluation budget.
    supportLimit,
    /// The count satisfies the quantile or endpoint convention.
    found
}

/// Read count when status is found. Default initialization denotes an unresolved query.
struct HypergeometricInverseResult
{
    /// Outcome of the query.
    HypergeometricInverseStatus status = HypergeometricInverseStatus.supportLimit;
    /// Quantile or endpoint value when found.
    size_t count;
}

/++
Computes a checked hypergeometric inverse CDF for a represented Fp probability.
For an interior probability the result is the least supported count whose exact
CDF reaches $(D q). The comparison uses integer weights before rounding.

Params:
    q = finite cumulative probability in [0,1]
    N = population size
    K = number of successes in the population
    n = number of draws without replacement
    maxSupport = inclusive budget for possible outcomes, from zero through 1024 (default 256)

Returns:
    At zero, returns zero even if the lower support bound is positive. At one,
    returns the upper support bound. A deterministic distribution returns its
    sole count for positive probabilities. These cases are independent of the
    budget. At q = 1/2, a population with exactly half successes has median
    floor(n/2). Sampling exactly half the population gives median floor(K/2).
    Both symmetry results apply with any budget. Other queries return $(D supportLimit) if the support exceeds it.
+/
@safe pure nothrow @nogc
HypergeometricInverseResult hypergeometricInvCDFChecked(uint bits)(
    Fp!bits q, size_t N, size_t K, size_t n, size_t maxSupport = 256)
    in (K <= N && n <= N, "population margins must fit N")
    in (fpProbabilityValid(q), "q must be a finite probability in [0,1]")
    in (maxSupport <= 1024, "maxSupport must be at most 1024")
{
    import mir.stat.distribution.internal.fp_hypergeometric_tails: exactHypergeometricInverse;
    return exactHypergeometricInverse(q,N,K,n,maxSupport);
}

/// The CDF at zero is exactly 2/3. Adjacent represented inputs straddle the jump.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    const below = T(false,-64,UInt!64(0xaaaa_aaaa_aaaa_aaaaUL));
    const above = T(false,-64,UInt!64(0xaaaa_aaaa_aaaa_aaabUL));
    const left = hypergeometricInvCDFChecked(below,3,1,1);
    const right = hypergeometricInvCDFChecked(above,3,1,1);
    assert(left.status == HypergeometricInverseStatus.found && left.count == 0);
    assert(right.status == HypergeometricInverseStatus.found && right.count == 1);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias S = HypergeometricInverseStatus;
    static foreach (bits; [64u,128u,256u,512u]) {{
        alias T = Fp!bits;
        // 2^bits-1 is divisible by three. These are the two consecutive
        // represented values around the non-dyadic jump at 2/3.
        UInt!bits coefficient;
        coefficient.data[] = size_t.max;
        coefficient /= UInt!64(3);
        coefficient <<= 1;
        auto left = hypergeometricInvCDFChecked(T(false,-cast(long)bits,coefficient),3,1,1);
        coefficient += 1;
        auto right = hypergeometricInvCDFChecked(T(false,-cast(long)bits,coefficient),3,1,1);
        assert(left.status == S.found && left.count == 0);
        assert(right.status == S.found && right.count == 1);

        // The reversed scan must include equality at the exact 3/4 jump.
        const tie = hypergeometricInvCDFChecked(T(0.75),8,1,2);
        assert(tie.status == S.found && tie.count == 0);
        const tiny = T(false,long.min,UInt!bits(1));
        const reflected = hypergeometricInvCDFChecked(tiny,size_t.max,size_t.max-1,size_t.max-1);
        assert(reflected.status == S.found && reflected.count == size_t.max-2);
    }}
}

// Fp!32 is available on 32-bit targets. Check both scan directions using
// adjacent represented probabilities around the exact 1/3 and 2/3 jumps.
version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!32;
    foreach (K; 1 .. 3) {
        const exponent = K == 1 ? -32 : -33;
        const below = T(false,exponent,UInt!32(0xaaaa_aaaaU));
        const above = T(false,exponent,UInt!32(0xaaaa_aaabU));
        const left = hypergeometricInvCDFChecked(below,3,K,1);
        const right = hypergeometricInvCDFChecked(above,3,K,1);
        assert(left.status == HypergeometricInverseStatus.found && left.count == 0);
        assert(right.status == HypergeometricInverseStatus.found && right.count == 1);
    }
}

// Removing 63 draws reflects the support. Straddle a nontrivial jump using
// the exact numerator sum(C(K,i)*C(N-K,n-i)) and denominator C(N,n).
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    {
        static if (size_t.sizeof >= 4) {
            enum N = cast(size_t)4294967295UL;
            enum K = N/3;
            enum below = T(false, -151, UInt!128.fromHexString("8ed238afbb320ac10f1145cd66459eaa"));
            enum above = T(false, -151, UInt!128.fromHexString("8ed238afbb320ac10f1145cd66459eab"));
            const left = hypergeometricInvCDFChecked(below,N,K,N-63);
            const right = hypergeometricInvCDFChecked(above,N,K,N-63);
            assert(left.status == HypergeometricInverseStatus.found && left.count == K-42);
            assert(right.status == HypergeometricInverseStatus.found && right.count == K-41);
        }
    }
    {
        static if (size_t.sizeof >= 8) {
            enum N = cast(size_t)18446744073709551615UL;
            enum K = N/3;
            enum below = T(false, -151, UInt!128.fromHexString("8ed23acf89bd7cd8ec0506f0779c2131"));
            enum above = T(false, -151, UInt!128.fromHexString("8ed23acf89bd7cd8ec0506f0779c2132"));
            const left = hypergeometricInvCDFChecked(below,N,K,N-63);
            const right = hypergeometricInvCDFChecked(above,N,K,N-63);
            assert(left.status == HypergeometricInverseStatus.found && left.count == K-42);
            assert(right.status == HypergeometricInverseStatus.found && right.count == K-41);
        }
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    alias S = HypergeometricInverseStatus;
    assert(HypergeometricInverseResult.init.status == S.supportLimit);
    auto r = hypergeometricInvCDFChecked(T(0),5,3,4,0);
    assert(r.status == S.found && r.count == 0); // Lower support bound is two.
    r = hypergeometricInvCDFChecked(T(false,0,UInt!128(1)),5,3,4,0);
    assert(r.status == S.found && r.count == 3);
    r = hypergeometricInvCDFChecked(T(0.25),size_t.max,size_t.max,size_t.max,0);
    assert(r.status == S.found && r.count == size_t.max);
    r = hypergeometricInvCDFChecked(T(0.5),512,256,256,0);
    assert(r.status == S.found && r.count == 128);
    foreach (n; [63,255,1023]) {
        r = hypergeometricInvCDFChecked(T(0.5),2*n,n,n,n+1);
        assert(r.status == S.found && r.count == n/2);
        assert(hypergeometricInvCDFChecked(T(0.25),2*n,n,n,n).status == S.supportLimit);
    }
    // Away from the median, both larger workspaces use the general inverse.
    r = hypergeometricInvCDFChecked(T(0.25),128,64,64,65);
    assert(r.status == S.found && r.count == 30);
    r = hypergeometricInvCDFChecked(T(0.25),512,256,256,257);
    assert(r.status == S.found && r.count == 124);
    // Both reflections work with a positive lower support bound and no budget.
    enum rawHalf = T(false,-3,UInt!128(4));
    foreach (margins; [cast(size_t[2])[2048,2049], cast(size_t[2])[2049,2048]]) {
        const tails = hypergeometricTailsChecked!T(1024,4096,margins[0],margins[1],0);
        assert(tails.status == HypergeometricTailStatus.found);
        assert(tails.cdf == T(0.5) && tails.ccdf == T(0.5));
        r = hypergeometricInvCDFChecked(rawHalf,4096,margins[0],margins[1],0);
        assert(r.status == S.found && r.count == 1024);
    }
    // An even reflection has a middle atom. Only the median follows directly.
    assert(hypergeometricTailsChecked!T(1024,4096,2048,2048,0).status
        == HypergeometricTailStatus.supportLimit);
    assert(hypergeometricInvCDFChecked(rawHalf,4095,2048,2049,0).status == S.supportLimit);
    r = hypergeometricInvCDFChecked(rawHalf,size_t.max-1,size_t.max/2,size_t.max-2,0);
    assert(r.status == S.found && r.count == (size_t.max-2)/2);
    debug {
        import core.exception: AssertError;
        import std.exception: assertThrown;
        foreach (invalid; [T(-0.25),T(2),T(double.infinity),T(double.nan)])
            assertThrown!AssertError(hypergeometricInvCDFChecked(invalid,0,0,0));
        assertThrown!AssertError(hypergeometricInvCDFChecked(T(0),2,3,1));
        assertThrown!AssertError(hypergeometricInvCDFChecked(T(0),2,1,3));
        assertThrown!AssertError(hypergeometricInvCDFChecked(T(0),0,0,0,1025));
    }
}

/++
Computes the hypergeometric inverse cumulative distribution function (InvCDF).

For positive probabilities, results lie between `max(0, n - (N - K))` and
`min(n, K)`. At `p = 0`, this function retains its convention of returning zero
even when the smallest attainable number of successes is positive.

The direct algorithm resolves close probability comparisons exactly when
`C(N,n)` fits in an unsigned 64-bit integer and the probability type has at
most 64 significand bits. Larger cases retain floating-point tail comparisons.

Additional algorithms may be provided for calculating InvCDF that allow trading off
time and accuracy. If `approxPoisson` is provided, `PoissonAlgo.direct` is assumed.
This is different from other functions that use `PoissonAlgo.gamma` since in this
case it does not provide the same result.

Setting `hypergeometricAlgo = HypergeometricAlgo.direct` results in direct
summation being used, which can result in significant slowdowns for large values
of `k`. 

The endpoint rules below apply to every algorithm. Zero is a boundary
convention at $(D p == 0), not necessarily an attainable outcome.

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D p == 0)) $(TD $(D 0), even when $(D lower > 0)))
    $(TR $(TD $(D p == 1)) $(TD $(D upper)))
    $(TR $(TD $(D lower == upper) and $(D p > 0)) $(TD $(D upper)))
    $(TR $(TD $(D p < 0), $(D p > 1), or NaN) $(TD Contract violation))
    $(TR $(TD $(D K > N) or $(D n > N)) $(TD Contract violation))
)

Params:
    p = cumulative probability in $(D [0, 1])
    N = total population size
    K = number of relevant objects in population
    n = number of draws

See_also: $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution)
+/
@safe pure @nogc nothrow
size_t hypergeometricInvCDF(T, HypergeometricAlgo hypergeometricAlgo = HypergeometricAlgo.direct)
        (const T p, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (p >= 0, "p must be greater than or equal to 0")
    in (p <= 1, "p must be less than or equal to 1")
{
    // Preserve the existing p=0 convention; positive probabilities are
    // bounded by the actual support, which need not begin at zero.
    if (n == 0 || p == 0)
        return 0;
    const lower = n > N - K ? n - (N - K) : 0;
    const upper = n < K ? n : K;
    if (lower == upper || p == 1)
        return upper;
    const result = hypergeometricInvCDFImpl!(T, hypergeometricAlgo)(p, N, K, n);
    return result < lower ? lower : result > upper ? upper : result;
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricInvCDF(T, string hypergeometricAlgo)
{
    mixin("alias hypergeometricInvCDF = .hypergeometricInvCDF!(T, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

/// ditto
@safe pure nothrow @nogc
template hypergeometricInvCDF(string hypergeometricAlgo)
{
    mixin("alias hypergeometricInvCDF = .hypergeometricInvCDF!(double, HypergeometricAlgo." ~ hypergeometricAlgo ~ ");");
}

/// Sampling without replacement can make the lowest attainable count positive.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    // Draw three objects from four, of which three have the desired feature.
    // Exactly two draws have the feature when the omitted object is one of those three.
    assert(hypergeometricPMF(2, 4, 3, 3) == 0.75);
    assert(hypergeometricCDF(3, 4, 3, 3) == 1);
    assert(hypergeometricCCDF(3, 4, 3, 3) == 0);
    assert(hypergeometricInvCDF(0.0, 4, 3, 3) == 0); // Endpoint convention.
    assert(hypergeometricInvCDF(0.5, 4, 3, 3) == 2);
    assert(hypergeometricInvCDF(1.0, 4, 3, 3) == 3);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;

    0.0.hypergeometricInvCDF(40, 15, 20).should == 0;
    0.1.hypergeometricInvCDF(40, 15, 20).should == 6;
    0.2.hypergeometricInvCDF(40, 15, 20).should == 6;
    0.3.hypergeometricInvCDF(40, 15, 20).should == 7;
    0.4.hypergeometricInvCDF(40, 15, 20).should == 7;
    0.5.hypergeometricInvCDF(40, 15, 20).should == 7;
    0.6.hypergeometricInvCDF(40, 15, 20).should == 8;
    0.7.hypergeometricInvCDF(40, 15, 20).should == 8;
    0.8.hypergeometricInvCDF(40, 15, 20).should == 9;
    0.9.hypergeometricInvCDF(40, 15, 20).should == 9;
    1.0.hypergeometricInvCDF(40, 15, 20).should == 15;
}

// Check n=0 condition
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;

    0.0.hypergeometricInvCDF(7, 4, 0).should == 0;
    0.5.hypergeometricInvCDF(7, 4, 0).should == 0;
    1.0.hypergeometricInvCDF(7, 4, 0).should == 0;
}

/// Alternate algorithms
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: shouldApprox;
    import mir.math.common: exp;

    // Can approximate hypergeometric with binomial distribution
    0.5.hypergeometricInvCDF!"approxBinomial"(750_000, 250_000, 50).shouldApprox!double == 17;
    // Can approximate hypergeometric with poisson distribution
    0.4.hypergeometricInvCDF!"approxPoisson"(100_000, 100, 5_000).shouldApprox!double == 4;
    // Can approximate hypergeometric with normal distribution
    0.6.hypergeometricInvCDF!"approxNormal"(10_000, 7_500, 5_000).shouldApprox!double == 3755;
    // Can approximate hypergeometric with normal distribution
    0.6.hypergeometricInvCDF!"approxNormalContinuityCorrection"(10_000, 7_500, 5_000).shouldApprox!double(1) == 3755;
}

// test approxNormal / approxNormalContinuityCorrection
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: floor, sqrt;
    import mir.stat.distribution.normal: normalInvCDF;
    import mir.test: should;

    size_t N = 50;
    size_t K = 15;
    size_t n = 25;
    double location = cast(double) (n * K) / N;
    double scale = sqrt(n * (cast(double) K / N) * (cast(double) (N - K) / N) * (cast(double) (N - n) / (N - 1)));
    0.0000001.hypergeometricInvCDF!"approxNormal"(N, K, n).should == 0;
    0.0000001.hypergeometricInvCDF!"approxNormalContinuityCorrection"(N, K, n).should == 0;
    0.9999999.hypergeometricInvCDF!"approxNormal"(N, K, n).should == K;
    0.9999999.hypergeometricInvCDF!"approxNormalContinuityCorrection"(N, K, n).should == K;
    double checkValue;
    for (double x = 0.05; x < 1; x = x + 0.05) {
        checkValue = normalInvCDF(x, location, scale);
        x.hypergeometricInvCDF!"approxNormal"(N, K, n).should == floor(checkValue);
        x.hypergeometricInvCDF!"approxNormalContinuityCorrection"(N, K, n).should == floor(checkValue - 0.5);
    }
}

// A rounded CDF must not erase which side of a rational boundary p lies on.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: nextDown, nextUp;
    import std.meta: AliasSeq;

    // Binary double(.01) lies above 1/100; the next lower double lies below.
    assert(hypergeometricInvCDF(0.01, 100, 1, 99) == 1);
    assert(hypergeometricInvCDF(0.01.nextDown, 100, 1, 99) == 0);
    assert(hypergeometricInvCDF(0.01, 100, 99, 1) == 1);
    assert(hypergeometricInvCDF(0.01.nextDown, 100, 99, 1) == 0);
    static foreach (T; AliasSeq!(float, double, real)) {{
        // CDF(0)=3/4 exactly. Equality selects zero, not the next count.
        assert(hypergeometricInvCDF(T(0.75).nextDown, 4, 1, 1) == 0);
        assert(hypergeometricInvCDF(T(0.75), 4, 1, 1) == 0);
        assert(hypergeometricInvCDF(T(0.75).nextUp, 4, 1, 1) == 1);
        assert(hypergeometricInvCDF(T(0.25), 4, 1, 3) == 0);
        assert(hypergeometricInvCDF(T(0.25).nextUp, 4, 1, 3) == 1);
        // The same boundary with a positive lower support endpoint.
        assert(hypergeometricInvCDF(T(0.75), 4, 3, 3) == 2);
        assert(hypergeometricInvCDF(T(0.75).nextUp, 4, 3, 3) == 3);
    }}
}

// Upper-tail quantiles use exact rational comparisons as independent references.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;

    // Sum C(K,j)*C(N-K,n-j) and compare with p*C(N,n) using integers.
    // These probabilities are exact binary fractions, not rounded CDF values.
    static foreach (T; AliasSeq!(double, real)) {{
        const p = T(1) - T(double.epsilon / 2);
        assert(hypergeometricInvCDF(p, 100, 50, 50) == 44);
        assert(hypergeometricInvCDF(p, 250, 25, 25) == 18);
        assert(hypergeometricInvCDF(p, 1000, 100, 500) == 87);
        assert(hypergeometricInvCDF(p, 1000, 500, 100) == 87);
        assert(hypergeometricInvCDF(p, 1000, 500, 500) == 315);
        assert(hypergeometricInvCDF(p, 1000, 500, 9) == 9);
    }}
    const p = 1.0f - float.epsilon / 2;
    assert(hypergeometricInvCDF(p, 100, 50, 50) == 38);
    assert(hypergeometricInvCDF(p, 250, 25, 25) == 12);
    assert(hypergeometricInvCDF(p, 1000, 500, 500) == 292);
}

// Refine a normal-based guess to the exact discrete quantile.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    // Exact integer combination sums establish these quantiles. In particular,
    // the upper-half search must advance beyond its continuity-corrected guess.
    const double[6] queries = [0.01, 0.1, 0.25, 0.5, 0.75, 0.99];
    const size_t[6] expected = [17, 21, 23, 25, 27, 33];
    foreach (i, p; queries)
        assert(hypergeometricInvCDF(p, 1000, 500, 50) == expected[i]);

    // A binomial guess can overshoot in the lower half; refine it downward.
    assert(hypergeometricInvCDF(0.49, 100, 93, 9) == 8);

    // Symmetry gives CDF(24)=1/2 although C(100,49) exceeds ulong.
    // The close-comparison path must retain its floating-point fallback.
    assert(hypergeometricInvCDF(0.5, 100, 50, 49) == 24);
}

// test alternate direct guess paths
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    static immutable size_t[] Ns = [120, 100, 200];
    static immutable size_t[] Ks = [ 50,  50,   9];
    static immutable size_t[] ns = [ 10,   9,   1];

    size_t value;
    for (size_t i; i < Ns.length; i++) {
        for (double x = 0.01; x < 1; x = x + 0.01) {
            value = x.hypergeometricInvCDF(Ns[i], Ks[i], ns[i]);
            assert(value.hypergeometricCDF(Ns[i], Ks[i], ns[i]) >= x);
            if (value > 1)
                assert((value - 1).hypergeometricCDF(Ns[i], Ks[i], ns[i]) < x);
        }
    }
}

// Used only for more than 64 draws and expected successes below 1/4.
// Those conditions imply N > 4*draws^2 and keep the series arguments small.
private @safe pure nothrow @nogc
T hypergeometricLogNoSuccess(T)(size_t N, size_t K, size_t n)
{
    import std.math: log1p;
    T log1pmx(T x) {
        // log(1+x)-x, without subtracting nearly equal floating-point values.
        T power = -x * x;
        T sum = power / 2;
        for (uint j = 3;; ++j) {
            power *= -x;
            const next = sum + power / j;
            if (next == sum) return sum;
            sum = next;
        }
    }
    const T population = N, draws = n, successes = K;
    const T a = N - K, b = N - n, c = N - K - n;
    // Expand log((N-K)! (N-n)! / (N! (N-K-n)!)) around N.
    // Remove cancelling linear terms analytically; the remaining terms have
    // the scale of the log probability, even when that probability is near one.
    const T main = (a + T(0.5)) * log1pmx(draws / c) +
        (b + T(0.5)) * log1pmx(-draws / population) +
        draws * ((draws + T(0.5)) / c + (draws - T(0.5)) / population +
                 log1p(-(successes + draws) / population));
    // First Stirling-correction difference, factored to preserve cancellation.
    const T correction = -(draws / population) * (successes / a) *
        ((population + c) / b) / c / 12;
    const T ia = 1 / a, ib = 1 / b, ip = 1 / population, ic = 1 / c;
    const T third = -(ia*ia*ia + ib*ib*ib - ip*ip*ip - ic*ic*ic) / 360;
    return main + correction + third;
}

/++
Computes the hypergeometric log probability mass function (LPMF).

Counts retain their full `size_t` width. For large populations the hardware
overloads use binomial log probabilities to avoid subtracting large log-factorials. Outcomes with probability
close to one have a separate calculation that preserves their small negative log.

Use $(D hypergeometricLPMF!(Fp!bits)) to evaluate the logarithm directly
at extended precision. Factorial terms are combined with 320 extra fractional
bits before rounding the result. This retains small negative logarithms when
a mass rounds to one and finite logarithms when a mass underflows. The guarded
calculation does not guarantee universal correct rounding.

Returns the natural logarithm of $(D P(X == k)).

Special values:
$(TABLE
    $(TR $(TH Input) $(TH Result))
    $(TR $(TD $(D n == 0) or $(D K == 0) (so $(D k == 0))) $(TD $(D 0)))
    $(TR $(TD $(D n == N) or $(D K == N) (at the sole allowed outcome)) $(TD $(D 0)))
    $(TR $(TD $(D K > N) or $(D n > N)) $(TD Contract violation))
    $(TR $(TD $(D k < lower) or $(D k > upper)) $(TD Contract violation))
)

Params:
    k = value to evaluate LPMF (e.g. number of correct draws of object of interest)
    N = total population size
    K = number of relevant objects in population
    n = number of draws

See_also: $(LINK2 https://en.wikipedia.org/wiki/Hypergeometric_distribution, Hypergeometric Distribution)
+/
@safe pure @nogc nothrow
T hypergeometricLPMF(T = double)(const size_t k, const size_t N, const size_t K, const size_t n)
    if (isFloatingPoint!T)
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "k must be less than or equal to K")
    in (n - k <= N - K, "`N - K` must be greater than or equal to `n - k`")
{
    import mir.math.internal.log_binomial: logBinomialCoefficient;
    import mir.stat.distribution.binomial: binomialLPMF;
    import std.math: log1p;

    if (n == 0 || K == 0 || n == N || K == N)
        return 0;

    // Complement draws and successes, then exchange their roles, so draws
    // is the smallest of n, K, N-n and N-K. These symmetries preserve the PMF.
    size_t draws = n, successes = K, observed = k;
    if (draws > N - draws) {
        draws = N - draws;
        observed = successes - observed;
    }
    if (successes > N - successes) {
        successes = N - successes;
        observed = draws - observed;
    }
    if (draws > successes) {
        const temp = draws;
        draws = successes;
        successes = temp;
    }
    // A short no-success product preserves log probabilities close to zero,
    // where subtracting two binomial log probabilities would lose digits.
    if (observed == 0 && draws <= 64) {
        T result = 0, correction = 0;
        foreach (size_t i; 0 .. draws) {
            const term = log1p(-cast(T)successes / (N - i)) - correction;
            const next = result + term;
            correction = (next - result) - term;
            result = next;
        }
        return result;
    }
    // Retain the existing factorial-based calculation for small populations.
    if (N < 2048)
        return logBinomialCoefficient(K, cast(uint)k) +
            logBinomialCoefficient(N - K, cast(uint)(n - k)) -
            logBinomialCoefficient(N, cast(uint)n);

    if (observed == 0 && draws * (cast(T)successes / N) < T(0.25))
        return hypergeometricLogNoSuccess!T(N, successes, draws);

    // Independent binomials with a common p, conditioned on their total,
    // have this hypergeometric distribution. The powers of p and 1-p cancel:
    // B(observed; successes,p) B(draws-observed; N-successes,p) / B(draws; N,p).
    // p=draws/N centers the denominator. The complements above keep p <= 1/2
    // and prevent a draw count near N from rounding this probability to one.
    // binomialLPMF already evaluates large counts in real. Keep its results
    // in that type until subtraction, rather than rounding each one to float.
    const real p = cast(real)draws / N;
    return binomialLPMF(observed, successes, p) +
        binomialLPMF(draws - observed, N - successes, p) -
        binomialLPMF(draws, N, p);
}

/// ditto
@safe pure nothrow @nogc
T hypergeometricLPMF(T)(const size_t k, const size_t N, const size_t K, const size_t n)
    if (is(T == Fp!bits, uint bits))
    in (K <= N, "K must be less than or equal to N")
    in (n <= N, "n must be less than or equal to N")
    in (k <= n, "n - k must be greater than or equal to zero")
    in (k <= K, "K must be greater than or equal to k")
    in (n - k <= N - K, "n - k must be less than or equal to N - K")
{
    if (n == 0 || K == 0 || n == N || K == N)
        return T(0);

    import mir.stat.distribution.internal.fp_log_factorial: CountLog;
    enum bits = typeof(T.init.coefficient).sizeof * 8;
    alias C = CountLog!bits;
    alias f = C.factorialFixed;

    // -log(P) = log(N!) + sum(log(cell!)) - sum(log(margin!)).
    // Each nondegenerate outcome has a neighbor whose mass is at least
    // 1/N^2 times its own (by the adjacent-mass ratio). Thus even a mass
    // close to one has -log(P) >= log(1 + 1/N^2). Keep the factorials on
    // the same grid through subtraction, including at full-width counts.
    // Form the last cell by subtracting from N-K to avoid count overflow.
    auto populationAndCells = f(N) + f(k) + f(K-k) + f(n-k) + f((N-K)-(n-k));
    auto margins = f(K) + f(N-K) + f(n) + f(N-n);
    assert(populationAndCells > margins);
    auto result = T(populationAndCells - margins);
    result.exponent -= C.fractionBits;
    result.sign = true;
    return result;
}

/// Request an extended-precision log mass directly.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fp: Fp;
    auto value = hypergeometricLPMF!(Fp!128)(0, size_t.max, 1, 1);
    assert(value.sign && value.coefficient != 0);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias T = Fp!128;
    const size_t[4][5] deterministic = [[0,0,0,0], [0,7,3,0], [0,7,0,4], [3,7,3,7], [4,7,7,4]];
    foreach (params; deterministic) {
        auto value = hypergeometricLPMF!T(params[0],params[1],params[2],params[3]);
        assert(!value.sign && value == T(0));
    }
    debug {
        import core.exception: AssertError;
        import std.exception: assertThrown;
        const size_t[4][5] invalid = [[0,3,4,2], [0,3,2,4], [3,4,3,2], [3,4,2,3], [0,4,3,3]];
        foreach (params; invalid)
            assertThrown!AssertError(hypergeometricLPMF!T(params[0],params[1],params[2],params[3]));
    }
}

// BEGIN Fp hypergeometric log references
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!64;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(0UL, 18446744073709551615UL, 1UL, 1UL, T(true, -127, UInt!64.fromHexString("8000000000000001"))),
        Reference(1UL, 18446744073709551615UL, 1UL, 1UL, T(true, -58, UInt!64.fromHexString("b17217f7d1cf79ac"))),
        Reference(0UL, 18446744073709551615UL, 67UL, 65UL, T(true, -115, UInt!64.fromHexString("8818000000000023"))),
        Reference(0UL, 18446744073709551615UL, 1UL, 18446744073709551614UL, T(true, -58, UInt!64.fromHexString("b17217f7d1cf79ac"))),
        Reference(18446744073709551613UL, 18446744073709551615UL, 18446744073709551614UL, 18446744073709551614UL, T(true, -127, UInt!64.fromHexString("8000000000000001"))),
        Reference(4611686018427387903UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -59, UInt!64.fromHexString("adb4f2ea6de22f3b"))),
        Reference(0UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, 0, UInt!64.fromHexString("b17217f7d1cf7969"))),
        Reference(2UL, 12UL, 5UL, 6UL, T(true, -64, UInt!64.fromHexString("f884f794d7432cba"))),
        Reference(3UL, 7UL, 5UL, 5UL, T(true, -64, UInt!64.fromHexString("bdef9b174b336e62"))),
        Reference(4UL, 10UL, 4UL, 7UL, T(true, -63, UInt!64.fromHexString("e5585fd151001191"))),
        Reference(0UL, 4294967295UL, 1UL, 1UL, T(true, -95, UInt!64.fromHexString("80000000c0000001"))),
        Reference(1073741823UL, 4294967295UL, 2147483647UL, 2147483647UL, T(true, -60, UInt!64.fromHexString("a9f7cddd15f4e4ca"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(0UL, 18446744073709551615UL, 1UL, 1UL, T(true, -191, UInt!128.fromHexString("8000000000000000c000000000000001"))),
        Reference(4611686018427387903UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -123, UInt!128.fromHexString("adb4f2ea6de22f3ab7eb5cde8dd49045"))),
        Reference(2UL, 12UL, 5UL, 6UL, T(true, -128, UInt!128.fromHexString("f884f794d7432cba3aa5f055f82203e2"))),
        Reference(0UL, 4294967295UL, 1UL, 1UL, T(true, -159, UInt!128.fromHexString("80000000c00000012aaaaaac8aaaaaae"))),
        Reference(1073741823UL, 4294967295UL, 2147483647UL, 2147483647UL, T(true, -124, UInt!128.fromHexString("a9f7cddd15f4e4c999f306250db629dc"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!128;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(1UL, 18446744073709551615UL, 1UL, 1UL, T(true, -122, UInt!128.fromHexString("b17217f7d1cf79abc5e3b39803f2f6af"))),
        Reference(0UL, 18446744073709551615UL, 67UL, 65UL, T(true, -179, UInt!128.fromHexString("88180000000000235a3c000000000ab1"))),
        Reference(0UL, 18446744073709551615UL, 1UL, 18446744073709551614UL, T(true, -122, UInt!128.fromHexString("b17217f7d1cf79abc5e3b39803f2f6af"))),
        Reference(18446744073709551613UL, 18446744073709551615UL, 18446744073709551614UL, 18446744073709551614UL, T(true, -191, UInt!128.fromHexString("8000000000000000c000000000000001"))),
        Reference(0UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -64, UInt!128.fromHexString("b17217f7d1cf7969054d405e01ff2abb"))),
        Reference(3UL, 7UL, 5UL, 5UL, T(true, -128, UInt!128.fromHexString("bdef9b174b336e61f152cb76200b3459"))),
        Reference(4UL, 10UL, 4UL, 7UL, T(true, -127, UInt!128.fromHexString("e5585fd15100119136fea076849739b2"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!256;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(0UL, 18446744073709551615UL, 1UL, 1UL, T(true, -319, UInt!256.fromHexString("8000000000000000c0000000000000012aaaaaaaaaaaaaac8aaaaaaaaaaaaaae"))),
        Reference(4611686018427387903UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -251, UInt!256.fromHexString("adb4f2ea6de22f3ab7eb5cde8dd490456b619370740957251b627afe6cdd9b34"))),
        Reference(2UL, 12UL, 5UL, 6UL, T(true, -256, UInt!256.fromHexString("f884f794d7432cba3aa5f055f82203e1a21592b19fc943ca11a43c5c313da398"))),
        Reference(0UL, 4294967295UL, 1UL, 1UL, T(true, -287, UInt!256.fromHexString("80000000c00000012aaaaaac8aaaaaadc44444498444444d568d68e67d68d6aa"))),
        Reference(1073741823UL, 4294967295UL, 2147483647UL, 2147483647UL, T(true, -252, UInt!256.fromHexString("a9f7cddd15f4e4c999f306250db629db95cfe3baa7e05e831d1e4505492d7e10"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!256;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(1UL, 18446744073709551615UL, 1UL, 1UL, T(true, -250, UInt!256.fromHexString("b17217f7d1cf79abc5e3b39803f2f6af3ef343267298b62d88b7c2063655a4d7"))),
        Reference(0UL, 18446744073709551615UL, 67UL, 65UL, T(true, -307, UInt!256.fromHexString("88180000000000235a3c000000000ab0effd55555558e4d55d535555569a827d"))),
        Reference(0UL, 18446744073709551615UL, 1UL, 18446744073709551614UL, T(true, -250, UInt!256.fromHexString("b17217f7d1cf79abc5e3b39803f2f6af3ef343267298b62d88b7c2063655a4d7"))),
        Reference(18446744073709551613UL, 18446744073709551615UL, 18446744073709551614UL, 18446744073709551614UL, T(true, -319, UInt!256.fromHexString("8000000000000000c0000000000000012aaaaaaaaaaaaaac8aaaaaaaaaaaaaae"))),
        Reference(0UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -192, UInt!256.fromHexString("b17217f7d1cf7969054d405e01ff2aba80b70dbbb7560b00a0169c89f1b9d3f8"))),
        Reference(3UL, 7UL, 5UL, 5UL, T(true, -256, UInt!256.fromHexString("bdef9b174b336e61f152cb76200b3458800a5d569d04e9b0dce4bf9fbc7f41fd"))),
        Reference(4UL, 10UL, 4UL, 7UL, T(true, -255, UInt!256.fromHexString("e5585fd15100119136fea076849739b27f83c300153ca20ee3d28322ee7a17dc"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!512;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(0UL, 18446744073709551615UL, 1UL, 1UL, T(true, -575, UInt!512.fromHexString("8000000000000000c0000000000000012aaaaaaaaaaaaaac8aaaaaaaaaaaaaadc444444444444449844444444444444d568d68d68d68d69d58d68d68d68d68f3"))),
        Reference(4611686018427387903UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -507, UInt!512.fromHexString("adb4f2ea6de22f3ab7eb5cde8dd490456b619370740957251b627afe6cdd9b3412466baa660d6604e60e86fb4c6057e0ef11dbe051323934c0eb9fc79aad6421"))),
        Reference(2UL, 12UL, 5UL, 6UL, T(true, -512, UInt!512.fromHexString("f884f794d7432cba3aa5f055f82203e1a21592b19fc943ca11a43c5c313da39816843e45ceb480799efde193d57e4029a347951d10d02d826050941cf0d79ce8"))),
        Reference(0UL, 4294967295UL, 1UL, 1UL, T(true, -543, UInt!512.fromHexString("80000000c00000012aaaaaac8aaaaaadc44444498444444d568d68e67d68d6a9cc64c67f8b2cb3283855b4918156d0d68f33de4109783eb09cb05ea84b3f7191"))),
        Reference(1073741823UL, 4294967295UL, 2147483647UL, 2147483647UL, T(true, -508, UInt!512.fromHexString("a9f7cddd15f4e4c999f306250db629db95cfe3baa7e05e831d1e4505492d7e105a163588aeade75dc2e93939fe63f2e3eb6c2663ebee831c58f6717a40b8c1b0"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
version(mir_stat_test_slow_numerics)
@safe pure nothrow @nogc unittest
{
    import mir.bignum.fixed: UInt;
    alias T = Fp!512;
    struct Reference { ulong k, N, K, n; T value; }
    enum references = [
        Reference(1UL, 18446744073709551615UL, 1UL, 1UL, T(true, -506, UInt!512.fromHexString("b17217f7d1cf79abc5e3b39803f2f6af3ef343267298b62d88b7c2063655a4d6916320cb18965742ff7330d928d7f8eeca61e168f46b547759f82537b253c6c6"))),
        Reference(0UL, 18446744073709551615UL, 67UL, 65UL, T(true, -563, UInt!512.fromHexString("88180000000000235a3c000000000ab0effd55555558e4d55d535555569a827c90ed5555cf8743107b54002fd1a408c5169137e61c9a85f2fa994dedb98b5af2"))),
        Reference(0UL, 18446744073709551615UL, 1UL, 18446744073709551614UL, T(true, -506, UInt!512.fromHexString("b17217f7d1cf79abc5e3b39803f2f6af3ef343267298b62d88b7c2063655a4d6916320cb18965742ff7330d928d7f8eeca61e168f46b547759f82537b253c6c6"))),
        Reference(18446744073709551613UL, 18446744073709551615UL, 18446744073709551614UL, 18446744073709551614UL, T(true, -575, UInt!512.fromHexString("8000000000000000c0000000000000012aaaaaaaaaaaaaac8aaaaaaaaaaaaaadc444444444444449844444444444444d568d68d68d68d69d58d68d68d68d68f3"))),
        Reference(0UL, 18446744073709551615UL, 9223372036854775807UL, 9223372036854775807UL, T(true, -448, UInt!512.fromHexString("b17217f7d1cf7969054d405e01ff2aba80b70dbbb7560b00a0169c89f1b9d3f7d8c0d2bf06796b9ae19c8a1d4b21327434b801426ff08a1e5085c7bd2026635d"))),
        Reference(3UL, 7UL, 5UL, 5UL, T(true, -512, UInt!512.fromHexString("bdef9b174b336e61f152cb76200b3458800a5d569d04e9b0dce4bf9fbc7f41fc8fbcf4d5cd56861db0523387c6becfe788ef775e79f46b8d7f0e8de4504b28d4"))),
        Reference(4UL, 10UL, 4UL, 7UL, T(true, -511, UInt!512.fromHexString("e5585fd15100119136fea076849739b27f83c300153ca20ee3d28322ee7a17dc4927fc793d5922745303a517274a54f327c5619e6fefeef2fb478a0d10c73f45"))),
    ];
    foreach (r; references) {
        if (r.N > size_t.max) continue;
        assert(hypergeometricLPMF!T(cast(size_t)r.k, cast(size_t)r.N,
            cast(size_t)r.K, cast(size_t)r.n) == r.value);
    }
}
// END Fp hypergeometric log references

///
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: log;
    import mir.test: shouldApprox;

    0.hypergeometricLPMF(7, 4, 3).shouldApprox == log(0.02857143);
    1.hypergeometricLPMF(7, 4, 3).shouldApprox == log(0.3428571);
    2.hypergeometricLPMF(7, 4, 3).shouldApprox == log(0.5142857);
    3.hypergeometricLPMF(7, 4, 3).shouldApprox == log(0.1142857);
}

// Actual support and deterministic draws apply to every approximation.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    static foreach (algo; __traits(allMembers, HypergeometricAlgo)) {{
        enum a = __traits(getMember, HypergeometricAlgo, algo);
        assert(hypergeometricInvCDF!(double, a)(1.0, 10, 8, 4) == 4);
        assert(hypergeometricPMF!a(3, 10, 3, 10) == 1);
        assert(hypergeometricCDF!a(3, 10, 3, 10) == 1);
        assert(hypergeometricCCDF!a(3, 10, 3, 10) == 0);
        assert(hypergeometricInvCDF!(double, a)(0.5, 10, 3, 10) == 3);
    }}
    assert(hypergeometricInvCDF(0.5, 10, 8, 4) == 3);
    assert(hypergeometricInvCDF(0.01, 10, 8, 4) == 2);
    assert(hypergeometricInvCDF(0.99, 10, 8, 4) == 4);
    assert(hypergeometricInvCDF(0.0, 10, 8, 4) == 0);
    assert(hypergeometricPMF(1, size_t.max, 1, 1) > 0);
}

// Coefficients exceed ulong even though the probabilities are ordinary.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.test: shouldApprox;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real)) {
        hypergeometricPMF!T(25, 100, 50, 50).shouldApprox == T(0.15838466116133042726L);
        hypergeometricCDF!T(25, 100, 50, 50).shouldApprox == T(0.57919233058066521363L);
        hypergeometricCCDF!T(25, 100, 50, 50).shouldApprox == T(0.42080766941933478637L);
        assert(hypergeometricPMF!T(0, 20000, 10000, 10000) == 0);
        assert(hypergeometricCDF!T(0, 20000, 10000, 10000) == 0);
    }
    // Store the binary64 results before comparing subnormals on x87.
    const double mass = hypergeometricPMF(99, 2000, 1000, 1000);
    assert(mass == 0x0.0000000000005p-1022);
    const double lower = hypergeometricCDF(99, 2000, 1000, 1000);
    assert(lower == 0x0.0000000000005p-1022);
    const double upper = hypergeometricCCDF(900, 2000, 1000, 1000);
    assert(upper == 0x0.0000000000005p-1022);
    static if (size_t.sizeof == 8) {
        import std.math: abs;
        static foreach (T; AliasSeq!(float, double, real)) {{
            const T expected = 1 / cast(T)(1_000_000_000_000_000_000UL);
            assert(abs(hypergeometricCCDF!T(0, 1_000_000_000_000_000_000UL, 1, 1)
                / expected - 1) < 8 * T.epsilon);
            const T edge = 1 / cast(T)(size_t.max);
            assert(abs(hypergeometricCCDF!T(size_t.max - 2, size_t.max,
                size_t.max - 1, size_t.max - 1) / edge - 1) < 8 * T.epsilon);
        }}
    }
}

// Large-count and near-one references evaluated with 100-digit log-gamma arithmetic.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: log, log1p;
    import mir.math.common: approxEqual;
    static foreach (T; AliasSeq!(float, double, real)) {{
        assert(hypergeometricLPMF!T(3, 10, 3, 10) == 0);
        assert(approxEqual(hypergeometricLPMF!T(0, 16900, 65, 65),
            T(-0.250958420923428801083239829061741746756006075L), 64*T.epsilon, 0));
        assert(approxEqual(hypergeometricLPMF!T(0, 16901, 65, 65),
            T(-0.250943515232362117688059964756904267400091569L), 64*T.epsilon, 0));
        assert(approxEqual(hypergeometricLPMF!T(200, 1000000, 10000, 20000),
            T(-3.55338757338537526311047126385461753777997241L), 64*T.epsilon, 0));
        static if (size_t.sizeof == 8) {
            assert(approxEqual(hypergeometricLPMF!T(4294967296UL, 4294967297UL,
                4294967296UL, 4294967296UL), -log(cast(T)(4294967297UL)), 64*T.epsilon, 0));
            assert(approxEqual(hypergeometricLPMF!T(500000000000UL, 2000000000000UL,
                1000000000000UL, 1000000000000UL),
                T(-13.6947283203294038817624302823245380332766312L), 64*T.epsilon, 0));
            assert(approxEqual(hypergeometricLPMF!T(0, size_t.max, 10000, 10000),
                T(-5.42101086242752510892007785392312318400784217e-12L), 64*T.epsilon, 0));
            // Older Phobos versions return real from log1p even for float
            // and double arguments. Round the reference to the requested
            // result type before comparing it exactly.
            const T expected = cast(T) log1p(-1 / cast(T)(size_t.max));
            assert(hypergeometricLPMF!T(0, size_t.max, 1, 1) == expected);
            // Exchanging draws/successes and complementing either preserves mass.
            const value = hypergeometricLPMF!T(10, 1000000000000UL, 1000, 2000);
            assert(approxEqual(hypergeometricLPMF!T(10, 1000000000000UL, 2000, 1000), value, 64*T.epsilon, 0));
            assert(approxEqual(hypergeometricLPMF!T(990, 1000000000000UL, 1000, 999999998000UL), value, 64*T.epsilon, 0));
            assert(approxEqual(hypergeometricLPMF!T(1990, 1000000000000UL, 999999999000UL, 2000), value, 64*T.epsilon, 0));
        }
    }}
}

// C(4,k)*C(4,2-k)/C(8,2), with exactly represented inverse queries.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.bignum.fixed: UInt;
    import mir.math.common: fabs, log;
    enum uint[3][3] references = [[3,3,11],[8,11,3],[3,14,0]];
    enum double[3] queries = [0.125,0.5,0.875];
    static foreach (T; AliasSeq!(float, double, real, Fp!64)) {{
        static if (is(T == Fp!64)) {
            enum T[3] lower = [T(false,-66,UInt!64(15811494920322472814UL)),T(false,-64,UInt!64(14493870343628933413UL)),T(false,-63,UInt!64(9223372036854775808UL))];
            enum T[3] upper = [T(false,-64,UInt!64(14493870343628933413UL)),T(false,-66,UInt!64(15811494920322472814UL)),T(0)];
        }
        foreach (k, row; references) {
            const expectedMass = row[0] / 14.0;
            enum tolerance = is(T == float) ? 2e-6 : 2e-14;
            assert(fabs(cast(double)hypergeometricPMF!T(k,8,4,2) - expectedMass) <= tolerance);
            assert(fabs(cast(double)hypergeometricLPMF!T(k,8,4,2) - log(expectedMass)) <= tolerance);
            static if (isFloatingPoint!T) {
                assert(fabs(cast(double)hypergeometricCDF!T(k,8,4,2) - row[1]/14.0) <= tolerance);
                assert(fabs(cast(double)hypergeometricCCDF!T(k,8,4,2) - row[2]/14.0) <= tolerance);
                assert(hypergeometricInvCDF(T(queries[k]),8,4,2) == k);
            } else {
                const tails = hypergeometricTailsChecked!T(k,8,4,2);
                assert(tails.status == HypergeometricTailStatus.found);
                assert(tails.cdf == lower[k] && tails.ccdf == upper[k]);
                const inverse = hypergeometricInvCDFChecked(T(queries[k]),8,4,2);
                assert(inverse.status == HypergeometricInverseStatus.found && inverse.count == k);
            }
        }
    }}
}
