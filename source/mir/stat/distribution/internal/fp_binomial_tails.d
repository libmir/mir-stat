/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.distribution.internal.fp_binomial_tails;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.bignum.integer: BigInt;
import mir.stat.distribution.binomial: BinomialTailResult, BinomialTailStatus,
    BinomialInverseResult, BinomialInverseStatus;
import mir.stat.distribution.negative_binomial: NegativeBinomialInverseResult, NegativeBinomialInverseStatus;
import mir.stat.distribution.internal.fp_probability: fpProbabilityComplement, fpProbabilityLess;

// Round n*p approached strictly from below. Callers establish that the
// correction is smaller than half a coefficient unit and half an output ulp.
package(mir.stat.distribution) Fp!bits roundedBinomialProductBelow(uint bits)(size_t n, Fp!bits p)
    @safe pure nothrow @nogc
{
    alias T = Fp!bits;
    auto product = p.coefficient.toSize!(bits + 64);
    product *= UInt!(bits + 64)(n);
    const used = bits + 64 - product.ctlz;
    if (used > bits) {
        const shift = used - bits;
        const remainder = product - ((product >> shift) << shift);
        if (remainder == (UInt!(bits + 64)(1) << (shift - 1)))
            product -= 1;
    }
    auto result = T(product);
    if (result.exponent < 0 && p.exponent < long.min - result.exponent) {
        product <<= cast(size_t)(p.exponent - long.min);
        return T(false, long.min, product.toSize!bits);
    }
    result.exponent += p.exponent;
    return result;
}

private struct ExactTails(uint bits, uint capacity)
{
    alias T = Fp!bits;
    // 2^capacity needs one extra bit. An adjacent numerator may also
    // acquire a size_t factor before division by its binomial index.
    alias Integer = BigInt!(capacity / 64 + 2);

    @safe pure nothrow @nogc:

    private static T rounded(ref const Integer numerator, size_t scale)
    {
        const length = numerator.bitLength;
        const shift = length > bits ? length - bits : 0;
        Integer quotient = numerator;
        quotient >>= shift;
        UInt!(bits + 64) coefficient;
        version (LittleEndian)
            coefficient.data[0 .. quotient.length] = quotient.data[0 .. quotient.length];
        else
            foreach (i; 0 .. quotient.length)
                coefficient.data[$ - 1 - i] = quotient.data[i];

        if (shift) {
            enum wordBits = size_t.sizeof * 8;
            const halfBit = shift - 1;
            const index = halfBit / wordBits;
            const mask = size_t(1) << (halfBit % wordBits);
            const word = numerator.data[index];
            if (word & mask) {
                bool roundUp = (word & (mask - 1)) != 0 || coefficient.bt(0);
                foreach (limb; numerator.data[0 .. index])
                    roundUp |= limb != 0;
                if (roundUp)
                    coefficient += 1;
            }
        }
        auto result = T(coefficient);
        result.exponent -= cast(long)(scale - shift);
        return result;
    }

    // Copy only significant words, even when the input width exceeds capacity.
    private static void fromFixed(ref Integer value, UInt!bits coefficient)
    {
        enum wordBits = size_t.sizeof * 8;
        value.length = cast(uint)((bits - coefficient.ctlz + wordBits - 1) / wordBits);
        assert(value.length <= value.data.length);
        version (LittleEndian)
            value.data[0 .. value.length] = coefficient.data[0 .. value.length];
        else
            foreach (i; 0 .. value.length)
                value.data[i] = coefficient.data[$ - 1 - i];
    }

    private static void initialize(ref Integer a, ref Integer b, ref Integer term,
        size_t n, UInt!bits odd, size_t s, bool lower)
    {
        fromFixed(a, odd);
        b = 1;
        b <<= s;
        b -= a;
        Integer factor = lower ? b : a;
        term = 1;
        for (size_t power = n; power; ) {
            if (power & 1)
                term *= factor;
            power >>= 1;
            if (power)
                factor *= factor;
        }

    }

    private static void advance(ref Integer term, ref const Integer a,
        ref const Integer b, size_t n, size_t j, bool lower)
    {
        // Remove one endpoint factor before advancing C(n,j-1) to C(n,j).
        if (lower) {
            term /= b;
            term *= a;
        } else {
            term /= a;
            term *= b;
        }
        const carry = term.opOpAssign!"*"(n - j + 1);
        assert(!carry);
        const remainder = term.opOpAssign!"/"(cast(uint)j);
        assert(!remainder);
        term.normalize();
    }

    static BinomialTailResult!T evaluate(size_t k, size_t n, UInt!bits odd, size_t s)
    {
        const lower = k + 1 <= n - k;
        Integer a, b, term;
        initialize(a, b, term, n, odd, s, lower);
        Integer sum = term;
        const terms = lower ? k + 1 : n - k;
        foreach (j; 1 .. terms) {
            advance(term, a, b, n, j, lower);
            const overflow = sum.opOpAssign!"+"(term);
            assert(!overflow);
        }
        const scale = s * n;
        term = 1;
        term <<= scale;
        term -= sum;
        const direct = rounded(sum, scale);
        const complement = rounded(term, scale);
        return BinomialTailResult!T(BinomialTailStatus.found,
            lower ? direct : complement, lower ? complement : direct);
    }
    // The lower-tail threshold is ceil(q*2^scale). Compute it by shifting
    // the represented coefficient, retaining whether any discarded bit is set.
    private static void targetRank(ref Integer rank, T q, size_t scale)
    {
        const queryScale = 0UL - cast(ulong)q.exponent;
        auto coefficient = q.coefficient;
        if (queryScale > scale) {
            const shift = queryScale - scale;
            if (shift >= bits) {
                rank = 1;
                return;
            }
            const remainder = coefficient.cttz < shift;
            coefficient >>= cast(size_t)shift;
            fromFixed(rank, coefficient);
            if (remainder) {
                auto one = BigInt!1(1);
                rank += one;
            }
        } else {
            fromFixed(rank, coefficient);
            rank <<= scale - cast(size_t)queryScale;
        }
    }

    static NegativeBinomialInverseResult negativeInverse(T q, size_t r, UInt!bits odd,
        size_t s, size_t maxTerms, size_t maxScale)
    {
        Integer a, b, term;
        // The first mass is p^r. Reuse the success endpoint and the exact
        // dyadic numerator/complement construction from the binomial tails.
        initialize(a, b, term, r, odd, s, false);
        Integer sum = term;
        size_t scale = s*r;
        foreach (k; 0 .. maxTerms) {
            Integer rank;
            targetRank(rank, q, scale);
            if (sum >= rank)
                return NegativeBinomialInverseResult(NegativeBinomialInverseStatus.found, k);
            if (k + 1 == maxTerms || s > maxScale - scale)
                break;

            // Raise the denominator from 2^(s*(r+k)) to 2^(s*(r+k+1)).
            // The adjacent mass numerator gains b*(r+k)/(k+1), where
            // b/2^s is the exact failure probability.
            scale += s;
            sum <<= s;
            term *= b;
            const carry = term.opOpAssign!"*"(r + k);
            assert(!carry);
            const remainder = term.opOpAssign!"/"(cast(uint)(k + 1));
            assert(!remainder);
            term.normalize();
            const overflow = sum.opOpAssign!"+"(term);
            assert(!overflow);
        }
        return NegativeBinomialInverseResult.init;
    }

    static BinomialInverseResult inverse(T q, size_t n, UInt!bits odd,
        size_t s, size_t maxTerms)
    {
        enum half = T(false, -1, UInt!bits(1));
        const lower = !fpProbabilityLess(half, q);
        Integer rank;
        targetRank(rank, q, s*n);
        if (!lower) {
            Integer denominator = Integer(1);
            denominator <<= s*n;
            denominator -= rank;
            rank = denominator;
        }
        Integer a, b, term;
        initialize(a, b, term, n, odd, s, lower);
        Integer sum = term;
        foreach (j; 0 .. maxTerms) {
            // For descending search, CDF(n-j-1) < q exactly when the
            // accumulated upper-tail numerator exceeds D-ceil(q*D).
            if (lower ? sum >= rank : sum > rank)
                return BinomialInverseResult(BinomialInverseStatus.found,
                    lower ? j : n-j);
            if (j+1 == maxTerms)
                break;
            assert(j < n);
            advance(term, a, b, n, j+1, lower);
            const overflow = sum.opOpAssign!"+"(term);
            assert(!overflow);
        }
        return BinomialInverseResult.init;
    }

}

// Round 2^(-s*n) without overflowing the exponent product. At half the
// smallest quantum or below, the result rounds to zero.
private @safe pure nothrow @nogc
Fp!bits binomialPowerOfTwo(uint bits)(ulong s, size_t n)
{
    alias T = Fp!bits;
    enum floorScale = 1UL << 63;
    if (s > floorScale / n) return T(0);
    const scale = s * n;
    const exponent = scale == floorScale ? long.min : -cast(long)scale;
    const shift = floorScale - scale < bits - 1
        ? cast(size_t)(floorScale - scale) : bits - 1;
    return T(false, exponent - cast(long)shift, UInt!bits(1) << shift);
}

// For reduced p = odd/2^s, its complement is a power of two iff odd = 2^s-1.
private @safe pure nothrow @nogc
bool hasPowerOfTwoComplement(uint bits)(UInt!bits odd, ulong s)
{
    if (s > bits) return false;
    UInt!bits ones;
    ones.data[] = size_t.max;
    return odd == (ones >> (bits - cast(size_t)s));
}

package(mir.stat.distribution) BinomialTailResult!(Fp!bits) exactBinomialTails(uint bits)(
    size_t k, size_t n, Fp!bits p, size_t maxTerms, size_t maxScale)
    @safe pure nothrow @nogc
{
    alias T = Fp!bits;
    alias Result = BinomialTailResult!T;
    enum found = BinomialTailStatus.found;
    if (k == n || !p.coefficient)
        return Result(found, T(1), T(0));
    if (!fpProbabilityLess(p, T(1)))
        return Result(found, T(0), T(1));
    if (n == 1)
        return Result(found, fpProbabilityComplement(p), p);

    // P(X >= 2) <= C(n,2)*p^2. Below the exponent floor it rounds to zero.
    if (k && p.exponent < long.min / 2 - cast(long)bits - 64)
        return Result(found, T(1), T(0));
    // 0 < n*p - P(X > 0) <= C(n,2)*p^2. With n < 2^64 this bound
    // is less than half a unit of the input coefficient at this exponent.
    if (!k && p.exponent < -2 * cast(long)bits - 130)
        return Result(found, T(1), roundedBinomialProductBelow(n, p));

    const trailing = p.coefficient.cttz;
    const odd = p.coefficient >> trailing;
    const s = (0UL - cast(ulong)p.exponent) - trailing;
    // Pair j with n-j: for odd n the central split has equal exact tails.
    if ((n & 1) && k == n / 2 && s == 1 && odd == UInt!bits(1)) {
        enum half = T(false, -cast(long)bits, UInt!bits(1) << (bits - 1));
        return Result(found, half, half);
    }
    if (k == n - 1 && odd == UInt!bits(1)) {
        const upper = binomialPowerOfTwo!bits(s, n);
        return Result(found, fpProbabilityComplement(upper), upper);
    }

    if (!k && hasPowerOfTwoComplement!bits(odd, s)) {
        const lower = binomialPowerOfTwo!bits(s, n);
        return Result(found, lower, fpProbabilityComplement(lower));
    }

    const terms = k + 1 < n - k ? k + 1 : n - k;
    if (terms > maxTerms || terms > 1024 || s > maxScale / n || s > 65536 / n)
        return Result.init;
    const scale = cast(size_t)s * n;
    if (scale <= 4096)
        return ExactTails!(bits, 4096).evaluate(k, n, odd, cast(size_t)s);
    if (scale <= 16384)
        return ExactTails!(bits, 16384).evaluate(k, n, odd, cast(size_t)s);
    return ExactTails!(bits, 65536).evaluate(k, n, odd, cast(size_t)s);
}


package(mir.stat.distribution) BinomialInverseResult exactBinomialInverse(uint bits)(
    Fp!bits q, size_t n, Fp!bits p, size_t maxTerms, size_t maxScale)
    @safe pure nothrow @nogc
{
    alias T = Fp!bits;
    enum found = BinomialInverseStatus.found;
    if (!q.coefficient || !p.coefficient || !n)
        return BinomialInverseResult(found, 0);
    if (!fpProbabilityLess(q, T(1)) || !fpProbabilityLess(p, T(1)))
        return BinomialInverseResult(found, n);

    const trailing = p.coefficient.cttz;
    const s = (0UL - cast(ulong)p.exponent) - trailing;
    const odd = p.coefficient >> trailing;
    enum half = T(false, -1, UInt!bits(1));
    // Positive masses and reflection symmetry make floor(n/2) the least
    // count reaching one half, for both even and odd n.
    if (s == 1 && odd == UInt!bits(1) &&
        !fpProbabilityLess(q, half) && !fpProbabilityLess(half, q))
        return BinomialInverseResult(found, n / 2);
    if (hasPowerOfTwoComplement!bits(odd, s)) {
        // The power is exact or smaller than every positive represented q.
        const firstMass = binomialPowerOfTwo!bits(s, n);
        if (!fpProbabilityLess(firstMass, q))
            return BinomialInverseResult(found, 0);
    }
    if (odd == UInt!bits(1) && s <= bits / n) {
        // Only then is 1-p^n representable below one. For larger scales
        // every represented interior q lies strictly below this boundary.
        const boundary = fpProbabilityComplement(binomialPowerOfTwo!bits(s, n));
        if (!fpProbabilityLess(q, boundary))
            return BinomialInverseResult(found, fpProbabilityLess(boundary, q) ? n : n-1);
    }
    if (!maxTerms || s > maxScale / n || s > 65536 / n)
        return BinomialInverseResult.init;
    // Reaching either end of the support must resolve every interior query.
    const terms = maxTerms < 1024 ? maxTerms : 1024;
    const budget = n < terms ? n+1 : terms;
    const scale = cast(size_t)s*n;
    if (scale <= 4096)
        return ExactTails!(bits, 4096).inverse(q, n, odd, cast(size_t)s, budget);
    if (scale <= 16384)
        return ExactTails!(bits, 16384).inverse(q, n, odd, cast(size_t)s, budget);
    return ExactTails!(bits, 65536).inverse(q, n, odd, cast(size_t)s, budget);
}

package(mir.stat.distribution) NegativeBinomialInverseResult exactNegativeBinomialInverse(uint bits)(
    Fp!bits q, size_t r, Fp!bits p, size_t maxTerms, size_t maxScale)
    @safe pure nothrow @nogc
{
    alias T = Fp!bits;
    alias Result = NegativeBinomialInverseResult;
    enum found = NegativeBinomialInverseStatus.found;
    if (!q.coefficient || !fpProbabilityLess(p, T(1)))
        return Result(found, 0);
    if (!p.coefficient || !fpProbabilityLess(q, T(1)))
        return Result(found, size_t.max);

    const trailing = p.coefficient.cttz;
    const s = (0UL - cast(ulong)p.exponent) - trailing;
    const odd = p.coefficient >> trailing;
    enum half = T(false, -1, UInt!bits(1));
    // At k=r-1 the binomial identity has 2*r-1 symmetric trials.
    // All masses are positive, so this is the least count reaching half.
    if (s == 1 && odd == UInt!bits(1) &&
        !fpProbabilityLess(q, half) && !fpProbabilityLess(half, q))
        return Result(found, r - 1);
    // For power-of-two p, the zero-failure mass is exact or smaller than
    // every positive represented query if it underflows.
    if (odd == UInt!bits(1) && !fpProbabilityLess(binomialPowerOfTwo!bits(s, r), q))
        return Result(found, 0);
    const scaleLimit = maxScale < 65536 ? maxScale : 65536;
    if (!maxTerms || s > scaleLimit / r)
        return Result.init;
    const terms = maxTerms < 1024 ? maxTerms : 1024;
    // Select storage for the largest denominator the bounded scan can use.
    // r and the added count are bounded before either addition or multiplication.
    const available = scaleLimit / cast(size_t)s - r;
    const last = terms - 1 < available ? terms - 1 : available;
    const scale = (r + last)*cast(size_t)s;
    if (scale <= 4096)
        return ExactTails!(bits, 4096).negativeInverse(q, r, odd, cast(size_t)s, terms, scaleLimit);
    if (scale <= 16384)
        return ExactTails!(bits, 16384).negativeInverse(q, r, odd, cast(size_t)s, terms, scaleLimit);
    return ExactTails!(bits, 65536).negativeInverse(q, r, odd, cast(size_t)s, terms, scaleLimit);
}
