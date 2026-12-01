/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: Mir Stat Authors.
+/
module mir.stat.distribution.internal.fp_noncentral_chi2;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_erf: erfPositive, erfcxPositive;
import mir.stat.distribution.internal.fp_location_scale: addOffset;
import mir.stat.distribution.internal.fp_pi: guardedPi;
import mir.stat.distribution.internal.fp_scaled_probability: exponentBias, scaledDecay, scaledSqrt;
import mir.stat.distribution.internal.fp_shape_transform: ShapeTransform;

@safe pure nothrow @nogc:

package(mir.stat.distribution) struct NoncentralChi2(T : Fp!bits, uint bits)
{
    // k/2+j can need 34 significant bits even for an Fp!32 result.
    enum n = bits < 64 ? 64 : bits;
    alias B = ShapeTransform!n;
    alias S = B.S;
    alias Term = B.Term;
    static assert(bits <= 512, "noncentral chi-squared supports up to 512 coefficient bits");
    alias W = Fp!(B.work);

    static S number(ulong k) { return S.from(W(k)); }
    static S half(S x) { x.exponent -= 1; return x; }
    static Term positive(S x) { return Term(x, false, true); }
    static Term minus(Term a, Term b)
    {
        b.negative = !b.negative;
        return B.combine(a, b);
    }
    static Term product(Term a, S b)
    {
        if (a.present) a.value = a.value.multiply(b);
        return a;
    }
    static T finish(Term a)
    {
        return a.present ? addOffset!bits(T(0), a.value, a.negative) : T(0);
    }
    static Term logTerm(S x)
    {
        const v = B.logarithm(x);
        return v.coefficient ? Term(S.from(v), v.sign, true) : Term.init;
    }
    static Term decay(S q)
    {
        if (q.exponent >= exponentBias + 66) return Term.init;
        return positive(scaledDecay(q));
    }
    static S rootTwoPi()
    {
        auto v = S.from(guardedPi!(B.work)());
        v.exponent += 1;
        return scaledSqrt(v, false);
    }

    // Q(t), or the displacement Phi(t)-1/2, for positive t.
    static Term normalPart(S t, bool displacement)
    {
        const middle = positive(half(number(1)));
        if (t.exponent <= exponentBias)
        {
            S d;
            if (t.exponent + B.work < exponentBias)
                d = t.divide(rootTwoPi());
            else
            {
                const arg = scaledSqrt(half(t.multiply(t)), false);
                d = half(S.from(erfPositive(working(arg))));
            }
            return displacement ? positive(d) : minus(middle, positive(d));
        }
        const q = half(t.multiply(t));
        auto tail = decay(q);
        if (tail.present)
        {
            const arg = working(scaledSqrt(q, false));
            tail.value = half(tail.value.multiply(S.from(erfcxPositive(arg))));
        }
        return displacement ? minus(middle, tail) : tail;
    }

    static void roots(S x, S lambda, out S r, out S total, out Term delta)
    {
        r = scaledSqrt(x, false);
        total = r.add(scaledSqrt(lambda, false));
        delta = minus(positive(x), positive(lambda));
        if (delta.present) delta.value = delta.value.divide(total);
    }

    static bool foldedTail(S x, S lambda, bool upper, out Term result)
    {
        S r, total;
        Term delta;
        roots(x, lambda, r, total, delta);
        const middle = positive(half(number(1)));
        if (!upper && !delta.negative)
        {
            result = normalPart(total, true);
            if (delta.present) result = B.combine(result, normalPart(delta.value, true));
            return true;
        }
        if (!upper && r.multiply(scaledSqrt(lambda, false)).exponent + bits + 64 < exponentBias)
        {
            // Integrate the shifted normal on [-r,r]. Over this interval
            // the density relative to its center is exp(O(r*sqrt(lambda))).
            result = product(decay(half(lambda)), r.divide(half(rootTwoPi())));
            return true;
        }
        Term near = delta.present ? normalPart(delta.value, false) : middle;
        const far = normalPart(total, false);
        if (upper && delta.negative) near = minus(positive(number(1)), near);
        result = upper ? B.combine(near, far) : minus(near, far);
        return upper || !near.present || (result.present && !result.negative &&
            result.value.exponent + B.work - bits - 64 >= near.value.exponent);
    }

    static Term foldedDensity(bool logarithmic)(S x, S lambda)
    {
        S r, total;
        Term delta;
        roots(x, lambda, r, total, delta);
        auto denom = r.multiply(rootTwoPi());
        denom.exponent += 1;
        auto cross = r.multiply(scaledSqrt(lambda, false));
        cross.exponent += 1;
        const factor = B.combine(positive(number(1)), decay(cross)).value;
        const prefactor = factor.divide(denom);
        if (!delta.present)
            return logarithmic ? logTerm(prefactor) : positive(prefactor);
        const q = half(delta.value.multiply(delta.value));
        static if (logarithmic) return minus(logTerm(prefactor), positive(q));
        else return product(decay(q), prefactor);
    }

    enum limit = 16_384;
    static bool below(S a, S b)
    {
        return a.exponent < b.exponent || (a.exponent == b.exponent &&
            a.fraction.coefficient < b.fraction.coefficient);
    }

    // For a decreasing sequence of outward ratios bounded by ratio < 1,
    // all omitted terms sum to at most term * ratio / (1-ratio).
    static bool negligible(S term, S ratio, S sum)
    {
        const gap = minus(positive(number(1)), positive(ratio));
        if (!gap.present || gap.negative) return false;
        const omitted = term.multiply(ratio).divide(gap.value);
        return omitted.exponent + bits + 64 < sum.exponent;
    }

    static Term logGamma(ulong twiceShape)
    {
        import mir.stat.distribution.internal.fp_log_gamma: PositiveLogGamma;
        const shape = half(number(twiceShape)).finish!n;
        const v = PositiveLogGamma!n.guardedLogarithm(shape);
        return v.coefficient ? Term(S.from(v), v.sign, true) : Term.init;
    }

    static Term logWeight(S mean, uint j)
    {
        auto value = positive(mean);
        value.negative = true;
        if (j)
            value = minus(B.combine(value, product(logTerm(mean), number(j))),
                logGamma(2UL * (j + 1UL)));
        return value;
    }

    static bool densityLog(S x, uint k, S mean, out Term value)
    {
        const z = half(x);
        const mz = mean.multiply(z);
        // Locate the greatest j with j*(k/2+j-1) <= mean*z.
        uint lo, hi = uint.max;
        while (lo < hi)
        {
            const j = lo + (hi - lo) / 2 + ((hi - lo) & 1);
            const threshold = number(j).multiply(half(number(k + 2UL*j - 2)));
            if (below(mz, threshold)) hi = j - 1;
            else lo = j;
        }
        if (lo == uint.max) return false;
        const mode = lo;
        auto sum = number(1);
        foreach (up; [false, true])
        {
            auto term = number(1);
            uint j = mode;
            for (uint count = 0; up || j; ++count)
            {
                const index = up ? j + 1UL : j;
                const denom = number(index).multiply(half(number(k + 2*index - 2)));
                const ratio = up ? mz.divide(denom) : denom.divide(mz);
                if (negligible(term, ratio, sum)) break;
                if (count == limit || index >= uint.max) return false;
                term = term.multiply(ratio);
                sum = sum.add(term);
                j = up ? j + 1 : j - 1;
            }
        }
        const h2 = k + 2UL*mode;
        Term component;
        if (h2 > 2)
            component = product(logTerm(z), half(number(h2-2)));
        component = minus(minus(component, positive(z)), logGamma(h2));
        value = B.combineThree(logWeight(mean, mode), component, logTerm(half(sum)));
        return true;
    }

    static T finishFoldedLogDensity(Term value)
    {
        // Cancellation against the normalizing factor costs relative accuracy
        // near zero. Its logarithm is at most O(2^64) before subtraction.
        if (!value.present || value.value.exponent + B.work - bits - 80 < exponentBias)
            return T(false, long.max, UInt!bits(1));
        return finish(value);
    }

    static T density(bool logarithmic)(T x, uint k, T lambda)
    {
        const infinity = T(false, long.max, UInt!bits(0));
        const negInfinity = T(true, long.max, UInt!bits(0));
        if (x.isInfinity) return logarithmic ? negInfinity : T(0);
        const m = half(S.from(lambda));
        Term value;
        if (!x.coefficient)
        {
            if (k == 1) return infinity;
            if (k != 2) return logarithmic ? negInfinity : T(0);
            static if (logarithmic) return finish(minus(logTerm(half(number(1))), positive(m)));
            else return finish(product(decay(m), half(number(1))));
        }
        if (k == 1)
        {
            value = foldedDensity!logarithmic(S.from(x), S.from(lambda));
            static if (logarithmic) return finishFoldedLogDensity(value);
            else return finish(value);
        }
        static if (!logarithmic)
        {
            if (k == 4)
            {
                const z = half(S.from(x));
                // Relative to x/4 the density lies between exp(-m-z) and
                // exp(-m-z+m*z/2): the jth series coefficient is
                // 1/(j!*(j+1)!) <= 1/(j!*2^^j). For tiny m+z the
                // correction is strictly downward and smaller than half
                // a significand ulp. Only an exact midpoint can change sides.
                if (m.add(z).exponent + bits + 3 <= exponentBias)
                    return finish(positive(B.withCorrection(half(z), false)));
            }
        }
        if (!densityLog(S.from(x), k, m, value)) return T(false, long.max, UInt!bits(1));
        static if (logarithmic) return finish(value);
        else
        {
            // For k >= 2 every central component density is at most 1/2.
            if (!value.present || !value.negative) return T(false, long.max, UInt!bits(1));
            return finish(decay(value.value));
        }
    }

    static bool component()(S z, ulong h2, bool upper, out Term result)
    {
        import mir.stat.distribution.internal.fp_gamma: GammaIntegral;
        auto integral = GammaIntegral!n(half(number(h2)).finish!n);
        bool directUpper;
        if (!integral.evaluate(z, directUpper, result)) return false;
        if (upper != directUpper) result = minus(positive(number(1)), result);
        return !result.present || !result.negative;
    }

    // d(h) = exp(-z)*z^h/Gamma(h+1) advances Q upward or P downward
    // by addition. The reverse recurrence periodically needs a fresh anchor.
    static Term increment(S z, ulong h2)
    {
        auto power = product(logTerm(z), half(number(h2)));
        const logStep = minus(minus(power, positive(z)), logGamma(h2 + 2));
        return logStep.present ? decay(logStep.value) : positive(number(1));
    }

    static bool probability()(S x, uint k, S lambda, bool upper, out Term result)
    {
        if (k == 1) return foldedTail(x, lambda, upper, result);
        const one = number(1);
        const mean = half(lambda);
        const z = half(x);
        // Chernoff at t=1/4: Q <= exp(-x/4 + lambda/2 + k*log(2)/2).
        // This also settles far-away inverse trials beyond the Fp range.
        S cutoff = one;
        cutoff.exponent += 64;
        if (below(mean.add(number(k)).add(cutoff), half(z)))
        {
            result = upper ? Term.init : positive(one);
            return true;
        }
        if (!below(mean, number(uint.max))) return false;
        const mode = mean.exponent <= exponentBias ? 0u :
            cast(uint)(mean.fraction.coefficient >> (B.work -
                cast(uint)(mean.exponent - exponentBias)));
        Term anchor;
        if (!component(z, k + 2UL*mode, upper, anchor)) return false;
        // Normalize weights to one at the mode. Multiply by its Poisson
        // probability only after both tails satisfy their truncation bound.
        if (!upper && !anchor.present)
        {
            Term largest;
            if (!component(z, k, false, largest)) return false;
            if (!largest.present) return true;
        }
        result = anchor;
        foreach (up; [false, true])
        {
            auto c = anchor;
            Term step;
            if (up || mode)
                step = increment(z, k + 2UL*mode - (up ? 0 : 2));
            auto reference = c;
            S weight = one;
            uint j = mode;
            for (uint count = 0; up || j; ++count)
            {
                const h = half(number(k + 2UL*j));
                const ratio = up ? mean.divide(number(j + 1UL)) : number(j).divide(mean);
                if (result.present)
                {
                    if (up != upper && !c.present) break;
                    const bound = up == upper ? weight : weight.multiply(c.value);
                    if (negligible(bound, ratio, result.value)) break;
                    if (up == upper && c.present)
                    {
                        // Q(h+1)/Q(h) <= 1+z/h for h >= 1.
                        // P(h-1)/P(h) <= 1+h/z. Each bound decreases
                        // as we continue in its respective direction.
                        const joint = ratio.multiply(one.add(up ? z.divide(h) : h.divide(z)));
                        if (negligible(weight.multiply(c.value), joint, result.value)) break;
                    }
                }
                if (count == limit || (up && j == uint.max-1)) return false;
                j = up ? j + 1 : j - 1;
                weight = weight.multiply(ratio);
                if (up == upper)
                    c = B.combine(c, step);
                else
                {
                    c = minus(c, step);
                    // Subtraction carries absolute error from the original
                    // anchor. Re-anchor before losing 16 bits cumulatively.
                    if (!c.present || c.negative || (reference.present &&
                        c.value.exponent + 16 < reference.value.exponent))
                    {
                        if (!component(z, k + 2UL*j, upper, c)) return false;
                        reference = c;
                    }
                }
                const newShape = half(number(k + 2UL*j));
                const stepRatio = up ? z.divide(newShape) : newShape.divide(z);
                if (!step.present && (up || j) && below(one, stepRatio))
                {
                    // A discarded exponential can re-enter range after one
                    // recurrence when z is close to the Fp exponent floor.
                    step = increment(z, k + 2UL*j - (up ? 0 : 2));
                }
                else step = product(step, stepRatio);
                result = B.combine(result, product(c, weight));
            }
        }
        const logw = logWeight(mean, mode);
        if (logw.present)
        {
            if (!logw.negative) return false;
            result = product(result, scaledDecay(logw.value));
        }
        return true;
    }

    static T tail(bool upper)(T x, uint k, T lambda)
    {
        if (x.isInfinity) return T(upper ? 0 : 1);
        if (!x.coefficient) return T(upper ? 1 : 0);
        Term result;
        if (!probability(S.from(x), k, S.from(lambda), upper, result))
            return T(false, long.max, UInt!bits(1));
        return finish(result);
    }

    static T quantile()(T p, uint k, T lambda)
    {
        import mir.stat.distribution.internal.fp_gamma: GammaGrid;
        import mir.stat.distribution.internal.fp_location_scale: position;
        alias Grid = GammaGrid!bits;
        alias Rank = Grid.Rank;
        const infinity = T(false, long.max, UInt!bits(0));
        if (!p.coefficient) return T(0);
        if (position(p, T(1)) == 0) return infinity;
        const upper = position(p, T(false, -1, UInt!bits(1))) > 0;
        auto goal = positive(S.from(p));
        if (upper) goal = minus(positive(number(1)), goal);
        const noncentrality = S.from(lambda);
        const end = (Rank(ulong.max) + 1) << (bits - 1);
        Rank lo, hi = end;
        // Start near the mean and expand in binades until the bracket
        // straddles the quantile. Ordinary probabilities stay near it.
        const center = noncentrality.add(number(k));
        auto rank = (center.exponent - exponentBias + (1UL << 63) - bits + 1)
            .toSize!(bits + 128) << (bits - 1);
        if (rank >= end) rank = end - 1;
        Rank stride = Grid.block;
        bool haveLow, haveHigh;
        while (lo < hi)
        {
            auto point = Grid.value(rank + 1);
            if (rank) point = point.add(Grid.value(rank));
            auto midpoint = S.from(point.fraction);
            midpoint.exponent += point.exponent - exponentBias - 1;
            Term value;
            if (!probability(midpoint, k, noncentrality, upper, value))
                return T(false, long.max, UInt!bits(1));
            const difference = minus(value, goal);
            if (!difference.present || difference.value.exponent + bits + 32 < goal.value.exponent)
                return T(false, long.max, UInt!bits(1));
            if (difference.negative != upper)
            {
                lo = rank + 1;
                haveLow = true;
            }
            else
            {
                hi = rank;
                haveHigh = true;
            }
            if (haveLow && haveHigh) rank = (lo + hi) >> 1;
            else if (haveLow) rank = stride >= end - lo ? end - 1 : lo + stride;
            else rank = stride >= hi ? Rank(0) : hi - stride;
            if (!haveLow || !haveHigh) stride <<= 1;
        }
        if (!lo) return T(0);
        if (lo == end) return infinity;
        return addOffset!bits(T(0), Grid.value(lo), false);
    }

    // Arguments to erf/erfcx here have bounded binary exponents.
    static W working(S x)
    {
        auto value = x.fraction;
        value.exponent += cast(long)cast(ulong)(x.exponent - exponentBias);
        return value;
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    enum bits = 64;
    alias C = NoncentralChi2!(Fp!bits);
    // Exercise the guarded residual directly on each side of its cutoff.
    auto residual = C.number(1);
    residual.exponent = exponentBias - (C.B.work - bits - 80);
    const resolved = C.positive(residual);
    assert(C.finishFoldedLogDensity(resolved) == C.finish(resolved));
    residual.exponent -= 1;
    assert(C.finishFoldedLogDensity(C.positive(residual)).isNaN);
    assert(C.finishFoldedLogDensity(C.Term.init).isNaN);
}

version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    alias T = Fp!32;
    alias U = UInt!32;
    alias C = NoncentralChi2!T;
    // Exact dyadics rounded independently from the shifted-normal formulas.
    assert(C.density!false(T(4), 1, T(1)) == T(false, -36, U(0xfc50f4c2)));
    assert(C.density!true(T(2), 2, T(2)) == T(true, -31, U(0xef406d2c)));
    assert(C.tail!true(T(4), 3, T(1)) == T(false, -33, U(0xcb8ae40f)));
    assert(C.tail!false(T(4), 3, T(1)) == T(false, -32, U(0x9a3a8df9)));
    assert(C.quantile(T(false, -2, U(3)), 3, T(1)) == T(false, -29, U(0xafda2611)));
}
