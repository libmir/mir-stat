/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: Mir Stat Authors.
+/
module mir.stat.distribution.internal.fp_gev;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_location_scale: addOffset, distance, position;
import mir.stat.distribution.internal.fp_scaled_probability: exponentBias, scaledDecay;
import mir.stat.distribution.internal.fp_shape_transform: ShapeTransform;

@safe pure nothrow @nogc:

package(mir.stat.distribution) bool gevSupported(uint bits)(Fp!bits x, Fp!bits mu, Fp!bits sigma, Fp!bits xi)
{
    if (!xi.coefficient)
        return true;
    if (x.isNaN)
        return false;
    if (x.isInfinity)
        return x.sign == xi.sign;
    return !ShapeTransform!bits.residual(x, mu, sigma, xi).negative;
}

private struct Evaluation(uint bits)
{
    alias B = ShapeTransform!bits;
    alias T = B.T;
    alias S = B.S;
    alias Term = B.Term;

    // h = log(1+xi*z)/xi has the sign of x-mu, including the Gumbel limit.
    // The GEV CDF is exp(-a), where a = exp(-h). A missing magnitude is
    // zero; infiniteA means that a exceeds even the output exponent range.
    struct Transform
    {
        Term h;
        Term a;
        bool infiniteA;
    }

    static Transform transform(T x, T mu, T sigma, T xi, Term numerator)
    {
        const side = position(x, mu);
        const one = S.from(T(1));
        if (!side)
            return Transform(Term.init, Term(one, false, true));
        const h = Term(B.log1pScaledMagnitude(x, mu, sigma, xi, numerator), side < 0, true);
        if (!position(xi, T(-1)))
            return Transform(h, Term(numerator.value.divide(S.from(sigma)), false, true));
        if (!position(xi, T(1)))
            return Transform(h, Term(S.from(sigma).divide(numerator.value), false, true));
        // Beyond this bound exp(|h|) exceeds the Fp exponent range even
        // after division by any finite scale or multiplication by |xi|.
        if (h.value.exponent >= exponentBias + 66)
            return Transform(h, Term.init, h.negative);
        const decay = scaledDecay(h.value);
        return Transform(h, Term(h.negative ? one.divide(decay) : decay, false, true));
    }

    // An output midpoint has at most bits+1 significant bits, including
    // at the subnormal floor. This filter also admits some exact outputs;
    // one working low bit cannot change their rounded value.
    static bool mayBeMidpoint(S magnitude)
    {
        return magnitude.fraction.coefficient.cttz >= B.work - bits - 1;
    }

    // For shape one, write x-mu = d-l when x and mu have the same sign.
    // If m*d = sigma exactly, a = m/(1 + m*(1-l/sigma)).
    // The tail exceeds m iff l/sigma > 1 + 1/m - 1/(-log(1-m))
    // = 3/2 + m/12 + O(m^2). For 0<m<1/2 the excess over 3/2 is
    // positive and less than m (by the log series). In the tiny-tail
    // window m < 2^(-bits-2); distinct represented l and 3*sigma/2
    // near equality differ by at least sigma*2^(-bits-2).
    static bool aboveUnitShapeMidpoint(S m, T x, T mu, T sigma)
    {
        if (!mayBeMidpoint(m) || x.sign != mu.sign || !x.coefficient || !mu.coefficient)
            return false;
        const d = S.from(x.sign ? mu : x);
        const scale = S.from(sigma);
        if (m.multiply(d) != scale)
            return false;
        auto threshold = scale.multiply(S.from(T(3)));
        threshold.exponent -= 1;
        const small = S.from(x.sign ? x : mu);
        return small.exponent > threshold.exponent ||
            (small.exponent == threshold.exponent &&
             small.fraction.coefficient > threshold.fraction.coefficient);
    }

    static T tail(bool upper)(T x, T mu, T sigma, T xi)
    {
        if (x.isNaN)
            return x;
        if (x.isInfinity)
            return T(x.sign == upper ? 1 : 0);
        const numerator = xi.coefficient ? B.residual(x, mu, sigma, xi) : B.term(sigma);
        if (!numerator.present)
            return T(xi.sign == upper ? 0 : 1);
        const v = transform(x, mu, sigma, xi, numerator);
        if (v.infiniteA || (v.a.present && v.a.value.exponent >= exponentBias + 66))
            return T(upper ? 1 : 0);
        if (!v.a.present)
            return T(upper ? 0 : 1);
        if (v.a.value.exponent + B.work / 2 <= exponentBias)
        {
            static if (upper)
            {
                const above = !position(xi, T(1)) &&
                    aboveUnitShapeMidpoint(v.a.value, x, mu, sigma);
                return B.withCorrection(v.a.value, above).finish!bits;
            }
            else
                return T(1);
        }
        const lower = scaledDecay(v.a.value);
        static if (upper)
            return addOffset!bits(T(1), lower, true);
        else
            return lower.finish!bits;
    }

    static T density(bool logarithmic)(T x, T mu, T sigma, T xi)
    {
        if (x.isNaN)
            return x;
        const negativeInfinity = T(true, long.max, UInt!bits(0));
        if (x.isInfinity)
            return logarithmic ? negativeInfinity : T(0);
        const numerator = xi.coefficient ? B.residual(x, mu, sigma, xi) : B.term(sigma);
        const shapeOrder = position(xi, T(-1));
        if (!numerator.present && shapeOrder)
            return shapeOrder < 0 ? T(false, long.max, UInt!bits(0))
                : logarithmic ? negativeInfinity : T(0);

        const one = S.from(T(1));
        const scale = S.from(sigma);
        if (!numerator.present)
        {
            static if (logarithmic)
            {
                auto logScale = B.logarithm(scale);
                if (logScale.coefficient) logScale.sign = !logScale.sign;
                return cast(T)logScale;
            }
            else
                return addOffset!bits(T(0), one.divide(scale), false);
        }
        const v = transform(x, mu, sigma, xi, numerator);
        if (v.infiniteA)
            return logarithmic ? negativeInfinity : T(0);

        // log f = -(1+xi)*h - a - log(sigma). Combine the power and
        // decay in log space before testing the final exponential range.
        Term power;
        if (shapeOrder && v.h.present)
            power = Term(v.h.value.multiply(distance!(B.work)(xi, T(-1))),
                (shapeOrder > 0) != v.h.negative, true);
        const decay = Term(v.a.value, true, v.a.present);
        static if (logarithmic)
        {
            const logScale = B.logarithm(scale);
            Term normalization;
            if (logScale.coefficient)
                normalization = Term(S.from(logScale), !logScale.sign, true);
            const result = B.combineThree(power, decay, normalization);
            return result.present ? addOffset!bits(T(0), result.value, result.negative) : T(0);
        }
        else
        {
            const exponent = B.combine(power, decay);
            S factor = one;
            if (exponent.present)
            {
                if (exponent.value.exponent >= exponentBias + 66)
                    return exponent.negative ? T(0) : T(false, long.max, UInt!bits(0));
                const decayFactor = scaledDecay(exponent.value);
                factor = exponent.negative ? decayFactor : one.divide(decayFactor);
            }
            return addOffset!bits(T(0), factor.divide(scale), false);
        }
    }

    // mu + sigma*(factor-1)/xi. At either finite endpoint the factor
    // vanishes. Combine the endpoint numerator first when the factor is
    // small, so cancellation leaves its signed residual available.
    static T fromEndpoint(bool interior)(T mu, S scale, T xi, Term factor = Term.init)
    {
        const k = S.from(xi);
        auto base = B.term(mu);
        if (base.present)
            base.value = base.value.multiply(k);
        const scaleTerm = Term(scale, !xi.sign, true);
        auto result = B.combine(base, scaleTerm);
        if (factor.present)
            result = B.combine(result, Term(scale.multiply(factor.value), xi.sign, true));
        if (!result.present)
            return T(0);
        auto q = result.value.divide(k);
        static if (interior)
        {
            if (mayBeMidpoint(q))
            {
                // Check the exact endpoint against the candidate before
                // applying the inward displacement. Each product has at
                // most 2*bits+1 significant bits. This also handles a
                // positive factor too small for the scaled exponential.
                const opposite = Term(q.multiply(k), !result.negative, true);
                if (!B.combineThree(base, scaleTerm, opposite).present)
                    q = B.withCorrection(q, result.negative == xi.sign);
            }
        }
        return addOffset!bits(T(0), q, result.negative);
    }

    static T quantile(T p, T mu, T sigma, T xi)
    {
        const scale = S.from(sigma);
        if (!p.coefficient || !position(p, T(1)))
        {
            const lower = !p.coefficient;
            if (xi.coefficient && lower != xi.sign)
                return fromEndpoint!false(mu, scale, xi);
            return T(lower, long.max, UInt!bits(0));
        }
        B.L.Context context;
        const logP = B.L.logDyadic(p.coefficient, p.exponent, context);
        return fromRate(S.from(logP), mu, scale, xi);
    }

    static T fromRate(S a, T mu, S scale, T xi)
    {
        const logA = B.logarithm(a);
        if (!logA.coefficient)
            return mu;
        const t = S.from(logA);
        const negative = !logA.sign; // t represents the magnitude of -log(a).
        if (!xi.coefficient)
            return addOffset!bits(mu, scale.multiply(t), negative);
        const k = S.from(xi);
        const power = k.multiply(t);
        if (power.exponent + B.work / 2 <= exponentBias)
            return addOffset!bits(mu, scale.multiply(t), negative);
        const decreasing = xi.sign != negative;
        if (power.exponent >= exponentBias + 66)
        {
            if (decreasing)
                return fromEndpoint!true(mu, scale, xi);
            return T(xi.sign, long.max, UInt!bits(0));
        }
        const one = S.from(T(1));
        S factor;
        if (!position(xi, T(-1)))
            factor = a;
        else if (!position(xi, T(1)))
            factor = one.divide(a);
        else
        {
            const decay = scaledDecay(power);
            factor = decreasing ? decay : one.divide(decay);
        }
        if (decreasing && power.exponent >= exponentBias + 1)
            return fromEndpoint!true(mu, scale, xi, Term(factor, false, true));
        const diff = B.combine(Term(factor, false, true), Term(one, true, true));
        // The small-power branch handles differences below the working
        // grid. Here |factor-1| has at least half the working width left.
        return addOffset!bits(mu, scale.multiply(diff.value).divide(k), negative);
    }
}

package(mir.stat.distribution) auto gevTail(bool upper, uint bits)(Fp!bits x, Fp!bits mu, Fp!bits sigma, Fp!bits xi)
{
    return Evaluation!bits.tail!upper(x, mu, sigma, xi);
}

package(mir.stat.distribution) auto gevDensity(bool logarithmic, uint bits)(Fp!bits x, Fp!bits mu, Fp!bits sigma, Fp!bits xi)
{
    return Evaluation!bits.density!logarithmic(x, mu, sigma, xi);
}

package(mir.stat.distribution) auto gevQuantile(uint bits)(Fp!bits p, Fp!bits mu, Fp!bits sigma, Fp!bits xi)
{
    return Evaluation!bits.quantile(p, mu, sigma, xi);
}

// Unit rate corresponds to p = exp(-1), the center of the GEV transform.
// The probability is irrational, but the intermediate is exactly testable.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias E = Evaluation!64;
    alias T = Fp!64;
    assert(E.fromRate(E.S.from(T(1)), T(-3), E.S.from(T(2)), T(0.5)) == T(-3));
}
