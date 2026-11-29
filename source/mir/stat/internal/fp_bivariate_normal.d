/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: Mir Stat Authors.
+/
module mir.stat.internal.fp_bivariate_normal;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.stat.internal.fp_location_scale: addOffset, position;
import mir.stat.internal.fp_pi: guardedPi;
import mir.stat.internal.fp_scaled_probability: exponentBias, scaledDecay, scaledSqrt;
import mir.stat.internal.fp_shape_transform: ShapeTransform;

@safe pure nothrow @nogc:

package(mir.stat) struct BivariateNormal(T : Fp!bits, uint bits)
{
    static assert(bits <= 512, "bivariate normal supports up to 512 coefficient bits");
    alias B = ShapeTransform!bits;
    alias S = B.S;
    alias V = B.Term;
    alias W = Fp!(B.work);

    static T nan() { return T(false, long.max, UInt!bits(1)); }
    static T infinity(bool negative) { return T(negative, long.max, UInt!bits(0)); }
    static S number(uint i) { return S.from(W(i)); }
    static V pos(S a) { return V(a, false, true); }
    static V neg(V a)
    {
        if (a.present) a.negative = !a.negative;
        return a;
    }
    alias add = B.combine;
    static V sub(V a, V b) { return add(a, neg(b)); }
    static V mul(V a, S b)
    {
        if (a.present) a.value = a.value.multiply(b);
        return a;
    }

    static V div(V a, S b)
    {
        if (a.present) a.value = a.value.divide(b);
        return a;
    }

    static V times(V a, V b)
    {
        if (!a.present || !b.present) return V.init;
        return V(a.value.multiply(b.value), a.negative != b.negative, true);
    }
    static V square(V a)
    {
        if (a.present)
        {
            a.value = a.value.multiply(a.value);
            a.negative = false;
        }
        return a;
    }
    static T finish(V a)
    {
        return a.present ? addOffset!bits(T(0), a.value, a.negative) : T(0);
    }
    static V decay(V rate)
    {
        if (!rate.present) return pos(number(1));
        // Even the reciprocal product of the two smallest scales cannot
        // rescue a density once the rate reaches 2^^65.
        if (rate.value.exponent >= exponentBias + 66) return V.init;
        return pos(scaledDecay(rate.value));
    }

    static bool validCorrelation(T r, bool singular)
    {
        if (r.isSpecial) return false;
        r.sign = false;
        const side = position(r, T(1));
        return singular ? side <= 0 : side < 0;
    }

    struct Coordinate
    {
        T observation, mean, scale;

    }

    // Form the numerator before dividing by either marginal scale.
    // Sorting the four dyadics exposes small terms after leading products
    // cancel, including a mean far below the working grid of its observation.
    static V linear(Coordinate x, Coordinate y, V weight, bool subtract)
    {
        const sx = S.from(x.scale), sy = S.from(y.scale);
        V[4] terms = [mul(B.term(x.observation), sy), neg(mul(B.term(x.mean), sy)),
            times(mul(B.term(y.observation), sx), weight),
            neg(times(mul(B.term(y.mean), sx), weight))];
        if (subtract)
        {
            terms[2] = neg(terms[2]);
            terms[3] = neg(terms[3]);
        }
        foreach (i; 0 .. 3)
        {
            foreach (j; i + 1 .. 4)
                if (terms[j].present && (!terms[i].present ||
                    terms[j].value.exponent > terms[i].value.exponent))
                {
                    const tmp = terms[i];
                    terms[i] = terms[j];
                    terms[j] = tmp;
                }
        }
        V sum;
        foreach (v; terms) sum = add(sum, v);
        return div(sum, sx.multiply(sy));
    }

    static T density(bool logarithmic)(Coordinate x, Coordinate y, T rho)
    {
        if (x.observation.isNaN || y.observation.isNaN) return nan();
        if (x.observation.isInfinity || y.observation.isInfinity)
            return logarithmic ? infinity(true) : T(0);
        const one = pos(number(1));
        const plus = add(one, B.term(rho)).value;
        const minus = sub(one, B.term(rho)).value;
        auto rate = add(div(square(linear(x, y, one, false)), plus),
                        div(square(linear(x, y, one, true)), minus));
        if (rate.present) rate.value.exponent -= 2;

        auto denom = S.from(guardedPi!(B.work)()).multiply(scaledSqrt(plus.multiply(minus), false))
            .multiply(S.from(x.scale)).multiply(S.from(y.scale));
        denom.exponent += 1;
        static if (logarithmic)
        {
            const l = B.logarithm(denom);
            const peak = l.coefficient ? V(S.from(l), !l.sign, true) : V.init;
            return finishLogDensity(peak, rate);
        }
        else return finish(div(decay(rate), denom));
    }

    static T finishLogDensity(V peak, V rate)
    {
        const result = sub(peak, rate);
        // The logarithm of the approximate normalizer has an absolute
        // error even if the computed log density cancels exactly.
        if (!result.present || result.value.exponent + B.work - bits - 80 < exponentBias)
            return nan();
        return finish(result);
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias F = BivariateNormal!(Fp!64);
    const peak = F.pos(F.number(1));
    assert(F.finishLogDensity(peak, peak).isNaN);

    // At 448 working bits the guard accepts a residual of 2^^-305.
    // Halving it leaves too few reliable bits after cancellation.
    const threshold = Fp!64(false, -368, UInt!64(1UL << 63));
    auto delta = F.B.term(threshold);
    assert(F.finishLogDensity(peak, F.sub(peak, delta)) == threshold);
    delta.value.exponent -= 1;
    assert(F.finishLogDensity(peak, F.add(peak, delta)).isNaN);
}
