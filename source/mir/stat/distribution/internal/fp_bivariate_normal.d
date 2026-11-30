/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: Mir Stat Authors.
+/
module mir.stat.distribution.internal.fp_bivariate_normal;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_location_scale: addOffset, position;
import mir.stat.distribution.internal.fp_pi: guardedPi;
import mir.stat.distribution.internal.fp_scaled_probability: exponentBias, scaledDecay, scaledSqrt;
import mir.stat.distribution.internal.fp_shape_transform: ShapeTransform;

@safe pure nothrow @nogc:

package(mir.stat.distribution) struct BivariateNormal(T : Fp!bits, uint bits)
{
    static assert(bits <= 512, "bivariate normal supports up to 512 coefficient bits");
    alias B = ShapeTransform!bits;
    alias S = B.S;
    alias V = B.Term;
    alias W = Fp!(B.work);

    static T nan() { return T(false, long.max, UInt!bits(1)); }
    static T infinity(bool negative) { return T(negative, long.max, UInt!bits(0)); }
    static S number(uint i) { return S.from(W(i)); }
    static S half(S a)
    {
        a.exponent -= 1;
        return a;
    }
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
    static int cmp(V a, V b)
    {
        const d = sub(a, b);
        return !d.present ? 0 : d.negative ? -1 : 1;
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
        T observation, mean;
        S scale;

        this(T observation, T mean, T scale)
        {
            this(observation, mean, S.from(scale));
        }

        this(T observation, T mean, S scale)
        {
            this.observation = observation;
            this.mean = mean;
            this.scale = scale;
        }

        V value() const
        {
            return div(sub(B.term(observation), B.term(mean)), scale);
        }
    }

    // Form the numerator before dividing by either marginal scale.
    // Sorting the four dyadics exposes small terms after leading products
    // cancel, including a mean far below the working grid of its observation.
    static V linear(Coordinate x, Coordinate y, V weight, bool subtract)
    {
        const sx = x.scale, sy = y.scale;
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
            .multiply(x.scale).multiply(y.scale);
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

    struct End
    {
        V v;
        int inf; // -1 and +1 are the two infinite bounds
    }

    static End end(Coordinate x)
    {
        if (x.observation.isInfinity)
            return End(V.init, x.observation.sign ? -1 : 1);
        return End(x.value);
    }

    static int order(End a, End b)
    {
        if (a.inf != b.inf) return a.inf < b.inf ? -1 : 1;
        return a.inf ? 0 : cmp(a.v, b.v);
    }

    static End reflect(End a) { return End(neg(a.v), -a.inf); }

    struct Axis
    {
        Coordinate lo, hi;

        Axis reflected() const
        {
            auto a = Coordinate(hi.observation, hi.mean, hi.scale);
            auto b = Coordinate(lo.observation, lo.mean, lo.scale);
            a.observation.sign = !a.observation.sign;
            a.mean.sign = !a.mean.sign;
            b.observation.sign = !b.observation.sign;
            b.mean.sign = !b.mean.sign;
            return Axis(a, b);
        }

        V width() const
        {
            if (lo.observation.isInfinity || hi.observation.isInfinity) return V.init;
            return div(sub(B.term(hi.observation), B.term(lo.observation)), lo.scale);
        }
    }

    // Keep the small normal tail on its own exponent until the joint result
    // is rounded. Only bounded arguments are materialized for erfcx.
    struct Marginal
    {
        S rootTwoPi;

        static Marginal make()
        {
            auto v = S.from(guardedPi!(B.work)());
            v.exponent += 1;
            return Marginal(scaledSqrt(v, false));
        }

        V phi(V x) const { return div(decay(mul(square(x), half(number(1)))), rootTwoPi); }

        V upper(End x) const
        {
            const one = pos(number(1));
            if (x.inf) return x.inf < 0 ? one : V.init;
            if (!x.v.present) return pos(half(one.value));
            const q = half(square(x.v).value);
            auto tail = decay(pos(q));
            if (tail.present)
            {
                if (x.v.value.exponent + B.work < exponentBias)
                    tail = pos(half(one.value));
                else
                {
                    import mir.stat.distribution.internal.fp_erf: erfcxPositive;
                    const u = scaledSqrt(q, false);
                    // The tail exponent is already in the decay. The smooth
                    // erfcx factor only needs guard bits for the final product.
                    const arg = u.finish!(bits + 128);
                    tail = mul(tail, half(S.from(erfcxPositive(arg))));
                }
            }
            return x.v.negative ? sub(one, tail) : tail;
        }

        V mass(End lo, End hi, V width) const
        {
            if (lo.inf < 0) return upper(reflect(hi));
            if (hi.inf > 0) return upper(lo);
            if (!width.present) return V.init;
            const linear = neg(times(lo.v, width));
            const quadratic = neg(square(width));
            if ((!linear.present || linear.value.exponent <= exponentBias - 3) &&
                quadratic.value.exponent <= exponentBias - 3)
            {
                // Integrate exp(-lo*w*t-w^2*t^2/2) on [0,1]. Consecutive
                // coefficients obey n*c_n = -lo*w*c_(n-1)-w^2*c_(n-2).
                V previous;
                auto current = pos(number(1)), sum = current;
                foreach (uint n; 1 .. bits + 64)
                {
                    const next = div(add(times(linear, current), times(quadratic, previous)), number(n));
                    sum = add(sum, div(next, number(n + 1)));
                    if ((!next.present || next.value.exponent + bits + 64 < exponentBias) &&
                        (!current.present || current.value.exponent + bits + 64 < exponentBias)) break;
                    previous = current;
                    current = next;
                }
                return times(times(phi(lo.v), width), sum);
            }
            return hi.v.negative ? sub(upper(reflect(hi)), upper(reflect(lo))) :
                sub(upper(lo), upper(hi));
        }
    }

    // Compare original affine coordinates before narrowing their common
    // numerator. This also determines the surviving interval at |rho|=1.
    static V difference(Coordinate a, Coordinate b)
    {
        return linear(a, b, pos(number(1)), true);
    }

    static int coordinateOrder(Coordinate a, Coordinate b)
    {
        if (a.observation.isInfinity || b.observation.isInfinity)
            return order(end(a), end(b));
        const d = difference(a, b);
        return !d.present ? 0 : d.negative ? -1 : 1;
    }

    static V intersection(Marginal m, Axis x, Axis y)
    {
        auto lo = coordinateOrder(x.lo, y.lo) < 0 ? y.lo : x.lo;
        auto hi = coordinateOrder(x.hi, y.hi) < 0 ? x.hi : y.hi;
        if (coordinateOrder(hi, lo) <= 0) return V.init;
        const w = lo.observation.isInfinity || hi.observation.isInfinity ?
            V.init : difference(hi, lo);
        return m.mass(end(lo), end(hi), w);
    }

    struct Line
    {
        End origin;
        V slope;

        End at(V z) const
        {
            return origin.inf ? origin : End(add(origin.v, times(slope, z)));
        }
    }

    static V magnitude(V a) { a.negative = false; return a; }

    static V larger(V a, V b)
    {
        return !a.present || (b.present && a.value.exponent < b.value.exponent) ? b : a;
    }

    // A panel uses t in [-1,1], z=center+h*t. A Gaussian (or a product
    // of two Gaussians) satisfies g'=(a+b*t)*g in these coordinates.
    struct GaussianSeries
    {
        V previous, current, a, b;

        void advance(uint n)
        {
            auto next = div(add(times(a, current), times(b, previous)), number(n));
            previous = current;
            current = next;
        }
    }

    struct Piece
    {
        Line lo, hi;
        V constantWidth; // exact when finite boundaries move in parallel

        V widthAt(End a, End b) const
        {
            if (a.inf || b.inf) return V.init;
            return constantWidth.present ? constantWidth : sub(b.v, a.v);
        }
    }

    struct Integral
    {
        Marginal m;
        V sum;
        uint panels;
        uint panelBudget;

        // Monotone density envelope on the real panel. For a conditional
        // interval at distance d from zero use P <= exp(-d^2/2), also
        // multiplying by its width when that improves the bound.
        V bound(Piece p, V left, V right, S width) const
        {
            V x;
            if (right.negative) x = right;
            else if (left.present && !left.negative) x = left;
            auto l = p.lo.at(p.lo.slope.negative ? right : left);
            auto u = p.hi.at(p.hi.slope.negative ? left : right);
            V y;
            if (!l.inf && l.v.present && !l.v.negative) y = l.v;
            if (!u.inf && u.v.negative) y = u.v;
            auto q = add(square(x), square(y));
            if (q.present) q.value.exponent -= 1;
            auto result = mul(decay(q), width);
            const w = p.constantWidth;
            if (w.present && w.value.exponent <= exponentBias) result = times(result, w);
            return result;
        }

        static bool bounded(V v)
        {
            return !v.present || v.value.exponent <= exponentBias;
        }

        static bool smallCoefficient(V v, V sum)
        {
            return !v.present || v.value.exponent + bits + 80 < sum.value.exponent;
        }

        bool panel(Piece p, V center, S h, out V area) const
        {
            const lo = p.lo.at(center), hi = p.hi.at(center);
            const width = p.widthAt(lo, hi);
            if (!lo.inf && !hi.inf && (!width.present || width.negative)) return false;
            GaussianSeries f;
            f.a = neg(mul(center, h));
            f.b = neg(pos(h.multiply(h)));
            if (!bounded(f.a) || !bounded(f.b)) return false;
            const phi = m.phi(center);
            const base = times(phi, m.mass(lo, hi, width));
            if (!base.present || base.negative) return false;
            f.current = base;
            GaussianSeries[2] edge;
            V maxTerm = base;
            foreach (i; 0 .. 2)
            {
                const line = i ? p.hi : p.lo;
                const y = i ? hi : lo;
                if (y.inf || !line.slope.present) continue;
                const dy = mul(line.slope, h);
                // A remote boundary whose density is negligible across
                // |t| <= 2 contributes less than a guarded relative ulp.
                const excursion = mul(magnitude(dy), number(2));
                const nearest = sub(magnitude(y.v), excursion);
                if (nearest.present && !nearest.negative &&
                    (!dy.present || dy.value.exponent <= exponentBias))
                {
                    auto envelope = times(times(phi, m.phi(nearest)), magnitude(dy));
                    if (!envelope.present || envelope.value.exponent + bits + 96 < base.value.exponent)
                        continue;
                }
                auto g = GaussianSeries.init;
                g.current = times(times(phi, m.phi(y.v)), dy);
                if (!i) g.current = neg(g.current);
                g.a = sub(f.a, times(dy, y.v));
                g.b = sub(f.b, square(dy));
                if (!bounded(g.a) || !bounded(g.b)) return false;
                edge[i] = g;
                maxTerm = larger(maxTerm, g.current);
            }
            const lost = maxTerm.value.exponent - base.value.exponent;
            if (lost + bits + 96 >= B.work) return false;
            V average = base;
            for (uint n = 1; ; ++n)
            {
                if (n >= 8 && average.present && !average.negative &&
                    smallCoefficient(f.current, average) && smallCoefficient(f.previous, average) &&
                    smallCoefficient(edge[0].current, average) && smallCoefficient(edge[0].previous, average) &&
                    smallCoefficient(edge[1].current, average) && smallCoefficient(edge[1].previous, average))
                    break;
                // All six coefficients are bounded by 4/n times the previous maximum
                // every two orders once |a| and |b| are at most one.
                // This bounds the remaining integral even at a symmetry
                // point where an isolated odd coefficient vanishes.
                if (n > B.work) return false;
                // For f = phi(z) * (Phi(hi)-Phi(lo)), differentiating
                // both moving bounds contributes signed Gaussian products.
                const forcing = add(edge[0].current, edge[1].current);
                const next = div(add(add(times(f.a, f.current), times(f.b, f.previous)), forcing), number(n));
                f.previous = f.current;
                f.current = next;
                if (!(n & 1)) average = add(average, div(next, number(n + 1)));
                foreach (ref g; edge) if (g.current.present || g.previous.present) g.advance(n);
            }
            if (!average.present || average.negative ||
                average.value.exponent + 16 < base.value.exponent) return false;
            area = mul(average, h);
            area.value.exponent += 1;
            return true;
        }

        bool integrate(Piece p, V left, S width)
        {
            // Visit the half with the larger probability bound first.
            // A bounded explicit stack also keeps deep tail refinements
            // independent of the platform's thread stack recursion limit.
            struct Segment { V left; S width; }
            Segment[128] pending;
            size_t count = 1;
            pending[0] = Segment(left, width);
            while (count)
            {
                const seg = pending[--count];
                if (++panels > panelBudget) return false;
                const h = half(seg.width);
                const center = add(seg.left, pos(h));
                const right = add(seg.left, pos(seg.width));
                const cap = bound(p, seg.left, right, seg.width);
                if (!cap.present || cap.value.exponent + (1UL << 63) + 32 < exponentBias ||
                    (sum.present && cap.value.exponent + bits + 80 < sum.value.exponent)) continue;
                V area;
                if (panel(p, center, h, area))
                    sum = add(sum, area);
                else
                {
                    if (count + 2 > pending.length) return false;
                    const a = Segment(seg.left, h), b = Segment(center, h);
                    const leftFirst = cmp(bound(p, seg.left, center, h), bound(p, center, right, h)) >= 0;
                    pending[count++] = leftFirst ? b : a;
                    pending[count++] = leftFirst ? a : b;
                }
            }
            return true;
        }
    }

    static End scaledEnd(End y, S divisor)
    {
        return y.inf ? y : End(div(y.v, divisor));
    }

    static bool direct(ref Integral integral, Axis x, Axis y, V r, S s, S limit)
    {
        const lower = end(x.lo), upper = end(x.hi);
        const a = End(neg(pos(limit))), b = End(pos(limit));
        const clipLo = order(lower, a) < 0, clipHi = order(upper, b) > 0;
        const lo = clipLo ? a : lower, hi = clipHi ? b : upper;
        const width = clipLo || clipHi ? sub(hi.v, lo.v) : x.width;
        if (!width.present || width.negative) return true;
        const slope = neg(div(r, s));
        auto yl = scaledEnd(end(y.lo), s), yu = scaledEnd(end(y.hi), s);
        auto p = Piece(Line(yl, slope), Line(yu, slope), div(y.width, s));
        return integral.integrate(p, lo.v, width.value);
    }

    // With Y=r*X+s*Z, X and Z are independent standard normals.
    // Condition on Z when r is large. Near perfect correlation this keeps
    // the moving boundaries almost horizontal. Split exactly where a
    // transformed Y bound crosses an X bound.
    static bool residual(ref Integral integral, Axis x, Axis y, V r, S s, S limit)
    {
        V[6] cuts;
        cuts[0] = neg(pos(limit));
        cuts[1] = pos(limit);
        uint count = 2;
        foreach (xc; [x.lo, x.hi]) foreach (yc; [y.lo, y.hi])
        {
            if (xc.observation.isInfinity || yc.observation.isInfinity) continue;
            const z = div(linear(yc, xc, r, true), s);
            if (cmp(z, cuts[0]) <= 0 || cmp(z, pos(limit)) >= 0) continue;
            uint j;
            while (j < count && cmp(cuts[j], z) < 0) ++j;
            if (j < count && !cmp(cuts[j], z)) continue;
            for (uint i = count; i > j; --i) cuts[i] = cuts[i - 1];
            cuts[j] = z;
            ++count;
        }
        const xl = Line(end(x.lo)), xu = Line(end(x.hi));
        const slope = neg(pos(s.divide(r.value)));
        const yl = Line(scaledEnd(end(y.lo), r.value), slope);
        const yu = Line(scaledEnd(end(y.hi), r.value), slope);
        foreach (i; 1 .. count)
        {
            const width = sub(cuts[i], cuts[i - 1]).value;
            const center = add(cuts[i - 1], pos(half(width)));
            const fromXLo = order(xl.origin, yl.at(center)) >= 0;
            const fromXHi = order(xu.origin, yu.at(center)) <= 0;
            auto p = Piece(fromXLo ? xl : yl, fromXHi ? xu : yu);
            if (fromXLo == fromXHi)
                p.constantWidth = fromXLo ? x.width : div(y.width, r.value);
            const side = order(p.hi.at(center), p.lo.at(center));
            if (side < 0) continue;
            if (!side && !p.constantWidth.present) return false;
            if (!integral.integrate(p, cuts[i - 1], width)) return false;
        }
        return true;
    }

    // An origin quadrant subtends angle 2*atan(sqrt((1-|r|)/(1+|r|)))
    // or its supplement in the plane of two independent standard normals.
    static V quadrant(S edge, bool opposite)
    {
        import mir.stat.distribution.internal.fp_cauchy: cauchyTail;
        alias G = Fp!(bits + 64);
        const one = pos(number(1));
        const angle = cauchyTail!true(G(1), G(0), edge.finish!(bits + 64));
        const q = pos(S.from(angle));
        return opposite ? q : sub(pos(half(one.value)), q);
    }

    static int quadrantSide(Axis a)
    {
        if (a.lo.observation.isInfinity && !a.hi.observation.isInfinity &&
            !a.hi.value.present) return -1;
        if (a.hi.observation.isInfinity && !a.lo.observation.isInfinity &&
            !a.lo.value.present) return 1;
        return 0;
    }

    static T cdf(Coordinate x, Coordinate y, T rho)
    {
        const lower = Coordinate(infinity(true), T(0), T(1));
        return probability(Axis(lower, x), Axis(lower, y), rho);
    }

    static T probability(Axis x, Axis y, T rho, uint panelBudget = 8192)
    {
        foreach (axis; [x, y])
            if (axis.lo.observation.isNaN || axis.hi.observation.isNaN) return nan();
        foreach (axis; [x, y])
        {
            const a = axis.lo.observation, b = axis.hi.observation;
            if (a.isInfinity || b.isInfinity)
            {
                if (a.isInfinity && b.isInfinity && a.sign == b.sign) return T(0);
            }
            else if (position(a, b) == 0) return T(0);
        }
        if (rho.sign)
        {
            y = y.reflected;
            rho.sign = false;
        }
        auto m = Marginal.make();
        if (position(rho, T(1)) == 0) return finish(intersection(m, x, y));
        const r = B.term(rho);
        if (!r.present)
            return finish(times(m.mass(end(x.lo), end(x.hi), x.width),
                m.mass(end(y.lo), end(y.hi), y.width)));
        const one = pos(number(1));
        const s = scaledSqrt(sub(one, r).value.multiply(add(one, r).value), false);
        bool resolved;
        auto mass = nonsingularMass(m, x, y, r, s, panelBudget, resolved);
        return resolved ? finish(mass) : nan();
    }

    // r is the nonzero magnitude after reflection; s is the conditional standard
    // deviation. Covariance callers supply s from the determinant so it
    // survives even when the correlation rounds to one.
    static V nonsingularMass(Marginal m, Axis x, Axis y, V r, S s, uint panelBudget, out bool resolved)
    {
        resolved = true;
        const sides = quadrantSide(x) * quadrantSide(y);
        if (sides)
            return quadrant(s.divide(add(pos(number(1)), r).value), sides < 0);
        const mx = m.mass(end(x.lo), end(x.hi), x.width);
        const my = m.mass(end(y.lo), end(y.hi), y.width);
        if (!mx.present || !my.present) return V.init;
        if (x.lo.observation.isInfinity && x.hi.observation.isInfinity) return my;
        if (y.lo.observation.isInfinity && y.hi.observation.isInfinity) return mx;
        // Use the narrower finite axis as the integration variable. Even
        // if its endpoints round together its width is available directly.
        const wx = x.width, wy = y.width;
        // With two unbounded intervals, integrate along the rarer marginal
        // so the panel budget is spent where their joint mass is concentrated.
        const swapAxes = wy.present ? !wx.present || cmp(wy, wx) < 0 :
            !wx.present && cmp(my, mx) < 0;
        if (swapAxes)
        {
            const temp = x;
            x = y;
            y = temp;
        }
        const w = x.width;
        const useDirect = r.value.exponent < exponentBias ||
            (w.present && cmp(w, pos(s)) < 0);
        Integral integral;
        integral.m = m;
        integral.panelBudget = panelBudget;
        uint radius = 8;
        while (radius * radius < 2 * (bits + 88)) radius *= 2;
        auto limit = number(radius);
        // Doubling always reaches the absolute exponent-floor cutoff.
        for (;;)
        {
            integral.sum = V.init;
            const ok = useDirect ? direct(integral, x, y, r, s, limit) :
                residual(integral, x, y, r, s, limit);
            if (!ok)
            {
                resolved = false;
                return V.init;
            }
            if (useDirect && !x.lo.observation.isInfinity && !x.hi.observation.isInfinity &&
                cmp(x.lo.value, neg(pos(limit))) >= 0 && cmp(x.hi.value, pos(limit)) <= 0)
                return integral.sum;
            // Both omitted tails together are <= exp(-limit^2/2).
            const outside = decay(pos(half(limit.multiply(limit))));
            if (!outside.present || outside.value.exponent + (1UL << 63) + 32 < exponentBias ||
                (integral.sum.present && outside.value.exponent + bits + 80 < integral.sum.value.exponent))
                return integral.sum;
            limit.exponent += 1;
        }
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

version(mir_stat_test)
static if (size_t.sizeof == 4)
@safe pure nothrow @nogc unittest
{
    alias T = Fp!32;
    alias F = BivariateNormal!T;
    alias C = F.Coordinate;
    const zero = T(0), one = T(1);
    const x = C(T(false, -2, UInt!32(3)), zero, one);
    const y = C(T(true, -1, UInt!32(1)), zero, one);
    const rho = T(false, -2, UInt!32(1));
    assert(F.cdf(x, y, rho) == T(false, -33, UInt!32(0x8720d8e3)));
}
