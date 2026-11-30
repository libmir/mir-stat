/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: Mir Stat Authors.
+/
module mir.stat.distribution.internal.normal_finite_box;

import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_bivariate_normal: BivariateNormal;
import mir.stat.distribution.internal.fp_scaled_probability: scaledSqrt;

@safe pure nothrow @nogc:

// Signed working values with a separate exponent. All divisions below
// have positive denominators except for the Legendre root correction.
private struct BoxScalar(uint bits)
{
    alias T = Fp!bits;
    alias F = BivariateNormal!T;
    F.V v;

    this(T x) { v = F.B.term(x); }
    this(int x) { this(T(x)); }
    this(F.V x) { v = x; }

    BoxScalar opBinary(string op)(BoxScalar b) const
    {
        static if (op == "+") return BoxScalar(F.add(v, b.v));
        else static if (op == "-") return BoxScalar(F.sub(v, b.v));
        else static if (op == "*") return BoxScalar(F.times(v, b.v));
        else static if (op == "/")
        {
            assert(b.v.present);
            auto q = F.div(v, b.v.value);
            return BoxScalar(b.v.negative ? F.neg(q) : q);
        }
        else static assert(false);
    }

    int opCmp(BoxScalar b) const { return F.cmp(v, b.v); }
}

private N root(N)(N x)
{
    static if (is(N == double))
    {
        import std.math: sqrt;
        return sqrt(x);
    }
    else return N(N.F.pos(scaledSqrt(x.v.value, false)));
}

private N gaussian(N)(N q)
{
    static if (is(N == double))
    {
        import mir.math.common: exp;
        return exp(-q);
    }
    else return N(N.F.decay(q.v));
}

// Positive roots rounded to the nearest 1/65536, used only as Newton
// starting points. Compute both the roots and weights at working precision.
private void legendreRule(N)(int order, N[] nodes, N[] weights)
{
    static immutable int[] seeds4 = [22281, 56435];
    static immutable int[] seeds8 = [12022, 34441, 52210, 62934];
    static immutable int[] seeds16 = [6227, 18455, 30017, 40493, 49506, 56730, 61904, 64841];
    static immutable int[] seeds24 = [4198, 12525, 20647, 28429, 35745, 42473, 48505, 53740, 58092, 61491, 63880, 65221];
    const(int)[] seeds;
    switch (order)
    {
        case 4: seeds = seeds4; break;
        case 8: seeds = seeds8; break;
        case 16: seeds = seeds16; break;
        case 24: seeds = seeds24; break;
        default: assert(0);
    }
    foreach (i, seed; seeds)
    {
        auto x = N(seed) / N(65536);
        N derivative;
        static if (is(N == double)) enum iterations = 4;
        else enum iterations = 8;
        foreach (step; 0 .. iterations)
        {
            auto prev = N(1), curr = x;
            foreach (j; 2 .. order + 1)
            {
                const next = (N(2 * j - 1) * x * curr - N(j - 1) * prev) / N(j);
                prev = curr;
                curr = next;
            }
            derivative = N(order) * (prev - x * curr) / (N(1) - x * x);
            if (step + 1 < iterations) x = x - curr / derivative;
        }
        nodes[i] = N(0) - x;
        nodes[order - 1 - i] = x;
        // Weights for the uniform average on [-1,1].
        weights[i] = weights[order - 1 - i] = N(1) / ((N(1) - x * x) * derivative * derivative);
    }
}

version(mir_stat_test) version = mir_stat_test_multivariate_normal;
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import std.math: abs;
    // A normalized n-point rule integrates x^(2n-2) to 1/(2n-1).
    foreach (order; [4, 8, 16, 24])
    {
        double[24] nodes, weights;
        legendreRule(order, nodes[], weights[]);
        double total = 0, moment = 0;
        foreach (i; 0 .. order)
        {
            assert(abs(nodes[i]) < 1 && weights[i] > 0);
            total += weights[i];
            auto term = weights[i];
            foreach (_; 0 .. 2 * order - 2) term *= nodes[i];
            moment += term;
        }
        assert(abs(total - 1) < 8 * double.epsilon);
        assert(abs(moment * (2 * order - 1) - 1) < 128 * double.epsilon);
    }
}

private struct BoxRule(T)
{
    static if (is(T == double)) alias N = double;
    else static if (is(T == Fp!bits, uint bits))
    {
        alias N = BoxScalar!bits;
        enum precision = bits;
    }

    N[3] center;
    N[3][3] slope;
    N norm;
    int order; // zero means no admissible rule

    double error;
    size_t evaluations() const { return order * order * order; }

    auto workingMass()
    {
        assert(order);
        const result = norm * boxAverage(order, center, slope);
        static if (is(T == double)) return result;
        else return result.v;
    }
}

// Called after the independent marginal/pair path has declined. A fourth
// active axis factors out only when its covariance with every other active
// axis is exactly zero. Keep the triple in increasing storage-index order.
package(mir.stat.distribution) bool finiteBoxAxes(alias connected)(scope const(size_t)[] active,
    ref size_t[3] triple, out size_t marginal)
{
    marginal = size_t.max;
    if (active.length == 3)
    {
        triple[] = active;
        return true;
    }
    if (active.length != 4) return false;
    bool[4] linked;
    foreach (j; 1 .. 4) foreach (i; 0 .. j)
        if (connected(active[i], active[j])) linked[i] = linked[j] = true;
    size_t count;
    foreach (i, axis; active)
    {
        if (linked[i])
        {
            if (count == 3) return false;
            triple[count++] = axis;
        }
        else marginal = axis;
    }
    return count == 3;
}

// Exactly three active, connected coordinates, in increasing index order.
// The caller validates the full selected covariance before accepting a result.
package(mir.stat.distribution) auto prepareFiniteNormalBox(L, U, C, M)(scope L lo, scope U hi, scope C mu,
    scope auto ref M metric, scope const(size_t)[] axes,
    double absoluteTolerance, double relativeTolerance, size_t budget, double marginalMass = 1,
    bool exactMarginal = true)
{
    import mir.stat.covariance_views: TrianglePolicy;
    import mir.stat.internal.linearAlgebra.types: Element;
    import std.math: isFinite;
    alias T = Element!L;
    assert(axes.length == 3);
    T[3][3] covariance;
    foreach (i, a; axes)
    {
        static if (is(T == double))
        {
            if (!isFinite(lo[a]) || !isFinite(hi[a]) || !(metric.storage[a, a] > 0))
                return BoxRule!T.init;
        }
        else if (lo[a].isSpecial || hi[a].isSpecial) return BoxRule!T.init;
        foreach (j; 0 .. i + 1)
        {
            const b = axes[j];
            static if (M.triangle == TrianglePolicy.lower) covariance[i][j] = metric.storage[a, b];
            else covariance[i][j] = metric.storage[b, a];
            covariance[j][i] = covariance[i][j];
        }
    }
    // The Cholesky pivots and transformed box depend on axis order.
    // Try the caller's order first and stop at the first admissible rule.
    static immutable int[3][6] orders = [
        [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    foreach (ref order; orders)
    {
        T[3] lower, upper, mean;
        T[3][3] permuted;
        foreach (i, k; order)
        {
            const a = axes[k];
            lower[i] = lo[a];
            upper[i] = hi[a];
            mean[i] = mu[a];
            foreach (j; 0 .. i + 1) permuted[i][j] = covariance[k][order[j]];
        }
        auto rule = prepareBoxOrder(lower, upper, mean, permuted, absoluteTolerance, relativeTolerance,
            budget, marginalMass, exactMarginal);
        if (rule.order) return rule;
    }
    return BoxRule!T.init;
}

private BoxRule!T prepareBoxOrder(T)(ref T[3] lo, ref T[3] hi, ref T[3] mu,
    ref T[3][3] covariance, double absoluteTolerance, double relativeTolerance, size_t budget,
    double marginalMass, bool exactMarginal)
{
    import std.math: isFinite;
    alias Result = BoxRule!T;
    alias N = Result.N;
    N[3] sd, center;
    N[3][3] slope;
    auto volume = N(1);
    foreach (i; 0 .. 3)
    {
        sd[i] = root(N(covariance[i][i]));
        const width = (N(hi[i]) - N(lo[i])) / sd[i];
        const halfWidth = width / N(2);
        center[i] = (N(lo[i]) - N(mu[i])) / sd[i] + halfWidth;
        volume = volume * width;
        foreach (j; 0 .. 3) slope[i][j] = i == j ? halfWidth : N(0);
    }

    // Forward substitution by the Cholesky factor of the correlation
    // matrix maps the unit cube to standard normal coordinates.
    N[3][3] chol;
    foreach (i; 0 .. 3)
    {
        foreach (j; 0 .. i + 1)
        {
            auto r = i == j ? N(1) : N(covariance[i][j]) / sd[i] / sd[j];
            foreach (k; 0 .. j) r = r - chol[i][k] * chol[j][k];
            if (i == j)
            {
                // Exclude ill-conditioned solves and cancellation in the determinant.
                if (!(r > N(1) / N(16))) return Result.init;
                chol[i][i] = root(r);
            }
            else chol[i][j] = r / chol[j][j];
        }
        foreach (k; 0 .. i)
        {
            center[i] = center[i] - chol[i][k] * center[k];
            foreach (j; 0 .. i + 1) slope[i][j] = slope[i][j] - chol[i][k] * slope[k][j];
        }
        center[i] = center[i] / chol[i][i];
        foreach (j; 0 .. i + 1) slope[i][j] = slope[i][j] / chol[i][i];
        volume = volume / chol[i][i];
    }

    auto maxRate = N(0), curvature = N(0);
    foreach (i; 0 .. 3)
    {
        auto reach = center[i] < N(0) ? N(0) - center[i] : center[i];
        auto column = N(0);
        foreach (j; 0 .. 3)
        {
            const s = slope[i][j];
            reach = reach + (s < N(0) ? N(0) - s : s);
            column = column + slope[j][i] * slope[j][i];
        }
        maxRate = maxRate + reach * reach / N(2);
        if (column > curvature) curvature = column;
    }
    if (!(maxRate <= N(4))) return Result.init;
    static if (is(T == double))
    {
        import std.math: PI;
        enum double twoPi = 2 * PI;
        // Scale both the estimate and its error before selecting the rule.
        const norm = (volume / (twoPi * root(twoPi))) * marginalMass;
        if (!(norm >= 64*double.min_normal && isFinite(norm))) return Result.init;
    }
    else
    {
        const s = N.F.Marginal.make().rootTwoPi;
        const norm = volume / N(N.F.pos(s.power(3)));
    }

    // In one integration variable t the unnormalized density is entire.
    // On a complex circle of radius r its modulus is <= exp(A*r^2/2),
    // where A is the squared length of that column of the affine map.
    // Cauchy's estimate at r^2=2n/A and the Gauss-Legendre remainder
    // (DLMF 3.5.19 and 3.5.21, https://dlmf.nist.gov/3.5.v)
    // for a uniform average give <= 2*(e*A/(8n))^n. The factor
    // 4^n/((2n+1)*binom(2n,n)^2) is <= 2/4^n. The three positive
    // normalized rules telescope, so their errors add. Use a looser
    // bound below. The exact density average is at least exp(-4)>1/64.
    int order;
    double error;
    foreach (n; [4, 8, 16, 24])
    {
        if (n * n * n > budget) break;
        const ratio = curvature / N(2 * n);
        auto bound = N(16);
        foreach (_; 0 .. n) bound = bound * ratio;
        static if (is(T == double))
        {
            import std.algorithm: max;
            // Reserve room for rounding in the solve, rule and sums,
            // even when the quadrature truncation term is negligible.
            // For a product also allow for standardization, tail subtraction
            // in the marginal interval, and the final multiplication.
            const allowance = exactMarginal ? 4096 : 32768;
            error = norm * (bound + allowance * double.epsilon);
            if (error > max(absoluteTolerance, relativeTolerance * (norm / 64))) continue;
        }
        else
        {
            auto target = N.F.number(1);
            target.exponent -= Result.precision + 14;
            if (bound > N(N.F.pos(target))) continue;
        }
        order = n;
        break;
    }
    if (!order) return Result.init;
    return Result(center, slope, norm, order, error);
}

private N boxAverage(N)(int order, ref N[3] center, ref N[3][3] slope)
{
    N[24] nodes, weights;
    legendreRule(order, nodes[], weights[]);
    const half = N(1) / N(2);
    auto sum = N(0);
    foreach (i; 0 .. order)
    {
        const z0 = center[0] + slope[0][0] * nodes[i];
        const y1 = center[1] + slope[1][0] * nodes[i];
        const y2 = center[2] + slope[2][0] * nodes[i];
        auto middle = N(0);
        foreach (j; 0 .. order)
        {
            const z1 = y1 + slope[1][1] * nodes[j];
            const x2 = y2 + slope[2][1] * nodes[j];
            const square = z0 * z0 + z1 * z1;
            auto inner = N(0);
            foreach (k; 0 .. order)
            {
                const z2 = x2 + slope[2][2] * nodes[k];
                inner = inner + weights[k] * gaussian!N((square + z2 * z2) * half);
            }
            middle = middle + weights[j] * inner;
        }
        sum = sum + weights[i] * middle;
    }
    return sum;
}
