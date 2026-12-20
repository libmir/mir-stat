/++ Harrell-Davis coefficients, trimming, and numerical accumulation. +/
module mir.stat.descriptive.univariate.quantiles.harrell_davis;

import mir.stat.descriptive.univariate.quantiles.common;
import mir.stat.distribution.internal.beta_large_shape : BetaShapeSeries, useLargeShapeBeta;
import mir.math.sum: Summation, Summator;

// Offsets from p avoid rounding a narrow frequency window to absolute
// probabilities. At p the log-density slope simplifies to (2*p-1)/(p*q).
private TrimmedHDWindow frequencyHDOffsetWindow(real p, real n, real a, real b, real width)
    @safe pure nothrow @nogc
{
    import mir.stat.distribution.internal.beta_large_shape : betaLog1pmx;
    const q = 1 - p;
    const slope = (2 * p - 1) / (p * q);
    real logDensityRatio(real offset)
    {
        return slope * offset + (a - 1) * betaLog1pmx(offset / p)
            + (b - 1) * betaLog1pmx(-offset / q);
    }
    const modeOffset = (2 * p - 1) / (n - 1);
    real low = modeOffset - width, high = modeOffset;
    for (;;)
    {
        const mid = low + (high - low) / 2;
        if (mid == low || mid == high) break;
        if (logDensityRatio(mid) < logDensityRatio(mid + width)) low = mid;
        else high = mid;
    }
    const left = low + (high - low) / 2, right = left + width;
    return TrimmedHDWindow(left, right, -left, -right);
}

// An asymmetric interior highest-density interval has equal endpoint densities.
private real trimmedHDInteriorLower(real a, real b, real width)
    @safe pure nothrow @nogc
{
    import std.algorithm: min, max;
    import std.math: log1p;
    assert(a > 1 && b > 1 && a != b);
    const mode = (a - 1) / (a + b - 2);
    real low = max(0.0L, mode - width), high = min(mode, 1 - width);
    // Stop when the bracket has no representable midpoint. A bound also
    // handles roots very close to zero without a long subnormal search.
    foreach (_; 0 .. 256)
    {
        const mid = low + (high - low) / 2;
        if (mid == low || mid == high) break;
        const difference = (a - 1) * log1p(-width / (mid + width))
            + (b - 1) * log1p(width / (1 - mid - width));
        if (difference < 0) low = mid;
        else high = mid;
    }
    return low + (high - low) / 2;
}

private struct TrimmedHDWindow
{
    real lower, upper, lowerTail, upperTail;
}

private TrimmedHDWindow trimmedHDWindow(real a, real b, real effectiveSize)
    @safe pure nothrow @nogc
{
    import std.algorithm: min;
    import std.math: sqrt;

    const root = sqrt(effectiveSize), width = 1 / root;
    if (a <= 1 || b <= 1 || a == b)
    {
        // Rationalize 1 - 1/sqrt(n) to avoid cancellation near n=1.
        // For square n, exact row boundaries then round like the row
        // coordinates. Reflect the window to obtain its tail coordinates.
        const remaining = (effectiveSize - 1) / (effectiveSize + root);
        if (a <= 1) return TrimmedHDWindow(0, width, 1, remaining);
        if (b <= 1) return TrimmedHDWindow(remaining, 1, width, 0);
        const lower = remaining / 2, upper = (root + 1) / (2 * root);
        return TrimmedHDWindow(lower, upper, upper, lower);
    }
    const lower = trimmedHDInteriorLower(a, b, width);
    const upper = min(1.0L, lower + width);
    return TrimmedHDWindow(lower, upper, 1 - lower, 1 - upper);
}

// The interval is fixed-width, with boundary modes and symmetric/asymmetric
// interior modes. These checks exercise the interval solver independently.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    import std.math: log;
    assert(trimmedHDWindow(1, 1, 1).lower == 0);
    assert(trimmedHDWindow(0.5L, 4.5L, 4).lower == 0);
    assert(trimmedHDWindow(4.5L, 0.5L, 4).lower == 0.5L);
    assert(trimmedHDWindow(2.5L, 2.5L, 4).lower == 0.25L);
    const left = trimmedHDInteriorLower(2, 5, 0.25L);
    const right = left + 0.25L;
    assert(left > 0 && right < 1);
    assert((log(left) + 4 * log(1-left)).approxEqual(
        log(right) + 4 * log(1-right), 1e-13L, 1e-13L));
    assert(trimmedHDInteriorLower(5, 2, 0.25L).approxEqual(1-right, 1e-13L, 1e-13L));
}

// Close to the median, a rounded window endpoint and a rounded row
// boundary can coincide even when a sliver of that row is retained.
// Measure each sliver from the symmetric edge in unnormalized mass units.
private struct TrimmedHDMedianEdge
{
    private alias E = WeightedQuantileExpansion;
    real shift, lower, radius = 0, total;
    E edgeMass;

    static TrimmedHDMedianEdge prepare(real p, real n, real total, real squares)
        @safe pure nothrow @nogc
    {
        import std.math : fabs, log1p, sqrt;
        TrimmedHDMedianEdge edge;
        const dp = p - 0.5L;
        if (fabs(dp) > sqrt(real.epsilon) || n <= 1)
            return edge;
        const root = sqrt(n), width = 1 / root;
        const lower = (n - 1) / (2 * (n + root));
        // Differentiate the equal-log-density equation at p=1/2. By
        // reflection the displacement is odd, so the next term is cubic.
        const shift = dp == 0 ? 0.0L : dp * ((1 + 1 / n) / 2) * (log1p(width / lower) / width);
        // Limit the Taylor approximation relative to the nearest endpoint,
        // and limit midpoint integration relative to the window width.
        if (fabs(shift) > sqrt(real.epsilon) * lower ||
            fabs(shift) > 32 * real.epsilon + sqrt(cast(real) double.epsilon) * width)
            return edge;
        // In mass units the window width is sqrt(sum of squared weights).
        // For ordinary and expanded frequency samples this is sqrt(n).
        const massWidth = sqrt(squares);
        const accurateWidth = E(massWidth) +
            E((E(squares) - E(massWidth) * E(massWidth)).value / (2 * massWidth));
        edge.shift = shift;
        edge.edgeMass = (E(total) - accurateWidth) * E(0.5L);
        edge.lower = edge.edgeMass.value / total;
        edge.radius = 32 * real.epsilon + 2 * fabs(shift);
        edge.total = total;
        return edge;
    }

    // The row ends at 'through' in the lower-tail or reflected upper-tail
    // coordinate. Clamp its retained interval to the row's mass.
    real overlap(real before, real through, bool reflected) const
        @safe pure nothrow @nogc
    {
        import std.algorithm : min, max;
        const offset = ((E(through) - edgeMass).value / total)
                     + (reflected ? shift : -shift);
        return max(0.0L, min(offset, (through - before) / total));
    }
}

// Use the smaller independently accumulated mass as the beta argument. Even
// an independently summed prefix or suffix can round to one: evaluating at
// that rounded endpoint would discard the opposite, still-representable mass.
private real weightedBetaBoundary(Series)(real mass, real complement, real a, real b,
    auto ref Series series)
    @safe pure nothrow @nogc
{
    import mir.stat.distribution.beta: betaCDF, betaCCDF;
    static if (is(Series == BetaShapeSeries))
    {
        if (useLargeShapeBeta(a, b))
        {
            import mir.stat.distribution.internal.beta_large_shape : betaLargeShapeTailAt;
            const tail = mass > 0.5L ? betaLargeShapeTailAt!true(complement, b, a, series)
                                     : betaLargeShapeTailAt!false(mass, a, b, series);
            if (tail >= 0 && tail <= 1) return tail;
        }
    }
    return mass > 0.5L ? betaCCDF(complement, b, a) : betaCDF(mass, a, b);
}

// Ordinary observations have a common maximum interval width of 1/n.
// The beta log-density slope decreases on the eligible (a,b > 1) support.
// Two roots therefore bound all intervals with |slope|/n <= 1/4.
private struct HDMidpointWeights(bool variableWidth)
{
    private real a, b, mode, reflectedMode, peak, nMinusOne;
    static if (variableWidth)
    {
        private real rankWidth, maxWidth, modeOffset;
    }
    else
    {
        private real lower, upperTail;
    }

    this(real a, real b, real n, real p) @safe pure nothrow @nogc
    {
        import mir.stat.distribution.beta : betaPDF;
        import std.math : sqrt;

        real edge(real u, real v)
        {
            // Smaller root of t*x*(1-x) = u-(u+v)*x, rationalized.
            enum t = 0.25L;
            return 2 * u / (t + u + v + sqrt((t - u - v) ^^ 2 + 4 * t * v));
        }
        this.a = a;
        this.b = b;
        nMinusOne = n - 1;
        mode = (a - 1) / (a + b - 2);
        reflectedMode = (b - 1) / (a + b - 2);
        peak = a <= b ? betaPDF(mode, a, b) : betaPDF(reflectedMode, b, a);
        static if (variableWidth)
        {
            rankWidth = 1 / n;
            modeOffset = (2 * p - 1) / nMinusOne;
            maxWidth = 0.15L * sqrt(p * (1 - p) / (n + 2));
        }
        else
        {
            lower = edge((a - 1) / n, (b - 1) / n);
            upperTail = edge((b - 1) / n, (a - 1) / n);
        }
    }

    // Both midpoint paths return a negative sentinel for direct beta evaluation.
    static if (!variableWidth)
    real fixedWidthMidpoint(real left, real right, real leftTail, real rightTail)
        const @safe pure nothrow @nogc
    {
        if (left < lower || rightTail < upperTail) return -1;
        if (left < 0.5L)
        {
            const width = right - left;
            return correctedAt(width, (left - mode) + width / 2, a, b, mode, reflectedMode);
        }
        const width = leftTail - rightTail;
        return correctedAt(width, (rightTail - reflectedMode) + width / 2, b, a, reflectedMode, mode);
    }

    // In offset coordinates left and right are measured from p and the
    // suffixes from 1-p. In absolute coordinates use the smaller tail to
    // retain the width of a row near one. Trimmed callers pass clipped edges.
    static if (variableWidth)
    real variableWidthMidpoint(real left, real right, real leftTail,
        real rightTail, real p, bool offsets) const @safe pure nothrow @nogc
    {
        const reflected = offsets ? left >= 0 : left >= 0.5L;
        const width = reflected ? leftTail - rightTail : right - left;
        if (width <= 0) return 0;
        const x = offsets ? p + left : left;
        const y = offsets ? (1 - p) + rightTail : rightTail;
        if (x > 0 && y > 0 && width <= 8 * maxWidth)
        {
            // The beta log-density slope decreases across the interval.
            // Check both ends even when a single row spans the mode.
            const fromMode = offsets ? left - modeOffset :
                (reflected ? reflectedMode - leftTail : left - mode);
            const toMode = offsets ? right - modeOffset :
                (reflected ? reflectedMode - rightTail : right - mode);
            const leftSlope = -nMinusOne * fromMode / (x * (offsets ? (1 - p) + leftTail : leftTail));
            const rightSlope = -nMinusOne * toMode / ((offsets ? p + right : right) * y);
            // Before subdividing, require the slope bound over the smaller of
            // the row width and 1/n (1/effectiveSize for relative weights).
            const rankStep = width < rankWidth ? width : rankWidth;
            if (rankStep * leftSlope > 0.25L || -rankStep * rightSlope > 0.25L)
                return -1;
            foreach (parts; [1, 2, 4, 8])
            {
                const step = width / parts;
                if (step > maxWidth || step * leftSlope > 0.25L || -step * rightSlope > 0.25L)
                    continue;
                const start = reflected ? -toMode : fromMode;
                real mass = 0;
                foreach (j; 0 .. parts)
                {
                    const delta = start + (j + 0.5L) * step;
                    mass += reflected ? correctedAt(step, delta,
                        b, a, reflectedMode, mode) :
                        correctedAt(step, delta, a, b, mode, reflectedMode);
                }
                return mass;
            }
        }

        return -1;
    }

    private real correctedAt(real width, real delta,
        real a, real b, real mode, real complementMode) const @safe pure nothrow @nogc
    {
        import mir.stat.distribution.internal.beta_large_shape : betaLog1pmx;
        import std.math : exp;

        // The linear terms cancel at the mode. Both calculation paths
        // use normalized beta mass, including partly trimmed intervals.
        const logRatio = (a - 1) * betaLog1pmx(delta / mode)
                       + (b - 1) * betaLog1pmx(-delta / complementMode);
        // Form both coordinates from the displacement to preserve small tails.
        const x = mode + delta, complement = complementMode - delta;
        const u = width / x, v = width / complement;
        const slope = -nMinusOne * delta * u / complement;
        real previous = 1, current = slope, correction = 1;
        // Match powers in x(1-x)g' = [(a-1)-(a+b-2)x]g. Integrating
        // g(x+width*z)/g(x) over [-1/2,1/2] retains only even powers.
        static foreach (k; 1 .. 6)
        {{
            const next = ((slope - k * (u - v)) * current +
                ((k - 1) - (a + b - 2)) * u * v * previous) / (k + 1);
            static if ((k + 1) % 2 == 0)
                correction += next / ((k + 2) * (1 << (k + 1)));
            previous = current;
            current = next;
        }}
        return width * peak * exp(logRatio) * correction;
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    // Each row contains 32 expanded ranks. The retained central interval
    // needs subdivision; splitting this count must preserve its mass.
    enum n = 130976UL, k = 65472UL;
    struct Row { double value; ulong cumulative; }
    const Row[2] rows = [Row(0, k), Row(1, n)];
    const Row[3] split = [Row(0, k - 16), Row(0, k), Row(1, n)];
    Row[n / 32] grouped;
    foreach (i, ref row; grouped)
        row = Row(i * 32 < k ? 0 : 1, (i + 1) * 32);
    static foreach (trimmed; [false, true])
    {{
        alias at = weightedHarrellDavisAt!(real, trimmed, true, true, const(Row)[]);
        // Independent integration of the beta density above k/n.
        enum expected = trimmed ? 0.551603007674577614059L : 0.535228926435912691311L;
        assert(fabs(at(grouped[], 0.5L, n, n) - expected) < 3e-13L);
        // Two very wide rows exercise the direct fallback. Splitting a row
        // away from the step must give the same estimate to working accuracy.
        assert(fabs(at(rows[], 0.5L, n, n) - at(split[], 0.5L, n, n)) < 2e-10L);
    }}
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;

    // Concentrate narrow rows around an asymmetric beta peak. The midpoint
    // recurrence on the reflected side needs the small complementary coordinate.
    enum ulong n = 1UL << 53, target = 65537, stride = 31, radius = 2048;
    enum p = cast(real)target / n;
    struct Row { double value; ulong cumulative; }
    Row[2 + (2 * radius + stride - 1) / stride] rows;
    rows[0] = Row(0, target - radius);
    foreach (i, ref row; rows[1 .. $ - 1])
    {
        const end = target - radius + (i + 1) * stride;
        row = Row(end > target + 90 ? 1 : 0, end);
    }
    rows[$ - 1] = Row(1, n);
    alias direct = weightedHarrellDavisAt!(real, false, true, false, const(Row)[]);
    alias midpoint = weightedHarrellDavisAt!(real, false, true, true, const(Row)[]);
    assert(fabs(midpoint(rows[], p, n, n) - direct(rows[], p, n, n)) < 1e-13L);
}

package F harrellDavisSpread(F, QuantileAlgo algorithm, bool frequency, Workspace, P, Q)(
    scope Workspace rows, P lo, Q hi)
{
    const real n = rows[$ - 1].cumulative;
    return harrellDavisSpread!(F, algorithm, frequency)(rows, lo, hi, n, n);
}

package F harrellDavisSpread(F, QuantileAlgo algorithm, bool frequency, Workspace, P, Q)(
    scope Workspace rows, P lo, Q hi, real sampleSize, real squares)
{
    import std.traits : Unqual;
    assert(lo >= 0 && lo <= 1 && hi >= 0 && hi <= 1, "IQR probabilities must be in [0, 1]");
    alias T = Unqual!(typeof(rows[0].value));
    static if (isTrimmedHarrellDavis!algorithm)
    {
        alias Location = QuantileLocation!T;
        Location at(real p)
        {
            if (p == 0 || p == 1)
                return Location(rows[p == 0 ? 0 : rows.length - 1].value);
            return weightedHarrellDavisAt!(Location, true, frequency, usesHDMidpoint!algorithm)(rows, p, sampleSize, squares);
        }
        const lower = at(lo);
        return cast(F)at(hi).difference(lower);
    }
    else
    {
        const origin = QuantileOrigin!T(rows[0].value, rows[$ - 1].value);
        real at(real p)
        {
            if (p == 0) return origin(rows[0].value);
            if (p == 1) return origin(rows[$ - 1].value);
            return weightedHarrellDavisAt!(real, false, frequency, usesHDMidpoint!algorithm)(rows, p, sampleSize, squares, origin);
        }
        const lower = at(lo);
        return cast(F)(at(hi) - lower);
    }
}

// Choose both the mass coordinate and the probability tail carefully. The
// smaller coordinate avoids endpoint rounding; subtracting lower or upper
// beta probabilities avoids cancellation when forming interval coefficients.
package F weightedHarrellDavisAt(F, bool trimmed, bool frequency = false, bool midpointWeights = false, Workspace, Origin = typeof(null))(scope Workspace workspace,
    real probability, real effectiveSize, real squares, Origin origin = Origin.init)
{
    import std.math: fabs;
    enum centered = is(F == QuantileLocation!T, T);
    static if (centered)
    {
        static assert(trimmed);
        F location;
    }
    auto finish(real value)
    {
        static if (centered)
        {
            location.offset = value;
            return location;
        }
        else return cast(F)value;
    }
    auto valueAt(size_t i)
    {
        static if (centered) return location.base(workspace[i].value);
        else static if (is(Origin == typeof(null))) return workspace[i].value;
        else return origin(workspace[i].value);
    }
    size_t lowIndex = 0, highIndex = workspace.length - 1;
    if (workspace[0].value == workspace[$ - 1].value)
    {
        static if (centered)
        {
            const value = workspace[0].value;
            location.base = typeof(location.base)(value, value);
            return finish(valueAt(0));
        }
        else return cast(F)valueAt(0);
    }
    enum ordinary = is(Workspace == OrdinaryHarrellDavisRows!Args, Args...);
    real scale = 0;
    const a = (effectiveSize + 1) * probability;
    const b = (effectiveSize + 1) * (1 - probability);
    static if (midpointWeights)
    {
        // Use 1/effectiveSize as the reference width. Compare its square with 0.15^2
        // times the beta variance, before preparing any midpoint state.
        // Passing this bound also puts both beta shapes above 1/0.15^2.
        if (effectiveSize + 2 > (0.15L * effectiveSize) ^^ 2 * probability * (1 - probability))
            return weightedHarrellDavisAt!(F, trimmed, frequency)(workspace,
                probability, effectiveSize, squares, origin);
    }
    const mass = workspace[$ - 1].cumulative;
    const real total = mass;
    enum partitioned = __traits(hasMember, Workspace, "prepareScan");
    real upperMass(size_t i)
    {
        static if (frequency || partitioned)
            // Counts and certified partition masses have exact differences.
            // Subtract before conversion to preserve large integer counts.
            return i == 0 ? total : mass - workspace[i - 1].cumulative;
        else
            return workspace[i].upper;
    }
    static if (trimmed)
        const edge = TrimmedHDMedianEdge.prepare(probability, effectiveSize, total, squares);
    static if (trimmed && !midpointWeights)
        BetaShapeSeries cache;
    else enum cache = null;
    static if (frequency)
    {
        const bothShapesLarge = useLargeShapeBeta(a, b);
        static if (trimmed)
        {
            import mir.stat.distribution.internal.beta_large_shape : useLargeShapeBetaTail;
            import std.algorithm : min;
            import std.math : sqrt;
            const width = 1 / sqrt(total);
            // Keep the dedicated median-edge calculation. For windows far
            // wider than the smaller tail, use the general logarithmic solver.
            const offsetWindow = useLargeShapeBetaTail(a, b) && edge.radius == 0 &&
                width <= min(probability, 1 - probability) / 4;
            const useOffsets = offsetWindow && bothShapesLarge;
        }
        else const useOffsets = bothShapesLarge;
        WeightedQuantileExpansion target;
        if (useOffsets)
            target = WeightedQuantileExpansion(total) * WeightedQuantileExpansion(probability);
    }
    else enum useOffsets = false;

    real prefixCoordinate(typeof(mass) count)
    {
        static if (frequency)
            if (useOffsets) return ((cast(real)count - target.hi) - target.lo) / total;
        return count / total;
    }
    real lowerCoordinate(size_t i)
    {
        return prefixCoordinate(i == 0 ? 0 : workspace[i - 1].cumulative);
    }
    real upperCoordinate(size_t i)
    {
        static if (frequency)
            if (useOffsets) return -lowerCoordinate(i);
        return i == workspace.length ? 0 : upperMass(i) / total;
    }
    real tail(bool upper)(real lower, real suffix)
    {
        version (mir_stat_test)
            static if (__traits(hasMember, Workspace, "evaluatedTail"))
                workspace.evaluatedTail = true;
        static if (frequency)
            if (useOffsets)
            {
                import mir.stat.distribution.internal.beta_large_shape : betaTailAtDisplacement;
                if (lower <= -probability) return upper ? 1 : 0;
                if (lower >= 1 - probability) return upper ? 0 : 1;
                return betaTailAtDisplacement!upper(probability + lower, a, b,
                    -(effectiveSize + 1) * lower, cache);
            }
        static if (upper) return weightedBetaBoundary(suffix, lower, b, a, cache);
        else return weightedBetaBoundary(lower, suffix, a, b, cache);
    }
    Summator!(real, Summation.kahan) coefficients, estimate;
    size_t first = 0, end = workspace.length;
    static if (trimmed)
    {
        import std.algorithm: min, max;
        TrimmedHDWindow queryWindow()
        {
            static if (frequency)
                if (offsetWindow)
                {
                    const window = frequencyHDOffsetWindow(probability, total, a, b, width);
                    if (useOffsets) return window;
                    // Mixed-shape tails interpolate at absolute mass coordinates.
                    // Convert only the window edges and keep the original row masses.
                    const q = 1 - probability;
                    return TrimmedHDWindow(probability + window.lower, probability + window.upper,
                        q + window.lowerTail, q + window.upperTail);
                }
            return edge.radius == 0 ? trimmedHDWindow(a, b, effectiveSize) :
                TrimmedHDWindow(edge.lower + edge.shift, (1 - edge.lower) + edge.shift,
                    (1 - edge.lower) - edge.shift, edge.lower - edge.shift);
        }
        const window = queryWindow();
        const lower = window.lower, upper = window.upper;
        // Near the median, leave a margin for edgeOverlap in mass units.
        // Elsewhere skip a row only when both coordinates put it strictly
        // outside the window. A rounded prefix can hide a suffix overlap.
        const cutoff = edge.radius == 0 ? 0 : (edge.lower - edge.radius) * total;
        static if (frequency || partitioned)
        {
            import std.traits : Unqual;
            bool before(bool upperEdge)(Unqual!(typeof(mass)) count)
            {
                if (edge.radius != 0)
                {
                    static if (upperEdge) return mass - count >= cutoff;
                    else return count < cutoff;
                }
                const prefix = prefixCoordinate(count);
                const suffix = useOffsets ? -prefix : (mass - count) / total;
                static if (upperEdge) return prefix <= upper || suffix >= window.upperTail;
                else return prefix < lower && suffix > window.lowerTail;
            }
        }
        static if (partitioned)
            workspace.prepareScan(&before!false, &before!true, first, end);
        else
        {
            size_t bound(bool upperEdge)(size_t lo)
            {
                size_t hi = workspace.length;
                while (lo < hi)
                {
                    const mid = lo + (hi - lo) / 2;
                    bool advance;
                    static if (frequency)
                    {
                        static if (upperEdge)
                            advance = before!true(mid ? workspace[mid - 1].cumulative : 0);
                        else
                            advance = before!false(workspace[mid].cumulative);
                    }
                    else if (edge.radius != 0)
                    {
                        static if (upperEdge)
                            advance = upperMass(mid) >= cutoff;
                        else
                            advance = workspace[mid].cumulative < cutoff;
                    }
                    else static if (upperEdge)
                        advance = lowerCoordinate(mid) <= upper || upperCoordinate(mid) >= window.upperTail;
                    else
                        advance = lowerCoordinate(mid + 1) < lower && upperCoordinate(mid + 1) > window.lowerTail;
                    if (advance) lo = mid + 1;
                    else hi = mid;
                }
                return lo;
            }
            first = bound!false(0);
            end = bound!true(first);
            static if (__traits(hasMember, Workspace, "orderWindow"))
                workspace.orderWindow(first, end);
        }
        // Only exterior rows very close to either edge risk losing their
        // entire contribution. Both passes must agree on their support.
        real edgeOverlap(size_t i, real right)
        {
            if (fabs(right - edge.lower) <= edge.radius)
                return edge.overlap(i ? workspace[i - 1].cumulative : 0, workspace[i].cumulative, false);
            const suffix = upperMass(i);
            if (fabs(suffix / total - edge.lower) <= edge.radius)
                return edge.overlap(i + 1 == workspace.length ? 0 : upperMass(i + 1), suffix, true);
            return -1;
        }
        // Excluded observations must not set the scale: a huge excluded value
        // could otherwise make every retained value underflow on division.
        static if (ordinary)
            real infiniteContribution = 0;
        static if (centered) lowIndex = end;
        foreach (i; first .. end)
        {
            const left = lowerCoordinate(i);
            const right = lowerCoordinate(i + 1);
            const leftTail = left >= lower ? upperCoordinate(i) : window.lowerTail;
            const rightTail = right <= upper ?
                upperCoordinate(i + 1) : window.upperTail;
            const overlap = edge.radius == 0 ? -1.0L : edgeOverlap(i, right);
            if (overlap >= 0 ? overlap == 0 :
                min(right, upper) <= max(left, lower) && rightTail >= leftTail) continue;
            static if (centered)
            {
                lowIndex = min(lowIndex, i);
                highIndex = i;
            }
            const real value = workspace[i].value;
            static if (ordinary)
                if (fabs(value) == real.infinity)
                    infiniteContribution += value;
            static if (!centered) scale = max(scale, fabs(value));
        }
        static if (ordinary)
            if (infiniteContribution != 0) return finish(infiniteContribution);
        static if (centered)
        {
            assert(lowIndex <= highIndex && lowIndex < end);
            location.base = typeof(location.base)(workspace[lowIndex].value, workspace[highIndex].value);
            scale = max(fabs(valueAt(lowIndex)), fabs(valueAt(highIndex)));
        }
        if (scale == 0) return finish(0);
    }
    else
    {
        const real lowValue = valueAt(lowIndex), highValue = valueAt(highIndex);
        scale = fabs(lowValue) > fabs(highValue) ? fabs(lowValue) : fabs(highValue);
        static if (ordinary)
            if (scale == real.infinity) return finish(lowValue + highValue);
    }
    static if (midpointWeights)
        auto weights = HDMidpointWeights!(!ordinary)(a, b, effectiveSize, probability);
    static struct Boundary
    {
        real probability;
        bool upper;

        real massTo(Boundary next) const
        {
            const mass = !next.upper ? next.probability - probability :
                upper ? probability - next.probability : 1 - probability - next.probability;
            // Roundoff in nearly equal probabilities can produce a negative weight.
            return mass < 0 ? 0 : mass;
        }
    }
    static if (!trimmed)
    {
        import mir.stat.distribution.internal.beta_large_shape : useLargeShapeBetaTail;
        import std.math : sqrt;

        // For displacement d = (n+1)*|x-p| and m = min(a,b), the beta
        // deviance is at least d²/(2*(m+d)). Beyond 160*(160+sqrt(m))
        // this exceeds 12800, so even a binary128 tail rounds to zero.
        // On [0,1] a mixed-shape grid cell spans at most 256*epsilon.
        // Reserve four such widths so even the farther interpolation
        // endpoint stays outside the bound after coordinate rounding.
        // A radius of two disables the shortcut outside these beta kernels.
        enum k = 160.0L;
        const radius = useLargeShapeBetaTail(a, b) ?
            k * (k + sqrt(a < b ? a : b)) / (effectiveSize + 1) + 4 * 256 * real.epsilon : 2.0L;
        const center = useOffsets ? 0.0L : probability;
        const opposite = useOffsets ? 0.0L : 1 - probability;
        const leftLimit = center - radius, rightLimit = center + radius;
        const suffixLow = opposite - radius, suffixHigh = opposite + radius;
    }
    Boundary previous = Boundary(0, false);
    Boundary boundary(real x, real suffix, bool alreadyUpper)
    {
        static if (!trimmed)
        {
            // The prefix and suffix can have independent rounding errors.
            if (x < leftLimit && suffix > suffixHigh) return Boundary(0, false);
            if (x > rightLimit && suffix < suffixLow) return Boundary(0, true);
        }
        static if (midpointWeights)
        {
            if (useOffsets ? x <= 0 : x <= probability)
                return Boundary(tail!false(x, suffix), false);
        }
        else if (!alreadyUpper)
        {
            // Select the tail by beta probability even for singular
            // shapes, where the mean can be far from the median.
            const lower = tail!false(x, suffix);
            if (lower <= 0.5L) return Boundary(lower, false);
        }
        return Boundary(tail!true(x, suffix), true);
    }
    static if (trimmed || midpointWeights)
    {
        // Clipping and midpoint integration can interrupt a run of direct
        // intervals. Verify both coordinates before reusing a boundary.
        real previousRight = real.nan, previousSuffix;
        real interval(real left, real right, real leftTail, real rightTail)
        {
            static if (midpointWeights)
            {
                static if (ordinary)
                    const integrated = weights.fixedWidthMidpoint(left, right, leftTail, rightTail);
                else
                    const integrated = weights.variableWidthMidpoint(left, right,
                        leftTail, rightTail, probability, useOffsets);
                if (integrated >= 0) return integrated;
            }
            const start = left == previousRight && leftTail == previousSuffix ?
                previous : boundary(left, leftTail, false);
            previous = boundary(right, rightTail, start.upper);
            previousRight = right;
            previousSuffix = rightTail;
            return start.massTo(previous);
        }
    }
    foreach (i; first .. end)
    {
        static if (trimmed)
        {
            const left = lowerCoordinate(i);
            const right = lowerCoordinate(i + 1);
            if (edge.radius != 0)
            {
                const overlap = edgeOverlap(i, right);
                if (overlap >= 0)
                {
                    if (overlap > 0)
                    {
                        import mir.stat.distribution.beta : betaPDF;
                        // Integrate the sliver directly. Its two CDF values
                        // can round to the same number.
                        const below = right <= 0.5L;
                        const midpoint = (below ? right : upperCoordinate(i)) - overlap / 2;
                        const coefficient = overlap * (below ? betaPDF(midpoint, a, b)
                                                            : betaPDF(midpoint, b, a));
                        coefficients.put(coefficient);
                        estimate.put(coefficient * (valueAt(i) / scale));
                    }
                    continue;
                }
            }
            const clippedLeft = max(left, lower), clippedRight = min(right, upper);
            // Preserve independently accumulated suffixes for unclipped edges.
            const leftTail = left >= lower ? upperCoordinate(i) : window.lowerTail;
            const rightTail = right <= upper ?
                upperCoordinate(i + 1) : window.upperTail;
            // Equal rounded prefixes may still enclose a nonzero upper mass.
            if (clippedRight <= clippedLeft && rightTail >= leftTail) continue;
            auto coefficient = interval(clippedLeft, clippedRight, leftTail, rightTail);
        }
        else static if (!midpointWeights)
        {
            // Untrimmed rows share every boundary. The first lower tail
            // and the last upper tail are both exactly zero.
            const next = i + 1 == end ? Boundary(0, true) :
                boundary(lowerCoordinate(i + 1), upperCoordinate(i + 1), previous.upper);
            auto coefficient = previous.massTo(next);
            previous = next;
        }
        else
            auto coefficient = interval(lowerCoordinate(i), lowerCoordinate(i + 1),
                upperCoordinate(i), upperCoordinate(i + 1));
        coefficients.put(coefficient);
        estimate.put(coefficient * (valueAt(i) / scale));
    }
    version (mir_stat_test)
    {
        static if (__traits(hasMember, Workspace, "evaluatedTail"))
            assert(workspace.evaluatedTail == workspace.expectEvaluation);
        static if (__traits(hasMember, Workspace, "expectedSeriesBuilds"))
            assert(cache.preparations == workspace.expectedSeriesBuilds);
    }
    assert(coefficients.sum > 0, "weightedQuantile: invalid Harrell-Davis coefficients");
    auto normalized = estimate.sum / coefficients.sum;
    const low = valueAt(lowIndex) / scale, high = valueAt(highIndex) / scale;
    if (normalized < low) normalized = low;
    if (normalized > high) normalized = high;
    return finish(normalized * scale);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.distribution.beta : betaCCDF;
    import std.math : fabs;

    // The outer boundaries at 1/8 and 7/8 underflow. A step ten standard
    // deviations from the center still contributes through a tiny tail.
    enum n = 262_144;
    enum step = n / 2 + 10 * 256;
    struct Row { real value; ulong cumulative, upper; }
    const shape = (n + 1) / 2.0L;
    const expected = 1e100L * betaCCDF(cast(real)step / n, shape, shape);
    assert(expected > 1e76L);
    foreach (reflect; [false, true])
    {
        const rank = reflect ? n - step : step;
        const low = reflect ? -1e100L : 0.0L;
        const high = reflect ? 0.0L : 1e100L;
        const Row[4] rows = [Row(low, n / 8, n), Row(low, rank, 7 * n / 8),
            Row(high, 7 * n / 8, n - rank), Row(high, n, n / 8)];
        static foreach (frequency; [false, true])
            static foreach (midpoint; [false, true])
            {{
                const actual = weightedHarrellDavisAt!(real, false, frequency, midpoint)(
                    rows[], 0.5L, n, n);
                assert(fabs(actual / expected - (reflect ? -1 : 1)) < 1e-12L);
            }}
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp;

    // Both sides of the cutoff already round to zero. Track the beta call
    // at the sole interior boundary to distinguish evaluation from skipping.
    struct Row { real value, cumulative, upper; }
    static struct Rows
    {
        Row[2] data;
        alias data this;
        bool expectEvaluation, evaluatedTail;
    }
    // Mixed shapes 16384 and 245760 give an exact unpadded radius of
    // 160*(160+128)/262144 = 45/256. Reflect to exercise both tails.
    enum n = 262_143;
    enum p = 1.0L / 16;
    const x = p + 45.0L / 256 + 1024 * real.epsilon;
    const y = 1 - x;
    foreach (reflect; [false, true])
    {
        void check(real prefix, real suffix, bool evaluate)
        {
            Rows rows;
            rows.expectEvaluation = evaluate;
            rows.data[0] = Row(reflect ? -1 : 0, reflect ? suffix : prefix, 1);
            rows.data[1] = Row(reflect ? 0 : 1, 1, reflect ? prefix : suffix);
            const actual = weightedHarrellDavisAt!(real, false)(rows, reflect ? 1 - p : p, n, n);
            assert(actual == 0);
        }
        check(nextDown(x), nextUp(y), true);
        check(x, y, true);
        check(nextUp(x), y, true);
        check(x, nextDown(y), true);
        check(nextUp(x), nextDown(y), false);
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;

    // A step inside the window has the same estimate with unit rows or
    // two grouped counts. Count reads to catch a full scan in either pass.
    enum n = 65_536;
    struct Row { double value; ulong cumulative; }
    static struct Rows
    {
        size_t step;
        size_t reads;
        enum length = n;
        size_t opDollar() const { return length; }
        Row opIndex(size_t i)
        {
            ++reads;
            assert(reads < length);
            return Row(i < step ? 0 : 1, i + 1);
        }
    }
    foreach (step; [n / 4, 3 * n / 4])
    {
        const p = cast(real)step / n;
        const Row[2] grouped = [Row(0, step), Row(1, n)];
        const expected = weightedHarrellDavisAt!(real, true, true)(grouped[], p, n, n);
        const actual = weightedHarrellDavisAt!(real, true, true)(Rows(step), p, n, n);
        assert(fabs(actual - expected) < 1e-12L);
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;

    // Unit rows with a step 64 ranks above the target. Independently
    // integrate the beta density on each side of the step in the
    // equal-endpoint-density window using 65 decimal digits.
    enum n = 262_144;
    struct Row { double value; ulong cumulative, upper; }
    static struct Rows
    {
        size_t step, expectedSeriesBuilds;
        enum length = n;
        size_t opDollar() const { return length; }
        Row opIndex(size_t i) const { return Row(i < step ? 0 : 1, i + 1, n - i); }
    }
    const real[3] expected = [0.353713872182337468809611184394013692L,
                              0.355415542040125656812930392093239504L,
                              0.354511360830498739857451332183077757L];
    foreach (i, reference; expected)
    {
        const rank = (i + 3) * (n / 8);
        const p = cast(real)rank / n;
        // Exercise both mass coordinates and the count-offset path.
        static foreach (frequency; [false, true])
        {{
            // Reflection changes the ordered shapes only away from the median.
            auto rows = Rows(rank + 64, p == 0.5L ? 1 : 2);
            const actual = weightedHarrellDavisAt!(real, true, frequency)(rows, p, n, n);
            assert(fabs(actual - reference) < 2e-12L);
        }}
    }
}

// Present ordinary order statistics to the beta kernel without storing unit weights.
package struct OrdinaryHarrellDavisRows(V, bool cached = false)
{
    V values;
    static if (cached)
    {
        import mir.stat.descriptive.univariate.internal.partition: partitionAtWithCache;

        ulong[] established;

        this(V values, ulong[] established)
        {
            this.values = values;
            this.established = established;
            // The kernel checks the extrema for a constant sample before
            // finding the window. Both ranks are shared with later queries.
            partitionAtWithCache(values, 0, established);
            partitionAtWithCache(values, length - 1, established);
        }

        void orderWindow(size_t first, size_t end)
        {
            import mir.ndslice.sorting: sort;
            // Boundary searches use only ranks. Order the contributing
            // interval before the scale and coefficient passes read values.
            assert(first < end && end <= length);
            partitionAtWithCache(values, first, established);
            partitionAtWithCache(values, end - 1, established);

            // Never move a cached pivot, even within a run of equal values.
            size_t i = first + 1;
            while (i < end - 1)
            {
                if (established[i / 64] & (1UL << (i % 64)))
                {
                    ++i;
                    continue;
                }
                size_t j = i + 1;
                while (j < end - 1 && !(established[j / 64] & (1UL << (j % 64))))
                    ++j;
                if (j > i + 1)
                    sort(values[i .. j]);
                for (; i < j; ++i)
                    established[i / 64] |= 1UL << (i % 64);
            }
        }
    }

    struct Row
    {
        typeof(V.init[0]) value;
        real cumulative, upper;
    }
    @property size_t length() { return values.length; }
    alias opDollar = length;
    Row opIndex(size_t i) { return Row(values[i], i + 1, length - i); }
}
