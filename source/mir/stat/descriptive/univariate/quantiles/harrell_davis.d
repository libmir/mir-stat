/++ Harrell-Davis coefficients, trimming, and numerical accumulation. +/
module mir.stat.descriptive.univariate.quantiles.harrell_davis;

import mir.stat.descriptive.univariate.quantiles.common;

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
private real weightedBetaBoundary(real mass, real complement, real a, real b)
    @safe pure nothrow @nogc
{
    import mir.stat.distribution.beta: betaCDF, betaCCDF;
    return mass > 0.5L ? betaCCDF(complement, b, a) : betaCDF(mass, a, b);
}

// Ordinary observations have a common maximum interval width of 1/n.
// The beta log-density slope decreases on the eligible (a,b > 1) support.
// Two roots therefore bound all intervals with |slope|/n <= 1/4.
private struct HDMidpointWeights(bool variableWidth)
{
    private real a, b, mode, reflectedMode, peak;
    static if (variableWidth)
    {
        private real rankWidth, maxWidth, modeOffset, nMinusOne;
    }
    else
    {
        private real lower, upperTail, previousRight = -1, previousProbability;
        private bool previousUpper;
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
        mode = (a - 1) / (a + b - 2);
        reflectedMode = (b - 1) / (a + b - 2);
        peak = a <= b ? betaPDF(mode, a, b) : betaPDF(reflectedMode, b, a);
        static if (variableWidth)
        {
            rankWidth = 1 / n;
            nMinusOne = n - 1;
            modeOffset = (2 * p - 1) / nMinusOne;
            maxWidth = 0.15L * sqrt(p * (1 - p) / (n + 2));
        }
        else
        {
            lower = edge((a - 1) / n, (b - 1) / n);
            upperTail = edge((b - 1) / n, (a - 1) / n);
        }
    }

    static if (!variableWidth)
    real interval(real left, real right, real leftTail, real rightTail)
        @safe pure nothrow @nogc
    {
        if (left >= lower && rightTail >= upperTail)
        {
            previousRight = -1;
            return left < 0.5L ? corrected(left, right, a, b, mode, reflectedMode)
                : corrected(rightTail, leftTail, b, a, reflectedMode, mode);
        }

        const upper = left >= mode;
        const start = left == previousRight && upper == previousUpper ? previousProbability :
            (upper ? weightedBetaBoundary(leftTail, left, b, a) : weightedBetaBoundary(left, leftTail, a, b));
        const end = upper ? weightedBetaBoundary(rightTail, right, b, a) :
            weightedBetaBoundary(right, rightTail, a, b);
        previousRight = right;
        previousProbability = end;
        previousUpper = upper;
        const mass = upper ? start - end : end - start;
        return mass < 0 ? 0 : mass;
    }

    // Return a negative sentinel when the direct beta tails are required.
    // In offset coordinates left and right are measured from p and the
    // suffixes from 1-p. In absolute coordinates use the smaller tail to
    // retain the width of a row near one. Trimmed callers pass clipped edges.
    static if (variableWidth)
    real variableWidthMidpoint(real left, real right, real leftTail,
        real rightTail, real p, bool offsets) @safe pure nothrow @nogc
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
                    mass += reflected ? correctedAt(step, reflectedMode + delta, delta,
                        b, a, reflectedMode, mode) :
                        correctedAt(step, mode + delta, delta, a, b, mode, reflectedMode);
                }
                return mass;
            }
        }

        return -1;
    }

    static if (!variableWidth)
    private real corrected(real left, real right, real a, real b, real mode, real complementMode)
        const @safe pure nothrow @nogc
    {
        const width = right - left;
        const x = left + width / 2;
        return correctedAt(width, x, x - mode, a, b, mode, complementMode);
    }

    private real correctedAt(real width, real x, real delta,
        real a, real b, real mode, real complementMode) const @safe pure nothrow @nogc
    {
        import mir.stat.distribution.internal.beta_large_shape : betaLog1pmx;
        import std.math : exp;

        // The linear terms cancel at the mode. Both calculation paths
        // use normalized beta mass, including partly trimmed intervals.
        const logRatio = (a - 1) * betaLog1pmx(delta / mode)
                       + (b - 1) * betaLog1pmx(-delta / complementMode);
        // Variable-width rows retain the displacement from the mode even when
        // rounding x near one would discard digits from its complement.
        static if (variableWidth) const complement = complementMode - delta;
        else const complement = 1 - x;
        const u = width / x, v = width / complement;
        static if (variableWidth)
            const slope = -nMinusOne * delta * u / complement;
        else const slope = (a - 1) * u - (b - 1) * v;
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
    enum ordinary = is(Workspace == OrdinaryHarrellDavisRows!V, V);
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
    real upperMass(size_t i)
    {
        static if (frequency)
            // Subtract exact counts before converting the remaining mass.
            return i == 0 ? total : mass - workspace[i - 1].cumulative;
        else
            return workspace[i].upper;
    }
    static if (trimmed)
        const edge = TrimmedHDMedianEdge.prepare(probability, effectiveSize, total, squares);
    static if (frequency)
    {
        import mir.stat.distribution.internal.beta_large_shape : useLargeShapeBeta;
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

    real lowerCoordinate(size_t i)
    {
        const count = i == 0 ? 0 : workspace[i - 1].cumulative;
        static if (frequency)
            if (useOffsets) return ((cast(real)count - target.hi) - target.lo) / total;
        return count / total;
    }
    real upperCoordinate(size_t i)
    {
        static if (frequency)
            if (useOffsets) return -lowerCoordinate(i);
        return i == workspace.length ? 0 : upperMass(i) / total;
    }
    real tail(bool upper)(real lower, real suffix)
    {
        static if (frequency)
            if (useOffsets)
            {
                import mir.stat.distribution.internal.beta_large_shape : betaTailAtDisplacement;
                if (lower <= -probability) return upper ? 1 : 0;
                if (lower >= 1 - probability) return upper ? 0 : 1;
                return betaTailAtDisplacement!upper(probability + lower, a, b,
                    -(effectiveSize + 1) * lower);
            }
        static if (upper) return weightedBetaBoundary(suffix, lower, b, a);
        else return weightedBetaBoundary(lower, suffix, a, b);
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
        // The near-median edge check is needed only within the window or
        // its rounding margin. Search each tail in its own mass coordinate.
        if (edge.radius != 0)
        {
            const cutoff = (edge.lower - edge.radius) * total;
            size_t bound(bool upper)(size_t lo)
            {
                size_t hi = workspace.length;
                while (lo < hi)
                {
                    const mid = lo + (hi - lo) / 2;
                    static if (upper)
                        const advance = upperMass(mid) >= cutoff;
                    else
                        const advance = workspace[mid].cumulative < cutoff;
                    if (advance) lo = mid + 1;
                    else hi = mid;
                }
                return lo;
            }
            first = bound!false(0);
            end = bound!true(first);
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
    // Relative direct queries and variable-width midpoint fallbacks both
    // consume adjacent intervals from independently accumulated mass tails.
    enum useWeightedInterval = !ordinary && (!frequency || midpointWeights);
    static if (useWeightedInterval)
    {
        struct Boundary { real probability; bool upper; }
        real previousRight = real.nan, previousSuffix;
        Boundary previous;
        Boundary boundary(real x, real suffix, bool alreadyUpper)
        {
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
        real weightedInterval(real left, real right, real leftTail, real rightTail)
        {
            static if (midpointWeights)
            {
                const integrated = weights.variableWidthMidpoint(left, right, leftTail, rightTail, probability, useOffsets);
                if (integrated >= 0) return integrated;
            }
            const start = left == previousRight && leftTail == previousSuffix ?
                previous : boundary(left, leftTail, false);
            const end = boundary(right, rightTail, start.upper);
            previousRight = right;
            previousSuffix = rightTail;
            previous = end;
            const mass = !end.upper ? end.probability - start.probability :
                start.upper ? start.probability - end.probability : 1 - start.probability - end.probability;
            return mass < 0 ? 0 : mass;
        }
    }
    enum useDirectRankIntervals = !midpointWeights && !useWeightedInterval;
    static if (useDirectRankIntervals)
    {
        real lowerCDF = 0, previousTail = 0;
        bool hasPreviousTail = false;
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
                    static if (useDirectRankIntervals) hasPreviousTail = false;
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
            static if (useWeightedInterval)
                auto coefficient = weightedInterval(clippedLeft, clippedRight,
                    leftTail, rightTail);
            else static if (midpointWeights)
                auto coefficient = weights.interval(clippedLeft, clippedRight, leftTail, rightTail);
            else
            {
                lowerCDF = tail!false(clippedLeft, leftTail);
                const upperCDF = tail!false(clippedRight, rightTail);
            }
        }
        else static if (useWeightedInterval)
            auto coefficient = weightedInterval(lowerCoordinate(i), lowerCoordinate(i + 1),
                upperCoordinate(i), upperCoordinate(i + 1));
        else static if (midpointWeights)
        {
            const left = lowerCoordinate(i);
            auto coefficient = weights.interval(left, workspace[i].cumulative / total,
                upperCoordinate(i), i + 1 == end ? 0.0L : upperCoordinate(i + 1));
        }
        else
            const upperCDF = i + 1 == workspace.length ? 1.0L :
                tail!false(lowerCoordinate(i + 1), upperCoordinate(i + 1));
        static if (useDirectRankIntervals)
        {
            real coefficient;
            if (upperCDF <= 0.5L)
            {
                coefficient = upperCDF - lowerCDF;
                hasPreviousTail = false;
            }
            else
            {
                static if (trimmed)
                    const upperTail = tail!true(clippedRight, rightTail);
                else
                    const upperTail = i + 1 == workspace.length ? 0.0L :
                        tail!true(lowerCoordinate(i + 1), upperCoordinate(i + 1));
                if (lowerCDF >= 0.5L)
                {
                    // Adjacent retained intervals share this boundary. Reuse its
                    // upper probability instead of evaluating the beta tail twice.
                    // Skipped interior intervals have zero mass in both coordinates;
                    // intervals skipped before the trimmed window leave the flag unset.
                    if (hasPreviousTail)
                        coefficient = previousTail - upperTail;
                    else
                    {
                        static if (trimmed)
                            coefficient = tail!true(clippedLeft, leftTail) - upperTail;
                        else
                            coefficient = tail!true(lowerCoordinate(i), upperCoordinate(i)) - upperTail;
                    }
                }
                else
                    coefficient = 1 - lowerCDF - upperTail;
                previousTail = upperTail;
                hasPreviousTail = true;
            }
            // Roundoff in nearly identical beta evaluations must not create a
            // negative averaging weight. Renormalize the resulting coefficients.
            if (coefficient < 0)
                coefficient = 0;
            lowerCDF = upperCDF;
        }
        coefficients.put(coefficient);
        estimate.put(coefficient * (valueAt(i) / scale));
    }
    assert(coefficients.sum > 0, "weightedQuantile: invalid Harrell-Davis coefficients");
    auto normalized = estimate.sum / coefficients.sum;
    const low = valueAt(lowIndex) / scale, high = valueAt(highIndex) / scale;
    if (normalized < low) normalized = low;
    if (normalized > high) normalized = high;
    return finish(normalized * scale);
}

// Present ordinary order statistics to the beta kernel without storing unit weights.
package struct OrdinaryHarrellDavisRows(V)
{
    V values;
    struct Row
    {
        typeof(V.init[0]) value;
        real cumulative, upper;
    }
    @property size_t length() { return values.length; }
    alias opDollar = length;
    Row opIndex(size_t i) { return Row(values[i], i + 1, length - i); }
}
