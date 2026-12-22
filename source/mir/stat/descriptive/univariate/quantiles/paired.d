/++ Preparation and evaluation of quantile workspaces for paired observations and weights. +/
module mir.stat.descriptive.univariate.quantiles.paired;

import mir.stat.descriptive.univariate.quantiles.common;
import mir.stat.descriptive.univariate.quantiles.harrell_davis;
import mir.stat.descriptive.weighting: WeightInterpretation;
import mir.math.sum: Summation, Summator;
import mir.internal.utility: isFloatingPoint;
import mir.ndslice.slice: isSlice;
import std.traits: isIntegral;
import mir.stat.descriptive.univariate.internal.types: meanType;
import mir.stat.descriptive.univariate.means: midpoint;

/++ Method for extending quantile estimators to relative weights.
For types 4 through 9, both methods recover the ordinary estimator with
equal positive weights. See $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted)
for a worked comparison with unequal weights.
+/
enum RelativeQuantileMethod
{
    /// Use the empirical CDF for types 1 and 2, fractional rank for type 3, and Akinshin for continuous estimators.
    automatic,
    /// Locate the probability within a row's weight interval. Type 3 rounds the
    /// rank to the nearest observation with ties to even. Types 4 through 9 add
    /// the estimator's offset and interpolate between adjacent observations.
    fractionalRank,
    /// For types 4 through 9, average over a probability window of width
    /// one divided by the Kish effective sample size. Several rows can contribute.
    akinshin,
}

package enum validRelativeQuantileMethod(QuantileAlgo algorithm, RelativeQuantileMethod method) =
    validWeightedQuantileOptions!(WeightInterpretation.relative, algorithm) &&
    (method == RelativeQuantileMethod.automatic ||
     (method == RelativeQuantileMethod.akinshin && algorithm != QuantileAlgo.type3) ||
     (method == RelativeQuantileMethod.fractionalRank &&
      isHyndmanFanQuantile!algorithm));

package enum isWeightedInverseCDF(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type2;

package enum selectsObservation(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3;

package(mir.stat) enum isFrequencyQuantileAlgo(QuantileAlgo algorithm) =
    isHyndmanFanQuantile!algorithm || isHarrellDavis!algorithm;

package enum isWeightedUniformQuantile(QuantileAlgo algorithm) =
    algorithm >= QuantileAlgo.type4 && algorithm <= QuantileAlgo.type9;

package enum validWeightedQuantileOptions(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    (interpretation == WeightInterpretation.relative &&
        (isHyndmanFanQuantile!algorithm || isHarrellDavis!algorithm)) ||
    (interpretation == WeightInterpretation.frequency && isFrequencyQuantileAlgo!algorithm);

private enum weightedQuantileUsesEffectiveSize(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    interpretation == WeightInterpretation.relative &&
    (isHarrellDavis!algorithm || isWeightedUniformQuantile!algorithm);

private enum needsSecondWeightField(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    weightedQuantileUsesEffectiveSize!(interpretation, algorithm) ||
    (interpretation == WeightInterpretation.relative && algorithm == QuantileAlgo.type3);

package enum validRelativeQuantileResult(F, QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type1 || isFloatingPoint!F ||
    (algorithm == QuantileAlgo.type3 && isIntegral!F);

// Algorithms with the same workspace layout can share allocation and sorting code.
private enum needsIntegralType3Mass(WeightInterpretation interpretation, QuantileAlgo algorithm, Weight) =
    interpretation == WeightInterpretation.relative && algorithm == QuantileAlgo.type3 &&
    isIntegral!Weight && Weight.sizeof * 8 > real.mant_dig;

package alias WeightedQuantileEntry(T, WeightInterpretation interpretation, QuantileAlgo algorithm, Weight = real) =
    WeightedQuantileStorage!(T, interpretation == WeightInterpretation.frequency ||
        needsIntegralType3Mass!(interpretation, algorithm, Weight),
        needsSecondWeightField!(interpretation, algorithm));

private struct WeightedQuantileStorage(T, bool integralMass, bool secondWeightField)
{
    T value;
    static if (integralMass)
        ulong cumulative;
    else
        real cumulative;
    static if (secondWeightField)
        real upper;
}

package template WeightedQuantileResult(Data, QuantileAlgo algorithm)
{
    import mir.primitives: DeepElementType;
    import std.traits: Unqual;
    alias Element = Unqual!(DeepElementType!Data);
    static if (!selectsObservation!algorithm)
        alias WeightedQuantileResult = quantileType!(Element, QuantileAlgo.type7);
    else
        alias WeightedQuantileResult = Element;
}

private real weightedUniformOverlap(Workspace)(scope ref Workspace workspace,
    size_t i, real lower, real upper, real total, bool reflected)
{
    import std.algorithm: min, max;
    const left = reflected ?
        (i + 1 == workspace.length ? 0.0L : workspace[i + 1].upper / total) :
        (i == 0 ? 0.0L : workspace[i - 1].cumulative / total);
    const right = reflected ? workspace[i].upper / total :
        (i + 1 == workspace.length ? 1.0L : workspace[i].cumulative / total);
    return min(right, upper) - max(left, lower);
}

// The first type7 window ends at 1/nEff plus a possibly tiny offset. Subtract
// 1/nEff from both observation boundaries before clipping, so that offset is
// never rounded away by adding it to the window's ordinary-sized endpoint.
// Keep this separate from the ordinary helper: an extra real argument there
// increased ordinary-query cost on Linux LDC, even when its value was unused.
private real weightedUniformShiftedOverlap(Workspace)(scope ref Workspace workspace,
    size_t i, real lower, real upper, real total, bool reflected, real origin)
{
    import std.algorithm: min, max;
    const left = reflected ?
        (i + 1 == workspace.length ? 0.0L : workspace[i + 1].upper / total) :
        (i == 0 ? 0.0L : workspace[i - 1].cumulative / total);
    const right = reflected ? workspace[i].upper / total :
        (i + 1 == workspace.length ? 1.0L : workspace[i].cumulative / total);
    return min(right - origin, upper) - max(left - origin, lower);
}

// Scale the compensated coordinates by this denominator to keep all rank
// offsets integral multiples of the original squared-weight sum.
private enum uniformRankDenominator(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type5 ? 2 : algorithm == QuantileAlgo.type8 ? 3 :
    algorithm == QuantileAlgo.type9 ? 8 : 1;

// extent is the sample size in rank coordinates; step is one rank divided by
// the denominator above. Reflecting the window changes h to n + 1 - h.
private T uniformRankEnd(QuantileAlgo algorithm, T)(T extent, T step, T p, bool reflected)
{
    static if (algorithm == QuantileAlgo.type4)
        return reflected ? extent * p + step : extent * p;
    else static if (algorithm == QuantileAlgo.type5)
        return extent * p + step;
    else static if (algorithm == QuantileAlgo.type6)
        return (extent + step) * p;
    else static if (algorithm == QuantileAlgo.type7)
        return (extent - step) * p + step;
    else static if (algorithm == QuantileAlgo.type8)
        return (extent + step) * p + step;
    else static if (algorithm == QuantileAlgo.type9)
        return (extent + step * T(2)) * p + step * T(3);
    else static assert(0, "Expected a continuous Hyndman-Fan estimator");
}

// The first overlap scan establishes a safe scale. For spreads it also
// identifies the contributing observations, which can form a tight cluster
// even when the whole sample spans the full observation range.
private struct UniformWindowValues(F, T)
{
    import std.algorithm : min, max;
    import std.math : fabs;

    enum centered = is(F == QuantileLocation!Element, Element);
    real scale = 0;
    static if (centered)
    {
        T low = T.max;
        static if (isFloatingPoint!T) T high = -T.max;
        else T high = T.min;
        F location;
    }

    void include(T x)
    {
        static if (centered)
        {
            low = min(low, x);
            high = max(high, x);
        }
        else scale = max(scale, fabs(cast(real)x));
    }

    void prepare()
    {
        static if (centered)
        {
            assert(low <= high);
            location.base = QuantileOrigin!T(low, high);
            scale = max(fabs(value(low)), fabs(value(high)));
        }
    }

    real value(T x) const
    {
        static if (centered) return location.base(x);
        else return cast(real)x;
    }

    F finish(real normalized, T first, T last)
    {
        static if (centered)
        {
            if (scale != 0)
                normalized = min(value(high) / scale, max(value(low) / scale, normalized));
            location.offset = normalized * scale;
            return location;
        }
        else
        {
            if (scale == 0) return 0;
            return cast(F)(min(value(last) / scale, max(value(first) / scale, normalized)) * scale);
        }
    }
}

// Uniform-window counterpart of the beta-weighted estimators. Use suffixes
// for upper windows so small upper masses survive rounded cumulative prefixes.
package auto weightedUniformQuantileAt(F, QuantileAlgo algorithm, Workspace,
    bool shifted = false)(
    scope Workspace workspace, real probability, real effectiveSize)
{
    import std.algorithm: min, max;
    import std.math: fabs;
    enum partitioned = __traits(hasMember, Workspace, "windowBound");
    static if (partitioned)
    {
        const minimum = workspace.minimum, maximum = workspace.maximum;
        const total = workspace.total;
    }
    else
    {
        const minimum = workspace[0].value, maximum = workspace[$ - 1].value;
        const total = workspace[$ - 1].cumulative;
    }
    if (minimum == maximum)
        return cast(F) minimum;
    // Reflect upper probabilities before computing h, avoiding 1 - roundedCDF.
    const reflected = probability > 0.5L;
    const p = reflected ? 1 - probability : probability;
    // Below rank one, adding one to form h can erase the small interpolation
    // offset (e.g. equal weights on [0,1] at p=1e-20). Specialize this window
    // once per query. Reflected type 4 has the same unit intercept.
    static if (algorithm == QuantileAlgo.type7 && !shifted)
    {
        if ((effectiveSize - 1) * p < 1)
            return weightedUniformQuantileAt!(F, algorithm, Workspace, true)(
                workspace, probability, effectiveSize);
    }
    else static if (algorithm == QuantileAlgo.type4 && !shifted)
    {
        if (reflected && effectiveSize * p < 1)
            return weightedUniformQuantileAt!(F, algorithm, Workspace, true)(
                workspace, probability, effectiveSize);
    }
    static if (shifted)
    {
        const origin = 1 / effectiveSize;
        static if (algorithm == QuantileAlgo.type4)
            const upper = min(p, (effectiveSize - 1) / effectiveSize);
        else
            const upper = (effectiveSize - 1) * p / effectiveSize;
        const lower = upper - origin;
    }
    else
    {
        enum step = 1.0L / uniformRankDenominator!algorithm;
        const rawH = uniformRankEnd!algorithm(effectiveSize, step, p, reflected);
        const h = min(effectiveSize, max(1.0L, rawH));
        const lower = (h - 1) / effectiveSize, upper = h / effectiveSize;
    }
    size_t first = 0, last = workspace.length;
    // For tiny inputs, scanning costs less than locating the interval.
    static if (partitioned)
    {
        static if (shifted) const shift = origin;
        else enum real shift = 0;
        first = workspace.windowBound(lower, reflected, shift, false);
        last = workspace.windowBound(upper, reflected, shift, true) + 1;
    }
    else if (workspace.length > 4)
    {
        // Search in increasing CDF order, using the same division and optional
        // shift as the overlap calculation. Preserve ascending observation order
        // when accumulating, including for reflected windows.
        static foreach (findEnd; [false, true])
        {{
            size_t lo = 0, hi = workspace.length;
            while (lo < hi)
            {
                const mid = lo + (hi - lo) / 2;
                const i = reflected ? workspace.length - 1 - mid : mid;
                const right = reflected ? workspace[i].upper / total :
                    (i + 1 == workspace.length ? 1.0L : workspace[i].cumulative / total);
                static if (shifted)
                    const boundary = right - origin;
                else
                    const boundary = right;
                static if (findEnd)
                    const before = boundary < upper;
                else
                    const before = boundary <= lower;
                if (before) lo = mid + 1;
                else hi = mid;
            }
            static if (findEnd)
                last = lo == workspace.length ? lo : lo + 1;
            else
                first = lo;
        }}
    }
    if (reflected)
    {
        const begin = workspace.length - last;
        last = workspace.length - first;
        first = begin;
    }
    static if (partitioned)
        if (last - first > workspace.rowCapacity)
            workspace.prepareScan(first, last);

    import std.traits : Unqual;
    UniformWindowValues!(F, Unqual!(typeof(minimum))) values;
    foreach (i; first .. last)
    {
        static if (shifted)
            const overlap = weightedUniformShiftedOverlap(
                workspace, i, lower, upper, total, reflected, origin);
        else
            const overlap = weightedUniformOverlap(workspace, i, lower, upper, total, reflected);
        if (overlap > 0)
            values.include(workspace[i].value);
    }
    values.prepare();
    if (values.scale == 0) return values.finish(0, minimum, maximum);
    Summator!(real, Summation.kahan) coefficients, estimate;
    foreach (i; first .. last)
    {
        static if (shifted)
            const overlap = weightedUniformShiftedOverlap(
                workspace, i, lower, upper, total, reflected, origin);
        else
            const overlap = weightedUniformOverlap(workspace, i, lower, upper, total, reflected);
        if (overlap <= 0) continue;
        // The common width cancels when normalizing the retained overlaps.
        coefficients.put(overlap);
        estimate.put(overlap * (values.value(workspace[i].value) / values.scale));
    }
    assert(coefficients.sum > 0, "weightedQuantile: invalid uniform coefficients");
    return values.finish(estimate.sum / coefficients.sum, minimum, maximum);
}

// Work in unnormalized interval coordinates C*W rather than C/W. For type 7,
// the window ends at (W*W-Q)*p+Q and has width Q. Type 8 uses three times these
// coordinates to avoid rounding thirds: upper=(3*W*W+Q)*p+Q, width=3*Q.
package F compensatedWeightedUniformAt(F, QuantileAlgo algorithm, bool indexed = false, Workspace, P)(
    scope Workspace workspace, P probability,
    WeightedQuantileExpansion total, WeightedQuantileExpansion squares)
{
    import std.algorithm: min, max;
    import std.math: isFinite, fabs;
    static assert(isFloatingPoint!P, "Probabilities must be floating-point values");
    assert(isFinite(probability) && probability >= 0 && probability <= 1,
        "weightedQuantile: probability must be finite and in [0, 1]");
    if (probability == 0) return cast(F) workspace[0].value;
    if (probability == 1) return cast(F) workspace[$ - 1].value;
    if (workspace[0].value == workspace[$ - 1].value)
        return cast(F) workspace[0].value;
    alias E = WeightedQuantileExpansion;
    const reflected = probability > 0.5L;
    const p = E(reflected ? 1 - cast(real) probability : cast(real) probability);
    auto extent = total * total;
    auto width = squares;
    enum denominator = uniformRankDenominator!algorithm;
    static if (denominator != 1)
    {
        extent = extent * E(denominator);
        width = width * E(denominator);
    }
    const rawUpper = uniformRankEnd!algorithm(extent, squares, p, reflected);
    const upper = max(width, min(extent, rawUpper));
    const lower = upper - width;
    size_t first;
    static if (indexed)
    {
        size_t last = workspace.length;
        E boundary(size_t j)
        {
            const k = reflected ? workspace.length - j : j;
            E prefix;
            if (k)
            {
                prefix.hi = workspace[k - 1].cumulative;
                prefix.lo = workspace[k - 1].upper;
            }
            auto mass = reflected ? total - prefix : prefix;
            auto position = mass * total;
            static if (denominator != 1) position = position * E(denominator);
            return position;
        }

        // Locate the first row whose right boundary exceeds the window start.
        // End the scan at the first boundary reaching the window end.
        while (first < last)
        {
            const mid = first + (last - first) / 2;
            if (boundary(mid + 1) <= lower) first = mid + 1;
            else last = mid;
        }
        static if (__traits(hasMember, Workspace, "prepareScan"))
        {
            // Only a wide partitioned window needs the final rank up front.
            // Search in the same expanded coordinates as the overlap scan.
            enum capacity = Workspace.rowCapacity;
            if (workspace.length - first > capacity && boundary(first + capacity) < upper)
            {
                size_t lo = first + capacity, hi = workspace.length;
                while (lo + 1 < hi)
                {
                    const mid = lo + (hi - lo) / 2;
                    if (boundary(mid) < upper) lo = mid;
                    else hi = mid;
                }
                if (reflected) workspace.prepareScan(workspace.length - hi, workspace.length - first);
                else workspace.prepareScan(first, hi);
            }
        }
    }
    import std.traits : Unqual;
    UniformWindowValues!(F, Unqual!(typeof(workspace[0].value))) values;
    Summator!(real, Summation.kbn) coefficients, estimate;
    static foreach (accumulate; [false, true])
    {{
        static if (indexed)
            auto previous = boundary(first);
        else
            E cumulative, previous;
        foreach (j; first .. workspace.length)
        {
            const i = reflected ? workspace.length - 1 - j : j;
            static if (indexed)
                auto current = boundary(j + 1);
            else
            {
                cumulative = cumulative + E(workspace[i].cumulative);
                auto current = cumulative * total;
                static if (denominator != 1)
                    current = current * E(denominator);
            }
            const overlap = (min(current, upper) - max(previous, lower)).value;
            if (overlap > 0)
            {
                static if (accumulate)
                {
                    coefficients.put(overlap);
                    estimate.put(overlap * (values.value(workspace[i].value) / values.scale));
                }
                else values.include(workspace[i].value);
            }
            static if (indexed) if (current >= upper) break;
            previous = current;
        }
        static if (!accumulate)
        {
            values.prepare();
            if (values.scale == 0) return values.finish(0, workspace[0].value, workspace[$ - 1].value);
        }
    }}
    assert(coefficients.sum > 0, "weightedQuantile: invalid compensated uniform coefficients");
    return values.finish(estimate.sum / coefficients.sum, workspace[0].value, workspace[$ - 1].value);
}

private WeightedQuantileState!(interpretation, algorithm) prepareCompensatedWeightedUniform(
    WeightInterpretation interpretation, QuantileAlgo algorithm, Masses, Low = typeof(null))(
    scope Masses masses, real maximum, scope Low low = Low.init)
{
    alias E = WeightedQuantileExpansion;
    WeightedQuantileState!(interpretation, algorithm) state;
    import std.math : frexp, ldexp;
    int exponent;
    frexp(maximum, exponent);
    static if (is(Low == typeof(null)))
        state.uniform = UniformQuantileStorage.masses;
    else
        state.uniform = UniformQuantileStorage.expandedPrefixes;
    foreach (i; 0 .. masses.length)
    {
        // Preserve representable mass ratios before forming the products C*W and Q.
        const mass = E(ldexp(masses[i], 1 - exponent));
        state.total = state.total + mass;
        state.squares = state.squares + mass * mass;
        static if (!is(Low == typeof(null)))
        {
            masses[i] = state.total.hi;
            low[i] = state.total.lo;
        }
        else masses[i] = mass.hi;
    }
    return state;
}

// Locate a conceptual order statistic without expanding occurrence counts.
private auto frequencyQuantileFromRank(F, QuantileAlgo algorithm, Workspace)(
    scope Workspace workspace, ulong index, real fraction)
{
    size_t first = 0, last = workspace.length - 1;
    while (first < last)
    {
        const mid = first + (last - first) / 2;
        if (workspace[mid].cumulative <= index) first = mid + 1;
        else last = mid;
    }
    const value = workspace[first].value;
    static if (selectsObservation!algorithm)
        return cast(F)value;
    else
    {
        if (fraction == 0) return cast(F)value;
        const next = first + (workspace[first].cumulative == index + 1);
        static if (isQuantileParts!F)
            return F(value, workspace[next].value, fraction);
        else static if (algorithm == QuantileAlgo.type2)
            return midpoint!F(value, workspace[next].value);
        else
        {
            if (next == first) return cast(F)value;
            return interpolateQuantile!F(value, workspace[next].value, fraction);
        }
    }
}

// Round a ratio of stored masses once in the query's working precision.
package P relativeCdfBoundary(P)(real mass, real total) @safe pure nothrow @nogc
{
    const wide = mass / total;
    const rounded = cast(P) wide;
    static if (P.mant_dig < real.mant_dig)
    {
        if (wide != rounded)
        {
            import std.math: frexp, ldexp, nextDown, nextUp;
            const other = wide > rounded ? nextUp(rounded) : nextDown(rounded);
            const real gap = wide > rounded ? cast(real)other - rounded : cast(real)rounded - other;
            if ((wide > rounded ? wide - rounded : rounded - wide) == gap / 2)
            {
                // The wide quotient is exactly halfway between two P values.
                // Compute the exact remainder in units of their spacing. The
                // power-of-two scaling keeps the divisor near one even for
                // subnormal masses, and does not change its significand.
                int totalExponent, gapExponent;
                const divisor = frexp(total, totalExponent);
                frexp(gap, gapExponent);
                const remainder = ldexp(mass, 1 - gapExponent - totalExponent) % divisor;
                if (remainder != divisor / 2)
                    return (remainder > divisor / 2) == (other > rounded) ? other : rounded;
                // A true tie already rounded to the even significand.
            }
        }
    }
    return rounded;
}

private int compareIsolatedCdfBoundary(QuantileAlgo algorithm, Work)(Work p, Work boundary)
    @safe pure nothrow @nogc
{
    if (p > boundary) return 1;
    static if (algorithm == QuantileAlgo.type2)
    {
        if (p * (1 + 4 * Work.epsilon) < boundary) return -1;
    }
    else if (p < boundary) return -1;
    return 0;
}

// Compare an interior query with the cumulative mass at the end of a
// distinct value. The adjacent masses delimit its neighboring boundaries
// (zero and total at the ends). Zero denotes a boundary hit for the estimator.
package int compareRelativeCdfBoundary(QuantileAlgo algorithm, P)(
    P probability, real previous, real mass, real following, real total) @safe pure nothrow @nogc
    if (isWeightedInverseCDF!algorithm)
{
    import std.traits: CommonType, Unqual;
    alias Work = CommonType!(Unqual!P, double);
    const Work p = probability;
    const boundary = relativeCdfBoundary!Work(mass, total);
    const cmp = compareIsolatedCdfBoundary!algorithm(p, boundary);
    if (cmp) return cmp;

    // A shared narrow boundary can hide a positive-mass interval. Use the
    // stored precision and exact-boundary averaging throughout this cluster.
    if (relativeCdfBoundary!Work(previous, total) == boundary ||
        relativeCdfBoundary!Work(following, total) == boundary)
    {
        const wide = mass / total;
        return p < wide ? -1 : p > wide ? 1 : 0;
    }
    return 0;
}

package struct RelativeCdfGroup(T)
{
    size_t first, end;
    real before, through;
    T value;
}

private auto sortedCdfGroup(Workspace)(scope Workspace rows, size_t index)
{
    import std.traits: Unqual;
    const value = rows[index].value;
    size_t first = index, end = index + 1;
    if (first && rows[first - 1].value == value)
    {
        size_t low;
        while (low < first)
        {
            const mid = low + (first - low) / 2;
            if (rows[mid].value < value) low = mid + 1;
            else first = mid;
        }
    }
    if (end < rows.length && rows[end].value == value)
    {
        size_t high = rows.length;
        while (end < high)
        {
            const mid = end + (high - end) / 2;
            if (rows[mid].value == value) end = mid + 1;
            else high = mid;
        }
    }
    return RelativeCdfGroup!(Unqual!(typeof(value)))(first, end,
        first ? rows[first - 1].cumulative : 0, rows[end - 1].cumulative, value);
}

// Start from the wide lookup. Only the preceding group can newly reach p
// when its boundary is rounded to the query precision. Colliding boundaries
// retain their wide ordering. Fetch adjacent groups only near a boundary.
package F finishRelativeCdfQuery(F, QuantileAlgo algorithm, alias groupAt, Group, P)(
    Group group, P probability, real total, size_t length)
{
    import std.traits: CommonType, Unqual;
    alias Work = CommonType!(Unqual!P, double);
    const Work p = probability;
    static if (Work.mant_dig < real.mant_dig)
    {
        if (group.first && relativeCdfBoundary!Work(group.before, total) == p)
        {
            const previous = groupAt(group.first - 1);
            if (compareRelativeCdfBoundary!(QuantileAlgo.type1)(
                p, previous.before, group.before, group.through, total) == 0)
            {
                static if (algorithm == QuantileAlgo.type2)
                    return midpoint!F(previous.value, group.value);
                else
                    return cast(F) previous.value;
            }
        }
    }
    static if (algorithm == QuantileAlgo.type2)
    {
        if (group.end < length)
        {
            // Load the successor only if the isolated-boundary test hits.
            if (compareIsolatedCdfBoundary!algorithm(p,
                relativeCdfBoundary!Work(group.through, total)) == 0)
            {
                const next = groupAt(group.end);
                if (compareRelativeCdfBoundary!algorithm(
                    p, group.before, group.through, next.through, total) == 0)
                    return midpoint!F(group.value, next.value);
            }
        }
    }
    return cast(F) group.value;
}

private F finishSortedCdfQuery(F, QuantileAlgo algorithm, Workspace, P)(
    scope Workspace workspace, size_t low, P probability, real total)
{
    auto groupAt(size_t index) { return sortedCdfGroup(workspace, index); }
    return finishRelativeCdfQuery!(F, algorithm, groupAt)(
        groupAt(low), probability, total, workspace.length);
}

package auto weightedQuantileAt(F, WeightInterpretation interpretation, QuantileAlgo algorithm, Workspace, P)(
    scope Workspace workspace, P probability, real effectiveSize, real squares = 0)
{
    import std.math: isFinite;
    static assert(isFloatingPoint!P, "Probabilities must be floating-point values");
    assert(isFinite(probability) && probability >= 0 && probability <= 1,
        "weightedQuantile: probability must be finite and in [0, 1]");
    if (probability == 0)
        return cast(F) workspace[0].value;
    if (probability == 1)
        return cast(F) workspace[$ - 1].value;
    static if (isHarrellDavis!algorithm)
    {
        enum frequency = interpretation == WeightInterpretation.frequency;
        static if (frequency)
            const sampleSize = workspace[$ - 1].cumulative;
        else
            alias sampleSize = effectiveSize;
        return weightedHarrellDavisAt!(F, isTrimmedHarrellDavis!algorithm, frequency, usesHDMidpoint!algorithm)(
            workspace, probability, sampleSize, frequency ? sampleSize : squares);
    }
    else static if (interpretation == WeightInterpretation.frequency)
    {
        const total = workspace[$ - 1].cumulative;
        const rank = frequencyQuantileRank!algorithm(total, probability);
        if (rank.index == total - 1) return cast(F) workspace[$ - 1].value;
        if (rank.index == 0 && rank.fraction == 0) return cast(F) workspace[0].value;
        return frequencyQuantileFromRank!(F, algorithm)(workspace, rank.index, rank.fraction);
    }
    else static if (isWeightedUniformQuantile!algorithm)
        return weightedUniformQuantileAt!(F, algorithm)(workspace, cast(real) probability, effectiveSize);
    else
    {
        const target = cast(real) probability * workspace[$ - 1].cumulative;
        size_t low = 0;
        size_t high = workspace.length - 1;
        while (low < high)
        {
            const mid = low + (high - low) / 2;
            if (workspace[mid].cumulative < target)
                low = mid + 1;
            else
                high = mid;
        }
        // Multiplication can round p * total onto a mass boundary even when
        // p lies above it. Verify the candidate against normalized boundaries;
        // the usual case needs only these checks, not division at every step.
        const total = workspace[$ - 1].cumulative;
        if (workspace[low].cumulative / total < cast(real) probability)
        {
            ++low;
            high = workspace.length - 1;
        }
        else if (low != 0 && workspace[low - 1].cumulative / total >= cast(real) probability)
        {
            high = low - 1;
            low = 0;
        }
        // Search again only when rounding displaced the candidate. A binary
        // correction handles arbitrarily long rounded cumulative plateaus.
        while (low < high)
        {
            const mid = low + (high - low) / 2;
            if (workspace[mid].cumulative / total < cast(real) probability)
                low = mid + 1;
            else
                high = mid;
        }
        import std.traits: CommonType, Unqual;
        alias Work = CommonType!(Unqual!P, double);
        static if (algorithm == QuantileAlgo.type1 && Work.mant_dig == real.mant_dig)
            return cast(F) workspace[low].value;
        else
        {
            // A group can only move left if the previous row reaches p in
            // query precision. A group can only average if even its first
            // reached row lies within the upper tolerance. Otherwise reading
            // the one selected observation suffices, including for lazy views.
            static if (Work.mant_dig < real.mant_dig)
                const previousReaches = low &&
                    relativeCdfBoundary!Work(workspace[low - 1].cumulative, total) >= probability;
            else
                enum previousReaches = false;
            static if (algorithm == QuantileAlgo.type2)
                const nearUpper = compareIsolatedCdfBoundary!algorithm(cast(Work) probability,
                    relativeCdfBoundary!Work(workspace[low].cumulative, total)) == 0;
            else
                enum nearUpper = false;
            if (!previousReaches && !nearUpper)
                return cast(F) workspace[low].value;
            return finishSortedCdfQuery!(F, algorithm)(workspace, low, probability, total);
        }
    }
}

// Express each positive weight as an integer times a power of two. Keep the
// sum in the finest unit encountered so far. Bounding that sum guarantees
// every partial sum is exact in real, in any partition order.
private struct ExactRelativeMass
{
    private enum digits = real.mant_dig < 64 ? real.mant_dig : 64;
    private enum ulong limit = ulong.max >> (64 - digits);
    private int exponent;
    private ulong total;

    bool add(W)(W weight)
    {
        import core.bitop: bsf;
        int power;
        static if (isIntegral!W)
            ulong units = cast(ulong) weight;
        else
        {
            import std.math: floor, frexp, ldexp;
            const fraction = frexp(cast(real) weight, power);
            const significand = ldexp(fraction, digits);
            static if (real.mant_dig > digits)
                if (floor(significand) != significand) return false;
            ulong units = cast(ulong) significand;
            power -= digits;
        }

        const zeros = bsf(units);
        units >>= zeros;
        power += zeros;
        if (total == 0)
            exponent = power;
        else if (power < exponent)
        {
            const shift = exponent - power;
            if (shift >= digits || total > (limit >> shift)) return false;
            total <<= shift;
            exponent = power;
        }
        else
        {
            const shift = power - exponent;
            if (shift >= digits || units > (limit >> shift)) return false;
            units <<= shift;
        }
        if (units > limit - total) return false;
        total += units;
        return true;
    }
}

// Validation does not allocate or modify either input. Zero-weight values are
// deliberately not inspected.
private struct WeightedQuantileInput
{
    size_t count;
    real maximum;
    int gridExponent;
}

package WeightedQuantileInput validateWeightedQuantileInput(WeightInterpretation interpretation, QuantileAlgo algorithm,
    bool checkOrder = false, bool checkPartitions = false, Values, Masses)(scope Values values, scope Masses masses)
{
    import mir.primitives: DeepElementType;
    import std.traits: Unqual;
    import std.math: isFinite;
    alias Weight = Unqual!(DeepElementType!Masses);
    assert(values.length == masses.length,
        "weightedQuantile: values and weights must have equal lengths");
    size_t count;
    static if (interpretation == WeightInterpretation.frequency) ulong frequencyTotal;
    static if (checkOrder)
    {
        alias Entry = WeightedQuantileEntry!(Unqual!(DeepElementType!Values), interpretation, algorithm, Weight);
        Entry previous;
    }
    static if (checkPartitions)
    {
        ExactRelativeMass mass;
        bool eligible = true;
        static if (isFloatingPoint!(DeepElementType!Values))
            bool positiveZero, negativeZero;
    }
    real maximum = 0;
    foreach (i; 0 .. masses.length)
    {
        const rawWeight = masses[i];
        const w = cast(real) rawWeight;
        assert(isFinite(w) && w >= 0,
            "weightedQuantile: weights must be finite and nonnegative");
        static if (interpretation == WeightInterpretation.frequency)
        {
            import std.traits: isIntegral;
            import std.math: floor;
            static if (isIntegral!Weight)
                assert(masses[i] <= weightedQuantileMaxFrequency,
                    "weightedQuantile: frequency is too large");
            else
                assert(w <= cast(real) weightedQuantileMaxFrequency && floor(w) == w,
                    "weightedQuantile: frequencies must be representable whole numbers");
            const frequency = cast(ulong) masses[i];
            assert(frequency <= weightedQuantileMaxFrequency - frequencyTotal,
                "weightedQuantile: total frequency is too large");
            frequencyTotal += frequency;
        }
        if (w == 0)
            continue;
        version (assert)
        {
            const value = values[i];
            assert(isFinite(cast(real) value), "weightedQuantile: positive-weight values must be finite");
            static if (checkOrder)
            {
                const current = Entry(value, cast(typeof(Entry.init.cumulative)) rawWeight);
                assert(!count || !weightedEntryLess(current, previous),
                    "weightedQuantileAssumeSorted requires ascending values and ascending weights within ties");
                previous = current;
            }
        }
        static if (checkPartitions)
        {
            if (eligible) eligible = mass.add(rawWeight);
            static if (isFloatingPoint!(DeepElementType!Values))
                if (eligible && values[i] == 0)
                {
                    import std.math: signbit;
                    if (signbit(values[i])) negativeZero = true;
                    else positiveZero = true;
                    eligible = !(positiveZero && negativeZero);
                }
        }
        ++count;
        if (w > maximum)
            maximum = w;
    }
    assert(count != 0, "weightedQuantile: at least one positive weight is required");
    static if (checkPartitions)
        return WeightedQuantileInput(count > 1 && !eligible ? 0 : count, maximum, mass.exponent);
    else
        return WeightedQuantileInput(count, maximum);
}

package enum UniformQuantileStorage { cumulative, equalMass, masses, expandedPrefixes }

// Metadata has no ownership or references to the input/workspace. Most
// algorithms need only an effective sample size (or no runtime metadata).
// The uniform fallback instead retains expansion totals for normalized masses.
private struct WeightedQuantileState(WeightInterpretation interpretation, QuantileAlgo algorithm)
{
    static if (weightedQuantileUsesEffectiveSize!(interpretation, algorithm))
        real effectiveSize = 1;
    else
        enum real effectiveSize = 1;
    static if (interpretation == WeightInterpretation.relative && isTrimmedHarrellDavis!algorithm)
        real squaredMass;
    else
        enum real squaredMass = 0;
    static if (interpretation == WeightInterpretation.relative &&
        isWeightedUniformQuantile!algorithm)
    {
        UniformQuantileStorage uniform;
        WeightedQuantileExpansion total, squares;
    }
}

// Types 4 through 9 share preparation for the Akinshin uniform window.
package alias AkinshinTableState = WeightedQuantileState!(WeightInterpretation.relative, QuantileAlgo.type7);

package alias HarrellDavisTableState(QuantileAlgo algorithm) =
    WeightedQuantileState!(WeightInterpretation.relative, algorithm);

// Compare values in their original type, then use raw weights to order ties.
package bool weightedEntryLess(Entry)(const ref Entry a, const ref Entry b)
{
    return weightedRowLess(a.value, a.cumulative, b.value, b.cumulative);
}

private bool weightedRowLess(V, W)(V a, W aw, V b, W bw)
{
    return a < b || (a == b && aw < bw);
}

private struct WeightedRowOrder
{
    bool ascending = true, descending = true;

    void observe(V, W)(V a, W aw, V b, W bw)
    {
        if (weightedRowLess(b, bw, a, aw))
            ascending = false;
        else if (weightedRowLess(a, aw, b, bw))
            descending = false;
        else static if (isFloatingPoint!V)
        {
            // A comparison sort can exchange opposite zeros with equal weights.
            import std.math : signbit;
            if (b == 0 && signbit(a) != signbit(b))
                ascending = descending = false;
        }
    }
}

private enum maxWeightedBatch = 16;

private struct WeightedBatchRequest(Target)
{
    Target target;
    size_t outputIndex;
}

// At most two ranks per probability. Insert in target order while retaining
// each request's original output slot.
private void insertWeightedRequest(Target)(scope WeightedBatchRequest!Target[] requests,
    ref size_t length, Target target, size_t outputIndex)
{
    size_t j = length++;
    while (j && target < requests[j - 1].target)
    {
        requests[j] = requests[j - 1];
        --j;
    }
    requests[j] = WeightedBatchRequest!Target(target, outputIndex);
}

package struct WeightedBatchResult(F)
{
    F[maxWeightedBatch] values;
}

private struct FrequencyRankValue(T)
{
    T value;
    static if (isIntegral!T)
        bool spansMultipleRows;
}

package auto partitionWeightedRows(bool orderTies = false, Workspace, Target)(scope Workspace rows,
    out size_t lower, out size_t upper, out Target leftMass, out Target equalMass)
{
    import mir.utility: swap;
    leftMass = equalMass = 0;
    const quarter = rows.length / 4;
    alias Entry = typeof(rows[0]);
    static bool less(const ref Entry a, const ref Entry b)
    {
        static if (orderTies) return weightedEntryLess(a, b);
        else return a.value < b.value;
    }
    const a = rows[quarter];
    const b = rows[rows.length / 2];
    const c = rows[rows.length - 1 - quarter];
    const pivot = less(a, b) ? (less(b, c) ? b : (less(a, c) ? c : a))
                             : (less(a, c) ? a : (less(b, c) ? c : b));

    size_t i;
    upper = rows.length;

    while (i < upper)
    {
        if (less(rows[i], pivot))
        {
            leftMass += rows[i].cumulative;
            swap(rows[i++], rows[lower++]);
        }
        else if (less(pivot, rows[i]))
            swap(rows[i], rows[--upper]);
        else
            equalMass += rows[i++].cumulative;
    }

    return pivot.value;
}

// Partition only ranges with outstanding requests. Each recursive call handles
// fewer requests, so stack depth is bounded by the number of requested targets.
private bool selectWeightedBatch(Work = real, Workspace, Target, F, size_t N, Higher...)(scope Workspace rows,
    scope WeightedBatchRequest!Target[] requests, Target base, Target total,
    ref F[N] result, ref size_t budget, Higher higher)
{
    while (requests.length)
    {
        if (rows.length > budget)
            return false;
        budget -= rows.length;

        size_t lower, upper;
        Target leftMass, equalMass;
        const pivot = partitionWeightedRows(rows, lower, upper, leftMass, equalMass);

        const before = base + leftMass;
        const through = before + equalMass;
        static if (is(Target == ulong))
        {
            // The one-based ranks in the pivot group are (before, through].
            alias lowerCut = before;
            alias upperCut = through;
        }
        else
        {
            // The eligibility bound makes both integer operands exact in Work.
            const lowerCut = cast(Work) before / cast(Work) total;
            const upperCut = cast(Work) through / cast(Work) total;
        }
        size_t first, next;
        if (lower)
            while (first < requests.length && requests[first].target <= lowerCut)
                ++first;
        next = first;
        while (next < requests.length &&
               (upper == rows.length || requests[next].target <= upperCut))
        {
            static if (Higher.length)
                if (through < total && compareIsolatedCdfBoundary!(QuantileAlgo.type2)(
                    cast(Work) requests[next].target, upperCut) == 0)
                {
                    // At the end of a group, average with its next distinct
                    // value. A left turn saved the successor if it lies outside
                    // the current range.
                    auto following = higher[0];
                    if (upper < rows.length)
                    {
                        const width = rows.length - upper;
                        if (width > budget)
                            return false;
                        budget -= width;
                        following = rows[upper].value;
                        foreach (j; upper + 1 .. rows.length)
                            if (rows[j].value < following)
                                following = rows[j].value;
                    }
                    const average = midpoint!F(pivot, following);
                    do
                        result[requests[next++].outputIndex] = average;
                    while (next < requests.length && compareIsolatedCdfBoundary!(QuantileAlgo.type2)(
                        cast(Work) requests[next].target, upperCut) == 0);
                    continue;
                }
            static if (is(F == FrequencyRankValue!T, T))
            {
                static if (isIntegral!(typeof(pivot)))
                    result[requests[next++].outputIndex] = F(pivot, upper - lower > 1);
                else
                    result[requests[next++].outputIndex] = F(pivot);
            }
            else
                result[requests[next++].outputIndex] = cast(F) pivot;
        }

        if (first == requests.length)
        {
            static if (Higher.length) higher[0] = pivot;
            rows = rows[0 .. lower];
            continue;
        }
        Higher leftBound;
        static if (Higher.length) leftBound[0] = pivot;
        if (first && !selectWeightedBatch!Work(rows[0 .. lower], requests[0 .. first],
                base, total, result, budget, leftBound))
            return false;
        requests = requests[next .. $];
        rows = rows[upper .. $];
        base = through;
    }
    return true;
}

package bool tryWeightedBatch(WeightInterpretation interpretation, QuantileAlgo algorithm, Workspace, Levels, F)(
    scope Workspace workspace,
    real maximum, scope Levels probabilities, ref WeightedBatchResult!F batch)
{
    static if (isFloatingPoint!Levels)
    {
        // Read the scalar here, after traversal of potentially lazy inputs.
        Levels[1] single = [probabilities];
        scope auto levels = single[];
    }
    else
        alias levels = probabilities;
    // Larger batches need enough positive rows to amortize rank selection.
    if (!levels.length || levels.length > maxWeightedBatch ||
        (levels.length > 8 && workspace.length < 1024))
        return false;
    if (levels.length == 1 && !(levels[0] > 0 && levels[0] < 1))
        return false;
    static if (interpretation == WeightInterpretation.frequency)
    {
        if (workspace.length < (levels.length == 1 ? 32 : 64))
            return false;
        ulong total = 0;
    }
    else
    {
        // Every partial sum must be exactly representable in real.
        enum exactLimit = 1UL << (real.mant_dig < 63 ? real.mant_dig : 63);
        if (maximum > exactLimit / workspace.length)
            return false;
        real total = 0;
    }
    foreach (i; 0 .. workspace.length)
    {
        static if (isFloatingPoint!(typeof(workspace[i].value)))
        {
            import std.math: signbit;
            if (workspace[i].value == 0 && signbit(workspace[i].value))
                return false;
        }
        total += workspace[i].cumulative;
    }
    static if (interpretation == WeightInterpretation.relative)
    {
        import std.traits: CommonType, Unqual;
        alias Work = CommonType!(Unqual!(typeof(levels[0])), double);
        // Positive integer weights space distinct boundaries at least 1/total
        // apart. Use sorted comparison when rounding could merge neighbors.
        if (total > 2 / Work.epsilon) return false;
    }
    // A failed selection has only permuted complete rows. The ordinary sort
    // and prefix pass can finish in the same workspace.
    size_t budget = workspace.length > size_t.max / 8 ? size_t.max : 8 * workspace.length;
    enum singleRank = interpretation == WeightInterpretation.frequency && selectsObservation!algorithm;
    static if (interpretation == WeightInterpretation.frequency && !singleRank)
    {
        WeightedBatchRequest!ulong[2 * maxWeightedBatch] storage;
        real[maxWeightedBatch] fractions;
    }
    else
        WeightedBatchRequest!(typeof(total))[maxWeightedBatch] storage;

    size_t length;
    foreach (i; 0 .. levels.length)
    {
        const probability = levels[i];
        assert(probability >= 0 && probability <= 1,
            "weightedQuantile: probability must be in [0, 1]");
        static if (interpretation == WeightInterpretation.frequency)
        {
            const rank = probability == 0 ? FrequencyQuantileRank(0, 0) :
                probability == 1 ? FrequencyQuantileRank(total - 1, 0) :
                frequencyQuantileRank!algorithm(total, probability);
            static if (singleRank)
                insertWeightedRequest(storage[], length, rank.index + 1, i);
            else
            {
                fractions[i] = rank.fraction;
                insertWeightedRequest(storage[], length, rank.index + 1, 2 * i);
                if (rank.fraction != 0)
                    insertWeightedRequest(storage[], length, rank.index + 2, 2 * i + 1);
            }
        }
        else
            insertWeightedRequest(storage[], length, cast(real)probability, i);
    }
    auto requests = storage[0 .. length];
    static if (singleRank)
        return selectWeightedBatch(workspace, requests, 0UL, total, batch.values, budget);
    else static if (interpretation == WeightInterpretation.frequency)
    {
        // Retain observation precision until interpolation, including when
        // the requested result type is narrower than the observations.
        FrequencyRankValue!(typeof(workspace[0].value))[2 * maxWeightedBatch] values;
        if (!selectWeightedBatch(workspace, requests, 0UL, total, values, budget))
            return false;
        foreach (i; 0 .. levels.length)
        {
            const left = values[2 * i].value;
            batch.values[i] = cast(F) left;
            if (fractions[i] == 0)
                continue;
            const right = values[2 * i + 1].value;
            static if (isQuantileParts!F)
                batch.values[i] = F(left, right, fractions[i]);
            else static if (algorithm == QuantileAlgo.type2)
                batch.values[i] = midpoint!F(left, right);
            else if (left != right)
                batch.values[i] = interpolateQuantile!F(left, right, fractions[i]);
            else static if (isIntegral!(typeof(left)))
            {
                // Sorted lookup casts within a row and interpolates across
                // rows. A partition groups ties and loses that distinction.
                // If rounding makes it observable, let sorted lookup decide.
                if (values[2 * i].spansMultipleRows &&
                    interpolateQuantile!F(left, right, fractions[i]) !is batch.values[i])
                    return false;
            }
        }
        return true;
    }
    else static if (algorithm == QuantileAlgo.type2)
        // At the root, the highest value has cumulative probability one and
        // never needs a successor. Left partitions supply their actual bound.
        return selectWeightedBatch!Work(workspace, requests, 0.0L, total, batch.values, budget,
            typeof(workspace[0].value).init);
    else
        return selectWeightedBatch!Work(workspace, requests, 0.0L, total, batch.values, budget);
}

// Check selection directly so sorted fallback cannot hide a missed cutoff.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    enum count = 1024;
    double[17] levels;
    foreach (i, ref p; levels)
        p = (2 * ((5 * i) % 16) + 1) / 32.0;

    static foreach (meaning; [W.frequency, W.relative])
    {{
        enum algorithm = meaning == W.frequency ? A.type7 : A.type1;
        alias Entry = WeightedQuantileEntry!(int, meaning, algorithm);
        Entry[count] rows;
        WeightedBatchResult!double batch;
        foreach (k; [8, 9, 16, 17])
        foreach (n; [count - 1, count])
        {
            foreach (i, ref row; rows)
                row = Entry(cast(int)(379 * i % count), 1);
            const selected = tryWeightedBatch!(meaning, algorithm)(
                rows[0 .. n].sliced, 1, levels[0 .. k], batch);
            assert(selected == (k == 8 || (n == count && k <= 16)));
            // Unit weights on 0..1023. Each type 7 request needs two
            // ranks, filling all 32 slots for the largest eligible batch.
            if (selected && n == count)
                foreach (i, p; levels[0 .. k])
                {
                    static if (meaning == W.frequency)
                        assert(batch.values[i] == (count - 1) * p);
                    else
                        assert(batch.values[i] == count * p - 1);
                }
        }
    }}
}

// Copy positive rows and detect their order in the same pass.
private WeightedRowOrder copyWeightedRows(Workspace, Values, Masses)(
    scope Workspace workspace, scope Values values, scope Masses masses)
{
    import mir.primitives: DeepElementType;
    alias Entry = DeepElementType!Workspace;
    WeightedRowOrder order;

    size_t j;
    foreach (i; 0 .. masses.length)
        if (masses[i] > 0)
        {
            workspace[j] = Entry(values[i], cast(typeof(Entry.init.cumulative)) masses[i]);
            if (j && (order.ascending || order.descending))
                order.observe(workspace[j - 1].value, workspace[j - 1].cumulative,
                    workspace[j].value, workspace[j].cumulative);
            ++j;
        }

    return order;
}

private void orderWeightedRows(Workspace)(scope Workspace workspace, WeightedRowOrder order)
{
    if (!order.ascending)
    {
        if (order.descending)
        {
            import mir.utility : swap;
            foreach (i; 0 .. workspace.length / 2)
                swap(workspace[i], workspace[workspace.length - 1 - i]);
        }
        else
        {
            import mir.ndslice.sorting: sort;
            import mir.primitives: DeepElementType;
            sort!(weightedEntryLess!(DeepElementType!Workspace))(workspace);
        }
    }
}

package auto prepareWeightedQuantileWorkspace(WeightInterpretation interpretation,
    QuantileAlgo algorithm, RelativeQuantileMethod method = RelativeQuantileMethod.automatic,
    Workspace, Values, Masses)(scope Workspace workspace, scope Values values, scope Masses masses, real maximum)
{
    const order = copyWeightedRows(workspace, values, masses);
    orderWeightedRows(workspace, order);
    return accumulateWeightedQuantileWorkspace!(interpretation, algorithm, method)(workspace, maximum);
}

// Entries are in ascending observation order, then ascending raw weight order.
private auto accumulateWeightedQuantileWorkspace(
    WeightInterpretation interpretation, QuantileAlgo algorithm, RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Workspace)(scope Workspace workspace, real maximum)
{
    import mir.ndslice.topology : map;
    scope auto cumulative = workspace.map!"a.cumulative";
    static if (needsSecondWeightField!(interpretation, algorithm))
        return accumulateWeightedQuantileMasses!(interpretation, algorithm, method)(cumulative, maximum, workspace.map!"a.upper");
    else
        return accumulateWeightedQuantileMasses!(interpretation, algorithm, method)(cumulative, maximum);
}

// A clamped window has width Q/W in mass units, where Q is the sum of
// squared masses and W is their total. Check both ends against the already
// ordered suffixes while the original row masses are still available.
private bool clampNearMassBoundary(Upper)(scope Upper suffix, real total, real squares)
{
    import std.math : fabs, sqrt;
    const width = squares / total;
    // As with tiny individual weights, use two-term arithmetic when an
    // overlap can lose half the working precision through subtraction.
    // This cutoff never discards a contribution.
    enum threshold = sqrt(real.epsilon);
    const tolerance = threshold * total;
    foreach (target; [width, total - width])
    {
        // suffix[0] is the whole sample. Only interior boundaries can
        // introduce a contribution from an adjacent observation.
        size_t lo = 1, hi = suffix.length;
        while (lo < hi)
        {
            const mid = lo + (hi - lo) / 2;
            if (suffix[mid] > target) lo = mid + 1;
            else hi = mid;
        }
        if ((lo < suffix.length && fabs(suffix[lo] - target) <= tolerance) ||
            (lo > 1 && fabs(suffix[lo - 1] - target) <= tolerance))
            return true;
    }
    return false;
}

package bool needsRawFractionalMasses(real minimum, real maximum, size_t count) @safe pure nothrow @nogc
{
    return minimum / maximum <= real.epsilon * count;
}

package struct FractionalRankState
{
    bool equalMass;
    // The exact scan uses integer units for integral masses and units of
    // 2^(minimumExponent - real.mant_dig) for floating-point masses.
    bool rawMasses;
    int minimumExponent;
    int scale;
    WeightedQuantileExpansion total;
    real guard;
}

private WeightedQuantileExpansion fractionalMassExpansion(M)(M mass, int scale)
{
    static if (isIntegral!M)
    {
        // Both 32-bit pieces are exactly representable on binary64 targets.
        const bits = cast(ulong) mass;
        return WeightedQuantileExpansion.normalized(cast(real)(bits >> 32) * 0x1p32L, cast(uint)bits);
    }
    else
    {
        import std.math : ldexp;
        return WeightedQuantileExpansion(ldexp(mass, scale));
    }
}

private FractionalRankState indexRawFractionalMasses(Cumulative, Upper)(
    scope Cumulative cumulativeWeights, scope Upper upperWeights, int minimumExponent, int scale)
{
    // Each pair of spare fields holds both words of its ending prefix.
    WeightedQuantileExpansion sum;
    foreach (i; 0 .. cumulativeWeights.length)
    {
        sum = sum + fractionalMassExpansion(cumulativeWeights[i], scale);
        if (i & 1)
        {
            upperWeights[i - 1] = sum.hi;
            upperWeights[i] = sum.lo;
        }
    }
    // See the error budget in design/quantile-selection.md.
    const guard = 65536.0L * (cast(real)cumulativeWeights.length + 1) *
        (real.epsilon * real.epsilon * sum.hi + real.min_normal);
    return FractionalRankState(false, true, minimumExponent, scale, sum, guard);
}

package auto accumulateWeightedQuantileMasses(WeightInterpretation interpretation, QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Cumulative, Upper = typeof(null))(scope Cumulative cumulativeWeights, real maximum, scope Upper upperWeights = Upper.init)
{
    static if (needsIntegralType3Mass!(interpretation, algorithm, typeof(cumulativeWeights[0])))
    {
        const first = cumulativeWeights[0];
        foreach (i; 1 .. cumulativeWeights.length)
            if (cumulativeWeights[i] != first)
                return indexRawFractionalMasses(cumulativeWeights, upperWeights, 0, 0);
        return FractionalRankState(true);
    }
    else static if (interpretation == WeightInterpretation.relative && (algorithm == QuantileAlgo.type3 ||
        (method == RelativeQuantileMethod.fractionalRank && isWeightedUniformQuantile!algorithm)))
    {
        import std.math : frexp, ldexp;
        int exponent;
        frexp(maximum, exponent);
        real minimum = maximum;
        foreach (i; 0 .. cumulativeWeights.length)
            if (cumulativeWeights[i] < minimum) minimum = cumulativeWeights[i];
        if (minimum == maximum) return FractionalRankState(true);
        // When a row is below an ulp of the possible total, keep its raw
        // mass. A lost prefix increment can move an estimate by a whole rank.
        // Type 3 needs the original masses to distinguish an exact tie.
        if (algorithm == QuantileAlgo.type3 || needsRawFractionalMasses(minimum, maximum, cumulativeWeights.length))
        {
            int minimumExponent;
            frexp(minimum, minimumExponent);
            return indexRawFractionalMasses(cumulativeWeights, upperWeights, minimumExponent, 1 - exponent);
        }
        WeightedQuantileExpansion prefix;
        foreach (i; 0 .. cumulativeWeights.length)
        {
            const mass = cumulativeWeights[i];
            prefix = prefix + WeightedQuantileExpansion(ldexp(mass, 1 - exponent));
            cumulativeWeights[i] = prefix.hi;
            upperWeights[i] = prefix.lo;
        }
        return FractionalRankState.init;
    }
    else
        return accumulateCumulativeQuantileMasses!(interpretation, algorithm)(cumulativeWeights, maximum, upperWeights);
}

private real massDivisor(real maximum) @safe pure nothrow @nogc
{
    import std.math: frexp;
    int exponent;
    // Recover the power of two exactly even for a subnormal maximum.
    // The largest scaled weight is in [1, 2).
    return maximum / (2 * frexp(maximum, exponent));
}

private enum narrowCdf(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    real.mant_dig == double.mant_dig && interpretation == WeightInterpretation.relative &&
    isWeightedInverseCDF!algorithm;

// Express both stored expansions in units of the smallest subnormal. Each
// scaled weight is below two, so a size_t row count bounds the total.
static if (real.mant_dig == double.mant_dig)
private real exactCdfBoundary(WeightedQuantileExpansion mass, WeightedQuantileExpansion total)
    @safe pure nothrow @nogc
{
    import mir.bignum.integer : BigInt;
    import std.math : fabs, frexp, ldexp;
    enum bits = real.mant_dig - real.min_exp + size_t.sizeof * 8 + 3;
    alias Mass = BigInt!((bits + 63) / 64);

    static Mass units(real value)
    {
        if (value == 0) return Mass.init;
        int exponent;
        const fraction = frexp(fabs(value), exponent);
        auto significand = cast(ulong)ldexp(fraction, real.mant_dig);
        // A subnormal significand has trailing zeros after frexp.
        if (exponent < real.min_exp)
            significand >>= real.min_exp - exponent;
        Mass result = Mass(significand);
        if (exponent > real.min_exp)
            result <<= exponent - real.min_exp;
        return result;
    }

    static Mass combined(WeightedQuantileExpansion value)
    {
        auto result = units(value.hi);
        auto low = units(value.lo);
        if (value.lo < 0) result -= low;
        else result += low;
        return result;
    }

    const part = combined(mass), width = combined(total);
    if (!part.length) return 0;
    if (part >= width) return 1;
    return roundedMassFraction(part, width);
}

// When real has no extra precision, rounding a prefix or the total before
// division can turn a strict inequality into a half-mass tie. Keep exact
// scaled prefixes in place until the first addition that loses a bit.
// Only a single-use workspace may replace irrelevant boundaries by 0 or 1.
// Tables and batches omit the query and retain every boundary.
private void accumulateRelativeCdf(Cumulative, P = typeof(null))(
    scope Cumulative masses, real divisor, P query = P.init)
{
    alias E = WeightedQuantileExpansion;
    enum singleQuery = !is(P == typeof(null));
    E prefix;
    size_t first;
    for (; first < masses.length; ++first)
    {
        const next = E.normalized(prefix.hi, masses[first] / divisor);
        if (next.lo != 0) break;
        prefix = next;
        masses[first] = prefix.hi;
    }
    if (first == masses.length) return;

    static void add(ref E sum, real weight)
    {
        const next = E.normalized(sum.hi, weight);
        sum.hi = next.hi;
        sum.lo += next.lo;
    }

    // Entries from first onward still hold raw weights. Compute the total
    // before replacing them with normalized boundaries.
    auto total = prefix;
    foreach (i; first .. masses.length)
        add(total, masses[i] / divisor);
    total = E.normalized(total.hi, total.lo);

    static real boundary(E mass, E total)
    {
        import std.math : sqrt;
        const q = mass.hi / total.hi;
        if (mass.lo == 0 && total.lo == 0) return q;
        // Leave room for products and residuals two significands below q.
        enum tiny = real.min_normal / (real.epsilon * real.epsilon);
        if (q < tiny) return exactCdfBoundary(mass, total);
        const remainder = mass - total * E(q);
        const corrected = E.normalized(q, remainder.hi / total.hi);
        // The correction has a rounding error of order epsilon squared
        // relative to q. Widen the trailing term by sqrt(epsilon) to
        // cover that error near a midpoint. This only selects the exact
        // fallback and never changes the type 2 averaging tolerance.
        enum guardFactor = 1 + sqrt(real.epsilon);
        if (corrected.hi + corrected.lo * guardFactor != corrected.hi)
            return exactCdfBoundary(mass, total);
        return corrected.hi;
    }

    size_t start;
    static if (singleQuery)
    {
        // A block can be skipped only if its last corrected boundary is
        // strictly below the query. Keep the prefix at the start of the
        // first possible block so its rows can be evaluated individually.
        enum stride = 16;
        while (masses.length - start > stride)
        {
            const end = start + stride;
            auto probe = prefix;
            foreach (i; start .. end)
                if (i >= first)
                    add(probe, masses[i] / divisor);
            const mass = end <= first ? E(masses[end - 1]) : E.normalized(probe.hi, probe.lo);
            if (boundary(mass, total) >= query) break;
            foreach (i; start .. end) masses[i] = 0;
            prefix = probe;
            start = end;
        }
    }
    foreach (i; start .. masses.length - 1)
    {
        if (i >= first)
            add(prefix, masses[i] / divisor);
        const mass = i < first ? E(masses[i]) : E.normalized(prefix.hi, prefix.lo);
        const cdf = boundary(mass, total);
        masses[i] = cdf;
        // Keep all neighbors within the type 2 averaging tolerance,
        // including any that round to the same boundary.
        static if (singleQuery)
        {
            if (compareIsolatedCdfBoundary!(QuantileAlgo.type2)(cast(real)query, cdf) < 0)
            {
                foreach (j; i + 1 .. masses.length) masses[j] = 1;
                return;
            }
        }
    }

    masses[masses.length - 1] = 1;
}

private auto accumulateCumulativeQuantileMasses(WeightInterpretation interpretation, QuantileAlgo algorithm,
    Cumulative, Upper = typeof(null))(scope Cumulative cumulativeWeights, real maximum, scope Upper upperWeights = Upper.init)
{
    enum uniform = isWeightedUniformQuantile!algorithm;
    WeightedQuantileState!(interpretation, algorithm) state;
    static if (interpretation == WeightInterpretation.relative)
    {
        static if (isWeightedInverseCDF!algorithm || isTrimmedHarrellDavis!algorithm)
            const divisor = massDivisor(maximum);
        else
            const divisor = maximum;
        struct ScaleMass
        {
            real divisor;
            this(real divisor) @safe pure nothrow @nogc { this.divisor = divisor; }
            real opCall(real mass) const @safe pure nothrow @nogc
            {
                return mass / divisor;
            }
        }
        auto scaleMass = ScaleMass(divisor);
    }
    static if (weightedQuantileUsesEffectiveSize!(interpretation, algorithm))
    {
        static if (uniform) bool equalMass = true;
        Summator!(real, Summation.kahan) suffix, squares;
        foreach_reverse (i; 0 .. cumulativeWeights.length)
        {
            const mass = scaleMass(cumulativeWeights[i]);
            static if (uniform)
            {
                import std.math: sqrt;
                equalMass &= cumulativeWeights[i] == maximum;
                // Inspect ratios already computed by preparation. Raw masses
                // remain intact until the prefix pass, so fallback needs no
                // additional allocation or scan of the original inputs.
                enum threshold = sqrt(real.epsilon);
                if (mass < threshold)
                    return prepareCompensatedWeightedUniform!(interpretation, algorithm)(cumulativeWeights, maximum);
            }
            suffix.put(mass);
            squares.put(mass * mass);
            upperWeights[i] = suffix.sum;
        }
        static if (uniform)
        {
            if (equalMass)
            {
                state.uniform = UniformQuantileStorage.equalMass;
                return state;
            }
            // Type 7 approaches these limiting windows near the endpoints.
            if (clampNearMassBoundary(upperWeights, suffix.sum, squares.sum))
                return prepareCompensatedWeightedUniform!(interpretation, algorithm)(
                    cumulativeWeights, maximum, upperWeights);
        }
    }
    import mir.ndslice.topology: vmap;
    import mir.stat.descriptive.univariate.sums: cumulativeSumInto;
    // Borrow the existing mass field; normalization is evaluated lazily before
    // each prefix overwrites that same element. No temporary array is needed.
    static if (interpretation == WeightInterpretation.frequency)
    {
        cumulativeSumInto!(ulong, Summation.naive)(cumulativeWeights, cumulativeWeights);
    }
    else static if (narrowCdf!(interpretation, algorithm))
        accumulateRelativeCdf(cumulativeWeights, divisor);
    else
    {
        Summator!(real, Summation.kahan) cumulative;
        scope auto normalized = cumulativeWeights.vmap(scaleMass);
        cumulativeSumInto(normalized, cumulativeWeights, cumulative);
    }
    static if (weightedQuantileUsesEffectiveSize!(interpretation, algorithm))
    {
        static if (isTrimmedHarrellDavis!algorithm)
            state.squaredMass = squares.sum;
        state.effectiveSize = cumulative.sum * cumulative.sum / squares.sum;
        if (state.effectiveSize < 1) state.effectiveSize = 1;
        if (state.effectiveSize > cumulativeWeights.length) state.effectiveSize = cumulativeWeights.length;
        // Separate accumulation directions may round differently at the edges.
        foreach (i; 0 .. cumulativeWeights.length)
            if (upperWeights[i] > cumulative.sum)
                upperWeights[i] = cumulative.sum;
    }

    return state;
}

// Extreme weight ratios can place an entire positive row between indistinguishable
// prefixes. Positive binary floats are integer multiples of a common power of
// two. In that unit, p * total and each cumulative boundary can be compared
// exactly. The stack bound covers the mass exponent range, a size_t row count,
// the denominator of a subnormal probability, and the type 9 rank offset.
private F rawFractionalRankQuantileAt(F, QuantileAlgo algorithm, Workspace, P)(
    scope Workspace workspace, P probability, int minimumExponent)
{
    import mir.bignum.integer : BigInt;
    import std.math : floor, frexp, ldexp;
    assert(probability >= 0 && probability <= 1, "weightedQuantile: invalid probability");
    const last = workspace.length - 1;
    if (probability == 0) return cast(F)workspace[0].value;
    if (probability == 1) return cast(F)workspace[last].value;

    enum bits = real.max_exp - 2 * real.min_exp + 4 * real.mant_dig + size_t.sizeof * 8 + 4;
    alias Mass = BigInt!((bits + 63) / 64);
    // Extract the exact significand in chunks, including on binary128 targets.
    static auto significand(real value, out int exponent)
    {
        real fraction = frexp(value, exponent);
        BigInt!((real.mant_dig + 63) / 64) result;
        for (int remaining = real.mant_dig; remaining > 0; remaining -= 32)
        {
            const count = remaining < 32 ? remaining : 32;
            fraction = ldexp(fraction, count);
            // Round in real precision before conversion. A fraction just below
            // 2^32 can otherwise narrow to 2^32 and lose the entire chunk.
            const digit = cast(uint) floor(fraction);
            result <<= count;
            auto chunk = typeof(result)(digit);
            result += chunk;
            fraction -= digit;
        }
        return result;
    }
    Mass units(size_t row)
    {
        static if (isIntegral!(typeof(workspace[row].cumulative)))
            return Mass(cast(ulong) workspace[row].cumulative);
        else
        {
            int exponent;
            Mass result;
            result = significand(workspace[row].cumulative, exponent);
            result <<= exponent - minimumExponent;
            return result;
        }
    }

    int probabilityExponent;
    const numerator = significand(probability, probabilityExponent);
    const shift = real.mant_dig - probabilityExponent;
    Mass remaining;
    foreach (i; 0 .. workspace.length)
    {
        auto term = units(i);
        remaining += term;
    }
    remaining *= numerator;
    size_t row;
    auto mass = units(row);
    auto width = mass;
    width <<= shift;
    while (remaining > width)
    {
        remaining -= width;
        mass = units(++row);
        width = mass;
        width <<= shift;
    }

    static if (algorithm == QuantileAlgo.type3)
    {
        remaining <<= 1;
        // row and row+1 are the adjacent one-based ranks. Clamp rank zero.
        if (row && (remaining < width || (remaining == width && !(row & 1)))) --row;
        return cast(F)workspace[row].value;
    }
    else
        return interpolateRawFractionalRank!(F, algorithm)(workspace, row, remaining, width, mass, numerator);
}

private F interpolateRawFractionalRank(F, QuantileAlgo algorithm, Workspace, Mass, Numerator)(
    scope Workspace workspace, size_t row, ref Mass remaining, ref Mass width,
    ref Mass mass, const ref Numerator numerator)
{
    const last = workspace.length - 1;
    // Express the ordinary offset as (base + slope*p) / denominator.
    enum denominator = uniformRankDenominator!algorithm;
    enum base = uniformRankEnd!algorithm(0, 1, 0, false);
    enum slope = uniformRankEnd!algorithm(0, 1, 1, false) - base;
    remaining *= uint(denominator);
    static if (base)
    {
        auto offset = width;
        offset *= uint(base);
        remaining += offset;
    }
    static if (slope)
    {
        mass *= numerator;
        static if (slope > 1) mass *= uint(slope);
        static if (slope < 0) remaining -= mass;
        else remaining += mass;
    }
    width *= uint(denominator);
    if (remaining >= width)
        remaining -= width;
    else if (row == 0)
        return cast(F)workspace[0].value;
    else
        --row;
    if (row == last || !remaining.length) return cast(F)workspace[row].value;
    auto complement = width;
    complement -= remaining;
    if (!complement.length) return cast(F)workspace[row + 1].value;

    if (remaining <= complement)
        return interpolateQuantile!F(workspace[row].value, workspace[row + 1].value,
            roundedMassFraction(remaining, width));
    return interpolateQuantile!F(workspace[row + 1].value, workspace[row].value,
        roundedMassFraction(complement, width));
}

// Extract only the representable quotient bits for 0 < part < width.
// The exact remainder decides rounding even next to a subnormal tie.
private real roundedMassFraction(Mass)(const ref Mass part, const ref Mass width)
{
    import std.algorithm.comparison : min;
    import std.math : ldexp;
    enum smallestExponent = real.min_exp - real.mant_dig;
    Mass remainder = part;
    int exponent = cast(int)part.bitLength - cast(int)width.bitLength;
    remainder <<= -exponent;
    if (remainder < width)
    {
        remainder <<= 1;
        --exponent;
    }
    if (exponent < smallestExponent)
    {
        if (exponent == smallestExponent - 1 && remainder > width)
            return ldexp(1.0L, smallestExponent);
        return 0;
    }
    remainder -= width;
    const digits = min(real.mant_dig - 1, exponent - smallestExponent);
    real significand = 1;
    bool odd = true;
    foreach (i; 0 .. digits)
    {
        remainder <<= 1;
        odd = remainder >= width;
        if (odd) remainder -= width;
        significand = significand * 2 + odd;
    }
    remainder <<= 1;
    if (remainder > width || (remainder == width && odd)) ++significand;
    return ldexp(significand, exponent - digits);
}

// Locate p in the cumulative masses, retaining both terms at each boundary.
private F fractionalRankQuantileAt(F, QuantileAlgo algorithm, bool guarded = false, Workspace, P)(
    scope Workspace workspace, P probability, const ref FractionalRankState state)
{
    import std.math : fabs;
    assert(probability >= 0 && probability <= 1, "weightedQuantile: invalid probability");
    const last = workspace.length - 1;
    if (!last || probability == 0) return cast(F)workspace[0].value;
    if (probability == 1) return cast(F)workspace[last].value;
    alias E = WeightedQuantileExpansion;
    E prefix(size_t i)
    {
        E result;
        static if (guarded)
        {
            const end = (i + 1) & ~size_t(1);
            if (end)
            {
                result.hi = workspace[end - 2].upper;
                result.lo = workspace[end - 1].upper;
            }
            if (!(i & 1)) result = result + fractionalMassExpansion(workspace[i].cumulative, state.scale);
        }
        else
        {
            result.hi = workspace[i].cumulative;
            result.lo = workspace[i].upper;
        }
        return result;
    }
    const p = E(probability);
    static if (guarded) const target = state.total * p;
    else const target = prefix(last) * p;
    size_t low, high = last;
    while (low < high)
    {
        const mid = low + (high - low) / 2;
        static if (algorithm == QuantileAlgo.type3)
        {
            // The transition after this row is halfway between its cumulative
            // mass and the next one. Compare in mass units without dividing.
            static assert(guarded);
            const distance = (target - prefix(mid)) - (prefix(mid + 1) - target);
            if (fabs(distance.value) <= state.guard)
                return rawFractionalRankQuantileAt!(F, algorithm)(workspace, probability, state.minimumExponent);
            if (distance > E(0)) low = mid + 1;
            else high = mid;
        }
        else
        {
            if (prefix(mid) < target) low = mid + 1;
            else high = mid;
        }
    }
    static if (algorithm == QuantileAlgo.type3)
        return cast(F)workspace[low].value;
    else
    {
        const before = low ? prefix(low - 1) : E(0);
        const displacement = target - before;
        const through = prefix(low);
        static if (guarded)
            if (displacement.value <= state.guard || (through - target).value <= state.guard)
                return rawFractionalRankQuantileAt!(F, algorithm)(workspace, probability, state.minimumExponent);
        return interpolateIndexedFractionalRank!(F, algorithm, guarded)(workspace, probability,
            state, low, displacement, through - before);
    }
}

// The partition certificate makes before, mass and total exact. Only the
// selected row and its immediate neighbors can contribute to a fractional rank.
package F partitionedFractionalRankAt(F, QuantileAlgo algorithm, Workspace, P)(
    scope Workspace workspace, P probability, size_t row, real before, real mass,
    real total, bool rawMasses, WeightedQuantileExpansion target)
{
    alias E = WeightedQuantileExpansion;
    static if (algorithm == QuantileAlgo.type3)
    {
        // The lower one-based rank is row. Select it on an even tie.
        const half = E(before) + E(mass / 2);
        const side = target.opCmp(half);
        if (row && (side < 0 || (!side && !(row & 1)))) --row;
        return cast(F)workspace[row].value;
    }
    else
    {
        if (rawMasses)
        {
            import std.math : frexp;
            // Collapse each exterior range onto its adjacent observation.
            // The exact evaluator needs its total mass but only that value.
            typeof(workspace[0])[3] local;
            size_t n;
            if (row)
            {
                local[n] = workspace[row - 1];
                local[n++].cumulative = before;
            }
            local[n] = workspace[row];
            local[n++].cumulative = mass;
            if (row + 1 < workspace.length)
            {
                local[n] = workspace[row + 1];
                local[n++].cumulative = total - (before + mass);
            }
            int exponent;
            frexp(total, exponent);
            // Every positive mass lies on the grid certified for this total.
            return rawFractionalRankQuantileAt!(F, algorithm)(local[0 .. n], probability,
                exponent - real.mant_dig);
        }
        FractionalRankState state;
        return interpolateIndexedFractionalRank!(F, algorithm, false)(workspace, probability,
            state, row, target - E(before), E(mass));
    }
}

private F interpolateIndexedFractionalRank(F, QuantileAlgo algorithm, bool guarded, Workspace, P)(
    scope Workspace workspace, P probability, const ref FractionalRankState state,
    size_t low, WeightedQuantileExpansion displacement, WeightedQuantileExpansion mass)
{
    import std.math : fabs;
    alias E = WeightedQuantileExpansion;
    const p = E(probability);
    const last = workspace.length - 1;
    if (mass <= E(0)) return cast(F)workspace[low].value;
    // h = low + (target - before) / mass + m. Form the local
    // numerator without rounding away the fraction against a large row index.
    const denominator = E(uniformRankDenominator!algorithm);
    const width = mass * denominator;
    auto right = displacement * denominator + uniformRankEnd!algorithm(E(0), mass, p, false);
    static if (guarded)
        if (fabs((right - width).value) <= state.guard)
            return rawFractionalRankQuantileAt!(F, algorithm)(workspace, probability, state.minimumExponent);
    size_t lower;
    if (right >= width)
    {
        lower = low;
        right = right - width;
    }
    else
    {
        if (!low) return cast(F)workspace[0].value;
        lower = low - 1;
    }
    if (lower == last) return cast(F)workspace[lower].value;
    static if (guarded)
        if (right.value <= state.guard)
            return rawFractionalRankQuantileAt!(F, algorithm)(workspace, probability, state.minimumExponent);
    if (right <= E(0)) return cast(F)workspace[lower].value;
    const left = width - right;
    static if (guarded)
        if (left.value <= state.guard)
            return rawFractionalRankQuantileAt!(F, algorithm)(workspace, probability, state.minimumExponent);
    if (left <= E(0)) return cast(F)workspace[lower + 1].value;
    static if (guarded)
    {
        import std.math : nextDown, nextUp;
        const near = right <= left ? right : left;
        auto f = near.value / width.value;
        const adjustment = (near - E(f) * width).value / width.value;
        f += adjustment;
        const residual = near - E(f) * width;
        // Compare in mass units so the quotient rounding does not choose a side.
        if (!(f > 0 && f <= 0.5L) || fabs((right - left).value) <= state.guard ||
            residual.value + state.guard >= (nextUp(f) - f) * 0.5L * width.value ||
            -residual.value + state.guard >= (f - nextDown(f)) * 0.5L * width.value)
            return rawFractionalRankQuantileAt!(F, algorithm)(workspace, probability, state.minimumExponent);
        if (right <= left) return interpolateQuantile!F(workspace[lower].value, workspace[lower + 1].value, f);
        return interpolateQuantile!F(workspace[lower + 1].value, workspace[lower].value, f);
    }
    if (right <= left)
        return interpolateQuantile!F(workspace[lower].value, workspace[lower + 1].value, right.value / width.value);
    return interpolateQuantile!F(workspace[lower + 1].value, workspace[lower].value, left.value / width.value);
}

package F preparedWeightedQuantileAt(F, WeightInterpretation interpretation, QuantileAlgo algorithm, Workspace, P, State)(
    scope Workspace workspace, P probability, const ref State state)
{
    static if (interpretation == WeightInterpretation.relative &&
        (algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm))
    {
        static if (is(State == FractionalRankState))
            const equalMass = state.equalMass;
        else
            const equalMass = state.uniform == UniformQuantileStorage.equalMass;
        if (equalMass)
        {
            assert(probability >= 0 && probability <= 1, "weightedQuantile: invalid probability");
            if (workspace.length == 1 || probability == 0) return cast(F)workspace[0].value;
            if (probability == 1) return cast(F)workspace[$ - 1].value;
            const ranks = quantileRanks!algorithm(workspace.length, probability);
            if (ranks.lower == ranks.upper) return cast(F)workspace[ranks.lower].value;
            return interpolateQuantile!F(workspace[ranks.lower].value, workspace[ranks.upper].value, ranks.fraction);
        }
        static if (algorithm == QuantileAlgo.type3)
            return fractionalRankQuantileAt!(F, algorithm, true)(workspace, probability, state);
        else static if (is(State == FractionalRankState))
        {
            if (state.rawMasses)
                return fractionalRankQuantileAt!(F, algorithm, true)(workspace, probability, state);
            return fractionalRankQuantileAt!(F, algorithm)(workspace, probability, state);
        }
        else
        {
            if (state.uniform == UniformQuantileStorage.expandedPrefixes)
                return compensatedWeightedUniformAt!(F, algorithm, true)(workspace, probability, state.total, state.squares);
            if (state.uniform == UniformQuantileStorage.masses)
                return compensatedWeightedUniformAt!(F, algorithm)(workspace, probability, state.total, state.squares);
        }
    }
    static if (!is(State == FractionalRankState))
        return weightedQuantileAt!(F, interpretation, algorithm)(workspace, probability, state.effectiveSize, state.squaredMass);
}

// Preserve the observation type used for result inference and integral spread arithmetic.
package auto weightedObservationSlice(Data)(return scope auto ref Data data)
{
    import mir.primitives : DeepElementType;
    import std.traits : Unqual;
    alias Values = typeof(quantileSlice(data));
    static assert(is(Unqual!(DeepElementType!Data) == Unqual!(DeepElementType!Values)),
        "Weighted quantile input conversion changes its element type. " ~
        "Convert the input to a Mir slice explicitly before calling.");
    return quantileSlice(data);
}

package enum WeightedQuantilePreparation { automatic, sortFirst, assumeSorted }

package auto allocatedWeightedQuantile(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
    QuantileAllocation allocation, size_t fixedResultLength = 0,
    WeightedQuantilePreparation preparation = WeightedQuantilePreparation.automatic, RelativeQuantileMethod method = RelativeQuantileMethod.automatic,
    bool computeSpread = false, Context, Weights, Data, P)(
    ref Context context, scope auto ref Weights weights,
    scope auto ref Data data, scope auto ref P probabilities)
{
    import mir.primitives: DeepElementType;
    import std.traits: Unqual, isNumeric;

    static assert(validWeightedQuantileOptions!(interpretation, algorithm),
        "Unsupported weight interpretation and quantile algorithm combination");
    scope auto values = weightedObservationSlice(data);
    scope auto masses = quantileSlice(weights);
    static assert(typeof(values).N == 1 && typeof(masses).N == 1,
        "Weighted quantile values and weights must be one-dimensional");
    alias Element = Unqual!(DeepElementType!(typeof(values)));
    alias Weight = Unqual!(DeepElementType!(typeof(masses)));
    static assert(isNumeric!Element && isNumeric!Weight && (isNumeric!F ||
        (interpretation == WeightInterpretation.frequency && is(F == QuantileParts!(Element, real))) ||
        (isTrimmedHarrellDavis!algorithm && is(F == QuantileLocation!Element))),
        "Weighted quantiles require numeric values, weights, and output");
    // Check the ordering contract before acquiring caller-managed scratch.
    version (assert)
        enum checkOrderBeforeAllocation = preparation == WeightedQuantilePreparation.assumeSorted &&
            allocation == QuantileAllocation.custom;
    else
        enum checkOrderBeforeAllocation = false;
    const input = validateWeightedQuantileInput!(interpretation, algorithm, checkOrderBeforeAllocation)(
        values.lightScope, masses.lightScope);
    alias Entry = WeightedQuantileEntry!(Element, interpretation, algorithm, Weight);
    auto scratch = allocateQuantiles!(Entry, allocation)(context, input.count);
    static if (allocation == QuantileAllocation.custom)
        scope(exit) releaseQuantiles(context, scratch);
    scope auto workspace = scratch.lightScope;
    import mir.ndslice.slice: IteratorOf;
    import std.traits: isPointer;
    enum scalar = isFloatingPoint!(Unqual!P);
    enum selectFrequency = interpretation == WeightInterpretation.frequency && isHyndmanFanQuantile!algorithm;
    enum selectRelative = interpretation == WeightInterpretation.relative && isIntegral!Weight &&
        isWeightedInverseCDF!algorithm;
    static if (scalar)
        alias levels = probabilities;
    else
        scope auto levels = quantileSlice(probabilities);
    enum selectBatch = preparation == WeightedQuantilePreparation.automatic &&
        (selectFrequency || selectRelative) && (scalar || isPointer!(IteratorOf!(typeof(levels))));
    static if (preparation == WeightedQuantilePreparation.assumeSorted)
    {
        size_t count;
        foreach (i; 0 .. masses.length)
            if (masses[i] > 0)
            {
                workspace[count] = Entry(values[i], cast(typeof(Entry.init.cumulative)) masses[i]);
                static if (!checkOrderBeforeAllocation)
                    assert(!count || !weightedEntryLess(workspace[count], workspace[count - 1]),
                        "weightedQuantileAssumeSorted requires ascending values and ascending weights within ties");
                ++count;
            }
    }
    else
    {
        const order = copyWeightedRows(workspace, values.lightScope, masses.lightScope);
        static if (selectBatch)
        {
            WeightedBatchResult!(Unqual!F) batch;
            const selected = !order.ascending && !order.descending &&
                tryWeightedBatch!(interpretation, algorithm)(workspace, input.maximum, levels, batch);
            // A declined selection may have permuted whole rows. Sort that same copy.
            if (!selected) orderWeightedRows(workspace, order);
        }
        else
            orderWeightedRows(workspace, order);
    }

    static if (scalar && narrowCdf!(interpretation, algorithm))
    {
        import mir.ndslice.topology : map;
        static if (!selectBatch) enum selected = false;
        if (!selected)
            accumulateRelativeCdf(workspace.map!"a.cumulative", massDivisor(input.maximum), probabilities);
        const state = WeightedQuantileState!(interpretation, algorithm).init;
    }
    else static if (selectBatch)
        const state = selected ? WeightedQuantileState!(interpretation, algorithm).init :
            accumulateWeightedQuantileWorkspace!(interpretation, algorithm, method)(workspace, input.maximum);
    else
        const state = accumulateWeightedQuantileWorkspace!(interpretation, algorithm, method)(workspace, input.maximum);
    // Keep custom workspace/result cleanup in the same owning frame, including
    // when a probability assertion fails in a debug build.
    static if (computeSpread)
    {
        static assert(!selectBatch && fixedResultLength == 2);
        static if (interpretation == WeightInterpretation.frequency)
        {
            static assert(isHarrellDavis!algorithm);
            return harrellDavisSpread!(F, algorithm, true)(workspace, levels[0], levels[1]);
        }
        else static if (isHarrellDavis!algorithm)
            return harrellDavisSpread!(F, algorithm, false)(workspace, levels[0], levels[1],
                state.effectiveSize, state.squaredMass);
        else
        {
            // Preserve each quartile's local origin until subtraction.
            alias Location = QuantileLocation!Element;
            const lower = preparedWeightedQuantileAt!(Location, interpretation, algorithm)(workspace, levels[0], state);
            const upper = preparedWeightedQuantileAt!(Location, interpretation, algorithm)(workspace, levels[1], state);
            return cast(F)upper.difference(lower);
        }
    }
    else static if (scalar)
    {
        static if (selectBatch)
            if (selected)
                return batch.values[0];
        return preparedWeightedQuantileAt!(F, interpretation, algorithm)(workspace, probabilities, state);
    }
    else
    {
        static assert(typeof(levels).N == 1, "Probabilities must be one-dimensional");
        static if (fixedResultLength)
        {
            // Scalar summaries can keep a small set of quantiles on the stack.
            assert(levels.length == fixedResultLength);
            Unqual!F[fixedResultLength] result;
        }
        else
        {
            auto result = allocateQuantiles!(Unqual!F, allocation)(context, levels.length);
        }
        static if (!fixedResultLength && allocation == QuantileAllocation.custom)
            scope(failure) releaseQuantiles(context, result);
        static if (selectBatch)
            if (selected)
            {
                foreach (i; 0 .. levels.length)
                    result[i] = batch.values[i];
                return result;
            }
        foreach (i; 0 .. levels.length)
            result[i] = preparedWeightedQuantileAt!(F, interpretation, algorithm)(workspace, levels[i], state);
        return result;
    }
}

package auto dispatchWeightedQuantile(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
    QuantileAllocation allocation, WeightedQuantilePreparation preparation = WeightedQuantilePreparation.automatic,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Context, Weights, Data, P...)(
    ref Context context, scope auto ref Weights weights, scope auto ref Data data,
    scope auto ref P probabilities)
{
    import std.traits: CommonType, Unqual;
    static if (P.length == 0)
    {
        const double[5] levels = [0, 0.25, 0.5, 0.75, 1];
        return allocatedWeightedQuantile!(F, interpretation, algorithm, allocation, 0, preparation, method)(context, weights, data, levels);
    }
    else static if (P.length == 1)
        return allocatedWeightedQuantile!(F, interpretation, algorithm, allocation, 0, preparation, method)(context, weights, data, probabilities[0]);
    else
    {
        alias G = CommonType!P;
        static assert(isFloatingPoint!(Unqual!G), "Probabilities must be floating-point values");
        G[P.length] levels = [probabilities];
        return allocatedWeightedQuantile!(F, interpretation, algorithm, allocation, 0, preparation, method)(context, weights, data, levels);
    }
}

/++ A borrowed pair of one-dimensional observation and weight views with
positive-weight rows ordered by value, then by raw weight. Construct it with
$(LREF assumeWeightedSorted) and preserve this order while using the view.
+/
struct SortedWeightedObservations(Values, Weights)
{
    package Values values;
    package Weights weights;
    @disable this();

    private this(return scope Values values, return scope Weights weights)
    {
        this.values = values;
        this.weights = weights;
    }
}

package template isSortedWeightedObservations(T)
{
    import std.traits : isInstanceOf;
    enum isSortedWeightedObservations = isInstanceOf!(SortedWeightedObservations, T);
}

/++
Mark aligned observations and weights as ordered for weighted quantile, median,
and interquartile range queries across allocation policies.
The factory copies the slice descriptors without allocating or sorting rows.
Pass a static array as an explicit slice, for example $(D values[]). As with
$(REF weightedQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, weighted), ordering is checked during the query
in assertion-enabled builds.

Params:
    data = one-dimensional array or Mir slice of observations in ascending
        order among rows with positive weight
    weights = one-dimensional array or Mir slice of the same length. Among
        equal observations, positive weights must be nondecreasing.

Returns:
    A paired view borrowing both inputs. Their storage must remain
    valid and the positive-weight rows must remain ordered while it is used.
+/
auto assumeWeightedSorted(Data, Weights)(return scope Data data, return scope Weights weights)
{
    import mir.ndslice.slice : isSlice;
    import std.traits : isDynamicArray;
    static assert((isDynamicArray!Data || isSlice!Data) && (isDynamicArray!Weights || isSlice!Weights),
        "Pass arrays as slices or use one-dimensional Mir slices");
    static assert(typeof(quantileSlice(data)).N == 1 && typeof(quantileSlice(weights)).N == 1,
        "SortedWeightedObservations requires one-dimensional inputs");
    assert(data.length == weights.length, "SortedWeightedObservations requires equal lengths");
    return SortedWeightedObservations!(Data, Weights)(data, weights);
}

///
version(mir_stat_test) @safe unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : weightedQuantile;

    const int[4] values = [1, 2, 2, 5], weights = [1, 3, 7, 2];
    auto rows = assumeWeightedSorted(values[], weights[]);
    assert(weightedQuantile(rows, 0.5) == 2);
}

package auto dispatchSortedWeightedQuantile(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
    QuantileAllocation allocation, WeightedQuantilePreparation preparation = WeightedQuantilePreparation.assumeSorted,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Context, Data, Weights, P...)(ref Context context, scope auto ref Data data,
    scope auto ref Weights weights, scope auto ref P probabilities)
{
    static if (isPhobosSortedRange!Data)
    {
        scope auto ordered = sortedQuantileValues(data);
        return dispatchSortedWeightedQuantile!(F, interpretation, algorithm, allocation, preparation, method)(
            context, ordered.release, weights, probabilities);
    }
    else
    {
        static if (is(F == void))
            alias Result = WeightedQuantileResult!(Data, algorithm);
        else
            alias Result = F;
        return dispatchWeightedQuantile!(Result, interpretation, algorithm, allocation, preparation, method)(
            context, weights, data, probabilities);
    }
}

private template WeightedMass(WeightInterpretation interpretation)
{
    static if (interpretation == WeightInterpretation.frequency)
        alias WeightedMass = ulong;
    else
        alias WeightedMass = real;
}

// Map compact positive rows to the original input when more than two weights are zero.
// On targets with binary64 real, split very large indices into exact 32-bit pieces.
private size_t weightedRowIndexWords(Mass)(size_t rows) @safe pure nothrow @nogc
{
    static if (is(Mass == real) && real.mant_dig < size_t.sizeof * 8)
        if (rows > (1UL << real.mant_dig))
            return 2;
    return 1;
}

package template quantileScratchLengthImpl(WeightInterpretation interpretation = WeightInterpretation.relative,
    QuantileAlgo algorithm = weightedTableDefault!interpretation)
    if (validWeightedQuantileOptions!(interpretation, algorithm))
{
    size_t quantileScratchLengthImpl(size_t rows, size_t positiveRows) @safe pure nothrow @nogc
    {
        alias Mass = WeightedMass!interpretation;
        enum sums = 1 + needsSecondWeightField!(interpretation, algorithm);
        assert(positiveRows <= rows);
        const fields = sums + (rows - positiveRows <= 2 ? 0 : weightedRowIndexWords!Mass(rows));
        if (positiveRows > size_t.max / fields)
        {
            import core.exception : onOutOfMemoryError;
            onOutOfMemoryError();
        }
        return positiveRows * fields;
    }

    /// ditto
    size_t quantileScratchLengthImpl(size_t rows) @safe pure nothrow @nogc
    {
        import std.algorithm : max;
        alias required = .quantileScratchLengthImpl!(interpretation, algorithm);
        const dense = required(rows, rows);
        return rows > 2 ? max(dense, required(rows, rows - 3)) : dense;
    }
}

package struct BorrowedWeightedRows(Values, Mass, bool withUpper, SourceWeights = void)
{
    Values values;
    Mass[] cumulative;
    static if (withUpper) Mass[] upper;
    Mass[] indices;
    // Each rank counts the positive rows preceding a skipped row. Adjacent skips share a rank.
    size_t firstSkippedRank = size_t.max;
    size_t secondSkippedRank = size_t.max;
    size_t length() const { return cumulative.length; }
    alias opDollar = length;

    void recordSourceRow(size_t k, size_t i)
    {
        if (indices.length)
        {
            static if (is(Mass == real) && real.mant_dig < size_t.sizeof * 8)
            {
                if (indices.length > length)
                {
                    indices[k] = cast(uint) i;
                    indices[length + k] = i >> 32;
                }
                else indices[k] = i;
            }
            else indices[k] = i;
        }
    }

    size_t sourceRow(size_t i) const
    {
        if (!indices.length) return i + (i >= firstSkippedRank) + (i >= secondSkippedRank);
        size_t row = cast(size_t) indices[i];
        static if (is(Mass == real) && real.mant_dig < size_t.sizeof * 8)
            if (indices.length > length)
                row |= cast(size_t)indices[length + i] << 32;
        return row;
    }

    static if (!is(SourceWeights == void))
    {
        SourceWeights sourceWeights;
        // Present the positive rows in the same logical order as the observations.
        struct PositiveWeights
        {
            BorrowedWeightedRows rows;
            size_t length() const { return rows.length; }
            auto opIndex(size_t i) { return rows.sourceWeights[rows.sourceRow(i)]; }
        }
    }

    private struct Row
    {
        BorrowedWeightedRows rows;
        size_t index;

        @property auto value() { return rows.values[rows.sourceRow(index)]; }
        static if (is(SourceWeights == void))
            @property Mass cumulative() { return rows.cumulative[index]; }
        else
            @property auto cumulative() { return rows.sourceWeights[rows.sourceRow(index)]; }
        static if (withUpper)
            @property Mass upper() { return rows.upper[index]; }
    }

    Row opIndex(size_t i) return scope
    {
        return Row(this, i);
    }
}

// Compact positive rows in input order so zero-weight observations never enter the comparison.
private void orderPositiveWeightedRows(Values, Weights)(scope Values values, scope Weights weights)
{
    import mir.ndslice.sorting : sort;
    import mir.ndslice.topology : zip;
    import mir.utility : swap;
    void swapRows(size_t i, size_t j)
    {
        swap(values[i], values[j]);
        swap(weights[i], weights[j]);
    }

    WeightedRowOrder order;
    size_t count;
    foreach (i; 0 .. weights.length)
    {
        if (weights[i] == 0)
            continue;
        if (i != count)
            swapRows(i, count);
        if (count && (order.ascending || order.descending))
            order.observe(values[count - 1], weights[count - 1], values[count], weights[count]);
        ++count;
    }
    if (order.ascending)
        return;
    if (order.descending)
    {
        foreach (i; 0 .. count / 2)
            swapRows(i, count - 1 - i);
    }
    else
    {
        auto rows = zip(values[0 .. count], weights[0 .. count]);
        sort!((a, b) => weightedRowLess(a.a, a.b, b.a, b.b))(rows);
    }
}

package void weightedQuantileIntoImpl(WeightInterpretation interpretation, QuantileAlgo algorithm,
    bool sortFirst, RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Data, Weights, P, Output)(scope auto ref Data data, scope auto ref Weights weights,
    scope auto ref P probabilities, scope auto ref Output output, scope WeightedMass!interpretation[] scratch)
{
    alias Mass = WeightedMass!interpretation;
    import mir.primitives : DeepElementType;
    import mir.ndslice.slice : sliced;
    import std.traits : Unqual, isNumeric;
    scope auto values = quantileSlice(data);
    scope auto masses = quantileSlice(weights);
    scope auto levels = quantileSlice(probabilities);
    scope auto destination = quantileSlice(output);
    alias Element = Unqual!(DeepElementType!(typeof(values)));
    alias F = Unqual!(DeepElementType!(typeof(destination)));
    static assert(is(Element == Unqual!(DeepElementType!Data)),
        "Convert the observations to a Mir slice explicitly when conversion changes the element type");
    static assert(typeof(values).N == 1 && typeof(masses).N == 1 &&
        typeof(levels).N == 1 && typeof(destination).N == 1, "Inputs and output must be one-dimensional");
    static assert(isNumeric!Element && isNumeric!(DeepElementType!(typeof(masses))) && isNumeric!F,
        "Weighted quantiles require numeric values, weights, and output");
    static assert(isFloatingPoint!(Unqual!(DeepElementType!(typeof(levels)))),
        "Probabilities must be floating-point values");
    static assert(selectsObservation!algorithm || isFloatingPoint!F,
        "Interpolated quantiles require floating-point output");
    assert(destination.length == levels.length, "Output length must match probabilities");
    const input = validateWeightedQuantileInput!(interpretation, algorithm)(values.lightScope, masses.lightScope);
    const count = input.count;
    const needed = quantileScratchLengthImpl!(interpretation, algorithm)(sortFirst ? count : values.length, count);
    assert(scratch.length >= needed, "Insufficient weighted quantile scratch");
    enum withUpper = needsSecondWeightField!(interpretation, algorithm);
    enum wideType3 = needsIntegralType3Mass!(interpretation, algorithm, DeepElementType!(typeof(masses)));
    static if (wideType3) alias SourceWeights = typeof(masses.lightScope);
    else alias SourceWeights = void;
    scope auto workspace = BorrowedWeightedRows!(typeof(values.lightScope), Mass, withUpper, SourceWeights)(
        values.lightScope, scratch[0 .. count]);
    static if (withUpper)
        workspace.upper = scratch[count .. 2 * count];
    static if (sortFirst)
    {
        orderPositiveWeightedRows(values.lightScope, masses.lightScope);
        static if (!wideType3)
            foreach (i; 0 .. count)
                workspace.cumulative[i] = cast(Mass) masses[i];
    }
    else
    {
        workspace.indices = scratch[(1 + withUpper) * count .. needed];
        size_t k, previous;
        foreach (i; 0 .. masses.length)
            if (masses[i] > 0)
            {
                const mass = cast(Mass) masses[i];
                static if (wideType3)
                    assert(!k || !weightedRowLess(values[i], masses[i], values[previous], masses[previous]),
                        "Expected ascending observations and ascending weights within ties");
                else assert(!k || values[previous] < values[i] ||
                    (values[previous] == values[i] && workspace.cumulative[k - 1] <= mass),
                    "Expected ascending observations and ascending weights within ties");
                previous = i;
                static if (!wideType3) workspace.cumulative[k] = mass;
                workspace.recordSourceRow(k, i);
                ++k;
            }
            else if (!workspace.indices.length)
            {
                if (workspace.firstSkippedRank == size_t.max) workspace.firstSkippedRank = k;
                else workspace.secondSkippedRank = k;
            }
    }
    static if (narrowCdf!(interpretation, algorithm))
    {
        if (levels.length == 1)
        {
            const p = levels[0];
            accumulateRelativeCdf(workspace.cumulative.sliced, massDivisor(input.maximum), p);
            destination[0] = weightedQuantileAt!(F, interpretation, algorithm)(workspace, p, 1);
            return;
        }
    }
    static if (wideType3)
    {
        workspace.sourceWeights = masses.lightScope;
        const state = accumulateWeightedQuantileMasses!(interpretation, algorithm, method)(
            typeof(workspace).PositiveWeights(workspace), input.maximum, workspace.upper.sliced);
    }
    else static if (withUpper)
        const state = accumulateWeightedQuantileMasses!(interpretation, algorithm, method)(
            workspace.cumulative.sliced, input.maximum, workspace.upper.sliced);
    else
        const state = accumulateWeightedQuantileMasses!(interpretation, algorithm, method)(
            workspace.cumulative.sliced, input.maximum);
    foreach (i; 0 .. levels.length)
        destination[i] = preparedWeightedQuantileAt!(F, interpretation, algorithm)(workspace, levels[i], state);
}

package void assumeSortedQuantilesIntoImpl(WeightInterpretation interpretation, QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Data, Weights, P, Output)(
    scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities,
    scope auto ref Output output, scope WeightedMass!interpretation[] scratch)
{
    static if (isPhobosSortedRange!Data)
    {
        scope auto ordered = sortedQuantileValues(data);
        .assumeSortedQuantilesIntoImpl!(interpretation, algorithm, method)(
            ordered.release, weights, probabilities, output, scratch);
    }
    else
    {
        weightedQuantileIntoImpl!(interpretation, algorithm, false, method)(
            data, weights, probabilities, output, scratch);
    }
}

package auto sortedWeightedSpread(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    static if (isPhobosSortedRange!Data)
        return sortedWeightedSpread!(F, interpretation, algorithm, method)(sortedQuantileValues(data).release, weights);
    else
    {
        scope auto values = weightedObservationSlice(data);
        static if (is(F == void))
            alias Result = WeightedQuantileResult!(typeof(values), algorithm);
        else
            alias Result = F;
        QuantileContext context;
        return allocatedWeightedSpread!(Result, interpretation, algorithm, QuantileAllocation.gc, true, method)(
            context, values, weights);
    }
}

// Subtraction is exact for a same-sign cluster spanning at most a factor
// of two. Keep the original element type so ordering and weight ties survive.
private T relativeSpreadOrigin(T)(T low, T high)
{
    if (low > 0 && high >= low && high - low <= low ||
        high < 0 && high >= low && -(high - low) >= high)
        return low;
    return 0;
}

private struct RelativeSpreadOffset(T)
{
    T origin;
    this(T origin) { this.origin = origin; }
    T opCall(T value) const { return value - origin; }
}

package F allocatedWeightedSpread(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
    QuantileAllocation allocation, bool assumeSorted = false,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Context, Data, Weights)(ref Context context,
    scope auto ref Data data, scope auto ref Weights weights)
{
    import mir.primitives: DeepElementType;
    import std.traits: Unqual;
    alias Element = Unqual!(DeepElementType!Data);
    double[2] probabilities = [0.25, 0.75];
    enum preparation = assumeSorted ? WeightedQuantilePreparation.assumeSorted : WeightedQuantilePreparation.automatic;
    static if (interpretation == WeightInterpretation.frequency && isHarrellDavis!algorithm)
        return allocatedWeightedQuantile!(F, interpretation, algorithm, allocation, 2, preparation, method, true)(
            context, weights, data, probabilities);
    else static if (interpretation == WeightInterpretation.frequency)
    {
        alias Parts = QuantileParts!(Element, real);
        auto quartiles = allocatedWeightedQuantile!(Parts, interpretation, algorithm, allocation, 2, preparation, method)(
            context, weights, data, probabilities);
        return quantileSpreadFromParts!(F, real)(quartiles[0], quartiles[1]);
    }
    else static if (isWeightedUniformQuantile!algorithm || isHarrellDavis!algorithm)
        return allocatedWeightedQuantile!(F, interpretation, algorithm, allocation, 2, preparation, method, true)(
            context, weights, data, probabilities);
    else static if (selectsObservation!algorithm && isIntegral!Element)
    {
        auto quartiles = allocatedWeightedQuantile!(Element, interpretation, algorithm, allocation, 2, preparation, method)(
            context, weights, data, probabilities);
        const ulong distance = cast(ulong) quartiles[1] - cast(ulong) quartiles[0];
        static if (isIntegral!F)
            assert(distance <= F.max, "weightedInterquartileRange: result is out of range");
        return cast(F) distance;
    }
    else
    {
        static assert(isFloatingPoint!F,
            "weightedInterquartileRange: nonintegral observations require a floating result");
        import mir.ndslice.topology : vmap;
        import std.algorithm : min, max;
        scope auto values = weightedObservationSlice(data);
        static if (selectsObservation!algorithm)
            alias observations = values;
        else
        {
            scope auto masses = quantileSlice(weights);
            assert(values.length == masses.length, "weightedQuantile: values and weights must have equal lengths");
            Element low = Element.max;
            static if (isFloatingPoint!Element) Element high = -Element.max;
            else Element high = Element.min;
            foreach (i; 0 .. masses.length)
                if (masses[i] > 0)
                {
                    const x = values[i];
                    low = min(low, x);
                    high = max(high, x);
                }
            const origin = relativeSpreadOrigin(low, high);
            scope auto observations = values.lightScope.vmap(RelativeSpreadOffset!Element(origin));
        }
        auto quartiles = allocatedWeightedQuantile!(real, interpretation, algorithm, allocation, 2, preparation, method)(
            context, weights, observations, probabilities);
        return cast(F)(quartiles[1] - quartiles[0]);
    }
}

package meanType!F allocatedWeightedMAD(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
    QuantileAllocation allocation, RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Context, Data, Weights)(ref Context context,
    scope auto ref Data data, scope auto ref Weights weights)
{
    import std.traits: Unqual, isNumeric;
    import std.math: abs, isFinite, ldexp;
    alias Result = typeof(return);
    static assert(isFloatingPoint!Result,
        "weightedMedianAbsoluteDeviation: result must be floating point");
    scope auto values = quantileSlice(data);
    scope auto masses = quantileSlice(weights);
    T median(T, Observations)(scope auto ref Observations observations)
    {
        return allocatedWeightedQuantile!(T, interpretation, algorithm, allocation, 0,
            WeightedQuantilePreparation.automatic, method)(context, masses, observations, 0.5);
    }
    static assert(typeof(values).N == 1 && typeof(masses).N == 1,
        "weightedMedianAbsoluteDeviation: inputs must be one-dimensional");
    alias Element = Unqual!(typeof(values).DeepElement);
    static assert(isNumeric!Element,
        "weightedMedianAbsoluteDeviation: observations must be numeric");
    assert(values.length == masses.length,
        "weightedMedianAbsoluteDeviation: lengths must match");
    static if (interpretation == WeightInterpretation.frequency && isHyndmanFanQuantile!algorithm && isIntegral!Element)
    {
        import mir.ndslice.topology: vmap;
        auto middle = median!(QuantileParts!(Element, real))(values);
        auto center = IntegralMADCenter!Element(middle);
        scope auto distances = values.lightScope.vmap(center);
        auto deviations = median!(QuantileParts!(ulong, real))(distances);
        return center.finish!Result(deviations);
    }
    else static if (isIntegral!Element && !isTrimmedHarrellDavis!algorithm)
    {
        Element anchor = Element.max;
        foreach (i; 0 .. values.length)
            if (masses[i] > 0 && values[i] < anchor) anchor = values[i];
        auto offsets = allocateQuantiles!(ulong, allocation)(context, values.length);
        static if (allocation == QuantileAllocation.custom)
            scope(exit) releaseQuantiles(context, offsets);
        foreach (i; 0 .. values.length)
            if (masses[i] > 0)
                offsets[i] = cast(ulong) values[i] - cast(ulong) anchor;
        static if (selectsObservation!algorithm)
        {
            const center = median!ulong(offsets);
            foreach (ref value; offsets)
                value = value < center ? center - value : value - center;
            return cast(Result) median!ulong(offsets);
        }
        else
        {
            const center = median!real(offsets);
            auto deviations = allocateQuantiles!(real, allocation)(context, values.length);
            static if (allocation == QuantileAllocation.custom)
                scope(exit) releaseQuantiles(context, deviations);
            foreach (i; 0 .. values.length)
                if (masses[i] > 0) deviations[i] = abs(cast(real) offsets[i] - center);
            return cast(Result) median!real(deviations);
        }
    }
    else
    {
        static if (isHarrellDavis!algorithm && !isTrimmedHarrellDavis!algorithm)
        {
            import mir.ndslice.topology : vmap;
            import std.algorithm : min, max;
            Element low = Element.infinity, high = -Element.infinity;
            foreach (i; 0 .. values.length)
                if (masses[i] > 0)
                {
                    low = min(low, values[i]);
                    high = max(high, values[i]);
                }
            scope auto observations = values.lightScope.vmap(QuantileOrigin!Element(low, high));
        }
        else
            alias observations = values;
        static if (interpretation == WeightInterpretation.frequency && isHyndmanFanQuantile!algorithm)
        {
            const parts = median!(QuantileParts!(Element, real))(values);
            const center = FloatingMADCenter!real(parts.low, parts.high);
        }
        else static if (isTrimmedHarrellDavis!algorithm)
            const center = median!(QuantileLocation!Element)(values);
        else
        {
            const estimate = median!real(observations);
            const center = FloatingMADCenter!real(estimate, estimate);
        }
        auto deviations = allocateQuantiles!(real, allocation)(context, values.length);
        static if (allocation == QuantileAllocation.custom)
            scope(exit) releaseQuantiles(context, deviations);
        bool halve;
        foreach (i; 0 .. values.length)
            if (masses[i] > 0)
            {
                deviations[i] = abs(center.distance(observations[i]));
                halve |= !isFinite(deviations[i]);
            }
        if (halve)
            foreach (i; 0 .. values.length)
                if (masses[i] > 0)
                {
                    // Split the subtraction only for overflowing distances.
                    const gap = deviations[i];
                    deviations[i] = isFinite(gap) ? gap / 2 :
                        center.halfDistance(observations[i]);
                }
        static if (interpretation == WeightInterpretation.frequency && isHyndmanFanQuantile!algorithm)
        {
            const bounds = median!(QuantileParts!(real, real))(deviations);
            return cast(Result)center.finish(bounds.low, bounds.high, halve);
        }
        else
        {
            const result = median!real(deviations);
            return cast(Result)(halve ? ldexp(result, 1) : result);
        }
    }
}

// Compare the prepared values (including zero signs) and counts with a full
// sort across ordered, reversed, and out-of-order ties.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import mir.ndslice.sorting : sort;
    import std.math : signbit;
    enum meaning = WeightInterpretation.frequency;
    enum algorithm = QuantileAlgo.type7;
    alias Entry = WeightedQuantileEntry!(double, meaning, algorithm);
    foreach (layout; 0 .. 4)
    {
        double[81] values;
        int[81] weights;
        Entry[80] actual, expected;
        size_t count;
        foreach (i; 0 .. values.length)
        {
            if (i == 30)
            {
                values[i] = double.nan;
                weights[i] = 0;
                continue;
            }
            const j = layout == 1 ? 79 - count : count;
            values[i] = j / 16;
            weights[i] = 1 + cast(int)(j % 16);
            if (layout == 2 && j == 14)
                weights[i] = 1;
            if (layout == 3 && j < 16)
            {
                values[i] = j % 2 ? -0.0 : 0.0;
                weights[i] = 1;
            }
            expected[count++] = Entry(values[i], cast(ulong) weights[i]);
        }
        sort!("a.value < b.value || (a.value == b.value && a.cumulative < b.cumulative)")(
            expected[].sliced);
        prepareWeightedQuantileWorkspace!(meaning, algorithm)(
            actual[].sliced, values[].sliced, weights[].sliced, 16);
        ulong total;
        foreach (i, entry; expected)
        {
            total += entry.cumulative;
            assert(actual[i].cumulative == total && actual[i].value == entry.value);
            assert(signbit(actual[i].value) == signbit(entry.value));
        }
    }
}

// Preparing integer observations must not collapse adjacent large values.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    enum interpretation = WeightInterpretation.relative;
    enum algorithm = QuantileAlgo.type1;
    long[4] values = [long.max, long.max - 1, long.max - 2, long.max - 3];
    int[4] masses = [1, 1, 1, 1];
    alias Entry = WeightedQuantileEntry!(long, interpretation, algorithm);
    Entry[4] storage;
    const input = validateWeightedQuantileInput!(interpretation, algorithm)(values[].sliced, masses[].sliced);
    const state = prepareWeightedQuantileWorkspace!(interpretation, algorithm)(
        storage[].sliced, values[].sliced, masses[].sliced, input.maximum);
    assert(preparedWeightedQuantileAt!(long, interpretation, algorithm)(storage[].sliced, 0.5, state) == long.max - 2);
    assert(preparedWeightedQuantileAt!(long, interpretation, algorithm)(storage[].sliced, 0.75, state) == long.max - 1);
    assert(values == [long.max, long.max - 1, long.max - 2, long.max - 3]);
}

// A failed left recursion must report failure even after answering another request.
version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    alias Entry = WeightedQuantileEntry!(int, WeightInterpretation.relative,
        QuantileAlgo.type1);
    Entry[4] rows = [Entry(3, 4), Entry(1, 2), Entry(2, 3), Entry(0, 1)];
    WeightedBatchRequest!real[2] requests = [
        WeightedBatchRequest!real(0.1L, 0), WeightedBatchRequest!real(0.6L, 1)];
    int[maxWeightedBatch] result = -1;
    size_t budget = rows.length;
    assert(!selectWeightedBatch(rows[].sliced, requests[], 0.0L, 10.0L, result, budget));
    assert(budget == 0 && result[0] == -1 && result[1] == 2);
    foreach (row; rows)
        assert(row.cumulative == row.value + 1);
}

// A boundary lookup can consume the last of the partition budget.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    alias Entry = WeightedQuantileEntry!(int, WeightInterpretation.relative,
        QuantileAlgo.type2);
    Entry[4] rows = [Entry(30, 2), Entry(10, 1), Entry(20, 1), Entry(20, 2)];
    alias Request = WeightedBatchRequest!real;
    Request[2] requests = [Request(0.5L, 0), Request(4.0L / 6, 1)];
    double[maxWeightedBatch] result;
    // Partitioning all four rows answers the first request. The second needs
    // one more visit, to find the successor in the upper partition.
    size_t budget = rows.length;
    assert(!selectWeightedBatch(rows[].sliced, requests[], 0.0L, 6.0L, result, budget, 0));
    assert(result[0] == 20 && budget == 0);
}
