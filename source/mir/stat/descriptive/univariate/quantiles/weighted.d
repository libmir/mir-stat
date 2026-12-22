/++ Quantiles, medians, and robust spreads for relative weights. +/
module mir.stat.descriptive.univariate.quantiles.weighted;

public import mir.stat.descriptive.univariate.quantiles.common : QuantileAlgo;
public import mir.stat.descriptive.univariate.quantiles.paired : RelativeQuantileMethod, SortedWeightedObservations, assumeWeightedSorted;
public import mir.stat.descriptive.univariate.quantiles.tables : ContinuousWeightedQuantileTable,
    HarrellDavisWeightedQuantileTable, NearestEvenWeightedQuantileTable, WeightedQuantileTable,
    PartitionedWeightedQuantileTable, PartitionedFractionalRankQuantileTable, PartitionedAkinshinQuantileTable;

import mir.stat.descriptive.univariate.quantiles.common;

public import mir.math.sum: Summation;
private import mir.stat.descriptive.weighting: WeightInterpretation;
import mir.internal.utility: isFloatingPoint;
import std.traits: isIntegral;
import mir.stat.descriptive.univariate.internal.types: meanType;
import mir.stat.descriptive.univariate.quantiles.paired;
import mir.stat.descriptive.univariate.quantiles.tables;

/++
Compute the same statistic as $(LREF rcWeightedMedian) using GC-managed scratch.

The result is a scalar and requires no disposal. Statistical conventions,
result types, and input-modification options follow $(LREF rcWeightedMedian).
Use $(LREF rcWeightedMedian) for reference-counted scratch that is released before
return, or $(LREF makeWeightedMedian) for a custom allocator.

Migration: this ordinary name previously used reference-counted scratch.
Call $(LREF rcWeightedMedian) to retain that allocation policy and support for
`@nogc` callers. GC scratch can remain allocated until collection.
+/
template weightedMedian(F)
    if (isFloatingPoint!F)
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = nonnegative finite relative weights
    +/
    F weightedMedian(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        return weightedQuantile!(F, QuantileAlgo.type2)(
            data, weights, 0.5);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        rows = positive-weight rows in ascending value and then raw weight order,
            borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The scalar weighted median, averaging adjacent observations when their cumulative boundary matches the half-mass query.
    +/
    F weightedMedian(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return weightedMedianAssumeSorted!F(rows);
    }
}

/// ditto
auto weightedMedian(Data, Weights)(
    scope auto ref Data data, scope auto ref Weights weights)
{
    alias F = WeightedQuantileResult!(Data, QuantileAlgo.type2);
    return .weightedMedian!F(data, weights);
}

/// ditto
auto weightedMedian(Rows)(scope auto ref Rows rows)
    if (isSortedWeightedObservations!Rows)
{
    return weightedMedianAssumeSorted(rows);
}

/++ Compute the weighted median of ordered observations with GC-managed scratch.
Params:
    F = floating-point result type, inferred as for weightedMedian when omitted
    data = one-dimensional observations in ascending order among positive-weight rows.
        Arrays, Mir slices, and containers convertible to a Mir slice of the same
        element type are accepted, including when wrapped in a default ascending
        Phobos SortedRange.
    weights = aligned finite nonnegative relative weights. Positive weights on equal values
        must be nondecreasing. At least one weight must be positive. All positive-weight
        observations must be finite.
Returns:
    The scalar relative type 2 quantile at 0.5, including its boundary
    comparison and averaging of adjacent distinct observations.
+/
auto weightedMedianAssumeSorted(F = void, Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
    if (is(F == void) || isFloatingPoint!F)
{
    enum algorithm = QuantileAlgo.type2;
    static if (is(F == void))
        return weightedQuantileAssumeSorted!algorithm(data, weights, 0.5);
    else
        return weightedQuantileAssumeSorted!(F, algorithm)(data, weights, 0.5);
}

///
version(mir_stat_test) @safe unittest
{
    const int[3] values = [1, 99, 7], weights = [1, 0, 1];
    assert(weightedMedianAssumeSorted(values, weights) == 4);
    assert(rcWeightedMedian(assumeWeightedSorted(values[], weights[])) == 4);
}

/++ Compute the weighted median of a borrowed ordered pair using GC-managed scratch.
Params:
    F = floating-point result type, inferred as for weightedMedian when omitted
    rows = aligned observations and relative weights borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
        Positive-weight rows must be ordered by observation, then by weight within ties.
Returns:
    The scalar relative averaged inverse CDF at 0.5, averaging adjacent positive-weight
    observations when their cumulative boundary matches the half-mass query.
+/
auto weightedMedianAssumeSorted(F = void, Rows)(scope auto ref Rows rows)
    if (isSortedWeightedObservations!Rows && (is(F == void) || isFloatingPoint!F))
{
    return .weightedMedianAssumeSorted!F(rows.values, rows.weights);
}

///
version(mir_stat_test) @safe unittest
{
    const int[2] values = [1, 4], weights = [1, 1];
    auto rows = assumeWeightedSorted(values[], weights[]);
    assert(weightedMedianAssumeSorted(rows) == 2.5);
    static assert(is(typeof(weightedMedianAssumeSorted!float(rows)) == float));
    assert(weightedMedianAssumeSorted!float(rows) == weightedMedian!float(rows));
}

/++
Compute the same statistic as $(LREF rcWeightedInterquartileRange) using GC-managed scratch.

The result is a scalar and requires no disposal. Statistical conventions,
result types, and input-modification options follow $(LREF rcWeightedInterquartileRange).
Use $(LREF rcWeightedInterquartileRange) for reference-counted scratch that is released before
return, or $(LREF makeWeightedInterquartileRange) for a custom allocator.

Migration: this ordinary name previously used reference-counted scratch.
Call $(LREF rcWeightedInterquartileRange) to retain that allocation policy and support for
`@nogc` callers. GC scratch can remain allocated until collection.

Params:
    F = optional result type
    algorithm = estimator, defaulting to type1
    method = relative estimation method for both quartiles, defaulting to automatic
+/
template weightedInterquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
    +/
    F weightedInterquartileRange(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        QuantileContext context;
        return allocatedWeightedSpread!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.gc, false, method)(context, data, weights);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        rows = positive-weight rows in ascending value and then raw weight order,
            borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The weighted 75th percentile minus the weighted 25th percentile as F.
    +/
    F weightedInterquartileRange(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedInterquartileRangeAssumeSorted!(F, algorithm, method)(rows);
    }
}

/// ditto
template weightedInterquartileRange(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto weightedInterquartileRange(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        alias F = WeightedQuantileResult!(Data, algorithm);
        return .weightedInterquartileRange!(F, algorithm, method)(data, weights);
    }

    /// ditto
    auto weightedInterquartileRange(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        alias F = WeightedQuantileResult!(typeof(rows.values), algorithm);
        return .weightedInterquartileRange!(F, algorithm, method)(rows);
    }
}

/++ Compute the weighted quartile spread of ordered observations with GC-managed scratch.
Params:
    F = optional result type, inferred as for $(LREF weightedInterquartileRange) when omitted
    algorithm = estimator, defaulting to type1.
    method = relative estimation method for both quartiles, defaulting to automatic
    data = one-dimensional observations in ascending order among positive-weight rows.
        Arrays, Mir slices, and containers convertible to a Mir slice of the same
        element type are accepted, including when wrapped in a default ascending
        Phobos SortedRange.
    weights = aligned finite nonnegative weights. Positive weights on equal values must be nondecreasing.
        At least one row must have positive weight;
        positive-weight observations must be finite.
Returns:
    The weighted 75th percentile minus the weighted 25th percentile, with the result
    type and integer range checks of $(LREF weightedInterquartileRange).
+/
template weightedInterquartileRangeAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    F weightedInterquartileRangeAssumeSorted(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
    {
        return sortedWeightedSpread!(F, WeightInterpretation.relative, algorithm, method)(data, weights);
    }

    /++ Query an ordered observation/weight pair using the same options as the two-input overload.
    Params:
        rows = ordered observations and aligned weights borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The weighted 75th percentile minus the weighted 25th percentile, with the
        result type and integer range checks of $(LREF weightedInterquartileRange).
    +/
    F weightedInterquartileRangeAssumeSorted(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedInterquartileRangeAssumeSorted!(F, algorithm, method)(rows.values, rows.weights);
    }
}

/// ditto
template weightedInterquartileRangeAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto weightedInterquartileRangeAssumeSorted(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
    {
        return sortedWeightedSpread!(void, WeightInterpretation.relative, algorithm, method)(data, weights);
    }

    /// ditto
    auto weightedInterquartileRangeAssumeSorted(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedInterquartileRangeAssumeSorted!(algorithm, method)(rows.values, rows.weights);
    }
}

///
version(mir_stat_test) @safe unittest
{
    const long[3] values = [long.max - 3, long.max - 2, long.max], weights = [1, 1, 1];
    assert(weightedInterquartileRangeAssumeSorted(values, weights) == 3);
    auto rows = assumeWeightedSorted(values[], weights[]);
    assert(weightedInterquartileRangeAssumeSorted(rows) == 3);
    assert(weightedInterquartileRange(rows) == 3);
}

/++
Compute the same statistic as $(LREF rcWeightedMedianAbsoluteDeviation) using GC-managed scratch.

The result is a scalar and requires no disposal. Statistical conventions,
result types, and input-modification options follow $(LREF rcWeightedMedianAbsoluteDeviation).
Use $(LREF rcWeightedMedianAbsoluteDeviation) for reference-counted scratch that is released before
return, or $(LREF makeWeightedMedianAbsoluteDeviation) for a custom allocator.

Migration: this ordinary name previously used reference-counted scratch.
Call $(LREF rcWeightedMedianAbsoluteDeviation) to retain that allocation policy and support for
`@nogc` callers. GC scratch can remain allocated until collection.

Params:
    F = optional result type
    algorithm = estimator, defaulting to type2
    method = relative estimation method for both the center and the median of the deviations, defaulting to automatic
+/
template weightedMedianAbsoluteDeviation(F, QuantileAlgo algorithm = QuantileAlgo.type2,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
    +/
    meanType!F weightedMedianAbsoluteDeviation(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        QuantileContext context;
        return allocatedWeightedMAD!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.gc, method)(context, data, weights);
    }
}

/// ditto
template weightedMedianAbsoluteDeviation(QuantileAlgo algorithm = QuantileAlgo.type2,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto weightedMedianAbsoluteDeviation(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        import mir.primitives: DeepElementType;
        return .weightedMedianAbsoluteDeviation!(DeepElementType!Data, algorithm, method)(data, weights);
    }
}

/// Allocation families preserve results for strided inputs.
version(mir_stat_test)
@safe pure nothrow unittest
{
    import mir.stat.descriptive.univariate.quantiles.ordinary : interquartileRange, median, medianAbsoluteDeviation, rcInterquartileRange;

    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import mir.stat.descriptive.aliases: iqr, mad;
    const double[8] storage = [0, 99, 2, 99, 6, 99, 10, 99];
    const int[8] masses = [1, 99, 1, 99, 1, 99, 1, 99];
    auto data = storage[].sliced.stride(2);
    auto weights = masses[].sliced.stride(2);
    assert(median(data) == 4 && weightedMedian(data, weights) == 4);
    assert(interquartileRange(data) == 5.5 && weightedInterquartileRange(data, weights) == 6);
    assert(medianAbsoluteDeviation(data) == 3 && weightedMedianAbsoluteDeviation(data, weights) == 3);
    assert(iqr(data) == 5.5 && mad(data) == 3);
    assert(interquartileRange!"type7"(data) == rcInterquartileRange!"type7"(data));
    assert(interquartileRange!(float, "type7")(data) == 5.5f);
    static assert(is(typeof(median!float(data)) == float));
    static assert(is(typeof(weightedMedian!float(data, weights)) == float));
    const long[3] high = [long.max - 2, long.max - 1, long.max];
    assert(medianAbsoluteDeviation!float(high[].sliced) == 1);
    assert(weightedMedianAbsoluteDeviation!float(high, [1, 1, 1]) == 1);
    assert(median([7.0]) == 7 && medianAbsoluteDeviation([7.0]) == 0);
}

version(mir_stat_test)
@safe pure nothrow unittest
{
    // Both observations survive the shift exactly, but their HD center
    // lies between them. A zero-weight outlier must not affect the origin.
    double[513] values, weights;
    values[0 .. 250] = 0;
    values[250 .. 512] = 2;
    values[512] = 0;
    weights[0 .. 512] = 1;
    weights[512] = 0;
    static foreach (algo; [QuantileAlgo.harrellDavis, QuantileAlgo.harrellDavisMidpoint])
    {{
        const expected = weightedMedianAbsoluteDeviation!algo(values, weights);
        foreach (shift; [1e16, -1e16])
        {
            auto shifted = values;
            shifted[0 .. 512] += shift;
            assert(weightedMedianAbsoluteDeviation!algo(shifted, weights) == expected);
        }
    }}
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: ldexp, nextUp;
    // Both ratios round to a double midpoint in x87 extended precision,
    // with the exact quotient on opposite sides in the two cases.
    foreach (scale; [real.min_normal, 1.0L, ldexp(1.0L, real.max_exp - 12)])
    {
        assert(relativeCdfBoundary!double(115 * scale, 2051 * scale) == 0x1.cb53c097c7155p-5);
        assert(relativeCdfBoundary!double(1999 * scale, 2055 * scale) == 0x1.f20c355158d25p-1);
    }
    static if (real.mant_dig > double.mant_dig)
    {
        // Exact midpoints on either side of an odd double round to even.
        const real step = double.epsilon / 2;
        assert(relativeCdfBoundary!double(0.5L + step / 2, 1) == 0.5);
        assert(relativeCdfBoundary!double(0.5L + 3 * step / 2, 1) == nextUp(nextUp(0.5)));
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta : AliasSeq;
    import std.math: nextDown, nextUp;
    alias first = compareRelativeCdfBoundary!(QuantileAlgo.type1, double);
    alias averaged = compareRelativeCdfBoundary!(QuantileAlgo.type2, double);
    assert(first(nextDown(0.1), 0, 1, 2, 10) < 0);
    assert(first(0.1, 0, 1, 2, 10) == 0);
    assert(first(nextUp(0.1), 0, 1, 2, 10) > 0);
    assert(averaged(nextDown(0.1), 0, 1, 2, 10) == 0);
    assert(averaged(0.1, 0, 1, 2, 10) == 0);
    assert(averaged(nextUp(0.1), 0, 1, 2, 10) > 0);

    static foreach (P; AliasSeq!(float, double, real))
    {
        assert(compareRelativeCdfBoundary!(QuantileAlgo.type2)(
            P(0.375), 1, 3, 5, 8) == 0);
    }
    static if (real.mant_dig > double.mant_dig)
    {
        // The interval occupied by the middle value straddles double 0.5.
        const real tiny = 0x1p-54L, upper = 1 + tiny, total = 2 + tiny;
        static foreach (query; AliasSeq!(first, averaged))
        {
            assert(query(0.5, 0, 1, upper, total) > 0);
            assert(query(0.5, 1, upper, total, total) < 0);
        }
        // A real query resolves both boundaries without narrowing.
        assert(compareRelativeCdfBoundary!(QuantileAlgo.type1)(
            1 / total, 0, 1, upper, total) == 0);
    }
}

// Rounding the total to 2 would give the first observation half the mass.
// The exact ratio rounds to the double immediately below 0.5.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextDown;
    const double[2] values = [0, 10], weights = [1, 1 + double.epsilon];
    assert(rcWeightedMedian(values, weights) == 10);
    const table = rcWeightedQuantileTableSortFirst(values, weights);
    assert(table.median == 10);
    assert(table.quantile(nextDown(0.5)) == 0);
    assert(table.quantile(0.5) == 10);
    assert(table.quantile!(QuantileAlgo.type2)(nextDown(0.5)) == 5);

    // The type 2 tolerance still applies just below the boundary when
    // the heavier observation comes first.
    const double[2] reversed = [1 + double.epsilon, 1];
    assert(rcWeightedMedian(values, reversed) == 5);
}

// A rounded prefix can also hide a boundary that rounds to exactly 0.5.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    const double[3] values = [0, 10, 20];
    const double[3] weights = [0.5, 0.5 + double.epsilon / 2, 1 + double.epsilon];
    const double[1] levels = [0.5];
    double[1] result;
    real[weightedQuantileScratchLength!(A.type2)(3, 3)] scratch;
    weightedQuantileAssumeSortedInto!(A.type2)(values, weights, levels, result, scratch[]);
    assert(result[0] == 15);
    assert(rcWeightedMedian(values, weights) == 15);

    const double[3] split = [1, 0.5, 0.5 + double.epsilon];
    assert(rcWeightedMedian(values, split) == 10);
    assert(rcWeightedMedianAbsoluteDeviation(values, split) == 10);
}

// The first group's share is (1.5 - 5u) / (3 - 4u), just below the
// midpoint 0.5 - u. Rounding the correction first would create a tie.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp;
    enum u = 0x1p-55;
    const double[4] values = [0, 0, 10, 10];
    const double[4] weights = [0.125 - 5 * u, 1.375, 0.125 + u, 1.375];
    const table = rcWeightedQuantileTableSortFirst(values, weights);
    assert(rcWeightedMedian(values, weights) == 10);
    assert(table.median == 10);
    assert(table.quantile(0.5) == 10);
    assert(table.quantile!(QuantileAlgo.type2)(nextDown(0.5)) == 5);

    // Exact midpoints on either side of the odd predecessor of 0.5
    // must round to its even neighbors.
    foreach (delta; [2 * u, 6 * u])
    {
        const double[4] tied = [0.5 - delta, 0.5, delta, 1];
        const p = delta == 2 * u ? 0.5 : nextDown(nextDown(0.5));
        assert(rcWeightedQuantile!(QuantileAlgo.type1)(values, tied, p) == 0);
        assert(rcWeightedQuantile!(QuantileAlgo.type1)(values, tied, nextUp(p)) == 10);
        assert(rcWeightedQuantile!(QuantileAlgo.type2)(values, tied, p) == 5);
    }
}

// The first share rounds to the smallest positive double. Multiplying
// that rounded quotient by 1.5 would round the product up to two units.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    const double unit = double.min_normal * double.epsilon;
    const double[2] values = [0, 10], weights = [unit, 1.5];
    const table = rcWeightedQuantileTableSortFirst(values, weights);
    static foreach (algo; [A.type1, A.type2])
    {{
        const expected = algo == A.type1 ? 0 : 5;
        assert(rcWeightedQuantile!algo(values, weights, unit) == expected);
        assert(table.quantile!algo(unit) == expected);
        assert(table.quantile!algo(2 * unit) == 10);
    }}
}

// Move the first inexact addition across the blocks skipped by a single
// query. The extra weight is too small to change any rounded quartile.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextDown, nextUp;
    alias A = QuantileAlgo;
    double[64] values, weights;
    foreach (i, ref value; values) value = i;
    foreach (extra; [1, 16, 47])
    {
        weights[] = 1;
        weights[extra] += double.epsilon;
        const table = rcWeightedQuantileTableSortFirst(values, weights);
        foreach (end; [16, 32, 48])
        {
            const p = end / 64.0;
            const double[3] levels = [nextDown(p), p, nextUp(p)];
            static foreach (algo; [A.type1, A.type2])
            {{
                const double hit = algo == A.type1 ? end - 1 : end - 0.5;
                const double[3] expected = [hit, hit, end];
                real[weightedQuantileScratchLength!algo(64, 64)] scratch;
                double[3] batch;
                weightedQuantileAssumeSortedInto!algo(values, weights, levels, batch, scratch[]);
                assert(batch == expected);
                foreach (i, level; levels)
                {
                    double[1] single;
                    weightedQuantileAssumeSortedInto!algo(values, weights, levels[i .. i + 1], single, scratch[]);
                    assert(single[0] == expected[i]);
                    assert(rcWeightedQuantile!algo(values, weights, level) == expected[i]);
                    assert(table.quantile!algo(level) == expected[i]);
                }
            }}
        }
    }
}

// The two boundaries on either side of row 17 both round to 0.5.
// The lookup must retain the next block to see the collision, which
// disables averaging immediately below the boundary.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextDown;
    double[33] values, weights;
    foreach (i, ref value; values) value = i;
    weights[] = 1;
    weights[16] = 0x1p-50;
    const table = rcWeightedQuantileTableSortFirst(values, weights);
    const p = nextDown(0.5);
    assert(table.quantile!(QuantileAlgo.type2)(p) == 15);
    assert(rcWeightedQuantile!(QuantileAlgo.type2)(values, weights, p) == 15);
    assert(rcWeightedMedian(values, weights) == table.median);
}

// Query precision and the order of equal-value rows must agree across paths.
version(mir_stat_test)
@safe unittest
{
    import std.math: nextDown, nextUp;
    alias A = QuantileAlgo;
    const int[4] values = [1, 2, 2, 3], weights = [1, 3, 3, 3];
    const int[4] shuffled = [2, 1, 3, 2], shuffledWeights = [3, 1, 3, 3];
    const double[4] levels = [nextUp(0.1), 0.1, nextDown(0.1), 0.7];
    const sorted = rcWeightedQuantileTableSortFirst(values, weights);
    auto candidate = tryRcWeightedQuantileTableByPartition(shuffled, shuffledWeights);
    assert(!candidate.isNull);
    static foreach (algo; [A.type1, A.type2])
    {{
        const double[4] expected = algo == A.type1 ? [2.0, 1, 1, 2] : [2.0, 1.5, 1.5, 2.5];
        double[4] output;
        real[weightedQuantileScratchLength!algo(4, 4)] scratch;
        weightedQuantileAssumeSortedInto!algo(values, weights, levels, output, scratch[]);
        assert(output == expected);
        assert(weightedQuantile!algo(shuffled, shuffledWeights, levels) == expected[]);
        foreach (i, p; levels)
        {
            assert(sorted.quantile!algo(p) == expected[i]);
            assert(candidate.get.quantile!algo(p) == expected[i]);
        }
    }}
    // The first isolated boundary double-rounds through x87 real.
    const int[3] small = [3, 1, 2], counts = [900, 115, 1036];
    const double firstBoundary = 0x1.cb53c097c7155p-5;
    auto isolated = tryRcWeightedQuantileTableByPartition(small, counts);
    assert(!isolated.isNull);
    static foreach (algo; [A.type1, A.type2])
    {
        assert(weightedQuantile!algo(small, counts, nextUp(firstBoundary)) == 2);
        assert(isolated.get.quantile!algo(nextUp(firstBoundary)) == 2);
        assert(weightedQuantileSortFirst!algo(small, counts, firstBoundary) ==
            (algo == A.type1 ? 1 : 1.5));
    }
    static if (real.mant_dig > double.mant_dig)
    {
        // The integer batch cannot certify distinct double boundaries.
        // Sorted fallback and retained partitions can inspect the neighbors.
        const ulong heavy = 1UL << 54;
        const ulong[3] largeCounts = [heavy, heavy, 1];
        auto integerTable = tryRcWeightedQuantileTableByPartition(small, largeCounts);
        assert(!integerTable.isNull);
        static foreach (algo; [A.type1, A.type2])
        {
            assert(weightedQuantile!algo(small, largeCounts, 0.5) == 2);
            assert(integerTable.get.quantile!algo(0.5) == 2);
        }
        const double[4] tiny = [1, 0x1p-55, 0x1p-55, 1];
        auto partition = tryRcWeightedQuantileTableByPartition(values, tiny);
        assert(!partition.isNull);
        static foreach (algo; [A.type1, A.type2])
        {
            assert(weightedQuantileAssumeSorted!algo(values, tiny, 0.5) == 2);
            assert(partition.get.quantile!algo(0.5) == 2);
        }
    }
}

// Adding these masses from the right rounds one ulp above the forward total.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced;
    real[3] masses = [real.epsilon / 4, 1, real.epsilon / 2], upper;
    accumulateWeightedQuantileMasses!(WeightInterpretation.relative, QuantileAlgo.harrellDavis)(
        masses[].sliced, 1, upper[].sliced);
    assert(masses[$ - 1] == 1);
    assert(upper[0] == masses[$ - 1]);
}

/++
Compute weighted quantile estimates with GC-allocated scratch and results.

Pass observations first, then weights, followed by probabilities, as in
`weightedQuantile(data, weights, probabilities)`. This matches the data-first
argument order of weighted means and sums.

Use weights to change the probability mass assigned to observations, for example
when reweighting simulated outcomes. $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type1, $(D QuantileAlgo.type1))
returns observed values without interpolation; it is the relative-weight default.
With equal weights, this matches ordinary type 1, not the interpolating type 7
default of $(REF quantile, mir, stat, descriptive, univariate, quantiles, ordinary). Select $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type7, $(D QuantileAlgo.type7))
explicitly when that equal-weight convention is wanted.

Use $(REF frequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency) for counts of repeated observations; its
default algorithm is type7, matching ordinary quantile. For values [0, 10] and
counts [2, 2], frequency type7 gives a first quartile of 0, as for [0, 0, 10, 10].
Relative type7 gives 2.5 because the weights describe emphasis on two rows.

$(H4 Choosing a relative-weight quantile method)

For types 4 through 9, both methods recover the ordinary estimator when all
positive weights are equal. With unequal weights, the same type can give
different estimates depending on how the weights enter the calculation.
Pass $(REF RelativeQuantileMethod, mir, stat, descriptive, univariate, quantiles, paired)
after the type. Both methods return the positive-weight extrema at 0 and 1.

$(BOOKTABLE ,
    $(TR $(TH Method) $(TH When to use it) $(TH What contributes))
    $(TR $(TD Akinshin (default for types 4 through 9))
        $(TD Use when a few large weights should widen the averaging window, for example when reweighting simulations.)
        $(TD Every observation whose probability interval overlaps the window.))
    $(TR $(TD Fractional rank)
        $(TD Use for local interpolation between ranks or to match the positive-weight definition of $(LINK2 https://cran.r-project.org/web/packages/collapse/refman/collapse.html#fquantile, collapse's fquantile).)
        $(TD At most two adjacent observations.))
)

For example, take values [0, 12, 24] with weights [1, 2, 1]. Their cumulative
weights are 1, 3, 4. What is the type 7 estimate at $(TT p = 0.375)?

$(H4 How Akinshin averages over a probability window)

Compute the Kish effective sample size $(TT nEff = (sum w)^2 / sum(w^2)).
More concentrated weights give a smaller effective sample size and a wider
window. Compute the ordinary rank $(TT h = nEff*p + m) using the offset
below, clamp it to [1, nEff], and average over the probability interval
$(TT [(h-1)/nEff, h/nEff]). Each observation contributes in proportion to
the length of its overlap with this window.

Here $(TT nEff = 16/6) and type 7 gives $(TT h = (nEff-1)*p + 1 = 1.625).
The window [0.234375, 0.609375] covers part of the first observation's
interval [0, 0.25] and part of the second [0.25, 0.75]. They account for
1/24 and 23/24 of the window, giving $(TT 0*(1/24) + 12*(23/24) = 11.5).

$(H4 How fractional rank interpolates between neighbors)

Sort positive-weight rows by value, breaking ties by increasing weight.
Find the first row whose cumulative weight reaches $(TT p * totalWeight).
Let $(TT r) be the number of preceding rows plus the fraction of the way
through this row's weight. With equal weights this gives the ordinary
$(TT n*p). Add the offset $(TT m) to get the one-based rank $(TT h = r + m).
Clamp it to the available ranks and interpolate between the adjacent values.

Here the target weight is $(TT 0.375 * 4 = 1.5). It falls a quarter of the
way through the second row, so $(TT r = 1 + (1.5-1)/2 = 1.25). Type 7 gives
$(TT h = 1.25 + (1-0.375) = 1.875). Moving 87.5% of the way from 0 to 12
gives $(TT 10.5).

$(BOOKTABLE ,
    $(TR $(TH Type) $(TH Offset m))
    $(TR $(TD 4) $(TD 0))
    $(TR $(TD 5) $(TD 1/2))
    $(TR $(TD 6) $(TD p))
    $(TR $(TD 7) $(TD 1 - p))
    $(TR $(TD 8) $(TD (1 + p)/3))
    $(TR $(TD 9) $(TD 3/8 + p/4))
)

A tiny positive weight still occupies a rank. For values [0, 10, 100] and
weights [1, w, 1], the type 7 fractional-rank median is 10 for every positive
w. At zero the middle row drops out and the median becomes 50. The Akinshin
median approaches 50 as w tends to zero.

For separately arriving probabilities, $(LREF weightedQuantileTableSortFirst)
prepares the rows once for the chosen method. A single table can answer
queries for any of types 4 through 9.

$(H4 Arguments and results)

An optional result type comes first, followed by the estimator and method. The default
relative quantile and interquartile range use type1. Relative median
and median absolute deviation use type2 by default.

Weights and observations must be one-dimensional arrays or Mir slices of equal
length. Weights must be finite and nonnegative, with at least one positive weight.
Zero-weight observations are ignored, including their values. Positive-weight
values must be finite. Probabilities must be finite and in [0, 1].
These requirements are checked with assertions.

Inputs are never modified. A scalar probability returns a scalar. A probability
array/slice or multiple probabilities returns an owning slice. Omitting
probabilities requests $(TT [0, 0.25, 0.5, 0.75, 1]). For types 1 and 3 the inferred
output type is the unqualified observation type, including integral types.
All other algorithms promote integral observations to double and preserve
floating observation types. An explicit F selects the result type; algorithms
other than types 1 and 3 require a floating-point F.

With relative interpretation, the mathematical result is invariant to positive
rescaling of all weights. Frequency interpretation uses exact cumulative integer counts and the total frequency as sample size.
For probability-weight algorithms, cumulative masses use compensated summation
in $(TT real). Types 1, 2, and trimmed Harrell-Davis scale relative weights by a common power
of two to avoid raw-sum overflow without introducing division roundoff into
otherwise exactly representable weights. When $(TT real) has the precision of
$(TT double) and a prefix sum loses precision, types 1 and 2 retain the
rounding errors in the prefix and total while computing normalized boundaries.
The compensated uniform-window path also uses a power-of-two scale.
Other effective-size calculations divide by the largest weight. For type1 and type2, compare the query with the cumulative mass of each
distinct outcome divided by total mass, rounded to the probability type promoted
to at least double. Type 2 also averages immediately below an isolated boundary
when the ordinary type 2 tolerance reaches it. If adjacent boundaries coincide
in query precision, compare their $(TT real) ratios and average only at equality.
For example, with values [0, 10, 20] and weights [1, $(TT 0x1p-54), 1], both interior
boundaries round to 0.5 in $(TT double). With a 64-bit significand, $(TT real)
distinguishes the boundaries and the median is 10. With a 53-bit significand,
the first boundary matches 0.5 and the median is 5.
Rounding and underflow can affect tiny masses or
probabilities close to a boundary; arbitrary rescaling is not promised to give
bitwise-identical results. Endpoints select the extrema of positive-weight data.
Signed zeros compare equal; the sign of a selected zero is unspecified.

All requested probabilities share one workspace. For types 1 and 2 with
integer-typed relative weights, a scalar or small batch can use partition
selection on unordered rows. If selection declines or exceeds its work
budget, the same workspace is ordered by value, then by weight within ties.
Ordered preparation takes linear time when the rows can be used directly
or reversed. Otherwise it sorts the positive-weight rows.

Use $(LREF weightedQuantileSortFirst) to request ordered preparation or
$(LREF weightedQuantileAssumeSorted) when the input already has that order.

For n observations and k probabilities,
the following bounds include the cost of sorting.
Relative type1 and type2 and the supported frequency algorithms take
$(TT O(n log n + k log n)) time. Harrell-Davis takes
$(TT O(n log n + k*n)) time, including beta CDF evaluations, and reuses effective
sample size and cumulative masses across probabilities. Trimmed Harrell-Davis
adds a bounded interval search per probability and skips excluded intervals.
Use $(D harrellDavisMidpoint) or $(D trimmedHarrellDavisMidpoint) to integrate
smooth intervals with corrected midpoints. Both use direct beta probabilities
for steep or wide intervals and for queries with a small effective sample size.
Fractional-rank types 3 through 9 usually take $(TT O(log n)) per query after preparation.
Type 3 retains unequal raw weights so an ambiguous midpoint can be compared exactly.
Types 4 through 9 retain raw weights when the smallest-to-largest positive weight
ratio is at most $(TT n * real.epsilon) for $(TT n) positive rows. A query that
needs the exact scan takes $(TT O(n)) time and uses bounded stack storage.
Akinshin types 4 through 9 take $(TT O(n log n + k*n)) time, using
arithmetic interval overlaps without beta evaluations or a root search.
All algorithms use $(TT O(n + k)) storage. Scratch storage is needed even for a scalar result.

Harrell-Davis uses independently accumulated lower and upper masses to choose
the smaller beta-function argument, preserving tiny masses when the opposite
boundary rounds to one. It then evaluates coefficients using lower or upper
probability tails to reduce cancellation. Computed negative coefficients are
clipped to zero and the coefficient sum is normalized to correct roundoff.
Values are scaled during accumulation to avoid overflow; roundoff outside the
input range is clamped.
Akinshin types 4 through 9 use compensated interval arithmetic when the smallest
positive weight divided by the largest is less than sqrt(real.epsilon). This
threshold is a dispatch heuristic, not an error bound. Equal positive weights
use ordinary ranks in the query precision. Preparation also selects compensated evaluation when a limiting window edge
is close to an interior cumulative boundary. In that case, two-term cumulative
masses support a bounded search even when the window only approaches the edge. The compensated path retains tiny contributions that separately rounded cumulative masses and effective
sample size can lose. The fallback reuses the sorted workspace and leaves the
quantile definition unchanged. It costs more arithmetic per query; ordinary
weight ratios use the usual path. Normalized weights can still round or underflow,
and two-term arithmetic does not guarantee relative accuracy near every zero.

Arithmetic uses real, whose precision depends on the compiler and platform.
These safeguards do not guarantee uniform accuracy in extreme beta tails.

Params:
    F = explicit result type; inferred from observations when omitted
    algorithm = type1 by default
    method = relative estimation method (automatic by default). Type 3 uses fractional rank. Types 4 through 9 use
        Akinshin by default. Select fractionalRank to interpolate adjacent observations.
See_also:
    $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common), $(LREF rcWeightedQuantile), $(LREF makeWeightedQuantile)
+/
template weightedQuantile(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) && validRelativeQuantileResult!(F, algorithm))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
        probabilities = scalar, array/slice, or variadic probabilities; omitted for quartiles
    +/
    auto weightedQuantile(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.automatic, method)(
            context, weights, data, probabilities);
    }

    /++
    Params:
        rows = paired observations and weights from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1];
            omitted for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar request, otherwise a GC-owned slice in caller
        probability order, as for $(LREF weightedQuantileAssumeSorted).
    +/
    auto weightedQuantile(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedQuantileAssumeSorted!(F, algorithm, method)(rows, probabilities);
    }

}

/// ditto
template weightedQuantile(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
        probabilities = scalar, array/slice, or variadic probabilities; omitted for quartiles
    +/
    auto weightedQuantile(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        alias F = WeightedQuantileResult!(Data, algorithm);
        QuantileContext context;
        return dispatchWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.automatic, method)(
            context, weights, data, probabilities);
    }

    /++
    Params:
        rows = paired observations and weights from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1];
            omitted for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar request, otherwise a GC-owned slice in caller
        probability order, as for $(LREF weightedQuantileAssumeSorted).
    +/
    auto weightedQuantile(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedQuantileAssumeSorted!(algorithm, method)(rows, probabilities);
    }

}

/// Select an observed value using cumulative weights, without interpolation.
version(mir_stat_test)
@safe pure nothrow
unittest
{

    const int[3] values = [0, 10, 20];
    const int[3] weights = [1, 2, 1];
    // Sorted cumulative weights are 1, 3, 4. Half the total is 2,
    // so the median is the first observation whose cumulative weight reaches 2.
    auto rcMedian = weightedQuantile(values, weights, 0.5);
    static assert(is(typeof(rcMedian) == int));
    assert(rcMedian == 10);
    // At an exact boundary, select the observation on that boundary.
    assert(weightedQuantile(values, weights, 0.25) == 0);
    assert(weightedQuantile(values, weights) == [0, 0, 10, 10, 20]);
}

/// Compare the two type 7 estimates for the same relative weights.
version(mir_stat_test)
@safe pure nothrow unittest
{
    import mir.math.common: approxEqual;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const int[3] values = [0, 12, 24];
    const int[3] weights = [1, 2, 1];
    const window = weightedQuantile!(A.type7)(values, weights, 0.375);
    const rank = weightedQuantile!(A.type7, M.fractionalRank)(values, weights, 0.375);
    assert(window.approxEqual(11.5));
    assert(rank == 10.5);
}

/// A tiny positive weight still occupies a rank until it becomes zero.
version(mir_stat_test)
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const int[3] values = [0, 10, 100];
    double[3] weights = [1, 0x1p-10, 1];
    alias rank = weightedQuantile!(A.type7, M.fractionalRank);
    alias window = weightedQuantile!(A.type7);
    assert(rank(values, weights, 0.5) == 10);
    const estimate = window(values, weights, 0.5);
    assert(estimate > 49.9 && estimate < 50);
    weights[1] = 0;
    assert(rank(values, weights, 0.5) == 50);
    assert(window(values, weights, 0.5) == 50);
}

/// Zero weights exclude observations, including from the minimum and maximum.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    const double[5] values = [double.nan, -100, 10, 20, 100];
    const int[5] weights = [0, 0, 1, 1, 0];
    // Only 10 and 20 participate. A zero-weight NaN is ignored too;
    // a NaN with positive weight would violate the input requirements.
    assert(weightedQuantile(values, weights, 0.0, 0.5, 1.0) == [10.0, 10, 20]);
}

/// Increasing an outcome's probability mass moves the median toward it.
/// Harrell-Davis optionally smooths across outcomes instead of selecting one.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    const int[4] values = [0, 10, 20, 30];
    const double[4] equal = [1, 1, 1, 1];
    const double[4] reweighted = [1, 1, 1, 97];
    assert(weightedQuantile(values, equal, 0.5) == 10);
    assert(weightedQuantile(values, reweighted, 0.5) == 30);
    assert(weightedQuantile(values, reweighted) == [0, 30, 30, 30, 30]);
    import mir.math.common: approxEqual;
    auto smooth = weightedQuantile!(QuantileAlgo.harrellDavis)(values, reweighted, 0.5);
    static assert(is(typeof(smooth) == double));
    assert(smooth.approxEqual(29.450762222351227));
}

// Increasing an observation cannot lower its estimate, even when its weight
// is small enough for adjacent beta evaluations to round in reverse order.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    const real[3] weights = [3, 0x1p-60L, 20];
    const real[3] before = [-2, -1.5L, 1];
    const real[3] after = [-2, 0, 1];
    alias hd = weightedQuantile!(real, QuantileAlgo.harrellDavis);
    assert(hd(before, weights, 0.31L) <= hd(after, weights, 0.31L));
}

/// Trimmed smoothing can exclude extreme outcomes from a central estimate.
/// The same outlier can still contribute to quantiles near the upper tail.
version(mir_stat_test)
@safe pure nothrow
unittest
{

    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    const double[4] values = [1, 2, 3, 10000];
    const double[4] weights = [1, 4, 4, 1];
    auto rcMedian = weightedQuantile!(QuantileAlgo.trimmedHarrellDavis)(
        values[].sliced, weights[].sliced, 0.5);
    assert(rcMedian.approxEqual(2.5));
    assert(weightedQuantile(values, weights, 0.5) == 2);
    auto smooth = weightedQuantile!(QuantileAlgo.harrellDavis)(values, weights, 0.5);
    assert(smooth.approxEqual(292.59361886338557));
}

/// Types 7 and 8 recover the corresponding ordinary quantiles with equal weights.
/// Reweighting simulated outcomes changes the estimated quartiles.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    const int[4] values = [0, 10, 20, 30];
    const int[4] equal = [1, 1, 1, 1], weights = [1, 1, 1, 7];
    auto q7 = weightedQuantile!(QuantileAlgo.type7)(values, equal, 0.25);
    auto q8 = weightedQuantile!(QuantileAlgo.type8)(values, equal, 0.25);
    assert(q7.approxEqual(7.5));
    assert(q8.approxEqual(25.0 / 6));
    auto reweighted = weightedQuantile!(QuantileAlgo.type7)(
        values[].sliced, weights[].sliced, [0.25, 0.5, 0.75]);
    assert(reweighted[0].approxEqual(25.0));
    assert(reweighted[1].approxEqual(375.0 / 13));
    assert(reweighted[2].approxEqual(30.0));
}

/// Averaging gives the midpoint when half the weight lies on either side.
/// A cumulative boundary inside tied observations still returns their value.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    const int[4] values = [0, 0, 10, 20], weights = [1, 1, 1, 1];
    auto q = weightedQuantile!(QuantileAlgo.type2)(
        values, weights, [0.25, 0.5, 0.75]);
    assert(q == [0.0, 5.0, 15.0]);
    assert(weightedQuantile(values, weights, 0.5) == 0);
}

/// Select what the weights mean separately from the interpolation convention.
@safe pure nothrow unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : frequencyQuantile;

    alias Q = QuantileAlgo;
    int[2] values = [0, 10], counts = [2, 2];
    // Counts represent [0, 0, 10, 10]. Type 7 selects ranks in that sample.
    assert(frequencyQuantile!(Q.type7)(values, counts, 0.25) == 0);
    assert(frequencyQuantile!(double, Q.type7)(values, counts, 0.25) == 0);
    assert(frequencyQuantile(values, counts, 0.25) == 0);
    // Relative weights instead give equal emphasis to two observations.
    assert(weightedQuantile!(Q.type7)(values, counts, 0.25) == 2.5);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const int[5] x = [0, 10, 20, 30, 40];
    const real[5] w = [1, 0x1p-80L, 0x1p-200L, 0x1p-80L, 1];
    const double[3] levels = [nextDown(0.5), 0.5, nextUp(0.5)];
    real[10] scratch;
    double[3] output;
    static foreach (algorithm; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
    {{
        weightedQuantileAssumeSortedInto!(algorithm, M.fractionalRank)(x, w, levels, output, scratch);
        // The exact fractional rank is 2.5. All offsets except type 4 are 0.5.
        assert(output[1] == (algorithm == A.type4 ? 15 : 20));
        assert(output[0] < output[1] && output[1] < output[2]);
    }}
}

// Keep the high weight bits and round the exact interpolation ratio once.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : ldexp, nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const real step = 0.5L - nextDown(0.5L);
    const real[3] values = [0, 1, 2];
    real[3] weights = [1, nextDown(0.5L), step];
    alias type4 = rcWeightedQuantile!(real, A.type4, M.fractionalRank);
    assert(type4(values, weights, 0.75L) == nextUp(0.25L));

    // At p = 0.5 the middle-row fraction straddles the rounding midpoint
    // above 0.25 as the last tiny mass moves through the first one.
    const real tiny = ldexp(1.0L, -3 * real.mant_dig);
    const real[5] ordered = [-1, 0, 1, 2, 3];
    real[5] aroundTie = [tiny, 0.75L, 1, nextUp(0.25L), tiny];
    foreach (last; [tiny / 2, tiny, tiny * 2])
    {
        aroundTie[$ - 1] = last;
        assert(type4(ordered, aroundTie, 0.5L) ==
            (last > tiny ? nextUp(0.25L) : 0.25L));
    }

    // The exact type 7 fraction is p * (weights[1] + weights[2]).
    // At half of one or three subnormal units, ties round to the even unit.
    alias type7 = rcWeightedQuantile!(real, A.type7, M.fractionalRank);
    const unit = nextUp(0.0L);
    foreach (last; [step / 2, step, 2 * step])
    {
        weights[2] = last;
        assert(type7(values, weights, unit) == (last > step ? unit : 0));
        assert(type7(values, weights, 3 * unit) == (last < step ? unit : 2 * unit));
    }
}

// Adding a positive mass far below one ulp must preserve the indexed
// interior estimates as well as the ambiguous central probability.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const real[5] weights = [1, 1, 0x1p-200L, 1, 1];
    const int[5] x = [0, 10, 20, 30, 40];
    const double[3] levels = [0.1875, 0.5, 0.8125];
    real[10] scratch;
    double[3] result;
    weightedQuantileAssumeSortedInto!(A.type7, M.fractionalRank)(x, weights, levels, result, scratch);
    assert(result == [5.625, 20, 34.375]);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const long[4] x = [long.max - 20, 0, long.max - 10, long.max];
    const int[4] w = [1, 0, 2, 1];
    const double[8] levels = [0, nextDown(0.5), 0.5, nextUp(0.5),
        nextDown(0.875), 0.875, nextUp(0.875), 1];
    const long[8] expected = [x[0], x[0], x[2], x[2], x[2], x[2], x[3], x[3]];
    auto rows = assumeWeightedSorted(x[], w[]);
    real[weightedQuantileScratchLength!(A.type3)(4, 3)] scratch;
    long[8] results;
    weightedQuantileAssumeSortedInto!(A.type3, M.fractionalRank)(rows, levels, results, scratch);
    assert(results == expected);
    const int[4] scaled = [13, 0, 26, 13];
    foreach (i, p; levels)
        assert(rcWeightedQuantile!(A.type3)(x, scaled, p) == expected[i]);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    enum a = QuantileAlgo.type3;
    const ulong large = 1UL << 53;
    const int[2] values = [10, 20];
    const double[1] levels = [0.75];
    int[1] output;
    real[weightedQuantileScratchLength!a(5, 2)] scratch;
    foreach (lowFirst; [false, true])
    {
        ulong[2] weights = [large + !lowFirst, large + lowFirst];
        const expected = lowFirst ? 20 : 10;
        assert(rcWeightedQuantile!a(values, weights, levels[0]) == expected);
        int[5] sparse = [9, 10, 13, 20, 0];
        ulong[5] masses = [0, weights[0], 0, weights[1], 0];
        weightedQuantileAssumeSortedInto!a(sparse, masses, levels, output, scratch);
        assert(output[0] == expected);
        weightedQuantileSortFirstInto!a(sparse, masses, levels, output, scratch);
        assert(output[0] == expected);
    }
    // The midpoint is exact, but the total exceeds ulong.max.
    const ulong edge = (1UL << 62) + 1;
    const ulong[3] wide = [edge, 2 * edge + 1, edge];
    const int[3] x = [10, 20, 30];
    const double[1] half = [0.5];
    assert(rcWeightedQuantile!a(x, wide, half[0]) == 20);
    real[weightedQuantileScratchLength!a(3, 3)] tieScratch;
    weightedQuantileAssumeSortedInto!a(x, wide, half, output, tieScratch);
    assert(output[0] == 20);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    enum a = QuantileAlgo.type3;
    const long[3] x = [long.max - 2, long.max - 1, long.max];
    const int[3] weights = [1, 2, 1];
    assert(rcWeightedInterquartileRange!a(x, weights) == 1);
    const long[3] wide = [0, long.max - 1, long.max];
    const int[3] rightHeavy = [1, 1, 2];
    assert(rcWeightedMedianAbsoluteDeviation!a(wide, rightHeavy) == 1);
}

/++ Compute weighted quantiles by ordering positive-weight rows in private storage.
Observations and weights are preserved. Already ordered rows can be used directly
after copying. Rows are ordered by observation, then by raw weight within ties.
Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = optional result type, inferred as for $(LREF weightedQuantile)
    algorithm = weighted estimator, default type1
    data = one-dimensional observations with finite positive-weight values.
        A default ascending Phobos SortedRange orders only the observations.
    weights = aligned finite nonnegative weights with at least one positive weight.
    probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
        Omit for the minimum, quartiles, and maximum.
Returns:
    A scalar for a scalar probability, otherwise a GC-owned slice in caller probability order.
    Endpoints select the minimum and maximum positive-weight observations.
+/
template weightedQuantileSortFirst(F = void, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (is(F == void) || validRelativeQuantileResult!(F, algorithm)))
{
    /// ditto
    auto weightedQuantileSortFirst(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.sortFirst, method)(context, data, weights, probabilities);
    }

    /++ Query an ordered pair constructed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and aligned weights ordered by observation, then raw weight within ties
        probabilities = probabilities in the same forms as the two-input overload
    Returns:
        A scalar for a scalar probability, otherwise a GC-owned slice in caller probability order.
    +/
    auto weightedQuantileSortFirst(Rows, P...)(
        scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        static if (is(F == void))
            alias query = .weightedQuantileAssumeSorted!(algorithm, method);
        else
            alias query = .weightedQuantileAssumeSorted!(F, algorithm, method);
        return query(rows, probabilities);
    }
}

/// ditto
template weightedQuantileSortFirst(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
{
    alias weightedQuantileSortFirst = .weightedQuantileSortFirst!(void, algorithm, method);
}

/// Query an unordered batch without modifying observations or weights.
version(mir_stat_test) @safe unittest
{
    int[3] data = [9, 2, 5], weights = [1, 2, 1];
    assert(weightedQuantileSortFirst(data, weights, 0.75, 0.25) == [5, 2]);
    assert(data == [9, 2, 5] && weights == [1, 2, 1]);
}

/++ Compute weighted quantiles by ordering positive-weight rows in private storage.
Observations and weights are preserved. Already ordered rows can be used directly
after copying. Rows are ordered by observation, then by raw weight within ties.
Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = optional result type, inferred as for $(LREF weightedQuantile)
    algorithm = weighted estimator, default type1
    data = one-dimensional observations with finite positive-weight values.
        A default ascending Phobos SortedRange orders only the observations.
    weights = aligned finite nonnegative weights with at least one positive weight.
    probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
        Omit for the minimum, quartiles, and maximum.
Returns:
    A scalar for a scalar probability, otherwise a reference-counted slice in caller probability order.
    Endpoints select the minimum and maximum positive-weight observations.
+/
template rcWeightedQuantileSortFirst(F = void, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (is(F == void) || validRelativeQuantileResult!(F, algorithm)))
{
    /// ditto
    auto rcWeightedQuantileSortFirst(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.sortFirst, method)(context, data, weights, probabilities);
    }

    /++ Query an ordered pair constructed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and aligned weights ordered by observation, then raw weight within ties
        probabilities = probabilities in the same forms as the two-input overload
    Returns:
        A scalar for a scalar probability, otherwise a reference-counted slice in caller probability order.
    +/
    auto rcWeightedQuantileSortFirst(Rows, P...)(
        scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        static if (is(F == void))
            alias query = .rcWeightedQuantileAssumeSorted!(algorithm, method);
        else
            alias query = .rcWeightedQuantileAssumeSorted!(F, algorithm, method);
        return query(rows, probabilities);
    }
}

/// ditto
template rcWeightedQuantileSortFirst(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
{
    alias rcWeightedQuantileSortFirst = .rcWeightedQuantileSortFirst!(void, algorithm, method);
}

/++ Compute weighted quantiles by ordering positive-weight rows in private storage.
Observations and weights are preserved. Already ordered rows can be used directly
after copying. Rows are ordered by observation, then by raw weight within ties.
Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = optional result type, inferred as for $(LREF weightedQuantile)
    algorithm = weighted estimator, default type1
    allocator = allocator for positive-weight scratch and batch output
    data = one-dimensional observations with finite positive-weight values.
        A default ascending Phobos SortedRange orders only the observations.
    weights = aligned finite nonnegative weights with at least one positive weight.
    probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
        Omit for the minimum, quartiles, and maximum.
Returns:
    A scalar for a scalar probability, otherwise a custom-allocated slice in caller probability order.
    Endpoints select the minimum and maximum positive-weight observations. Dispose the result field with allocator.
+/
template makeWeightedQuantileSortFirst(F = void, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (is(F == void) || validRelativeQuantileResult!(F, algorithm)))
{
    /// ditto
    auto makeWeightedQuantileSortFirst(Allocator, Data, Weights, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.sortFirst, method)(allocator, data, weights, probabilities);
    }

    /++ Query an ordered pair constructed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        allocator = allocator for scratch and batch output
        rows = observations and aligned weights ordered by observation, then raw weight within ties
        probabilities = probabilities in the same forms as the two-input overload
    Returns:
        A scalar for a scalar probability, otherwise a custom-allocated slice in caller probability order.
    +/
    auto makeWeightedQuantileSortFirst(Allocator, Rows, P...)(
        auto ref Allocator allocator, scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        static if (is(F == void))
            alias query = .makeWeightedQuantileAssumeSorted!(algorithm, method);
        else
            alias query = .makeWeightedQuantileAssumeSorted!(F, algorithm, method);
        return query(allocator, rows, probabilities);
    }
}

/// ditto
template makeWeightedQuantileSortFirst(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
{
    alias makeWeightedQuantileSortFirst = .makeWeightedQuantileSortFirst!(void, algorithm, method);
}

/// Release a custom-allocated batch with the allocator that produced it.
version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    const int[3] values = [4, 1, 2], weights = [1, 1, 1];
    auto result = makeWeightedQuantileSortFirst!(float, QuantileAlgo.type1)(
        Mallocator.instance, values, weights, 0.0, 1.0);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [1.0f, 4.0f]);
    const int[3] ordered = [1, 2, 4];
    auto rows = assumeWeightedSorted(ordered[], weights[]);
    auto batch = makeWeightedQuantileSortFirst(Mallocator.instance, rows, 1.0, 0.5);
    scope(exit) Mallocator.instance.dispose(batch.field);
    static assert(is(typeof(batch[0]) == int));
    assert(batch == [4, 2]);
}

version(mir_stat_test) @system unittest
{
    import std.exception : assertThrown;
    QuantileTestAllocator!true allocator;
    allocator.failAt = 2;
    assertThrown!Exception(makeWeightedQuantileSortFirst(allocator, [4, 1, 2], [1, 1, 1], 0.0, 1.0));
    assert(allocator.allocations == 2 && allocator.releases == 1);
}

/++
Compute weighted quantiles for observations in ascending order. Rows with zero
weight are ignored. Among the remaining rows, weights must be nondecreasing
within each group of equal observations. The workspace is accumulated directly
in input order using the numerical conventions of $(LREF weightedQuantile),
including its signed-zero convention. A Phobos SortedRange describes the value
order alone; the caller also guarantees the weight order within ties.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = optional numeric result type. Defaults to the observation type for
        types 1 and 3. Other estimators promote integral observations to double and preserve floating-point types.
    algorithm = weighted estimator, default type1
    data = one-dimensional array or Mir slice. Positive-weight observations
        must be finite and ascending. A default ascending Phobos SortedRange
        over either input form is also accepted.
    weights = one-dimensional weights aligned with data, finite and nonnegative,
        with at least one positive weight. Positive weights on equal values must
        be nondecreasing.
    probabilities = scalar, array/slice, or variadic probabilities in [0, 1].
        Omit for the minimum, quartiles, and maximum.

Returns:
    A scalar for a scalar probability, otherwise a GC-owned slice with one
    result per requested probability in caller order. Endpoints select the
    minimum and maximum positive-weight observations.
+/
template weightedQuantileAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && !is(F == void) && validRelativeQuantileMethod!(algorithm, method) &&
        validRelativeQuantileResult!(F, algorithm))
{
    /// ditto
    auto weightedQuantileAssumeSorted(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.assumeSorted, method)(
            context, data, weights, probabilities);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        rows = ordered observations and aligned weights borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1];
            omit for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar probability, otherwise a GC-owned slice
        in caller probability order.
    +/
    auto weightedQuantileAssumeSorted(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedQuantileAssumeSorted!(F, algorithm, method)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template weightedQuantileAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto weightedQuantileAssumeSorted(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(void, WeightInterpretation.relative, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.assumeSorted, method)(
            context, data, weights, probabilities);
    }

    /// ditto
    auto weightedQuantileAssumeSorted(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .weightedQuantileAssumeSorted!(algorithm, method)(rows.values, rows.weights, probabilities);
    }
}

/// Within the tied value 2, weights increase. At the next value the weight may decrease.
version(mir_stat_test) @safe unittest
{
    const int[4] values = [1, 2, 2, 5], weights = [1, 3, 7, 2];
    assert(weightedQuantileAssumeSorted(values, weights, 0.5) == 2);
    auto rows = assumeWeightedSorted(values[], weights[]);
    assert(weightedQuantileAssumeSorted(rows, 0.5) == 2);
}

version(mir_stat_test) @safe unittest
{
    const int[4] weights = [1, 1, 1, 1];
    const double[3] probabilities = [0, 0.5, 1];
    foreach (first; [-0.0, 0.0])
    {
        const double[4] values = [-1, first, -first, 1];
        auto actual = weightedQuantileAssumeSorted(values, weights, probabilities);
        auto expected = weightedQuantile(values, weights, probabilities);
        assert(actual == expected);
        assert(actual[1] == 0);
    }
}

version(mir_stat_test)
@system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    const double[5] values = [-0.0, +0.0, -7, 2, 2];
    const int[5] weights = [1, 2, 0, 3, 4];
    const double[3] levels = [0, 0.5, 1];
    auto actual = weightedQuantileAssumeSorted(values, weights, levels);
    auto expected = weightedQuantile(values, weights, levels);
    foreach (i; 0 .. levels.length) assert(actual[i] == expected[i]);
    const int[5] unordered = [2, 1, 0, 3, 4];
    assertThrown!AssertError(weightedQuantileAssumeSorted(values, unordered, 0.5));
}

/++ Size caller-owned numeric scratch for $(LREF weightedQuantileAssumeSortedInto).

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    algorithm = estimator, default type1
    rows = total number of observation rows
    positiveRows = number of rows with positive weight, when known

Returns:
    Required number of elements for the given counts, or a sufficient capacity for
    any distribution of zero weights when positiveRows is omitted.

Throws:
    $(D OutOfMemoryError) if the required element count exceeds $(D size_t.max).
+/
template weightedQuantileScratchLength(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    size_t weightedQuantileScratchLength(size_t rows, size_t positiveRows) @safe pure nothrow @nogc
    {
        return quantileScratchLengthImpl!(WeightInterpretation.relative, algorithm)(rows, positiveRows);
    }

    /// ditto
    size_t weightedQuantileScratchLength(size_t rows) @safe pure nothrow @nogc
    {
        return quantileScratchLengthImpl!(WeightInterpretation.relative, algorithm)(rows);
    }
}

version(mir_stat_test) @system unittest
{
    import core.exception : OutOfMemoryError;
    import std.exception : assertThrown;
    alias required = weightedQuantileScratchLength!(QuantileAlgo.type8);
    assert(required(0) == 0);
    const limit = size_t.max / 2;
    assert(required(limit, limit) == 2 * limit);
    assertThrown!OutOfMemoryError(required(limit + 1, limit + 1));
    assertThrown!OutOfMemoryError(required(limit + 1));
}

// Exercise sparse source indices beyond the exact integer range of real
// using a lazy observation range and scratch for just two positive rows.
version(mir_stat_test) static if (real.mant_dig < size_t.sizeof * 8)
@safe pure nothrow @nogc unittest
{
    import std.range : iota;
    const size_t highRow = (1UL << real.mant_dig) + 1;
    const rows = highRow + 1;
    auto values = iota(size_t(0), rows);
    real[6] scratch;
    assert(weightedQuantileScratchLength(rows, 2) == scratch.length);
    auto workspace = BorrowedWeightedRows!(typeof(values), real, false)(
        values, scratch[0 .. 2], scratch[2 .. $]);
    workspace.recordSourceRow(0, 3);
    workspace.recordSourceRow(1, highRow);
    assert(workspace[0].value == 3);
    assert(workspace[1].value == highRow);
}

/++ Sort aligned observations and weights in place and write a batch of weighted quantiles.
Positive-weight rows are placed first, ordered by observation and then by raw weight within ties.
Zero-weight rows follow in unspecified order. Each observation stays paired with its weight.
All five storage regions must be mutually disjoint, and each writable view must have distinct elements.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    algorithm = estimator, default type1
    data = writable one-dimensional observations. Positive-weight observations must be finite.
    weights = aligned writable finite nonnegative weights with at least one positive weight.
    probabilities = one-dimensional floating-point probabilities in [0, 1]
    output = writable one-dimensional destination with one element per probability.
        Its element type determines result precision and must be floating-point for interpolation.
    scratch = writable real array.
        For k positive rows, weightedQuantileScratchLength!algorithm(k, k)
        gives the exact length. Use the total row count for both arguments for an upper bound.

Returns:
    Quantiles are written to output in caller probability order, including repeated requests.
    Endpoints select the positive-weight extrema. Signed zeros compare equal as for $(LREF weightedQuantile).
    Unused scratch elements are untouched.
+/
template weightedQuantileSortFirstInto(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    void weightedQuantileSortFirstInto(Data, Weights, P, Output)(scope auto ref Data data,
        scope auto ref Weights weights, scope auto ref P probabilities, scope auto ref Output output,
        scope real[] scratch)
    {
        weightedQuantileIntoImpl!(WeightInterpretation.relative, algorithm, true, method)(data, weights, probabilities, output, scratch);
    }
}

/// Sort observations and weights together and write results in probability order.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[4] data = [7, 90, 2, 2], weights = [1, 0, 3, 1];
    const double[3] levels = [1, 0.5, 1];
    int[3] output;
    real[3] scratch;
    weightedQuantileSortFirstInto(data, weights, levels, output, scratch);
    assert(data == [2, 2, 7, 90] && weights == [1, 3, 1, 0]);
    assert(output == [7, 2, 7]);
}

/// Preserve the original pairs by sorting copies. Size scratch from the row
/// count so the same buffers can be reused without counting positive weights.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : frequencyQuantileScratchLength, frequencyQuantileSortFirstInto;

    const int[4] data = [8, 99, 2, 4], weights = [1, 0, 1, 2];
    const double[2] levels = [0.75, 0.25];
    enum n = data.length;
    int[n] dataWork, weightWork;
    double[levels.length] output;

    // Relative weights default to inverse CDF.
    real[weightedQuantileScratchLength(n, n)] relativeScratch;
    dataWork[] = data[];
    weightWork[] = weights[];
    weightedQuantileSortFirstInto(dataWork, weightWork, levels, output, relativeScratch);
    assert(output == [4.0, 2.0]);

    // Frequency counts represent the sample [2, 4, 4, 8]. Type 7 interpolates.
    ulong[frequencyQuantileScratchLength(n, n)] frequencyScratch;
    dataWork[] = data[];
    weightWork[] = weights[];
    frequencyQuantileSortFirstInto(dataWork, weightWork, levels, output, frequencyScratch);
    assert(output == [5.0, 3.5]);
}

version(mir_stat_test) @system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    alias algo = QuantileAlgo;
    int[7] data = [1, 2, 9, 8, 4, 7, 5], weights = [0, 0, 1, 0, 2, 0, 3];
    const original = data, originalWeights = weights;
    const double[3] levels = [0.8, 0.25, 0.8];
    double[3] output;
    real[6] scratch;
    assertThrown!AssertError(weightedQuantileSortFirstInto!(algo.type8)(
        data, weights, levels, output, scratch[0 .. 5]));
    assert(data == original && weights == originalWeights);
    assertThrown!AssertError(weightedQuantileSortFirstInto!(algo.type8)(
        data, weights, levels, output[0 .. 2], scratch));
    assert(data == original && weights == originalWeights);
    auto expected = weightedQuantileSortFirst!(algo.type8)(data, weights, levels);
    weightedQuantileSortFirstInto!(algo.type8)(data, weights, levels, output, scratch);
    assert(output[] == expected);
    assert(data[0 .. 3] == [4, 5, 9] && weights == [2, 3, 1, 0, 0, 0, 0]);
    import mir.ndslice.slice : sliced;
    import mir.ndslice.sorting : sort;
    sort(data[3 .. $].sliced);
    assert(data[3 .. $] == [1, 2, 7, 8]);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    // The positive rows are already ordered, even with a zero-weight row between them.
    int[3] data = [2, 99, 2], weights = [1, 0, 3];
    const double[1] levels = [0.5];
    int[1] output;
    real[2] scratch;
    weightedQuantileSortFirstInto(data, weights, levels, output, scratch);
    assert(data == [2, 2, 99] && weights == [1, 3, 0]);
    assert(output[0] == 2);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    // These adjacent ulong weights coincide when converted to a 53-bit real.
    enum ulong low = 1UL << 53;
    enum ulong high = low + 1;
    const double[1] levels = [0.5];
    int[1] output;
    real[4] scratch;

    int[2] tied = [3, 3];
    ulong[2] tiedWeights = [high, low];
    weightedQuantileSortFirstInto(tied, tiedWeights, levels, output, scratch);
    assert(tiedWeights == [low, high]);
    assert(output[0] == 3);

    int[4] mixed = [4, 3, 3, 5];
    ulong[4] mixedWeights = [1, high, low, 2];
    weightedQuantileSortFirstInto(mixed, mixedWeights, levels, output, scratch);
    assert(mixed == [3, 3, 4, 5]);
    assert(mixedWeights == [low, high, 1, 2]);
    assert(output[0] == 3);
}

/++ Compute sorted weighted quantiles in caller storage without allocating.
Uses the ordering and numerical conventions of $(LREF weightedQuantileAssumeSorted).
Scratch and output must be disjoint from each other and from all inputs.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    algorithm = estimator, default type1
    data = one-dimensional array or Mir slice, optionally wrapped in a default ascending
        Phobos SortedRange. Positive-weight observations must be finite and ascending.
    weights = aligned finite nonnegative weights, including at least one positive weight.
        Positive weights within each group of equal observations must be nondecreasing.
    probabilities = one-dimensional floating-point probabilities in [0, 1]
    output = writable one-dimensional array or slice with one element per probability.
        Its element type determines result precision and must be floating-point for interpolation.
    scratch = writable real array,
        sized with $(LREF weightedQuantileScratchLength). It holds temporary weights and,
        when more than two weights are zero, source row indices. Observations are borrowed.

Returns:
    Results are written to output in probability order. Endpoints select the minimum
    and maximum positive-weight observations. Unused scratch elements are untouched.
+/
template weightedQuantileAssumeSortedInto(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    void weightedQuantileAssumeSortedInto(Data, Weights, P, Output)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities,
        scope auto ref Output output, scope real[] scratch)
    {
        assumeSortedQuantilesIntoImpl!(WeightInterpretation.relative, algorithm, method)(data, weights, probabilities, output, scratch);
    }

    /++ Write weighted quantiles from an ordered observation/weight pair.
    Output and scratch must be disjoint from each other and from the observations,
    weights, and probabilities.

    Params:
        rows = ordered observations and aligned weights borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = one-dimensional batch of probabilities in [0, 1]
        output = caller-provided destination with one element per probability, in caller order
        scratch = caller-provided workspace sized with $(LREF weightedQuantileScratchLength)
    Returns:
        Results are written to output as for the two-input overload.
    +/
    void weightedQuantileAssumeSortedInto(Rows, P, Output)(scope auto ref Rows rows,
        scope auto ref P probabilities, scope auto ref Output output, scope real[] scratch)
        if (isSortedWeightedObservations!Rows)
    {
        .weightedQuantileAssumeSortedInto!(algorithm, method)(
            rows.values, rows.weights, probabilities, output, scratch);
    }
}

/// For three positive relative weights, three running totals suffice.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const int[3] values = [10, 20, 30], weights = [1, 3, 2];
    const double[3] levels = [1, 0.5, 0];
    int[3] output;
    real[3] scratch;
    weightedQuantileAssumeSortedInto(values, weights, levels, output, scratch);
    assert(output == [30, 20, 10]);
    auto rows = assumeWeightedSorted(values[], weights[]);
    output[] = -1;
    weightedQuantileAssumeSortedInto(rows, levels, output, scratch);
    assert(output == [30, 20, 10]);
}

version(mir_stat_test) @safe unittest
{
    import mir.ndslice : sliced, stride;
    import std.range : assumeSorted;
    enum algorithm = QuantileAlgo.type8;
    const double[8] data = [0, 99, 2, 99, 2, 99, 5, 99];
    const double[4] levels = [1, 0.25, 0, 0.25];
    auto values = assumeSorted(data[].sliced.stride(2));
    double[4] weights = [1, 1, 3, 2];
    enum needed = weightedQuantileScratchLength!algorithm(4, 4);
    static assert(weightedQuantileScratchLength!algorithm(4) == 8);
    real[needed + 1] scratch;
    scratch[needed] = 123;
    double[8] storage = -1;
    auto output = storage[].sliced.stride(2);
    foreach (smallest; [1.0, 1e-30])
    {
        weights[0] = smallest;
        weightedQuantileAssumeSortedInto!algorithm(values, weights, levels, output, scratch[]);
        auto expected = weightedQuantileAssumeSorted!algorithm(values, weights, levels);
        foreach (i; 0 .. levels.length)
        {
            assert(output[i] is expected[i]);
            assert(storage[2 * i + 1] == -1);
        }
        assert(scratch[needed] == 123);
    }
}

// Count only query-time reads, independently of assertion-enabled validation.
version(mir_stat_test) @safe unittest
{
    import mir.ndslice : sliced, map;
    static size_t reads;
    static int observe(int value) { ++reads; return value; }

    int[64] data, weights = 1;
    foreach (i, ref value; data) value = cast(int) i;
    auto values = data[].sliced.map!observe;
    const double[1] levels = [0.5];
    int[1] output;
    real[64] scratch;
    reads = 0;
    weightedQuantileAssumeSortedInto(values, weights, levels[0 .. 0], output[0 .. 0], scratch);
    const preparationReads = reads;
    reads = 0;
    weightedQuantileAssumeSortedInto(values, weights, levels, output, scratch);
    assert(reads == preparationReads + 1);
    assert(output[0] == 31);
}

// Exercise every placement of zero, one, or two skipped rows using exact scratch.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    enum algorithm = QuantileAlgo.type1;
    alias required = weightedQuantileScratchLength!algorithm;
    const int[8] values = [10, 20, 30, 40, 50, 60, 70, 80];
    static assert(required(8, 5) == 10 && required(8) == 10);
    foreach (first; 0 .. values.length + 1)
        foreach (second; first .. values.length + 1)
        {
            int[8] weights, expected, output;
            double[8] levels;
            real[8] scratch;
            size_t count;
            foreach (i, value; values)
                if (i != first && i != second)
                {
                    weights[i] = 1;
                    expected[count++] = value;
                }
            foreach (i; 0 .. count)
                levels[i] = (i + 0.5) / count;
            levels[0] = 0;
            levels[count - 1] = 1;
            assert(required(values.length, count) == count);
            weightedQuantileAssumeSortedInto!algorithm(values, weights,
                levels[0 .. count], output[0 .. count], scratch[0 .. count]);
            assert(output[0 .. count] == expected[0 .. count]);
        }
}

version(mir_stat_test) @system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    const int[2] values = [1, 2], weights = [1, 1];
    const double[1] level = [0.5];
    int[1] output = [-1];
    real[2] scratch;
    static assert(!__traits(compiles, weightedQuantileAssumeSortedInto(values, weights, level, output, output[])));
    assertThrown!AssertError(weightedQuantileAssumeSortedInto(values, weights, level, output, scratch[0 .. 1]));
    assertThrown!AssertError(weightedQuantileAssumeSortedInto(values, weights, level, output[0 .. 0], scratch[]));
    assert(output[0] == -1);
}

// Same-typed inputs must be interpreted as observations first in every API.
// Mallocator deallocation makes the custom-allocation calls @system.
version(mir_stat_test)
@system pure nothrow
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;

    const double[3] data = [2, 10, 20], weights = [1, 1, 8];
    // The cumulative masses are 1, 2, 10: the median observation is 20.
    // Reversing these arrays would instead select 8.
    assert(weightedQuantile(data, weights, 0.5) == 20);
    assert(weightedQuantile!double(data, weights, 0.5) == 20);
    assert(rcWeightedQuantile(data, weights, 0.5) == 20);
    assert(rcWeightedQuantile!double(data, weights, 0.5) == 20);
    assert(makeWeightedQuantile(Mallocator.instance, data, weights, 0.5) == 20);
    assert(makeWeightedQuantile!double(Mallocator.instance, data, weights, 0.5) == 20);
}

// With masses [a,b,c], the clamped lower window overlaps the second row
// exactly when b*b+c*c > a*(b+c). Touching it contributes nothing.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : abs, nextDown, nextUp;
    alias A = QuantileAlgo;
    const double[3] values = [0, 1e300, 1e300];
    static foreach (a; [A.type4, A.type5, A.type6, A.type8, A.type9])
    {{
        const int[3][2] contacts = [[5, 2, 6], [13, 3, 15]];
        foreach (weights; contacts)
            assert(rcWeightedQuantile!a(values, weights, 0.001) == 0);
        const double[3] inside = [nextDown(5.0), 2, 6], outside = [nextUp(5.0), 2, 6];
        const expected = ((5 - inside[0]) * 8 / (inside[0] * inside[0] + 40)) * 1e300;
        assert(abs(rcWeightedQuantile!a(values, inside, 0.001) - expected) < 1e-13 * expected);
        assert(rcWeightedQuantile!a(values, outside, 0.001) == 0);
        static if (a != A.type4)
        {
            const double[3] reverse = [-1e300, -1e300, 0];
            const int[3] masses = [6, 2, 5];
            assert(rcWeightedQuantile!a(reverse, masses, 0.999) == 0);
        }
    }}
    // The limiting type 7 window exactly spans the final row. Just below
    // p=1 the preceding observation gains (nEff-1)*(1-p) of its width.
    const int[6] observed = [-13, -10, -7, -3, -1, 0], masses = [6, 2, 5, 6, 2, 5];
    const p = nextDown(1.0);
    const expected = -(21.0 / 5) * (1 - p);
    assert(abs(rcWeightedQuantile!(A.type7)(observed, masses, p) - expected) <=
        8 * double.epsilon * abs(expected));
}

// Only the tiny final row contributes. Its prefix can round to one; the
// compensated upper-tail overlap must retain the mass on that row.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : abs;
    alias A = QuantileAlgo;
    const double[4] values = [0, 0, 0, 1];
    enum tiny = 0x1p-40;
    const double[4] weights = [1, 1, 1, tiny];
    const double total = 3 + tiny, squares = 3 + tiny * tiny;
    enum tail = 0x1p-53;
    const expected = (tiny - tail * total) * total / squares;
    assert(abs(rcWeightedQuantile!(A.type4)(values, weights, 1-tail) - expected) <=
        8 * double.epsilon * expected);
    static foreach (a; [A.type5, A.type6, A.type9])
        assert(abs(rcWeightedQuantile!a(values, weights, 0.875) - tiny * total / squares) <=
            8 * double.epsilon * tiny);
}

/++
Compute weighted quantiles with reference-counted scratch and result storage.
Uses the definitions, input requirements, and numerical rules of $(LREF weightedQuantile).
Inputs remain unchanged. A scalar probability returns a scalar; otherwise the
owning RC result survives the inputs. Omitted probabilities request quartiles.
RC allocation supports $(TT @nogc) use, including scratch storage.
Pass observations before weights: `rcWeightedQuantile(data, weights, probabilities)`.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = explicit result type; inferred from observations when omitted
    algorithm = type1 by default
+/
template rcWeightedQuantile(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) && validRelativeQuantileResult!(F, algorithm))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
        probabilities = scalar, array/slice, or variadic probabilities; omitted for quartiles
    +/
    auto rcWeightedQuantile(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.automatic, method)(
            context, weights, data, probabilities);
    }

    /++
    Params:
        rows = ordered paired views from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1]; omitted for quartiles
    Returns:
        The scalar or reference-counted batch result of $(LREF rcWeightedQuantileAssumeSorted).
    +/
    auto rcWeightedQuantile(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcWeightedQuantileAssumeSorted!(F, algorithm, method)(
            rows, probabilities);
    }
}

/// ditto
template rcWeightedQuantile(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
        probabilities = scalar, array/slice, or variadic probabilities; omitted for quartiles
    +/
    auto rcWeightedQuantile(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        alias F = WeightedQuantileResult!(Data, algorithm);
        QuantileContext context;
        return dispatchWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.automatic, method)(
            context, weights, data, probabilities);
    }

    /++
    Params:
        rows = ordered paired views from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1]; omitted for quartiles
    Returns:
        The scalar or reference-counted batch result of $(LREF rcWeightedQuantileAssumeSorted).
    +/
    auto rcWeightedQuantile(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcWeightedQuantileAssumeSorted!(algorithm, method)(
            rows, probabilities);
    }
}

/// Fractional rank uses at most two adjacent observations.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const int[3] x = [0, 10, 30], w = [1, 2, 1];
    assert((rcWeightedQuantile!(A.type7, M.fractionalRank)(x, w, 0.125)) == 3.75);
    assert((rcWeightedQuantile!(A.type8, M.fractionalRank)(x, w, 0.125)) == 0);
    assert((rcWeightedQuantile!(A.type7, M.akinshin)(x, w, 0.125)) ==
        rcWeightedQuantile!(A.type7)(x, w, 0.125));
}

/// Return an observed value at a relative-weight nearest-even rank.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const int[3] x = [0, 10, 20], weights = [1, 2, 1];
    // At p = 0.5 and 0.875, fractional ranks 1.5 and 2.5 both select rank 2.
    assert(rcWeightedQuantile!(QuantileAlgo.type3)(x, weights, 0.5) == 10);
    assert(rcWeightedQuantile!(QuantileAlgo.type3)(x, weights, 0.875) == 10);
}

/// Mir slices can be used to obtain owning results without GC allocation.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    const int[4] values = [30, 10, 20, 0];
    const double[4] weights = [5, 1, 1, 1];
    auto result = rcWeightedQuantile(values[].sliced, weights[].sliced, 0.0, 0.25, 1.0);
    assert(result == [0, 10, 30]);
    assert(values[] == [30, 10, 20, 0]);
}

/++
Compute weighted quantiles using the ordering and numerical conventions of
$(LREF weightedQuantileAssumeSorted). Scratch and batch results use reference-counted storage.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = optional result type, inferred as for $(LREF weightedQuantileAssumeSorted)
    algorithm = weighted estimator, default type1
    data = one-dimensional array, Mir slice, or default ascending Phobos SortedRange.
        Positive-weight observations must be finite and ascending.
    weights = one-dimensional finite nonnegative weights aligned with data, with at least one
        positive weight. Within each group of equal observations, positive weights must be
        nondecreasing.
    probabilities = scalar, array/slice, or variadic probabilities in [0, 1].
        Omit for the minimum, quartiles, and maximum.

Returns:
    A scalar for a scalar probability, otherwise an owning RC slice in caller
    probability order. Endpoints select the minimum and maximum positive-weight observations.
+/
template rcWeightedQuantileAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && !is(F == void) && validRelativeQuantileMethod!(algorithm, method) &&
        validRelativeQuantileResult!(F, algorithm))
{
    /// ditto
    auto rcWeightedQuantileAssumeSorted(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.assumeSorted, method)(
            context, data, weights, probabilities);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        rows = ordered observations and aligned weights borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1];
            omit for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar probability, otherwise a reference-counted slice
        in caller probability order.
    +/
    auto rcWeightedQuantileAssumeSorted(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcWeightedQuantileAssumeSorted!(F, algorithm, method)(
            rows.values, rows.weights, probabilities);
    }
}

/// ditto
template rcWeightedQuantileAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto rcWeightedQuantileAssumeSorted(Data, Weights, P...)(
        scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(void, WeightInterpretation.relative, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.assumeSorted, method)(
            context, data, weights, probabilities);
    }

    /// ditto
    auto rcWeightedQuantileAssumeSorted(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcWeightedQuantileAssumeSorted!(algorithm, method)(
            rows.values, rows.weights, probabilities);
    }
}

/// Query ascending observations with tied values using reference-counted scratch.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : rcFrequencyQuantile, rcFrequencyQuantileAssumeSorted;

    import std.range : assumeSorted;
    const int[4] values = [0, 2, 2, 8], weights = [1, 1, 2, 1];
    auto median = rcWeightedQuantileAssumeSorted(assumeSorted(values[]), weights, 0.5);
    static assert(is(typeof(median) == int));
    assert(median == 2);
    auto rows = assumeWeightedSorted(values[], weights[]);
    auto batch = rcFrequencyQuantileAssumeSorted!double(rows, 1.0, 0.5, 0.0);
    assert(batch == [8.0, 2, 0]);
    assert(rcFrequencyQuantile!double(rows, 1.0, 0.5, 0.0) == batch);
}

// The paired overload must select the sorted path, including when F is inferred.
version(mir_stat_test) @system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    const int[2] values = [2, 2], weights = [2, 1];
    auto rows = assumeWeightedSorted(values[], weights[]);
    assertThrown!AssertError(rcWeightedQuantile(rows, 0.5));
}

/++
Compute weighted quantiles using a caller-selected allocator.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Uses the definitions, input requirements, and numerical rules of $(LREF weightedQuantile).
Scratch is released before returning, including on failure. A scalar result
requires no disposal. For a result slice, the caller must dispose its field with
the same allocator after all uses. If passing a temporary allocator, its backing
storage and a compatible allocator for disposal must outlive the result.
Attributes depend on the allocator.
Inputs remain unchanged; omitted probabilities request quartiles.
The allocator comes first, then observations and weights:
`makeWeightedQuantile(allocator, data, weights, probabilities)`.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = explicit result type; inferred from observations when omitted
    algorithm = type1 by default
+/
template makeWeightedQuantile(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) && validRelativeQuantileResult!(F, algorithm))
{
    /++
    Params:
        allocator = allocator for scratch and result storage
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
        probabilities = scalar, array/slice, or variadic probabilities; omitted for quartiles
    +/
    auto makeWeightedQuantile(Allocator, Data, Weights, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        return dispatchWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.automatic, method)(
            allocator, weights, data, probabilities);
    }

    /++
    Params:
        allocator = allocator for scratch and batch results
        rows = ordered paired views from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1]; omitted for quartiles
    Returns:
        The scalar or custom-allocated batch result of $(LREF makeWeightedQuantileAssumeSorted).
    +/
    auto makeWeightedQuantile(Allocator, Rows, P...)(auto ref Allocator allocator,
        scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeWeightedQuantileAssumeSorted!(F, algorithm, method)(
            allocator, rows, probabilities);
    }
}

/// ditto
template makeWeightedQuantile(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /++
    Params:
        allocator = allocator for scratch and result storage
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
        probabilities = scalar, array/slice, or variadic probabilities; omitted for quartiles
    +/
    auto makeWeightedQuantile(Allocator, Data, Weights, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        alias F = WeightedQuantileResult!(Data, algorithm);
        return dispatchWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.automatic, method)(
            allocator, weights, data, probabilities);
    }

    /++
    Params:
        allocator = allocator for scratch and batch results
        rows = ordered paired views from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1]; omitted for quartiles
    Returns:
        The scalar or custom-allocated batch result of $(LREF makeWeightedQuantileAssumeSorted).
    +/
    auto makeWeightedQuantile(Allocator, Rows, P...)(auto ref Allocator allocator,
        scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeWeightedQuantileAssumeSorted!(algorithm, method)(
            allocator, rows, probabilities);
    }
}

/// The caller disposes custom-allocated results; scratch is released automatically.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    const int[3] values = [0, 10, 20];
    const int[3] weights = [1, 2, 1];
    auto result = makeWeightedQuantile(Mallocator.instance, values, weights);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [0, 0, 10, 10, 20]);
    assert(makeWeightedQuantile!double(Mallocator.instance, values, weights, 0.5) == 10.0);
}

// A decoding container must expose its converted element type explicitly.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;

    static struct PackedMeasurements(bool decode)
    {
        alias DeepElement = short;
        short[] raw;

        @property auto asSlice() return scope @safe pure nothrow @nogc
        {
            static if (decode)
                return raw.sliced.map!(x => x * 0.5);
            else
                return raw.sliced;
        }
    }

    short[3] raw = [1, 3, 5];
    const int[3] weights = [1, 1, 1];
    auto packed = PackedMeasurements!true(raw[]);
    static assert(!__traits(compiles, weightedQuantile(packed, weights, 0.5)));
    static assert(!__traits(compiles, rcWeightedQuantile(packed, weights, 0.5)));
    static assert(!__traits(compiles,
        makeWeightedQuantile(Mallocator.instance, packed, weights, 0.5)));

    alias A = QuantileAlgo;
    static assert(!__traits(compiles, weightedQuantileTableSortFirst!(A.type7)(packed, weights)));
    static assert(!__traits(compiles, rcWeightedQuantileTableSortFirst!(A.type7)(packed, weights)));
    static assert(!__traits(compiles,
        makeWeightedQuantileTableSortFirst!(A.type7)(Mallocator.instance, packed, weights)));

    // A conversion that preserves the element type remains valid.
    auto unchanged = PackedMeasurements!false(raw[]);
    assert(rcWeightedQuantile(unchanged, weights, 0.5) == 3);
    assert(rcWeightedQuantileTableSortFirst!(A.type7)(unchanged, weights).quantile(0.5) == 3);
    assert(weightedMedianAssumeSorted(unchanged, weights) == 3);
    assert(weightedInterquartileRangeAssumeSorted(unchanged, weights) == 4);
    static assert(!__traits(compiles, weightedInterquartileRangeAssumeSorted(packed, weights)));
    assert(weightedInterquartileRangeAssumeSorted(packed.asSlice, weights) == 2);

    // Weight adapters may expose a different numeric type through their slice.
    assert(weightedInterquartileRangeAssumeSorted(raw, packed) ==
        weightedInterquartileRange(raw, packed));

    auto decoded = packed.asSlice;
    const table = weightedQuantileTableSortFirst!(A.type7)(decoded, weights);
    static assert(is(typeof(table.quantile(0.5)) == double));
    assert(table.quantile(0.5) == 1.5);
    auto gcMedian = weightedQuantile(decoded, weights, 0.5);
    auto rcMedian = rcWeightedQuantile(decoded, weights, 0.5);
    static assert(is(typeof(gcMedian) == double) && is(typeof(rcMedian) == double));
    assert(gcMedian == 1.5 && rcMedian == 1.5);
    // Selecting a different output type remains supported.
    auto explicitMedian = rcWeightedQuantile!float(decoded, weights, 0.5);
    static assert(is(typeof(explicitMedian) == float));
    assert(explicitMedian == 1.5f);
}

// Owned results outlive local inputs, and explicit result types are respected.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    static auto fromLocal()
    {
        const int[3] data = [20, 0, 10];
        const int[3] weights = [1, 1, 2];
        const float[2] levels = [0, 1];
        return weightedQuantile!float(data, weights, levels);
    }
    assert(fromLocal() == [0.0f, 20.0f]);
    const int[2] data = [0, 10];
    const int[2] weights = [1, 1];
    assert(weightedQuantile!double(data, weights, 0.0, 1.0) == [0.0, 10]);
    assert(rcWeightedQuantile!float(data, weights, 0.5f) == 0.0f);
    const double[] empty = [];
    assert(rcWeightedQuantile(data, weights, empty).length == 0);
}

// Strided Mir slices and RC results with independent lifetimes.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    static auto fromLocal()
    {
        const int[6] data = [20, -1, 0, -1, 10, -1];
        const int[6] weights = [1, -1, 1, -1, 2, -1];
        const double[4] levels = [0, -1, 1, -1];
        return rcWeightedQuantile(data[].sliced(3, 2).transposed[0],
            weights[].sliced(3, 2).transposed[0], levels[].sliced(2, 2).transposed[0]);
    }
    auto result = fromLocal();
    assert(result == [0, 20]);
}

// A safe allocator preserves safe use of the custom factory.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import std.experimental.allocator.gc_allocator: GCAllocator;
    struct SafeAllocator
    {
        enum alignment = GCAllocator.alignment;
        void[] allocate(size_t bytes) @safe pure nothrow
        {
            return GCAllocator.instance.allocate(bytes);
        }
        bool deallocate(void[] memory) @safe pure nothrow @nogc
        {
            // Leave reclamation to the GC so aliases cannot become dangling.
            return true;
        }
    }
    SafeAllocator allocator;
    const int[3] values = [0, 10, 20];
    const int[3] weights = [1, 2, 1];
    auto result = makeWeightedQuantile(allocator, values, weights);
    assert(result == [0, 0, 10, 10, 20]);
}

// Reject invalid inputs; release custom scratch and result storage on failures.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    import std.experimental.allocator: dispose;
    const double[2] data = [0, 10];
    const double[2] weights = [1, 1];
    foreach (bad; [-1.0, double.nan, double.infinity])
    {
        double[2] badWeights = [1, bad];
        assertThrown!AssertError(rcWeightedQuantile(data, badWeights, 0.5));
    }
    const double[2] zero = [0, 0];
    assertThrown!AssertError(rcWeightedQuantile(data, zero, 0.5));
    assertThrown!AssertError(rcWeightedQuantile(data, weights[0 .. 1], 0.5));
    assertThrown!AssertError(rcWeightedQuantile(data[0 .. 0], weights[0 .. 0], 0.5));
    foreach (bad; [double.nan, double.infinity])
    {
        double[2] badData = [0, bad];
        assertThrown!AssertError(rcWeightedQuantile(badData, weights, 0.5));
    }
    foreach (bad; [-0.1, 1.1, double.nan, double.infinity])
        assertThrown!AssertError(rcWeightedQuantile(data, weights, bad));

    QuantileTestAllocator!() allocator;
    auto result = makeWeightedQuantile(allocator, data, weights, 0.0, 1.0);
    assert(result == [0.0, 10]);
    assert(allocator.allocations == 2 && allocator.releases == 1);
    allocator.dispose(result.field);
    assert(allocator.releases == 2);

    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(makeWeightedQuantile(failing, data, weights));
    assert(failing.allocations == 2 && failing.releases == 1);
    QuantileTestAllocator!() invalid;
    assertThrown!AssertError(makeWeightedQuantile(invalid, data, weights, 0.0, 2.0));
    assert(invalid.allocations == 2 && invalid.releases == 2);
}

// High-precision reference values, including tails and effective-size semantics.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    alias hd = rcWeightedQuantile!(QuantileAlgo.harrellDavis);
    const double[3] values = [0, 10, 100];
    const double[3] zero = [1, 0, 1];
    const double[3] tiny = [1, 0.000001, 1];
    assert(hd(values, zero, 0.5).approxEqual(50.0));
    assert(hd(values, tiny, 0.5).approxEqual(49.999974535212, 1e-12, 1e-12));
    assert(hd(values, tiny, 0.4).approxEqual(34.43961434178727, 1e-12, 1e-12));
    const double[3] splitValues = [0, 10, 30];
    const double[3] splitWeights = [1, 2, 1];
    const double[4] duplicateValues = [0, 10, 10, 30];
    const double[4] equal = [1, 1, 1, 1];
    assert(hd(splitValues, splitWeights, 0.5).approxEqual(11.680673694094532));
    assert(hd(duplicateValues, equal, 0.5).approxEqual(11.265849975501613));

    const double[3] tailValues = [0, 1, 1e12];
    const double[3] tailWeights = [1, 1, 1e-12];
    assert(hd(tailValues, tailWeights, 0.75).approxEqual(1142.889745000284, 1e-12, 1e-12));
    assert(hd(tailValues, tailWeights, 0.5).approxEqual(0.5000006002111957, 1e-12, 1e-12));
    // The difficult beta tail is less accurate on platforms with double-sized real.
    assert(hd(tailValues, tailWeights, 1 - 1e-8).approxEqual(999999195275.2699, 1e-10, 0));
    const double[4] outlier = [1, 2, 3, 10000];
    const double[4] outlierWeights = [1, 4, 4, 1];
    assert(hd(outlier, outlierWeights, 0.5).approxEqual(292.59361886338557));
    double[64] regularValues, regularWeights;
    foreach (i; 0 .. regularValues.length)
    {
        regularValues[i] = cast(double) i * i;
        regularWeights[i] = 1;
    }
    assert(hd(regularValues, regularWeights, 0.5).approxEqual(1007.8484848484848, 1e-12, 1e-12));
    assert(hd(tailValues, tailWeights, 1e-8).approxEqual(2.044415538269786e-9, 1e-12, 1e-22));
}

// Tiny lower masses must survive a complementary boundary rounding to one.
// References integrate beta coefficients with 100-digit arithmetic using the
// represented double weights/probabilities (with tolerance for float narrowing).
// The two estimators agree to the
// shown precision here because effective size is extremely close to one.
version(mir_stat_test)
private void testWeightedHDTinyBoundaries(T)()
    @safe pure nothrow @nogc
{
    import std.algorithm: max;
    import std.math: fabs, isFinite;
    const T[3] values = [0, 1, 2], reflected = [-2, -1, 0];
    const T[3] weights = [cast(T) 1e-20, 1, cast(T) 1e-20];
    const tolerance = max(64 * T.epsilon, 2e-13L);
    static foreach (algorithm; [QuantileAlgo.harrellDavis,
        QuantileAlgo.trimmedHarrellDavis])
    {{
        alias q = rcWeightedQuantile!(T, algorithm);
        const low = q(values, weights, 1e-20);
        const expectedLow = cast(T) 9.01034037197618224898e-19L;
        assert(isFinite(low) && fabs((low - expectedLow) / expectedLow) <= tolerance);
        // Reflect values so a small upper-tail contribution remains visible
        // in the result instead of rounding away when added to two.
        const high = q(reflected, weights, 1.0 - 0x1p-52);
        const expectedHigh = cast(T) -2.00069746813549114474e-14L;
        assert(isFinite(high) && fabs((high - expectedHigh) / expectedHigh) <= tolerance);
    }}
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    testWeightedHDTinyBoundaries!float();
    testWeightedHDTinyBoundaries!double();
    testWeightedHDTinyBoundaries!real();
}

// The first boundary is below the beta mean but already past its median.
// Its small upper probability determines the entire step estimate. In the
// trimmed case the final interval also ends at the clipping boundary.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    const double[3] values = [0, 1, 1], weights = [1e-21, 1, 1];
    static foreach (a; [QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
    {{
        // Normalized beta integral from weights[0]/sum(weights) to the
        // right edge (one or 1/sqrt(nEff)), evaluated at 90 decimal digits.
        enum expected = a == QuantileAlgo.harrellDavis ?
            1.4264230240030471434e-16 : 1.4260994094234551123e-16;
        assert(fabs(rcWeightedQuantile!a(values, weights, 1e-18) / expected - 1) < 2e-13);
    }}
}

// A step sample makes the estimate equal the beta mass above the step.
version(mir_stat_test)
@safe unittest
{
    import mir.stat.descriptive.univariate.quantiles.ordinary : quantileAssumeSorted;
    import std.math : fabs;
    alias A = QuantileAlgo;
    enum n = 1024, cut = 683;
    int[n + 1] values;
    values[cut .. n] = 1;
    values[n] = 2; // zero-weight row outside the positive support
    const double[1] levels = [0.5];
    static foreach (algo; [A.harrellDavisMidpoint, A.trimmedHarrellDavisMidpoint])
    {{
        double[n + 1] weights;
        weights[0 .. cut] = 1;
        weights[cut .. n] = 2;
        weights[n] = 0;
        // Independent beta integration with nEff = 1365^^2 / 2047.
        enum expected = algo == A.harrellDavisMidpoint ?
            0.49118067987955773721 : 0.48708653582162636752;
        real[weightedQuantileScratchLength!algo(n + 1)] scratch;
        double[1] output;
        weightedQuantileAssumeSortedInto!algo(values, weights, levels, output, scratch[]);
        assert(fabs(output[0] - expected) < 1e-13);
        weights[] *= 7.3;
        assert(fabs(rcWeightedQuantile!(algo, RelativeQuantileMethod.akinshin)(
            values, weights, 0.5) - expected) < 1e-13);

        const table = rcWeightedQuantileTableSortFirst!(algo, RelativeQuantileMethod.akinshin)(values, weights);
        assert(table.quantile(0.5) == rcWeightedQuantile!algo(values, weights, 0.5));
        enum direct = algo == A.harrellDavisMidpoint ? A.harrellDavis : A.trimmedHarrellDavis;
        assert(table.quantile!direct(0.5) == rcWeightedQuantile!direct(values, weights, 0.5));
        const directTable = rcWeightedQuantileTableSortFirst!direct(values, weights);
        assert(directTable.quantile!algo(0.5) == table.quantile(0.5));

        weights[0 .. n] = 1;
        enum stepProbability = cast(double)cut / n;
        assert(fabs(weightedQuantile!algo(values, weights, stepProbability) -
            quantileAssumeSorted!algo(values[0 .. n], stepProbability)) < 1e-13);
        weights[n - 1] = n;
        assert(weightedQuantile!algo(values, weights, 0.5) ==
            weightedQuantile!direct(values, weights, 0.5));
    }}
}

// Reusing a boundary must remain correct across rounded cumulative plateaus,
// a transition between probability tails, and clipping by the trimmed window.
// Expected values come from independent 100-digit beta-interval integration.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: fabs, isFinite;
    const double[8] values = [0, 1, 2, 3, 4, 5, 6, 7];
    const double[8] weights = [0x1p-70, 1, 1, 0x1p-70, 1, 0x1p-70, 1, 0x1p-70];
    const double[5] levels = [0.01, 0.25, 0.5, 0.75, 0.99];
    const double[5] hd = [0.917195711805067026, 1.655781469262821026,
        3.126584997550161315, 4.922421852841870903, 6.075559382459455500];
    const double[5] trimmed = [0.915283008959842413, 1.364256018723882277,
        3, 5.271894819429106481, 6.078063957609870916];
    static foreach (algorithm; [QuantileAlgo.harrellDavis,
        QuantileAlgo.trimmedHarrellDavis])
    {{
        const expected = algorithm == QuantileAlgo.harrellDavis ? hd : trimmed;
        const result = rcWeightedQuantile!algorithm(values, weights, levels);
        foreach (i, p; levels)
        {
            assert(isFinite(result[i]) && fabs(result[i] - expected[i]) <= 2e-12 * expected[i]);
            assert(result[i] == rcWeightedQuantile!algorithm(values, weights, p));
        }
    }}
}

// Equal-weight HD with two values has a beta(1.5,1.5) median of their midpoint.
// Scaling observations protects finite extreme values from intermediate overflow.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static foreach (algorithm; [QuantileAlgo.harrellDavis,
        QuantileAlgo.trimmedHarrellDavis, QuantileAlgo.type7,
        QuantileAlgo.type8, QuantileAlgo.type2])
    {{
        import mir.math.common: approxEqual;
        import std.math: isFinite;
        alias hd = rcWeightedQuantile!algorithm;
        const real[2] weights = [real.max, real.max];
        const real[2] extreme = [-real.max, real.max];
        const real[2] positive = [real.max / 2, real.max];
        auto mid = hd(extreme, weights, 0.5);
        assert(isFinite(mid) && (mid / real.max).approxEqual(0.0L, 0.0L, 1e-14L));
        auto positiveMid = hd(positive, weights, 0.5);
        assert(isFinite(positiveMid) && (positiveMid / real.max).approxEqual(0.75L));
        const real[2] constant = [real.max, real.max];
        assert(hd(constant, weights, 0.25) == real.max);
        const double[3] singleValues = [double.nan, 7, double.infinity];
        const int[3] singleWeights = [0, 1, 0];
        assert(hd(singleValues, singleWeights) == [7.0, 7, 7, 7, 7]);
        const int[2] integerValues = [0, 10];
        const int[2] integerWeights = [1, 1];
        static assert(is(typeof(hd(integerValues, integerWeights, 0.5)) == double));
        const float[2] floatValues = [0, 10];
        static assert(is(typeof(hd(floatValues, integerWeights, 0.5)) == float));
        static assert(!__traits(compiles,
            rcWeightedQuantile!(int, algorithm)(integerValues, integerWeights, 0.5)));
        assert(hd(integerValues, integerWeights, 0.0, 1.0) == [0.0, 10]);
    }}
}

// Invariants and monotonicity on interior probabilities, plus rescaled weights.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static foreach (algorithm; [QuantileAlgo.harrellDavis,
        QuantileAlgo.trimmedHarrellDavis, QuantileAlgo.type7,
        QuantileAlgo.type8])
    {{
        import mir.math.common: approxEqual;
        alias hd = rcWeightedQuantile!algorithm;
        const double[4] weights = [1, 1, 1, 97];
        const double[4] scaled = [1e200, 1e200, 1e200, 97e200];
        const int[4] values = [0, 10, 20, 30];
        double[21] levels;
        foreach (i; 0 .. levels.length) levels[i] = i / 20.0;
        auto result = hd(values, weights, levels);
        auto scaledResult = hd(values, scaled, levels);
        foreach (i; 0 .. levels.length)
        {
            assert(result[i] >= 0 && result[i] <= 30);
            assert(result[i].approxEqual(scaledResult[i], 1e-12, 1e-12));
            if (i) assert(result[i] >= result[i - 1]);
        }
    }}
}

// Trimmed-HD reference values from 80-digit beta integration, including ties,
// vanishing weights, and a tail that trimming does not remove.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    alias thd = rcWeightedQuantile!(QuantileAlgo.trimmedHarrellDavis);
    const double[3] values = [0, 10, 100];
    const double[3] zero = [1, 0, 1], tiny = [1, 0.000001, 1];
    assert(thd(values, zero, 0.5).approxEqual(50.0));
    assert(thd(values, tiny, 0.5).approxEqual(49.999968881235418, 1e-12, 1e-12));
    assert(thd(values, tiny, 0.4).approxEqual(24.518539568626075, 1e-12, 1e-12));
    const int[3] tiedWeights = [1, 2, 1], tiedValues = [0, 10, 30];
    const int[4] splitWeights = [1, 1, 1, 1], splitValues = [0, 10, 10, 30];
    assert(thd(tiedValues, tiedWeights, 0.5).approxEqual(10.753130990579251));
    assert(thd(splitValues, splitWeights, 0.5).approxEqual(10.0));
    const double[3] tailValues = [0, 1, 1e12], tailWeights = [1, 1, 1e-12];
    assert(thd(tailValues, tailWeights, 0.5).approxEqual(0.500000000000389, 1e-12, 1e-12));
    assert(thd(tailValues, tailWeights, 0.75).approxEqual(1193.996801217712, 1e-12, 1e-12));
    // Prefixes round to one, but the independently summed suffix retains mass.
    const double[3] roundedValues = [0, 1, 1e30], roundedWeights = [1, 1, 1e-30];
    assert(thd(roundedValues, roundedWeights, 0.99).approxEqual(1.2890527282600647e29, 1e-12, 0));
}

// Equal-weight type7 on [0,1] is exactly p mathematically. Check relative
// error, not an absolute tolerance that would also accept a rounded zero.
version(mir_stat_test)
private void testWeightedType7TinyOffsets(T)() @safe pure nothrow @nogc
{
    import std.math: fabs, isFinite;
    alias q = rcWeightedQuantile!(QuantileAlgo.type7);
    const T[2] values = [0, 1], weights = [1, 1], scaledWeights = [2, 2];
    foreach (double p; [1e-30, 1e-20, 1e-16, 0.01])
    {
        const actual = q(values, weights, p);
        const expected = cast(T) p;
        assert(isFinite(actual));
        assert(fabs(actual - expected) <= 8 * T.epsilon * expected);
        assert(q(values, scaledWeights, p) == actual);
    }
    // Reflect the observations as well so the expected result remains tiny.
    const T[2] reflected = [-1, 0];
    const double upperP = 1 - 0x1p-52;
    const actual = q(reflected, weights, upperP);
    const expected = -cast(T) 0x1p-52;
    assert(isFinite(actual));
    assert(fabs(actual - expected) <= 8 * T.epsilon * fabs(expected));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    testWeightedType7TinyOffsets!float();
    testWeightedType7TinyOffsets!double();
    testWeightedType7TinyOffsets!real();
}

// The shifted and ordinary windows meet at rank one. Exercise both sides,
// their reflected counterparts, and the scalar/vector entry points.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: fabs, isFinite, nextafter;
    alias q = rcWeightedQuantile!(QuantileAlgo.type7);
    double[64] values, weights;
    foreach (i; 0 .. values.length) { values[i] = cast(double) i; weights[i] = 1; }
    foreach (n; [3, 4, 5, 8, 64])
    {
        const p = 1.0 / (n - 1);
        const double[6] probabilities = [nextafter(p, 0.0), p, nextafter(p, 1.0),
            nextafter(1 - p, 0.0), 1 - p, nextafter(1 - p, 1.0)];
        auto results = q(values[0 .. n], weights[0 .. n], probabilities);
        foreach (i, probability; probabilities)
        {
            const expected = (n - 1) * probability;
            assert(isFinite(results[i]));
            assert(fabs(results[i] - expected) <= 8 * double.epsilon * (n - 1));
            assert(results[i] == q(values[0 .. n], weights[0 .. n], probability));
        }
    }
}

// A bounded window must exclude extreme observations from both the scaling
// and accumulation passes. Unequal weights exercise partial boundary masses.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    import std.math: nextafter;
    const real[5] values = [-real.max / 2, 0, 10, 20, real.max / 2];
    const real[5] weights = [1, 2, 2, 2, 1];
    alias q7 = rcWeightedQuantile!(real, QuantileAlgo.type7);
    // Effective size is 32/7. At p=1/4, overlaps with 0 and 10 are
    // 23/128 and 5/128; the common width is 28/128.
    assert(q7(values, weights, 0.25L).approxEqual(25.0L / 14, 1e-14L, 1e-14L));
    assert(q7(values, weights, 0.75L).approxEqual(255.0L / 14, 1e-14L, 1e-14L));
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        // The entire window lies inside the central observation, on either
        // side of the switch from cumulative weights to suffix weights.
        foreach (p; [nextafter(0.5L, 0.0L), 0.5L, nextafter(0.5L, 1.0L)])
            assert(rcWeightedQuantile!(real, algorithm)(values, weights, p) == 10);
    }}
}

// Exact-rational reference cases: tiny weights, splitting tied rows, reflection,
// endpoint jumps, and a weighted interval spanning more than two observations.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        alias q = rcWeightedQuantile!algorithm;
        const double[4] values = [0, 1, 1, 100];
        const double[4] zero = [1, 0, 0, 1], tiny = [1, 1e-6, 1e-6, 1];
        assert(q(values, zero, 0.5).approxEqual(50.0));
        assert(q(values, tiny, 0.5).approxEqual(49.999901999902, 1e-12, 1e-12));
        const int[3] concentrated = [1, 1, 8], points = [0, 10, 20];
        const int[3] reflected = [0, -10, -20];
        const expected = algorithm == QuantileAlgo.type7 ? 15.454555757575758 : 170.0 / 11;
        assert(q(points, concentrated, 1e-6).approxEqual(expected, 1e-12, 1e-12));
        assert(q(points, concentrated, 0.0) == 0);
        assert(q(points, concentrated, 1.0) == 20);
        assert(q(points, concentrated, 0.25).approxEqual(-q(reflected, concentrated, 0.75)));
        const int[3] unsplitValues = [0, 10, 30], unsplitWeights = [1, 2, 1];
        const int[4] splitValues = [0, 10, 10, 30], splitWeights = [1, 1, 1, 1];
        assert(q(unsplitValues, unsplitWeights, 0.01).approxEqual(
            algorithm == QuantileAlgo.type7 ? 3.5 : 10.0 / 3));
        assert(q(splitValues, splitWeights, 0.01).approxEqual(
            algorithm == QuantileAlgo.type7 ? 0.3 : 0.0, 1e-12, 1e-12));
        const int[4] multiValues = [0, 10, 20, 40], multiWeights = [3, 1, 1, 4];
        assert(q(multiValues, multiWeights, 0.5).approxEqual(70.0 / 3));
    }}
}

// Excluded extremes cannot erase tiny contributing values during scaling.
// Use real's full range so this exercises both extended and double-sized real.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    const int[3] weights = [1, 1, 1];
    const real tiny = real.min_normal;
    const real[3] values = [tiny, 2*tiny, real.max];
    const real[3] reflected = [-tiny, -2*tiny, -real.max];
    const real[3] zeros = [0, 0, real.max];
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        alias q = rcWeightedQuantile!algorithm;
        assert((q(values, weights, 0.5) / tiny).approxEqual(2.0L));
        assert((q(reflected, weights, 0.5) / tiny).approxEqual(-2.0L));
        assert(q(zeros, weights, 0.5) == 0);
        const real[5] upper = [-real.max, tiny, 2*tiny, 3*tiny, 4*tiny];
        const int[5] equal = [1, 1, 1, 1, 1];
        // Exercise the independently accumulated upper-mass path as well.
        const expected = algorithm == QuantileAlgo.type7 ? 3.0L : 10.0L/3;
        assert((q(upper, equal, 0.75) / tiny).approxEqual(expected));
    }}
    alias trimmed = rcWeightedQuantile!(QuantileAlgo.trimmedHarrellDavis);
    const int[5] equal = [1, 1, 1, 1, 1];
    const real[5] five = [tiny, 2*tiny, 3*tiny, 4*tiny, real.max];
    const real[5] negative = [-tiny, -2*tiny, -3*tiny, -4*tiny, -real.max];
    const real[5] retainedZero = [-real.max, 0, 0, 0, real.max];
    assert((trimmed(five, equal, 0.5) / tiny).approxEqual(3.0L));
    assert((trimmed(negative, equal, 0.5) / tiny).approxEqual(-3.0L));
    assert(trimmed(retainedZero, equal, 0.5) == 0);
}

/++
Compute weighted quantiles using the ordering and numerical conventions of
$(LREF weightedQuantileAssumeSorted). Scratch and batch results use the supplied allocator.

Params:
    method = relative estimation method, as for $(LREF weightedQuantile); defaults to automatic
    F = optional result type, inferred as for $(LREF weightedQuantileAssumeSorted)
    algorithm = weighted estimator, default type1
    allocator = allocator for scratch and batch results; scratch is released before returning
    data = one-dimensional array, Mir slice, or default ascending Phobos SortedRange.
        Positive-weight observations must be finite and ascending.
    weights = one-dimensional finite nonnegative weights aligned with data, with at least one
        positive weight. Within each group of equal observations, positive weights must be
        nondecreasing.
    probabilities = scalar, array/slice, or variadic probabilities in [0, 1].
        Omit for the minimum, quartiles, and maximum.

Returns:
    A scalar for a scalar probability, otherwise a custom-allocated slice in caller
    probability order. Endpoints select the minimum and maximum positive-weight observations.
    Dispose the result field with the same allocator after use.
+/
template makeWeightedQuantileAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && !is(F == void) && validRelativeQuantileMethod!(algorithm, method) &&
        validRelativeQuantileResult!(F, algorithm))
{
    /// ditto
    auto makeWeightedQuantileAssumeSorted(Allocator, Data, Weights, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.assumeSorted, method)(
            allocator, data, weights, probabilities);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        allocator = allocator for scratch and batch results
        rows = ordered observations and aligned weights borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = scalar, array/slice, or variadic probabilities in [0, 1];
            omit for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar probability, otherwise a slice the caller releases with the same allocator
        in caller probability order.
    +/
    auto makeWeightedQuantileAssumeSorted(Allocator, Rows, P...)(auto ref Allocator allocator,
        scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeWeightedQuantileAssumeSorted!(F, algorithm, method)(
            allocator, rows.values, rows.weights, probabilities);
    }
}

/// ditto
template makeWeightedQuantileAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto makeWeightedQuantileAssumeSorted(Allocator, Data, Weights, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        return dispatchSortedWeightedQuantile!(void, WeightInterpretation.relative, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.assumeSorted, method)(
            allocator, data, weights, probabilities);
    }

    /// ditto
    auto makeWeightedQuantileAssumeSorted(Allocator, Rows, P...)(auto ref Allocator allocator,
        scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeWeightedQuantileAssumeSorted!(algorithm, method)(
            allocator, rows.values, rows.weights, probabilities);
    }
}

/// Release the batch result with the allocator that produced it.
version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    const int[3] values = [1, 2, 5], weights = [2, 1, 1];
    auto rows = assumeWeightedSorted(values[], weights[]);
    auto result = makeWeightedQuantileAssumeSorted(Mallocator.instance, rows);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [1, 1, 1, 2, 5]);
}

/++
Copy observations and weights into a GC-managed $(REF WeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables).
Inputs must satisfy the same requirements as $(LREF weightedQuantile): equal
one-dimensional lengths, finite nonnegative weights, at least one positive
weight, and finite observations wherever the weight is positive. Zero-weight
observations are ignored. Inputs are not modified.

Params:
    data = observations
    weights = aligned finite nonnegative relative masses with at least one positive weight
+/
auto weightedQuantileTable(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    return weightedQuantileTableSortFirst(data, weights);
}

/// Prepare once, then ask for several summaries with their usual defaults.
@safe pure nothrow
unittest
{
    auto table = weightedQuantileTable([0, 10], [1, 3]);
    assert(table.median == 10);
    assert(table.quantile(0.25) == 0);
    assert(table.interquartileRange == 10);
    assert(table.interquartileRange!(QuantileAlgo.type2) == 5);
    // At an exact split, the two conventions answer different questions.
    auto equal = weightedQuantileTable([0, 10], [1, 1]);
    assert(equal.quantile(0.5) == 0);
    assert(equal.median == 5);
}

/++ Prepare sorted rows and cumulative weights for read-only scalar queries.
Params:
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = equally many finite nonnegative masses with at least one positive weight
Returns:
    A GC-managed sorted table owning the positive-weight rows. Copies share storage.
+/
auto weightedQuantileTableSortFirst(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.gc, WeightInterpretation.relative)(context, data, weights);
}

private enum validRelativeTableEstimator(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic) =
    (algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm || isHarrellDavis!algorithm) &&
    validRelativeQuantileMethod!(algorithm, method);

/++ Prepare owned positive-weight rows for repeated relative quantiles.
Params:
    algorithm = type 3 for nearest-even selection, type 4 through 9 for interpolation, or a Harrell-Davis estimator
    method = automatic (default) selects fractionalRank for type 3 and akinshin for types 4 through 9.
        Explicit fractionalRank supports types 3 through 9. Type 3 does not accept akinshin.
        Harrell-Davis accepts automatic and akinshin with identical results.
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = aligned finite nonnegative relative masses with at least one positive weight
Returns:
    A GC-managed $(REF NearestEvenWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for type 3, $(REF ContinuousWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for types 4 through 9, or $(REF HarrellDavisWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for direct and midpoint queries with the chosen trimming rule.
    Copies share storage. Queries at zero and one select the positive-weight extrema.
+/
auto weightedQuantileTableSortFirst(QuantileAlgo algorithm, Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
    if (validRelativeTableEstimator!algorithm)
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.gc, WeightInterpretation.relative, algorithm)(context, data, weights);
}

/// ditto
auto weightedQuantileTableSortFirst(QuantileAlgo algorithm, RelativeQuantileMethod method, Data, Weights)(
    scope auto ref Data data, scope auto ref Weights weights)
    if (validRelativeTableEstimator!(algorithm, method))
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.gc, WeightInterpretation.relative, algorithm, method)(context, data, weights);
}

/// Both halfway transitions select the even one-based rank, 2.
@safe pure nothrow unittest
{
    const int[3] values = [10, 20, 30], weights = [1, 2, 1];
    const table = weightedQuantileTableSortFirst!(QuantileAlgo.type3)(values, weights);
    static assert(is(typeof(table.quantile(0.5)) == int));
    assert(table.quantile(0.5) == 20);
    assert(table.quantile(0.875) == 20);
    assert(table.median == 20);
}

/// Choose a default at construction and reuse the same rows for another estimator.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    int[3] x = [20, 0, 10], w = [1, 1, 1];
    const table = weightedQuantileTableSortFirst!(A.type7)(x, w);
    assert(table.quantile(0.25) == 5);
    assert(table.quantile!(A.type4)(0.25) == 0);
    assert(table.median == 10);
    assert(table.interquartileRange == 10);
}

/// Reuse the same fractional ranks with different offsets.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    int[3] x = [20, 0, 10], w = [1, 1, 2];
    const table = weightedQuantileTableSortFirst!(A.type7, RelativeQuantileMethod.fractionalRank)(x, w);
    assert(table.quantile(0.5) == 10);
    assert(table.quantile!(A.type4)(0.5) == 5);
}

/// Choose trimming once and switch integration methods between queries.
@safe pure nothrow unittest
{
    import mir.math.common: approxEqual;
    alias A = QuantileAlgo;
    int[3] x = [20, 0, 10], w = [1, 1, 2];
    const table = weightedQuantileTableSortFirst!(A.trimmedHarrellDavis)(x, w);
    assert(table.median.approxEqual(10.0));
    assert(table.interquartileRange == weightedInterquartileRange!(A.trimmedHarrellDavis)(x, w));
    assert(table.quantile!(A.trimmedHarrellDavisMidpoint)(0.75) ==
        weightedQuantile!(A.trimmedHarrellDavisMidpoint)(x, w, 0.75));
}

/++ Like $(LREF weightedQuantileTable), using reference-counted storage.
Use this variant for deterministic release without the garbage collector. +/
auto rcWeightedQuantileTable(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    return rcWeightedQuantileTableSortFirst(data, weights);
}

/++ Prepare sorted rows and cumulative weights for read-only scalar queries.
Params:
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = equally many finite nonnegative masses with at least one positive weight
Returns:
    A reference-counted sorted table owning the positive-weight rows. Copies share storage.
+/
auto rcWeightedQuantileTableSortFirst(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.rc, WeightInterpretation.relative)(context, data, weights);
}

/// Query an explicitly sorted table through a const handle.
@safe pure nothrow @nogc unittest
{
    const table = rcWeightedQuantileTableSortFirst([4, 1, 2], [0.25, 0.5, 0.25]);
    assert(table.quantile(0.75) == 2);
}

/++ Prepare owned positive-weight rows for repeated relative quantiles.
Params:
    algorithm = type 3 for nearest-even selection, type 4 through 9 for interpolation, or a Harrell-Davis estimator
    method = automatic (default) selects fractionalRank for type 3 and akinshin for types 4 through 9.
        Explicit fractionalRank supports types 3 through 9. Type 3 does not accept akinshin.
        Harrell-Davis accepts automatic and akinshin with identical results.
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = aligned finite nonnegative relative masses with at least one positive weight
Returns:
    A reference-counted $(REF NearestEvenWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for type 3, $(REF ContinuousWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for types 4 through 9, or $(REF HarrellDavisWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for direct and midpoint queries with the chosen trimming rule.
    Copies share storage. Queries at zero and one select the positive-weight extrema.
+/
auto rcWeightedQuantileTableSortFirst(QuantileAlgo algorithm, Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
    if (validRelativeTableEstimator!algorithm)
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.rc, WeightInterpretation.relative, algorithm)(context, data, weights);
}

/// ditto
auto rcWeightedQuantileTableSortFirst(QuantileAlgo algorithm, RelativeQuantileMethod method, Data, Weights)(
    scope auto ref Data data, scope auto ref Weights weights)
    if (validRelativeTableEstimator!(algorithm, method))
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.rc, WeightInterpretation.relative, algorithm, method)(context, data, weights);
}

/++ Like $(LREF weightedQuantileTable), using a custom allocator.
Use this variant for an arena, pool, or another allocation policy. The caller
must release the table with `table.dispose(allocator)` when finished; copies
share that allocation and must not be used after disposal. Keep the allocator's
backing state valid until disposal, and dispose the shared allocation only
once, after all queries through any copy are finished. +/
auto makeWeightedQuantileTable(Allocator, Data, Weights)(auto ref Allocator allocator,
    scope auto ref Data data, scope auto ref Weights weights)
{
    return makeWeightedQuantileTableSortFirst(allocator, data, weights);
}

///
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    const int[2] data = [0, 10], weights = [1, 3];
    auto table = makeWeightedQuantileTable(Mallocator.instance, data, weights);
    scope(exit) table.dispose(Mallocator.instance);
    assert(table.median == 10);
}

/++ Prepare sorted rows and cumulative weights for read-only scalar queries.
Params:
    allocator = allocator retained by the caller for disposal
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = equally many finite nonnegative masses with at least one positive weight
Returns:
    A custom-allocated sorted table owning the positive-weight rows. Copies share storage.
    Dispose once with the original allocator after all copies are finished.
+/
auto makeWeightedQuantileTableSortFirst(Allocator, Data, Weights)(auto ref Allocator allocator,
    scope auto ref Data data, scope auto ref Weights weights)
{
    return allocatedWeightedQuantileTable!(QuantileAllocation.custom, WeightInterpretation.relative)(allocator, data, weights);
}

/++ Prepare owned positive-weight rows for repeated relative quantiles.
Params:
    algorithm = type 3 for nearest-even selection, type 4 through 9 for interpolation, or a Harrell-Davis estimator
    method = automatic (default) selects fractionalRank for type 3 and akinshin for types 4 through 9.
        Explicit fractionalRank supports types 3 through 9. Type 3 does not accept akinshin.
        Harrell-Davis accepts automatic and akinshin with identical results.
    allocator = allocator retained by the caller for disposal
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = aligned finite nonnegative relative masses with at least one positive weight
Returns:
    A custom-allocated $(REF NearestEvenWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for type 3, $(REF ContinuousWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for types 4 through 9, or $(REF HarrellDavisWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    for direct and midpoint queries with the chosen trimming rule.
    Copies share storage. Queries at zero and one select the positive-weight extrema.
    Dispose once with the original allocator after all copies are finished.
+/
auto makeWeightedQuantileTableSortFirst(QuantileAlgo algorithm, Allocator, Data, Weights)(auto ref Allocator allocator,
    scope auto ref Data data, scope auto ref Weights weights)
    if (validRelativeTableEstimator!algorithm)
{
    return allocatedWeightedQuantileTable!(QuantileAllocation.custom, WeightInterpretation.relative, algorithm)(allocator, data, weights);
}

/// ditto
auto makeWeightedQuantileTableSortFirst(QuantileAlgo algorithm, RelativeQuantileMethod method, Allocator, Data, Weights)(
    auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights)
    if (validRelativeTableEstimator!(algorithm, method))
{
    return allocatedWeightedQuantileTable!(QuantileAllocation.custom, WeightInterpretation.relative, algorithm, method)(allocator, data, weights);
}

private enum validPartitionEstimator(QuantileAlgo algorithm, RelativeQuantileMethod method) =
    (algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm || isTrimmedHarrellDavis!algorithm) &&
    validRelativeQuantileMethod!(algorithm, method);

/++ Attempt to prepare a relative-weight table for inverse CDF and averaged inverse CDF.
The check runs during input validation, before allocating table storage.
Params:
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = equally many finite nonnegative relative weights, at least one positive
Returns:
    A Nullable containing an owning GC-managed table, or null if exact partition sums
    cannot be certified in real or positive-weight observations contain both signs of zero.
    A single positive-weight row always qualifies. Use $(LREF weightedQuantileTableSortFirst)
    for ordered accumulation when the result is null.
+/
auto tryWeightedQuantileTableByPartition(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.gc, WeightInterpretation.relative)(
        context, data, weights);
}

/// Decide explicitly how to answer when partition preparation declines.
@safe pure nothrow unittest
{

    double[3] values = [9, 2, 5];
    double[3] weights = [0.125, 0.5, 0.375];
    auto candidate = tryWeightedQuantileTableByPartition(values, weights);
    const median = candidate.isNull ? weightedQuantileTableSortFirst(values, weights).median
                                    : candidate.get.median;
    assert(median == 3.5);
}

/++ Attempt to prepare a relative-weight table for separately arriving queries.
Construction copies positive-weight rows and leaves both inputs unchanged.
Params:
    algorithm = type 3 through 9, trimmedHarrellDavis or trimmedHarrellDavisMidpoint, used by default at query time
    method = automatic (default) selects fractionalRank for type 3 and akinshin for types 4 through 9.
        Specify fractionalRank for rank interpolation or akinshin for types 4 through 9.
        Both automatic and akinshin use the selected trimmed estimator for Harrell-Davis.
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = aligned finite nonnegative relative masses with at least one positive weight
Returns:
    A Nullable containing a GC-managed $(REF PartitionedFractionalRankQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    or $(REF PartitionedAkinshinQuantileTable, mir, stat, descriptive, univariate, quantiles, tables) for types 3 through 9,
    or a $(REF PartitionedWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables) for both trimmed estimators.
    Construction returns null before allocation for mixed signs of positive-weight zeros
    or uncertified partition sums. Akinshin also requires exact weights relative to the
    maximum and an exact sum of their squares. Trimmed Harrell-Davis requires a certified
    sum of squares after power-of-two scaling. A single positive row always qualifies.
    Copies share mutable storage. Serialize queries through all copies.
+/
auto tryWeightedQuantileTableByPartition(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Data, Weights)(
    scope auto ref Data data, scope auto ref Weights weights)
    if (validPartitionEstimator!(algorithm, method))
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.gc, WeightInterpretation.relative, algorithm, method)(
        context, data, weights);
}

/// Keep the fractional-rank method when partitioning declines.
@safe pure nothrow unittest
{
    import mir.math.common: approxEqual;

    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    int[3] values = [0, 10, 100];
    double[3] weights = [1, 0x1p-80, 1];
    auto candidate = tryWeightedQuantileTableByPartition!(A.type7, M.fractionalRank)(values, weights);
    // The partition grid cannot represent both 1 and this tiny weight exactly.
    assert(candidate.isNull);
    const median = candidate.isNull
        ? weightedQuantileTableSortFirst!(A.type7, M.fractionalRank)(values, weights).median
        : candidate.get.median;
    assert(median == 10);
    // Omitting the method selects Akinshin, whose median is close to 50.
    assert(weightedQuantileTableSortFirst!(A.type7)(values, weights).median.approxEqual(50.0));
}

/// Share one partitioned table between both trimmed Harrell-Davis estimators.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    int[3] values = [20, 0, 10], weights = [1, 2, 3];
    auto candidate = tryWeightedQuantileTableByPartition!(A.trimmedHarrellDavis)(values, weights);
    assert(!candidate.isNull);
    auto table = candidate.get;
    assert(table.median == weightedQuantile!(A.trimmedHarrellDavis)(values, weights, 0.5));
    assert(table.quantile!(A.trimmedHarrellDavisMidpoint)(0.75) ==
        weightedQuantile!(A.trimmedHarrellDavisMidpoint)(values, weights, 0.75));
}

/// Use one partitioned Akinshin table for several continuous estimators.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    int[3] values = [20, 10, 30];
    int[3] weights = [2, 1, 1];
    auto candidate = tryWeightedQuantileTableByPartition!(A.type7)(values, weights);
    assert(!candidate.isNull);
    auto table = candidate.get;
    assert(table.quantile(0.5) == 20);
    assert(table.quantile!(A.type4)(0.5) == weightedQuantile!(A.type4)(values, weights, 0.5));
}

/// Use the same partitions for nearest-even selection and interpolation.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    int[3] values = [20, 0, 10], weights = [1, 1, 2];
    auto table = tryWeightedQuantileTableByPartition!(A.type7, RelativeQuantileMethod.fractionalRank)(
        values, weights);
    assert(!table.isNull);
    assert(table.get.quantile(0.5) == 10);
    assert(table.get.quantile!(A.type3)(0.5) == 10);
    assert(table.get.quantile!(A.type4)(0.5) == 5);
}

/++ Attempt to prepare a relative-weight table for inverse CDF and averaged inverse CDF.
The check runs during input validation, before allocating table storage.
Params:
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = equally many finite nonnegative relative weights, at least one positive
Returns:
    A Nullable containing an owning reference-counted table, or null if exact partition sums
    cannot be certified in real or positive-weight observations contain both signs of zero.
    A single positive-weight row always qualifies. Use $(LREF rcWeightedQuantileTableSortFirst)
    for ordered accumulation when the result is null.
+/
auto tryRcWeightedQuantileTableByPartition(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.rc, WeightInterpretation.relative)(
        context, data, weights);
}

/++ Attempt to prepare a relative-weight table for separately arriving queries.
Construction copies positive-weight rows and leaves both inputs unchanged.
Params:
    algorithm = type 3 through 9, trimmedHarrellDavis or trimmedHarrellDavisMidpoint, used by default at query time
    method = automatic (default) selects fractionalRank for type 3 and akinshin for types 4 through 9.
        Specify fractionalRank for rank interpolation or akinshin for types 4 through 9.
        Both automatic and akinshin use the selected trimmed estimator for Harrell-Davis.
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = aligned finite nonnegative relative masses with at least one positive weight
Returns:
    A Nullable containing a reference-counted $(REF PartitionedFractionalRankQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    or $(REF PartitionedAkinshinQuantileTable, mir, stat, descriptive, univariate, quantiles, tables) for types 3 through 9,
    or a $(REF PartitionedWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables) for both trimmed estimators.
    Construction returns null before allocation for mixed signs of positive-weight zeros
    or uncertified partition sums. Akinshin also requires exact weights relative to the
    maximum and an exact sum of their squares. Trimmed Harrell-Davis requires a certified
    sum of squares after power-of-two scaling. A single positive row always qualifies.
    Copies share mutable storage. Serialize queries through all copies.
+/
auto tryRcWeightedQuantileTableByPartition(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Data, Weights)(
    scope auto ref Data data, scope auto ref Weights weights)
    if (validPartitionEstimator!(algorithm, method))
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.rc, WeightInterpretation.relative, algorithm, method)(
        context, data, weights);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextafter;
    alias A = QuantileAlgo;
    long[5] values = [long.max, 0, long.min, 0, 123];
    double[5] weights = [0.25, 0.125, 0.375, 0.25, 0];
    const sorted = rcWeightedQuantileTableSortFirst(values, weights);
    auto candidate = tryRcWeightedQuantileTableByPartition(values, weights);
    assert(!candidate.isNull);
    auto copy = candidate.get;
    candidate.nullify();
    values[] = 0;
    foreach (boundary; [0.0L, 0.375L, 0.75L, 1.0L])
        foreach (p; [nextafter(boundary, 0.0L), boundary, nextafter(boundary, 1.0L)])
        {
            assert(copy.quantile(p) is sorted.quantile(p));
            assert(copy.quantile!(real, A.type2)(p) is
                sorted.quantile!(real, A.type2)(p));
        }
    assert(copy.interquartileRange!ulong == sorted.interquartileRange!ulong);
    assert(copy.median is sorted.median);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: ldexp;
    enum digits = real.mant_dig < 64 ? real.mant_dig : 64;
    const int[3] values = [1, 3, 2];
    // The total fits even though the largest weight times the row count does not.
    const large = ldexp(1.0L, digits - 1);
    const real[3][2] cases = [[large, 1, 1], [1, 1, large]];
    foreach (ref weights; cases)
    {
        auto partitioned = tryRcWeightedQuantileTableByPartition(values, weights);
        const eager = rcWeightedQuantileTableSortFirst(values, weights);
        assert(!partitioned.isNull && partitioned.get.median is eager.median);
    }
    // Adding a unit requires one more significant bit than the certificate admits.
    const real[3] outside = [large, 1, large];
    assert(tryRcWeightedQuantileTableByPartition(values, outside).isNull);
}

/++ Attempt to prepare a relative-weight table for inverse CDF and averaged inverse CDF.
The check runs during input validation, before allocating table storage.
Params:
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = equally many finite nonnegative relative weights, at least one positive
    allocator = allocator used to allocate and dispose of the table
Returns:
    A Nullable containing an owning custom-allocated table, or null if exact partition sums
    cannot be certified in real or positive-weight observations contain both signs of zero.
    A single positive-weight row always qualifies. Use $(LREF makeWeightedQuantileTableSortFirst)
    for ordered accumulation when the result is null.
    Dispose the contained table once with its allocator after all copies are finished.
+/
auto tryMakeWeightedQuantileTableByPartition(Allocator, Data, Weights)(auto ref Allocator allocator,
    scope auto ref Data data, scope auto ref Weights weights)
{
    return allocatePartitionTable!(QuantileAllocation.custom, WeightInterpretation.relative)(
        allocator, data, weights);
}

/++ Attempt to prepare a relative-weight table for separately arriving queries.
Construction copies positive-weight rows and leaves both inputs unchanged.
Params:
    algorithm = type 3 through 9, trimmedHarrellDavis or trimmedHarrellDavisMidpoint, used by default at query time
    method = automatic (default) selects fractionalRank for type 3 and akinshin for types 4 through 9.
        Specify fractionalRank for rank interpolation or akinshin for types 4 through 9.
        Both automatic and akinshin use the selected trimmed estimator for Harrell-Davis.
    allocator = allocator used to allocate and dispose of the table
    data = one-dimensional observations, finite wherever the paired weight is positive
    weights = aligned finite nonnegative relative masses with at least one positive weight
Returns:
    A Nullable containing a custom-allocated $(REF PartitionedFractionalRankQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)
    or $(REF PartitionedAkinshinQuantileTable, mir, stat, descriptive, univariate, quantiles, tables) for types 3 through 9,
    or a $(REF PartitionedWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables) for both trimmed estimators.
    Construction returns null before allocation for mixed signs of positive-weight zeros
    or uncertified partition sums. Akinshin also requires exact weights relative to the
    maximum and an exact sum of their squares. Trimmed Harrell-Davis requires a certified
    sum of squares after power-of-two scaling. A single positive row always qualifies.
    Copies share mutable storage. Serialize queries through all copies.
    Dispose once with the original allocator after all copies are finished.
+/
auto tryMakeWeightedQuantileTableByPartition(QuantileAlgo algorithm,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Allocator, Data, Weights)(
    auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights)
    if (validPartitionEstimator!(algorithm, method))
{
    return allocatePartitionTable!(QuantileAllocation.custom, WeightInterpretation.relative, algorithm, method)(
        allocator, data, weights);
}

version (mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    QuantileTestAllocator!() allocator;
    double[4] values = [3, 1, -0.0, 0.0];
    double[4] weights = [double.min_normal, 1, 0, 0];
    assert(tryMakeWeightedQuantileTableByPartition(allocator, values, weights).isNull);
    weights = [1, 0, 1, 1];
    assert(tryMakeWeightedQuantileTableByPartition(allocator, values, weights).isNull);
    assert(tryMakeWeightedQuantileTableByPartition!(QuantileAlgo.type3)(allocator, values, weights).isNull);
    assert(allocator.allocations == 0);
    weights = [0, 0, 1, 0];
    auto one = tryMakeWeightedQuantileTableByPartition(allocator, values, weights);
    assert(!one.isNull && one.get.median is -0.0);
    assert(allocator.allocations == 1);
    one.get.dispose(allocator);
    assert(allocator.releases == 1);
    weights = [2, 1, 1, 0];
    auto candidate = tryMakeWeightedQuantileTableByPartition(allocator, values, weights);
    assert(!candidate.isNull && candidate.get.length == 3 && candidate.get.median == 2);
    candidate.get.dispose(allocator);
    assert(allocator.allocations == 3 && allocator.releases == 3);
    auto ranks = tryMakeWeightedQuantileTableByPartition!(QuantileAlgo.type7, RelativeQuantileMethod.fractionalRank)(
        allocator, values, weights);
    assert(!ranks.isNull && ranks.get.quantile(0.5) == 2);
    ranks.get.dispose(allocator);
    assert(allocator.allocations == 5 && allocator.releases == 5);
    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(tryMakeWeightedQuantileTableByPartition(failing, values, weights));
    assert(failing.releases == 1);
}

version (mir_stat_test)
@system unittest
{
    import std.exception : assertThrown;
    alias A = QuantileAlgo;
    QuantileTestAllocator!() allocator;
    double[4] x = [0, 0, 1e20, -0.0];
    // Near p=0.5, changing normalization for [1, 2, 3] can introduce a
    // contribution from the outlier. Decline before allocating any storage.
    double[4] w = [1, 2, 3, 0];
    assert(tryMakeWeightedQuantileTableByPartition!(A.type4)(allocator, x, w).isNull);
    w = [1, 2, 1, 1];
    assert(tryMakeWeightedQuantileTableByPartition!(A.type7)(allocator, x, w).isNull);
    w = [1, 0x1p-32, 1, 0];
    assert(tryMakeWeightedQuantileTableByPartition!(A.type7)(allocator, x, w).isNull);
    assert(allocator.allocations == 0);
    w = [0, 0, 0, 3];
    auto one = tryMakeWeightedQuantileTableByPartition!(A.type7)(allocator, x, w);
    assert(!one.isNull && one.get.quantile(0.5) is -0.0);
    one.get.dispose(allocator);
    assert(allocator.allocations == 1 && allocator.releases == 1);
    w = [1, 2, 1, 0];
    auto candidate = tryMakeWeightedQuantileTableByPartition!(A.type7)(allocator, x, w);
    assert(!candidate.isNull && candidate.get.quantile(0.5) == 0);
    candidate.get.dispose(allocator);
    assert(allocator.allocations == 3 && allocator.releases == 3);
    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(tryMakeWeightedQuantileTableByPartition!(A.type7)(failing, x, w));
    assert(failing.releases == 1);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import std.traits: Unqual;
    double[10] data = [double.nan, 99, 10, 99, 2, 99, 2, 99, 0, 99];
    int[10] weights = [0, 99, 2, 99, 1, 99, 1, 99, 2, 99];
    auto values = data[].sliced.stride(2);
    auto masses = weights[].sliced.stride(2);
    auto original = rcWeightedQuantileTable(values, masses);
    const table = original;
    original = typeof(original).init;
    assert(table.length == 4);
    static assert(!__traits(compiles, table.quantile!(QuantileAlgo.type7)(0.5)));
    static assert(!__traits(compiles, table.quantile(1)));
    static foreach (algorithm; [QuantileAlgo.type1, QuantileAlgo.type2])
    {
        foreach (p; [0.0, 0.25, 1.0 / 3, 0.5, 2.0 / 3, 0.75, 1.0])
            assert(table.quantile!algorithm(p) == rcWeightedQuantile!algorithm(values, masses, p));
        assert(table.interquartileRange!algorithm == rcWeightedInterquartileRange!algorithm(values, masses));
    }
    assert(table.median == rcWeightedMedian(values, masses));
    data[] = 123;
    weights[] = 0;
    assert(table.quantile(0.0) == 0 && table.quantile(1.0) == 10);
    assert(table.median == 2);

    const long[2] large = [long.max - 2, long.max - 1];
    const int[2] equal = [1, 1];
    const exact = rcWeightedQuantileTable(large, equal);
    static assert(is(Unqual!(typeof(exact.quantile(0.5))) == long));
    assert(exact.quantile(0.5) == long.max - 2);
    assert(exact.interquartileRange == 1);
    assert(exact.interquartileRange!double == 1);
    const long[2] extremes = [long.min, long.max];
    const wide = rcWeightedQuantileTable(extremes, equal);
    assert(wide.interquartileRange!ulong == ulong.max);
}

version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    struct Allocator
    {
        enum alignment = Mallocator.alignment;
        size_t allocations, releases;
        @disable this(this);
        void[] allocate(size_t n) @system pure nothrow @nogc
        { ++allocations; return Mallocator.instance.allocate(n); }
        bool deallocate(void[] p) @system pure nothrow @nogc
        { ++releases; return Mallocator.instance.deallocate(p); }
    }
    Allocator allocator;
    int[2] data = [0, 10], weights = [1, 1];
    auto table = makeWeightedQuantileTable(allocator, data, weights);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    const copy = table;
    data[] = 100;
    assert(copy.median == 5);
    assert(copy.interquartileRange == 10);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    table.dispose(allocator);
    assert(table.length == 0);
    assert(allocator.releases == 1);
    table.dispose(allocator);
    assert(allocator.releases == 1);
}

version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    const int[2] data = [0, 10];
    foreach (bad; [double.nan, double.infinity, -1.0])
        assertThrown!AssertError(weightedQuantileTable(data, [bad, 1.0]));
    assertThrown!AssertError(weightedQuantileTable(data, [0, 0]));
    assertThrown!AssertError(weightedQuantileTable(data, [1]));
    assertThrown!AssertError(weightedQuantileTable([double.nan, 1], [1, 1]));
    auto table = weightedQuantileTable(data, [1, 1]);
    // Even in @system code, result types follow weightedQuantile's numeric contract.
    static assert(!__traits(compiles, table.quantile!(int*)(0.5)));
    static assert(!__traits(compiles, table.quantile!bool(0.5)));
    static assert(__traits(compiles, table.quantile!int(0.5)));
    static assert(__traits(compiles, table.quantile!real(0.5)));
    foreach (bad; [double.nan, double.infinity, -0.1, 1.1])
        assertThrown!AssertError(table.quantile(bad));
    table = typeof(table).init;
    assertThrown!AssertError(table.median);
    const long[2] extremes = [long.min, long.max];
    auto wide = weightedQuantileTable(extremes, [1, 1]);
    assertThrown!AssertError(wide.interquartileRange);

    // Throw during copying, after validation has read each observation.
    size_t reads;
    double readValue(int x)
    {
        if (++reads > 2) throw new Exception("input read failure");
        return x;
    }
    QuantileTestAllocator!() allocator;
    assertThrown!Exception(makeWeightedQuantileTable(allocator, data[].sliced.map!readValue, [1, 1]));
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// Both result-storage paths release scratch when evaluation fails.
version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    double[3] values = [0, 2, 10];
    double[3] weights = [1e-30, 1, 1];
    double[2] invalid = [0.25, 2];
    static double readProbability(double probability)
    {
        if (probability > 1) throw new Exception("probability read failed");
        return probability;
    }
    auto probabilities = invalid[].sliced.map!readProbability;
    static foreach (algorithm; [QuantileAlgo.type2,
        QuantileAlgo.type7])
    {{
        QuantileTestAllocator!() fixedAllocator, sliceAllocator;
        assertThrown!Exception((allocatedWeightedQuantile!(double, WeightInterpretation.relative, algorithm,
            QuantileAllocation.custom, 2)(fixedAllocator, weights, values, probabilities)));
        assert(fixedAllocator.allocations == 1 && fixedAllocator.releases == 1);
        assertThrown!Exception(makeWeightedQuantile!algorithm(sliceAllocator, values, weights, probabilities));
        assert(sliceAllocator.allocations == 2 && sliceAllocator.releases == 2);
    }}
}

/++
Computes the weighted median using the averaged inverse empirical CDF.

Sort the observations and add their weights until reaching half the total
weight. If the cumulative weight is exactly half, average that observation
and the next positive-weight observation. Otherwise, return the observation
that takes the cumulative weight past half.

For example, values [0, 10] with weights [1, 1] have median 5; with weights
[1, 3], their weighted median is 10. Use this function for a single measure
of the center when some observations deserve more weight than others.
With equal weights it follows the ordinary $(REF median, mir, stat, descriptive, univariate, quantiles, ordinary) convention.
With whole-number counts it follows the median of the expanded sample:
[0, 10] with counts [1, 3] represents [0, 10, 10, 10].

Weights are relative masses: multiplying every weight by the same positive
factor leaves the mathematical result unchanged. This function is equivalent
to $(D rcWeightedQuantile!(F, QuantileAlgo.type2)(data, weights, 0.5)).
It has one fixed convention, just as $(REF median, mir, stat, descriptive, univariate, quantiles, ordinary) does. To choose another
convention, use $(LREF weightedQuantile) or $(LREF rcWeightedQuantile) at 0.5.
For example, type1 selects 0 rather than 5 for [0, 10] with equal weights;
use that convention when the result must be an observed value.

Inputs are not modified. Sorting uses reference-counted scratch storage.
Only one-dimensional inputs are supported. Weights must be finite and
nonnegative, with at least one positive weight; observations with zero weight
are excluded. Other input requirements and floating-point limits follow
$(LREF weightedQuantile), including its type 2 cumulative-boundary comparison. Large integral observations can lose precision
in the floating-point result.

Params:
    F = floating-point result type; inferred as for type2 when omitted
+/
template rcWeightedMedian(F)
    if (isFloatingPoint!F)
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = nonnegative finite relative weights
    +/
    F rcWeightedMedian(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        return rcWeightedQuantile!(F, QuantileAlgo.type2)(
            data, weights, 0.5);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        rows = positive-weight rows in ascending value and then raw weight order,
            borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The scalar weighted median, averaging adjacent observations when their cumulative boundary matches the half-mass query.
    +/
    F rcWeightedMedian(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return rcWeightedQuantile!(F, QuantileAlgo.type2)(rows, 0.5);
    }
}

/// ditto
auto rcWeightedMedian(Data, Weights)(
    scope auto ref Data data, scope auto ref Weights weights)
{
    alias F = WeightedQuantileResult!(Data, QuantileAlgo.type2);
    return .rcWeightedMedian!F(data, weights);
}

/// ditto
auto rcWeightedMedian(Rows)(scope auto ref Rows rows)
    if (isSortedWeightedObservations!Rows)
{
    return rcWeightedQuantile!(QuantileAlgo.type2)(rows, 0.5);
}

///
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    const int[2] values = [0, 10];
    const int[2] equal = [1, 1], counts = [1, 3];
    assert(rcWeightedMedian(values, equal) == 5);
    assert(rcWeightedMedian(values, counts) == 10);
    const double[2] proportions = [0.25, 0.75];
    assert(rcWeightedMedian(values, proportions) == 10);
    assert(rcWeightedQuantile!(QuantileAlgo.type1)(values, equal, 0.5) == 0);
}

version(mir_stat_test)
@system unittest
{
    import core.exception: AssertError;
    import std.exception: assertThrown;
    double[2] values = [0, 10];
    assertThrown!AssertError(rcWeightedMedian(values, [0, 0]));
    assertThrown!AssertError(rcWeightedMedian(values, [1, -1]));
    assertThrown!AssertError(rcWeightedMedian(values, [1]));
    assertThrown!AssertError(rcWeightedMedian(values[0 .. 0], values[0 .. 0]));
    assertThrown!AssertError(rcWeightedMedian(values, [1, double.infinity]));
}

version(mir_stat_test) @safe pure nothrow unittest
{
    import std.math : abs;
    long[4] shifted = [long.max - 1, long.max - 1, long.max, long.max];
    long[4] small = [0, 0, 1, 1];
    int[4] unit = 1;
    static foreach (a; [QuantileAlgo.type5, QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
        assert(abs(weightedInterquartileRange!a(shifted, unit) - weightedInterquartileRange!a(small, unit)) < 1e-12);
    int[4] weights = [1, 2, 2, 4];
    assert(weightedInterquartileRange!(QuantileAlgo.type7, RelativeQuantileMethod.fractionalRank)(shifted, weights) ==
        weightedInterquartileRange!(QuantileAlgo.type7, RelativeQuantileMethod.fractionalRank)(small, weights));

    // The zero-weight outlier must disappear before choosing the origin.
    // Neither end of the input is the minimum positive-weight observation.
    long[5] unordered = [long.min + 2, long.max, long.min, long.min + 3, long.min + 1];
    int[5] masses = [2, 0, 1, 4, 3];
    long[4] translated = [0, 1, 2, 3];
    int[4] orderedMasses = [1, 3, 2, 4];
    static foreach (a; [QuantileAlgo.type7, QuantileAlgo.trimmedHarrellDavis])
        assert(abs(rcWeightedInterquartileRange!a(unordered, masses) -
            weightedInterquartileRangeAssumeSorted!a(translated, orderedMasses)) < 1e-12);

    // A positive-weight outlier lies outside both quartiles' support.
    long[5] wide = [0, long.max - 3, long.max - 2, long.max - 1, long.max];
    long[5] centered = [-long.max, -3, -2, -1, 0];
    int[5] ones = 1;
    double[5] unequal = [1, 4, 3, 2, 3];
    static foreach (method; [RelativeQuantileMethod.akinshin, RelativeQuantileMethod.fractionalRank])
    {{
        alias iqr = weightedInterquartileRange!(QuantileAlgo.type7, method);
        assert(iqr(wide, ones) == 2);
        auto expected = weightedQuantile!(QuantileAlgo.type7, method)(centered, unequal, [0.25, 0.75]);
        assert(abs(iqr(wide, unequal) - (expected[1] - expected[0])) < 1e-12);
    }}
}

/++
Difference between the weighted 75th and 25th percentiles.

Use this measure of spread when the middle half of the weighted distribution
is more useful than a standard deviation that is sensitive to extreme values.
The result has the same units as the observations. Inputs are not modified.

Choose a function family and quantile estimator:
$(UL
    $(LI With relative weights, $(D type1), the default, selects observed values at the two
        cumulative-weight thresholds. Use it to describe a weighted distribution.)
    $(LI $(REF rcFrequencyInterquartileRange, mir, stat, descriptive, univariate, quantiles, frequency) with types 1 through 9 (default type7) uses
        whole-number occurrence counts and the corresponding expanded-sample
        quantile convention. Rescaling counts changes the sample.)
    $(LI For relative estimators, scaling
        all weights by a common positive factor leaves the mathematical result
        unchanged. See $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common) for their definitions.)
)
For example, values [0, 10] with counts [1, 3] represent [0, 10, 10, 10].
The inverse-CDF quartiles are 0 and 10, giving a spread of 10. Frequency type 7
interpolates the lower quartile to 7.5, giving a spread of 2.5. These are
alternative quantile conventions, not sample-variance corrections.

Both quartiles share one sorted workspace, using reference-counted scratch
storage as in $(LREF rcWeightedQuantile). Input requirements, zero-weight
exclusion, weight validation, and algorithm-specific limits follow
$(LREF weightedQuantile). Only one-dimensional inputs are supported.

For types 1 and 3 with integral observations, subtract selected observations
before conversion to preserve small differences at large offsets. An integral
result must fit the result type. Other cases use real intermediates and convert
the final difference to the result type. Interpolated quartiles are still
rounded separately in real, so a large common offset can hide a small spread;
real precision depends on the compiler and platform.

Params:
    F = result type; inferred as for weightedQuantile when omitted
    algorithm = type1 by default
    method = relative estimation method for both quartiles, defaulting to automatic
+/
template rcWeightedInterquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
    +/
    F rcWeightedInterquartileRange(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        QuantileContext context;
        return allocatedWeightedSpread!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc, false, method)(context, data, weights);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        rows = positive-weight rows in ascending value and then raw weight order,
            borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The weighted 75th percentile minus the weighted 25th percentile as F.
    +/
    F rcWeightedInterquartileRange(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        QuantileContext context;
        return allocatedWeightedSpread!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc, true, method)(
            context, rows.values, rows.weights);
    }
}

/// ditto
template rcWeightedInterquartileRange(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto rcWeightedInterquartileRange(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        alias F = WeightedQuantileResult!(Data, algorithm);
        return .rcWeightedInterquartileRange!(F, algorithm, method)(data, weights);
    }

    /// ditto
    auto rcWeightedInterquartileRange(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        alias F = WeightedQuantileResult!(typeof(rows.values), algorithm);
        return .rcWeightedInterquartileRange!(F, algorithm, method)(rows);
    }
}

version(mir_stat_test) @system unittest
{
    import std.experimental.allocator.mallocator : Mallocator;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const double[4] values = [0, 1, 10, 100];
    const int[4] weights = [1, 6, 2, 1];
    auto rows = assumeWeightedSorted(values[], weights[]);
    auto q = weightedQuantile!(A.type7, M.fractionalRank)(values, weights, [0.25, 0.75]);
    const spread = q[1] - q[0];
    assert(spread == 4.5);
    assert(weightedInterquartileRange!(A.type7, M.fractionalRank)(values, weights) == spread);
    assert(weightedInterquartileRange!(A.type7, M.fractionalRank)(rows) == spread);
    assert(weightedInterquartileRangeAssumeSorted!(A.type7, M.fractionalRank)(values, weights) == spread);
    assert(rcWeightedInterquartileRange!(A.type7, M.fractionalRank)(rows) == spread);
    assert(makeWeightedInterquartileRange!(float, A.type7, M.fractionalRank)(
        Mallocator.instance, values, weights) == spread);
    assert(weightedInterquartileRange!(A.type7, M.akinshin)(rows) == weightedInterquartileRange!(A.type7)(rows));
    static assert(!__traits(compiles, weightedInterquartileRange!(A.type3, M.akinshin)(rows)));
}

/// The quantile convention determines the spread of the same weighted data.
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : rcFrequencyInterquartileRange;

    import mir.math.common: approxEqual;
    double[2] values = [0, 10];
    int[2] counts = [1, 3];
    double[2] probabilities = [0.25, 0.75];
    assert(rcWeightedInterquartileRange(values, counts) == 10);
    assert(rcWeightedInterquartileRange(values, probabilities) == 10);
    assert(rcFrequencyInterquartileRange!(QuantileAlgo.type7)(values, counts).approxEqual(2.5));
}

/++
Compute a weighted median using caller-selected scratch allocation.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Uses the fixed averaged inverse-CDF convention of $(LREF weightedMedian).
For values [0, 10] and equal weights the result is 5. Inputs remain unchanged;
there is no input-modification option. All temporary storage uses allocator
and is released before return, including on exceptions. The scalar result
requires no disposal. Attributes depend on the allocator.

Params:
    F = floating-point result type, inferred as for weightedMedian when omitted
+/
template makeWeightedMedian(F)
    if (isFloatingPoint!F)
{
    /++
    Params:
        allocator = allocator for temporary storage
        data = observations corresponding to the weights
        weights = nonnegative finite relative weights
    +/
    F makeWeightedMedian(Allocator, Data, Weights)(auto ref Allocator allocator,
        scope auto ref Data data, scope auto ref Weights weights)
    {
        return makeWeightedQuantile!(F, QuantileAlgo.type2)(
            allocator, data, weights, 0.5);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        allocator = allocator for temporary weighted quantile storage
        rows = positive-weight rows in ascending value and then raw weight order,
            borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The scalar weighted median, averaging adjacent observations when their cumulative boundary matches the half-mass query.
    +/
    F makeWeightedMedian(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return makeWeightedQuantile!(F, QuantileAlgo.type2)(allocator, rows, 0.5);
    }
}

/// ditto
auto makeWeightedMedian(Allocator, Data, Weights)(auto ref Allocator allocator,
    scope auto ref Data data, scope auto ref Weights weights)
{
    alias F = WeightedQuantileResult!(Data, QuantileAlgo.type2);
    return .makeWeightedMedian!F(allocator, data, weights);
}

/// ditto
auto makeWeightedMedian(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
    if (isSortedWeightedObservations!Rows)
{
    return makeWeightedQuantile!(QuantileAlgo.type2)(allocator, rows, 0.5);
}

/++
Compute a weighted interquartile range using caller-selected scratch allocation.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Uses the definitions, result types, and numerical limits of
$(LREF weightedInterquartileRange). Both quartiles share one sorted workspace;
the pair of quantiles needs no separate allocation. Inputs remain unchanged.
All scratch uses allocator and is released before return, including on
exceptions. The scalar result requires no disposal. Attributes depend on the
allocator. Choose algorithm for the statistical convention and allocator for
storage management; there is no input-modification option.

Params:
    F = output type, inferred as for weightedInterquartileRange when omitted
    algorithm = type1 by default
    method = relative estimation method for both quartiles, defaulting to automatic
+/
template makeWeightedInterquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method) &&
        (isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /++
    Params:
        allocator = allocator for temporary storage
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
    +/
    F makeWeightedInterquartileRange(Allocator, Data, Weights)(auto ref Allocator allocator,
        scope auto ref Data data, scope auto ref Weights weights)
    {
        return allocatedWeightedSpread!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom, false, method)(allocator, data, weights);
    }

    /++ Query an ordered observation/weight pair.
    Params:
        allocator = allocator for temporary weighted quantile storage
        rows = positive-weight rows in ascending value and then raw weight order,
            borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The weighted 75th percentile minus the weighted 25th percentile as F.
    +/
    F makeWeightedInterquartileRange(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return allocatedWeightedSpread!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom, true, method)(
            allocator, rows.values, rows.weights);
    }
}

/// ditto
template makeWeightedInterquartileRange(QuantileAlgo algorithm = QuantileAlgo.type1,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto makeWeightedInterquartileRange(Allocator, Data, Weights)(auto ref Allocator allocator,
        scope auto ref Data data, scope auto ref Weights weights)
    {
        alias F = WeightedQuantileResult!(Data, algorithm);
        return .makeWeightedInterquartileRange!(F, algorithm, method)(allocator, data, weights);
    }

    /// ditto
    auto makeWeightedInterquartileRange(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        alias F = WeightedQuantileResult!(typeof(rows.values), algorithm);
        return .makeWeightedInterquartileRange!(F, algorithm, method)(allocator, rows);
    }
}

/// A custom allocator controls scratch; all four results are scalars.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.ordinary : makeInterquartileRange, makeMedian;

    import std.experimental.allocator.mallocator: Mallocator;
    double[4] data = [0, 2, 6, 10];
    int[4] weights = [1, 2, 1, 2];
    assert(makeMedian(Mallocator.instance, data) == 4);
    assert(makeWeightedMedian(Mallocator.instance, data, weights) == 4);
    assert(makeInterquartileRange(Mallocator.instance, data) == 5.5);
    assert(makeWeightedInterquartileRange(Mallocator.instance, data, weights) == 8);
    // Permit rearrangement to avoid allocating the ordinary median workspace.
    assert(makeMedian!true(Mallocator.instance, data) == 4);
}

/++
Compute raw weighted median absolute deviation using caller-selected scratch allocation.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Uses the definitions, result types, and numerical limits of
$(LREF weightedMedianAbsoluteDeviation). Both median stages default to
type2, matching $(LREF weightedMedian). Each deviation retains
its observation's original weight. For [0, 10] with equal weights the default
MAD is 5; choosing type1 gives 0. Allocator choice does not change this
statistical convention, and no normal-distribution scaling factor is applied.

All temporary buffers, including both weighted quantile workspaces, use
allocator and are released before return, including on exceptions. The scalar
result needs no disposal. Attributes depend on the allocator and input
operations. Both observations and weights remain unchanged; there is no
input-modification option. Use this function to control temporary allocation
while retaining weighted MAD's integral-offset and overflow safeguards.

Params:
    F = output type, promoted as for weightedMedianAbsoluteDeviation
    algorithm = type2 by default
    method = relative estimation method for both the center and the median of the deviations, defaulting to automatic
+/
template makeWeightedMedianAbsoluteDeviation(F, QuantileAlgo algorithm = QuantileAlgo.type2,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method))
{
    /++
    Params:
        allocator = allocator for temporary storage
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
    +/
    meanType!F makeWeightedMedianAbsoluteDeviation(Allocator, Data, Weights)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights)
    {
        return allocatedWeightedMAD!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.custom, method)(allocator, data, weights);
    }
}

/// ditto
template makeWeightedMedianAbsoluteDeviation(QuantileAlgo algorithm = QuantileAlgo.type2,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto makeWeightedMedianAbsoluteDeviation(Allocator, Data, Weights)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights)
    {
        import mir.primitives: DeepElementType;
        return .makeWeightedMedianAbsoluteDeviation!(DeepElementType!Data, algorithm, method)(allocator, data, weights);
    }
}

/// Allocator selection leaves the raw MAD convention unchanged.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.ordinary : makeMedianAbsoluteDeviation;

    import std.experimental.allocator.mallocator: Mallocator;
    const double[4] values = [0, 2, 6, 10];
    const int[4] weights = [1, 1, 1, 1];
    assert(makeMedianAbsoluteDeviation(Mallocator.instance, values) == 3);
    assert(makeWeightedMedianAbsoluteDeviation(Mallocator.instance, values, weights) == 3);
    const int[2] pair = [0, 10], equal = [1, 1];
    assert(makeWeightedMedianAbsoluteDeviation(Mallocator.instance, pair, equal) == 5);
    assert(makeWeightedMedianAbsoluteDeviation!(QuantileAlgo.type1)(Mallocator.instance, pair, equal) == 0);
}

/++
Weighted median of the absolute distances from the weighted median.

Use this raw measure of spread when extreme observations should have less
influence than they have on standard deviation. The same
$(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common) is used to find the center and to summarize the
absolute deviations. Each deviation retains its observation's original weight.
The result has the same units as the observations; no normal-distribution
consistency factor or sample-variance correction is applied.

The relative-weight default, $(D type2), uses the same convention as
$(LREF weightedMedian) for both stages: average adjacent observations when their
cumulative boundary matches the half-mass query. With equal weights this follows ordinary
$(REF medianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, ordinary); whole-number counts follow the MAD of the
expanded sample. For values [0, 10] with equal weights, the center is 5,
both absolute deviations are 5, and MAD is 5.

Choose $(D type1) when both quantile stages should select an observed
value instead of averaging at a boundary. For the same example it selects
center 0, then deviation 0, giving MAD 0. Use $(REF rcFrequencyMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, frequency) with
types 1 through 9 to use expanded-sample quantiles with whole-number counts.
The default, type7, also gives MAD 5. Fractional relative weights are
accepted by the default, so no frequency option is needed just to match the
usual median convention.

Other relative-weight definitions are described in $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common).
Multiplying relative weights by a common positive factor leaves the
mathematical result unchanged. These choices describe quantile conventions,
not sample-variance corrections.

Input requirements and algorithm-specific numerical limits follow
$(LREF weightedQuantile). Observations and weights must be one-dimensional
and have matching lengths. Weights must be finite and nonnegative, with at
least one positive weight. Zero-weight observations are excluded, including
nonfinite observations.

Inputs are not modified. Reference-counted scratch storage holds deviations
and the weighted quantile workspaces. Each quantile stage orders its own
workspace by value and weight. Storage is O(n), and a stage that requires
sorting takes O(n log n) time.

Integral observations are shifted by their smallest positive-weight value
using exact unsigned differences before interpolation. Inverse-CDF centers
and deviations remain integral until the final conversion. Other algorithms
use real intermediates; interpolation and centering can still lose precision
when the data span a very wide range. Floating-point deviations are halved
when needed to avoid overflow, and the scale is restored after the second
quantile. Results are converted to the requested floating type only at the
end. The precision and range of real depend on the compiler and platform.

Params:
    F = result type, promoted to floating point as for medianAbsoluteDeviation
    algorithm = type2 by default
    method = relative estimation method for both the center and the median of the deviations, defaulting to automatic
+/
template rcWeightedMedianAbsoluteDeviation(F, QuantileAlgo algorithm = QuantileAlgo.type2,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (!is(F : RelativeQuantileMethod) && validRelativeQuantileMethod!(algorithm, method))
{
    /++
    Params:
        data = observations corresponding to the weights
        weights = finite nonnegative relative weights
    +/
    meanType!F rcWeightedMedianAbsoluteDeviation(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        QuantileContext context;
        return allocatedWeightedMAD!(F, WeightInterpretation.relative, algorithm, QuantileAllocation.rc, method)(context, data, weights);
    }
}

/// ditto
template rcWeightedMedianAbsoluteDeviation(QuantileAlgo algorithm = QuantileAlgo.type2,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic)
    if (validRelativeQuantileMethod!(algorithm, method))
{
    /// ditto
    auto rcWeightedMedianAbsoluteDeviation(Data, Weights)(
        scope auto ref Data data, scope auto ref Weights weights)
    {
        import mir.primitives: DeepElementType;
        return .rcWeightedMedianAbsoluteDeviation!(DeepElementType!Data, algorithm, method)(data, weights);
    }
}

version(mir_stat_test) @system unittest
{
    import std.experimental.allocator.mallocator : Mallocator;
    import std.math : abs;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const int[4] values = [0, 1, 10, 100], weights = [1, 6, 2, 1];
    const center = weightedQuantile!(A.type7, M.fractionalRank)(values, weights, 0.5);
    double[4] deviations;
    foreach (i, x; values) deviations[i] = abs(x - center);
    const expected = weightedQuantile!(A.type7, M.fractionalRank)(deviations, weights, 0.5);
    import mir.math.common : approxEqual;
    assert(weightedMedianAbsoluteDeviation!(A.type7, M.fractionalRank)(values, weights).approxEqual(expected));
    const double[4] floating = [0, 1, 10, 100];
    assert(rcWeightedMedianAbsoluteDeviation!(A.type7, M.fractionalRank)(floating, weights).approxEqual(expected));
    assert(makeWeightedMedianAbsoluteDeviation!(double, A.type7, M.fractionalRank)(
        Mallocator.instance, values, weights).approxEqual(expected));
    static assert(!__traits(compiles, weightedMedianAbsoluteDeviation!(A.harrellDavis, M.fractionalRank)(values, weights)));
}

/// Choose the convention that matches the meaning of your observations.
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : rcFrequencyMedianAbsoluteDeviation;

    double[2] values = [0, 10];
    int[2] counts = [1, 1];
    assert(rcWeightedMedianAbsoluteDeviation(values, counts) == 5);
    assert(rcWeightedMedianAbsoluteDeviation!(QuantileAlgo.type1)(values, counts) == 0);
    assert(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(values, counts) == 5);
    assert(rcWeightedMedianAbsoluteDeviation!(QuantileAlgo.type2)(values, counts) == 5);
    double[3] data = [0, 10, 1000];
    double[3] emphasis = [2, 3, 1];
    // The weighted median is 10. Distances [10, 0, 990] keep weights [2, 3, 1].
    // Half the deviation mass is at 0, so average 0 and 10.
    assert(rcWeightedMedianAbsoluteDeviation(data, emphasis) == 5);
}

// Compare the binary search with a linear normalized-boundary reference,
// including adjacent probabilities and cumulative masses that round together.
version(mir_stat_test)
@safe pure nothrow @nogc
private void testWeightedInverseBoundaries(P, bool averaged)()
{
    import std.math: nextafter;
    enum interpretation = WeightInterpretation.relative;
    enum algorithm = averaged ? QuantileAlgo.type2
                              : QuantileAlgo.type1;
    WeightedQuantileEntry!(double, interpretation, algorithm)[32] entries;
    foreach (n; 2 .. entries.length + 1)
    foreach (kind; 0 .. 4)
    foreach (duplicates; [false, true])
    {
        real cumulative = 0;
        foreach (i; 0 .. n)
        {
            if (kind == 0)
                cumulative += 1;
            else if (kind == 1)
                cumulative += (1 + (i * 3) % 8) / 8.0L;
            else if (kind == 2)
                cumulative = 1 + cast(real)i * real.epsilon / 16;
            else
                cumulative = (i + 1) * (real.min_normal * real.epsilon);
            entries[i] = typeof(entries[0])(duplicates ? i / 3 : i, cumulative);
        }
        foreach (j; 0 .. n)
        {
            const center = cast(P)(entries[j].cumulative / cumulative);
            foreach (P p; [nextafter(center, P(0)), center, nextafter(center, P(1))])
            {
                // Walk distinct values in order, independent of the initial
                // binary lookup or any cached partition decisions.
                double expected = p == 0 ? entries[0].value : entries[n - 1].value;
                if (p > 0 && p < 1)
                {
                    real previous = 0;
                    for (size_t i; i < n;)
                    {
                        const value = entries[i++].value;
                        while (i < n && entries[i].value == value) ++i;
                        if (i == n) break;
                        size_t following = i + 1;
                        while (following < n && entries[following].value == entries[i].value)
                            ++following;
                        const mass = entries[i - 1].cumulative;
                        const cmp = compareRelativeCdfBoundary!algorithm(
                            p, previous, mass, entries[following - 1].cumulative, cumulative);
                        if (cmp <= 0)
                        {
                            expected = averaged && cmp == 0 ? (value + entries[i].value) / 2 : value;
                            break;
                        }
                        previous = mass;
                    }
                }
                assert((weightedQuantileAt!(double, interpretation, algorithm)(entries[0 .. n], p, 1)) == expected);
            }
        }
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    testWeightedInverseBoundaries!(float, false)();
    testWeightedInverseBoundaries!(double, false)();
    testWeightedInverseBoundaries!(real, false)();
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    testWeightedInverseBoundaries!(float, true)();
    testWeightedInverseBoundaries!(double, true)();
    testWeightedInverseBoundaries!(real, true)();
}

// Exercise preparation and both allocation paths at an equal-weight boundary.
version(mir_stat_test)
@safe unittest
{
    import std.math: nextafter;
    double[6] values = [0, 1, 2, 3, 4, 5];
    double[6] weights = [1, 1, 1, 1, 1, 1];
    const boundary = 5.0L / 6;
    const above = nextafter(boundary, 1.0L);
    assert(weightedQuantile(values[], weights[], boundary) == 4);
    assert(weightedQuantile(values[], weights[], above) == 5);
    assert((weightedQuantile!(QuantileAlgo.type2)(values[], weights[], boundary)) == 4.5);
    assert((weightedQuantile!(QuantileAlgo.type2)(values[], weights[], above)) == 5);
    assert(rcWeightedQuantile(values[], weights[], above) == 5);
}

// Exact-rational references evaluated for binary input weights, with no absolute
// tolerance that could let a lost (zero) result pass. Also exercise reflected
// windows, input permutation, zero-weight exclusion and batch probabilities.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    struct Case { real tiny, endpoint, rcMedian; }
    static immutable cases = [
        Case(0x1p-50L, 4.440892098500645883217157197656665e-16L,
            2.960594732333753403999368518280760e-16L),
        Case(0x1p-70L, 4.235164736271501695359549123741567e-22L,
            2.823443157514334463563466551644588e-22L),
        Case(0x1p-100L, 3.944304526105059027058642826429489e-31L,
            2.629536350736706018039095217611362e-31L)];
    foreach (c; cases)
    foreach (scale; [0x1p-400L, 1.0L, 0x1p400L])
    {
        real[3] points = [0, 1, 2], weights = [scale, c.tiny * scale, scale];
        assert(rcWeightedQuantile!(QuantileAlgo.type7)(points, weights, c.tiny)
            .approxEqual(c.endpoint, 1e-14L, 0.0L));
        real[5] x = [2, -1, 1, 0, real.nan];
        real[5] w = [c.tiny * scale, scale, scale, scale, 0];
        real[5] reflected = [-2, 1, -1, 0, real.nan];
        static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
        {{
            alias q = rcWeightedQuantile!algorithm;
            assert(q(x, w, 0.5L).approxEqual(c.rcMedian, 1e-14L, 0.0L));
            assert(q(reflected, w, 0.5L).approxEqual(-c.rcMedian, 1e-14L, 0.0L));
            auto results = q(x, w, 0.0L, 0.5L, 1.0L);
            assert(results[0] == -1 && results[2] == 2);
            assert(results[1].approxEqual(c.rcMedian, 1e-14L, 0.0L));
            foreach (probability; [0.125L, 0.25L, 0.75L, 0.875L])
                assert(q(x, w, probability).approxEqual(-q(reflected, w, 1 - probability), 1e-14L, 0.0L));
        }}
    }
}

// Tiny weights still preserve constant samples exactly, including at extreme
// magnitudes and interior probabilities on either side of the median.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    real[3] weights = [1, 0x1p-70L, 1];
    foreach (value; [0.0L, -7.0L, real.max])
    {
        real[3] values = [value, value, value];
        static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
        {
            foreach (probability; [0.25L, 0.5L, 0.75L])
                assert(rcWeightedQuantile!algorithm(values, weights, probability) == value);
        }
    }
}

// The fallback preserves GC/custom output ownership and scratch cleanup.
version(mir_stat_test)
@system pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import std.experimental.allocator: dispose;
    real[4] x = [-1, 0, 1, 2], w = [1, 1, 1, 0x1p-70L];
    real[3] probabilities = [0, 0.5L, 1];
    enum expected = 2.823443157514334463563466551644588e-22L;
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        assert(weightedQuantile!algorithm(x, w, 0.5L).approxEqual(expected, 1e-14L, 0.0L));
        QuantileTestAllocator!() allocator;
        auto result = makeWeightedQuantile!algorithm(allocator, x, w, probabilities);
        assert(allocator.allocations == 2 && allocator.releases == 1);
        assert(result[0] == -1 && result[2] == 2);
        assert(result[1].approxEqual(expected, 1e-14L, 0.0L));
        allocator.dispose(result.field);
        assert(allocator.releases == 2);
    }}
}

// Early fallback returns retain the same failure cleanup as ordinary queries.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    real[4] values = [-1, 0, 1, 2], weights = [1, 1, 1, 0x1p-70L];
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        QuantileTestAllocator!true failing;
        failing.failAt = 2;
        assertThrown!Exception(makeWeightedQuantile!algorithm(failing, values, weights));
        assert(failing.allocations == 2 && failing.releases == 1);
        // Assertion failures need not unwind nothrow frames. Use a recoverable
        // Exception while reading the second probability to test both buffers.
        static real readProbability(real p) @safe pure
        {
            if (p > 1) throw new Exception("probability input failure");
            return p;
        }
        real[2] probabilities = [0.5L, 2.0L];
        QuantileTestAllocator!() inputFailure;
        assertThrown!Exception(makeWeightedQuantile!algorithm(inputFailure, values, weights,
            probabilities[].sliced.map!readProbability));
        assert(inputFailure.allocations == 2 && inputFailure.releases == 2);
    }}
}

// Empirical CDF boundaries must not move just because weights such as 1, 2,
// and 3 were individually divided by 3 before accumulation.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextafter, ldexp;
    alias A = QuantileAlgo;
    int[6] values = [0, -1, 1, -1, -1, 1];
    real[6] weights = [1, 2, 3, 1, 2, 3];
    int[3] combined = [-1, 0, 1];
    real[3] totals = [5, 1, 6];
    static foreach (algorithm; [A.type1, A.type2])
    {{
        alias q = rcWeightedQuantile!(double, algorithm);
        enum expected = algorithm == A.type1 ? 0.0 : 0.5;
        foreach (exponent; [0, real.max_exp - 3, real.min_exp - real.mant_dig])
        {
            real[6] scaled;
            real[3] grouped;
            foreach (i; 0 .. scaled.length) scaled[i] = ldexp(weights[i], exponent);
            foreach (i; 0 .. grouped.length) grouped[i] = ldexp(totals[i], exponent);
            assert(q(values, scaled, 0.5L) == expected);
            assert(q(combined, grouped, 0.5L) == expected);
            assert(q(values, scaled, nextafter(0.5L, 0.0L)) == expected);
            assert(q(values, scaled, nextafter(0.5L, 1.0L)) == 1);
        }
        real[7] maskedValues = [real.nan, 0, -1, 1, -1, -1, 1];
        int[7] mask = [0, 1, 2, 3, 1, 2, 3];
        assert(q(maskedValues, mask, 0.5L) == expected);
    }}
}

version(mir_stat_test)
@system unittest
{
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: nextafter;

    // Beyond double's exact integer range, adjacent observations still differ.
    enum base = 1UL << 54;
    const ulong[6] values = [base + 3, 0, base + 1, base, base + 3, base + 2];
    const int[6] weights = [1, 0, 2, 1, 1, 3];
    const real boundary = 3.0L / 8;
    const real[8] levels = [1, nextafter(boundary, 1.0L), 0, boundary,
        nextafter(boundary, 0.0L), 0.75L, boundary, 0.875L];
    const ulong[8] expected = [base + 3, base + 2, base, base + 1,
        base + 1, base + 2, base + 1, base + 3];
    assert(weightedQuantile(values, weights, levels) == expected[]);
    assert(rcWeightedQuantile(values, weights, levels) == expected[]);
    auto custom = makeWeightedQuantile(Mallocator.instance, values, weights, levels);
    scope(exit) Mallocator.instance.dispose(custom.field);
    assert(custom == expected[]);
}

version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;

    // This permutation exhausts the partition budget after some requests
    // have been answered. Unequal weights make detached values and weights
    // observable when the ordinary sort finishes the batch.
    enum count = 2048;
    alias Entry = WeightedQuantileEntry!(int, WeightInterpretation.relative,
        QuantileAlgo.type1);
    Entry[count] rows;
    int[count] values, weights, prefix;
    int total;
    foreach (i; 0 .. count)
    {
        values[i] = (461 * i + count / 2) % count;
        weights[i] = 1 + values[i] % 3;
        rows[i] = Entry(values[i], weights[i]);
        total += 1 + i % 3; // Weight of value i in sorted order.
        prefix[i] = total;
    }
    int[8] expected;
    real[8] levels;
    foreach (i; 0 .. 8)
    {
        expected[i] = i == 7 ? count - 1 : i * count / 7;
        levels[i] = cast(real) prefix[expected[i]] / total;
    }

    WeightedBatchResult!int partial;
    partial.values[] = -1;
    assert(!tryWeightedBatch!(WeightInterpretation.relative, QuantileAlgo.type1)(rows[].sliced, 3, levels[].sliced, partial));
    size_t answered;
    foreach (i, value; partial.values)
        if (value != -1)
        {
            assert(value == expected[i]);
            ++answered;
        }
    assert(answered > 0 && answered < levels.length);
    assert(weightedQuantile(values, weights, levels) == expected[]);
}

// Rejected batches finish through sorted lookup, including its signed-zero behavior.
version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    alias Entry = WeightedQuantileEntry!(double, WeightInterpretation.relative,
        QuantileAlgo.type1);
    double[4] values = [3, 1, 0, 2];
    ulong[4] weights = [1, 1, 1, 1];
    const double[9] levels = [0.75, 0, 1, 0.25, 0.5, 0.125, 0.875, 0.5, 1];
    Entry[4] rows;
    foreach (i, ref row; rows) row = Entry(values[i], weights[i]);
    WeightedBatchResult!double batch;
    assert(!tryWeightedBatch!(WeightInterpretation.relative, QuantileAlgo.type1)(rows[].sliced, 1, levels[], batch));
    assert(!tryWeightedBatch!(WeightInterpretation.relative, QuantileAlgo.type1)(rows[].sliced, 1, levels[0 .. 0], batch));
    auto result = rcWeightedQuantile(values, weights, levels);
    foreach (i, p; levels)
        assert(result[i] is rcWeightedQuantile(values, weights, p));

    // The conservative maximum-times-length bound exceeds exact real sums.
    weights[0] = ulong.max;
    rows[0].cumulative = cast(real) weights[0];
    assert(!tryWeightedBatch!(WeightInterpretation.relative, QuantileAlgo.type1)(rows[].sliced, cast(real) weights[0], levels[0 .. 2], batch));
    auto large = rcWeightedQuantile(values, weights, levels[0 .. 2]);
    foreach (i, p; levels[0 .. 2])
        assert(large[i] is rcWeightedQuantile(values, weights, p));

    weights[] = 1;
    values[2] = -0.0;
    foreach (i, ref row; rows) row = Entry(values[i], weights[i]);
    assert(!tryWeightedBatch!(WeightInterpretation.relative, QuantileAlgo.type1)(rows[].sliced, 1, levels[0 .. 2], batch));
    auto signedZero = rcWeightedQuantile(values, weights, levels[0 .. 2]);
    assert(signedZero[1] is -0.0);
    foreach (i, p; levels[0 .. 2])
        assert(signedZero[i] is rcWeightedQuantile(values, weights, p));
}

version(mir_stat_test)
@system unittest
{
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: nextafter;

    alias A = QuantileAlgo;
    const int[4] values = [30, 10, 20, 20];
    const int[4] weights = [2, 1, 1, 2];
    const real edge = 4.0L / 6;
    // Within the tied 20s, across their upper boundary, and at the end
    // of the lower partition (10), whose successor is the ancestor pivot.
    const real[8] levels = [edge, 2.0L / 6, nextafter(edge, 0.0L), 1.0L / 6,
        nextafter(edge, 1.0L), 1, edge, 0];
    const double[8] expected = [25, 20, 25, 15, 30, 30, 25, 10];
    assert(weightedQuantile!(A.type2)(values, weights, levels) == expected[]);
    assert(rcWeightedQuantile!(A.type2)(values, weights, levels) == expected[]);
    auto custom = makeWeightedQuantile!(A.type2)(Mallocator.instance, values, weights, levels);
    scope(exit) Mallocator.instance.dispose(custom.field);
    assert(custom == expected[]);
}

// An all-left batch retains the pivot as the successor at a CDF boundary.
version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    alias A = QuantileAlgo;
    alias Entry = WeightedQuantileEntry!(int, WeightInterpretation.relative,
        A.type2);
    const int[4] values = [30, 10, 20, 20];
    const int[4] weights = [2, 1, 1, 2];
    const real[4] levels = [1.0L / 6, 0, 1.0L / 12, 1.0L / 6];
    const double[4] expected = [15, 10, 10, 15];
    Entry[4] rows;
    foreach (i, ref row; rows)
        row = Entry(values[i], weights[i]);
    WeightedBatchResult!double batch;
    // Require selection to finish, so sorted fallback cannot hide a lost bound.
    assert(tryWeightedBatch!(WeightInterpretation.relative, A.type2)(rows[].sliced, 2, levels[], batch));
    assert(batch.values[0 .. levels.length] == expected[]);
    assert(weightedQuantile!(A.type2)(values, weights, levels) == expected[]);
    assert(rcWeightedQuantile!(A.type2)(values, weights, levels) == expected[]);
}

version(mir_stat_test)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: nextafter;

    enum meaning = WeightInterpretation.relative;
    enum algorithm = QuantileAlgo.type2;
    alias Entry = WeightedQuantileEntry!(int, meaning, algorithm);
    Entry[16] rows;
    int[17] values, weights;
    foreach (i; 0 .. rows.length)
    {
        values[i] = 5 * i % 16;
        weights[i] = 1;
        rows[i] = Entry(values[i], 1);
    }
    const double[1] medianLevel = [0.5];
    WeightedBatchResult!double batch;
    foreach (p; [0.0, 1.0])
        assert(!tryWeightedBatch!(meaning, algorithm)(rows[].sliced, 1, p, batch));
    assert(tryWeightedBatch!(meaning, algorithm)(rows[].sliced, 1, medianLevel[], batch));
    assert(batch.values[0] == 7.5);

    enum inverse = QuantileAlgo.type1;
    WeightedBatchResult!int inverseBatch;
    foreach (p; [0.0, 1.0])
        assert(!tryWeightedBatch!(meaning, inverse)(rows[].sliced, 1, p, inverseBatch));

    // Three unordered rows suffice. The first sorted row holds 1/4 of the weight.
    Entry[3] small = [Entry(30, 1), Entry(10, 1), Entry(20, 2)];
    auto copy = small;
    const double[1] quartile = [0.25];
    assert(tryWeightedBatch!(meaning, inverse)(small[].sliced, 2, quartile[], inverseBatch));
    assert(inverseBatch.values[0] == 10);
    assert(tryWeightedBatch!(meaning, algorithm)(copy[].sliced, 2, quartile[0], batch));
    assert(batch.values[0] == 15);

    // With unit weights the quartiles fall exactly between distinct values.
    foreach (p; [0.25, 0.75])
    {
        const upper = p * rows.length;
        foreach (i, level; [nextafter(p, 0.0), p, nextafter(p, 1.0)])
        {
            const expected = i == 2 ? upper : upper - 0.5;
            const double[1] single = [level];
            assert(tryWeightedBatch!(meaning, algorithm)(rows[].sliced, 1, level, batch));
            assert(batch.values[0] == expected);
            assert(rcWeightedQuantile!algorithm(values, weights, level) == expected);
            assert(rcWeightedQuantile!algorithm(values, weights, single)[0] == expected);
            // At the boundary type1 returns the lower observation.
            const selected = level <= p ? cast(int) upper - 1 : cast(int) upper;
            assert(tryWeightedBatch!(meaning, inverse)(rows[].sliced, 1, level, inverseBatch));
            assert(inverseBatch.values[0] == selected);
            assert(rcWeightedQuantile!inverse(values, weights, level) == selected);
            assert(rcWeightedQuantile!inverse(values, weights, single)[0] == selected);
        }
    }

    // The seventeenth row has zero weight. The extra unit on value 8
    // moves the median from the boundary between 7 and 8 into the 8s.
    foreach (extra; 0 .. 2)
    {
        weights[8] = 1 + extra;
        const expected = extra ? 8.0 : 7.5;
        assert(weightedMedian(values, weights) == expected);
        assert(rcWeightedMedian(values, weights) == expected);
        assert(makeWeightedMedian(Mallocator.instance, values, weights) == expected);
        assert(weightedQuantile!algorithm(values, weights, medianLevel)[0] == expected);
        assert(rcWeightedQuantile!algorithm(values, weights, medianLevel)[0] == expected);
        auto result = makeWeightedQuantile!algorithm(Mallocator.instance, values, weights, medianLevel);
        scope(exit) Mallocator.instance.dispose(result.field);
        assert(result[0] == expected);
    }
    // Make the fourth and fifth observations equal across the lower quartile.
    weights[8] = 1;
    values[4] = 3;
    foreach (level; [0.25, nextafter(0.25, 1.0)])
    {
        const double[1] single = [level];
        assert(rcWeightedQuantile!inverse(values, weights, level) == 3);
        assert(rcWeightedQuantile!inverse(values, weights, single)[0] == 3);
    }
}

version(mir_stat_test)
@safe unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;

    alias algorithm = QuantileAlgo.type2;
    int[16] values, weights;
    foreach (i; 0 .. values.length)
    {
        values[i] = 5 * i % 16;
        weights[i] = 1;
    }

    double probability;
    int observe(int value)
    {
        if (value == values[$ - 1])
            probability = probability == 0.5 ? 0.75 : 0.5;
        return value;
    }
    auto observations = values[].sliced.map!observe;
    // Validation may also read the observations. In both directions the
    // query must use the probability left by the final traversal.
    foreach (initial; [0.5, 0.75])
    {
        probability = initial;
        const result = rcWeightedQuantile!algorithm(observations, weights, probability);
        assert(result == (probability == 0.5 ? 7.5 : 11.5));
    }
}
