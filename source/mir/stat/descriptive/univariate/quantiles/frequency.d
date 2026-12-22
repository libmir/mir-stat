/++ Quantiles, medians, and robust spreads for occurrence counts. +/
module mir.stat.descriptive.univariate.quantiles.frequency;

public import mir.stat.descriptive.univariate.quantiles.common : QuantileAlgo;
public import mir.stat.descriptive.univariate.quantiles.paired : assumeWeightedSorted, SortedWeightedObservations;
public import mir.stat.descriptive.univariate.quantiles.tables : FrequencyQuantileTable, PartitionedFrequencyQuantileTable;
import mir.stat.descriptive.univariate.quantiles.common;
import mir.stat.descriptive.univariate.quantiles.ordinary;
import mir.stat.descriptive.univariate.quantiles.harrell_davis;
import mir.stat.descriptive.univariate.quantiles.paired;
import mir.stat.descriptive.univariate.quantiles.tables;
import mir.stat.descriptive.weighting: WeightInterpretation;
import mir.internal.utility: isFloatingPoint;
import std.traits: isIntegral;
import mir.stat.descriptive.univariate.means: midpoint;

/++ Compute the median of the sample represented by counts.
Params:
    F = optional floating-point result type; integral observations default to double
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median as a scalar.
+/
template frequencyMedian(F = void)
    if (is(F == void) || isFloatingPoint!F)
{
    /// ditto
    auto frequencyMedian(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        return frequencyQuantile!F(data, counts, 0.5);
    }

    /++ Params:
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto frequencyMedian(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return frequencyQuantile!F(rows, 0.5);
    }
}

/++ Compute the median of the sample represented by counts.
Params:
    F = optional floating-point result type; integral observations default to double
    data = one-dimensional observations; positive-count rows must be ordered by value, then count within ties
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median as a scalar.
+/
template frequencyMedianAssumeSorted(F = void)
    if (is(F == void) || isFloatingPoint!F)
{
    /// ditto
    auto frequencyMedianAssumeSorted(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        return frequencyQuantileAssumeSorted!F(data, counts, 0.5);
    }

    /++ Params:
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto frequencyMedianAssumeSorted(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return frequencyQuantileAssumeSorted!F(rows, 0.5);
    }
}

/++ Compute the interquartile range of the sample represented by counts.
Params:
    F = optional result type. Types 1 and 3 preserve the observation type by default and accept integral output.
        For integral output, the distance must fit. Selected floating observations must also fit after truncation.
        Other estimators promote integral observations to double.
    algorithm = frequency quantile estimator (default type7)
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample 75th percentile minus the 25th percentile as a scalar.
+/
template frequencyInterquartileRange(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isFloatingPoint!F ||
        (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto frequencyInterquartileRange(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return allocatedWeightedSpread!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.gc)(
            context, data, counts);
    }

    /++ Params:
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample 75th percentile minus the 25th percentile as a scalar.
    +/
    auto frequencyInterquartileRange(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return .frequencyInterquartileRangeAssumeSorted!(F, algorithm)(rows.values, rows.weights);
    }
}

/// ditto
template frequencyInterquartileRange(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyInterquartileRange = .frequencyInterquartileRange!(void, algorithm);
}

/++ Compute the interquartile range of the sample represented by counts.
Params:
    F = optional result type. Types 1 and 3 preserve the observation type by default and accept integral output.
        For integral output, the distance must fit. Selected floating observations must also fit after truncation.
        Other estimators promote integral observations to double.
    algorithm = frequency quantile estimator (default type7)
    data = one-dimensional observations; positive-count rows must be ordered by value, then count within ties
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample 75th percentile minus the 25th percentile as a scalar.
+/
template frequencyInterquartileRangeAssumeSorted(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isFloatingPoint!F ||
        (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto frequencyInterquartileRangeAssumeSorted(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        return sortedWeightedSpread!(F, WeightInterpretation.frequency, algorithm)(data, counts);
    }

    /++ Params:
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample 75th percentile minus the 25th percentile as a scalar.
    +/
    auto frequencyInterquartileRangeAssumeSorted(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return .frequencyInterquartileRangeAssumeSorted!(F, algorithm)(rows.values, rows.weights);
    }
}

/// ditto
template frequencyInterquartileRangeAssumeSorted(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyInterquartileRangeAssumeSorted = .frequencyInterquartileRangeAssumeSorted!(void, algorithm);
}

/++ Compute the median absolute deviation of the sample represented by counts.
Params:
    F = optional numeric type, inferred from the observations when omitted. Integral types promote to double.
    algorithm = frequency quantile estimator (default type7), applied to both the center and the absolute deviations
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median absolute deviation as a scalar.
+/
template frequencyMedianAbsoluteDeviation(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isIntegral!F || isFloatingPoint!F))
{
    /// ditto
    auto frequencyMedianAbsoluteDeviation(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return allocatedWeightedMAD!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.gc)(
            context, data, counts);
    }
}

/// ditto
template frequencyMedianAbsoluteDeviation(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyMedianAbsoluteDeviation = .frequencyMedianAbsoluteDeviation!(void, algorithm);
}

private template FrequencyQuantileResult(F, Data, QuantileAlgo algorithm)
{
    static if (is(F == void))
        alias FrequencyQuantileResult = WeightedQuantileResult!(Data, algorithm);
    else
        alias FrequencyQuantileResult = F;
}

/++ Compute quantiles of the sample represented by occurrence counts without expanding it.
Types 1 through 3 select the same ranks as $(REF quantile, mir, stat, descriptive, univariate, quantiles, ordinary) on the expanded sample.
Type 2 averages adjacent ranks at an ordinary type 2 boundary, including when
both ranks belong to one observation. Types 4 through 9 interpolate between
adjacent ranks using the total count as the sample size. Both Harrell-Davis estimators
integrate beta mass between cumulative count boundaries using the same total.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total at most min(ulong.max, 2^^real.mant_dig)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a GC-owned slice in caller order. Endpoints select the positive-count extrema.
+/
template frequencyQuantile(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto frequencyQuantile(Data, Counts, P...)(
        scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return dispatchWeightedQuantile!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.gc)(
            context, counts, data, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a GC-owned slice in caller order. Endpoints select the positive-count extrema.
    +/
    auto frequencyQuantile(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .frequencyQuantileAssumeSorted!(F, algorithm)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template frequencyQuantile(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyQuantile = .frequencyQuantile!(void, algorithm);
}

/// Frequency counts reproduce repeated observations without allocating them.
/// Unlike probability weights, scaling frequencies can change a quantile.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : weightedQuantile;

    const int[2] values = [0, 10], counts = [2, 2], once = [1, 1];
    alias frequency = frequencyQuantile!(QuantileAlgo.type7);
    assert(frequency(values, counts, 0.25) == 0);
    assert(frequency(values, once, 0.25) == 2.5);
    assert(weightedQuantile!(QuantileAlgo.type7)(values, counts, 0.25) == 2.5);
}

/// Counts repeat observations in the sample used for interpolation.
version (mir_stat_test) @safe pure nothrow unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : weightedQuantile;

    const int[2] data = [0, 10], counts = [1, 1];
    assert(frequencyQuantile(data, counts, 0.5) == 5);
    assert(weightedQuantile(data, counts, 0.5) == 0);
    assert(frequencyQuantile!(QuantileAlgo.type1)(data, counts, 0.5) == 0);
    assert(frequencyQuantile!(QuantileAlgo.type2)(data, counts, 0.5) == 5);
    assert(frequencyQuantile!float(data, counts, 1.0, 0.25) == [10.0f, 2.5f]);
}

// At an expanded-rank boundary type 2 averages two observations.
// Half a rank farther into the sample, it selects the second observation.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    enum ulong total = 1UL << 48;
    const int[3] values = [0, 4, 10];
    const ulong[3] counts = [1, 1, total - 2];
    const table = rcFrequencyQuantileTableSortFirst(values, counts);
    assert(table.quantile!(QuantileAlgo.type2)(1.0 / total) == 2);
    assert(table.quantile!(QuantileAlgo.type2)(1.5 / total) == 4);
}

// A two-observation trimmed window just off the median must shift toward
// the heavier beta tail, with reflected probabilities giving opposite shifts.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : fabs, sqrt;
    const int[2] values = [-1, 1], counts = [1, 1];
    const table = rcFrequencyQuantileTableSortFirst(values, counts);
    const shift = sqrt(real.epsilon) / 2;
    const low = table.quantile!(real, QuantileAlgo.trimmedHarrellDavis)(0.5L - shift);
    const high = table.quantile!(real, QuantileAlgo.trimmedHarrellDavis)(0.5L + shift);
    assert(low < 0 && high > 0);
    assert(fabs(low + high) < 32 * real.epsilon);
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs;
    const double[6] levels = [1, 0.125, 0.5, 0, 0.875, 0.5];
    uint seed = 7;
    foreach (trial; 0 .. 16)
    {
        int[8] data, counts;
        int[] expanded;
        foreach (i; 0 .. data.length)
        {
            seed = seed * 1664525 + 1013904223;
            data[i] = cast(int)((seed >> 20) % 7) - 3;
            counts[i] = i == 0 ? 1 : cast(int)((seed >> 16) % 4);
            foreach (_; 0 .. counts[i]) expanded ~= data[i];
        }
        auto table = frequencyQuantileTableSortFirst(data, counts);
        static foreach (algo; [QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
        {{
            auto expected = quantile!algo(expanded, levels);
            auto actual = frequencyQuantile!algo(data, counts, levels);
            foreach (i, p; levels)
            {
                assert(fabs(actual[i] - expected[i]) < 2e-13);
                assert(table.quantile!algo(p) == actual[i]);
            }
        }}
    }
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs;
    alias A = QuantileAlgo;
    const int[2] values = [0, 1];
    enum ulong n = 1UL << 32;
    const ulong left = n / 2 + 16384;
    const ulong[2] counts = [left, n - left];
    auto table = frequencyQuantileTableSortFirst(values, counts);
    auto partitions = frequencyQuantileTableByPartition(values, counts);
    static assert(!__traits(compiles, partitions.quantile!(A.harrellDavis)(0.5)));
    static assert(!__traits(compiles, partitions.interquartileRange!(A.harrellDavis)()));
    static assert(!__traits(compiles, partitions.quantile!(A.trimmedHarrellDavis)(0.5)));
    // Integrating the symmetric beta density above left/n, over its
    // full support or its central interval of width 1/sqrt(n).
    assert(fabs(table.quantile!(A.harrellDavis)(0.5) - 0.308537538713L) < 2e-11);
    assert(fabs(table.quantile!(A.trimmedHarrellDavis)(0.5) - 0.219546787410L) < 2e-11);
    static foreach (algo; [A.harrellDavis, A.trimmedHarrellDavis])
    {{
        auto split = frequencyQuantile!algo([0, 1, 0], [left - 1, n - left, 1UL], 0.5);
        assert(fabs(split - table.quantile!algo(0.5)) < 2e-14);
        assert(frequencyQuantile!algo([7], [1], 0.25) == 7);
    }}
    static foreach (algo; [A.harrellDavisMidpoint, A.trimmedHarrellDavisMidpoint])
    {{
        static assert(!__traits(compiles, partitions.quantile!algo(0.5)));
        static assert(!__traits(compiles, partitions.interquartileRange!algo()));
    }}
    // With N=2^53-1 and p=N/(N+1), the beta(N,1) CDF is x^N.
    // Only the last occurrence has value one. The discarded lower mass
    // in the trimmed version is below the floating-point range here.
    import std.math : expm1, log1p;
    enum ulong large = (1UL << 53) - 1;
    const ulong[2] last = [large - 1, 1];
    const p = 1 - 0x1p-53L;
    const tail = -expm1(large * log1p(-1.0L / large));
    static foreach (algo; [A.harrellDavis, A.trimmedHarrellDavis])
        assert(fabs(frequencyQuantile!(real, algo)(values, last, p) - tail) < 2e-13L);
    // At total count nine the trimmed median includes only ranks 4 to 6.
    assert(frequencyQuantile!(A.trimmedHarrellDavis)([0.0, 1.0, double.max], [3, 3, 3], 0.5) == 1);
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs;
    // Integrate the beta density on either side of the count boundary,
    // clipping to the equal-density window for the trimmed estimator.
    enum ulong n = 1UL << 52, k = n / 4 - 1;
    const ulong[2] counts = [k, n - k];
    const int[2] values = [0, 1];
    auto table = frequencyQuantileTableSortFirst(values, counts);
    static foreach (algo; [QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
    {{
        enum expected = algo == QuantileAlgo.harrellDavis ?
            0.5000000114405866951192596959L : 0.5000000120926145648882796691L;
        assert(fabs(frequencyQuantile!algo(values, counts, 0.25) - expected) < 8e-16L);
        assert(fabs(table.quantile!algo(0.25) - expected) < 8e-16L);
        // The upper quartile lies entirely on the unit plateau to this precision.
        assert(fabs(frequencyInterquartileRange!algo(values, counts) - (1 - expected)) < 8e-16L);
        assert(fabs(table.interquartileRange!algo() - (1 - expected)) < 8e-16L);
    }}
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs;
    alias A = QuantileAlgo;
    // A whole-count interval ends just inside the trimming edge. At this
    // scale both absolute beta coordinates could round to the same value.
    enum ulong n = 1UL << 52, cut = n / 2 + (1UL << 25);
    const int[2] step = [0, 1];
    assert(fabs(frequencyQuantile!(real, A.trimmedHarrellDavisMidpoint)(
        step, [cut - 1, n - cut + 1], 0.5L) - 1.05630593864659375069e-8L) < 3e-22L);
    assert(frequencyQuantile!(A.trimmedHarrellDavisMidpoint)(step, [cut, n - cut], 0.5) == 0);

    const int[5] values = [-10, 0, 4, 10, 40], counts = [0, 120, 411, 390, 100];
    int[] expanded;
    foreach (i, count; counts)
        foreach (_; 0 .. count) expanded ~= values[i];
    const double[5] levels = [0.99, 0.01, 0.5, 0.75, 0.25];
    auto table = frequencyQuantileTableSortFirst(values, counts);
    static foreach (algo; [A.harrellDavisMidpoint, A.trimmedHarrellDavisMidpoint])
    {{
        auto expected = quantileAssumeSorted!algo(expanded, levels);
        auto actual = frequencyQuantile!algo(values, counts, levels);
        ulong[frequencyQuantileScratchLength!algo(values.length)] scratch;
        double[levels.length] output;
        frequencyQuantileAssumeSortedInto!algo(values, counts, levels, output, scratch[]);
        foreach (i, p; levels)
        {
            assert(fabs(actual[i] - expected[i]) < 2e-11);
            assert(table.quantile!algo(p) == actual[i]);
            assert(output[i] == actual[i]);
        }
        assert(fabs(table.interquartileRange!algo() -
            (expected[3] - expected[4])) < 3e-11);
    }}
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs, nextDown, nextUp;
    // At the middle probability the first beta shape reaches 65,536.
    // Integrate over the equal-density window at each represented input.
    const p = 65536.0 / 200004;
    const levels = [nextDown(p), p, nextUp(p)];
    const expected = [0.97946648351990009629L, 0.97946648351991799365L,
        0.97946648351993589100L];
    const result = frequencyQuantile!(QuantileAlgo.trimmedHarrellDavis)(
        [0, 1], [65325, 134678], levels);
    foreach (i, reference; expected)
        assert(fabs(result[i] - reference) < 1e-14L);
    assert(result[0] < result[1] && result[1] < result[2]);

    // At the window-width cutoff, converting an interior row to an offset
    // and back would perturb the coordinate used by mixed-tail interpolation.
    import std.math : sqrt;
    const cutoff = 4 / sqrt(100003.0);
    const nearCutoff = frequencyQuantile!(QuantileAlgo.trimmedHarrellDavis)(
        [0, 1], [1300, 98703], [nextDown(cutoff), cutoff, nextUp(cutoff)]);
    assert(nearCutoff[0] <= nearCutoff[1] && nearCutoff[1] <= nearCutoff[2]);
}

/++ Copy and order positive-count rows before evaluating expanded-sample quantiles.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a GC-owned slice in caller order. Endpoints select the positive-count extrema.
+/
template frequencyQuantileSortFirst(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto frequencyQuantileSortFirst(Data, Counts, P...)(
        scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.frequency, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.sortFirst)(
            context, data, counts, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a GC-owned slice in caller order. Endpoints select the positive-count extrema.
    +/
    auto frequencyQuantileSortFirst(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .frequencyQuantileAssumeSorted!(F, algorithm)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template frequencyQuantileSortFirst(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyQuantileSortFirst = .frequencyQuantileSortFirst!(void, algorithm);
}

/++ Copy and order positive-count rows before evaluating expanded-sample quantiles.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a reference-counted slice in caller order. Endpoints select the positive-count extrema.
+/
template rcFrequencyQuantileSortFirst(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto rcFrequencyQuantileSortFirst(Data, Counts, P...)(
        scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.frequency, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.sortFirst)(
            context, data, counts, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a reference-counted slice in caller order. Endpoints select the positive-count extrema.
    +/
    auto rcFrequencyQuantileSortFirst(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcFrequencyQuantileAssumeSorted!(F, algorithm)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template rcFrequencyQuantileSortFirst(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias rcFrequencyQuantileSortFirst = .rcFrequencyQuantileSortFirst!(void, algorithm);
}

/// Evaluate a frequency-weighted quantile from an ordered pair.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const int[3] values = [1, 3, 5], weights = [2, 1, 1];
    auto rows = assumeWeightedSorted(values[], weights[]);
    assert(rcFrequencyQuantileSortFirst(rows, 0.5) == 2);
    const int[3] unorderedValues = [3, 1, 5], unorderedWeights = [1, 2, 1];
    assert(rcFrequencyQuantileSortFirst(
        unorderedValues, unorderedWeights, 0.5) == 2);
}

/++ Copy and order positive-count rows before evaluating expanded-sample quantiles.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a custom-allocated slice in caller order. Endpoints select the positive-count extrema. Dispose of batch results with the same allocator.
+/
template makeFrequencyQuantileSortFirst(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto makeFrequencyQuantileSortFirst(Allocator, Data, Counts, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.frequency, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.sortFirst)(
            allocator, data, counts, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        allocator = allocator for scratch and any batch result
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a custom-allocated slice in caller order. Endpoints select the positive-count extrema. Dispose of batch results with the same allocator.
    +/
    auto makeFrequencyQuantileSortFirst(Allocator, Rows, P...)(auto ref Allocator allocator, scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeFrequencyQuantileAssumeSorted!(F, algorithm)(allocator, rows.values, rows.weights, probabilities);
    }
}

/// ditto
template makeFrequencyQuantileSortFirst(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias makeFrequencyQuantileSortFirst = .makeFrequencyQuantileSortFirst!(void, algorithm);
}

/++ Compute expanded-sample quantiles directly from ordered observation/count rows.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations; positive-count rows must be ordered by value, then count within ties
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a GC-owned slice in caller order. Endpoints select the positive-count extrema.
+/
template frequencyQuantileAssumeSorted(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto frequencyQuantileAssumeSorted(Data, Counts, P...)(
        scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.frequency, algorithm, QuantileAllocation.gc,
            WeightedQuantilePreparation.assumeSorted)(
            context, data, counts, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a GC-owned slice in caller order. Endpoints select the positive-count extrema.
    +/
    auto frequencyQuantileAssumeSorted(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .frequencyQuantileAssumeSorted!(F, algorithm)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template frequencyQuantileAssumeSorted(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyQuantileAssumeSorted = .frequencyQuantileAssumeSorted!(void, algorithm);
}

/++ Size a ulong workspace for frequency quantiles.
Pass the number of rows and optionally the number of positive counts.
Params:
    algorithm = any QuantileAlgo estimator (default type7)
Returns:
    The required number of ulong elements, or an upper bound when only the row count is given.
Throws:
    $(D OutOfMemoryError) if the required length exceeds $(D size_t.max).
+/
template frequencyQuantileScratchLength(QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias frequencyQuantileScratchLength = quantileScratchLengthImpl!(WeightInterpretation.frequency, algorithm);
}

/++ Write expanded-sample quantiles after sorting observation/count pairs in place.
Positive-count rows come first, ordered by value and then by count within ties.
The five storage regions must be mutually disjoint, with distinct elements in each writable view.
Params:
    algorithm = any QuantileAlgo estimator (default type7)
    data = writable one-dimensional observations, finite wherever the count is positive
    counts = aligned writable whole-number counts as for $(LREF frequencyQuantile)
    probabilities = one-dimensional batch of probabilities in [0, 1]
    output = writable numeric destination with one element per probability; interpolating estimators require floating-point elements
    scratch = caller-owned ulong workspace with one element per positive count, or one per input row for an upper bound
Returns:
    Writes the quantiles to output in caller order.
+/
template frequencyQuantileSortFirstInto(QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm)
{
    /// ditto
    void frequencyQuantileSortFirstInto(Data, Counts, P, Output)(scope auto ref Data data, scope auto ref Counts counts,
        scope auto ref P probabilities, scope auto ref Output output, scope ulong[] scratch)
    {
        weightedQuantileIntoImpl!(WeightInterpretation.frequency, algorithm, true)(data, counts, probabilities, output, scratch);
    }
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    import std.math : signbit;
    double[8] data = [5, 99, -0.0, 99, double.nan, 99, 3, 99];
    int[12] weights = [1, 9, 9, 1, 9, 9, 0, 9, 9, 2, 9, 9];
    const double[3] levels = [0, 1, 0.5];
    double[6] output = -1;
    ulong[4] scratch = 42;
    frequencyQuantileSortFirstInto!(QuantileAlgo.type7)(
        data[].sliced.stride(2), weights[].sliced.stride(3), levels, output[].sliced.stride(2), scratch);
    assert(signbit(data[0]) && data[2] == 3 && data[4] == 5 && data[6] != data[6]);
    assert(data[1] == 99 && data[3] == 99 && data[5] == 99 && data[7] == 99);
    assert(weights == [1, 9, 9, 2, 9, 9, 1, 9, 9, 0, 9, 9]);
    assert(output == [0, -1, 5, -1, 3, -1] && signbit(output[0]));
    assert(scratch[$ - 1] == 42);
}

/++ Write expanded-sample quantiles from ordered rows. All storage regions must be mutually disjoint.
Params:
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations; positive-count rows must be ordered by value, then count within ties
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = one-dimensional batch of probabilities in [0, 1]
    output = writable numeric destination with one element per probability; interpolating estimators require floating-point elements
    scratch = caller-owned ulong workspace sized with $(LREF frequencyQuantileScratchLength)
Returns:
    Writes the quantiles to output in caller order.
+/
template frequencyQuantileAssumeSortedInto(QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm)
{
    /// ditto
    void frequencyQuantileAssumeSortedInto(Data, Counts, P, Output)(scope auto ref Data data, scope auto ref Counts counts,
        scope auto ref P probabilities, scope auto ref Output output, scope ulong[] scratch)
    {
        assumeSortedQuantilesIntoImpl!(WeightInterpretation.frequency, algorithm)(data, counts, probabilities, output, scratch);
    }

    /++ Params:
        rows = ordered observation/count pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
        probabilities = batch of probabilities in [0, 1]
        output = floating-point destination for the results
        scratch = caller-owned ulong workspace
    Returns:
        Writes the quantiles to output in caller order.
    +/
    void frequencyQuantileAssumeSortedInto(Rows, P, Output)(scope auto ref Rows rows, scope auto ref P probabilities,
        scope auto ref Output output, scope ulong[] scratch)
        if (isSortedWeightedObservations!Rows)
    {
        .frequencyQuantileAssumeSortedInto!algorithm(rows.values, rows.weights, probabilities, output, scratch);
    }
}

// The successor for interpolation can lie across ignored rows with arbitrary values.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const double[6] values = [double.nan, 10, double.nan, 20, 30, double.nan];
    const int[6] weights = [0, 1, 0, 3, 2, 0];
    const double[4] levels = [1, 0.1, 0, 0.5];
    double[4] output;
    ulong[frequencyQuantileScratchLength(values.length)] scratch;
    frequencyQuantileAssumeSortedInto(values, weights, levels, output, scratch);
    assert(output == [30.0, 15, 10, 20]);
    static assert(frequencyQuantileScratchLength(6, 3) == 6);
    static assert(frequencyQuantileScratchLength(6, 6) == 6);
}

/++ Compute quantiles of the sample represented by occurrence counts without expanding it.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a reference-counted slice in caller order. Endpoints select the positive-count extrema.
+/
template rcFrequencyQuantile(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto rcFrequencyQuantile(Data, Counts, P...)(
        scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return dispatchWeightedQuantile!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.rc)(
            context, counts, data, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a reference-counted slice in caller order. Endpoints select the positive-count extrema.
    +/
    auto rcFrequencyQuantile(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcFrequencyQuantileAssumeSorted!(F, algorithm)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template rcFrequencyQuantile(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias rcFrequencyQuantile = .rcFrequencyQuantile!(void, algorithm);
}

/++ Compute expanded-sample quantiles directly from ordered observation/count rows.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    data = one-dimensional observations; positive-count rows must be ordered by value, then count within ties
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a reference-counted slice in caller order. Endpoints select the positive-count extrema.
+/
template rcFrequencyQuantileAssumeSorted(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto rcFrequencyQuantileAssumeSorted(Data, Counts, P...)(
        scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        QuantileContext context;
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.frequency, algorithm, QuantileAllocation.rc,
            WeightedQuantilePreparation.assumeSorted)(
            context, data, counts, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a reference-counted slice in caller order. Endpoints select the positive-count extrema.
    +/
    auto rcFrequencyQuantileAssumeSorted(Rows, P...)(scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .rcFrequencyQuantileAssumeSorted!(F, algorithm)(rows.values, rows.weights, probabilities);
    }
}

/// ditto
template rcFrequencyQuantileAssumeSorted(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias rcFrequencyQuantileAssumeSorted = .rcFrequencyQuantileAssumeSorted!(void, algorithm);
}

/++ Compute quantiles of the sample represented by occurrence counts without expanding it.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a custom-allocated slice in caller order. Endpoints select the positive-count extrema. Dispose of batch results with the same allocator.
+/
template makeFrequencyQuantile(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto makeFrequencyQuantile(Allocator, Data, Counts, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return dispatchWeightedQuantile!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.custom)(
            allocator, counts, data, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        allocator = allocator for scratch and any batch result
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a custom-allocated slice in caller order. Endpoints select the positive-count extrema. Dispose of batch results with the same allocator.
    +/
    auto makeFrequencyQuantile(Allocator, Rows, P...)(auto ref Allocator allocator, scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeFrequencyQuantileAssumeSorted!(F, algorithm)(allocator, rows.values, rows.weights, probabilities);
    }
}

/// ditto
template makeFrequencyQuantile(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias makeFrequencyQuantile = .makeFrequencyQuantile!(void, algorithm);
}

// Compare conceptual replication against genuinely expanded samples, including
// unsorted values, ties, zero frequencies, and floating-point whole counts.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        alias q = rcFrequencyQuantile!algorithm;
        enum ordinary = (algorithm == QuantileAlgo.type7) ? QuantileAlgo.type7 : QuantileAlgo.type8;
        const int[4] values = [20, 0, 10, 10];
        foreach (a; 0 .. 4) foreach (b; 0 .. 4) foreach (c; 1 .. 4)
        {
            int[4] counts = [a, b, c, 1];
            double[4] floating = [a, b, c, 1];
            int[10] expanded;
            size_t n;
            foreach (i; 0 .. 4) foreach (_; 0 .. counts[i]) expanded[n++] = values[i];
            foreach (k; 0 .. 21)
            {
                const p = k / 20.0;
                const expected = rcquantile!(double, ordinary)(expanded[0 .. n], p);
                assert(q(values, counts, p).approxEqual(expected, 1e-12, 1e-12));
                assert(q(values, floating, p).approxEqual(expected, 1e-12, 1e-12));
            }
        }
        const int[2] ones = [1, 1];
        const real[2] extremes = [-real.max, real.max];
        assert(q(extremes, ones, 0.5) == 0);
        const real[2] positive = [real.max / 2, real.max];
        assert((q(positive, ones, 0.5) / real.max).approxEqual(0.75L));
        const int[2] single = [0, 1], data = [0, 10];
        assert(q(data, single) == [10.0, 10, 10, 10, 10]);
        // Large counts stay compact; total equals the supported maximum.
        const ulong[2] large = [weightedQuantileMaxFrequency - 1, 1];
        assert(q(data, large, 0.5) == 0);
        assert(q(data, large, 1.0) == 10);
        static assert(is(typeof(q(data, ones, 0.5)) == double));
        static assert(!__traits(compiles, rcFrequencyQuantile!(int, algorithm)(data, ones, 0.5)));
    }}
}

// Continuous frequency ranks use the original probability precision at ordinary
// sample sizes. Check exact agreement on either side of an interpolation knot.
version(mir_stat_test) @safe unittest
{
    import std.math: nextDown, nextUp;
    alias A = QuantileAlgo;
    const int[5] values = [9, -4, 2, 7, 2], counts = [1, 2, 1, 0, 2];
    const int[6] expanded = [-4, -4, 2, 2, 2, 9];
    auto sorted = frequencyQuantileTableSortFirst(values, counts);
    auto partitioned = frequencyQuantileTableByPartition(values, counts);
    auto combined = frequencyQuantileTableSortFirst([-4, 2, 9], [2, 3, 1]);
    static foreach (a; [A.type4, A.type5, A.type6, A.type9])
    {{
        // The second order statistic has one-based rank h = 2 at this knot.
        enum knot = a == A.type4 ? 2.0 / 6 : a == A.type5 ? 1.5 / 6 :
            a == A.type6 ? 2.0 / 7 : 1.625 / 6.25;
        const double[5] levels = [1, nextUp(knot), knot, nextDown(knot), 0];
        auto batch = rcFrequencyQuantile!a(values, counts, levels);
        foreach (i, p; levels)
        {
            const expected = quantileAssumeSorted!a(expanded, p);
            assert(batch[i] == expected && frequencyQuantile!a(values, counts, p) == expected);
            assert(sorted.quantile!a(p) == expected && partitioned.quantile!a(p) == expected);
            assert(combined.quantile!a(p) == expected);
        }
        assert(frequencyQuantile!a([9], [1], 0.25) == 9);
    }}
}

// A represented probability just above 1/2 has a tiny but observable
// contribution after multiplication by N+1. Index a lazy expanded sample.
version(mir_stat_test) @safe unittest
{
    import mir.ndslice.topology: iota, map;
    enum uint n = (1U << 21) + 1, first = (n + 1) / 2;
    enum p = 0x1.0000000000001p-1;
    enum expected = 0x1p-32 + 0x1p-52;
    auto expanded = iota(n).map!(i => cast(int)(i >= first));
    assert(quantileAssumeSorted!(QuantileAlgo.type6)(expanded, p) == expected);
    assert(frequencyQuantile!(QuantileAlgo.type6)([0, 1], [first, n - first], p) == expected);
}

// With N=2^52 and p=1/2+2^-53, N*p is exactly N/2+1/2.
// The two observations make the returned estimate equal the rank fraction.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    enum ulong n = 1UL << 52;
    const int[2] values = [0, 1];
    static foreach (a; [A.type4, A.type5, A.type6, A.type9])
    {{
        enum first = a == A.type4 ? n / 2 : n / 2 + 1;
        enum expected = a == A.type4 ? 0.5 : a == A.type5 ? 0.0 :
            a == A.type6 ? 0x1p-53 : 0x1p-55;
        const ulong[2] counts = [first, n - first];
        assert(rcFrequencyQuantile!a(values, counts, 0x1.0000000000001p-1) == expected);
        static if (weightedQuantileMaxFrequency == ulong.max)
        {
            // (2^64-1)*3/8 is 3*2^61-3/8.
            enum k = 3UL << 61;
            enum lower = a == A.type4 ? k - 1 : k;
            const ulong[2] maximum = [lower, ulong.max - lower];
            enum fraction = a == A.type4 ? 0.625 : a == A.type5 ? 0.125 :
                a == A.type6 ? 0.0 : 0.09375;
            assert(rcFrequencyQuantile!a(values, maximum, 0.375) == fraction);
        }
    }}
}

// Resolve discontinuities against expanded ranks, including boundaries inside a repeated value.
version(mir_stat_test) @safe unittest
{
    import std.math: nextDown, nextUp;
    alias A = QuantileAlgo;
    int[4] values = [9, 0, 3, 3];
    static foreach (a; [A.type1, A.type2, A.type3])
    {{
        foreach (lo; 0 .. 4) foreach (hi; 0 .. 4)
        {
            int[4] counts = [hi, lo, 1, 1];
            int[8] expanded;
            size_t n;
            foreach (_; 0 .. lo) expanded[n++] = 0;
            expanded[n++] = 3;
            expanded[n++] = 3;
            foreach (_; 0 .. hi) expanded[n++] = 9;
            auto sorted = frequencyQuantileTableSortFirst(values, counts);
            auto partitions = frequencyQuantileTableByPartition(values, counts);
            auto combined = frequencyQuantileTableSortFirst([0, 3, 9], [lo, 2, hi]);
            foreach (k; 0 .. n + 1)
            {
                const boundary = (a == A.type3 && k < n ? k + 0.5 : cast(double)k) / n;
                foreach (p; [nextDown(boundary), boundary, nextUp(boundary)])
                {
                    if (p < 0 || p > 1) continue;
                    const expected = quantileAssumeSorted!a(expanded[0 .. n], p);
                    assert(frequencyQuantile!a(values, counts, p) == expected);
                    assert(sorted.quantile!a(p) == expected);
                    assert(partitions.quantile!a(p) == expected && combined.quantile!a(p) == expected);
                }
            }
        }
        assert(frequencyQuantile!a(values, [1, 0, 0, 0], 0.25) == 9);
        assert(frequencyQuantileTableByPartition([9], [2]).quantile!a(0.5) == 9);
    }}
    static assert(is(typeof(frequencyQuantile!(A.type3)(values, values, 0.5)) == int));
    static assert(is(typeof(frequencyQuantile!(A.type2)(values, values, 0.5)) == double));
    // This integer lies one unit above a float rounding midpoint. Use
    // the correctly rounded midpoint whether the ranks share a count
    // row, occupy distinct rows, or come from an expanded ordinary slice.
    enum long nearMidpoint = (1L << 62) + (1L << 38) + 1;
    const long[2] repeated = [nearMidpoint, nearMidpoint];
    const expected = nextUp(0x1p62f);
    assert(quantileAssumeSorted!(float, A.type2)(repeated, 0.5) == expected);
    auto oneRow = frequencyQuantileTableByPartition([nearMidpoint], [2]);
    assert(oneRow.quantile!(float, A.type2)(0.5) == expected);
    assert(frequencyQuantile!(float, A.type2)([nearMidpoint], [2], 0.5) == expected);
    assert(frequencyQuantile!(float, A.type2)(repeated, [1, 1], 0.5) == expected);

    // These totals fit on every supported frequency platform, including when size_t is 32 bits.
    enum ulong n = 1UL << 53, k = 3UL << 51;
    const int[2] pair = [0, 10];
    assert(frequencyQuantile!(A.type1)(pair, [k - 3, n - k - 1], 0.75) == 0);
    assert(frequencyQuantile!(A.type3)(pair, [k - 2, n - k], 0.75) == 0);
}

// Unordered batches take the count-partition path. Borrowed queries use the same ranks.
version(mir_stat_test) @safe unittest
{
    import std.math: nextDown, nextUp;
    alias A = QuantileAlgo;
    long[70] data, ordered;
    int[70] counts;
    foreach (i; 0 .. counts.length)
    {
        // Adjacent low ranks are distinguishable in double. The upper
        // ranks also check observation selection above double precision.
        ordered[i] = i < 35 ? cast(long)i : long.max - 69 + cast(long)i;
        counts[i] = 1;
    }
    foreach (i; 0 .. data.length) data[i] = ordered[(i * 17) % data.length];
    const double[5] p = [0.1, nextUp(0.1), nextDown(0.1), 0.75, 0.25];
    ulong[frequencyQuantileScratchLength(counts.length)] scratch;
    static foreach (a; [A.type1, A.type2, A.type3, A.type4, A.type5, A.type6, A.type9])
    {{
        alias F = quantileType!(long, a);
        F[5] output;
        frequencyQuantileAssumeSortedInto!a(ordered, counts, p, output, scratch[]);
        auto batch = rcFrequencyQuantile!a(data, counts, p);
        foreach (i, probability; p)
        {
            const expected = quantileAssumeSorted!a(ordered, probability);
            assert(output[i] == expected && batch[i] == expected);
        }
    }}
}

// Large occurrence counts must not erase the fractional part of the rank.
// References use exact rational arithmetic on the binary probabilities below,
// then round the resulting fraction to double (not decimal probabilities).
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.math: fabs;
    struct Case { ulong total, first; double p, expected; bool eight; }
    const Case[10] cases = [
        Case(9007199254740992UL, 3341670923508908UL, 0x1.7be76c8b43958p-2, 0x1.420c49ba5e354p-1, false),
        Case(9007199254740992UL, 3341670923508908UL, 0x1.7be76c8b43958p-2, 0x1.d3f7ced916873p-2, true),
        Case(1099511627776UL, 989560464998UL, 0x1.ccccccccccccdp-1, 0x1.0003333333333p-1, false),
        Case(1099511627776UL, 989560464999UL, 0x1.ccccccccccccdp-1, 0x1.1144444444445p-5, true),
        Case(9223372036854775808UL, 3421871025673121792UL, 0x1.7be76c8b43958p-2, 0x1.420c49ba5e354p-1, false),
        Case(9223372036854775808UL, 3421871025673121792UL, 0x1.7be76c8b43958p-2, 0x1.d3f7ced916873p-2, true),
        Case(18446744073709551615UL, 16602069666338596863UL, 0x1.ccccccccccccdp-1, 0x1.9999999999998p-3, false),
        Case(18446744073709551615UL, 16602069666338596863UL, 0x1.ccccccccccccdp-1, 0x1.7777777777777p-1, true),
        Case(9007199254740992UL, 9007199254740991UL, 0x1.fffffffffffffp-1, 0x1p-53, false),
        Case(9007199254740992UL, 9007199254740991UL, 0x1.fffffffffffffp-1, 0x1.5555555555555p-1, true),
    ];
    const double[2] values = [0, 1];
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        alias q = rcFrequencyQuantile!algorithm;
        foreach (c; cases)
        {
            if (c.total > weightedQuantileMaxFrequency ||
                c.eight != ((algorithm == QuantileAlgo.type8))) continue;
            const ulong[2] counts = [c.first, c.total - c.first];
            assert(fabs(q(values, counts, c.p) - c.expected) <= 8 * double.epsilon * c.expected);
        }
        // At p=3/8, the rank is exactly 3*(N-1)/8 or (9*N-13)/24.
        // Integer arithmetic supplies an independent oracle around the switch.
        static if (ordinaryFrequencyRankLimit < ulong.max / 9)
        foreach (n; [ordinaryFrequencyRankLimit - 1, ordinaryFrequencyRankLimit,
                     ordinaryFrequencyRankLimit + 1])
        {
            enum denominator = (algorithm == QuantileAlgo.type7) ? 8UL : 24UL;
            const numerator = (algorithm == QuantileAlgo.type7) ? 3 * (n - 1) : 9 * n - 13;
            const first = numerator / denominator + 1;
            const ulong[2] counts = [first, n - first];
            const expected = cast(real)(numerator % denominator) / denominator;
            // Below the cutoff, retain ordinary rounding within the dispatch
            // budget; above it, require the compensated result's precision.
            const tolerance = n <= ordinaryFrequencyRankLimit ? 0x1p-30 : 8 * double.epsilon;
            assert(fabs(q(values, counts, 0.375) - expected) <= tolerance);
        }
        const ulong[2] counts = [1, weightedQuantileMaxFrequency - 1];
        assert(q(values, counts, 0.0) == 0);
        assert(q(values, counts, 1.0) == 1);
        assert(q(values, counts, 0.5) == 1);
    }}
}

// Interior probabilities must reach the compensated type 8 endpoint clamps;
// p=0 and p=1 return before the rank calculation and cannot test these paths.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static if (ordinaryFrequencyRankLimit < weightedQuantileMaxFrequency)
    {
        const real[2] values = [0, 1];
        const ulong[2] counts = [ordinaryFrequencyRankLimit, 1];
        alias q = rcFrequencyQuantile!(QuantileAlgo.type8);
        const below = real.epsilon;
        const above = 1.0L - real.epsilon;
        assert(below > 0 && above < 1);
        assert(q(values, counts, below) == 0);
        assert(q(values, counts, above) == 1);
    }
}

// This probability is distinguishable from one half only in extended real.
// With N=2^64-1 and p=1/2-2^-64, the type 7 rank is 2^63-2+2^-63.
// Type 8 subtracts 2^-62/3, leaving the fractional part 2^-63/3.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static if (real.mant_dig == 64)
    {
        import std.math: fabs;
        const real[2] values = [0, 1];
        const ulong[2] counts = [(1UL << 63) - 1, 1UL << 63];
        const p = 0x7fffffffffffffffp-64L;
        assert(0.5L - p == 0x1p-64L);
        assert(rcFrequencyQuantile!(QuantileAlgo.type7)(values, counts, p) == 0x1p-63L);
        const expected = 0x1p-63L / 3;
        const actual = rcFrequencyQuantile!(QuantileAlgo.type8)(values, counts, p);
        assert(fabs(actual - expected) <= 4 * real.epsilon * expected);
    }
}

// Correct a rounded integer rank in either direction before locating its row.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static if (real.mant_dig == 53 || real.mant_dig == 64)
    {
        const real[2] values = [0, 1];
        // Write e=2^-mant_dig. For N=2^(mant_dig-1), p=3/4-e,
        // the exact type 7 rank is 3*N/4-2 + (3/4+e). The product
        // rounds upward to an integer, so its negative residual borrows a rank.
        enum n7 = 1UL << (real.mant_dig - 1);
        const ulong[2] counts7 = [3 * (n7 / 4) - 1, n7 / 4 + 1];
        const e = real.epsilon / 2;
        assert(rcFrequencyQuantile!(QuantileAlgo.type7)(
            values, counts7, 0.75L - e) == 0.75L + e);

        // For N=2^(mant_dig-2), p=1/2-2*e, the exact type 8 rank
        // is N/2-1-2*e/3. Its fraction rounds to one after the carry
        // correction; normalize it before accessing the following row.
        enum n8 = 1UL << (real.mant_dig - 2);
        const ulong[2] counts8 = [n8 / 2 - 1, n8 / 2 + 1];
        assert(rcFrequencyQuantile!(QuantileAlgo.type8)(
            values, counts8, 0.5L - 2 * e) == 1);
    }
}

// Reject fractional counts and totals outside the exact working-count range.
// Catching AssertError requires @system under DIP1000.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        const int[2] data = [0, 10];
        foreach (bad; [0.5, -1.0, double.nan, double.infinity, 18446744073709551616.0])
        {
            double[2] counts = [bad, 1];
            assertThrown!AssertError(rcFrequencyQuantile!algorithm(data, counts, 0.5));
        }
        const ulong[2] overflow = [weightedQuantileMaxFrequency, 1];
        assertThrown!AssertError(rcFrequencyQuantile!algorithm(data, overflow, 0.5));
        static if (real.mant_dig < 64)
        {
            const ulong[2] tooLarge = [weightedQuantileMaxFrequency + 1, 0];
            assertThrown!AssertError(rcFrequencyQuantile!algorithm(data, tooLarge, 0.5));
        }
    }}
}

/++ Compute expanded-sample quantiles directly from ordered observation/count rows.
Params:
    F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
    algorithm = any QuantileAlgo estimator (default type7)
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations; positive-count rows must be ordered by value, then count within ties
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
    probabilities = a scalar, a one-dimensional batch, or variadic probabilities in [0, 1]; omit for the minimum, quartiles, and maximum
Returns:
    A scalar for a scalar probability or a custom-allocated slice in caller order. Endpoints select the positive-count extrema. Dispose of batch results with the same allocator.
+/
template makeFrequencyQuantileAssumeSorted(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm &&
        (is(F == void) || isFloatingPoint!F || (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto makeFrequencyQuantileAssumeSorted(Allocator, Data, Counts, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts, scope auto ref P probabilities)
        if (!isSortedWeightedObservations!Data)
    {
        return dispatchSortedWeightedQuantile!(F, WeightInterpretation.frequency, algorithm, QuantileAllocation.custom,
            WeightedQuantilePreparation.assumeSorted)(
            allocator, data, counts, probabilities);
    }

    /++ Query a borrowed pair from $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired).
    Params:
        allocator = allocator for scratch and any batch result
        rows = observations and counts ordered by value, then count within ties
        probabilities = probabilities as for the separate-input overload
    Returns:
        A scalar for a scalar probability or a custom-allocated slice in caller order. Endpoints select the positive-count extrema. Dispose of batch results with the same allocator.
    +/
    auto makeFrequencyQuantileAssumeSorted(Allocator, Rows, P...)(auto ref Allocator allocator, scope auto ref Rows rows, scope auto ref P probabilities)
        if (isSortedWeightedObservations!Rows)
    {
        return .makeFrequencyQuantileAssumeSorted!(F, algorithm)(allocator, rows.values, rows.weights, probabilities);
    }
}

/// ditto
template makeFrequencyQuantileAssumeSorted(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias makeFrequencyQuantileAssumeSorted = .makeFrequencyQuantileAssumeSorted!(void, algorithm);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    A GC-managed table for read-only expanded-sample quantile queries over sorted rows and cumulative counts.
+/
auto frequencyQuantileTable(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    return frequencyQuantileTableSortFirst(data, counts);
}

/// Counts describe repeated observations without allocating an expanded sample.
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    alias A = QuantileAlgo;
    const table = frequencyQuantileTable([0, 10], [1, 3]);
    // The represented sample is [0, 10, 10, 10], but only two rows are stored.
    assert(table.length == 2);
    assert(table.quantile(0.25) == 7.5);
    assert(table.quantile!(A.type8)(0.25).approxEqual(25.0 / 6));
    assert(table.median == 10);
    assert(table.interquartileRange == 2.5);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    A GC-managed table for read-only expanded-sample quantile queries over sorted rows and cumulative counts.
+/
auto frequencyQuantileTableSortFirst(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.gc, WeightInterpretation.frequency)(context, data, counts);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning reference-counted table for read-only expanded-sample quantile queries over sorted rows and cumulative counts.
+/
auto rcFrequencyQuantileTable(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    return rcFrequencyQuantileTableSortFirst(data, counts);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning reference-counted table for read-only expanded-sample quantile queries over sorted rows and cumulative counts.
+/
auto rcFrequencyQuantileTableSortFirst(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    QuantileContext context;
    return allocatedWeightedQuantileTable!(QuantileAllocation.rc, WeightInterpretation.frequency)(context, data, counts);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning custom-allocated table for read-only expanded-sample quantile queries over sorted rows and cumulative counts. Dispose once with the original allocator after all copies are finished.
+/
auto makeFrequencyQuantileTable(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
{
    return makeFrequencyQuantileTableSortFirst(allocator, data, counts);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning custom-allocated table for read-only expanded-sample quantile queries over sorted rows and cumulative counts. Dispose once with the original allocator after all copies are finished.
+/
auto makeFrequencyQuantileTableSortFirst(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
{
    return allocatedWeightedQuantileTable!(QuantileAllocation.custom, WeightInterpretation.frequency)(allocator, data, counts);
}

version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    alias A = QuantileAlgo;
    const int[2] data = [0, 10], counts = [1, 3];
    QuantileTestAllocator!() allocator;
    auto table = makeFrequencyQuantileTable(allocator, data, counts);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    const copy = table;
    assert(copy.median == 10);
    assert(copy.quantile!(A.type7)(0.25) == 7.5);
    assert(copy.interquartileRange!(A.type7) == 2.5);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    table.dispose(allocator);
    assert(allocator.releases == 1 && table.length == 0);
    assertThrown!AssertError(table.median);
    table.dispose(allocator);
    assert(allocator.releases == 1);

    foreach (bad; [0.5, -1.0, double.nan, double.infinity])
        assertThrown!AssertError(makeFrequencyQuantileTable(allocator, data, [bad, 1.0]));
    assertThrown!AssertError(makeFrequencyQuantileTable(allocator, data, [0, 0]));
    assertThrown!AssertError(makeFrequencyQuantileTable(allocator, data,
        [weightedQuantileMaxFrequency, 1UL]));
    // Invalid counts are rejected before allocating storage.
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

/++ Prepare a reusable expanded-sample quantile table.
Pass a trimmed Harrell-Davis estimator to prepare a table supporting both
trimmed variants. It partitions by value and count, then sorts the rows
covering each trimming window. Omit the estimator for types 1 through 9.
Serialize queries through all copies. Neither input is modified.
Params:
    algorithm = trimmedHarrellDavis or trimmedHarrellDavisMidpoint, used by default for quantiles, the median, and IQR
    data = one-dimensional observations, finite wherever the count is positive; zeros with the same positive count must have the same sign
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    A GC-managed table for mutable partition queries. Copies share rows and query progress.
+/
auto frequencyQuantileTableByPartition(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.gc)(context, data, counts);
}

/// ditto
auto frequencyQuantileTableByPartition(QuantileAlgo algorithm, Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    if (isTrimmedHarrellDavis!algorithm)
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.gc, WeightInterpretation.frequency, algorithm)(context, data, counts);
}

/// Queries through copies reuse the same partitions.
@safe pure nothrow unittest
{
    auto table = frequencyQuantileTableByPartition([7, 1, 4], [1, 2, 1]);
    auto copy = table;
    assert(table.median == 2.5);
    assert(copy.quantile(1.0) == 7);
}

/// A trimmed table shares the partition cache between both integration methods.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    auto table = frequencyQuantileTableByPartition!(A.trimmedHarrellDavis)(
        [7, 1, 4], [1, 2, 1]);
    assert(table.quantile(0.0) == 1);
    assert(table.quantile!(A.trimmedHarrellDavisMidpoint)(0.5) == table.median);
}

/++ Prepare a reusable expanded-sample quantile table.
Pass a trimmed Harrell-Davis estimator to prepare a table supporting both
trimmed variants. It partitions by value and count, then sorts the rows
covering each trimming window. Omit the estimator for types 1 through 9.
Serialize queries through all copies. Neither input is modified.
Params:
    algorithm = trimmedHarrellDavis or trimmedHarrellDavisMidpoint, used by default for quantiles, the median, and IQR
    data = one-dimensional observations, finite wherever the count is positive; zeros with the same positive count must have the same sign
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning reference-counted table for mutable partition queries. Copies share rows and query progress.
+/
auto rcFrequencyQuantileTableByPartition(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.rc)(context, data, counts);
}

/// ditto
auto rcFrequencyQuantileTableByPartition(QuantileAlgo algorithm, Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    if (isTrimmedHarrellDavis!algorithm)
{
    QuantileContext context;
    return allocatePartitionTable!(QuantileAllocation.rc, WeightInterpretation.frequency, algorithm)(context, data, counts);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    enum value = ulong.max - 1025;
    const ulong[3] tied = [value, value, value];
    const int[3] counts = [5, 1, 3];
    auto table = rcFrequencyQuantileTableByPartition(tied, counts);
    const sorted = rcFrequencyQuantileTableSortFirst(tied, counts);
    // On 53-bit real, interpolating these identical values at the first
    // row boundary rounds differently from converting either value.
    foreach (p; [0.0002, 0.15, 0.3752, 0.75])
        assert(table.quantile!real(p) is sorted.quantile!real(p));
}

/++ Prepare a reusable expanded-sample quantile table.
Pass a trimmed Harrell-Davis estimator to prepare a table supporting both
trimmed variants. It partitions by value and count, then sorts the rows
covering each trimming window. Omit the estimator for types 1 through 9.
Serialize queries through all copies. Neither input is modified.
Params:
    algorithm = trimmedHarrellDavis or trimmedHarrellDavisMidpoint, used by default for quantiles, the median, and IQR
    allocator = allocator for the owned rows and partition cache
    data = one-dimensional observations, finite wherever the count is positive; zeros with the same positive count must have the same sign
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning custom-allocated table for mutable partition queries. Copies share rows and query progress. Dispose once with the original allocator after all copies are finished.
+/
auto makeFrequencyQuantileTableByPartition(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
{
    return allocatePartitionTable!(QuantileAllocation.custom)(allocator, data, counts);
}

/// ditto
auto makeFrequencyQuantileTableByPartition(QuantileAlgo algorithm, Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
    if (isTrimmedHarrellDavis!algorithm)
{
    return allocatePartitionTable!(QuantileAllocation.custom, WeightInterpretation.frequency, algorithm)(allocator, data, counts);
}

/++ Compute the median of the sample represented by counts.
Params:
    F = optional floating-point result type; integral observations default to double
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median as a scalar.
+/
template rcFrequencyMedian(F = void)
    if (is(F == void) || isFloatingPoint!F)
{
    /// ditto
    auto rcFrequencyMedian(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        return rcFrequencyQuantile!F(data, counts, 0.5);
    }

    /++ Params:
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto rcFrequencyMedian(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return rcFrequencyQuantile!F(rows, 0.5);
    }
}

/++ Compute the interquartile range of the sample represented by counts.
Params:
    F = optional result type. Types 1 and 3 preserve the observation type by default and accept integral output.
        For integral output, the distance must fit. Selected floating observations must also fit after truncation.
        Other estimators promote integral observations to double.
    algorithm = frequency quantile estimator (default type7)
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample 75th percentile minus the 25th percentile as a scalar.
+/
template rcFrequencyInterquartileRange(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isFloatingPoint!F ||
        (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto rcFrequencyInterquartileRange(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return allocatedWeightedSpread!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.rc)(
            context, data, counts);
    }

    /++ Params:
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample 75th percentile minus the 25th percentile as a scalar.
    +/
    auto rcFrequencyInterquartileRange(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, typeof(rows.values), algorithm);
        return allocatedWeightedSpread!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.rc, true)(
            context, rows.values, rows.weights);
    }
}

/// ditto
template rcFrequencyInterquartileRange(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias rcFrequencyInterquartileRange = .rcFrequencyInterquartileRange!(void, algorithm);
}

/++ Compute the median of the sample represented by counts.
Params:
    F = optional floating-point result type; integral observations default to double
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median as a scalar.
+/
template makeFrequencyMedian(F = void)
    if (is(F == void) || isFloatingPoint!F)
{
    /// ditto
    auto makeFrequencyMedian(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
    {
        return makeFrequencyQuantile!F(allocator, data, counts, 0.5);
    }

    /++ Params:
        allocator = allocator for scratch
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto makeFrequencyMedian(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return makeFrequencyQuantile!F(allocator, rows, 0.5);
    }
}

/++ Compute the interquartile range of the sample represented by counts.
Params:
    F = optional result type. Types 1 and 3 preserve the observation type by default and accept integral output.
        For integral output, the distance must fit. Selected floating observations must also fit after truncation.
        Other estimators promote integral observations to double.
    algorithm = frequency quantile estimator (default type7)
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample 75th percentile minus the 25th percentile as a scalar.
+/
template makeFrequencyInterquartileRange(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isFloatingPoint!F ||
        (selectsObservation!algorithm && isIntegral!F)))
{
    /// ditto
    auto makeFrequencyInterquartileRange(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
    {
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return allocatedWeightedSpread!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.custom)(
            allocator, data, counts);
    }

    /++ Params:
        allocator = allocator for scratch
        rows = observations and counts borrowed with $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)
    Returns:
        The expanded-sample 75th percentile minus the 25th percentile as a scalar.
    +/
    auto makeFrequencyInterquartileRange(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        alias Result = FrequencyQuantileResult!(F, typeof(rows.values), algorithm);
        return allocatedWeightedSpread!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.custom, true)(
            allocator, rows.values, rows.weights);
    }
}

/// ditto
template makeFrequencyInterquartileRange(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias makeFrequencyInterquartileRange = .makeFrequencyInterquartileRange!(void, algorithm);
}

version(mir_stat_test) @system unittest
{
    import mir.math.common : approxEqual;
    import std.experimental.allocator.mallocator : Mallocator;
    import std.math : abs;
    import std.range : assumeSorted;
    alias A = QuantileAlgo;
    const int[5] values = [30, 2, 500, 7, 0], counts = [1, 2, 0, 1, 2];
    const int[6] expanded = [0, 0, 2, 2, 7, 30];
    static foreach (a; [A.harrellDavis, A.trimmedHarrellDavis,
                        A.harrellDavisMidpoint, A.trimmedHarrellDavisMidpoint])
    {{
        auto q = quantileAssumeSorted!a(expanded, [0.25, 0.5, 0.75]);
        const spread = q[2] - q[0];
        int[6] input = [2, 0, 7, 30, 2, 0];
        auto original = input;
        assert(interquartileRange!a(input[]).approxEqual(spread));
        assert(makeInterquartileRange!a(Mallocator.instance, input[]).approxEqual(spread));
        assert(input == original);
        assert(interquartileRangeInPlace!a(input[], 0.75, 0.25).approxEqual(-spread));
        assert(input == expanded);
        assert(rcInterquartileRange!a(assumeSorted(input[]), 0) == 30);
        assert(interquartileRangeAssumeSorted!a(input, 0.5, 0.5) == 0);
        assert(frequencyInterquartileRange!a(values, counts).approxEqual(spread));
        const int[4] sorted = [0, 2, 7, 30], mass = [2, 2, 1, 1];
        auto rows = assumeWeightedSorted(sorted[], mass[]);
        assert(rcFrequencyInterquartileRange!a(rows).approxEqual(spread));
        assert(makeFrequencyInterquartileRange!a(Mallocator.instance, rows).approxEqual(spread));
        assert(frequencyInterquartileRangeAssumeSorted!a(sorted, mass).approxEqual(spread));

        double[6] deviations;
        foreach (i, x; expanded) deviations[i] = abs(x - q[1]);
        const mad = quantile!a(deviations[], 0.5);
        assert(frequencyMedianAbsoluteDeviation!a(values, counts).approxEqual(mad));
        const double[5] floating = [30, 2, double.nan, 7, 0];
        assert(makeFrequencyMedianAbsoluteDeviation!a(Mallocator.instance, floating, counts).approxEqual(mad));
        assert(frequencyInterquartileRange!a([42], [7]) == 0);
        assert(frequencyMedianAbsoluteDeviation!a([42], [7]) == 0);

        // Translating a tight cluster must preserve its spread even when
        // the absolute quartiles or center round to the same large value.
        long[6] wide;
        foreach (i, x; expanded) wide[i] = long.max - 30 + x;
        assert(interquartileRangeAssumeSorted!a(wide).approxEqual(spread));
        long[4] compact;
        double[4] shifted;
        foreach (i, x; sorted)
        {
            compact[i] = long.max - 30 + x;
            shifted[i] = 0x1p52 + x;
        }
        assert(frequencyInterquartileRange!a(compact, mass).approxEqual(spread));
        assert(rcFrequencyMedianAbsoluteDeviation!a(compact, mass).approxEqual(mad));
        assert(frequencyMedianAbsoluteDeviation!a(shifted, mass).approxEqual(mad));
    }}
}

// Compact counts must reproduce the spread of the expanded observations,
// including when rounding each quartile to double would erase their distance.
version(mir_stat_test) @safe unittest
{
    import std.math: fabs;
    alias A = QuantileAlgo;
    const long top = long.max;
    const long[5] data = [top, top - 1, top - 4, top - 2, top - 2];
    const int[5] counts = [1, 2, 0, 1, 2];
    const long[6] expanded = [top - 2, top - 2, top - 2, top - 1, top - 1, top];
    auto sorted = frequencyQuantileTableSortFirst(data, counts);
    auto partitioned = frequencyQuantileTableByPartition(data, counts);
    static foreach (a; [A.type1, A.type2, A.type3, A.type4, A.type5,
                        A.type6, A.type7, A.type8, A.type9])
    {{
        const expected = interquartileRangeAssumeSorted!a(expanded);
        assert(expected > 0);
        assert(fabs(cast(double)frequencyInterquartileRange!a(data, counts) - expected) <= 4 * double.epsilon);
        assert(fabs(cast(double)sorted.interquartileRange!a() - expected) <= 4 * double.epsilon);
        assert(fabs(cast(double)partitioned.interquartileRange!a() - expected) <= 4 * double.epsilon);
    }}
    const long[2] extremes = [long.min, long.max];
    const int[2] ones = [1, 1];
    assert(rcFrequencyInterquartileRange!(ulong, A.type3)(extremes, ones) == ulong.max);
    static assert(is(typeof(frequencyInterquartileRange!(A.type1)(data, counts)) == long));
    static assert(is(typeof(frequencyInterquartileRange!(A.type2)(data, counts)) == double));
    assert(frequencyInterquartileRangeAssumeSorted(extremes[0 .. 1], ones[0 .. 1]) == 0);
    assert(frequencyInterquartileRange!(ubyte, A.type1)([1.25, 3.75], ones) == 2);
    enum ulong quarter = 1UL << 51;
    const ulong[3] large = [quarter, 2 * quarter, quarter];
    assert(rcFrequencyInterquartileRange([top - 2, top - 1, top], large) == 0.5);
}

// An unordered batch large enough for frequency partition selection must keep
// each selected observation until the spread is evaluated.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math: nextUp;
    alias A = QuantileAlgo;
    const double lo = 1.0, hi = nextUp(lo);
    double[64] data;
    int[64] counts = 1;
    foreach (i, ref x; data) x = i % 2 ? lo : hi;
    assert(rcFrequencyInterquartileRange!(A.type2)(data, counts) == double.epsilon);
    double[2] pair = [lo, hi];
    assert(rcFrequencyInterquartileRange!(A.type7)(pair, counts[0 .. 2]) == double.epsilon / 2);
}

/++ Compute the median absolute deviation of the sample represented by counts.
Params:
    F = optional numeric type, inferred from the observations when omitted. Integral types promote to double.
    algorithm = frequency quantile estimator (default type7), applied to both the center and the absolute deviations
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median absolute deviation as a scalar.
+/
template makeFrequencyMedianAbsoluteDeviation(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isIntegral!F || isFloatingPoint!F))
{
    /// ditto
    auto makeFrequencyMedianAbsoluteDeviation(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
    {
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return allocatedWeightedMAD!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.custom)(
            allocator, data, counts);
    }
}

/// ditto
template makeFrequencyMedianAbsoluteDeviation(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias makeFrequencyMedianAbsoluteDeviation = .makeFrequencyMedianAbsoluteDeviation!(void, algorithm);
}

/++ Compute the median absolute deviation of the sample represented by counts.
Params:
    F = optional numeric type, inferred from the observations when omitted. Integral types promote to double.
    algorithm = frequency quantile estimator (default type7), applied to both the center and the absolute deviations
    data = one-dimensional observations, finite wherever the count is positive
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    The expanded-sample median absolute deviation as a scalar.
+/
template rcFrequencyMedianAbsoluteDeviation(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (isFrequencyQuantileAlgo!algorithm && (is(F == void) || isIntegral!F || isFloatingPoint!F))
{
    /// ditto
    auto rcFrequencyMedianAbsoluteDeviation(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
    {
        QuantileContext context;
        alias Result = FrequencyQuantileResult!(F, Data, algorithm);
        return allocatedWeightedMAD!(Result, WeightInterpretation.frequency, algorithm, QuantileAllocation.rc)(
            context, data, counts);
    }
}

/// ditto
template rcFrequencyMedianAbsoluteDeviation(QuantileAlgo algorithm)
    if (isFrequencyQuantileAlgo!algorithm)
{
    alias rcFrequencyMedianAbsoluteDeviation = .rcFrequencyMedianAbsoluteDeviation!(void, algorithm);
}

version(mir_stat_test) unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    import std.meta : AliasSeq;

    // Positive counts represent [0, 0, 0, 10, 10, 10].
    const int[4] data = [0, 0, 10, 200], counts = [1, 2, 3, 0];
    const double[3] probabilities = [0.75, 0.5, 0.25];
    auto rows = assumeWeightedSorted(data[], counts[]);
    auto allocator = Mallocator.instance;

    static foreach (query; AliasSeq!(frequencyQuantile, rcFrequencyQuantile,
        frequencyQuantileSortFirst, rcFrequencyQuantileSortFirst,
        frequencyQuantileAssumeSorted, rcFrequencyQuantileAssumeSorted))
    {
        assert(query(data, counts, 0.5) == 5);
        assert(query!(float, QuantileAlgo.type8)(rows, probabilities) == [10, 5, 0]);
        assert(query!(QuantileAlgo.type1)(data, counts, 0.5) == 0);
    }
    static foreach (query; AliasSeq!(makeFrequencyQuantile, makeFrequencyQuantileSortFirst,
        makeFrequencyQuantileAssumeSorted))
    {{
        assert(query(allocator, data, counts, 0.5) == 5);
        auto batch = query!(float, QuantileAlgo.type8)(allocator, rows, probabilities);
        scope(exit) allocator.dispose(batch.field);
        assert(batch == [10, 5, 0]);
    }}
    static foreach (medianOf; AliasSeq!(frequencyMedian, rcFrequencyMedian, frequencyMedianAssumeSorted))
    {
        assert(medianOf(data, counts) == 5 && medianOf(rows) == 5);
    }
    assert(makeFrequencyMedian(allocator, data, counts) == 5 && makeFrequencyMedian(allocator, rows) == 5);
    static foreach (spread; AliasSeq!(frequencyInterquartileRange, rcFrequencyInterquartileRange,
        frequencyInterquartileRangeAssumeSorted))
    {
        assert(spread(data, counts) == 10 && spread(rows) == 10);
    }
    assert(makeFrequencyInterquartileRange(allocator, data, counts) == 10);
    assert(makeFrequencyInterquartileRange(allocator, rows) == 10);
    assert(frequencyMedianAbsoluteDeviation(data, counts) == 5);
    assert(rcFrequencyMedianAbsoluteDeviation(data, counts) == 5);
    assert(makeFrequencyMedianAbsoluteDeviation(allocator, data, counts) == 5);

    const int[2] pair = [0, 1], equalCounts = [1, 1];
    static foreach (mad; AliasSeq!(frequencyMedianAbsoluteDeviation, rcFrequencyMedianAbsoluteDeviation))
    {{
        auto result = mad!int(pair, equalCounts);
        static assert(is(typeof(result) == double));
        assert(result == 0.5);
    }}
    auto customMAD = makeFrequencyMedianAbsoluteDeviation!int(allocator, pair, equalCounts);
    static assert(is(typeof(customMAD) == double));
    assert(customMAD == 0.5);

    static foreach (prepare; AliasSeq!(frequencyQuantileTable, rcFrequencyQuantileTable,
        frequencyQuantileTableByPartition, rcFrequencyQuantileTableByPartition))
    {{
        auto table = prepare(data, counts);
        assert(table.quantile(0.5) == 5 && table.interquartileRange == 10);
    }}
    static foreach (prepare; AliasSeq!(makeFrequencyQuantileTable, makeFrequencyQuantileTableByPartition))
    {{
        auto table = prepare(allocator, data, counts);
        scope(exit) table.dispose(allocator);
        assert(table.quantile(0.5) == 5 && table.interquartileRange == 10);
    }}
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[3] data = [10, 0, 99], counts = [3, 3, 0];
    double[2] probabilities = [0.5, 0.25], result;
    ulong[frequencyQuantileScratchLength(3)] scratch;
    frequencyQuantileSortFirstInto(data, counts, probabilities, result, scratch[]);
    assert(data == [0, 10, 99] && counts == [3, 3, 0]);
    auto rows = assumeWeightedSorted(data[], counts[]);
    frequencyQuantileAssumeSortedInto(rows, probabilities, result, scratch[]);
    assert(result == [5, 0]);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.meta : AliasSeq;
    static foreach (T; AliasSeq!(double, real))
    {{
        const u = T.epsilon;
        foreach (sign; [1, -1])
        {
            const T high = sign * (1 + 3 * u);
            const T[6] values = [sign, sign, sign, high, high, sign * (1 + 4 * u)];
            const int[6] counts = [1, 1, 1, 1, 1, 1];
            assert(rcMedianAbsoluteDeviation(values) == 1.5L * u);
            assert(rcFrequencyMedianAbsoluteDeviation(values, counts) == 1.5L * u);
        }
    }}
    // The exact center is 1.5 units of the smallest representable spacing.
    enum t = double.min_normal * double.epsilon;
    const double[4] tiny = [0, t, 2*t, 4*t];
    const int[4] equal = [1, 1, 1, 1];
    assert(rcMedianAbsoluteDeviation(tiny) == t);
    assert(rcFrequencyMedianAbsoluteDeviation(tiny, equal) == t);

    enum m = double.min_normal;
    foreach (outer; [m - t, m + t])
    {
        const double[4] crossing = [-outer, 0, t, outer + t];
        const expected = (outer + t) / 2;
        assert(rcMedianAbsoluteDeviation(crossing) == expected);
        assert(rcFrequencyMedianAbsoluteDeviation(crossing, equal) == expected);
    }

    // Subtract the exactly representable center 1.5 directly. Subtracting
    // from the endpoint 1 first would round away a unit at the far left.
    const double[4] wide = [-0x1p53, 1, 2, 0x1p53 + 4];
    assert(rcMedianAbsoluteDeviation(wide) == 0x1p52 + 1);
    assert(rcFrequencyMedianAbsoluteDeviation(wide, equal) == 0x1p52 + 1);

    // One distance overflows in real, while the selected deviation is finite.
    const real h = 0x1p-1L * real.max;
    const real[4] extremes = [-real.max, h, real.max, real.max];
    const int[4] ones = [1, 1, 1, 1];
    assert(rcMedianAbsoluteDeviation(extremes) == h / 2);
    assert(rcFrequencyMedianAbsoluteDeviation(extremes, ones) == h / 2);
}

// Ordinary MAD fixes the median convention. For other types apply the
// selected ordinary quantile twice to independently expanded observations.
version(mir_stat_test) @safe unittest
{
    alias A = QuantileAlgo;
    const int[5] values = [17, -3, 2, 2, 100], counts = [2, 1, 1, 2, 0];
    const double[6] expanded = [-3, 2, 2, 2, 17, 17];
    static foreach (a; [A.type1, A.type2, A.type3, A.type4, A.type5,
                        A.type6, A.type7, A.type8, A.type9])
    {{
        foreach (n; [5, 6])
        {
            int[5] mass = counts;
            mass[0] = n - 4;
            const center = quantileAssumeSorted!a(expanded[0 .. n], 0.5);
            double[6] distances;
            import std.math: abs;
            foreach (i; 0 .. n) distances[i] = abs(expanded[i] - center);
            const expected = quantile!a(distances[0 .. n], 0.5);
            assert(frequencyMedianAbsoluteDeviation!a(values, mass) == expected);
            const double[5] floating = [17, -3, 2, 2, double.nan];
            assert(rcFrequencyMedianAbsoluteDeviation!a(floating, mass) == expected);
        }
    }}
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    // With type1 the lower median is 2 at both stages. Averaging the
    // middle deviations (2 and 8) at the second stage would give 5.
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type1)([0, 2, 10, 25], [1, 1, 1, 1]) == 2);
    const long[4] wide = [long.min, long.max - 2, long.max - 1, long.max];
    const int[4] ones = [1, 1, 1, 1];
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type2)(wide, ones) == 1);
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type7)(wide, ones) == 1);
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type3)(wide, ones) == 1);
    enum ulong count = 1UL << 52;
    const ulong[2] counts = [count, count];
    const ulong[2] adjacent = [ulong.max - 1, ulong.max];
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type9)(adjacent, counts) == 0.5);
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type4)(adjacent, counts) == 0);
    assert(rcFrequencyMedianAbsoluteDeviation!(A.type6)(adjacent[0 .. 1], counts[0 .. 1]) == 0);
}

version(mir_stat_test)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.math.common: approxEqual;

    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    // In expanded order each value 0..63 occurs twice. The extra row has
    // zero weight, and whole-valued floating-point counts are accepted.
    int[65] values;
    double[65] counts = 0;
    foreach (i; 0 .. 64)
    {
        values[i] = i * 17 % 64;
        counts[i] = 2;
    }
    const real[8] levels = [1, 0.5L, 0, 0.25L, 0.75L, 0.25L, 0.125L, 0.5L];
    static foreach (algorithm; [A.type7, A.type8])
    {{
        alias Entry = WeightedQuantileEntry!(int, W.frequency, algorithm);
        Entry[64] rows;
        foreach (i, ref row; rows)
            row = Entry(values[i], 2);
        WeightedBatchResult!real selected;
        const real[1] medianLevel = [0.5L];
        assert(!tryWeightedBatch!(W.frequency, algorithm)(rows[0 .. 31].sliced, 2, medianLevel[], selected));
        foreach (endpoint; [0.0L, 1.0L])
            assert(!tryWeightedBatch!(W.frequency, algorithm)(rows[0 .. 32].sliced, 2, endpoint, selected));
        // Use a separate workspace because selection permutes the rows.
        Entry[32] small;
        int[32] observations;
        int[32] frequencies = 2;
        foreach (i, ref row; small)
        {
            observations[i] = 17 * i % 32;
            row = Entry(observations[i], 2);
        }
        assert(tryWeightedBatch!(W.frequency, algorithm)(small[].sliced, 2, medianLevel[], selected));
        assert(selected.values[0] == 15.5L);
        alias single = rcFrequencyQuantile!(real, algorithm);
        assert(single(observations, frequencies, medianLevel[0]) == 15.5L);
        assert(single(observations, frequencies, medianLevel)[0] == 15.5L);
        // An extra copy of value 31 puts the median exactly at expanded rank 32 (zero-based).
        frequencies[15] = 3;
        assert(single(observations, frequencies, medianLevel[0]) == 16);
        assert(!tryWeightedBatch!(W.frequency, algorithm)(rows[0 .. 63].sliced, 2, levels[].sliced, selected));
        assert(tryWeightedBatch!(W.frequency, algorithm)(rows[].sliced, 2, levels[].sliced, selected));

        auto gc = frequencyQuantile!(real, algorithm)(values, counts, levels);
        auto rc = rcFrequencyQuantile!(real, algorithm)(values, counts, levels);
        auto custom = makeFrequencyQuantile!(real, algorithm)(Mallocator.instance, values, counts, levels);
        scope(exit) Mallocator.instance.dispose(custom.field);
        foreach (i, p; levels)
        {
            // Independent interpolation in the conceptual 128-element sample.
            real h = algorithm == A.type7 ? 127 * p : (128 + 1.0L / 3) * p - 2.0L / 3;
            h = h < 0 ? 0 : h > 127 ? 127 : h;
            const rank = cast(int) h;
            const expected = rank / 2 + (rank % 2 && rank < 127 ? h - rank : 0);
            assert(approxEqual(selected.values[i], expected, 64 * real.epsilon, 64 * real.epsilon));
            assert(gc[i] == selected.values[i] && rc[i] == gc[i] && custom[i] == gc[i]);
        }
    }}
}

version(mir_stat_test)
@safe pure unittest
{
    import std.math: nextafter;
    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    enum total = weightedQuantileMaxFrequency;
    enum quarter = total / 4;
    enum long unit = 1L << 50;
    ulong[64] counts;
    long[64] values;
    foreach (i; 0 .. 64)
    {
        const order = 17 * i % 64;
        values[i] = order * (12 * unit);
        counts[i] = order == 0 ? quarter : order == 63 ? total - quarter - 62 : 1;
    }
    const real boundary = cast(real)(quarter - 1) / (total - 1);
    const real[8] levels = [1, 0, boundary, nextafter(boundary, 1.0L),
        nextafter(boundary, 0.0L), 0.5L, nextafter(1.0L, 0.0L), 0.25L];
    static foreach (algorithm; [A.type7, A.type8])
    {{
        auto batch = rcFrequencyQuantile!(real, algorithm)(values, counts, levels);
        // For N = 4q, type 7 lies 3/4 of the way from 0 to 12 units.
        // For N = 4q+3, it lies halfway from 12 to 24. At p = 1/4 the type 8 correction
        // (4*p - 2)/3 lowers the rank by 1/3, subtracting four units.
        static assert(total % 4 == 0 || total % 4 == 3);
        enum type7Units = total % 4 == 0 ? 9 : 18;
        enum expectedUnits = algorithm == A.type7 ? type7Units : type7Units - 4;
        assert(batch[7] == expectedUnits * unit);
        foreach (i, probability; levels)
            assert(batch[i] == rcFrequencyQuantile!(real, algorithm)(values, counts, probability));
    }}
}

// Adjacent ranks with equal integer values can belong to a single row or
// straddle two rows. Preserve the sorted lookup's interpolation rounding.
version(mir_stat_test)
@safe pure unittest
{
    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    int[65] values;
    int[65] counts;
    foreach (i; 0 .. values.length)
    {
        values[i] = 699906384 + cast(int)((17 * i) % 65);
        counts[i] = 1;
    }
    values[1] = values[0];
    foreach (split; [true, false])
    {
        counts[0] = split ? 1 : 2;
        counts[1] = split ? 1 : 0;
        const real[2] levels = [0x1.1c3a9f8de6439p-44L / 64, 0.5L];
        const table = rcFrequencyQuantileTable(values, counts);
        auto batch = rcFrequencyQuantile!(real, A.type7)(values, counts, levels);
        foreach (i, p; levels)
        {
            assert(batch[i] is table.quantile!(real, A.type7)(p));
            assert(batch[i] is rcFrequencyQuantile!(real, A.type7)(values, counts, p));
        }
    }
}

// Floating-point observations retain their fractional part during rank selection.
version(mir_stat_test)
@safe pure unittest
{
    import std.meta: AliasSeq;
    import mir.ndslice.slice: sliced;
    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    static foreach (T; AliasSeq!(float, double))
    static foreach (algorithm; [A.type7, A.type8])
    {{
        T[64] values;
        int[64] counts = 2;
        alias Entry = WeightedQuantileEntry!(T, W.frequency, algorithm);
        Entry[64] rows;
        foreach (i, ref value; values)
        {
            value = cast(T)((17 * i) % 64 + 0.25);
            rows[i] = Entry(value, 2);
        }
        const double[4] levels = [0.5, 0, 0.25, 1];
        WeightedBatchResult!double selected;
        assert(tryWeightedBatch!(W.frequency, algorithm)(rows[].sliced, 2, levels[], selected));
        auto result = frequencyQuantile!(double, algorithm)(values, counts, levels);
        foreach (i, p; levels)
            assert(result[i] == selected.values[i] &&
                result[i] == rcFrequencyQuantile!(double, algorithm)(values, counts, p));
        static if (algorithm == A.type7)
            assert(result == [31.75, 0.25, 16.0, 63.25]);
    }}
}

// Exhausting frequency selection's budget still finishes through sorted lookup.
version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    enum count = 2048;
    int[count] values, counts;
    foreach (i; 0 .. count)
    {
        values[i] = (461 * i + count / 2) % count;
        counts[i] = 1 + values[i] % 3;
    }
    // Repeat the requests to exhaust the same budget at both batch sizes.
    real[16] probabilities;
    foreach (i, ref p; probabilities)
        p = cast(real)(i % 8) / 7;
    foreach (k; [8, 16])
    static foreach (algorithm; [A.type7, A.type8])
    {{
        auto levels = probabilities[0 .. k];
        alias Entry = WeightedQuantileEntry!(int, W.frequency, algorithm);
        Entry[count] rows;
        foreach (i, ref row; rows)
            row = Entry(values[i], counts[i]);
        WeightedBatchResult!double selected;
        assert(!tryWeightedBatch!(W.frequency, algorithm)(rows[].sliced, 3, levels[], selected));
        foreach (row; rows)
            assert(row.cumulative == 1 + row.value % 3);
        auto result = frequencyQuantile!(double, algorithm)(values, counts, levels);
        foreach (i, p; levels)
            assert(result[i] == rcFrequencyQuantile!(double, algorithm)(values, counts, p));
    }}
}
