/++
Medians, ordinary and weighted quantiles, and robust measures of spread.

Import `mir.stat.descriptive.univariate.quantiles` directly, or use
$(MREF mir,stat,descriptive,univariate) for the complete univariate API.

## What does each row represent?

$(UL
    $(LI $(QREF ordinary, quantile)
        gives each observation equal weight and defaults to type 7.)
    $(LI $(QREF frequency, frequencyQuantile)
        uses whole-number counts. It defaults to type 7 on the
        represented sample without expanding it.)
    $(LI $(QREF weighted, weightedQuantile)
        treats weights as relative masses, even when they are integers.
        The default is type 1, the first value whose cumulative share reaches
        the requested probability.)
)

With equal mass at 0 and 10, the cumulative share reaches one half at 0.
$(QREF weighted, weightedMedian)
uses type 2 and averages the two values at this exact split.

------
import mir.stat.descriptive.univariate.quantiles;

int[2] values = [0, 10];
int[2] weights = [1, 1];
assert(quantile(values, 0.5) == 5);
assert(frequencyQuantile(values, weights, 0.5) == 5);
assert(weightedQuantile(values, weights, 0.5) == 0);
assert(weightedMedian(values, weights) == 5);
------

Choose an estimator with $(QREF common, QuantileAlgo).
For relative weights, type 3 uses fractional ranks with ties to even.
Types 4 through 9 use Akinshin's probability window by default.
Choose $(D RelativeQuantileMethod.fractionalRank) to interpolate between
adjacent observations instead. See
$(QREF paired, RelativeQuantileMethod).

## When are the probabilities known?

For one probability, pass a scalar. If you know several probabilities up
front, pass them together to share preparation and keep the results in
request order. If more requests will arrive later, prepare a table once.

------
import mir.stat.descriptive.univariate.quantiles;

int[2] values = [0, 10];
int[2] counts = [1, 3]; // Represents [0, 10, 10, 10].
auto batch = frequencyQuantile(values, counts, [0.75, 0.25]);
assert(batch[0] == 10 && batch[1] == 7.5);

auto table = frequencyQuantileTable(values, counts);
assert(table.quantile(0.25) == 7.5);
assert(table.median == 10);
------

## Choosing a table

Partitioning can save work for a few nearby queries on unordered data.
For many queries spread across the sample, consider sorting once.

$(BOOKTABLE ,
    $(TR $(TH Input) $(TH Default table) $(TH Sorted queries) $(TH Partitioned queries))
    $(TR $(TD Ordinary) $(TD Partitioned)
        $(TD $(QREF ordinary, quantileAssumeSorted) on already sorted data)
        $(TD $(QREF ordinary, quantileTable)))
    $(TR $(TD Frequency) $(TD Sorted)
        $(TD $(QREF frequency, frequencyQuantileTableSortFirst))
        $(TD $(QREF frequency, frequencyQuantileTableByPartition)))
    $(TR $(TD Relative) $(TD Sorted)
        $(TD $(QREF weighted, weightedQuantileTableSortFirst))
        $(TD $(QREF weighted, tryWeightedQuantileTableByPartition)))
)

$(QREF frequency, frequencyQuantileTable) and $(QREF weighted, weightedQuantileTable)
always use the same sorted preparation as their `SortFirst` counterparts.
Neither switches to partitioning as queries arrive.

$(UL
    $(LI The sorted frequency table supports all estimators. The default
        partitioned frequency table supports types 1 through 9.
        Zero observations with the same positive count must have the same
        sign for partitioning.)
    $(LI Both default relative tables support types 1 and 2. For types 3
        through 9, specify the estimator at construction. The partition
        factory can decline if it cannot certify exact sums or if the
        positive-weight observations include both signs of zero. Check
        `isNull` before calling `get`. For a sorted fallback, pass the same
        estimator and method to $(QREF weighted, weightedQuantileTableSortFirst).
        Omitting `fractionalRank` for types 4 through 9 selects Akinshin.)
    $(LI For trimmed Harrell-Davis, specify the estimator when building a
        frequency or relative partitioned table. Untrimmed Harrell-Davis
        requires a full ordering and is unavailable on partitioned tables.)
)

Use $(QREF weighted, weightedQuantileTableSortFirst) to choose the
estimator and method for a sorted relative-weight table. This example
uses type 7 with fractional ranks.

------
import mir.stat.descriptive.univariate.quantiles;

int[3] values = [0, 12, 24];
int[3] weights = [1, 2, 1];
auto table = weightedQuantileTableSortFirst!(
    QuantileAlgo.type7, RelativeQuantileMethod.fractionalRank)(values, weights);
assert(table.quantile(0.375) == 10.5);
------

## Ordering and storage

Ordinary observations may include infinities but must exclude NaNs.
Counts and relative weights must be finite and nonnegative, with at least
one positive entry. The total count must stay within the limit documented
by $(QREF frequency, frequencyQuantile).
Rows with zero weight are ignored. Observations with
positive weight must be finite. For `AssumeSorted` calls, supply ascending
observations. Within ties, order positive weights from smallest to largest.
$(QREF paired, assumeWeightedSorted)
borrows the ordered pair of inputs.

Table factories copy their inputs. Sorted tables support read-only queries.
Partitioned tables share mutable state across copies, so serialize their
queries. The default factories use GC storage, `rc` variants use reference
counting, and `make` variants use a caller-supplied allocator. Dispose of a
custom table once with its allocator.

`Into` writes to caller-provided output. Ordinary
$(QREF ordinary, quantileInto)
may reorder its workspace. Use
$(QREF ordinary, quantileCopyInto)
to preserve the observations. The frequency and relative `SortFirstInto`
functions sort observations and weights together in place.

See the $(LINK2 https://github.com/libmir/mir-stat/blob/master/benchmarks/weighted-quantiles/README.md#reusable-quantile-tables, table benchmarks),
$(LINK2 https://github.com/libmir/mir-stat/blob/master/benchmarks/harrell-davis/README.md, Harrell-Davis benchmarks)
and $(LINK2 https://github.com/libmir/mir-stat/blob/master/design/quantile-selection.md, quantile selection design).

Like $(REF_ALTTEXT $(D weightedMean), weightedMean, mir, stat, descriptive, univariate, means)
and $(REF_ALTTEXT $(D weightedSum), weightedSum, mir, stat, descriptive, univariate, sums),
weighted quantiles take observations before weights. Weight requirements
and normalization depend on the statistic.

$(SCRIPT inhibitQuickIndex = 1;)
$(SCRIPT
// Preserve links to declarations moved off the original module page.
(function () {
    var anchor = window.location.hash.slice(1);
    var symbolPath = anchor.startsWith('.') ? anchor.slice(1) : anchor;
    var name = symbolPath.split('.')[0];
    var page;
    if (name === 'QuantileAlgo' || name === 'quantileType')
        page = 'common';
    else if (/^((Partitioned)?(Frequency|Weighted)|(Continuous|NearestEven|HarrellDavis)Weighted|Partitioned(Akinshin|FractionalRank))QuantileTable$/.test(name))
        page = 'tables';
    else if (/^(RelativeQuantileMethod|SortedWeightedObservations|assumeWeightedSorted)$/.test(name))
        page = 'paired';
    else if (/^(weighted|rcWeighted|makeWeighted|tryWeighted|tryRcWeighted|tryMakeWeighted)/.test(name))
        page = 'weighted';
    else if (/^(frequency|rcFrequency|makeFrequency)/.test(name))
        page = 'frequency';
    else if (/^(quantile|median|interquartileRange|QuantileTable|rcquantile|rcQuantileTable|rcMedian|rcInterquartileRange|makeQuantile|makeMedian|makeInterquartileRange)/.test(name))
        page = 'ordinary';
    if (page)
        window.location.replace('mir_stat_descriptive_univariate_quantiles_' + page + '.html#.' + symbolPath);
})();
)

$(DIVC quickindex,
$(BOOKTABLE,
$(TR $(TH Category) $(TH Declarations))
    $(TR $(TD Ordinary quantiles) $(TD
        $(QREF ordinary, median)$(NBSP)
        $(QREF ordinary, medianInPlace)$(NBSP)
        $(QREF ordinary, medianAssumeSorted)$(NBSP)
        $(QREF ordinary, rcMedian)$(NBSP)
        $(QREF ordinary, makeMedian)$(NBSP)
        $(QREF ordinary, quantile)$(NBSP)
        $(QREF ordinary, quantileInPlace)$(NBSP)
        $(QREF ordinary, rcquantile)$(NBSP)
        $(QREF ordinary, rcquantileInPlace)$(NBSP)
        $(QREF ordinary, makeQuantile)$(NBSP)
        $(QREF ordinary, makeQuantileInPlace)$(NBSP)
        $(QREF ordinary, quantileInto)$(NBSP)
        $(QREF ordinary, quantileCopyInto)$(NBSP)
        $(QREF ordinary, quantileSortFirst)$(NBSP)
        $(QREF ordinary, quantileSortFirstInPlace)$(NBSP)
        $(QREF ordinary, rcquantileSortFirst)$(NBSP)
        $(QREF ordinary, rcquantileSortFirstInPlace)$(NBSP)
        $(QREF ordinary, makeQuantileSortFirst)$(NBSP)
        $(QREF ordinary, makeQuantileSortFirstInPlace)$(NBSP)
        $(QREF ordinary, quantileSortFirstInto)$(NBSP)
        $(QREF ordinary, quantileSortFirstCopyInto)$(NBSP)
        $(QREF ordinary, quantileScratchLength)$(NBSP)
        $(QREF ordinary, quantileAssumeSorted)$(NBSP)
        $(QREF ordinary, rcquantileAssumeSorted)$(NBSP)
        $(QREF ordinary, makeQuantileAssumeSorted)$(NBSP)
        $(QREF ordinary, quantileAssumeSortedInto)$(NBSP)
    ))
    $(TR $(TD Ordinary tables) $(TD
        $(QREF ordinary, QuantileTable)$(NBSP)
        $(QREF ordinary, quantileTable)$(NBSP)
        $(QREF ordinary, rcQuantileTable)$(NBSP)
        $(QREF ordinary, makeQuantileTable)$(NBSP)
    ))
    $(TR $(TD Ordinary spread) $(TD
        $(QREF ordinary, interquartileRange)$(NBSP)
        $(QREF ordinary, interquartileRangeInPlace)$(NBSP)
        $(QREF ordinary, interquartileRangeAssumeSorted)$(NBSP)
        $(QREF ordinary, rcInterquartileRange)$(NBSP)
        $(QREF ordinary, makeInterquartileRange)$(NBSP)
        $(QREF ordinary, medianAbsoluteDeviation)$(NBSP)
        $(QREF ordinary, rcMedianAbsoluteDeviation)$(NBSP)
        $(QREF ordinary, makeMedianAbsoluteDeviation)$(NBSP)
    ))
    $(TR $(TD Frequency counts) $(TD
        $(QREF frequency, frequencyMedian)$(NBSP)
        $(QREF frequency, frequencyMedianAssumeSorted)$(NBSP)
        $(QREF frequency, rcFrequencyMedian)$(NBSP)
        $(QREF frequency, makeFrequencyMedian)$(NBSP)
        $(QREF frequency, frequencyQuantile)$(NBSP)
        $(QREF frequency, rcFrequencyQuantile)$(NBSP)
        $(QREF frequency, frequencyQuantileSortFirst)$(NBSP)
        $(QREF frequency, frequencyQuantileAssumeSorted)$(NBSP)
        $(QREF frequency, rcFrequencyQuantileSortFirst)$(NBSP)
        $(QREF frequency, rcFrequencyQuantileAssumeSorted)$(NBSP)
        $(QREF frequency, makeFrequencyQuantileSortFirst)$(NBSP)
        $(QREF frequency, makeFrequencyQuantileAssumeSorted)$(NBSP)
        $(QREF frequency, makeFrequencyQuantile)$(NBSP)
        $(QREF frequency, frequencyQuantileSortFirstInto)$(NBSP)
        $(QREF frequency, frequencyQuantileAssumeSortedInto)$(NBSP)
        $(QREF frequency, frequencyQuantileScratchLength)$(NBSP)
    ))
    $(TR $(TD Frequency tables) $(TD
        $(QREF tables, FrequencyQuantileTable)$(NBSP)
        $(QREF tables, PartitionedFrequencyQuantileTable)$(NBSP)
        $(QREF frequency, frequencyQuantileTable)$(NBSP)
        $(QREF frequency, frequencyQuantileTableSortFirst)$(NBSP)
        $(QREF frequency, frequencyQuantileTableByPartition)$(NBSP)
        $(QREF frequency, rcFrequencyQuantileTable)$(NBSP)
        $(QREF frequency, rcFrequencyQuantileTableSortFirst)$(NBSP)
        $(QREF frequency, rcFrequencyQuantileTableByPartition)$(NBSP)
        $(QREF frequency, makeFrequencyQuantileTable)$(NBSP)
        $(QREF frequency, makeFrequencyQuantileTableSortFirst)$(NBSP)
        $(QREF frequency, makeFrequencyQuantileTableByPartition)$(NBSP)
    ))
    $(TR $(TD Frequency spread) $(TD
        $(QREF frequency, frequencyInterquartileRange)$(NBSP)
        $(QREF frequency, frequencyInterquartileRangeAssumeSorted)$(NBSP)
        $(QREF frequency, rcFrequencyInterquartileRange)$(NBSP)
        $(QREF frequency, makeFrequencyInterquartileRange)$(NBSP)
        $(QREF frequency, frequencyMedianAbsoluteDeviation)$(NBSP)
        $(QREF frequency, rcFrequencyMedianAbsoluteDeviation)$(NBSP)
        $(QREF frequency, makeFrequencyMedianAbsoluteDeviation)$(NBSP)
    ))
    $(TR $(TD Relative weights) $(TD
        $(QREF weighted, weightedMedian)$(NBSP)
        $(QREF weighted, weightedMedianAssumeSorted)$(NBSP)
        $(QREF weighted, rcWeightedMedian)$(NBSP)
        $(QREF weighted, makeWeightedMedian)$(NBSP)
        $(QREF weighted, weightedQuantile)$(NBSP)
        $(QREF weighted, rcWeightedQuantile)$(NBSP)
        $(QREF weighted, weightedQuantileSortFirst)$(NBSP)
        $(QREF weighted, weightedQuantileAssumeSorted)$(NBSP)
        $(QREF weighted, rcWeightedQuantileSortFirst)$(NBSP)
        $(QREF weighted, rcWeightedQuantileAssumeSorted)$(NBSP)
        $(QREF weighted, makeWeightedQuantileSortFirst)$(NBSP)
        $(QREF weighted, makeWeightedQuantileAssumeSorted)$(NBSP)
        $(QREF weighted, makeWeightedQuantile)$(NBSP)
        $(QREF weighted, weightedQuantileSortFirstInto)$(NBSP)
        $(QREF weighted, weightedQuantileAssumeSortedInto)$(NBSP)
        $(QREF weighted, weightedQuantileScratchLength)$(NBSP)
    ))
    $(TR $(TD Relative-weight tables) $(TD
        $(QREF tables, PartitionedAkinshinQuantileTable)$(NBSP)
        $(QREF tables, PartitionedFractionalRankQuantileTable)$(NBSP)
        $(QREF tables, PartitionedWeightedQuantileTable)$(NBSP)
        $(QREF tables, WeightedQuantileTable)$(NBSP)
        $(QREF tables, NearestEvenWeightedQuantileTable)$(NBSP)
        $(QREF tables, HarrellDavisWeightedQuantileTable)$(NBSP)
        $(QREF tables, ContinuousWeightedQuantileTable)$(NBSP)
        $(QREF weighted, weightedQuantileTable)$(NBSP)
        $(QREF weighted, weightedQuantileTableSortFirst)$(NBSP)
        $(QREF weighted, tryWeightedQuantileTableByPartition)$(NBSP)
        $(QREF weighted, rcWeightedQuantileTable)$(NBSP)
        $(QREF weighted, rcWeightedQuantileTableSortFirst)$(NBSP)
        $(QREF weighted, tryRcWeightedQuantileTableByPartition)$(NBSP)
        $(QREF weighted, makeWeightedQuantileTable)$(NBSP)
        $(QREF weighted, makeWeightedQuantileTableSortFirst)$(NBSP)
        $(QREF weighted, tryMakeWeightedQuantileTableByPartition)$(NBSP)
    ))
    $(TR $(TD Relative spread) $(TD
        $(QREF weighted, weightedInterquartileRange)$(NBSP)
        $(QREF weighted, weightedInterquartileRangeAssumeSorted)$(NBSP)
        $(QREF weighted, rcWeightedInterquartileRange)$(NBSP)
        $(QREF weighted, makeWeightedInterquartileRange)$(NBSP)
        $(QREF weighted, weightedMedianAbsoluteDeviation)$(NBSP)
        $(QREF weighted, rcWeightedMedianAbsoluteDeviation)$(NBSP)
        $(QREF weighted, makeWeightedMedianAbsoluteDeviation)$(NBSP)
    ))
    $(TR $(TD Algorithm selection) $(TD
        $(QREF common, QuantileAlgo)$(NBSP)
        $(QREF paired, RelativeQuantileMethod)$(NBSP)
    ))
    $(TR $(TD Ordered pairs) $(TD
        $(QREF paired, assumeWeightedSorted)$(NBSP)
        $(QREF paired, SortedWeightedObservations)$(NBSP)
    ))
))

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall, Ilya Yaroshenko
Copyright: 2022-3 Mir Stat Authors.

Macros:
QREF = $(REF_ALTTEXT $(D $2), $2, mir, stat, descriptive, univariate, quantiles, $1)
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
MATHREF_ALT = $(GREF_ALTTEXT mir-algorithm, $(B $(TT $2)), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, ndslice, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T3=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))
+/

module mir.stat.descriptive.univariate.quantiles;

public import mir.stat.descriptive.univariate.quantiles.ordinary;
public import mir.stat.descriptive.univariate.quantiles.frequency;
public import mir.stat.descriptive.univariate.quantiles.weighted;
package(mir.stat) import mir.stat.descriptive.univariate.quantiles.common : isHyndmanFanQuantile, quantileType;

version (mir_stat_test)
{
    import mir.stat.descriptive.univariate.quantiles.common;
    import mir.stat.descriptive.weighting: WeightInterpretation;
    import mir.internal.utility: isFloatingPoint;
    import std.traits: isIntegral;
    import mir.stat.descriptive.univariate.means: midpoint;
    import mir.stat.descriptive.univariate.quantiles.paired;
    import std.typecons : tuple;
}

version(mir_stat_test)
unittest
{
    alias Q = QuantileAlgo;
    int[2] data = [1, 3], weights = [1, 1];

    static assert(__traits(compiles, quantile!(Q.type7)(data, 0.5)));
    static assert(__traits(compiles, quantile!(Q.harrellDavis)(data, 0.5)));

    static assert(__traits(compiles, quantileAssumeSorted!("type7")(data, 0.5)));
    static assert(__traits(compiles, quantileAssumeSorted!("trimmedHarrellDavis")(data, 0.5)));

    static assert(__traits(compiles, frequencyQuantile!(Q.type7)(data, weights, 0.5)));
    static assert(__traits(compiles, frequencyQuantile!(Q.harrellDavis)(data, weights, 0.5)));

    static assert(__traits(compiles, weightedQuantile!(Q.type1)(data, weights, 0.5)));
    static assert(is(typeof(weightedQuantile!(Q.type3)(data, weights, 0.5)) == int));
    static assert(!__traits(compiles, weightedQuantile!(Q.type3, RelativeQuantileMethod.akinshin)(data, weights, 0.5)));
}

version(mir_stat_test) @safe unittest
{
    import mir.ndslice : sliced, stride;
    int[6] storage = [1, 9, 2, 9, 2, 9];
    int[3] weights = [1, 1, 3];
    auto rows = assumeWeightedSorted(storage[].sliced.stride(2), weights[]);
    assert(frequencyQuantile!real(rows, 0.5) == 2);
    assert(weightedQuantile(rows).length == 5);
    weights[0] = 9;
    assert(weightedQuantile(rows, 0.5) == 1);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp, fabs;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const int[4] x = [0, -99, 10, 30], w = [1, 0, 2, 1];
    const int[3] clean = [0, 10, 30], equal = [7, 7, 7], scaled = [13, 26, 13];
    const double[6] levels = [0.75, nextDown(0.25), 0, 0.25, nextUp(0.25), 1];
    static foreach (i, algorithm; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
    {{
        enum atQuarter = [0., 5., 2.5, 7.5, 25./6, 4.375][i];
        double[6] results;
        real[weightedQuantileScratchLength!(algorithm, M.fractionalRank)(4, 3)] scratch;
        weightedQuantileAssumeSortedInto!(algorithm, M.fractionalRank)(x, w, levels, results, scratch);
        assert(fabs(results[3] - atQuarter) <= 1e-15);
        assert(results[1] <= results[3] && results[3] <= results[4]);
        assert(results[2] == 0 && results[5] == 30);
        foreach (j, p; levels)
        {
            assert(results[j] == rcWeightedQuantile!(algorithm, M.fractionalRank)(x, w, p));
            const rescaled = rcWeightedQuantile!(algorithm, M.fractionalRank)(clean, scaled, p);
            assert(fabs(results[j] - rescaled) <= 2 * double.epsilon * fabs(results[j]));
            assert((rcWeightedQuantile!(algorithm, M.fractionalRank)(clean, equal, p)) ==
                rcquantile!algorithm(clean, p));
        }
    }}
    const int[3] tied = [0, 0, 10], w1 = [1, 2, 1], w2 = [2, 1, 1];
    assert((rcWeightedQuantile!(A.type7, M.fractionalRank)(tied, w1, 0.625)) == 1.25);
    assert((rcWeightedQuantile!(A.type7, M.fractionalRank)(tied, w2, 0.625)) == 1.25);
    static assert(!__traits(compiles, rcWeightedQuantile!(A.harrellDavis, M.fractionalRank)(clean, scaled, 0.5)));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    alias A = QuantileAlgo;
    const double[5] values = [0, 0, 0, 1, 1e40];
    const int[5] counts = [1, 1, 2, 26, 1];
    double[31] expanded;
    expanded[0 .. 4] = 0;
    expanded[4 .. 30] = 1;
    expanded[30] = 1e40;

    // Beta(2, 30) has upper tail (1-x)^^30 * (1+30*x). The last
    // observation makes its tiny remaining probability visible.
    // For Beta(1, 31), clip (1-x)^^31 at 1/sqrt(31) and renormalize.
    static foreach (a; [A.harrellDavis, A.trimmedHarrellDavis])
    {{
        enum p = a == A.harrellDavis ? 1.0 / 16 : 1.0 / 32;
        enum expected = a == A.harrellDavis ?
            0.077756105164591730898 : 0.011669838490998329842;
        assert(fabs(quantileAssumeSorted!a(expanded, p) / expected - 1) < 2e-13);
        assert(fabs(rcFrequencyQuantile!a(values, counts, p) / expected - 1) < 2e-13);
    }}
}

version(mir_stat_test) unittest
{
    alias A = QuantileAlgo;
    const int[3] data = [1, 2, 3], weights = [1, 4, 2];
    static assert(__traits(compiles, frequencyQuantile!(A.harrellDavis)(data, weights, 0.5)));
    static assert(__traits(compiles, weightedQuantile!(A.harrellDavis)(data, weights, 0.5)));
    static foreach (a; [A.harrellDavisMidpoint, A.trimmedHarrellDavisMidpoint])
    {
        static assert(__traits(compiles, frequencyQuantile!a(data, weights, 0.5)));
        static assert(__traits(compiles, weightedQuantile!a(data, weights, 0.5)));
        static assert(!__traits(compiles, weightedQuantile!(a, RelativeQuantileMethod.fractionalRank)(data, weights, 0.5)));
    }
}

version(mir_stat_test) @system unittest
{
    import std.experimental.allocator.mallocator : Mallocator;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const double[3] x = [0, 10, 30];
    const real[3] weights = [1, 2, 1];
    auto rows = assumeWeightedSorted(x[], weights[]);
    assert((weightedQuantile!(float, A.type7, M.fractionalRank)(rows, 0.125)) == 3.75f);
    assert((makeWeightedQuantileSortFirst!(A.type7, M.fractionalRank)(
        Mallocator.instance, rows, 0.125)) == 3.75);
    assert((weightedQuantile!(A.type2, M.fractionalRank)(x, weights, 0.25)) ==
        weightedQuantile!(A.type2, M.akinshin)(x, weights, 0.25));
    // A tiny middle mass still occupies a rank. Exactly zero removes its row.
    const real[3] tiny = [1, real.epsilon / 8, 1], zero = [1, 0, 1];
    assert((weightedQuantile!(A.type4, M.fractionalRank)(x, tiny, 0.5)) == 5);
    assert((weightedQuantile!(A.type4, M.fractionalRank)(x, zero, 0.5)) == 0);
    static assert(!__traits(compiles, weightedQuantile!M(x, weights, 0.5)));
    static assert(!__traits(compiles, rcWeightedQuantileAssumeSorted!(const M)(rows, 0.5)));
    static assert(!__traits(compiles, makeWeightedQuantileSortFirst!M(Mallocator.instance, rows, 0.5)));
    static assert(!__traits(compiles, frequencyQuantile!(A.type7, M.fractionalRank)(x, weights, 0.5)));
    static assert(!__traits(compiles, weightedQuantile!(A.trimmedHarrellDavis, M.fractionalRank)(rows, 0.5)));
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    const int[3] x = [0, 10, 20], equal = [3, 3, 3];
    // The second ordinary half-rank is represented in the query precision.
    const knot = 2.5 / 3;
    foreach (p; [nextDown(knot), knot, nextUp(knot)])
        assert(rcWeightedQuantile!(A.type3)(x, equal, p) == rcquantile!(A.type3)(x, p));

    // A tiny middle mass straddles p=0.5. Its exact midpoint selects rank 2.
    const int[5] values = [0, 10, 20, 30, 40];
    const real tiny = 0x1p-200L;
    const real[5] weights = [1, 0x1p-80L, tiny, 0x1p-80L, 1];
    assert(rcWeightedQuantile!(A.type3)(values, weights, 0.5) == 10);
    assert(rcWeightedQuantile!(A.type3)(values, weights, nextUp(0.5)) == 30);
    // Equal observations are ordered by weight even when the input is permuted.
    const int[3] tied = [0, 10, 10], first = [1, 1, 2], second = [1, 2, 1];
    assert(rcWeightedQuantile!(A.type3)(tied, first, 0.4375) == 10);
    assert(rcWeightedQuantile!(A.type3)(tied, second, 0.4375) == 10);
}

version(mir_stat_test) @safe unittest
{
    import std.range : assumeSorted;
    import std.math : nextDown, nextUp, signbit;
    import std.traits : EnumMembers;
    const int[6] values = [1, 2, 2, 4, 5, 9];
    const int[6] weights = [1, 7, 3, 0, 2, 1];
    const int[6] orderedWeights = [1, 3, 7, 0, 2, 1];
    auto rows = assumeWeightedSorted(values[], orderedWeights[]);
    auto median = weightedQuantileSortFirst!float(rows, 0.5);
    static assert(is(typeof(median) == float));
    assert(median == 2);
    real boundary = 1.0L / 14;
    real[5] levels = [nextUp(boundary), boundary, nextDown(boundary), 1, 0];
    static foreach (meaning; EnumMembers!WeightInterpretation)
    static foreach (algo; EnumMembers!QuantileAlgo)
    static if (validWeightedQuantileOptions!(meaning, algo))
    {{
        static if (meaning == WeightInterpretation.frequency)
        {
            alias queryWeightedQuantileAssumeSorted = frequencyQuantileAssumeSorted;
            alias queryWeightedQuantileSortFirst = frequencyQuantileSortFirst;
        }
        else
        {
            alias queryWeightedQuantileAssumeSorted = weightedQuantileAssumeSorted;
            alias queryWeightedQuantileSortFirst = weightedQuantileSortFirst;
        }
        auto expected = queryWeightedQuantileAssumeSorted!(real, algo)(values, orderedWeights, levels);
        auto actual = queryWeightedQuantileSortFirst!(real, algo)(assumeSorted(values[]), weights, levels);
        foreach (i; 0 .. levels.length)
            assert(actual[i] is expected[i]);
    }}
    const double[3] signed = [1.0, -0.0, 2.0];
    assert(signbit(weightedQuantileSortFirst(signed, [1, 1, 1], 0.0)));
    const double[4] tied = [2.0, 0.0, -0.0, 1.0];
    const int[4] equalWeights = [1, 1, 1, 1];
    assert(weightedQuantileSortFirst(tied, equalWeights, 0.25) is
        weightedQuantile(tied, equalWeights, 0.25));
}

version(mir_stat_test)
@safe unittest
{
    import std.math : nextUp, nextDown;
    import std.range : assumeSorted;
    import std.traits : EnumMembers;
    const double[5] data = [1, 2, 2, 5, 99];
    static foreach (meaning; EnumMembers!WeightInterpretation)
    static foreach (algo; EnumMembers!QuantileAlgo)
    static if (validWeightedQuantileOptions!(meaning, algo))
    {{
        static if (meaning == WeightInterpretation.frequency)
        {
            alias queryWeightedQuantile = frequencyQuantile;
            alias queryWeightedQuantileAssumeSorted = frequencyQuantileAssumeSorted;
            alias queryWeightedQuantileAssumeSortedInto = frequencyQuantileAssumeSortedInto;
            alias queryWeightedQuantileScratchLength = frequencyQuantileScratchLength;
        }
        else
        {
            alias queryWeightedQuantile = weightedQuantile;
            alias queryWeightedQuantileAssumeSorted = weightedQuantileAssumeSorted;
            alias queryWeightedQuantileAssumeSortedInto = weightedQuantileAssumeSortedInto;
            alias queryWeightedQuantileScratchLength = weightedQuantileScratchLength;
        }
        const int[5] weights = [1, 3, 7, 2, 0];
        real boundary = 1.0L / 13;
        real[6] ps = [1, nextUp(boundary), boundary, nextDown(boundary), 0, 0.5L];
        auto expected = queryWeightedQuantile!(real, algo)(data, weights, ps);
        auto actual = queryWeightedQuantileAssumeSorted!(real, algo)(data, weights, ps);
        enum capacity = queryWeightedQuantileScratchLength!algo(data.length, 4);
        static if (meaning == WeightInterpretation.frequency)
            ulong[capacity] scratch;
        else
            real[capacity] scratch;
        real[6] output;
        queryWeightedQuantileAssumeSortedInto!algo(data, weights, ps, output, scratch[]);
        foreach (i, p; ps)
        {
            assert(output[i] is actual[i]);
            assert(actual[i] is expected[i]);
            assert(queryWeightedQuantileAssumeSorted!algo(data, weights, p)
                is queryWeightedQuantile!algo(data, weights, p));
        }
    }}
    // A SortedRange describes the values only. The same tie-weight
    // precondition applies when observations are wrapped.
    const double[5] weights = [1, 1e-19, 1, 2, 0];
    assert(weightedQuantileAssumeSorted!(QuantileAlgo.type8)(assumeSorted(data[]), weights)
        == weightedQuantile!(QuantileAlgo.type8)(data, weights));
}

// At weights [1,2,1], Kish size is 8/3 and cumulative boundaries are
// [0,1/4,3/4,1]. The expected values are direct forward-CDF differences.
version(mir_stat_test) @safe pure nothrow unittest
{
    import std.math : abs;
    alias A = QuantileAlgo;
    const double[3] levels = [0.25, 0.5, 0.75];
    const int[4] values = [0, 10, 30, 60];
    const double[3][4] reference = [
        [10.0/3, 20.0/3, 10], [5.0, 10, 20],
        [10.0/3, 10, 70.0/3], [35.0/8, 10, 85.0/4]];
    static foreach (i, algorithm; [A.type4, A.type5, A.type6, A.type9])
    {{
        foreach (tail; [0.0, 0x1p-70])
        foreach (scale; [1.0, 0x1p40])
        {
            // A tiny tail selects compensated arithmetic without changing
            // these interior estimates by as much as one double ulp.
            const double[4] weights = [scale, 2*scale, scale, tail*scale];
            const result = rcWeightedQuantile!algorithm(values, weights, levels);
            foreach (j; 0 .. levels.length)
                assert(abs(result[j] - reference[i][j]) <= 8 * double.epsilon * reference[i][j]);
            assert(rcWeightedQuantile!algorithm(values, weights, 0.0) == 0);
            assert(rcWeightedQuantile!algorithm(values, weights, 1.0) == (tail ? 60 : 30));
        }
        const int[4] equal = [1, 1, 1, 1];
        foreach (p; [0.125, 0.5, 0.75, 0.875])
            assert(abs(rcWeightedQuantile!algorithm(values, equal, p) -
                rcquantile!algorithm(values, p)) <= 16 * double.epsilon * 60);
    }}
}

// Unit mass on the positive rows must use the ordinary represented rank.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    const double[2] values = [-1e300, 0];
    const double[3] masked = [-1e300, double.nan, 0];
    const int[3] weights = [7, 0, 7];
    const knot = 2.0 / 3;
    static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
    {{
        foreach (p; [nextDown(knot), knot, nextUp(knot)])
            assert(rcWeightedQuantile!a(masked, weights, p) == rcquantile!a(values, p));
    }}
}

version(mir_stat_test)
@system pure nothrow unittest
{
    import std.meta: AliasSeq;
    alias W = WeightInterpretation;
    alias Q = QuantileAlgo;
    int[2] values = [0, 10], counts = [1, 3];
    static foreach (fun; AliasSeq!(weightedQuantile, rcWeightedQuantile, makeWeightedQuantile,
        weightedInterquartileRange, weightedInterquartileRangeAssumeSorted,
        rcWeightedInterquartileRange, makeWeightedInterquartileRange,
        weightedMedianAbsoluteDeviation, rcWeightedMedianAbsoluteDeviation, makeWeightedMedianAbsoluteDeviation))
    {{
        import std.experimental.allocator.mallocator: Mallocator;
        static if (__traits(isSame, fun, makeWeightedQuantile) ||
            __traits(isSame, fun, makeWeightedInterquartileRange) ||
            __traits(isSame, fun, makeWeightedMedianAbsoluteDeviation))
            alias inputs = AliasSeq!(Mallocator.instance, values, counts);
        else
            alias inputs = AliasSeq!(values, counts);
        static if (__traits(isSame, fun, weightedQuantile) ||
            __traits(isSame, fun, rcWeightedQuantile) || __traits(isSame, fun, makeWeightedQuantile))
            alias arguments = AliasSeq!(inputs, 0.25);
        else
            alias arguments = inputs;
        static assert(__traits(compiles, fun(arguments)));
        static assert(__traits(compiles, fun!(double, Q.type7)(arguments)));
        static foreach (w; [W.relative, W.frequency])
        {
            static assert(!__traits(compiles, fun!w(arguments)));
            static assert(!__traits(compiles, fun!(w, Q.type7)(arguments)));
            static assert(!__traits(compiles, fun!(double, Q.type7, w)(arguments)));
        }
    }}
    double[1] levels = [0.5], output;
    real[2] scratch;
    static foreach (meaning; [W.relative, W.frequency])
    {
        static assert(!__traits(compiles, weightedQuantileSortFirst!meaning(values, counts, 0.5)));
        static assert(!__traits(compiles, weightedQuantileAssumeSorted!meaning(values, counts, 0.5)));
        static assert(!__traits(compiles, weightedQuantileScratchLength!meaning(values.length)));
        static assert(!__traits(compiles, weightedQuantileAssumeSortedInto!meaning(values, counts, levels, output, scratch[])));
        static assert(!__traits(compiles, weightedQuantileSortFirstInto!meaning(values, counts, levels, output, scratch[])));
        static assert(!__traits(compiles, weightedQuantileTable!meaning(values, counts)));
        static assert(!__traits(compiles, weightedQuantileTableSortFirst!meaning(values, counts)));
    }
    static assert(is(typeof(rcWeightedQuantile(values, counts, 0.25)) == int));
    static assert(is(typeof(rcFrequencyQuantile(values, counts, 0.25)) == double));
    assert(rcFrequencyQuantile(values, counts, 0.25) == 7.5);
    assert(rcFrequencyInterquartileRange(values, counts) == 2.5);
    assert(rcFrequencyMedianAbsoluteDeviation(values, counts) == 0);
    static assert(!__traits(compiles, rcWeightedQuantile!(W.frequency, W.relative)(values, counts, 0.5)));
    static assert(!__traits(compiles, rcWeightedQuantile!(Q.type7, Q.type8)(values, counts, 0.5)));
    static assert(!__traits(compiles, rcFrequencyQuantile!int(values, counts, 0.5)));
    static assert(!__traits(hasMember, Q, "frequencyType7"));
    static assert(!__traits(hasMember, Q, "frequencyType8"));
}

// Boundaries, ties, ignored values, and original integral precision.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    const double[5] values = [double.nan, 30, 10, 10, 0];
    const double[5] weights = [0, 1, 1, 2, 1];
    const double[5] scaled = [0, 8, 8, 16, 8];
    const double[5] levels = [1, 0.5, 0, 0.25, 0.75];
    auto result = rcWeightedQuantile(values, weights, levels);
    assert(result == [30.0, 10, 0, 10, 10]);
    assert(result == rcWeightedQuantile(values, scaled, levels));
    const double[3] mergedValues = [0, 10, 30];
    const double[3] mergedWeights = [1, 3, 1];
    assert(result == rcWeightedQuantile(mergedValues, mergedWeights, levels));

    const int[4] data = [30, 10, 20, 0];
    const int[4] equal = [1, 1, 1, 1];
    assert(rcWeightedQuantile(data, equal) == rcquantile!(QuantileAlgo.type1)(data));
    assert(rcWeightedQuantile(data, equal, 0.5) == 10);
    assert(rcWeightedQuantile(data, equal, 0.5 + double.epsilon) == 20);
    const ulong[2] large = [ulong.max - 1, ulong.max];
    const int[2] pair = [1, 1];
    assert(rcWeightedQuantile(large, pair, 0.5) == ulong.max - 1);
    assert(rcWeightedQuantile(large, pair, 1.0) == ulong.max);

    const real[2] huge = [real.max, real.max];
    const real[2] tiny = [real.min_normal, real.min_normal];
    assert(rcWeightedQuantile(large, huge, 0.5) == ulong.max - 1);
    assert(rcWeightedQuantile(large, tiny, 0.5) == ulong.max - 1);
    const int[2] single = [0, 1];
    assert(rcWeightedQuantile(large, single) ==
        [ulong.max, ulong.max, ulong.max, ulong.max, ulong.max]);
}

// All allocation factories use the same smoothing kernel and release scratch.
version(mir_stat_test)
@system pure nothrow
unittest
{
    static foreach (quantileOptions; [
        tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
        tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
        tuple(WeightInterpretation.relative, QuantileAlgo.type7),
        tuple(WeightInterpretation.relative, QuantileAlgo.type8),
        tuple(WeightInterpretation.relative, QuantileAlgo.type2),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
    {{
        enum interpretation = quantileOptions[0];
        static if (interpretation == WeightInterpretation.frequency)
        {
            alias selectedWeightedQuantile = frequencyQuantile;
            alias selectedRcWeightedQuantile = rcFrequencyQuantile;
            alias selectedMakeWeightedQuantile = makeFrequencyQuantile;
        }
        else
        {
            alias selectedWeightedQuantile = weightedQuantile;
            alias selectedRcWeightedQuantile = rcWeightedQuantile;
            alias selectedMakeWeightedQuantile = makeWeightedQuantile;
        }
        enum algorithm = quantileOptions[1];
        import mir.math.common: approxEqual;
        import std.experimental.allocator: dispose;
        import mir.ndslice.slice: sliced;
        import mir.ndslice.dynamic: transposed;
        const int[6] data = [30, -1, 0, -1, 10, -1];
        const int[6] weights = [1, -1, 1, -1, 2, -1];
        const double[3] levels = [0, 0.5, 1];
        auto values = data[].sliced(3, 2).transposed[0];
        auto masses = weights[].sliced(3, 2).transposed[0];
        auto gc = selectedWeightedQuantile!algorithm(values, masses, levels);
        auto rc = selectedRcWeightedQuantile!algorithm(values, masses, levels);
        QuantileTestAllocator!() allocator;
        auto custom = selectedMakeWeightedQuantile!(double, algorithm)(allocator, values, masses, levels);
        assert(allocator.allocations == 2 && allocator.releases == 1);
        foreach (i; 0 .. levels.length)
            assert(gc[i].approxEqual(rc[i]) && gc[i].approxEqual(custom[i]));
        allocator.dispose(custom.field);
        assert(allocator.releases == 2);
        auto scalar = selectedMakeWeightedQuantile!algorithm(allocator, values, masses, 0.5);
        assert(scalar.approxEqual(algorithm == QuantileAlgo.harrellDavis ?
            11.680673694094532 : algorithm == QuantileAlgo.trimmedHarrellDavis ?
            10.753130990579251 : 10.0));
        assert(allocator.allocations == 3 && allocator.releases == 3);
    }}
}

// Equal-weight agreement across sample sizes and a probability grid, including
// clamping at the boundaries and exact order-statistic positions.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        enum ordinary = algorithm == QuantileAlgo.type7 ? QuantileAlgo.type7 : QuantileAlgo.type8;
        double[12] values, weights;
        foreach (i; 0 .. values.length) { values[i] = cast(double) i*i - 7; weights[i] = 1; }
        foreach (n; 1 .. values.length + 1)
            foreach (k; 0 .. 41)
            {
                const p = k / 40.0;
                const actual = rcWeightedQuantile!algorithm(values[0 .. n], weights[0 .. n], p);
                const expected = n == 1 ? values[0] :
                    rcquantile!(double, ordinary)(values[0 .. n], p);
                assert(actual.approxEqual(expected, 1e-12, 1e-12));
            }
    }}
}

// Boundary behavior, ties, zeros, rescaling, and agreement with ordinary type 2.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    import std.math: nextafter;
    alias q = rcWeightedQuantile!(QuantileAlgo.type2);
    const int[4] values = [0, 0, 10, 20], weights = [1, 1, 1, 1];
    assert(q(values, weights, nextafter(0.5, 0.0)) == 5);
    assert(q(values, weights, 0.5) == 5);
    assert(q(values, weights, nextafter(0.5, 1.0)) == 10);
    const int[3] combinedValues = [0, 10, 20], combinedWeights = [2, 1, 1];
    const int[3] scaled = [8, 4, 4];
    const int[5] zeroWeights = [1, 0, 1, 1, 1];
    const double[5] zeroValues = [0, double.nan, 0, 10, 20];
    foreach (i; 0 .. 17)
    {
        const p = i / 16.0;
        const result = q(values, weights, p);
        assert(result == q(combinedValues, combinedWeights, p));
        assert(result == q(combinedValues, scaled, p));
        assert(result == q(zeroValues, zeroWeights, p));
        assert(result.approxEqual(rcquantile!(double, QuantileAlgo.type2)(values, p)));
    }
    const int[2] equal = [1, 1];
    const real[2] negative = [-real.max, -real.max / 2];
    assert((q(negative, equal, 0.5) / real.max).approxEqual(-0.75L));
    // Neighboring same-sign values at the bottom of the representable range.
    const real tiny = nextafter(0.0L, 1.0L);
    const real[2] subnormal = [tiny, 3 * tiny];
    assert(q(subnormal, equal, 0.5) == 2 * tiny);
    const real[2] mixedSigns = [-tiny, 2 * tiny];
    assert(q(mixedSigns, equal, 0.5L) == 0);
    assert(rcquantile(mixedSigns, 0.5L) == 0);
    static foreach (algorithm; [QuantileAlgo.type7, QuantileAlgo.type8])
    {{
        assert(rcFrequencyQuantile!algorithm(mixedSigns, equal, 0.5L) == 0);
    }}
}

// Generic callers can infer the resolved method from the table type.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    static M methodOf(I, A algorithm, M method, bool custom)(
        ref const ContinuousWeightedQuantileTable!(I, algorithm, method, custom) table)
    {
        return method;
    }

    const int[3] x = [0, 64, 128], w = [1, 2, 1];
    auto windows = rcWeightedQuantileTableSortFirst!(A.type7)(x, w);
    auto ranks = rcWeightedQuantileTableSortFirst!(A.type7, M.fractionalRank)(x, w);
    static foreach (m; [M.automatic, M.akinshin])
        static assert(is(typeof(windows) == typeof(rcWeightedQuantileTableSortFirst!(A.type7, m)(x, w))));
    assert(methodOf(windows) == M.akinshin);
    assert(methodOf(ranks) == M.fractionalRank);
}

// Unit counts and equal relative weights reproduce the ordinary type 2 boundary.
version(mir_stat_test) @safe unittest
{
    import std.math: nextDown, nextUp;
    enum a = QuantileAlgo.type2;
    const long[2] values = [long.min, long.max];
    const int[2] weights = [1, 1];
    const double[4] levels = [0.25, nextDown(0.5), 0.5, nextUp(0.5)];
    const double[4] expected = [cast(double)long.min, -0.5, -0.5, cast(double)long.max];

    auto ordinary = quantileTable(values);
    auto frequency = frequencyQuantileTableSortFirst(values, weights);
    auto relative = weightedQuantileTableSortFirst(values, weights);
    auto frequencyPartitions = frequencyQuantileTableByPartition(values, weights);
    auto relativePartitions = tryWeightedQuantileTableByPartition(values, weights);
    assert(!relativePartitions.isNull);
    auto ordinaryBatch = quantile!a(values, levels);
    auto frequencyBatch = frequencyQuantile!a(values, weights, levels);
    auto relativeBatch = weightedQuantile!a(values, weights, levels);
    foreach (i, p; levels)
    {
        assert(ordinaryBatch[i] == expected[i] && ordinary.quantile!a(p) == expected[i]);
        assert(frequencyBatch[i] == expected[i] && frequency.quantile!a(p) == expected[i]);
        assert(relativeBatch[i] == expected[i] && relative.quantile!a(p) == expected[i]);
        assert(frequencyPartitions.quantile!a(p) == expected[i]);
        assert(relativePartitions.get.quantile!a(p) == expected[i]);
    }

    // The exact average ends halfway between two doubles and rounds to even.
    const double[2] rounded = [1.0, 1e16];
    assert(quantile!a(rounded, 0.5) == 5e15);
    assert(frequencyQuantile!a(rounded, weights, 0.5) == 5e15);
    assert(weightedQuantile!a(rounded, weights, 0.5) == 5e15);
}

version(mir_stat_test) @system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    import std.experimental.allocator : dispose;
    const int[3] values = [1, 2, 5], weights = [2, 1, 1];
    auto rows = assumeWeightedSorted(values[], weights[]);
    QuantileTestAllocator!() allocator;
    assert(makeWeightedQuantile!double(allocator, rows, 0.5) == 1);
    assert(allocator.allocations == 1 && allocator.releases == 1);
    auto result = makeFrequencyQuantile!(QuantileAlgo.type7)(
        allocator, rows, 1.0, 0.5);
    assert(result == [5.0, 1.5]);
    assert(allocator.allocations == 3 && allocator.releases == 2);
    allocator.dispose(result.field);
    assert(allocator.releases == 3);

    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(makeWeightedQuantile(failing, rows));
    assert(failing.allocations == 2 && failing.releases == 1);

    const int[2] tiedValues = [2, 2], descendingWeights = [2, 1];
    auto unorderedTie = assumeWeightedSorted(tiedValues[], descendingWeights[]);
    assertThrown!AssertError(makeWeightedQuantile(allocator, unorderedTie, 0.5));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    alias A = QuantileAlgo;
    double[8] values = [10, 99, double.nan, 99, 0, 99, 10, 99];
    double[8] counts = [2, 99, 0, 99, 1, 99, 1, 99];
    const int[4] expanded = [0, 10, 10, 10];
    auto owner = rcFrequencyQuantileTable(
        values[].sliced.stride(2), counts[].sliced.stride(2));
    const table = owner;
    owner = typeof(owner).init;
    assert(table.length == 3);
    static foreach (algorithm; [A.type7, A.type8])
    {{
        enum ordinary = algorithm == A.type7 ? QuantileAlgo.type7 : QuantileAlgo.type8;
        foreach (p; [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        {
            const actual = table.quantile!algorithm(p);
            assert(actual.approxEqual(rcquantile!ordinary(expanded, p)));
            assert(actual == rcFrequencyQuantile!algorithm(
                values[].sliced.stride(2), counts[].sliced.stride(2), p));
        }
        assert(table.interquartileRange!algorithm == rcFrequencyInterquartileRange!algorithm(
            values[].sliced.stride(2), counts[].sliced.stride(2)));
    }}
    assert(table.quantile(0.25) == table.quantile!(A.type7)(0.25));
    assert(table.interquartileRange == table.interquartileRange!(A.type7));
    assert(table.median == 10);
    values[] = 42;
    counts[] = 0;
    assert(table.quantile(0.0) == 0 && table.quantile(1.0) == 10);
    assert(table.quantile!(A.harrellDavis)(0.5).approxEqual(rcquantile!(A.harrellDavis)(expanded, 0.5)));
    static foreach (a; [A.harrellDavis, A.trimmedHarrellDavis])
        assert(table.interquartileRange!a.approxEqual(interquartileRangeAssumeSorted!a(expanded)));
    static assert(!__traits(compiles, table.interquartileRange!(int, A.harrellDavis)()));
    static assert(!__traits(compiles, table.quantile!int(0.5)));
    static assert(!__traits(compiles, table.interquartileRange!int));
    static assert(!__traits(compiles, table.quantile(1)));
    static assert(!__traits(compiles, rcWeightedQuantileTable!(A.type7)(values, counts)));

    const long[2] close = [long.max - 2, long.max - 1];
    const ulong[2] huge = [weightedQuantileMaxFrequency / 2, weightedQuantileMaxFrequency / 2];
    const large = rcFrequencyQuantileTable(close, huge);
    assert(large.length == 2);
    static foreach (algorithm; [A.type7, A.type8])
        foreach (p; [0.0L, 0.25L, 0.5L, 0.75L, 1.0L])
            assert(large.quantile!(real, algorithm)(p) == rcFrequencyQuantile!(real, algorithm)(close, huge, p));

    // Both absolute quartiles round to the same double at this offset.
    // The centered spread rounds to one for these large, equal counts.
    static foreach (a; [A.harrellDavis, A.trimmedHarrellDavis])
    {
        assert(large.interquartileRange!a() == 1);
        assert(large.interquartileRange!(real, a)() == rcFrequencyInterquartileRange!(real, a)(close, huge));
    }

    const int[2] endpoints = [0, 10], equal = [1, 1];
    const pair = rcFrequencyQuantileTable(endpoints, equal);
    assert(pair.median == 5);
    assert(pair.quantile!(A.type8)(0.5) == 5);
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs, isNaN, sqrt;
    import std.range : assumeSorted;
    alias A = QuantileAlgo;
    const int[3] values = [9, 0, 0], ordered = [0, 0, 9], unitWeights = [1, 1, 1];
    const double[4] levels = [0.5, 1, 0, 0.5];
    // At the median the beta(2,2) CDF is 3xÂ² - 2xÂ³.
    double cdf(double x) { return x * x * (3 - 2 * x); }
    const right = (1 + 1 / sqrt(3.0)) / 2;
    static foreach (algorithm; [A.harrellDavis, A.trimmedHarrellDavis])
    {{
        const expected = algorithm == A.harrellDavis ? 7.0 / 3 :
            9 * (cdf(right) - cdf(2.0 / 3)) / (cdf(right) - cdf(1 - right));
        auto result = quantile!algorithm(values, levels);
        assert(fabs(result[0] - expected) < 2e-14);
        assert(result[1] == 9 && result[2] == 0 && result[3] == result[0]);
        assert(rcquantile!algorithm(assumeSorted(ordered[]), 0.5) == result[0]);
        assert(weightedQuantile!algorithm(values, unitWeights, 0.5) == result[0]);
        double[4] output;
        int[3] workspace;
        quantileCopyInto!algorithm(values, levels, output, workspace);
        assert(output[] == result);
        quantileInto!algorithm(workspace, levels, output, null);
        assert(output[] == result);
        assert(quantile!algorithm(values[0 .. 1], 0.25) == 9);
        const double inf = double.infinity;
        assert(quantile!algorithm([0.0, inf], 0.5) == inf);
        assert(isNaN(quantile!algorithm([-inf, inf], 0.5)));
    }}
    assert(quantile!(A.trimmedHarrellDavis)([-double.infinity, 0, 1], 0.5) == -double.infinity);
    assert(quantile!(A.trimmedHarrellDavis)([-double.infinity, 1, 1, 1, double.infinity], 0.5) == 1);
}

version(mir_stat_test)
@safe unittest
{
    alias trimmed = QuantileAlgo.trimmedHarrellDavis;
    // At n=9 the median window contains exactly the middle three rows.
    double[9] values = [0, 0, 0, 1, 1, 1, double.max, double.max, double.max];
    int[9] weights = 1;
    assert(quantileAssumeSorted!trimmed(values, 0.5) == 1);
    assert(weightedQuantile!trimmed(values, weights, 0.5) == 1);
    values[0 .. 3] = -double.infinity;
    values[6 .. 9] = double.infinity;
    assert(quantileAssumeSorted!trimmed(values, 0.5) == 1);
    values[5] = double.infinity;
    assert(quantileAssumeSorted!trimmed(values, 0.5) == double.infinity);

    // With n=81 the one-sided windows retain exactly nine rows.
    double[81] tailValues = 1;
    tailValues[0 .. 72] = -double.infinity;
    assert(quantileAssumeSorted!trimmed(tailValues, 0.995) == 1);
    tailValues[] = 1;
    tailValues[9 .. $] = double.infinity;
    assert(quantileAssumeSorted!trimmed(tailValues, 0.005) == 1);
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs, nextDown, nextUp;
    alias trimmed = QuantileAlgo.trimmedHarrellDavis;
    const levels = [nextDown(0.5), 0.5, nextUp(0.5)];
    const int[9] weights = 1;
    const int[3] counts = 3;
    // Independently integrate x^(10p-1) (1-x)^(9-10p) over the
    // retained part of the outer third and divide by its window integral.
    foreach (lowerTail; [false, true])
    {
        double[9] values = 0;
        if (lowerTail) values[0 .. 3] = -double.max;
        else values[6 .. 9] = double.max;
        const compact = [values[0], 0.0, values[8]];
        auto ordinary = quantileAssumeSorted!trimmed(values, levels);
        auto relative = weightedQuantile!trimmed(values, weights, levels);
        auto frequency = frequencyQuantile!trimmed(compact, counts, levels);
        foreach (result; [ordinary, relative, frequency])
        {
            assert(result[1] == 0 && result[lowerTail ? 2 : 0] == 0);
            const expected = lowerTail ? -1.387068777244395e-16 : 2.7741375544887903e-16;
            assert(fabs(result[lowerTail ? 0 : 2] / double.max / expected - 1) < 1e-13);
        }
    }
    // With [1, 2, 2] the symmetric window starts at (5 - sqrt(9))/2
    // in weight units, exactly at the end of the first observation.
    // Reference coefficients integrate the beta density at 85-digit precision.
    foreach (reflected; [false, true])
    {
        const values = reflected ? [0., 0., 1.] : [-1., 0., 0.];
        const masses = reflected ? [2, 2, 1] : [1, 2, 2];
        const result = weightedQuantile!trimmed(values, masses, levels);
        assert(result[1] == 0 && result[reflected ? 0 : 2] == 0);
        const expected = reflected ? 2.1921334044883896e-16 : -1.0960667022441947e-16;
        assert(fabs(result[reflected ? 2 : 0] / expected - 1) < 1e-13);

        // These weights have the same effective size (100/36 = 25/9)
        // and the same outer mass fraction (2/10 = 1/5). Dividing each
        // weight by five would move the boundary before accumulation.
        const extremes = reflected ? [0., 0., double.max, double.max]
                                   : [-double.max, -double.max, 0., 0.];
        const otherMasses = reflected ? [5, 3, 1, 1] : [1, 1, 3, 5];
        const other = weightedQuantile!trimmed(extremes, otherMasses, levels);
        assert(other[1] == 0 && other[reflected ? 0 : 2] == 0);
        assert(fabs(other[reflected ? 2 : 0] / double.max / expected - 1) < 1e-13);

        // Three rows represent an expanded sample of 90000001 squared.
        enum ulong root = 90_000_001, side = (root * root - root) / 2;
        const large = frequencyQuantile!trimmed(values, [side, root, side], levels);
        assert(large[1] == 0 && large[reflected ? 0 : 2] == 0);
        const largeExpected = reflected ? 7.0830833217351315e-9 : -3.5415416431740107e-9;
        // A rounded beta coordinate has error of order epsilon in a window
        // only 1/root wide; allow for that scale on binary64 real targets.
        assert(fabs(large[reflected ? 2 : 0] / largeExpected - 1) <
            4 * root * real.epsilon + 1e-11);
    }
    const double inf = double.infinity;
    const double[9] extremes = [-inf, -inf, -inf, 1, 1, 1, inf, inf, inf];
    assert(quantileAssumeSorted!trimmed(extremes, levels) == [-inf, 1, inf]);
}

// Fixed-size summary results need only the sorted workspace, including when
// relative weights require the compensated type 7/type 8 path.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    double[4] values = [0, 2, 6, 10];
    double[2] probabilities = [0.25, 0.75];
    double[4][2] cases = [[1.0, 2, 1, 2], [1e-30, 2, 1, 2]];
    foreach (weights; cases)
        static foreach (quantileOptions; [
            tuple(WeightInterpretation.relative, QuantileAlgo.type1),
            tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.type7),
            tuple(WeightInterpretation.relative, QuantileAlgo.type8),
            tuple(WeightInterpretation.relative, QuantileAlgo.type2),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
        {{
            enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
            {
                alias selectedRcWeightedQuantile = rcFrequencyQuantile;
                alias selectedRcWeightedInterquartileRange = rcFrequencyInterquartileRange;
                alias selectedMakeWeightedInterquartileRange = makeFrequencyInterquartileRange;
            }
            else
            {
                alias selectedRcWeightedQuantile = rcWeightedQuantile;
                alias selectedRcWeightedInterquartileRange = rcWeightedInterquartileRange;
                alias selectedMakeWeightedInterquartileRange = makeWeightedInterquartileRange;
            }
            enum algorithm = quantileOptions[1];
            static if (interpretation == WeightInterpretation.frequency)
                const supported = weights[0] == 1;
            else
                enum supported = true;
            if (supported)
            {
                QuantileTestAllocator!() allocator;
                auto pair = allocatedWeightedQuantile!(real, interpretation, algorithm,
                    QuantileAllocation.custom, 2)(allocator, weights, values, probabilities);
                static assert(is(typeof(pair) == real[2]));
                assert(allocator.allocations == 1 && allocator.releases == 1);
                auto expected = selectedRcWeightedQuantile!(real, algorithm)(values, weights, probabilities);
                assert(pair[0] == expected[0] && pair[1] == expected[1]);
                const rcSpread = selectedRcWeightedInterquartileRange!(real, algorithm)(values, weights);
                static if (interpretation == WeightInterpretation.relative &&
                    (isWeightedUniformQuantile!algorithm || algorithm == QuantileAlgo.trimmedHarrellDavis))
                {
                    import std.math : abs;
                    // Separately rounding two absolute quartiles can change the final bit.
                    assert(abs(rcSpread - (pair[1] - pair[0])) <= 2 * real.epsilon * pair[1]);
                }
                else assert(rcSpread == pair[1] - pair[0]);
                auto rows = assumeWeightedSorted(values[], weights[]);
                auto spread = selectedMakeWeightedInterquartileRange!(real, algorithm)(allocator, rows);
                assert(spread == rcSpread);
                assert(allocator.allocations == 2 && allocator.releases == 2);
            }
        }}
}

// Integral interpolation uses the result precision, including with float probabilities.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    int[2] values = [16_777_216, 16_777_218];
    assert(rcquantile(values, 0.5f) == 16_777_217);
    float[1] probabilities = [0.5f];
    double[1] output;
    quantileInto(values, probabilities, output);
    assert(output[0] == 16_777_217);
    long[2] extremes = [long.min, long.max];
    uint[2] weights = [1, 1];
    assert(rcquantile(extremes, 0.5) == -0.5);
    static foreach (quantileOptions; [
        tuple(WeightInterpretation.relative, QuantileAlgo.type2),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
    {{
        enum interpretation = quantileOptions[0];
        static if (interpretation == WeightInterpretation.frequency)
            alias selectedRcWeightedQuantile = rcFrequencyQuantile;
        else
            alias selectedRcWeightedQuantile = rcWeightedQuantile;
        enum algorithm = quantileOptions[1];
        assert(selectedRcWeightedQuantile!algorithm(extremes, weights, 0.5) == -0.5);
    }}
    ulong[2] nearby = [ulong.max - 2, ulong.max];
    assert(rcquantile!(QuantileAlgo.type1)(nearby, 1.0) == ulong.max);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;

    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real, int, long, ulong))
    {{
        T[5] values = [9, 1, 5, 3, 7];
        int[5] equal = [1, 1, 1, 1, 1];
        foreach (n; 1 .. values.length + 1)
            assert(rcWeightedMedian(values[0 .. n], equal[0 .. n]) == rcMedian(values[0 .. n]));
        int[5] counts = [1, 2, 1, 3, 1];
        T[8] expanded = [9, 1, 1, 5, 3, 3, 3, 7];
        assert(rcWeightedMedian(values, counts) == rcMedian(expanded[]));
        assert(values == [9, 1, 5, 3, 7]);
        assert(counts == [1, 2, 1, 3, 1]);
    }}
    const int[6] values = [0, -1, 1, -1, -1, 1];
    const int[6] counts = [1, 2, 3, 1, 2, 3];
    assert(rcWeightedMedian(values, counts) == 0.5);
    assert(rcWeightedMedian!float(values, counts) == 0.5f);
    static assert(is(typeof(rcWeightedMedian(values, counts)) == double));
    static assert(is(typeof(rcWeightedMedian!float(values, counts)) == float));
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[2] x = [0, 10];
        static assert(is(typeof(rcWeightedMedian(x, x)) == T));
        assert(rcWeightedMedian(x, [1, 1]) == 5);
    }}
    const double[4] storage = [0, double.nan, 10, double.nan];
    const int[4] masses = [1, 0, 1, 0];
    assert(rcWeightedMedian(storage, masses) == 5);
    assert(rcWeightedMedian(storage[].sliced.stride(2), masses[].sliced.stride(2)) == 5);
    assert(rcWeightedMedian([double.max, double.max], [1, 1]) == double.max);
    assert(rcWeightedMedian([-double.max, double.max], [1, 1]) == 0);
}

// A trimmed-out observation must not determine the precision of the retained
// cluster. Reflecting the data also exercises signed distances from the center.
version(mir_stat_test) @safe unittest
{
    import std.math : abs;
    alias a = QuantileAlgo.trimmedHarrellDavis;
    int[36] counts = 1;
    foreach (reflect; [false, true])
    {
        long[36] data;
        double[36] reference;
        foreach (i; 0 .. data.length)
        {
            const index = reflect ? data.length - 1 - i : i;
            const x = i ? long.max - 35 + cast(long)i : long.min;
            data[index] = reflect ? ~x : x;
            // In translated coordinates all contributing differences are
            // exact; only the remote, excluded row rounds on conversion.
            const y = i ? cast(double)i - 35 : -0x1p64;
            reference[index] = reflect ? -y : y;
        }
        const q = quantileAssumeSorted!a(reference, [0.25, 0.5, 0.75]);
        const spread = q[2] - q[0];
        double[36] deviations;
        foreach (i, x; reference) deviations[i] = abs(x - q[1]);
        const mad = quantile!a(deviations[], 0.5);
        assert(abs(interquartileRangeAssumeSorted!a(data) - spread) < 1e-12);
        assert(abs(interquartileRangeAssumeSorted!a(data, 0.75, 0.25) + spread) < 1e-12);
        assert(abs(frequencyInterquartileRange!a(data, counts) - spread) < 1e-12);
        const table = rcFrequencyQuantileTableSortFirst(data, counts);
        assert(abs(table.interquartileRange!a() - spread) < 1e-12);
        assert(abs(weightedInterquartileRange!a(data, counts) - spread) < 1e-12);
        assert(abs(weightedMedianAbsoluteDeviation!a(data, counts) - mad) < 1e-12);
        assert(abs(frequencyMedianAbsoluteDeviation!a(data, counts) - mad) < 1e-12);
    }
}

// The pair overloads preserve weighting conventions, allocator ownership, and tie ordering.
version(mir_stat_test) @system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    import std.range : assumeSorted;
    import mir.ndslice : sliced, stride;
    alias A = QuantileAlgo;
    const int[8] storage = [0, 99, 0, 99, 4, 99, 8, 99];
    const int[4] weights = [1, 2, 1, 2];
    auto values = storage[].sliced.stride(2);
    auto rows = assumeWeightedSorted(values, weights[]);
    QuantileTestAllocator!() allocator;
    assert(weightedMedian(rows) == 2);
    assert(rcWeightedMedian!real(rows) == 2);
    assert(makeWeightedMedian(allocator, rows) == 2);
    assert(makeWeightedMedian!real(allocator, rows) == 2);
    assert(allocator.allocations == 2 && allocator.releases == 2);
    assert(weightedMedianAssumeSorted!double(assumeSorted(values), weights) == 2);
    const spread = frequencyInterquartileRange(values, weights);
    assert(frequencyInterquartileRangeAssumeSorted!(A.type7)(assumeSorted(values), weights) == spread);
    assert(frequencyInterquartileRangeAssumeSorted(rows) == spread);
    assert(frequencyInterquartileRangeAssumeSorted!(float, A.type7)(rows) ==
        frequencyInterquartileRange!(float, A.type7)(rows));
    static assert(is(typeof(weightedInterquartileRangeAssumeSorted!float(rows)) == float));
    static assert(__traits(compiles, frequencyInterquartileRangeAssumeSorted!(A.harrellDavis)(rows)));
    assert(rcFrequencyInterquartileRange(rows) == spread);
    assert(makeFrequencyInterquartileRange(allocator, rows) == spread);
    static assert(__traits(compiles, frequencyInterquartileRangeAssumeSorted!(A.harrellDavis)(values, weights)));

    const int[4] unorderedWeights = [2, 1, 1, 2];
    auto invalid = assumeWeightedSorted(values, unorderedWeights[]);
    assert(allocator.allocations == 3 && allocator.releases == 3);
    assertThrown!AssertError(weightedMedian(invalid));
    assertThrown!AssertError(weightedInterquartileRange(invalid));
    assertThrown!AssertError(makeWeightedMedian(allocator, invalid));
    assertThrown!AssertError(makeFrequencyInterquartileRange(allocator, invalid));
    assert(allocator.allocations == 3 && allocator.releases == 3);
}

// Custom summary factories preserve their ordinary/weighted contracts while
// directing all scratch through the supplied allocator.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: stride;
    import mir.math.common: approxEqual;
    const double[6] original = [5, 0, 4, 1, 3, 2];
    int[6] weights = [1, 1, 2, 1, 2, 1];
    QuantileTestAllocator!() allocator;
    assert(makeMedian(allocator, original) == 2.5);
    assert(makeWeightedMedian(allocator, original, weights) == rcWeightedMedian(original, weights));
    assert(makeInterquartileRange(allocator, original) == 2.5);
    assert(makeWeightedInterquartileRange(allocator, original, weights) == rcWeightedInterquartileRange(original, weights));
    assert(allocator.allocations == 4 && allocator.releases == 4);
    assert(original == [5, 0, 4, 1, 3, 2] && weights == [1, 1, 2, 1, 2, 1]);

    double[2] pair = [0, 10];
    assert(makeMedian(allocator, pair) == 5);
    assert(makeMedian(allocator, pair[0 .. 1]) == 0);
    assert(allocator.allocations == 4 && allocator.releases == 4);
    // A mutation-permitted scalar calculation does not require an allocator API.
    struct UnusedAllocator {}
    UnusedAllocator unused;
    double[6] mutableData = original;
    assert(makeMedian!true(unused, mutableData) == 2.5);
    assert(makeInterquartileRange!(QuantileAlgo.type7, true)(unused, mutableData) == 2.5);
    static assert(!__traits(compiles, makeMedian!true(unused, original)));
    static assert(!__traits(compiles, makeInterquartileRange!(QuantileAlgo.type7, true)(unused, original)));

    auto matrix = original[].sliced(2, 3).transposed;
    assert(makeMedian!float(allocator, matrix) == 2.5f);
    assert(makeInterquartileRange!float(allocator, matrix) == 2.5f);
    static assert(is(typeof(makeMedian!float(allocator, matrix)) == float));
    static assert(is(typeof(makeWeightedMedian!float(allocator, original, weights)) == float));
    double[8] strided = [0, 99, 2, 99, 6, 99, 10, 99];
    int[8] masses = [1, 99, 2, 99, 1, 99, 2, 99];
    assert(makeMedian(allocator, strided[].sliced.stride(2)) == 4);
    assert(makeInterquartileRange(allocator, strided[].sliced.stride(2)) == 5.5);
    assert(makeWeightedMedian(allocator, strided[].sliced.stride(2), masses[].sliced.stride(2)) == 4);
    assert(makeWeightedInterquartileRange(allocator, strided[].sliced.stride(2), masses[].sliced.stride(2)) == 8);

    long[4] high = [long.max - 6, long.max - 4, long.max - 2, long.max];
    assert(makeInterquartileRange!float(allocator, high) == 3);
    assert(makeInterquartileRange!"type7"(allocator, high) == 3);
    assert(makeInterquartileRange!(float, "type7")(allocator, high, 0.75, 0.25) == -3);
    int[4] equal = [1, 1, 1, 1];
    assert(makeWeightedInterquartileRange!float(allocator, high, equal) == 4);
    double[4] values = [0, 2, 6, 10], tinyMasses = [1e-30, 2, 1, 2];
    assert(makeWeightedInterquartileRange!(QuantileAlgo.type7)(allocator, values, tinyMasses) ==
        rcWeightedInterquartileRange!(QuantileAlgo.type7)(values, tinyMasses));
    assert(allocator.allocations == allocator.releases);
}

// Keep the value-type matrix in separate unittests so optimized builds do
// not inline every ordinary and weighted convention into one large function.
version(mir_stat_test)
{
    private import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real, int, long, ulong))
    @system pure nothrow @nogc unittest
    {
        import mir.ndslice.slice: sliced;
        QuantileTestAllocator!() allocator;
        T[4] data = [0, 2, 6, 10];
        int[4] counts = [1, 2, 1, 2];
        assert(makeMedian(allocator, data) == rcMedian(data[]));
        static foreach (member; __traits(allMembers, QuantileAlgo))
        static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
        {{
            enum algorithm = __traits(getMember, QuantileAlgo, member);
            assert(makeInterquartileRange!algorithm(allocator, data) == rcInterquartileRange!algorithm(data[].sliced));
            assert(makeInterquartileRange!algorithm(allocator, data, 0.125) == rcInterquartileRange!algorithm(data[].sliced, 0.125));
            assert(makeInterquartileRange!algorithm(allocator, data, 0.25, 0.875) == rcInterquartileRange!algorithm(data[].sliced, 0.25, 0.875));
        }}
        static foreach (quantileOptions; [
            tuple(WeightInterpretation.relative, QuantileAlgo.type1),
            tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.type7),
            tuple(WeightInterpretation.relative, QuantileAlgo.type8),
            tuple(WeightInterpretation.relative, QuantileAlgo.type2),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
        {{
            enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
            {
                alias selectedRcWeightedInterquartileRange = rcFrequencyInterquartileRange;
                alias selectedMakeWeightedInterquartileRange = makeFrequencyInterquartileRange;
            }
            else
            {
                alias selectedRcWeightedInterquartileRange = rcWeightedInterquartileRange;
                alias selectedMakeWeightedInterquartileRange = makeWeightedInterquartileRange;
            }
            enum algorithm = quantileOptions[1];
            auto before = allocator.allocations;
            assert(selectedMakeWeightedInterquartileRange!algorithm(allocator, data, counts) == selectedRcWeightedInterquartileRange!algorithm(data, counts));
            assert(allocator.allocations == before + 1 && allocator.releases == allocator.allocations);
        }}
        assert(allocator.allocations == allocator.releases);
    }
}

// Safe allocators retain safe use; a throwing input releases the allocated copy.
version(mir_stat_test)
@safe pure nothrow unittest
{
    import std.experimental.allocator.gc_allocator: GCAllocator;
    struct SafeAllocator
    {
        enum alignment = GCAllocator.alignment;
        size_t releases;
        void[] allocate(size_t bytes) @safe pure nothrow { return GCAllocator.instance.allocate(bytes); }
        bool deallocate(void[] memory) @safe pure nothrow @nogc { ++releases; return true; }
    }
    SafeAllocator allocator;
    const double[4] data = [0, 2, 6, 10];
    const int[4] weights = [1, 2, 1, 2];
    assert(makeMedian(allocator, data) == 4);
    assert(makeInterquartileRange(allocator, data) == 5.5);
    assert(makeWeightedMedian(allocator, data, weights) == 4);
    assert(makeWeightedInterquartileRange(allocator, data, weights) == 8);
    assert(allocator.releases == 4);
}

version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    static double failRead(double value) { throw new Exception("observation read failed"); }
    double[4] data = [0, 2, 6, 10];
    int[4] weights = [1, 2, 1, 2];
    auto throwing = data[].sliced.map!failRead;
    QuantileTestAllocator!() allocator;
    assertThrown!Exception(makeMedian(allocator, throwing));
    assert(allocator.allocations == 1 && allocator.releases == 1);
    assertThrown!Exception(makeInterquartileRange(allocator, throwing));
    assert(allocator.allocations == 2 && allocator.releases == 2);
    // Weighted input validation reads the view before allocating its workspace.
    assertThrown!Exception(makeWeightedMedian(allocator, throwing, weights));
    assertThrown!Exception(makeWeightedInterquartileRange(allocator, throwing, weights));
    assert(allocator.allocations == 2 && allocator.releases == 2);
}

// Count every MAD buffer, including both weighted quantile workspaces.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: stride;
    alias A = QuantileAlgo;
    static foreach (T; AliasSeq!(float, double, real, int, long, ulong))
    {{
        T[4] values = [0, 2, 6, 10];
        int[4] weights = [1, 2, 1, 2];
        QuantileTestAllocator!() ordinary;
        assert(makeMedianAbsoluteDeviation(ordinary, values) == 3);
        enum count = isFloatingPoint!T || T.sizeof == 8 ? 1 : 2;
        assert(ordinary.allocations == count && ordinary.releases == count);
        static foreach (quantileOptions; [
            tuple(WeightInterpretation.relative, QuantileAlgo.type1),
            tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.type7),
            tuple(WeightInterpretation.relative, QuantileAlgo.type8),
            tuple(WeightInterpretation.relative, QuantileAlgo.type2),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
        {{
            enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
            {
                alias selectedRcWeightedMedianAbsoluteDeviation = rcFrequencyMedianAbsoluteDeviation;
                alias selectedMakeWeightedMedianAbsoluteDeviation = makeFrequencyMedianAbsoluteDeviation;
            }
            else
            {
                alias selectedRcWeightedMedianAbsoluteDeviation = rcWeightedMedianAbsoluteDeviation;
                alias selectedMakeWeightedMedianAbsoluteDeviation = makeWeightedMedianAbsoluteDeviation;
            }
            enum algorithm = quantileOptions[1];
            QuantileTestAllocator!() allocator;
            const result = selectedMakeWeightedMedianAbsoluteDeviation!algorithm(allocator, values, weights);
            assert(result == selectedRcWeightedMedianAbsoluteDeviation!algorithm(values, weights));
            enum expected = !isIntegral!T ? 3 : interpretation == WeightInterpretation.frequency ? 2 :
                (algorithm == A.type1 || algorithm == A.trimmedHarrellDavis) ? 3 : 4;
            assert(allocator.allocations == expected && allocator.releases == expected);
        }}
        assert(values == [0, 2, 6, 10] && weights == [1, 2, 1, 2]);
    }}
    QuantileTestAllocator!() allocator;
    const long[3] high = [long.max - 2, long.max - 1, long.max];
    const int[3] equal = [1, 1, 1];
    assert(makeMedianAbsoluteDeviation!float(allocator, high) == 1);
    assert(makeWeightedMedianAbsoluteDeviation!float(allocator, high, equal) == 1);
    const long[2] adjacent = [long.max - 1, long.max];
    const int[2] pair = [1, 1];
    assert(makeMedianAbsoluteDeviation(allocator, adjacent) == 0.5);
    assert(makeWeightedMedianAbsoluteDeviation(allocator, adjacent, pair) == 0.5);
    const long[2] full = [long.min, long.max];
    assert(makeMedianAbsoluteDeviation(allocator, full) == 0x1p63);
    assert(makeWeightedMedianAbsoluteDeviation(allocator, full, pair) == 0x1p63);
    real[4] extreme = [-real.max, -real.max / 2, real.max / 2, real.max];
    int[4] uniform = [1, 1, 1, 1];
    assert(makeWeightedMedianAbsoluteDeviation!(A.type1)(allocator, extreme, uniform) == real.max / 2);
    const double[4] values = [0, 2, 6, 10];
    auto matrix = values[].sliced(2, 2).transposed;
    assert(makeMedianAbsoluteDeviation(allocator, matrix) == 3);
    static assert(is(typeof(makeMedianAbsoluteDeviation!float(allocator, matrix)) == float));
    static assert(is(typeof(makeWeightedMedianAbsoluteDeviation!float(allocator, values, uniform)) == float));
    const double[8] storage = [0, 99, 2, 99, 6, 99, 10, 99];
    const int[8] masses = [1, 99, 1, 99, 1, 99, 1, 99];
    assert(makeMedianAbsoluteDeviation(allocator, storage[].sliced.stride(2)) == 3);
    assert(makeWeightedMedianAbsoluteDeviation(allocator, storage[].sliced.stride(2), masses[].sliced.stride(2)) == 3);
    const double[3] masked = [double.nan, 0, 10];
    assert(makeWeightedMedianAbsoluteDeviation(allocator, masked, [0, 1, 1]) == 5);
    assert(allocator.allocations == allocator.releases);
    QuantileTestAllocator!() small;
    assert(makeMedianAbsoluteDeviation(small, [7.0]) == 0);
    assert(makeMedianAbsoluteDeviation(small, [0.0, 10.0]) == 5);
    assert(makeMedianAbsoluteDeviation(small, adjacent) == 0.5);
    assert(small.allocations == 0 && small.releases == 0);
}

version(mir_stat_test)
@safe pure nothrow unittest
{
    import std.experimental.allocator.gc_allocator: GCAllocator;
    struct SafeAllocator
    {
        enum alignment = GCAllocator.alignment;
        size_t allocations, releases;
        void[] allocate(size_t bytes) @safe pure nothrow
        {
            ++allocations;
            return GCAllocator.instance.allocate(bytes);
        }
        bool deallocate(void[] memory) @safe pure nothrow @nogc { ++releases; return true; }
    }
    SafeAllocator allocator;
    double[4] data = [0, 2, 6, 10];
    int[4] equal = [1, 1, 1, 1];
    assert(makeMedianAbsoluteDeviation(allocator, data) == 3);
    assert(makeWeightedMedianAbsoluteDeviation(allocator, data, equal) == 3);
    assert(allocator.allocations == 4 && allocator.releases == 4);
}

// Failing at any allocation releases all buffers that were obtained earlier.
version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import std.meta: AliasSeq;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    alias A = QuantileAlgo;
    static foreach (T; AliasSeq!(double, long))
    {{
        T[4] values = [0, 2, 6, 10];
        int[4] weights = [1, 1, 1, 1];
        QuantileTestAllocator!true ordinary;
        ordinary.failAt = 1;
        assertThrown!Exception(makeMedianAbsoluteDeviation(ordinary, values));
        assert(ordinary.allocations == 1 && ordinary.releases == 0);
        static foreach (algorithm; [A.type1, A.type2])
        {{
            enum weightedCount = isIntegral!T && algorithm != A.type1 ? 4 : 3;
            foreach (failAt; 1 .. weightedCount + 1)
            {
                QuantileTestAllocator!true allocator;
                allocator.failAt = failAt;
                assertThrown!Exception(makeWeightedMedianAbsoluteDeviation!algorithm(allocator, values, weights));
                assert(allocator.allocations == failAt && allocator.releases == failAt - 1);
            }
        }}
    }}
    foreach (failAt; 1 .. 3)
    {
        QuantileTestAllocator!true allocator;
        allocator.failAt = failAt;
        assertThrown!Exception(makeFrequencyMedianAbsoluteDeviation(allocator, [0L, 2, 6, 10], [1, 1, 1, 1]));
        assert(allocator.allocations == failAt && allocator.releases == failAt - 1);
    }
    static double failRead(double value) { throw new Exception("MAD input read failed"); }
    double[4] values = [0, 2, 6, 10];
    QuantileTestAllocator!() allocator;
    auto throwing = values[].sliced.map!failRead;
    assertThrown!Exception(makeMedianAbsoluteDeviation(allocator, throwing));
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import std.meta: AliasSeq;
    alias A = QuantileAlgo;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[4] values = [0, 2, 6, 10], weights = [1, 2, 1, 2];
        T[6] expanded = [0, 2, 2, 6, 10, 10];
        static foreach (quantileOptions; [
            tuple(WeightInterpretation.relative, QuantileAlgo.type1),
            tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.type7),
            tuple(WeightInterpretation.relative, QuantileAlgo.type8),
            tuple(WeightInterpretation.relative, QuantileAlgo.type2),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
        {{
            enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
                alias selectedRcWeightedInterquartileRange = rcFrequencyInterquartileRange;
            else
                alias selectedRcWeightedInterquartileRange = rcWeightedInterquartileRange;
            enum algo = quantileOptions[1];
            const spread = selectedRcWeightedInterquartileRange!algo(values, weights);
            assert(spread >= 0);
            T[4] constant = [3, 3, 3, 3];
            assert(selectedRcWeightedInterquartileRange!algo(constant, weights) == 0);
            static if (interpretation == WeightInterpretation.frequency)
            {
                enum ordinary = (interpretation == WeightInterpretation.frequency && algo == QuantileAlgo.type7) ? QuantileAlgo.type7 : QuantileAlgo.type8;
                assert(spread.approxEqual(rcInterquartileRange!ordinary(expanded[].sliced), 128 * T.epsilon));
            }
            else
            {
                T[4] scaledWeights = [4, 8, 4, 8];
                assert(spread.approxEqual(selectedRcWeightedInterquartileRange!algo(values, scaledWeights), 128 * T.epsilon));
            }
        }}
        static assert(is(typeof(rcWeightedInterquartileRange(values, weights)) == T));
        T[2] extreme = [-T.max, T.max];
        T[2] equal = [1, 1];
        assert(rcWeightedInterquartileRange!float(extreme, equal) == float.infinity);
    }}
    long[2] nearMax = [long.max - 3, long.max];
    int[2] equal = [1, 1];
    assert(rcWeightedInterquartileRange(nearMax, equal) == 3);
    assert(rcWeightedInterquartileRange!float(nearMax, equal) == 3);
    ulong[2] fullUnsigned = [0, ulong.max];
    assert(rcWeightedInterquartileRange(fullUnsigned, equal) == ulong.max);
    long[2] fullSigned = [long.min, long.max];
    assert(rcWeightedInterquartileRange!ulong(fullSigned, equal) == ulong.max);
    double[4] storage = [0, 999, 10, 999];
    double[4] masses = [1, 999, 3, 999];
    assert(rcWeightedInterquartileRange(storage[].sliced.stride(2), masses[].sliced.stride(2)) == 10);
    const double[2] values = [0.0, 10.0];
    const int[2] counts = [1, 3];
    assert(rcWeightedInterquartileRange(values, counts) == 10);
    double[3] masked = [double.nan, 0, 10];
    int[3] mask = [0, 1, 3];
    assert(rcWeightedInterquartileRange(masked, mask) == 10);
    double[1] one = [7];
    int[1] weight = [1];
    assert(rcWeightedInterquartileRange(one, weight) == 0);
}

version(mir_stat_test)
unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    long[2] extremes = [long.min, long.max];
    int[2] equal = [1, 1];
    assertThrown!AssertError(rcWeightedInterquartileRange(extremes, equal));
    double[2] x = [0, 10], zero = [0, 0], negative = [1, -1], fractional = [1, 0.5];
    assertThrown!AssertError(rcWeightedInterquartileRange(x, zero));
    assertThrown!AssertError(rcWeightedInterquartileRange(x, negative));
    assertThrown!AssertError(rcWeightedInterquartileRange(x, equal[0 .. 1]));
    assertThrown!AssertError(rcWeightedInterquartileRange(x[0 .. 0], equal[0 .. 0]));
    assertThrown!AssertError(rcFrequencyInterquartileRange!(QuantileAlgo.type7)(x, fractional));
    foreach (bad; [double.nan, double.infinity])
    {
        double[2] weights = [1, bad];
        assertThrown!AssertError(rcWeightedInterquartileRange(x, weights));
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import std.meta: AliasSeq;
    alias A = QuantileAlgo;
    static foreach (T; AliasSeq!(float, double, real, int, long, ulong))
    {{
        T[4] values = [0, 2, 6, 10];
        int[4] weights = [1, 2, 1, 2], scaledWeights = [4, 8, 4, 8];
        T[6] expanded = [0, 2, 2, 6, 10, 10];
        int[4] equalWeights = [1, 1, 1, 1];
        assert(rcWeightedMedianAbsoluteDeviation(values, equalWeights) ==
            rcMedianAbsoluteDeviation(values[].sliced));
        assert(rcWeightedMedianAbsoluteDeviation(values, weights) ==
            rcMedianAbsoluteDeviation(expanded[].sliced));
        static foreach (quantileOptions; [
            tuple(WeightInterpretation.relative, QuantileAlgo.type1),
            tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.type7),
            tuple(WeightInterpretation.relative, QuantileAlgo.type8),
            tuple(WeightInterpretation.relative, QuantileAlgo.type2),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
        {{
            enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
                alias selectedRcWeightedMedianAbsoluteDeviation = rcFrequencyMedianAbsoluteDeviation;
            else
                alias selectedRcWeightedMedianAbsoluteDeviation = rcWeightedMedianAbsoluteDeviation;
            enum algo = quantileOptions[1];
            const result = selectedRcWeightedMedianAbsoluteDeviation!algo(values, weights);
            alias R = typeof(result);
            T[4] constant = [3, 3, 3, 3];
            assert(selectedRcWeightedMedianAbsoluteDeviation!algo(constant, weights) == 0);
            static if (interpretation == WeightInterpretation.frequency)
                assert(result.approxEqual(rcMedianAbsoluteDeviation(expanded[].sliced), 256 * R.epsilon));
            else
                assert(result.approxEqual(selectedRcWeightedMedianAbsoluteDeviation!algo(values, scaledWeights), 256 * R.epsilon));
            // Translating and scaling observations preserve/scale raw MAD.
            T[4] transformed = [20, 24, 32, 40];
            assert((2 * result).approxEqual(selectedRcWeightedMedianAbsoluteDeviation!algo(transformed, weights), 256 * R.epsilon));
        }}
    }}
    double[4] values = [100, 0, 2, 10];
    int[4] weights = [1, 2, 3, 4];
    assert(rcWeightedMedianAbsoluteDeviation(values, weights) == 4);
    assert(values == [100, 0, 2, 10] && weights == [1, 2, 3, 4]);
    double[8] storage = [100, 99, 0, 99, 2, 99, 10, 99];
    int[8] masses = [1, 99, 2, 99, 3, 99, 4, 99];
    assert(rcWeightedMedianAbsoluteDeviation(storage[].sliced.stride(2), masses[].sliced.stride(2)) == 4);
    const double[3] masked = [double.nan, 0, 10];
    const int[3] mask = [0, 1, 1];
    assert(rcWeightedMedianAbsoluteDeviation(masked, mask) == 5);
    assert(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(masked, mask) == 5);
    double[1] one = [7];
    int[1] unit = [1];
    assert(rcWeightedMedianAbsoluteDeviation(one, unit) == 0);
    static assert(is(typeof(rcWeightedMedianAbsoluteDeviation(values, weights)) == double));
    static assert(is(typeof(rcWeightedMedianAbsoluteDeviation!float(values, weights)) == float));
    long[3] nearMax = [long.max - 2, long.max - 1, long.max];
    int[3] equal = [1, 1, 1];
    static foreach (quantileOptions; [
        tuple(WeightInterpretation.relative, QuantileAlgo.type1),
        tuple(WeightInterpretation.relative, QuantileAlgo.type2),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
    {{
        enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
                alias selectedRcWeightedMedianAbsoluteDeviation = rcFrequencyMedianAbsoluteDeviation;
            else
                alias selectedRcWeightedMedianAbsoluteDeviation = rcWeightedMedianAbsoluteDeviation;
        enum algo = quantileOptions[1];
        assert(selectedRcWeightedMedianAbsoluteDeviation!algo(nearMax, equal) == 1);
        assert(selectedRcWeightedMedianAbsoluteDeviation!(float, algo)(nearMax, equal) == 1);
    }}
    long[2] adjacent = [long.max - 1, long.max];
    int[2] pair = [1, 1];
    assert(rcWeightedMedianAbsoluteDeviation(adjacent, pair) == 0.5);
    assert(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(adjacent, pair) == 0.5);
    long[2] fullSigned = [long.min, long.max];
    assert(rcWeightedMedianAbsoluteDeviation!(A.type1)(fullSigned, pair) == 0);
    assert(rcWeightedMedianAbsoluteDeviation(fullSigned, pair) == 0x1p63);
    assert(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(fullSigned, pair) == 0x1p63);
    ulong[3] unsignedHigh = [ulong.max - 2, ulong.max - 1, ulong.max];
    assert(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(unsignedHigh, equal) == 1);
    real[4] extreme = [-real.max, -real.max / 2, real.max / 2, real.max];
    int[4] uniform = [1, 1, 1, 1];
    // The last deviation overflows real, but the selected MAD is finite.
    assert(rcWeightedMedianAbsoluteDeviation!(A.type1)(extreme, uniform) == real.max / 2);
    assert(rcWeightedMedianAbsoluteDeviation(extreme, uniform).approxEqual(real.max * 0.75L));
}

version(mir_stat_test)
unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    double[2] x = [0, 10], zero = [0, 0], negative = [1, -1], fractional = [1, 0.5];
    int[2] integers = [0, 10];
    assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(x, zero));
    assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(integers, zero));
    assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(x, negative));
    assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(integers, negative));
    assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(x, zero[0 .. 1]));
    assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(x[0 .. 0], zero[0 .. 0]));
    assertThrown!AssertError(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(x, fractional));
    assertThrown!AssertError(rcFrequencyMedianAbsoluteDeviation!(QuantileAlgo.type7)(integers, fractional));
    foreach (bad; [double.nan, double.infinity])
    {
        double[2] invalid = [1, bad];
        assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(x, invalid));
        assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(integers, invalid));
        double[2] weights = [1, 1];
        assertThrown!AssertError(rcWeightedMedianAbsoluteDeviation(invalid, weights));
    }
}

// Allocation families preserve results; only scratch ownership changes.
// Keep each value type in a separate unittest for DMD release compilation.
version(mir_stat_test)
{
    private import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real, int, long, ulong))
    @safe pure nothrow unittest
    {
        import mir.ndslice.slice: sliced;
        import mir.ndslice.dynamic: transposed;
        const T[6] values = [5, 0, 4, 1, 3, 2];
        const int[6] weights = [1, 1, 2, 1, 2, 1];
        auto matrix = values[].sliced(2, 3).transposed;
        assert(median(matrix) == rcMedian(matrix));
        assert(medianAbsoluteDeviation(matrix) == rcMedianAbsoluteDeviation(matrix));
        assert(weightedMedian(values, weights) == rcWeightedMedian(values, weights));
        static foreach (member; __traits(allMembers, QuantileAlgo))
        static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
        {{
            enum algorithm = __traits(getMember, QuantileAlgo, member);
            assert(interquartileRange!algorithm(matrix) == rcInterquartileRange!algorithm(matrix));
            assert(interquartileRange!algorithm(matrix, 0.125) == rcInterquartileRange!algorithm(matrix, 0.125));
            assert(interquartileRange!algorithm(matrix, 0.25, 0.875) == rcInterquartileRange!algorithm(matrix, 0.25, 0.875));
        }}
        static foreach (quantileOptions; [
            tuple(WeightInterpretation.relative, QuantileAlgo.type1),
            tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
            tuple(WeightInterpretation.relative, QuantileAlgo.type7),
            tuple(WeightInterpretation.relative, QuantileAlgo.type8),
            tuple(WeightInterpretation.relative, QuantileAlgo.type2),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
            tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
        {{
            enum interpretation = quantileOptions[0];
            static if (interpretation == WeightInterpretation.frequency)
            {
                alias selectedWeightedMedianAbsoluteDeviation = frequencyMedianAbsoluteDeviation;
                alias selectedWeightedInterquartileRange = frequencyInterquartileRange;
                alias selectedRcWeightedMedianAbsoluteDeviation = rcFrequencyMedianAbsoluteDeviation;
                alias selectedRcWeightedInterquartileRange = rcFrequencyInterquartileRange;
            }
            else
            {
                alias selectedWeightedMedianAbsoluteDeviation = weightedMedianAbsoluteDeviation;
                alias selectedWeightedInterquartileRange = weightedInterquartileRange;
                alias selectedRcWeightedMedianAbsoluteDeviation = rcWeightedMedianAbsoluteDeviation;
                alias selectedRcWeightedInterquartileRange = rcWeightedInterquartileRange;
            }
            enum algorithm = quantileOptions[1];
            assert(selectedWeightedInterquartileRange!algorithm(values, weights) == selectedRcWeightedInterquartileRange!algorithm(values, weights));
            assert(selectedWeightedMedianAbsoluteDeviation!algorithm(values, weights) == selectedRcWeightedMedianAbsoluteDeviation!algorithm(values, weights));
        }}
        assert(values == [5, 0, 4, 1, 3, 2]);
    }
}

// RC remains usable without the GC, as do in-place ordinary operations.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] values = [0, 2, 6, 10];
    int[4] weights = [1, 1, 1, 1];
    assert(rcMedian(values[]) == 4);
    assert(rcWeightedMedian(values, weights) == 4);
    assert(rcInterquartileRange(values[]) == 5.5);
    assert(rcWeightedInterquartileRange(values, weights) == 6);
    assert(rcMedianAbsoluteDeviation(values[]) == 3);
    assert(rcWeightedMedianAbsoluteDeviation(values, weights) == 3);
    assert(median!true(values[].sliced) == 4);
    assert(interquartileRange!(QuantileAlgo.type7, true)(values[].sliced) == 5.5);
    static foreach (name; ["median", "weightedMedian", "interquartileRange",
        "weightedInterquartileRange", "medianAbsoluteDeviation", "weightedMedianAbsoluteDeviation"])
    {{
        enum weighted = name.length >= 8 && name[0 .. 8] == "weighted";
        static if (weighted)
            static assert(!__traits(compiles, () @nogc { return mixin(name)(values, weights); }));
        else
            static assert(!__traits(compiles, () @nogc { return mixin(name)(values[]); }));
    }}
}

// Allocator variables are borrowed; temporary allocators can supply scalar scratch
// or returned storage whose allocation state survives the temporary object.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    struct Allocator
    {
        enum alignment = Mallocator.alignment;
        size_t* allocations;
        size_t* releases;
        @disable this(this);
        void[] allocate(size_t bytes) @system pure nothrow @nogc
        {
            ++*allocations;
            return Mallocator.instance.allocate(bytes);
        }
        bool deallocate(void[] memory) @system pure nothrow @nogc
        {
            ++*releases;
            return Mallocator.instance.deallocate(memory);
        }
    }
    size_t allocations, releases;
    auto allocator = Allocator(&allocations, &releases);
    double[4] data = [0, 2, 6, 10];
    int[4] weights = [1, 1, 1, 1];
    assert(makeMedian(allocator, data) == 4);
    assert(allocations == 1 && releases == 1);
    assert(makeMedian(Allocator(&allocations, &releases), data) == 4);
    assert(makeWeightedMedian(Allocator(&allocations, &releases), data, weights) == 4);
    assert(makeInterquartileRange(Allocator(&allocations, &releases), data) == 5.5);
    assert(makeWeightedInterquartileRange(Allocator(&allocations, &releases), data, weights) == 6);
    assert(makeMedianAbsoluteDeviation(Allocator(&allocations, &releases), data) == 3);
    assert(makeWeightedMedianAbsoluteDeviation(Allocator(&allocations, &releases), data, weights) == 3);
    assert(makeQuantile(Allocator(&allocations, &releases), data, 0.5) == 4);
    assert(makeWeightedQuantile!(QuantileAlgo.type2)(
        Allocator(&allocations, &releases), data, weights, 0.5) == 4);
    assert(allocations == releases);
    const before = allocations;
    auto quantiles = makeQuantile(Allocator(&allocations, &releases), data, 0.25, 0.75);
    assert(quantiles == [1.5, 7.0]);
    assert(allocations == before + 2 && releases == allocations - 1);
    allocator.dispose(quantiles.field);
    auto weighted = makeWeightedQuantile(Allocator(&allocations, &releases), data, weights, 0.25, 0.75);
    assert(weighted == [0.0, 6.0]);
    assert(releases == allocations - 1);
    allocator.dispose(weighted.field);
    assert(allocations == releases);
}

// Prepared entries are independent of the original inputs and support repeated
// read-only queries, including the distinct uniform fallback representation.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    alias A = QuantileAlgo;
    static foreach (quantileOptions; [
        tuple(WeightInterpretation.relative, QuantileAlgo.type1),
        tuple(WeightInterpretation.relative, QuantileAlgo.harrellDavis),
        tuple(WeightInterpretation.relative, QuantileAlgo.trimmedHarrellDavis),
        tuple(WeightInterpretation.relative, QuantileAlgo.type7),
        tuple(WeightInterpretation.relative, QuantileAlgo.type8),
        tuple(WeightInterpretation.relative, QuantileAlgo.type2),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type7),
        tuple(WeightInterpretation.frequency, QuantileAlgo.type8)])
    {{
        enum interpretation = quantileOptions[0];
        static if (interpretation == WeightInterpretation.frequency)
            alias selectedRcWeightedQuantile = rcFrequencyQuantile;
        else
            alias selectedRcWeightedQuantile = rcWeightedQuantile;
        enum algorithm = quantileOptions[1];
        static foreach (tiny; [false, true])
        {{
            static if (!tiny || (interpretation == WeightInterpretation.relative &&
                (algorithm == A.type7 || algorithm == A.type8)))
            {
                double[5] values = [double.nan, 0, 2, 6, 10];
                double[5] masses = [0, tiny ? 1e-30 : 1, 2, 1, 2];
                const double[7] levels = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1];
                double[7] expected;
                foreach (i, p; levels)
                    expected[i] = selectedRcWeightedQuantile!(double, algorithm)(values, masses, p);
                const input = validateWeightedQuantileInput!(interpretation, algorithm)(values[].sliced, masses[].sliced);
                assert(input.count == 4 && input.maximum == 2);
                alias Entry = WeightedQuantileEntry!(double, interpretation, algorithm);
                Entry[4] storage;
                auto workspace = storage[].sliced;
                const state = prepareWeightedQuantileWorkspace!(interpretation, algorithm)(
                    workspace, values[].sliced, masses[].sliced, input.maximum);
                static if (interpretation == WeightInterpretation.relative &&
                    (algorithm == A.type7 || algorithm == A.type8))
                    assert(state.uniform == (tiny ? UniformQuantileStorage.masses : UniformQuantileStorage.cumulative));
                const(Entry)[] readOnly = storage[];
                values[] = 123;
                masses[] = 0;
                // Reverse the query order and repeat to catch accidental state mutation.
                foreach (repeat; 0 .. 2)
                    foreach_reverse (i; 0 .. levels.length)
                        assert(preparedWeightedQuantileAt!(double, interpretation, algorithm)(
                            readOnly.sliced, levels[i], state) == expected[i]);
            }
        }}
    }}
}

// Single relative and frequency queries select their expected median values.
version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    alias W = WeightInterpretation;
    alias A = QuantileAlgo;
    int[64] values;
    int[64] weights = 1;
    foreach (i, ref value; values)
        value = cast(int)(17 * i % values.length);
    const double[1] levels = [0.5];
    static foreach (algorithm; [A.type1, A.type7, A.type8])
    {{
        enum meaning = algorithm == A.type1 ? W.relative : W.frequency;
        static if (meaning == WeightInterpretation.frequency)
        {
            alias queryRcWeightedQuantile = rcFrequencyQuantile;
            alias queryWeightedQuantile = frequencyQuantile;
        }
        else
        {
            alias queryRcWeightedQuantile = rcWeightedQuantile;
            alias queryWeightedQuantile = weightedQuantile;
        }
        alias Entry = WeightedQuantileEntry!(int, meaning, algorithm);
        Entry[64] rows;
        foreach (i, ref row; rows)
            row = Entry(values[i], weights[i]);
        WeightedBatchResult!double batch;
        assert(tryWeightedBatch!(meaning, algorithm)(rows[].sliced, 1, levels[], batch));
        // Unit counts give the ordered sample 0..63: inverse CDF selects 31,
        // while types 7 and 8 interpolate halfway between 31 and 32.
        enum expected = algorithm == A.type1 ? 31.0 : 31.5;
        assert(queryWeightedQuantile!(double, algorithm)(values, weights, levels)[0] == expected);
        assert(queryRcWeightedQuantile!(double, algorithm)(values, weights, levels)[0] == expected);
    }}
}
