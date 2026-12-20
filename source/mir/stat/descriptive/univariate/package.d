/++
Univariate descriptive statistics.

Import `mir.stat.descriptive.univariate` to access the functions below, or import
a specialized module directly. The package re-exports the public declarations
so existing imports remain valid.

Note that used specialized summing algorithms execute more primitive operations
than vanilla summation. Therefore, if in certain cases maximum speed is required
at expense of precision, one can use $(REF_ALTTEXT $(TT Summation.fast), Summation.fast, mir, math, sum)$(NBSP).

## Grouped reductions and result storage

Use $(NDSLICEREF topology, byDim) or
$(NDSLICEREF topology, alongDim) to select groups, then
$(NDSLICEREF topology, map) to calculate a statistic for each group.
For a matrix, `x.byDim!1.map!mean` calculates column means, whereas
`x.mean` returns one mean over the numeric matrix.

The mapped view is lazy: accessing an element calculates that group's statistic.
Repeated access can repeat the calculation, and changes to the input affect later
results. Keep the underlying observations alive while using the view.
To calculate once and retain results, use `slice` for GC-managed storage,
`rcslice` for reference-counted storage, `makeSlice` for a custom allocator,
or assign into an existing output slice. These choices use the same statistical
calculation; they differ in storage and ownership.

`sliced` creates or reshapes a view; it does not materialize a mapped result.
The following example shows all four ways to store the calculated column means.
The caller-provided output must have the matching shape and should not overlap
input observations that have yet to be read.

------
import mir.stat.descriptive.univariate.means : mean;
import mir.ndslice.slice : sliced;
import mir.ndslice.topology : byDim, alongDim, map;
import mir.ndslice.allocation : slice, rcslice, makeSlice;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;

double[6] data = [1, 2, 3, 4, 5, 6];
auto x = data[].sliced(2, 3);
assert(x.mean == 3.5); // One scalar over the whole matrix.

auto means = x.byDim!1.map!mean;
assert(means == [2.5, 3.5, 4.5]);
assert(x.alongDim!0.map!mean == means);

auto gcMeans = means.slice;
auto rcMeans = means.rcslice;
auto customMeans = makeSlice(Mallocator.instance, means);
scope(exit) Mallocator.instance.dispose(customMeans.field);

double[3] buffer;
auto output = buffer[].sliced;
output[] = means;

assert(gcMeans == [2.5, 3.5, 4.5]);
assert(rcMeans == gcMeans);
assert(customMeans == gcMeans);
assert(output == gcMeans);

// The view reads current input; stored results retain calculated values.
data[0] = 101;
assert(means[0] == 52.5);
assert(gcMeans[0] == 2.5);
assert(rcMeans[0] == 2.5);
assert(customMeans[0] == 2.5);
assert(output[0] == 2.5);

------

For weighted statistics, apply the weights explicitly within each group, for
example `x.byDim!1.map!(group => group.weightedMean(w))`. Here `w` supplies one
weight per row and is reused for each column; it is not implicitly broadcast
over the matrix. The same storage choices apply to the mapped results.

Median, interquartile-range, and median-absolute-deviation functions follow
three allocation families, for both ordinary and weighted statistics:
$(UL
    $(LI Ordinary names, such as `median` and `weightedMedian`, use GC-managed scratch.)
    $(LI `rcMedian`, `rcWeightedMedian`, `rcInterquartileRange`,
        `rcWeightedInterquartileRange`, `rcMedianAbsoluteDeviation`, and
        `rcWeightedMedianAbsoluteDeviation` release reference-counted scratch
        before returning and support `@nogc` calculations.)
    $(LI `makeMedian`, `makeWeightedMedian`, `makeInterquartileRange`,
        `makeWeightedInterquartileRange`, `makeMedianAbsoluteDeviation`, and
        `makeWeightedMedianAbsoluteDeviation` use a supplied allocator, for
        example a pool shared across repeated calculations.)
)
All return scalars, so no result disposal is needed. GC scratch may remain
allocated until collection; RC and custom scratch is released before return.
Choose GC for ordinary GC-using applications, RC for prompt cleanup without
supplying an allocator, or custom allocation to integrate with application storage.

Migration: ordinary names previously used RC scratch. Existing `@nogc` callers
should use the corresponding `rc...` names. The `iqr` and `mad` aliases continue
to name the ordinary functions and therefore now use GC scratch too.
Statistical results and algorithm defaults are unchanged.

Allocator choice is separate from permission to change input order. Ordinary
median and IQR allow input rearrangement through their existing boolean option,
which avoids the scratch copy in every allocation family. Weighted versions
preserve both observations and weights and still need a workspace. MAD functions
always preserve inputs: replacing values with deviations differs from rearranging
them and may need a different element type. No caller-workspace API is added here.

Direct grouped overloads are a separate proposal tracked in
$(LINK2 https://github.com/libmir/mir-stat/issues/226, issue 226).
No new overload or allocation family is needed to use the composition above.

$(SCRIPT inhibitQuickIndex = 1;)
$(SCRIPT
// Retain links to declarations and members from the former single-module page.
(function () {
    var owners = {"EntropyAccumulator": "entropies", "GMeanAccumulator": "means", "KurtosisAccumulator": "skewness_kurtosis", "KurtosisAlgo": "skewness_kurtosis", "MapSummator": "internal_summation", "MeanAccumulator": "means", "MomentAccumulator": "moments", "MomentAlgo": "moments", "QuantileAlgo": "quantiles_common", "SkewnessAccumulator": "skewness_kurtosis", "SkewnessAlgo": "skewness_kurtosis", "StandardizedMomentAlgo": "moments", "VarianceAccumulator": "dispersions", "VarianceAlgo": "dispersions", "centralMoment": "moments", "coefficientOfVariation": "dispersions", "dispersion": "dispersions", "entropy": "entropies", "entropyType": "entropies", "gmean": "means", "gmeanType": "means", "hmean": "means", "hmeanType": "means", "interquartileRange": "quantiles_ordinary", "kurtosis": "skewness_kurtosis", "makeQuantile": "quantiles_ordinary", "makeWeightedQuantile": "quantiles_weighted", "mean": "means", "meanType": "internal_types", "median": "quantiles_ordinary", "medianAbsoluteDeviation": "quantiles_ordinary", "moment": "moments", "quantile": "quantiles_ordinary", "quantileInto": "quantiles_ordinary", "quantileType": "quantiles_common", "rawMoment": "moments", "rcWeightedQuantile": "quantiles_weighted", "rcquantile": "quantiles_ordinary", "skewness": "skewness_kurtosis", "standardDeviation": "dispersions", "standardizedMoment": "moments", "statType": "internal_types", "stdevType": "internal_types", "variance": "dispersions", "weightedQuantile": "quantiles_weighted"};
    var anchor = window.location.hash.substring(1);
    var symbolPath = anchor.startsWith('.') ? anchor.slice(1) : anchor;
    var symbol = symbolPath.split('.')[0];
    if (Object.prototype.hasOwnProperty.call(owners, symbol)) {
        window.location.replace('mir_stat_descriptive_univariate_' + owners[symbol] + '.html#.' + symbolPath);
    }
})();
)

$(DIVC quickindex,
$(BOOKTABLE,
$(TR $(TH Module) $(TH Public declarations))
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,means) $(BR)
        $(SMALL Arithmetic, geometric, harmonic, and weighted means.))
        $(TD
            $(B Functions:)
            $(LEGACY_ANCHOR mean)$(REF mean, mir, stat, descriptive, univariate, means)$(NBSP)
            $(REF midpoint, mir, stat, descriptive, univariate, means)$(NBSP)
            $(LEGACY_ANCHOR gmean)$(REF gmean, mir, stat, descriptive, univariate, means)$(NBSP)
            $(LEGACY_ANCHOR hmean)$(REF hmean, mir, stat, descriptive, univariate, means)$(NBSP)
            $(REF weightedMean, mir, stat, descriptive, univariate, means)$(NBSP)
            $(BR)
            $(B Accumulators:)
            $(LEGACY_ANCHOR MeanAccumulator)$(REF MeanAccumulator, mir, stat, descriptive, univariate, means)$(NBSP)
            $(LEGACY_ANCHOR GMeanAccumulator)$(REF GMeanAccumulator, mir, stat, descriptive, univariate, means)$(NBSP)
            $(REF WMeanAccumulator, mir, stat, descriptive, univariate, means)$(NBSP)
            $(BR)
            $(B Weight assumptions:)
            $(REF AssumeWeights, mir, stat, descriptive, univariate, means)$(NBSP)
        )
    )
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,sums) $(BR)
        $(SMALL Weighted and cumulative sums.)) $(TD
        $(B Function:)
        $(REF weightedSum, mir, stat, descriptive, univariate, sums)$(NBSP)
        $(REF cumulativeSumInto, mir, stat, descriptive, univariate, sums)$(NBSP)
        $(REF weightedCumulativeSumInto, mir, stat, descriptive, univariate, sums)$(NBSP)
        $(BR)
        $(B Accumulator:)
        $(REF ProductSummator, mir, stat, summation)$(NBSP)))
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,quantiles) $(BR)
        $(SMALL Medians, quantiles, and robust measures of spread.))
        $(TD
            $(B Ordinary quantiles:)
            $(LEGACY_ANCHOR median)$(REF median, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF medianInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF medianAssumeSorted, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcMedian, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeMedian, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(LEGACY_ANCHOR quantile)$(REF quantile, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(LEGACY_ANCHOR rcquantile)$(REF rcquantile, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcquantileInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(LEGACY_ANCHOR makeQuantile)$(REF makeQuantile, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeQuantileInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(LEGACY_ANCHOR quantileInto)$(REF quantileInto, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileCopyInto, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileSortFirst, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileSortFirstInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcquantileSortFirst, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcquantileSortFirstInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeQuantileSortFirstInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileSortFirstInto, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileSortFirstCopyInto, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileScratchLength, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcquantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileAssumeSortedInto, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF QuantileTable, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF quantileTable, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcQuantileTable, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeQuantileTable, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(BR)
            $(B Relative weights:)
            $(REF weightedMedian, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedMedianAssumeSorted, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedMedian, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedMedian, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(LEGACY_ANCHOR weightedQuantile)$(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(LEGACY_ANCHOR rcWeightedQuantile)$(REF rcWeightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(LEGACY_ANCHOR makeWeightedQuantile)$(REF makeWeightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedQuantileSortFirstInto, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedQuantileAssumeSortedInto, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedQuantileScratchLength, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF RelativeQuantileMethod, mir, stat, descriptive, univariate, quantiles, paired)$(NBSP)
            $(REF assumeWeightedSorted, mir, stat, descriptive, univariate, quantiles, paired)$(NBSP)
            $(REF SortedWeightedObservations, mir, stat, descriptive, univariate, quantiles, paired)$(NBSP)
            $(REF ContinuousWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF HarrellDavisWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF NearestEvenWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF PartitionedAkinshinQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF PartitionedFractionalRankQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF PartitionedWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF WeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF weightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF tryWeightedQuantileTableByPartition, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF tryRcWeightedQuantileTableByPartition, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF tryMakeWeightedQuantileTableByPartition, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(BR)
            $(B Spread:)
            $(REF weightedInterquartileRange, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF weightedInterquartileRangeAssumeSorted, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedInterquartileRange, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedInterquartileRange, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(LEGACY_ANCHOR interquartileRange)$(REF interquartileRange, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF interquartileRangeInPlace, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF interquartileRangeAssumeSorted, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcInterquartileRange, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeInterquartileRange, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF weightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF rcWeightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(REF makeWeightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, weighted)$(NBSP)
            $(LEGACY_ANCHOR medianAbsoluteDeviation)$(REF medianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF rcMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(REF makeMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, ordinary)$(NBSP)
            $(BR)
            $(B Frequency counts:)
            $(REF FrequencyQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF PartitionedFrequencyQuantileTable, mir, stat, descriptive, univariate, quantiles, tables)$(NBSP)
            $(REF frequencyMedian, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyMedianAssumeSorted, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyMedian, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyMedian, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyQuantileSortFirst, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyQuantileAssumeSorted, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileSortFirstInto, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileAssumeSortedInto, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileScratchLength, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileTable, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyQuantileTableByPartition, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyQuantileTable, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyQuantileTableByPartition, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyQuantileTable, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyQuantileTableByPartition, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyInterquartileRange, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyInterquartileRangeAssumeSorted, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyInterquartileRange, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyInterquartileRange, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF frequencyMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF rcFrequencyMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(REF makeFrequencyMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, frequency)$(NBSP)
            $(BR)
            $(B Algorithms:)
            $(LEGACY_ANCHOR QuantileAlgo)$(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common)$(NBSP)
        )
    )
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,dispersions) $(BR)
        $(SMALL Variance, standard deviation, and related measures.))
        $(TD
            $(B Functions:)
            $(REF variance, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF standardDeviation, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF weightedVariance, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF weightedStandardDeviation, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF weightedCoefficientOfVariation, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF coefficientOfVariation, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF dispersion, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(BR)
            $(B Accumulator:)
            $(REF VarianceAccumulator, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF WVarianceAccumulator, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(BR)
            $(B Algorithm:)
            $(REF VarianceAlgo, mir, stat, descriptive, univariate, dispersions)$(NBSP)
            $(REF WeightInterpretation, mir, stat, descriptive, weighting)$(NBSP)
        )
    )
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,moments) $(BR)
        $(SMALL Raw, central, and standardized moments.))
        $(TD
            $(B Functions:)
            $(REF weightedRawMoment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(REF weightedCentralMoment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(REF weightedStandardizedMoment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(LEGACY_ANCHOR rawMoment)$(REF rawMoment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(LEGACY_ANCHOR centralMoment)$(REF centralMoment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(LEGACY_ANCHOR standardizedMoment)$(REF standardizedMoment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(LEGACY_ANCHOR moment)$(REF moment, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(BR)
            $(B Accumulator:)
            $(LEGACY_ANCHOR MomentAccumulator)$(REF MomentAccumulator, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(BR)
            $(B Algorithms:)
            $(LEGACY_ANCHOR MomentAlgo)$(REF MomentAlgo, mir, stat, descriptive, univariate, moments)$(NBSP)
            $(LEGACY_ANCHOR StandardizedMomentAlgo)$(REF StandardizedMomentAlgo, mir, stat, descriptive, univariate, moments)$(NBSP)
        )
    )
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,skewness_kurtosis) $(BR)
        $(SMALL Skewness and kurtosis.))
        $(TD
            $(B Functions:)
            $(REF weightedSkewness, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(REF weightedKurtosis, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(LEGACY_ANCHOR skewness)$(REF skewness, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(LEGACY_ANCHOR kurtosis)$(REF kurtosis, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(BR)
            $(B Accumulators:)
            $(LEGACY_ANCHOR SkewnessAccumulator)$(REF SkewnessAccumulator, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(LEGACY_ANCHOR KurtosisAccumulator)$(REF KurtosisAccumulator, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(BR)
            $(B Algorithms:)
            $(LEGACY_ANCHOR SkewnessAlgo)$(REF SkewnessAlgo, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
            $(LEGACY_ANCHOR KurtosisAlgo)$(REF KurtosisAlgo, mir, stat, descriptive, univariate, skewness_kurtosis)$(NBSP)
        )
    )
    $(TR $(TD $(MREF mir,stat,descriptive,univariate,entropies) $(BR)
        $(SMALL Entropy and its accumulator.))
        $(TD
            $(B Function:)
            $(REF entropy, mir, stat, descriptive, univariate, entropies)$(NBSP)
            $(BR)
            $(B Accumulator:)
            $(REF EntropyAccumulator, mir, stat, descriptive, univariate, entropies)$(NBSP)
        )
    )
))

$(B Summation utilities)

$(LEGACY_ANCHOR MapSummator)$(REF MapSummator, mir, stat, descriptive, univariate, internal, summation) applies a function to each input before summing.
$(REF ProductSummator, mir, stat, summation) sums paired products. Both accumulators are available through $(MREF mir,stat,summation).

$(B Internal type helpers)

These helpers are internal to Mir: `quantileType` has `package(mir.stat)`
visibility, and the others have `package(mir)` visibility. They are listed here
for existing internal documentation links and are not public application APIs.

$(UL
    $(LI $(REF entropyType, mir, stat, descriptive, univariate, entropies))
    $(LI $(LEGACY_ANCHOR gmeanType)$(REF gmeanType, mir, stat, descriptive, univariate, means))
    $(LI $(LEGACY_ANCHOR hmeanType)$(REF hmeanType, mir, stat, descriptive, univariate, means))
    $(LI $(LEGACY_ANCHOR meanType)$(REF meanType, mir, stat, descriptive, univariate, internal, types))
    $(LI $(LEGACY_ANCHOR quantileType)$(REF quantileType, mir, stat, descriptive, univariate, quantiles, common))
    $(LI $(LEGACY_ANCHOR statType)$(REF statType, mir, stat, descriptive, univariate, internal, types))
    $(LI $(LEGACY_ANCHOR stdevType)$(REF stdevType, mir, stat, descriptive, univariate, internal, types))
)

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Several functions are borrowed from
$(HTTP mir-algorithm.$(MIR_SITE)/mir_math_stat.html, mir.math.stat). An additional
$(REF VarianceAlgo, mir, stat, descriptive, univariate, dispersions) is provided in this code, which is the new default.

Authors: John Michael Hall, Ilya Yaroshenko

Copyright: 2022-3 Mir Stat Authors.

Macros:
LEGACY_ANCHOR = <span id="$0"></span><span id=".$0"></span>
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
MATHREF_ALT = $(GREF_ALTTEXT mir-algorithm, $(B $(TT $2)), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, ndslice, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T3=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))
+/

module mir.stat.descriptive.univariate;

///
public import mir.math.sum: Summation;

///
public import mir.stat.descriptive.univariate.means;

///
public import mir.stat.descriptive.univariate.sums;

///
public import mir.stat.descriptive.univariate.quantiles;

///
public import mir.stat.descriptive.univariate.dispersions: dispersion, variance, standardDeviation, coefficientOfVariation, VarianceAlgo, VarianceAccumulator,
    weightedVariance, weightedStandardDeviation, weightedCoefficientOfVariation, WVarianceAccumulator;

///
public import mir.stat.descriptive.weighting: WeightInterpretation;

///
public import mir.stat.descriptive.univariate.moments;

///
public import mir.stat.descriptive.univariate.skewness_kurtosis: weightedSkewness, weightedKurtosis;

///
public import mir.stat.descriptive.univariate.entropies: entropy, EntropyAccumulator, entropyType;

///
public import mir.stat.descriptive.univariate.internal.types;

///
public import mir.stat.descriptive.univariate.internal.summation;

// Keep the historical import path usable alongside direct family imports.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import legacy = mir.stat.descriptive.univariate;
    import means = mir.stat.descriptive.univariate.means;
    import ordinary = mir.stat.descriptive.univariate.quantiles.ordinary;
    import quantiles = mir.stat.descriptive.univariate.quantiles;
    import dispersions = mir.stat.descriptive.univariate.dispersions;
    import moments = mir.stat.descriptive.univariate.moments;
    import skewnessKurtosis = mir.stat.descriptive.univariate.skewness_kurtosis;
    import entropies = mir.stat.descriptive.univariate.entropies;
    import mir.stat.descriptive.univariate: mean, entropy, dispersion;

    static assert(__traits(isSame, mean, means.mean));
    static assert(__traits(isSame, legacy.MeanAccumulator, means.MeanAccumulator));
    import frequency = mir.stat.descriptive.univariate.quantiles.frequency;
    import relative = mir.stat.descriptive.univariate.quantiles.weighted;

    static assert(__traits(isSame, quantiles.quantile, ordinary.quantile));
    static assert(__traits(isSame, quantiles.weightedQuantile, relative.weightedQuantile));
    static assert(__traits(isSame, legacy.RelativeQuantileMethod, relative.RelativeQuantileMethod));
    static assert(__traits(isSame, legacy.frequencyQuantile, frequency.frequencyQuantile));
    static assert(__traits(isSame, quantiles.FrequencyQuantileTable, frequency.FrequencyQuantileTable));
    static assert(__traits(isSame, legacy.quantile, ordinary.quantile));
    static assert(__traits(isSame, legacy.QuantileAlgo, quantiles.QuantileAlgo));
    static assert(__traits(isSame, legacy.VarianceAccumulator, dispersions.VarianceAccumulator));
    static assert(__traits(isSame, legacy.weightedVariance, dispersions.weightedVariance));
    static assert(__traits(isSame, legacy.weightedStandardDeviation, dispersions.weightedStandardDeviation));
    static assert(__traits(isSame, legacy.WVarianceAccumulator, dispersions.WVarianceAccumulator));
    static assert(is(legacy.WeightInterpretation == dispersions.WeightInterpretation));
    assert(legacy.weightedVariance([0.0, 10.0], [1.0, 3.0], true) == 18.75);
    static assert(__traits(isSame, legacy.MomentAccumulator, moments.MomentAccumulator));
    static assert(__traits(isSame, moments.skewness, skewnessKurtosis.skewness));
    static assert(__traits(isSame, legacy.skewness, skewnessKurtosis.skewness));
    static assert(__traits(isSame, moments.kurtosis, skewnessKurtosis.kurtosis));
    static assert(__traits(isSame, legacy.kurtosis, skewnessKurtosis.kurtosis));
    static assert(__traits(isSame, moments.SkewnessAccumulator, skewnessKurtosis.SkewnessAccumulator));
    static assert(__traits(isSame, legacy.SkewnessAccumulator, skewnessKurtosis.SkewnessAccumulator));
    static assert(__traits(isSame, moments.KurtosisAccumulator, skewnessKurtosis.KurtosisAccumulator));
    static assert(__traits(isSame, legacy.KurtosisAccumulator, skewnessKurtosis.KurtosisAccumulator));
    static assert(__traits(isSame, moments.SkewnessAlgo, skewnessKurtosis.SkewnessAlgo));
    static assert(__traits(isSame, legacy.SkewnessAlgo, skewnessKurtosis.SkewnessAlgo));
    static assert(__traits(isSame, moments.KurtosisAlgo, skewnessKurtosis.KurtosisAlgo));
    static assert(__traits(isSame, legacy.KurtosisAlgo, skewnessKurtosis.KurtosisAlgo));
    static assert(__traits(isSame, entropy, entropies.entropy));
    static assert(__traits(isSame, dispersion, dispersions.dispersion));
    static assert(__traits(compiles, legacy.MapSummator!("a * a", double, Summation.naive)));

    assert(mir.stat.descriptive.univariate.mean([1.0, 3.0]) == 2);
    assert(mir.stat.descriptive.univariate.dispersion([1.0, 3.0]) == 1);
    assert(mir.stat.descriptive.univariate.entropy([1.0]) == 0);
    assert(legacy.median([1.0, 3.0]) == 2);
    assert(legacy.rawMoment!1([1.0, 3.0]) == 2);
    assert(legacy.weightedMedianAbsoluteDeviation([0.0, 10.0], [1, 1]) == 5);
    assert(legacy.weightedMedian([0.0, 10.0], [1, 1]) == 5);
    assert(legacy.weightedInterquartileRange([0.0, 10.0], [1, 3]) == 10);
    assert(legacy.weightedCoefficientOfVariation([1.0, 3.0], [1.0, 1.0], true) == 0.5);
}

// Keep the grouped-reduction overview example executable.
version(mir_stat_test)
unittest
{
    import mir.stat.descriptive.univariate.means : mean;
    import mir.ndslice.slice : sliced;
    import mir.ndslice.topology : byDim, alongDim, map;
    import mir.ndslice.allocation : slice, rcslice, makeSlice;
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;

    double[6] data = [1, 2, 3, 4, 5, 6];
    auto x = data[].sliced(2, 3);
    assert(x.mean == 3.5); // One scalar over the whole matrix.

    auto means = x.byDim!1.map!mean;
    assert(means == [2.5, 3.5, 4.5]);
    assert(x.alongDim!0.map!mean == means);

    auto gcMeans = means.slice;
    auto rcMeans = means.rcslice;
    auto customMeans = makeSlice(Mallocator.instance, means);
    scope(exit) Mallocator.instance.dispose(customMeans.field);

    double[3] buffer;
    auto output = buffer[].sliced;
    output[] = means;

    assert(gcMeans == [2.5, 3.5, 4.5]);
    assert(rcMeans == gcMeans);
    assert(customMeans == gcMeans);
    assert(output == gcMeans);

    // The view reads current input; stored results retain calculated values.
    data[0] = 101;
    assert(means[0] == 52.5);
    assert(gcMeans[0] == 2.5);
    assert(rcMeans[0] == 2.5);
    assert(customMeans[0] == 2.5);
    assert(output[0] == 2.5);
}

version(mir_stat_test)
unittest
{
    import shape = mir.stat.descriptive.univariate.skewness_kurtosis;
    static assert(__traits(isSame, weightedSkewness, shape.weightedSkewness));
    static assert(__traits(isSame, weightedKurtosis, shape.weightedKurtosis));
}

// Re-exports preserve the shared weight interpretation.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import policy = mir.stat.descriptive.weighting;
    import spread = mir.stat.descriptive.univariate.dispersions;
    import paired = mir.stat.descriptive.multivariate;
    static assert(is(WeightInterpretation == policy.WeightInterpretation));
    static assert(is(spread.WeightInterpretation == policy.WeightInterpretation));
    static assert(is(paired.WeightInterpretation == policy.WeightInterpretation));
    static assert(is(spread.WVarianceAccumulator!(double, spread.WeightInterpretation.frequency) ==
        spread.WVarianceAccumulator!(double, policy.WeightInterpretation.frequency)));
    static assert(is(paired.WCovarianceAccumulator!(double, WeightInterpretation.relative) ==
        paired.WCovarianceAccumulator!(double, policy.WeightInterpretation.relative)));
    double[2] x = [0, 10], w = [1, 3];
    assert(spread.weightedVariance!(spread.WeightInterpretation.frequency)(x, w) ==
        spread.weightedVariance!(policy.WeightInterpretation.frequency)(x, w));
}

// Generic callers infer the table parameters from each factory result.
version(mir_stat_test) @safe pure nothrow unittest
{
    static auto relativeMedian(I, bool custom)(WeightedQuantileTable!(I, custom) table)
    {
        return table.median;
    }
    static auto frequencyMedianOf(I, bool custom)(FrequencyQuantileTable!(I, custom) table)
    {
        return table.median;
    }
    static auto relativePartitionMedian(I, N, bool custom)(PartitionedWeightedQuantileTable!(I, N, custom) table)
    {
        return table.median;
    }
    static auto frequencyPartitionMedian(I, N, bool custom)(PartitionedFrequencyQuantileTable!(I, N, custom) table)
    {
        return table.median;
    }

    const int[2] data = [0, 10], weights = [1, 1];
    assert(relativeMedian(weightedQuantileTable(data, weights)) == 5);
    assert(frequencyMedianOf(frequencyQuantileTable(data, weights)) == 5);
    auto relative = tryWeightedQuantileTableByPartition(data, weights);
    assert(!relative.isNull && relativePartitionMedian(relative.get) == 5);
    assert(frequencyPartitionMedian(frequencyQuantileTableByPartition(data, weights)) == 5);
}
