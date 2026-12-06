/++
Medians, ordinary and weighted quantiles, and robust measures of spread.

Choose an ordinary or weighted quantile function for the input data.
The `rc` and `make` variants provide allocation choices; $(REF quantileInto, mir, stat, descriptive, univariate, quantiles)
writes into caller-provided output. The algorithm enums describe the available
quantile definitions.

All ordinary quantile functions require observations without NaNs. Positive
and negative infinity are valid observations.

For implementation flowcharts covering allocation, endpoint shortcuts, and
cached selection, see the
$(LINK2 https://github.com/libmir/mir-stat/blob/master/design/quantile-selection.md, ordinary quantile implementation notes).
These describe internal choices rather than API guarantees.

For weighted means and sums, see
$(REF wmean, mir, stat, descriptive, univariate, means) and
$(REF wsum, mir, stat, descriptive, univariate, sums). These functions and weighted quantiles
take observations before weights. Their normalization and weight requirements
depend on the selected statistic; see each function's documentation.

Import `mir.stat.descriptive.univariate.quantiles` directly, or use
$(MREF mir,stat,descriptive,univariate) for the complete univariate API.

$(SCRIPT inhibitQuickIndex = 1;)

$(DIVC quickindex,
$(BOOKTABLE,
$(TR $(TH Category) $(TH Declarations))
    $(TR $(TD Ordinary quantiles) $(TD
        $(REF median, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF medianInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF medianAssumeSorted, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcMedian, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeMedian, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantile, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcquantile, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcquantileInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeQuantile, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeQuantileInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileInto, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileCopyInto, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileSortFirst, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileSortFirstInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcquantileSortFirst, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcquantileSortFirstInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeQuantileSortFirst, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeQuantileSortFirstInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileSortFirstInto, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileSortFirstCopyInto, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileScratchLength, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF QuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF quantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcQuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeQuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
    ))
    $(TR $(TD Weighted quantiles) $(TD
        $(REF weightedMedian, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedMedianAssumeSorted, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcWeightedMedian, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeWeightedMedian, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcWeightedQuantile, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedQuantileSortFirst, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcWeightedQuantileSortFirst, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeWeightedQuantileSortFirst, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeWeightedQuantile, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedQuantileSortFirstInto, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedQuantileAssumeSortedInto, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedQuantileScratchLength, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF WeightedQuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedQuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles)$(NBSP)
    ))
    $(TR $(TD Measures of spread) $(TD
        $(REF weightedInterquartileRange, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedInterquartileRangeAssumeSorted, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcWeightedInterquartileRange, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeWeightedInterquartileRange, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF interquartileRange, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF interquartileRangeInPlace, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF interquartileRangeAssumeSorted, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcInterquartileRange, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeInterquartileRange, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF weightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcWeightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeWeightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF medianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF rcMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF makeMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles)$(NBSP)
    ))
    $(TR $(TD Algorithm selection) $(TD
        $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles)$(NBSP)
        $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles)$(NBSP)
    ))
))

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall, Ilya Yaroshenko
Copyright: 2022-3 Mir Stat Authors.

Macros:
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
MATHREF_ALT = $(GREF_ALTTEXT mir-algorithm, $(B $(TT $2)), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, ndslice, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T3=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))
+/

module mir.stat.descriptive.univariate.quantiles;

version(mir_stat_test) private import std.typecons: tuple;

public import mir.math.sum: Summation;
private import mir.stat.descriptive.weighting: WeightInterpretation;
import mir.internal.utility: isFloatingPoint;
import mir.math.common: fmamath;
import mir.math.sum: Summator, ResolveSummationType;
import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;
import std.traits: isIterable, isMutable, isIntegral;

import mir.stat.descriptive.univariate.internal.partition: PartitionPivotStrategy;
import mir.stat.descriptive.univariate.internal.types: statType, meanType;
import mir.stat.descriptive.univariate.means: mean, midpoint;

private meanType!F allocatedMedian(F, bool allowModify, QuantileAllocation allocation,
    Allocator, Data)(ref Allocator allocator, scope auto ref Data data)
{
    import std.traits: Unqual;
    import mir.ndslice.topology: flattened;
    scope auto source = quantileSlice(data);
    static if (allowModify)
        return medianInPlace!F(source);
    else
    {
        alias Element = Unqual!(typeof(source).DeepElement);
        if (source.elementCount <= 2)
        {
            assert(source.elementCount > 0, "median: slice must have length greater than zero");
            alias Result = typeof(return);
            static if ((isIntegral!Element || isFloatingPoint!Element) && isFloatingPoint!Result)
            {
                scope auto flat = source.flattened;
                return flat.length == 1 ? cast(Result) flat[0] : medianMidpoint!Result(flat[0], flat[1]);
            }
            else
                return mean!Result(source);
        }
        auto scratch = allocateQuantiles!(Element, allocation)(allocator, source.elementCount);
        static if (allocation == QuantileAllocation.custom)
            scope(exit) releaseQuantiles(allocator, scratch);
        scope auto flat = source.lightScope.flattened;
        scratch.lightScope[] = flat;
        return medianInPlace!F(scratch.lightScope);
    }
}

/++ Compute the median directly from ascending observations without scratch.
Params:
    F = result type promoted as for median, inferred from the observations when omitted
    data = nonempty ascending array, Mir slice in ascending flattened order,
        or indexed Phobos SortedRange with its default ascending predicate
Returns:
    The middle observation for odd lengths or the midpoint of the middle pair for even lengths.
+/
auto medianAssumeSorted(F = void, Data)(scope auto ref Data data)
{
    auto values = sortedQuantileValues(data);
    static if (is(F == void))
        alias Result = meanType!(typeof(values[0]));
    else
        alias Result = meanType!F;
    const n = values.length;
    assert(n > 0, "median: range must not be empty");
    const middle = n / 2;
    if (n % 2)
        return cast(Result) values[middle];
    return medianMidpoint!Result(values[middle - 1], values[middle]);
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    const long[2] ends = [long.min, long.max];
    assert(medianAssumeSorted(ends) == -0.5);
    const int[6] data = [1, 0, 3, 0, 7, 0];
    assert(medianAssumeSorted!real(data[].sliced.stride(2)) == 3);
}

/++ Select the median using the observations as writable workspace.
Selection may rearrange observations in flattened order. A default ascending,
sized random-access Phobos SortedRange is read directly.

Params:
    F = optional type used for mean-type promotion, inferred from data by default
    data = nonempty writable array or Mir slice, or an ascending SortedRange
Returns:
    The middle value for odd lengths or the midpoint of the middle pair for
    even lengths, with the same result type as $(LREF median).
+/
auto medianInPlace(F = void, Data)(scope auto ref Data data)
{
    static if (isPhobosSortedRange!Data)
        return medianAssumeSorted!F(data);
    else
    {
        import mir.ndslice.topology : flattened;

        scope auto values = quantileSlice(data);
        static assert(isMutable!(typeof(values).DeepElement), "medianInPlace requires writable observations");
        static if (is(F == void))
            alias Result = meanType!(typeof(values));
        else
            alias Result = meanType!F;

        scope auto flat = values.flattened;
        const n = flat.length;
        assert(n > 0, "median: slice must have length greater than zero");
        if (n <= 5)
            return smallMedianImpl!Result(flat);

        partitionMedianRanks(flat);
        if (n % 2) return cast(Result)flat[n / 2];
        return medianMidpoint!Result(flat[n / 2 - 1], flat[n / 2]);
    }
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[6] values = [7, 1, 9, 3, 5, 0];
    assert(medianInPlace(values) == 4);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.range : assumeSorted;
    const long[2] ends = [long.min, long.max];
    auto ordered = assumeSorted(ends[]);
    assert(medianInPlace!real(ordered) == -0.5L);
    long[6] values = [long.max, long.min, long.min, long.max, long.max, long.min];
    assert(medianInPlace!real(values) == -0.5L);
    int[3] small = [5, 1, 3];
    assert(medianInPlace(small) == 3);
}

/++
Compute the same statistic as $(LREF rcMedian) using GC-managed scratch.

The result is a scalar and requires no disposal. Statistical conventions,
result types, and input-modification options follow $(LREF rcMedian).
Use $(LREF rcMedian) for reference-counted scratch that is released before
return, or $(LREF makeMedian) for a custom allocator.

Migration: this ordinary name previously used reference-counted scratch.
Call $(LREF rcMedian) to retain that allocation policy and support for
`@nogc` callers. GC scratch can remain allocated until collection.
+/
template median(F, bool allowModify = false)
{
    /// ditto
    meanType!F median(Iterator, size_t N, SliceKind kind)(Slice!(Iterator, N, kind) slice)
    {
        QuantileContext context;
        return allocatedMedian!(F, allowModify, QuantileAllocation.gc)(context, slice.lightScope);
    }

    /++ Read the middle observations of an ascending indexed range without scratch.
    Params:
        data = nonempty Phobos SortedRange with its default ascending predicate
    Returns:
        The middle value for odd length, or the midpoint of the middle pair
        for even length, using the usual median result type.
    +/
    auto median(Data)(scope auto ref Data data)
        if (isPhobosSortedRange!Data)
    {
        return medianAssumeSorted!F(data);
    }
}

/// ditto
template median(bool allowModify = false)
{
    import core.lifetime: move;
    import mir.primitives: DeepElementType;

    /// ditto
    meanType!(Slice!(Iterator, N, kind))
        median(Iterator, size_t N, SliceKind kind)(Slice!(Iterator, N, kind) slice)
    {
        static assert (!allowModify ||
                       isMutable!(DeepElementType!(Slice!(Iterator, N, kind))),
                           "allowModify must be false or the input must be mutable");
        alias F = typeof(return);
        return .median!(F, allowModify)(slice.move);
    }

    /// ditto
    auto median(Data)(scope auto ref Data data)
        if (isPhobosSortedRange!Data)
    {
        return medianAssumeSorted(data);
    }
}

/++
Params:
    ar = array
+/
meanType!(T[]) median(T)(scope const T[] ar...)
{
    import mir.ndslice.slice: sliced;

    alias F = typeof(return);
    return median!(F, false)(ar.sliced);
}

/++
Params:
    sliceLike = type that satisfies `isConvertibleToSlice!T && !isSlice!T`
+/
auto median(T)(T sliceLike)
    if (isConvertibleToSlice!T && !isSlice!T)
{
    import mir.ndslice.slice: toSlice;
    return median(sliceLike.toSlice);
}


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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto frequencyMedian(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return frequencyQuantile!F(rows, 0.5);
    }
}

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
            borrowed with $(LREF assumeWeightedSorted)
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto frequencyMedianAssumeSorted(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return frequencyQuantileAssumeSorted!F(rows, 0.5);
    }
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
    rows = aligned observations and relative weights borrowed with $(LREF assumeWeightedSorted).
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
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
            borrowed with $(LREF assumeWeightedSorted)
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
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
        rows = ordered observations and aligned weights borrowed with $(LREF assumeWeightedSorted)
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

/++ Compute a quantile spread using the observations as writable workspace.
Selection may rearrange observations in flattened order. A default ascending,
sized random-access Phobos SortedRange is read directly.

Params:
    F = optional type for deriving the result type, inferred from the observations by default
    algorithm = quantile estimator, default type7; string names are also accepted
+/
template interquartileRangeInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
{
    /++
    Params:
        data = writable array or Mir slice, or an ascending SortedRange, with at least two observations
        probabilities = optional lower bound, or lower and upper bounds in [0, 1].
            Defaults to 0.25 and 0.75. A single bound selects its complement as the upper bound.
    Returns:
        The upper quantile minus the lower quantile, with the same result type as $(LREF interquartileRange).
    +/
    @fmamath auto interquartileRangeInPlace(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
        if (P.length <= 2)
    {
        static if (isPhobosSortedRange!Data)
        {
            static if (is(F == void))
                return interquartileRangeAssumeSorted!algorithm(data, probabilities);
            else
                return interquartileRangeAssumeSorted!(F, algorithm)(data, probabilities);
        }
        else static if (P.length == 0)
            return .interquartileRangeInPlace!(F, algorithm)(data, 0.25, 0.75);
        else static if (P.length == 1)
            return .interquartileRangeInPlace!(F, algorithm)(data, probabilities[0], 1 - probabilities[0]);
        else
        {
            import mir.ndslice.slice : IteratorOf;
            import mir.ndslice.topology : flattened;
            import std.traits : isPointer, Unqual;
            scope auto source = quantileSlice(data);
            scope auto workspace = source.flattened;
            alias Element = Unqual!(typeof(source).DeepElement);
            static if (is(F == void))
                alias Result = quantileType!(typeof(source), algorithm);
            else
                alias Result = quantileType!(F, algorithm);

            static if (isHarrellDavis!algorithm)
            {
                import mir.ndslice.sorting : sort;
                sort(workspace);
                return interquartileRangeAssumeSorted!(Result, algorithm)(workspace, probabilities);
            }
            else
            {
                static if ((isIntegral!Element || isFloatingPoint!Element) &&
                           isPointer!(IteratorOf!(typeof(workspace))) &&
                           (isIntegral!(P[0]) || isFloatingPoint!(P[0])) &&
                           (isIntegral!(P[1]) || isFloatingPoint!(P[1])))
                {
                    if (workspace.length >= 1024 && centralSymmetricQuantilePair(probabilities))
                    {
                        ulong[4] ranks;
                        return preparedQuantileSpread!(Result, algorithm, false, true)(
                            workspace, probabilities, ranks[]);
                    }
                }
                return preparedQuantileSpread!(Result, algorithm, false)(workspace, probabilities, null);
            }
        }
    }
}

/// ditto
template interquartileRangeInPlace(QuantileAlgo algorithm)
{
    alias interquartileRangeInPlace = .interquartileRangeInPlace!(void, algorithm);
}

/// ditto
template interquartileRangeInPlace(F, string algorithm)
{
    alias interquartileRangeInPlace = .interquartileRangeInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template interquartileRangeInPlace(string algorithm)
{
    alias interquartileRangeInPlace = .interquartileRangeInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[5] values = [4, 0, 3, 1, 2];
    assert(interquartileRangeInPlace(values) == 2);
    assert(interquartileRangeInPlace!(float, "type7")(values, 0.125) == 3.0f);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.range : assumeSorted;
    const long[3] values = [long.max - 5, long.max - 2, long.max];
    auto ordered = assumeSorted(values[]);
    assert(interquartileRangeInPlace!(QuantileAlgo.type7)(ordered, 0.0, 1.0) == 5);
    long[3] workspace = [values[1], values[2], values[0]];
    assert(interquartileRangeInPlace!"type1"(workspace, 1.0, 0.0) == -5);
}

/++
Compute the same statistic as $(LREF rcInterquartileRange) using GC-managed scratch.

The result is a scalar and requires no disposal. Statistical conventions,
result types, and input-modification options follow $(LREF rcInterquartileRange).
Use $(LREF rcInterquartileRange) for reference-counted scratch that is released before
return, or $(LREF makeInterquartileRange) for a custom allocator.

Migration: this ordinary name previously used reference-counted scratch.
Call $(LREF rcInterquartileRange) to retain that allocation policy and support for
`@nogc` callers. GC scratch can remain allocated until collection.
+/
template interquartileRange(F, QuantileAlgo quantileAlgo = QuantileAlgo.type7,
                            bool allowModifySlice = false)
{
    import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;

    /++
    Params:
        slice = slice
    +/
    @fmamath quantileType!(F, quantileAlgo) interquartileRange(
        Iterator, size_t N, SliceKind kind)(
            Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return quantileSpread!(FF, quantileAlgo, allowModifySlice, QuantileAllocation.gc)(slice.move, 0.25, 0.75);
    }

    /++
    Params:
        slice = slice
        lo = low value
    +/
    @fmamath quantileType!(F, quantileAlgo) interquartileRange(
        Iterator, size_t N, SliceKind kind, P)(
            Slice!(Iterator, N, kind) slice,
            P lo)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return quantileSpread!(FF, quantileAlgo, allowModifySlice, QuantileAllocation.gc)(slice.move, lo, 1 - lo);
    }

    /++
    Params:
        slice = slice
        lo = low value
        hi = high value
    +/
    @fmamath quantileType!(F, quantileAlgo) interquartileRange(
        Iterator, size_t N, SliceKind kind, P, Q)(
            Slice!(Iterator, N, kind) slice,
            P lo,
            Q hi)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return quantileSpread!(FF, quantileAlgo, allowModifySlice, QuantileAllocation.gc)(slice.move, lo, hi);
    }

    /++
    Params:
        array = array
    +/
    @fmamath quantileType!(F[], quantileAlgo) interquartileRange(scope F[] array...)
    {
        import mir.ndslice.slice: sliced;

        alias FF = typeof(return);
        return .interquartileRange!(FF, quantileAlgo, allowModifySlice)(array.sliced);
    }

    /// ditto
    @fmamath auto interquartileRange(SliceLike)(SliceLike x)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return .interquartileRange!(F, quantileAlgo, allowModifySlice)(x.toSlice);
    }

    /++ Compute a spread directly from an ascending range.
    Indexed reads must be callable from $(D @safe pure nothrow @nogc) code.
    Params:
        data = Phobos SortedRange with the default ascending predicate and at least two observations
        probabilities = optional lower bound, or lower and upper bounds in [0, 1].
            The defaults are 0.25 and 0.75. A single bound selects its complement as the upper bound.
    Returns:
        The upper quantile minus the lower quantile, using the usual IQR result type.
    +/
    @fmamath auto interquartileRange(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
        if (isPhobosSortedRange!Data && P.length <= 2)
    {
        return interquartileRangeAssumeSorted!(F, quantileAlgo)(data, probabilities);
    }
}

/// ditto
template interquartileRange(QuantileAlgo quantileAlgo = QuantileAlgo.type7,
                            bool allowModifySlice = false)
{
    import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;

    /// ditto
    @fmamath quantileType!(Slice!(Iterator), quantileAlgo)
        interquartileRange(Iterator, size_t N, SliceKind kind)(
            Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;

        alias F = typeof(return);
        return .interquartileRange!(F, quantileAlgo, allowModifySlice)(slice.move);
    }

    /// ditto
    @fmamath quantileType!(Slice!(Iterator), quantileAlgo)
        interquartileRange(Iterator, size_t N, SliceKind kind, F)(
            Slice!(Iterator, N, kind) slice,
            F lo)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return .interquartileRange!(FF, quantileAlgo, allowModifySlice)(slice.move, lo);
    }

    /// ditto
    @fmamath quantileType!(Slice!(Iterator), quantileAlgo)
        interquartileRange(Iterator, size_t N, SliceKind kind, F)(
            Slice!(Iterator, N, kind) slice,
            F lo,
            F hi)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return .interquartileRange!(FF, quantileAlgo, allowModifySlice)(slice.move, lo, hi);
    }

    /// ditto
    @fmamath quantileType!(T[], quantileAlgo)
        interquartileRange(T)(scope T[] array...)
        if (!isPhobosSortedRange!T)
    {
        import core.lifetime: move;

        alias F = typeof(return);
        return .interquartileRange!(F, quantileAlgo, allowModifySlice)(array);
    }

    /// ditto
    @fmamath auto interquartileRange(SliceLike)(SliceLike x)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        alias F = quantileType!(typeof(x.toSlice), quantileAlgo);
        return .interquartileRange!(F, quantileAlgo, allowModifySlice)(x);
    }

    /// ditto
    @fmamath auto interquartileRange(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
        if (isPhobosSortedRange!Data && P.length <= 2)
    {
        return interquartileRangeAssumeSorted!quantileAlgo(data, probabilities);
    }
}

/// ditto
template interquartileRange(F, string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias interquartileRange = .interquartileRange!(F, QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
}

/// ditto
template interquartileRange(string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias interquartileRange = .interquartileRange!(QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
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

/++
Compute the same statistic as $(LREF rcMedianAbsoluteDeviation) using GC-managed scratch.

The result is a scalar and requires no disposal. Statistical conventions,
result types, and input-modification options follow $(LREF rcMedianAbsoluteDeviation).
Use $(LREF rcMedianAbsoluteDeviation) for reference-counted scratch that is released before
return, or $(LREF makeMedianAbsoluteDeviation) for a custom allocator.

Migration: this ordinary name previously used reference-counted scratch.
Call $(LREF rcMedianAbsoluteDeviation) to retain that allocation policy and support for
`@nogc` callers. GC scratch can remain allocated until collection.
+/
template medianAbsoluteDeviation(F)
{
    /++
    Params:
        slice = slice
    +/
    @fmamath meanType!F medianAbsoluteDeviation(Iterator, size_t N, SliceKind kind)(
            Slice!(Iterator, N, kind) slice)
    {
        QuantileContext context;
        return allocatedMAD!(F, QuantileAllocation.gc)(context, slice.lightScope);
    }
}

/// ditto
@fmamath meanType!(Slice!(Iterator, N, kind))
    medianAbsoluteDeviation(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice)
{
    import core.lifetime: move;

    alias F = typeof(return);
    return medianAbsoluteDeviation!F(slice.move);
}

/// ditto
@fmamath meanType!(T[]) medianAbsoluteDeviation(T)(scope const T[] ar...)
{
    import mir.ndslice.slice: sliced;

    alias G = typeof(return);
    return medianAbsoluteDeviation!G(ar.sliced);
}

/// ditto
@fmamath auto medianAbsoluteDeviation(SliceLike)(SliceLike x)
    if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
{
    import mir.ndslice.slice: toSlice;
    return medianAbsoluteDeviation(x.toSlice);
}

/++
Computes the median of `slice`.

For an odd number of observations, this is the middle sorted observation;
for an even number, it is the average of the two middle observations.
For at least two observations, this agrees mathematically with the type 2
or type 7 quantile at probability 0.5. The dedicated median implementation
uses selection and small-input fast paths. For observations
with unequal weights, see $(LREF weightedMedian).

By default, if `F` is not floating point type or complex type, then the result
will have a `double` type if `F` is implicitly convertible to a floating point
type or a type for which `isComplex!F` is true.

Can also pass a boolean variable, `allowModify`, that allows the input slice to
be modified. By default, a reference-counted copy is made.

Params:
    F = output type
    allowModify = Allows the input slice to be modified, default is false
Returns:
    the median of the slice

See_also:
    $(REF mean, mir, stat, descriptive, univariate, means)
+/
template rcMedian(F, bool allowModify = false)
{
    import std.traits: Unqual;

    /++
    Params:
        slice = slice
    +/
    @nogc
    meanType!F rcMedian(Iterator, size_t N, SliceKind kind)(Slice!(Iterator, N, kind) slice)
    {
        static if (allowModify)
            return medianInPlace!F(slice);
        else
        {
            import mir.ndslice.topology: as, flattened;
            alias G = typeof(return);
            const len = slice.elementCount;
            assert(len > 0, "median: slice must have length greater than zero");
            import mir.ndslice.allocation: rcslice;

            if (len > 2) {
                auto view = slice.lightScope;
                auto val = view.as!(Unqual!(slice.DeepElement)).rcslice;
                auto temp = val.lightScope.flattened;
                return medianInPlace!G(temp);
            } else {
                import std.traits: isIntegral;
                static if ((isIntegral!(slice.DeepElement) ||
                            isFloatingPoint!(slice.DeepElement)) && isFloatingPoint!G) {
                    // Retain integral endpoints until averaging; converting
                    // them independently can lose cancellation at the midpoint.
                    auto flat = slice.flattened;
                    return len == 1 ? cast(G) flat[0] : medianMidpoint!G(flat[0], flat[1]);
                } else {
                    return mean!G(slice);
                }
            }
        }
    }

    /++ Read the middle observations of an ascending indexed range without scratch.
    Params:
        data = nonempty Phobos SortedRange with its default ascending predicate
    Returns:
        The middle value for odd length, or the midpoint of the middle pair
        for even length, using the usual median result type.
    +/
    auto rcMedian(Data)(scope auto ref Data data)
        if (isPhobosSortedRange!Data)
    {
        return medianAssumeSorted!F(data);
    }
}

/// ditto
template rcMedian(bool allowModify = false)
{
    import core.lifetime: move;
    import mir.primitives: DeepElementType;

    /// ditto
    meanType!(Slice!(Iterator, N, kind))
        rcMedian(Iterator, size_t N, SliceKind kind)(Slice!(Iterator, N, kind) slice)
    {
        static assert (!allowModify ||
                       isMutable!(DeepElementType!(Slice!(Iterator, N, kind))),
                           "allowModify must be false or the input must be mutable");
        alias F = typeof(return);
        return .rcMedian!(F, allowModify)(slice.move);
    }

    /// ditto
    auto rcMedian(Data)(scope auto ref Data data)
        if (isPhobosSortedRange!Data)
    {
        return medianAssumeSorted(data);
    }
}

/++
Params:
    ar = array
+/
meanType!(T[]) rcMedian(T)(scope const T[] ar...)
{
    import mir.ndslice.slice: sliced;

    alias F = typeof(return);
    return rcMedian!(F, false)(ar.sliced);
}

/++
Params:
    sliceLike = type that satisfies `isConvertibleToSlice!T && !isSlice!T`
+/
auto rcMedian(T)(T sliceLike)
    if (isConvertibleToSlice!T && !isSlice!T)
{
    import mir.ndslice.slice: toSlice;
    return rcMedian(sliceLike.toSlice);
}

/// Median of vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;

    auto x0 = [9.0, 1, 0, 2, 3, 4, 6, 8, 7, 10, 5].sliced;
    assert(x0.rcMedian == 5);

    auto x1 = [9.0, 1, 0, 2, 3, 4, 6, 8, 7, 10].sliced;
    assert(x1.rcMedian == 5);
}

/// Median of dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    auto x0 = [9.0, 1, 0, 2, 3, 4, 6, 8, 7, 10, 5];
    assert(x0.rcMedian == 5);

    auto x1 = [9.0, 1, 0, 2, 3, 4, 6, 8, 7, 10];
    assert(x1.rcMedian == 5);
}

/// Median of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.ndslice.fuse: fuse;

    auto x0 = [
        [9.0, 1, 0, 2,  3],
        [4.0, 6, 8, 7, 10]
    ].fuse;

    assert(x0.rcMedian == 5);
}

/// Row median of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: alongDim, byDim, map;

    auto x = [
        [0.0, 1.0, 1.5, 2.0, 3.5, 4.25],
        [2.0, 7.5, 5.0, 1.0, 1.5, 0.0]
    ].fuse;

    auto result = [1.75, 1.75].sliced;

    // Use byDim or alongDim with map to compute median of row/column.
    assert(x.byDim!0.map!rcMedian.all!approxEqual(result));
    assert(x.alongDim!1.map!rcMedian.all!approxEqual(result));
}

/// Can allow original slice to be modified or set output type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;

    auto x0 = [9.0, 1, 0, 2, 3, 4, 6, 8, 7, 10, 5].sliced;
    assert(x0.rcMedian!true == 5);

    auto x1 = [9, 1, 0, 2, 3, 4, 6, 8, 7, 10].sliced;
    assert(x1.rcMedian!(float, true) == 5);
}

/// Arbitrary median
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    assert(rcMedian(0, 1, 2, 3, 4) == 2);
}

// @nogc test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;

    static immutable x = [9.0, 1, 0, 2, 3];
    assert(x.sliced.rcMedian == 2);
}

// withAsSlice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static immutable a = [9.0, 1, 0, 2, 3, 4, 6, 8, 7, 10, 5];

    auto x = RCArray!double(11);
    foreach(i, ref e; x)
        e = a[i];

    assert(x.rcMedian.approxEqual(5));
}

/++
For integral slices, can pass output type as template parameter to ensure output
type is correct
+/
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;

    auto x = [9, 1, 0, 2, 3, 4, 6, 8, 7, 10].sliced;
    assert(x.rcMedian!float == 5f);

    auto y = x.rcMedian;
    assert(y == 5.0);
    static assert(is(typeof(y) == double));
}

// additional logic tests
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3, 3, 2, 0, 2, 0].sliced;
    assert(x.rcMedian!float.approxEqual(2));

    x[] = [2, 2, 4, 0, 4, 3];
    assert(x.rcMedian!float.approxEqual(2.5));
    x[] = [1, 4, 5, 4, 4, 3];
    assert(x.rcMedian!float.approxEqual(4));
    x[] = [1, 5, 3, 5, 2, 2];
    assert(x.rcMedian!float.approxEqual(2.5));
    x[] = [4, 3, 2, 1, 4, 5];
    assert(x.rcMedian!float.approxEqual(3.5));
    x[] = [4, 5, 3, 5, 5, 4];
    assert(x.rcMedian!float.approxEqual(4.5));
    x[] = [3, 3, 3, 0, 0, 1];
    assert(x.rcMedian!float.approxEqual(2));
    x[] = [4, 2, 2, 1, 2, 5];
    assert(x.rcMedian!float.approxEqual(2));
    x[] = [2, 3, 1, 4, 5, 5];
    assert(x.rcMedian!float.approxEqual(3.5));
    x[] = [1, 1, 4, 5, 5, 5];
    assert(x.rcMedian!float.approxEqual(4.5));
    x[] = [2, 4, 0, 5, 1, 0];
    assert(x.rcMedian!float.approxEqual(1.5));
    x[] = [3, 5, 2, 5, 4, 2];
    assert(x.rcMedian!float.approxEqual(3.5));
    x[] = [3, 5, 4, 1, 4, 3];
    assert(x.rcMedian!float.approxEqual(3.5));
    x[] = [4, 2, 0, 3, 1, 3];
    assert(x.rcMedian!float.approxEqual(2.5));
    x[] = [100, 4, 5, 0, 5, 1];
    assert(x.rcMedian!float.approxEqual(4.5));
    x[] = [100, 5, 4, 0, 5, 1];
    assert(x.rcMedian!float.approxEqual(4.5));
    x[] = [100, 5, 4, 0, 1, 5];
    assert(x.rcMedian!float.approxEqual(4.5));
    x[] = [4, 5, 100, 1, 5, 0];
    assert(x.rcMedian!float.approxEqual(4.5));
    x[] = [0, 1, 2, 2, 3, 4];
    assert(x.rcMedian!float.approxEqual(2));
    x[] = [0, 2, 2, 3, 4, 5];
    assert(x.rcMedian!float.approxEqual(2.5));
}

// smallMedianImpl tests
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x0 = [9.0, 1, 0, 2, 3].sliced;
    assert(x0.rcMedian.approxEqual(2));

    auto x1 = [9.0, 1, 0, 2].sliced;
    assert(x1.rcMedian.approxEqual(1.5));

    auto x2 = [9.0, 0, 1].sliced;
    assert(x2.rcMedian.approxEqual(1));

    auto x3 = [1.0, 0].sliced;
    assert(x3.rcMedian.approxEqual(0.5));

    auto x4 = [1.0].sliced;
    assert(x4.rcMedian.approxEqual(1));
}

// Check issue #328 fixed
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.topology: iota;

    auto x = iota(18);
    auto y = rcMedian(x);
    assert(y == 8.5);
}

// The upper middle rank partitions off all candidates for the lower one.
private void partitionMedianRanks(S)(scope S flat)
{
    import mir.ndslice.sorting : partitionAt;
    const half = flat.length / 2;
    partitionAt(flat, half);
    if (flat.length % 2 == 0)
        partitionAt(flat[0 .. half], half - 1);
}

// Preserve generic median arithmetic for types outside the scalar midpoint API.
private F medianMidpoint(F, T)(T a, T b)
{
    static if ((isIntegral!T || isFloatingPoint!T) && isFloatingPoint!F)
        return midpoint!F(a, b);
    else
        return cast(F)(a + b) / cast(F) 2;
}

private pure @trusted nothrow @nogc
F smallMedianImpl(F, Iterator)(Slice!Iterator slice)
{
    size_t n = slice.elementCount;

    assert(n > 0, "smallMedianImpl: slice must have elementCount greater than 0");
    assert(n <= 5, "smallMedianImpl: slice must have elementCount of 5 or less");

    import mir.functional: naryFun;
    import mir.ndslice.sorting: medianOf;
    import mir.utility: swapStars;

    auto sliceI0 = slice._iterator;

    if (n == 1) {
        return cast(F) *sliceI0;
    }

    auto sliceI1 = sliceI0;
    ++sliceI1;

    if (n > 2) {
        auto sliceI2 = sliceI1;
        ++sliceI2;
        alias less = naryFun!("a < b");

        if (n == 3) {
            medianOf!less(sliceI0, sliceI1, sliceI2);
            return cast(F) *sliceI1;
        } else {
            auto sliceI3 = sliceI2;
            ++sliceI3;
            if (n == 4) {
                // Put min in slice[0], lower median in slice[1]
                medianOf!less(sliceI0, sliceI1, sliceI2, sliceI3);
                // Ensure slice[2] < slice[3]
                medianOf!less(sliceI2, sliceI3);
                return medianMidpoint!F(*sliceI1, *sliceI2);
            } else {
                auto sliceI4 = sliceI3;
                ++sliceI4;
                medianOf!less(sliceI0, sliceI1, sliceI2, sliceI3, sliceI4);
                return cast(F) *sliceI2;
            }
        }
    } else {
        return medianMidpoint!F(*sliceI0, *sliceI1);
    }
}

// smallMedianImpl tests
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x0 = [9.0, 1, 0, 2, 3].sliced;
    assert(x0.smallMedianImpl!double.approxEqual(2));

    auto x1 = [9.0, 1, 0, 2].sliced;
    assert(x1.smallMedianImpl!double.approxEqual(1.5));

    auto x2 = [9.0, 0, 1].sliced;
    assert(x2.smallMedianImpl!double.approxEqual(1));

    auto x3 = [1.0, 0].sliced;
    assert(x3.smallMedianImpl!double.approxEqual(0.5));

    auto x4 = [1.0].sliced;
    assert(x4.smallMedianImpl!double.approxEqual(1));

    auto x5 = [2.0, 1, 0, 9].sliced;
    assert(x5.smallMedianImpl!double.approxEqual(1.5));

    auto x6 = [1.0, 2, 0, 9].sliced;
    assert(x6.smallMedianImpl!double.approxEqual(1.5));

    auto x7 = [1.0, 0, 9, 2].sliced;
    assert(x7.smallMedianImpl!double.approxEqual(1.5));
}

// Cover the short, small-sort, and partitioned median paths separately from
// quantile interpolation: all must average the selected pair consistently.
version(mir_stat_test)
private @safe pure nothrow @nogc void testFloatingMedianMidpoints(T)()
{
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;

    T[8] storage;
    const T tiny = T.min_normal * T.epsilon;
    foreach (n; [1, 2, 3, 4, 5, 6, 8]) {
        auto values = storage[0 .. n];
        foreach (value; [T.max, -T.max, tiny, -tiny, T.infinity, -T.infinity]) {
            values[] = value;
            assert(rcMedian(values.sliced) == value);
            assert(rcMedian!true(values.sliced) == value);
        }
        foreach (i, ref value; values)
            value = cast(T)(n - 1 - i);
        assert(rcMedian(values.sliced) == cast(T)(n - 1) / 2);
        // The default overload must leave the input unchanged.
        foreach (i, value; values)
            assert(value == cast(T)(n - 1 - i));
        assert(rcMedian!true(values.sliced) == cast(T)(n - 1) / 2);
    }
    T[2] extremes = [-T.max, T.max];
    assert(rcMedian(extremes[].sliced) == 0);
    assert(rcMedian!true(extremes[].sliced) == 0);
    T[2] zeros = [-T(0.0), -T(0.0)];
    assert(rcMedian(zeros[].sliced) is -T(0.0));
    zeros[1] = T(0.0);
    assert(rcMedian(zeros[].sliced) is T(0.0));
    T[2] infinities = [-T.infinity, T.infinity];
    assert(rcMedian(infinities[].sliced).isNaN);
    assert(rcMedian!true(infinities[].sliced).isNaN);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    testFloatingMedianMidpoints!float();
    testFloatingMedianMidpoints!double();
    testFloatingMedianMidpoints!real();
}

// Integral addition must not wrap before conversion to the result type.
version(mir_stat_test)
private @safe pure nothrow @nogc void testIntegralMedianMidpoints(T)()
{
    import mir.ndslice.slice: sliced;

    T[6] storage;
    foreach (n; [2, 4, 6]) {
        auto values = storage[0 .. n];
        foreach (value; [T.min, T.max]) {
            values[] = value;
            assert(rcMedian(values.sliced) == cast(double) value);
            assert(rcMedian!true(values.sliced) == cast(double) value);
        }
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;

    testIntegralMedianMidpoints!int();
    testIntegralMedianMidpoints!uint();
    testIntegralMedianMidpoints!long();
    testIntegralMedianMidpoints!ulong();

    long[6] storage;
    foreach (n; [2, 4, 6]) {
        auto values = storage[0 .. n];
        values[0 .. n / 2] = long.min;
        values[n / 2 .. $] = long.max;
        assert(rcMedian(values.sliced) == -0.5);
        assert(rcMedian!true(values.sliced) == -0.5);
    }
    int[4] equal = [int.max, int.max, int.max, int.max];
    assert(rcMedian!float(equal[].sliced) == cast(float) int.max);
    assert(rcMedianAbsoluteDeviation(equal[].sliced) == 0);
}

// The exact median is half a unit above a float rounding boundary.
version(mir_stat_test) @safe unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: nextUp;
    enum ulong halfway = (1UL << 63) + (1UL << 39);
    ulong[4] values = [0, halfway, halfway + 1, ulong.max];
    const expected = nextUp(0x1p63f);
    assert(median!float(values[1 .. 3].sliced) == expected);
    assert(medianAssumeSorted!float(values[]) == expected);
    auto table = quantileTable(values);
    assert(table.median!float() == expected);
    assert(medianInPlace!float(values[]) == expected);
}

// The short no-copy path retains qualifiers, layouts, and generic conversion.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;

    const double[2] values = [double.max, double.max];
    assert(rcMedian(values[].sliced(1, 2).universal) == double.max);
    const double[1] single = [3];
    assert(rcMedian(single[].sliced) == 3);

    struct Wrapper {
        double value;
        alias value this;
    }
    Wrapper[4] wrapped = [Wrapper(1), Wrapper(3), Wrapper(2), Wrapper(4)];
    assert(rcMedian(wrapped[].sliced) == 2.5);
    assert(rcMedian(wrapped[0 .. 2].sliced) == 2);
}

/++
Algorithms used to calculate the quantile of an input `x` at probability `p`.

Types 1 through 9 are the Hyndman-Fan estimators provided by R's `quantile` function.

Ordinary quantiles support all eleven estimators and default to type7.
Frequency quantiles support all eleven estimators and default to type7.
Relative quantiles support types 1 through 9 and both Harrell-Davis estimators,
and default to type1. Choose the function according to what the weights represent.

To migrate from `WeightedQuantileAlgo`, use `QuantileAlgo.type1` for
`inverseCDF` and `QuantileAlgo.type2` for `averagedInverseCDF`. The other
weighted estimator names carry over to `QuantileAlgo`.

Frequency counts must be finite nonnegative whole numbers, with a positive total
N no larger than the smaller of ulong.max and 2^^real.mant_dig. This keeps every
cumulative count exact in the working precision. Zero counts are ignored. Invalid
counts and excessive totals are rejected with assertions. Splitting or combining
identical observations preserves the represented sample; multiplying every count
can change the quantiles. For larger totals, compensated rank arithmetic preserves
interpolation fractions ordinary multiplication can lose; the precision of real
determines the switch. Rank rounding can still affect fractions close to zero.

The Hyndman-Fan sample quantiles are defined as weighted averages of consecutive order
statistics. For each `quantileAlgo`, the sample quantile is given by
(using R's 1-based indexing notation):

    (1 - `gamma`) * `x$(SUBSCRIPT j)` + `gamma` * `x$(SUBSCRIPT j + 1)`


where `x$(SUBSCRIPT j)` is the `j`th order statistic. `gamma` is a function of
`j = floor(np + m)` and `g = np + m - j` where `n` is the sample size, `p` is
the probability, and `m` is a constant determined by the quantile type.

$(BOOKTABLE ,
    $(TR
        $(TH Type)
        $(TH m)
        $(TH gamma)
    )
    $(LEADINGROWN 3, Discontinuous sample quantile)
    $(T3 type1, 0, 0 if `g = 0` and 1 otherwise.)
    $(T3 type2, 0, 0.5 if `g = 0` and 1 otherwise.)
    $(T3 type3, -0.5, 0 if `g = 0` and `j` is even and 1 otherwise.)
    $(LEADINGROWN 3, Continuous sample quantile)
    $(T3 type4, 0, `gamma = g`)
    $(T3 type5, 0.5, `gamma = g`)
    $(T3 type6, `p`, `gamma = g`)
    $(T3 type7, `1 - p`, `gamma = g`)
    $(T3 type8, `(p + 1) / 3`, `gamma = g`)
    $(T3 type9, `p / 4 + 3 / 8`, `gamma = g`)
)

References:
    Hyndman, R. J. and Fan, Y. (1996) Sample quantiles in statistical packages, American Statistician 50, 361--365. 10.2307/2684934.

See_also:
    $(LINK2 https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/quantile, quantile)
+/
enum QuantileAlgo {
    /++
    $(H4 Discontinuous sample quantile)

    Inverse of empirical distribution function.

    For a sample of length n, discontinuities use the represented value of
    rank/n, calculated in the probability type promoted to at least double.
    At a discontinuity, select the lower observation; immediately above it,
    select the next observation. Comparing probabilities directly avoids
    treating neighboring probabilities as ties when n*p rounds to an integer.

    $(H4 Weighted quantiles)

    Inverse weighted empirical cumulative distribution function.

    Use this to select an observed outcome at a cumulative probability threshold.
    For example, after reweighting simulated outcomes, the 90th percentile is
    the smallest outcome at or below which at least 90 percent of the weight
    lies. This is the default when the weighted empirical distribution itself
    is the object of interest and no interpolation is wanted.

    After ignoring zero weights, sort observations by value. For probability
    $(TT 0 < p <= 1), return the smallest observed value whose cumulative weight
    divided by the total weight is at least $(TT p). At $(TT p = 0), return the
    smallest positive-weight observation. At $(TT p = 1), return the largest.

    Compare each cumulative boundary in the probability type promoted to at
    least double. If neighboring distinct outcomes have the same represented
    boundary, compare their cumulative ratios in $(TT real).
    No interpolation is performed. Equal values contribute their combined mass.
    With equal positive weights this corresponds mathematically to
    $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)), not the type7 default of $(LREF quantile).
    Quantiles can jump when a probability crosses a cumulative-weight boundary.
    +/
    type1,
    /++
    Find the first order statistic whose represented rank/n reaches p.
    For interior probabilities, average it with the following observation if
    p * (1 + 4 * epsilon) reaches the same boundary. The comparison uses
    the probability type promoted to at least double, including its epsilon.
    For ten observations and a double probability, both 0.1 and its immediate
    predecessor average the first two observations. Its successor selects the second.

    $(H4 Weighted quantiles)

    Inverse weighted empirical CDF with averaging at cumulative boundaries.

    Use this when an empirical quantile should use the midpoint if the requested
    probability falls exactly between two distinct outcomes. For example, when
    half the total weight belongs to values at or below 0 and the next observed
    value is 10, this convention gives a median of 5. Outside the boundary
    tolerance it selects an observed value.

    Treat equal observations as one value with their combined weight. As with
    $(LREF type1), select the first value whose cumulative weight reaches
    the requested probability after division by total weight. If that probability
    matches the normalized cumulative boundary through that entire group,
    average that value and the next distinct value.
    Otherwise return the selected value. Zero-weight rows are ignored.

    For equal positive weights this agrees mathematically with
    $(LINK2 #.QuantileAlgo.type2, $(D QuantileAlgo.type2)). For example, the median of equally weighted
    [0,10] is 5. A boundary inside a group of equal values does not trigger
    averaging with the next distinct value. This estimator remains discontinuous
    when probabilities or weights cross a cumulative-weight boundary.

    p=0 and p=1 return the positive-weight minimum and maximum. Isolated
    boundaries use the ordinary type 2 comparison in the probability type
    promoted to at least double. If neighboring distinct
    outcomes have the same represented boundary in that precision, use their
    $(TT real) cumulative ratios and average only at equality. Integral observations infer
    double output; floating observations retain their type. Explicit output
    types must be floating-point. No effective sample size is used.
    +/
    type2,
    /++
    SAS definition: nearest even order statistic.

    Switch between one-based ranks k and k+1 at the represented probability
    (k+0.5)/n, calculated in the probability type promoted to at least double.
    At that boundary, select the observation with the even one-based rank.
    Probabilities immediately below or above select rank k or k+1,
    respectively. If several half ranks round to the same probability,
    round the exact product of n and p to the nearest rank, with ties to even.
    Clamp to the first and last observations at the endpoints.

    Mir compares the probability directly with the represented boundary to
    keep the result monotonic. R's default rank tolerance can give a different
    result just below a boundary. For observations 1 through 10, Mir selects
    2 just below and exactly at p = 0.25, then 3 just above it.

    With unequal relative weights, round the weighted fractional rank to the
    nearest one-based rank. The transition from k to k+1 is halfway between
    their normalized cumulative weights. An exact tie selects the even rank.
    Zero-weight rows are omitted. Equal positive weights use the ordinary
    represented boundaries above. The inferred result has the observation type.
    +/
    type3,
    /++
    $(H4 Continuous sample quantile)

    Linear interpolation of the empirical cdf. With relative weights use
    $(TT h = nEff*p) in the effective-size window of $(LREF weightedQuantile).
    +/
    type4,
    /++
    A piece-wise linear function where the knots are the values midway through
    the steps of the empirical cdf. Popular amongst hydrologists. With relative
    weights use $(TT h = nEff*p + 1/2) in the window of $(LREF weightedQuantile).
    +/
    type5,
    /++
    Used by Minitab and by SPSS. With relative weights use
    $(TT h = (nEff + 1)*p) in the window of $(LREF weightedQuantile).
    +/
    type6,
    /++
    This is used by S and is the default for R.

    $(H4 Weighted quantiles)

    Type 7 interpolation for relative weights or occurrence counts.

    With relative weights, use Akinshin's effective-size uniform interval as follows.

    Use this for probability or importance weights when ordinary type 7 is the
    desired equal-weight convention. For example, simulated outcomes can start
    with equal weights and later be reweighted to represent another scenario.
    This provides interpolation using arithmetic interval overlaps, without the
    beta-function evaluations required by Harrell-Davis. For weights recording
    how many times each outcome occurred, use $(LREF frequencyQuantile).

    Compute $(TT nEff = (sum w)^2 / sum(w^2)) from the original positive-weight
    rows. Set $(TT h = (nEff - 1)*p + 1), clamped to [1, nEff]. Each sorted
    observation receives its normalized cumulative-weight interval's overlap
    with $(TT [(h-1)/nEff, h/nEff]), divided by the width $(TT 1/nEff).
    The estimate is the sum of these coefficients times observations.

    Equal weights recover $(LINK2 #.QuantileAlgo.type7, $(D QuantileAlgo.type7)). Unequal weights can
    give contributions from more than two observations. This definition uses
    probability weights, not replication counts. Rescaling all weights has no
    mathematical effect, while splitting a row can change nEff and the result.
    Zero-weight rows are ignored; interior estimates vary continuously as
    weights tend to zero. Do not combine ties before computing nEff.

    At p=0 and p=1 this API explicitly returns the positive-weight extrema.
    The interior limits need not equal these endpoints: for values [0,10,20]
    and weights [1,1,8], the limit as p approaches zero is approximately 15.45,
    while the value at p=0 is 0. This is part of the definition, not roundoff.
    Integral observations infer double output; floating observations retain
    their type. Explicit output types must be floating-point.

    With frequency weights, use the ordinary rank $(TT h = (N-1)*p + 1),
    where N is the total count. Find adjacent order statistics using cumulative
    counts and interpolate. For values [0, 10] with counts [2, 2], the represented
    sample is [0, 0, 10, 10] and its first quartile is 0. The relative-weight
    definition instead gives 2.5. Use frequency interpretation for a compact
    sample of repeated observations, such as survey ratings with response counts.
    Type 7 is the default for $(LREF frequencyQuantile).

    References:
        $(LINK2 https://arxiv.org/abs/2304.07265, Akinshin (2023), Weighted quantile estimators).
    +/
    type7,
    /++
    The resulting quantile estimates are approximately median-unbiased
    regardless of the distribution of the input. Preferred by Hyndman and Fan
    (1996).

    $(H4 Weighted quantiles)

    Type 8 interpolation for relative weights or occurrence counts.

    With relative weights, use Akinshin's effective-size uniform interval as follows.

    Use this for probability or importance weights when ordinary type 8 is the
    desired equal-weight convention. Like $(LREF type7), it offers arithmetic
    interpolation as weights change, without beta-function evaluations. For
    example, use it when reweighting simulated outcomes whose original quantiles
    were calculated with type 8. Use $(LREF frequencyQuantile) with type8 for repeated observations.

    Uses the same uniform-interval construction as $(LREF type7), with
    $(TT h = (nEff + 1/3)*p + 1/3), clamped to [1, nEff].

    Equal weights recover $(LINK2 #.QuantileAlgo.type8, $(D QuantileAlgo.type8)). The approximate
    median-unbiasedness of unweighted type 8 is not promised for arbitrary
    weights. The weight, output-type, and endpoint rules of $(LREF type7)
    apply, including possible jumps at p=0 and p=1. Clamping h can produce
    constant estimates over intervals of interior probabilities.

    With frequency weights, use the ordinary rank $(TT h = (N + 1/3)*p + 1/3),
    clamped to [1,N], where N is the total count. Use this when the expanded
    sample should follow ordinary type 8 rather than type 7. The count validation,
    allocation, endpoint, and output rules described above also apply.
    +/
    type8,
    /++
    For ordinary normal samples the estimates are approximately unbiased for
    the expected order statistics. With relative weights use
    $(TT h = (nEff + 1/4)*p + 3/8) in the window of $(LREF weightedQuantile).
    +/
    type9,
    /++
    Harrell-Davis smoothing estimator with Akinshin’s extension to relative weights.

    Use this when estimating quantiles that should change smoothly as observation
    weights change. For example, a time series can give more weight to recent
    measurements and gradually less weight to older ones. Averaging contributions
    across observations avoids the abrupt switches between observed values made
    by type1, but can make the estimate sensitive to extreme observations.

    For ordinary data use the sample size n and boundaries $(TT t_i = i/n).
    For occurrence counts use the expanded sample size and cumulative count fractions.
    For relative weights, let $(TT t_i) be cumulative normalized weights of sorted observations, with
    $(TT t_0 = 0) and $(TT t_n = 1). Compute Kish effective sample size
    $(TT nEff = (sum w)^2 / sum(w^2)) from the original positive-weight rows.
    For $(TT 0 < p < 1), set $(TT a = (nEff + 1)*p) and
    $(TT b = (nEff + 1)*(1-p)). Observation i receives coefficient
    $(TT I(t_i; a, b) - I(t_(i-1); a, b)), where I is the regularized
    incomplete beta CDF. The estimate is the sum of coefficient times value.

    This smooths across observations rather than selecting an exact empirical
    quantile. Equal weights recover ordinary Harrell-Davis, not type7.
    Small changes in weights give continuous estimates at interior probabilities,
    but extreme observations can have substantial influence. It is not a robust
    replacement for type1 and does not promise greater statistical efficiency
    for every distribution.

    Do not combine tied rows before calculating nEff: splitting a weight between
    identical observations changes nEff and can change the estimate, even though
    the empirical distribution is unchanged. Rescaling every weight by the same
    positive constant does not change the mathematical estimate.

    As an explicit endpoint extension, p=0 and p=1 return the positive-weight
    minimum and maximum. These endpoint values need not be continuous as a
    weight reaches zero. Integral observations infer double output; floating
    observations retain their type. An explicit output type must be floating-point.

    References:
        $(LINK2 https://arxiv.org/abs/2304.07265, Akinshin (2023), Weighted quantile estimators).
    +/
    harrellDavis,
    /++
    Trimmed Harrell-Davis estimator following Akinshin. For ordinary data the trimming width is $(TT 1 / sqrt(n)).

    Use this when Harrell-Davis smoothing is useful but extreme observations
    should have less opportunity to influence a central estimate. For example,
    an unusually large measurement can affect an HD median even with a small
    weight; trimming can exclude its contribution. This is an optional estimate
    with restricted contributions, not a guarantee that outliers are excluded
    at every requested probability.

    Use the effective sample size and beta shapes of $(LREF harrellDavis).
    Choose the interval [L, R] of width $(TT 1 / sqrt(nEff)) that contains
    the greatest beta probability. Intersect each observation's cumulative
    weight interval with [L, R], integrate the beta density over that
    intersection, and normalize the retained coefficients to sum to one.
    The width is measured on the cumulative probability axis; it is not
    the amount of beta probability retained.

    Observations outside this interval contribute nothing to the estimate.
    This can reduce outlier influence, but upper or lower quantiles may still
    include extreme observations. Renormalization can increase their influence
    when they remain inside the interval. This does not trim histogram tails.

    Equal weights recover trimmed ordinary Harrell-Davis with this width.
    Effective size is computed before combining ties, so splitting a row can
    change the result. Weight rescaling, output types, and the explicit p=0/1
    minimum/maximum extension follow $(LREF harrellDavis).

    References:
        $(LINK2 https://arxiv.org/abs/2304.07265, Akinshin (2023), Weighted quantile estimators).
    +/
    trimmedHarrellDavis,
}

private enum isHarrellDavis(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.harrellDavis || algorithm == QuantileAlgo.trimmedHarrellDavis;

package(mir.stat) enum isHyndmanFanQuantile(QuantileAlgo algorithm) =
    algorithm >= QuantileAlgo.type1 && algorithm <= QuantileAlgo.type9;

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

/++
For ordinary estimators other than $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 #.QuantileAlgo.type3, $(D QuantileAlgo.type3)),
this is an alias to the $(MATHREF stat, meanType) of `T`

For $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 #.QuantileAlgo.type3, $(D QuantileAlgo.type3)), this is an alias to the
$(MATHREF sum, elementType) of `T`.
+/
package(mir.stat)
template quantileType(T, QuantileAlgo quantileAlgo)
    if (isHyndmanFanQuantile!quantileAlgo || isHarrellDavis!quantileAlgo)
{
    static if (quantileAlgo == QuantileAlgo.type1 ||
               quantileAlgo == QuantileAlgo.type3)
    {
        import mir.math.sum: elementType;

        alias quantileType = elementType!T;
    }
    else
    {
        alias quantileType = meanType!T;
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static assert(is(quantileType!(int[], QuantileAlgo.type1) == int));
    static assert(is(quantileType!(double[], QuantileAlgo.type1) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type1) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type2) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type2) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type2) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type3) == int));
    static assert(is(quantileType!(double[], QuantileAlgo.type3) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type3) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type4) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type4) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type4) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type5) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type5) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type5) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type6) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type6) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type6) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type7) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type7) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type7) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type8) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type8) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type8) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type9) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type9) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type9) == float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.complex: Complex;

    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type1) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type2) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type3) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type4) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type5) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type6) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type7) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type8) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type9) == Complex!float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.complex: Complex;

    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type1) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type2) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type3) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type4) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type5) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type6) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type7) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type8) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type9) == Complex!float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static struct Foo {
        float x;
        alias x this;
    }

    static assert(is(quantileType!(Foo[], QuantileAlgo.type7) == float));

    static assert(is(quantileType!(Foo[], QuantileAlgo.type1) == Foo));
    static assert(is(quantileType!(Foo[], QuantileAlgo.type3) == Foo));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.complex: Complex;
    static struct Foo {
        Complex!float x;
        alias x this;
    }

    static assert(is(quantileType!(Foo[], QuantileAlgo.type7) == Complex!float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.complex: Complex;
    static struct Foo {
        Complex!float x;
        alias x this;
    }

    static assert(is(quantileType!(Foo[], QuantileAlgo.type7) == Complex!float));
}

// Keep selected observations exact until interpolation or subtraction is required.
private struct QuantileParts(T, G)
{
    T low, high;
    G fraction;

    this(T value)
    {
        this(value, value, 0);
    }

    this(T low, T high, G fraction)
    {
        this.low = low;
        this.high = high;
        this.fraction = fraction;
    }
}

private enum isQuantileParts(F) = is(F == QuantileParts!(T, G), T, G);

// Splitting 64-bit integers before conversion preserves cancellation such as the
// midpoint of long.min and long.max, even when real has only 53 significand bits.
private F interpolateQuantile(F, T, G)(T a, T b, G fraction)
{
    import std.traits: isIntegral, CommonType;
    static if (is(F == QuantileLocation!Element, Element))
    {
        const origin = a <= b ? QuantileOrigin!Element(a, b) : QuantileOrigin!Element(b, a);
        // Keep the original interpolation direction, including a tiny
        // complement supplied by the fractional-rank estimator.
        if (origin.origin == 0) return F(origin, interpolateQuantile!real(a, b, fraction));
        return F(origin, interpolateQuantile!real(origin(a), origin(b), fraction));
    }
    else static if (isIntegral!T)
    {
        enum long radix = 1L << 32;
        const real t = fraction;
        const real high = (1 - t) * (a / radix) + t * (b / radix);
        const real low = (1 - t) * (a % radix) + t * (b % radix);
        return cast(F)(high * radix + low);
    }
    else
    {
        alias Work = CommonType!(T, F, G, double);
        const Work t = fraction;
        const Work x = a, y = b;
        import std.math: isFinite;
        if (!isFinite(x) || !isFinite(y)) return cast(F)(x * (1 - t) + y * t);
        // Adding opposite signs cannot overflow. At the midpoint, add before
        // halving so subnormal operands are not rounded separately.
        if (t == 0.5 && (x < 0) != (y < 0)) return cast(F)((x + y) / 2);
        // Preserve subnormals for nearby same-sign endpoints; avoid overflow
        // in their difference when signs differ.
        return cast(F)((x < 0) != (y < 0) ?
            x * (1 - t) + y * t : x + (y - x) * t);
    }
}

@fmamath private @safe pure nothrow @nogc
auto quantileImpl(F, QuantileAlgo quantileAlgo, Iterator, G)(Slice!Iterator slice, G p)
    if ((isFloatingPoint!F || quantileAlgo == QuantileAlgo.type1 ||
         quantileAlgo == QuantileAlgo.type3) && isFloatingPoint!G)
{
    return selectQuantile!(quantileAlgo, F)(slice, p);
}

// Ordinary queries partition their current workspace; tables retain established
// ranks and restrict subsequent selections to unresolved intervals.
private void partitionQuantileRank(bool incremental,
    PartitionPivotStrategy strategy = PartitionPivotStrategy.midpoint, bool sparse = false, S)(S values,
    scope ulong[] established, size_t rank, size_t end) @safe pure nothrow @nogc
{
    static assert(!sparse || !incremental);
    static if (sparse)
    {
        // Four requested ranks suffice for a pair of interpolating quantiles.
        // Zero means unused; other entries store rank + 1, not bitmap words.
        assert(established.length == 4);
        import mir.stat.descriptive.univariate.internal.partition: partitionAt;
        size_t lo = 0, hi = values.length;
        foreach (mark; established) if (mark)
        {
            const fixedRank = cast(size_t)(mark - 1);
            if (fixedRank == rank) return;
            if (fixedRank < rank && fixedRank + 1 > lo) lo = fixedRank + 1;
            if (fixedRank > rank && fixedRank < hi) hi = fixedRank;
        }
        partitionAt(values[lo .. hi], rank - lo);
        foreach (ref mark; established) if (!mark)
        {
            mark = rank + 1;
            break;
        }
    }
    else static if (incremental)
    {
        import mir.stat.descriptive.univariate.internal.partition: partitionAtWithCache;
        assert(established.length == quantileScratchLength(values.length));
        partitionAtWithCache!strategy(values, rank, established);
    }
    else
    {
        import mir.stat.descriptive.univariate.internal.partition: partitionAt;
        // Preserve rank guidance independently of the cached strategy default.
        partitionAt(values[0 .. end], rank);
    }
}

// Share rank calculation and selection while retaining exact endpoints for IQR
// and robustScale. The ordinary path does not allocate or maintain a bitmap.
@fmamath package(mir.stat) @safe pure nothrow @nogc
auto selectQuantile(QuantileAlgo quantileAlgo, F = void, Iterator, G)(Slice!Iterator slice, G p)
    if (isFloatingPoint!G)
{
    return selectQuantileImpl!(quantileAlgo, F, false)(slice, p, null);
}

private struct QuantileRanks(G, Index = size_t)
{
    Index lower, upper;
    G fraction;

    @fmamath auto evaluate(F, QuantileAlgo algorithm, Values)(Values values) const @safe pure nothrow @nogc
    {
        static if (is(F == void))
        {
            import std.traits : Unqual;
            alias Parts = QuantileParts!(Unqual!(typeof(values[0])), G);
            return Parts(values[lower], values[upper], fraction);
        }
        else
        {
            if (lower == upper) return cast(F) values[lower];
            static if (algorithm == QuantileAlgo.type2 &&
                (isIntegral!(typeof(values[0])) || isFloatingPoint!(typeof(values[0]))))
                return midpoint!F(values[lower], values[upper]);
            else
                return interpolateQuantile!F(values[lower], values[upper], fraction);
        }
    }
}

// With midpoint=true, find the first rank whose boundary rounds above p.
// The cutoff is halfway between p and its successor; equality rounds to
// the even significand. With midpoint=false, resolve coincident type 3
// boundaries directly by rounding the exact n*p to the nearest even rank.
private ulong largeQuantileRank(QuantileAlgo algorithm, bool midpoint = true, G)(
    ulong n, G p) @safe pure nothrow @nogc
{
    import mir.bignum.fixed: UInt, extendedMul;
    import std.math: frexp, ldexp;

    if (p == 0) return 1;
    int exponent;
    const significand = cast(ulong)ldexp(frexp(p, exponent), G.mant_dig);
    const shift = G.mant_dig - exponent;
    // Even the largest possible numerator is below 2^128.
    if (shift >= 128) return 1;

    auto product = extendedMul(significand, n);
    static if (midpoint)
    {
        // (significand + 1/2)*n in integer units. For odd n, retain
        // the extra half unit as a sticky bit in the comparisons below.
        product += n >> 1;
    }
    const sticky = midpoint && (n & 1);
    const whole = product >> shift;
    const remainder = product - (whole << shift);
    const integer = cast(ulong) whole;
    static if (algorithm == QuantileAlgo.type1)
        const increment = remainder != 0UL || sticky || !(significand & 1);
    else
    {
        const half = UInt!128(1) << (shift - 1);
        const roundUpOnTie = midpoint ? !(significand & 1) : (integer & 1);
        const increment = remainder > half || (remainder == half && (sticky || roundUpOnTie));
    }
    const rank = integer + increment;
    return rank ? rank : 1;
}

private ulong largeDiscontinuousQuantileIndex(QuantileAlgo algorithm, G)(
    ulong n, G probability) @safe pure nothrow @nogc
{
    // Keep this rare path out of the ordinary scalar query loop.
    pragma(inline, false);
    ulong rank = 1;
    if (probability == 1) rank = n;
    else if (probability > 0)
    {
        import std.math: nextDown;
        rank = largeQuantileRank!algorithm(n, nextDown(probability));
        static if (algorithm == QuantileAlgo.type3)
        {
            const after = largeQuantileRank!algorithm(n, probability);
            if (after - rank > 1)
                rank = largeQuantileRank!(algorithm, false)(n, probability);
            else if (after > rank && (rank & 1))
                ++rank;
        }
    }
    return rank - 1;
}

private QuantileRanks!(G, Index) largeType2QuantileRanks(G, Index)(Index n, G probability)
    @safe pure nothrow @nogc
{
    pragma(inline, false);
    import std.math: nextDown;
    alias firstAbove = largeQuantileRank!(QuantileAlgo.type1, true, G);
    alias Ranks = QuantileRanks!(G, Index);
    if (probability == 0) return Ranks(0, 0, 0);
    if (probability == 1) return Ranks(n - 1, n - 1, 0);

    // The first boundary above the predecessor is the first that reaches p.
    const rank = cast(Index) firstAbove(n, nextDown(probability));
    if (rank < n)
    {
        const G limit = probability * (1 + 4 * G.epsilon);
        // If the first boundary above the limit is later, rank/n rounded
        // into the tolerance band. Average with the immediate successor.
        if (limit >= 1 || firstAbove(n, limit) > rank)
            return Ranks(rank - 1, rank, 0.5);
    }
    return Ranks(rank - 1, rank - 1, 0);
}

// The additive term in the one-based continuous rank n*p + m.
private T continuousQuantileOffset(QuantileAlgo algorithm, T)(T p)
{
    static if (algorithm == QuantileAlgo.type4) return T(0);
    else static if (algorithm == QuantileAlgo.type5) return T(0.5);
    else static if (algorithm == QuantileAlgo.type6) return p;
    else static if (algorithm == QuantileAlgo.type8) return (p + T(1)) / T(3);
    else static if (algorithm == QuantileAlgo.type9) return p * T(0.25) + T(0.375);
    else static assert(false, "unsupported continuous rank offset");
}

@fmamath private @safe pure nothrow @nogc
auto quantileRanks(QuantileAlgo quantileAlgo, G, Index)(const Index n, G p)
    if (isHyndmanFanQuantile!quantileAlgo)
{
    assert(p >= 0 && p <= 1, "quantileImpl: p must be between 0 and 1");
    assert(n > 1, "quantile requires at least two observations");

    import mir.math.common: floor;
    import std.traits: Unqual, CommonType;
    alias GG = CommonType!(Unqual!G, double);
    const GG probability = p;

    static if (quantileAlgo == QuantileAlgo.type4 || quantileAlgo == QuantileAlgo.type5 ||
        quantileAlgo == QuantileAlgo.type6 || quantileAlgo == QuantileAlgo.type9)
    {
        // Keep the compensated fraction through interpolation in both expanded
        // and counted samples. Small ranks still use the query precision below.
        alias Ranks = QuantileRanks!(real, Index);
        if (n > frequencyRankLimitFor!GG && n <= weightedQuantileMaxFrequency)
        {
            if (p == 1) return Ranks(n - 1, n - 1, 0);
            const rank = compensatedFrequencyQuantileRank!quantileAlgo(n, p);
            const lower = cast(Index)rank.index;
            return Ranks(lower, lower + (rank.fraction != 0), rank.fraction);
        }
    }
    else
        alias Ranks = QuantileRanks!(GG, Index);

    static if ((quantileAlgo == QuantileAlgo.type1 || quantileAlgo == QuantileAlgo.type3)
            && GG.mant_dig <= Index.sizeof * 8)
    {
        // Beyond this length the nearest-rank shortcut can lose a half rank.
        if (n > (1UL << (GG.mant_dig - 1)))
        {
            const index = largeDiscontinuousQuantileIndex!quantileAlgo(n, probability);
            return QuantileRanks!(GG, Index)(cast(Index)index, cast(Index)index, 0);
        }
    }

    Index j, j_1;
    GG gamma;
    static if (quantileAlgo == QuantileAlgo.type1 || quantileAlgo == QuantileAlgo.type2)
    {
        static if (quantileAlgo == QuantileAlgo.type2 && GG.mant_dig <= 64
                && GG.mant_dig - 5 < Index.sizeof * 8)
        {
            // Reserve a quarter rank each for the tolerance and rounding
            // error. Above this cutoff the nearest rank can miss the band.
            if (n >= (1UL << (GG.mant_dig - 5)))
                return largeType2QuantileRanks!(GG, Index)(n, probability);
        }
        // Locate the nearest discontinuity, then compare probabilities directly.
        // Multiplying n*p can round a neighboring probability onto an integer.
        const GG nearest = n * probability + 0.5;
        // Clamp before converting: a rounded n can exceed Index.max.
        const Index rank = nearest >= n ? n : cast(Index)nearest;
        if (rank == 0)
        {
            j = j_1 = 0;
            gamma = 0;
        }
        else if (rank >= n)
        {
            j = j_1 = n - 1;
            gamma = 0;
        }
        else
        {
            j = rank - 1;
            j_1 = rank;
            const GG boundary = cast(GG)rank / n;
            static if (quantileAlgo == QuantileAlgo.type1)
                gamma = probability <= boundary ? 0 : 1;
            else
                gamma = probability > boundary ? 1 :
                    probability * (1 + 4 * GG.epsilon) >= boundary ? 0.5 : 0;
        }
    }
    else static if (quantileAlgo == QuantileAlgo.type3)
    {
        // Type 3 switches at half ranks and selects the even one-based rank
        // on a tie. Compare p with the boundary before multiplication can
        // round a neighboring probability onto that tie.
        const GG position = n * probability;
        const Index rank = position >= n ? n : cast(Index)position;
        if (rank == 0)
        {
            j = j_1 = 0;
            gamma = 0;
        }
        else if (rank >= n)
        {
            j = j_1 = n - 1;
            gamma = 0;
        }
        else
        {
            j = rank - 1;
            j_1 = rank;
            const GG boundary = (cast(GG)rank + 0.5) / n;
            gamma = probability < boundary ? 0 : probability > boundary ? 1 :
                (rank % 2 == 0 ? 0 : 1);
        }
    }
    else
    {
        GG g;
        static if (quantileAlgo == QuantileAlgo.type7)
        {
            // Form the zero-based rank directly. Adding and subtracting one
            // would erase tiny positive probabilities before interpolation.
            g = (n - 1) * probability;
        }
        else
        {
            g = n * probability + continuousQuantileOffset!quantileAlgo(probability) - 1;
        }

        GG pre_j = floor(g);
        GG pre_j_1 = pre_j + 1;
        if (pre_j >= (n - 1)) { //note: 0-based, not 1-based indexing
            j = n - 1;
        } else if (pre_j < 0) {
            j = 0;
        } else {
            j = cast(Index) pre_j;
        }

        // Types 4-9 have g >= -1, so floor(g) + 1 is already nonnegative.
        if (pre_j_1 >= (n - 1)) { //note: 0-based, not 1-based indexing
            j_1 = n - 1;
        } else {
            j_1 = cast(Index) pre_j_1;
        }

        g -= j;

        gamma = g;

    }

    if (gamma == 1) return Ranks(j_1, j_1, 0);
    if (gamma == 0 || j == j_1) return Ranks(j, j, 0);
    return Ranks(j, j_1, gamma);
}

@fmamath private @safe pure nothrow @nogc
auto selectQuantileImpl(QuantileAlgo algorithm, F, bool incremental,
    PartitionPivotStrategy strategy = PartitionPivotStrategy.midpoint, bool sparse = false, Values, G)(
    Values values, G p, scope ulong[] established)
{
    const ranks = quantileRanks!algorithm(values.length, p);
    partitionQuantileRank!(incremental, strategy, sparse)(values, established, ranks.upper, values.length);
    if (ranks.lower != ranks.upper)
        partitionQuantileRank!(incremental, strategy, sparse)(values, established, ranks.lower, ranks.upper);
    return ranks.evaluate!(F, algorithm)(values);
}

// Returning a scalar directly must preserve tiny floating-point observations
// and the midpoint rounding safeguards for each supported floating type.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T tiny = T.min_normal * T.epsilon;
        T[2] equal = [tiny, tiny];
        assert((quantileImpl!(T, QuantileAlgo.type7)(equal[].sliced, 0.5)) == tiny);
        T[2] mixed = [-tiny, 2 * tiny];
        assert((quantileImpl!(T, QuantileAlgo.type7)(mixed[].sliced, 0.5)) == 0);
        T[2] extremes = [-T.max, T.max];
        assert((quantileImpl!(T, QuantileAlgo.type7)(extremes[].sliced, 0.5)) == 0);
        T[2] infinite = [T.infinity, T.infinity];
        assert((quantileImpl!(T, QuantileAlgo.type7)(infinite[].sliced, 0.5)) == T.infinity);
    }}
    // Round to the requested result type only after interpolating observations
    // whose precision may exceed both the result and probability types.
    real[2] precise = [-1.0L, 1.0L + real.epsilon];
    assert(rcquantile!double(precise, 0.5) == cast(double)(real.epsilon / 2));
    double[2] wider = [-1.0, 1.0 + double.epsilon];
    assert(rcquantile!float(wider, 0.5f) == cast(float)(double.epsilon / 2));
}

/++ Method for extending quantile estimators to relative weights. +/
enum RelativeQuantileMethod
{
    /// Use the empirical CDF for types 1 and 2, fractional rank for type 3, and Akinshin for continuous estimators.
    automatic,
    /// Use the rank within a cumulative weight interval to select or interpolate observations.
    fractionalRank,
    /// Use Kish effective sample size for continuous estimators.
    akinshin,
}

private enum validRelativeQuantileMethod(QuantileAlgo algorithm, RelativeQuantileMethod method) =
    validWeightedQuantileOptions!(WeightInterpretation.relative, algorithm) &&
    (method == RelativeQuantileMethod.automatic ||
     (method == RelativeQuantileMethod.akinshin && algorithm != QuantileAlgo.type3) ||
     (method == RelativeQuantileMethod.fractionalRank &&
      isHyndmanFanQuantile!algorithm));

private enum isWeightedInverseCDF(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type2;

private enum selectsObservation(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3;

private enum isFrequencyQuantileAlgo(QuantileAlgo algorithm) =
    isHyndmanFanQuantile!algorithm || isHarrellDavis!algorithm;

private template FrequencyQuantileResult(F, Data, QuantileAlgo algorithm)
{
    static if (is(F == void))
        alias FrequencyQuantileResult = WeightedQuantileResult!(Data, algorithm);
    else
        alias FrequencyQuantileResult = F;
}

private enum isWeightedUniformQuantile(QuantileAlgo algorithm) =
    algorithm >= QuantileAlgo.type4 && algorithm <= QuantileAlgo.type9;

private enum validWeightedQuantileOptions(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    (interpretation == WeightInterpretation.relative &&
        (isHyndmanFanQuantile!algorithm ||
         algorithm == QuantileAlgo.harrellDavis || algorithm == QuantileAlgo.trimmedHarrellDavis)) ||
    (interpretation == WeightInterpretation.frequency && isFrequencyQuantileAlgo!algorithm);

private enum weightedQuantileUsesEffectiveSize(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    interpretation == WeightInterpretation.relative &&
    (algorithm == QuantileAlgo.harrellDavis || algorithm == QuantileAlgo.trimmedHarrellDavis ||
     isWeightedUniformQuantile!algorithm);

private enum needsSecondWeightField(WeightInterpretation interpretation, QuantileAlgo algorithm) =
    weightedQuantileUsesEffectiveSize!(interpretation, algorithm) ||
    (interpretation == WeightInterpretation.relative && algorithm == QuantileAlgo.type3);

private enum validRelativeQuantileResult(F, QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.type1 || isFloatingPoint!F ||
    (algorithm == QuantileAlgo.type3 && isIntegral!F);

// Counts must also be exact in the floating-point rank calculation.
static if (real.mant_dig < 64)
    private enum ulong weightedQuantileMaxFrequency = 1UL << real.mant_dig;
else
    private enum ulong weightedQuantileMaxFrequency = ulong.max;

// Algorithms with the same workspace layout can share allocation and sorting code.
private enum needsIntegralType3Mass(WeightInterpretation interpretation, QuantileAlgo algorithm, Weight) =
    interpretation == WeightInterpretation.relative && algorithm == QuantileAlgo.type3 &&
    isIntegral!Weight && Weight.sizeof * 8 > real.mant_dig;

private alias WeightedQuantileEntry(T, WeightInterpretation interpretation, QuantileAlgo algorithm, Weight = real) =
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

private template WeightedQuantileResult(Data, QuantileAlgo algorithm)
{
    import mir.primitives: DeepElementType;
    import std.traits: Unqual;
    alias Element = Unqual!(DeepElementType!Data);
    static if (!selectsObservation!algorithm)
        alias WeightedQuantileResult = quantileType!(Element, QuantileAlgo.type7);
    else
        alias WeightedQuantileResult = Element;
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

// For a tight cluster, measure distances from its minimum before averaging.
// Subtract integral values before conversion and keep widely separated or
// infinite floating-point observations in their original coordinates.
private struct QuantileOrigin(T)
{
    T origin = 0;

    this(T low, T high)
    {
        import std.math : isFinite;
        const real x = low, y = high;
        origin = isFinite(x) && isFinite(y) && (x > 0 && y / 2 <= x || y < 0 && x / 2 >= y)
            ? low : 0;
    }

    real opCall(T value) const
    {
        static if (isIntegral!T)
            if (origin != 0)
                return value >= origin ? cast(real)(cast(ulong)value - cast(ulong)origin)
                                       : -cast(real)(cast(ulong)origin - cast(ulong)value);
        return cast(real)value - origin;
    }
}

// Retain the origin in the observation type until the two estimates (or
// an observation and the MAD center) have been subtracted.
private struct QuantileLocation(T)
{
    QuantileOrigin!T base;
    real offset;

    this(T value)
    {
        base = QuantileOrigin!T(value, value);
        offset = base(value);
    }

    this(QuantileOrigin!T base, real offset)
    {
        this.base = base;
        this.offset = offset;
    }

    real distance(T x) const { return base(x) - offset; }

    real halfDistance(T x) const
    {
        return (cast(real)x / 2 - cast(real)base.origin / 2) - offset / 2;
    }

    real difference(QuantileLocation lower) const
    {
        import std.math : isFinite;
        const gap = lower.base(base.origin);
        if (isFinite(gap))
            return gap + (offset - lower.offset);
        return 2 * (lower.halfDistance(base.origin) + offset / 2);
    }
}

private F harrellDavisSpread(F, QuantileAlgo algorithm, bool frequency, Workspace, P, Q)(
    scope Workspace rows, P lo, Q hi)
{
    const real n = rows[$ - 1].cumulative;
    return harrellDavisSpread!(F, algorithm, frequency)(rows, lo, hi, n, n);
}

private F harrellDavisSpread(F, QuantileAlgo algorithm, bool frequency, Workspace, P, Q)(
    scope Workspace rows, P lo, Q hi, real sampleSize, real squares)
{
    import std.traits : Unqual;
    assert(lo >= 0 && lo <= 1 && hi >= 0 && hi <= 1, "IQR probabilities must be in [0, 1]");
    alias T = Unqual!(typeof(rows[0].value));
    static if (algorithm == QuantileAlgo.trimmedHarrellDavis)
    {
        alias Location = QuantileLocation!T;
        Location at(real p)
        {
            if (p == 0 || p == 1)
                return Location(rows[p == 0 ? 0 : rows.length - 1].value);
            return weightedHarrellDavisAt!(Location, true, frequency)(rows, p, sampleSize, squares);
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
            return weightedHarrellDavisAt!(real, false, frequency)(rows, p, sampleSize, squares, origin);
        }
        const lower = at(lo);
        return cast(F)(at(hi) - lower);
    }
}

// Choose both the mass coordinate and the probability tail carefully. The
// smaller coordinate avoids endpoint rounding; subtracting lower or upper
// beta probabilities avoids cancellation when forming interval coefficients.
private auto weightedHarrellDavisAt(F, bool trimmed, bool frequency = false, Workspace, Origin = typeof(null))(scope Workspace workspace,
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
    real upperCoordinate(size_t i) { return upperMass(i) / total; }
    Summator!(real, Summation.kahan) coefficients, estimate;
    size_t first = 0, end = workspace.length;
    static if (trimmed)
    {
        import std.algorithm: min, max;
        const edge = TrimmedHDMedianEdge.prepare(probability, effectiveSize, total, squares);
        const window = edge.radius == 0 ? trimmedHDWindow(a, b, effectiveSize) :
            TrimmedHDWindow(edge.lower + edge.shift, (1 - edge.lower) + edge.shift,
                (1 - edge.lower) - edge.shift, edge.lower - edge.shift);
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
            const left = i == 0 ? 0.0L : workspace[i - 1].cumulative / total;
            const right = i + 1 == workspace.length ? 1.0L : workspace[i].cumulative / total;
            const leftTail = left >= lower ? upperCoordinate(i) : window.lowerTail;
            const rightTail = right <= upper ?
                (i + 1 == workspace.length ? 0.0L : upperCoordinate(i + 1)) : window.upperTail;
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
    real lowerCDF = 0;
    real previousTail = 0;
    bool hasPreviousTail = false;
    foreach (i; first .. end)
    {
        static if (trimmed)
        {
            const left = i == 0 ? 0.0L : workspace[i - 1].cumulative / total;
            const right = i + 1 == workspace.length ? 1.0L : workspace[i].cumulative / total;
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
                    hasPreviousTail = false;
                    continue;
                }
            }
            const clippedLeft = max(left, lower), clippedRight = min(right, upper);
            // Preserve independently accumulated suffixes for unclipped edges.
            const leftTail = left >= lower ? upperCoordinate(i) : window.lowerTail;
            const rightTail = right <= upper ?
                (i + 1 == workspace.length ? 0.0L : upperCoordinate(i + 1)) : window.upperTail;
            // Equal rounded prefixes may still enclose a nonzero upper mass.
            if (clippedRight <= clippedLeft && rightTail >= leftTail) continue;
            lowerCDF = weightedBetaBoundary(clippedLeft, leftTail, a, b);
            const upperCDF = weightedBetaBoundary(clippedRight, rightTail, a, b);
        }
        else
            const upperCDF = i + 1 == workspace.length ? 1.0L :
                weightedBetaBoundary(workspace[i].cumulative / total,
                    upperCoordinate(i + 1), a, b);
        real coefficient;
        if (upperCDF <= 0.5L)
        {
            coefficient = upperCDF - lowerCDF;
            hasPreviousTail = false;
        }
        else
        {
            static if (trimmed)
                const upperTail = weightedBetaBoundary(rightTail, clippedRight, b, a);
            else
                const upperTail = i + 1 == workspace.length ? 0.0L :
                    weightedBetaBoundary(upperCoordinate(i + 1),
                        workspace[i].cumulative / total, b, a);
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
                        coefficient = weightedBetaBoundary(leftTail, clippedLeft, b, a) - upperTail;
                    else
                        coefficient = weightedBetaBoundary(upperCoordinate(i),
                            i == 0 ? 0.0L : workspace[i - 1].cumulative / total, b, a) - upperTail;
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
        coefficients.put(coefficient);
        estimate.put(coefficient * (valueAt(i) / scale));
        lowerCDF = upperCDF;
    }
    assert(coefficients.sum > 0, "weightedQuantile: invalid Harrell-Davis coefficients");
    auto normalized = estimate.sum / coefficients.sum;
    const low = valueAt(lowIndex) / scale, high = valueAt(highIndex) / scale;
    if (normalized < low) normalized = low;
    if (normalized > high) normalized = high;
    return finish(normalized * scale);
}

private real weightedUniformOverlap(Workspace)(scope Workspace workspace,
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
private real weightedUniformShiftedOverlap(Workspace)(scope Workspace workspace,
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
private auto weightedUniformQuantileAt(F, QuantileAlgo algorithm, Workspace,
    bool shifted = false)(
    scope Workspace workspace, real probability, real effectiveSize)
{
    import std.algorithm: min, max;
    import std.math: fabs;
    if (workspace[0].value == workspace[$ - 1].value)
        return cast(F) workspace[0].value;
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
    const total = workspace[$ - 1].cumulative;
    size_t first = 0, last = workspace.length;
    // For tiny inputs, scanning costs less than locating the interval.
    if (workspace.length > 4)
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
        if (reflected)
        {
            const begin = workspace.length - last;
            last = workspace.length - first;
            first = begin;
        }
    }
    import std.traits : Unqual;
    UniformWindowValues!(F, Unqual!(typeof(workspace[0].value))) values;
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
    if (values.scale == 0) return values.finish(0, workspace[0].value, workspace[$ - 1].value);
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
    return values.finish(estimate.sum / coefficients.sum, workspace[0].value, workspace[$ - 1].value);
}

// Two-term arithmetic for sensitive uniform-window queries. Inputs
// are normalized masses, counts and probabilities: even the splitter products
// stay far below real.max for any addressable workspace. This retains low-order
// terms, not arbitrary precision; normalized-weight underflow remains possible.
private struct WeightedQuantileExpansion
{
    @safe pure nothrow @nogc:
    real hi = 0, lo = 0;

    this(real value) { hi = value; }

    private static WeightedQuantileExpansion normalized(real a, real b)
    {
        WeightedQuantileExpansion result;
        result.hi = a + b;
        const z = result.hi - a;
        result.lo = (a - (result.hi - z)) + (b - z);
        return result;
    }

    WeightedQuantileExpansion opBinary(string op)(WeightedQuantileExpansion b) const
        if (op == "+" || op == "-" || op == "*")
    {
        static if (op == "+")
        {
            const sum = hi + b.hi, z = sum - hi;
            return normalized(sum, (hi - (sum - z)) + (b.hi - z) + lo + b.lo);
        }
        else static if (op == "-")
        {
            b.hi = -b.hi; b.lo = -b.lo;
            return this + b;
        }
        else
        {
            enum real splitter = (1UL << ((real.mant_dig + 1) / 2)) + 1.0L;
            const product = hi * b.hi, ca = splitter * hi, cb = splitter * b.hi;
            const ah = ca - (ca - hi), al = hi - ah;
            const bh = cb - (cb - b.hi), bl = b.hi - bh;
            return normalized(product, ((ah * bh - product) + ah * bl + al * bh) +
                al * bl + hi * b.lo + lo * b.hi + lo * b.lo);
        }
    }

    int opCmp(WeightedQuantileExpansion b) const
    {
        const d = this - b;
        return d.hi > 0 ? 1 : d.hi < 0 ? -1 : d.lo > 0 ? 1 : d.lo < 0 ? -1 : 0;
    }

    real value() const { return hi + lo; }
}

// Work in unnormalized interval coordinates C*W rather than C/W. For type 7,
// the window ends at (W*W-Q)*p+Q and has width Q. Type 8 uses three times these
// coordinates to avoid rounding thirds: upper=(3*W*W+Q)*p+Q, width=3*Q.
private F compensatedWeightedUniformAt(F, QuantileAlgo algorithm, bool indexed = false, Workspace, P)(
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

// Keep the estimated rank-rounding scale 4*T.epsilon*N at most 2^-30 on
// the ordinary path. This is a conservative dispatch policy, not a promise of
// correctly rounded output: output error also depends on the observation gap.
// Wider real types can represent every supported frequency below this cutoff.
private enum ulong frequencyRankLimitFor(T) = T.mant_dig >= 97 ?
    ulong.max : 1UL << (T.mant_dig - 33);
private enum ordinaryFrequencyRankLimit = frequencyRankLimitFor!real;

private struct FrequencyQuantileRank
{
    ulong index;
    real fraction;
}

private FrequencyQuantileRank frequencyQuantileRank(QuantileAlgo algorithm, P)(
    ulong total, P probability)
    if (isHyndmanFanQuantile!algorithm && algorithm != QuantileAlgo.type7 && algorithm != QuantileAlgo.type8)
{
    if (total == 1) return FrequencyQuantileRank(0, 0);
    const ranks = quantileRanks!algorithm(total, probability);
    return FrequencyQuantileRank(ranks.lower, ranks.fraction);
}

private FrequencyQuantileRank frequencyQuantileRank(QuantileAlgo algorithm)(
    ulong total, real probability)
    if (algorithm == QuantileAlgo.type7 || algorithm == QuantileAlgo.type8)
{
    import std.math: floor;
    if (total > ordinaryFrequencyRankLimit)
        return compensatedFrequencyQuantileRank!algorithm(total, probability);
    static if (algorithm == QuantileAlgo.type7)
        const rank = cast(real)(total - 1) * probability;
    else
        // Equivalent to (N+1/3)*p-2/3, with an exact zero correction at p=0.5.
        const rank = cast(real)(total - 1) * probability + (4 * probability - 2) / 3;
    if (rank <= 0) return FrequencyQuantileRank(0, 0);
    if (rank >= cast(real)(total - 1)) return FrequencyQuantileRank(total - 1, 0);
    const index = cast(ulong) floor(rank);
    const fraction = rank - index;
    return FrequencyQuantileRank(index, fraction);
}

// Keep the integer part and fractional part separate. At large total counts,
// adding a small correction to the full rank would immediately round it away.
private FrequencyQuantileRank compensatedFrequencyQuantileRank(QuantileAlgo algorithm)(
    ulong total, real probability)
{
    import std.math: floor;
    enum fromType7 = algorithm == QuantileAlgo.type7 || algorithm == QuantileAlgo.type8;
    const a = cast(real)(fromType7 ? total - 1 : total);
    const rank = a * probability;

    // Dekker's split recovers the low part lost by the product. Both operands
    // are bounded here (a <= ulong.max and 0 < probability < 1), so splitting
    // cannot overflow. Unlike a plain multiply-add, this does not require a
    // hardware fused operation for real.
    enum real splitter = (1UL << ((real.mant_dig + 1) / 2)) + 1.0L;
    const ca = splitter * a, cb = splitter * probability;
    const ah = ca - (ca - a), al = a - ah;
    const bh = cb - (cb - probability), bl = probability - bh;
    const residual = ((ah * bh - rank) + ah * bl + al * bh) + al * bl;
    auto index = cast(ulong) floor(rank);
    auto fraction = (rank - cast(real) index) + residual;
    static if (algorithm == QuantileAlgo.type8)
    {
        // Type 8 adds (4*p-2)/3 to the type 7 rank. Sum three times the
        // fractional part and that numerator with compensation. Subtract any
        // whole-rank carry BEFORE dividing by three; dividing first can erase
        // a small remainder when the quotient rounds to an integer.
        real sum = 0, error = 0;
        foreach (x; [rank - cast(real) index, 2 * (rank - cast(real) index),
                     residual, 2 * residual, 4 * probability, -2.0L])
        {
            const next = sum + x;
            const z = next - sum;
            error += (sum - (next - z)) + (x - z);
            sum = next;
        }
        const shift = cast(int) floor((sum + error) / 3);
        if (shift < 0 && index == 0) return FrequencyQuantileRank(0, 0);
        if (shift < 0) --index;
        else if (shift > 0) ++index;
        const x = -3.0L * shift;
        const next = sum + x;
        const z = next - sum;
        error += (sum - (next - z)) + (x - z);
        fraction = (next + error) / 3;
    }
    else static if (!fromType7)
    {
        // Apply the ordinary offset to the fractional part of N*p. Keep its
        // low term through the carry: (N+1)*p can be just above an integer.
        alias E = WeightedQuantileExpansion;
        const remainder = E(rank - cast(real)index) + E(residual) +
            continuousQuantileOffset!algorithm(E(probability)) - E(1);
        const shift = cast(int)floor(remainder.hi);
        if (shift < 0 && index < cast(ulong)(-shift)) return FrequencyQuantileRank(0, 0);
        if (shift < 0) index -= -shift;
        else index += shift;
        fraction = (remainder - E(shift)).value;
    }
    // Normalize rounding residuals on either side of an integer rank, then
    // clamp the upper endpoint before looking for a following observation.
    if (fraction < 0)
    {
        if (index == 0) return FrequencyQuantileRank(0, 0);
        --index;
        fraction += 1;
    }
    else if (fraction >= 1)
    {
        ++index;
        fraction -= 1;
    }
    if (index >= total - 1) return FrequencyQuantileRank(total - 1, 0);
    return FrequencyQuantileRank(index, fraction);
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
private P relativeCdfBoundary(P)(real mass, real total) @safe pure nothrow @nogc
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
private int compareRelativeCdfBoundary(QuantileAlgo algorithm, P)(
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

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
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

private struct RelativeCdfGroup(T)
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
private F finishRelativeCdfQuery(F, QuantileAlgo algorithm, alias groupAt, Group, P)(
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

private auto weightedQuantileAt(F, WeightInterpretation interpretation, QuantileAlgo algorithm, Workspace, P)(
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
        return weightedHarrellDavisAt!(F, algorithm == QuantileAlgo.trimmedHarrellDavis, frequency)(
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
}

private WeightedQuantileInput validateWeightedQuantileInput(WeightInterpretation interpretation, QuantileAlgo algorithm,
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
        if (count > 1 && !eligible) return WeightedQuantileInput(0, maximum);
    return WeightedQuantileInput(count, maximum);
}

private enum UniformQuantileStorage { cumulative, equalMass, masses, expandedPrefixes }

// Metadata has no ownership or references to the input/workspace. Most
// algorithms need only an effective sample size (or no runtime metadata).
// The uniform fallback instead retains expansion totals for normalized masses.
private struct WeightedQuantileState(WeightInterpretation interpretation, QuantileAlgo algorithm)
{
    static if (weightedQuantileUsesEffectiveSize!(interpretation, algorithm))
        real effectiveSize = 1;
    else
        enum real effectiveSize = 1;
    static if (interpretation == WeightInterpretation.relative && algorithm == QuantileAlgo.trimmedHarrellDavis)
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

// Compare values in their original type, then use raw weights to order ties.
private bool weightedEntryLess(Entry)(const ref Entry a, const ref Entry b)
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

private enum maxWeightedBatch = 8;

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

private struct WeightedBatchResult(F)
{
    F[maxWeightedBatch] values;
    bool ready;
}

private struct FrequencyRankValue(T)
{
    T value;
    static if (isIntegral!T)
        bool spansMultipleRows;
}

private auto partitionWeightedRows(Workspace, Target)(scope Workspace rows,
    out size_t lower, out size_t upper, out Target leftMass, out Target equalMass)
{
    import mir.utility: swap;
    leftMass = equalMass = 0;
    const quarter = rows.length / 4;
    const a = rows[quarter].value;
    const b = rows[rows.length / 2].value;
    const c = rows[rows.length - 1 - quarter].value;
    const pivot = a < b ? (b < c ? b : (a < c ? c : a))
                        : (a < c ? a : (b < c ? c : b));

    size_t i;
    upper = rows.length;

    while (i < upper)
    {
        const value = rows[i].value;
        if (value < pivot)
        {
            leftMass += rows[i].cumulative;
            swap(rows[i++], rows[lower++]);
        }
        else if (value > pivot)
            swap(rows[i], rows[--upper]);
        else
            equalMass += rows[i++].cumulative;
    }

    return pivot;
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

private bool tryWeightedBatch(WeightInterpretation interpretation, QuantileAlgo algorithm, Workspace, Levels, F)(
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
    if (!levels.length || levels.length > maxWeightedBatch)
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

// Copy the validated positive-weight observations in preparation for queries.
// The caller retains ownership; evaluation never changes these entries.
private auto prepareWeightedQuantileWorkspace(
    WeightInterpretation interpretation, QuantileAlgo algorithm, RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Workspace, Values, Masses, BatchArgs...)(
    scope Workspace workspace, scope Values values, scope Masses masses, real maximum, scope auto ref BatchArgs batchArgs)
{
    import mir.ndslice.sorting: sort;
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
            static if (BatchArgs.length)
                if (tryWeightedBatch!(interpretation, algorithm)(workspace, maximum, batchArgs[0], batchArgs[1]))
                {
                    batchArgs[1].ready = true;
                    return WeightedQuantileState!(interpretation, algorithm).init;
                }
            sort!(weightedEntryLess!Entry)(workspace);
        }
    }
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

private struct FractionalRankState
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

private auto accumulateWeightedQuantileMasses(WeightInterpretation interpretation, QuantileAlgo algorithm,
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
        if (algorithm == QuantileAlgo.type3 || minimum / maximum <= real.epsilon * cumulativeWeights.length)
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

private auto accumulateCumulativeQuantileMasses(WeightInterpretation interpretation, QuantileAlgo algorithm,
    Cumulative, Upper = typeof(null))(scope Cumulative cumulativeWeights, real maximum, scope Upper upperWeights = Upper.init)
{
    enum uniform = isWeightedUniformQuantile!algorithm;
    WeightedQuantileState!(interpretation, algorithm) state;
    static if (interpretation == WeightInterpretation.relative)
    {
        static if (isWeightedInverseCDF!algorithm || algorithm == QuantileAlgo.trimmedHarrellDavis)
        {
            import std.math: frexp;
            int exponent;
            // If maximum = fraction * 2^exponent, this gives 2^(exponent-1)
            // exactly, including for a subnormal maximum. The largest scaled
            // weight lies in [1, 2), and exact CDF and trimming edges survive
            // normalization without a per-row exponent adjustment.
            const divisor = maximum / (2 * frexp(maximum, exponent));
        }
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
    else
    {
        Summator!(real, Summation.kahan) cumulative;
        scope auto normalized = cumulativeWeights.vmap(scaleMass);
        cumulativeSumInto(normalized, cumulativeWeights, cumulative);
    }
    static if (weightedQuantileUsesEffectiveSize!(interpretation, algorithm))
    {
        static if (algorithm == QuantileAlgo.trimmedHarrellDavis)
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
    import std.math : ldexp;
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

    // Extract only the representable quotient bits. The exact remainder
    // decides rounding even when the ratio is adjacent to a subnormal tie.
    real fraction(const ref Mass part)
    {
        import std.algorithm.comparison : min;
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
    if (remaining <= complement)
        return interpolateQuantile!F(workspace[row].value, workspace[row + 1].value, fraction(remaining));
    return interpolateQuantile!F(workspace[row + 1].value, workspace[row].value, fraction(complement));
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

private F preparedWeightedQuantileAt(F, WeightInterpretation interpretation, QuantileAlgo algorithm, Workspace, P, State)(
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
private auto weightedObservationSlice(Data)(return scope auto ref Data data)
{
    import mir.primitives : DeepElementType;
    import std.traits : Unqual;
    alias Values = typeof(quantileSlice(data));
    static assert(is(Unqual!(DeepElementType!Data) == Unqual!(DeepElementType!Values)),
        "Weighted quantile input conversion changes its element type. " ~
        "Convert the input to a Mir slice explicitly before calling.");
    return quantileSlice(data);
}

private enum WeightedQuantilePreparation { automatic, sortFirst, assumeSorted }

private auto allocatedWeightedQuantile(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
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
        (algorithm == QuantileAlgo.trimmedHarrellDavis && is(F == QuantileLocation!Element))),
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
    {
        enum selectBatch = preparation == WeightedQuantilePreparation.automatic &&
            (selectFrequency || selectRelative);
        static if (selectBatch)
            alias levels = probabilities;
    }
    else
    {
        scope auto levels = quantileSlice(probabilities);
        enum selectBatch = preparation == WeightedQuantilePreparation.automatic &&
            (selectFrequency || selectRelative) &&
            isPointer!(IteratorOf!(typeof(levels)));
    }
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
        const state = accumulateWeightedQuantileWorkspace!(interpretation, algorithm, method)(workspace, input.maximum);
    }
    else static if (selectBatch)
    {
        WeightedBatchResult!(Unqual!F) batch;
        const state = prepareWeightedQuantileWorkspace!(interpretation, algorithm, method)(
            workspace, values.lightScope, masses.lightScope, input.maximum, levels, batch);
    }
    else
        const state = prepareWeightedQuantileWorkspace!(interpretation, algorithm, method)(
            workspace, values.lightScope, masses.lightScope, input.maximum);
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
            if (batch.ready)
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
            if (batch.ready)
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

private auto dispatchWeightedQuantile(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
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
    private Values values;
    private Weights weights;
    @disable this();

    private this(return scope Values values, return scope Weights weights)
    {
        this.values = values;
        this.weights = weights;
    }
}

private template isSortedWeightedObservations(T)
{
    import std.traits : isInstanceOf;
    enum isSortedWeightedObservations = isInstanceOf!(SortedWeightedObservations, T);
}

/++
Mark aligned observations and weights as ordered for weighted quantile, median,
and interquartile range queries across allocation policies.
The factory copies the slice descriptors without allocating or sorting rows.
Pass a static array as an explicit slice, for example $(D values[]). As with
$(LREF weightedQuantileAssumeSorted), ordering is checked during the query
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
    const int[4] values = [1, 2, 2, 5], weights = [1, 3, 7, 2];
    auto rows = assumeWeightedSorted(values[], weights[]);
    assert(weightedQuantile(rows, 0.5) == 2);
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

/++ Compute quantiles of the sample represented by occurrence counts without expanding it.
Types 1 through 3 select the same ranks as $(LREF quantile) on the expanded sample.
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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

/// Counts repeat observations in the sample used for interpolation.
version (mir_stat_test) @safe pure nothrow unittest
{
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

/++
Compute weighted quantile estimates with GC-allocated scratch and results.

Pass observations first, then weights, followed by probabilities, as in
`weightedQuantile(data, weights, probabilities)`. This matches the data-first
argument order of weighted means and sums.

Use weights to change the probability mass assigned to observations, for example
when reweighting simulated outcomes. $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1))
returns observed values without interpolation; it is the relative-weight default.
With equal weights, this matches ordinary type 1, not the interpolating type 7
default of $(LREF quantile). Select $(LINK2 #.QuantileAlgo.type7, $(D QuantileAlgo.type7))
explicitly when that equal-weight convention is wanted.

Use $(LREF frequencyQuantile) for counts of repeated observations; its
default algorithm is type7, matching ordinary quantile. For values [0, 10] and
counts [2, 2], frequency type7 gives a first quartile of 0, as for [0, 0, 10, 10].
Relative type7 gives 2.5 because the weights describe emphasis on two rows.

For relative types 4 through 9, the Akinshin estimator uses the selected
Hyndman-Fan rank with the Kish effective sample size. Each observation contributes
in proportion to the overlap of its cumulative weight interval with the rank
window. Equal positive weights recover the ordinary estimator. The endpoints
return the positive-weight extrema, which can differ from the interior limits.

An optional result type comes first, followed by the estimator. The default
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
otherwise exactly representable weights. The compensated uniform-window path also uses a power-of-two scale.
Other effective-size calculations divide by the largest weight. For type1 and type2, compare the query with the cumulative mass of each
distinct outcome divided by total mass, rounded to the probability type promoted
to at least double. Type 2 also averages immediately below an isolated boundary
when the ordinary type 2 tolerance reaches it. If adjacent boundaries coincide
in query precision, compare their $(TT real) ratios and average only at equality.
Rounding and underflow can affect tiny masses or
probabilities close to a boundary; arbitrary rescaling is not promised to give
bitwise-identical results. Endpoints select the extrema of positive-weight data.
Signed zeros compare equal; the sign of a selected zero is unspecified.

All requested probabilities share one workspace ordered by value, then by weight.
Preparation takes linear time when the positive-weight entries can be used
directly or reversed. Other inputs use the usual sort, including equal-weight
ties between opposite signed zeros. For n observations and k probabilities,
the following bounds include the cost of sorting.
Relative type1 and type2 and the supported frequency algorithms take
$(TT O(n log n + k log n)) time. Harrell-Davis takes
$(TT O(n log n + k*n)) time, including beta CDF evaluations, and reuses effective
sample size and cumulative masses across probabilities. Trimmed Harrell-Davis
adds a bounded interval search per probability and skips excluded intervals.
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
    $(LREF QuantileAlgo), $(LREF rcWeightedQuantile), $(LREF makeWeightedQuantile)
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
        rows = paired observations and weights from $(LREF assumeWeightedSorted)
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
        rows = paired observations and weights from $(LREF assumeWeightedSorted)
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

/// Return an observed value at a relative-weight nearest-even rank.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const int[3] x = [0, 10, 20], weights = [1, 2, 1];
    // At p = 0.5 and 0.875, fractional ranks 1.5 and 2.5 both select rank 2.
    assert(rcWeightedQuantile!(QuantileAlgo.type3)(x, weights, 0.5) == 10);
    assert(rcWeightedQuantile!(QuantileAlgo.type3)(x, weights, 0.875) == 10);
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

private auto dispatchSortedWeightedQuantile(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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

    /++ Query an ordered pair constructed with $(LREF assumeWeightedSorted).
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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

    /++ Query an ordered pair constructed with $(LREF assumeWeightedSorted).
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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

    /++ Query an ordered pair constructed with $(LREF assumeWeightedSorted).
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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
        rows = ordered observations and aligned weights borrowed with $(LREF assumeWeightedSorted)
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

private template quantileScratchLengthImpl(WeightInterpretation interpretation = WeightInterpretation.relative,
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

private struct BorrowedWeightedRows(Values, Mass, bool withUpper, SourceWeights = void)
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

private void weightedQuantileIntoImpl(WeightInterpretation interpretation, QuantileAlgo algorithm,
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
        rows = ordered observation/count pair from $(LREF assumeWeightedSorted)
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
        rows = ordered observations and aligned weights borrowed with $(LREF assumeWeightedSorted)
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

private void assumeSortedQuantilesIntoImpl(WeightInterpretation interpretation, QuantileAlgo algorithm,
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

/// Frequency counts reproduce repeated observations without allocating them.
/// Unlike probability weights, scaling frequencies can change a quantile.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    const int[2] values = [0, 10], counts = [2, 2], once = [1, 1];
    alias frequency = frequencyQuantile!(QuantileAlgo.type7);
    assert(frequency(values, counts, 0.25) == 0);
    assert(frequency(values, once, 0.25) == 2.5);
    assert(weightedQuantile!(QuantileAlgo.type7)(values, counts, 0.25) == 2.5);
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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
        rows = ordered paired views from $(LREF assumeWeightedSorted)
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
        rows = ordered paired views from $(LREF assumeWeightedSorted)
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

/// Select what the weights mean separately from the interpolation convention.
@safe pure nothrow unittest
{
    alias Q = QuantileAlgo;
    int[2] values = [0, 10], counts = [2, 2];
    // Counts represent [0, 0, 10, 10]. Type 7 selects ranks in that sample.
    assert(frequencyQuantile!(Q.type7)(values, counts, 0.25) == 0);
    assert(frequencyQuantile!(double, Q.type7)(values, counts, 0.25) == 0);
    assert(frequencyQuantile(values, counts, 0.25) == 0);
    // Relative weights instead give equal emphasis to two observations.
    assert(weightedQuantile!(Q.type7)(values, counts, 0.25) == 2.5);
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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
        rows = ordered observations and aligned weights borrowed with $(LREF assumeWeightedSorted)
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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
        rows = ordered paired views from $(LREF assumeWeightedSorted)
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
        rows = ordered paired views from $(LREF assumeWeightedSorted)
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

    // A conversion that preserves the element type remains valid.
    auto unchanged = PackedMeasurements!false(raw[]);
    assert(rcWeightedQuantile(unchanged, weights, 0.5) == 3);
    assert(weightedMedianAssumeSorted(unchanged, weights) == 3);
    assert(weightedInterquartileRangeAssumeSorted(unchanged, weights) == 4);
    static assert(!__traits(compiles, weightedInterquartileRangeAssumeSorted(packed, weights)));
    assert(weightedInterquartileRangeAssumeSorted(packed.asSlice, weights) == 2);

    // Weight adapters may expose a different numeric type through their slice.
    assert(weightedInterquartileRangeAssumeSorted(raw, packed) ==
        weightedInterquartileRange(raw, packed));

    auto decoded = packed.asSlice;
    auto gcMedian = weightedQuantile(decoded, weights, 0.5);
    auto rcMedian = rcWeightedQuantile(decoded, weights, 0.5);
    static assert(is(typeof(gcMedian) == double) && is(typeof(rcMedian) == double));
    assert(gcMedian == 1.5 && rcMedian == 1.5);
    // Selecting a different output type remains supported.
    auto explicitMedian = rcWeightedQuantile!float(decoded, weights, 0.5);
    static assert(is(typeof(explicitMedian) == float));
    assert(explicitMedian == 1.5f);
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

    /++ Query a borrowed pair from $(LREF assumeWeightedSorted).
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
        rows = ordered observations and aligned weights borrowed with $(LREF assumeWeightedSorted)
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

/++
An owning snapshot for repeated unweighted quantiles, medians, and IQRs.

Construct with $(LREF quantileTable), $(LREF rcQuantileTable), or
$(LREF makeQuantileTable). Construction copies the observations without
sorting them. A query selects the required ranks and remembers intermediate
pivots established along the way. Later queries search only unresolved
intervals; querying an established rank again requires no selection.
Interpolation may require two ranks. Quantile algorithms and result types
follow $(LREF quantile); the default is type7.

For example, after finding the median of 1,001 observations, a query for the
90th percentile searches only the upper 500 observations. A second median
query reuses the established middle observation. Unneeded intervals remain
unordered. Queries for many distinct ranks may eventually order the data;
this incremental approach does not guarantee less work than sorting once.

Construction takes O(n) time and stores a copy plus one bit per observation,
rounded up to whole 64-bit words. Queries allocate no memory. Boundary lookup
scans at most the bitmap words covering the unresolved interval, then uses
the existing partition selection algorithm on that interval. Repeated ranks
are read in O(1) time. Use ordinary quantile functions for isolated queries
when retaining the observations and selection state is unnecessary.

Queries modify internal state and cannot be called on a const table. Copies
share both observations and partition state; queries through one copy benefit
the others. Do not query shared copies concurrently without synchronization.
Changing the original input does not affect the table. GC tables retain
GC-managed storage; RC tables release storage when the last owner is destroyed.
Custom tables require explicit disposal with their allocator.

Inputs must be nonempty and numeric, and must not contain NaNs. Infinities
are accepted; interpolation and subtraction follow the existing quantile
rules. Singleton tables return their observation for every quantile; their
IQR is zero for finite values and NaN for an infinite value.
+/
struct QuantileTable(Iterator, BitmapIterator, bool customAllocated = false)
{
    private import std.traits: isNumeric, Unqual;
    private Slice!Iterator observations;
    private Slice!BitmapIterator established;
    private alias Element = Unqual!(typeof(observations).DeepElement);

    private this(Slice!Iterator values, Slice!BitmapIterator bitmap)
    {
        import core.lifetime: move;
        observations = values.move;
        established = bitmap.move;
    }

    /// Number of retained observations.
    @property size_t length() const @safe pure nothrow @nogc { return observations.length; }

    /++ Query a scalar floating-point probability in [0, 1]. F optionally
    specifies the result type. Type 1 and type 3 preserve the observation type
    by default; other algorithms return a floating-point result. +/
    auto quantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability)
        if (isHyndmanFanQuantile!algorithm && isNumeric!F && isFloatingPoint!P &&
            (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3))
    {
        assert(length > 0, "QuantileTable: table must not be empty");
        assert(probability >= 0 && probability <= 1, "QuantileTable: probability must be in [0, 1]");
        if (length == 1) return cast(F) observations[0];
        return selectQuantileImpl!(algorithm, F, true)(
            observations.lightScope, probability, established.lightScope.field);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability)
        if (isHyndmanFanQuantile!algorithm && isFloatingPoint!P)
    {
        return quantile!(quantileType!(Element, algorithm), algorithm)(probability);
    }

    /// Median with the same midpoint calculation and result type as median.
    auto median(F = Element)() if (isNumeric!F)
    {
        alias Result = meanType!F;
        assert(length > 0, "QuantileTable: table must not be empty");
        if (length == 1) return cast(Result) observations[0];
        const parts = selectQuantileImpl!(QuantileAlgo.type2, void, true)(
            observations.lightScope, 0.5, established.lightScope.field);
        return parts.fraction == 0 ? cast(Result) parts.low : medianMidpoint!Result(parts.low, parts.high);
    }

    /// Difference between the 75th and 25th percentiles, matching interquartileRange.
    auto interquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type7)()
        if (isHyndmanFanQuantile!algorithm && isNumeric!F)
    {
        alias Result = quantileType!(F, algorithm);
        assert(length > 0, "QuantileTable: table must not be empty");
        if (length == 1) return cast(Result)(observations[0] - observations[0]);
        return cast(Result) preparedQuantileSpread!(Result, algorithm, true)(
            observations.lightScope, 0.25, 0.75, established.lightScope.field);
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = QuantileAlgo.type7)()
        if (isHyndmanFanQuantile!algorithm)
    {
        return interquartileRange!(quantileType!(Element, algorithm), algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release both allocations with the allocator used at construction.
        Call once for shared storage after all copies are no longer needed.
        Other copies become invalid. The allocator's backing state must remain
        valid until disposal. GC and RC tables do not expose this operation. +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            if (established.length) releaseQuantiles(allocator, established);
            established = typeof(established).init;
            if (observations.length) releaseQuantiles(allocator, observations);
            observations = typeof(observations).init;
        }
    }
}

/// Request new summaries over time without sorting the whole input first.
@safe pure nothrow unittest
{
    auto table = quantileTable([10, 0, 6, 2]);
    assert(table.median == 4);
    assert(table.interquartileRange == 5.5);
    assert(table.quantile(0.25) == 1.5);
    assert(table.quantile!(QuantileAlgo.type1)(0.25) == 0);
    assert(table.median == 4);
}

/++ Copy observations into a GC-managed $(LREF QuantileTable).
Inputs are flattened in iteration order and are not modified. Construction
does not sort or partition. The table retains its copy for future queries.
There is no allowModifySlice option: this factory always owns a snapshot.

Params:
    data = nonempty numeric observations without NaNs
+/
auto quantileTable(Data)(scope auto ref Data data)
{
    QuantileContext context;
    return allocatedQuantileTable!(QuantileAllocation.gc)(context, data);
}

/++ Like $(LREF quantileTable), with reference-counted storage.
Use for deterministic release without the garbage collector. +/
auto rcQuantileTable(Data)(scope auto ref Data data)
{
    QuantileContext context;
    return allocatedQuantileTable!(QuantileAllocation.rc)(context, data);
}

/// Copies share incremental selection work and retain ownership independently.
@safe pure nothrow @nogc unittest
{
    const int[5] data = [8, 0, 6, 2, 4];
    auto first = rcQuantileTable(data);
    auto second = first;
    assert(first.median == 4);
    // This query can reuse the middle rank established through first.
    assert(second.quantile(0.75) == 6);
    first = typeof(first).init;
    assert(second.median == 4);
}

/++ Like $(LREF quantileTable), using a custom allocator for the observations
and bitmap. Use for an arena, pool, or another allocation policy. Release the
storage with `table.dispose(allocator)` after all shared copies are no longer
needed. Temporary allocators must leave their backing state valid. +/
auto makeQuantileTable(Allocator, Data)(auto ref Allocator allocator, scope auto ref Data data)
{
    return allocatedQuantileTable!(QuantileAllocation.custom)(allocator, data);
}

///
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    const int[4] data = [10, 0, 6, 2];
    auto table = makeQuantileTable(Mallocator.instance, data);
    scope(exit) table.dispose(Mallocator.instance);
    assert(table.median == 4);
}

private auto allocatedQuantileTable(QuantileAllocation allocation, Context, Data)(
    ref Context context, scope auto ref Data data)
{
    import std.traits: Unqual, isNumeric;
    import mir.ndslice.slice: IteratorOf;
    import mir.ndslice.topology: flattened;
    import core.lifetime: move;
    import std.math: isNaN;
    scope auto source = quantileSlice(data);
    scope auto flat = source.lightScope.flattened;
    alias Element = Unqual!(typeof(flat).DeepElement);
    static assert(isNumeric!Element, "QuantileTable requires numeric observations");
    assert(flat.length > 0, "QuantileTable: observations must not be empty");
    // Validate before allocating so assertion failures need not unwind owners.
    static if (isFloatingPoint!Element)
        foreach (i; 0 .. flat.length)
            assert(!isNaN(flat[i]), "QuantileTable: observations must not contain NaNs");
    auto values = allocateQuantiles!(Element, allocation)(context, flat.length);
    static if (allocation == QuantileAllocation.custom)
        scope(failure) releaseQuantiles(context, values);
    auto bitmap = allocateQuantiles!(ulong, allocation)(context,
        quantileScratchLength(flat.length));
    static if (allocation == QuantileAllocation.custom)
        scope(failure) releaseQuantiles(context, bitmap);
    values.lightScope[] = flat;
    return QuantileTable!(IteratorOf!(typeof(values)), IteratorOf!(typeof(bitmap)),
        allocation == QuantileAllocation.custom)(values.move, bitmap.move);
}

// Selecting the median also fixes the next quartile's rank in this workspace.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    int[5] data = [10, 0, 30, 20, 40];
    auto table = rcQuantileTable(data);
    assert(table.quantile(0.5) == 20);
    assert(table.established[0] & (1UL << 3));
    const cached = table.established[0];
    assert(table.quantile(0.75) == 30 && table.established[0] == cached);

    double[1] levels = [0.5], output;
    ulong[1] scratch;
    quantileInto(data, levels, output, scratch[]);
    assert(output[0] == 20 && (scratch[0] & (1UL << 3)));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.sorting: sort;
    // Exercise bitmap word boundaries, tied observations, and all algorithms.
    long[129] original, ordered;
    foreach (i, ref x; original) x = cast(long)((i * 97 + 31) % 113) - 50;
    foreach (n; [2, 3, 4, 63, 64, 65, 127, 128, 129])
    {
        ordered[0 .. n] = original[0 .. n];
        ordered[0 .. n].sliced.sort;
        auto table = rcQuantileTable(original[0 .. n]);
        foreach (i; 0 .. n)
            assert(table.observations[i] == original[i]);
        foreach (word; table.established) assert(word == 0);
        static foreach (member; __traits(allMembers, QuantileAlgo))
        static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
        {{
            enum algorithm = __traits(getMember, QuantileAlgo, member);
            foreach (p; [1.0, 0.5, 0.25, 0.75, 0.0, 0.1, 0.9, 0.5])
                assert(table.quantile!(real, algorithm)(p) == rcquantile!(real, algorithm)(original[0 .. n], p));
            assert(table.interquartileRange!(real, algorithm) == rcInterquartileRange!(real, algorithm)(original[0 .. n].sliced));
            // Established order statistics must survive queries with other conventions.
            foreach (rank; 0 .. n)
                if (table.established[rank / 64] & (1UL << (rank % 64)))
                    assert(table.observations[rank] == ordered[rank]);
        }}
        assert(table.median == rcMedian(original[0 .. n]));
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    int[1001] input;
    foreach (i, ref x; input) x = cast(int)((i * 997 + 37) % input.length);
    auto owner = rcQuantileTable(input);
    auto table = owner;
    owner = typeof(owner).init;
    assert(table.median == 500);
    int[500] lower;
    foreach (i; 0 .. lower.length) lower[i] = table.observations[i];
    assert(table.quantile(0.9) == 900);
    foreach (i; 0 .. lower.length) assert(lower[i] == table.observations[i]);
    int[1001] snapshot;
    foreach (i; 0 .. snapshot.length) snapshot[i] = table.observations[i];
    assert(table.median == 500);
    foreach (i; 0 .. snapshot.length) assert(snapshot[i] == table.observations[i]);
    auto copy = table;
    assert(copy.quantile(0.1) == 100);
    foreach (i; 0 .. table.established.length)
        assert(copy.established[i] == table.established[i]);
    input[] = 0;
    assert(table.median == 500);
    const frozen = table;
    static assert(!__traits(compiles, frozen.quantile(0.5)));

    int[8] strided = [10, 99, 0, 99, 6, 99, 2, 99];
    auto strides = rcQuantileTable(strided[].sliced.stride(2));
    assert(strides.median == 4 && strides.interquartileRange == 5.5);
    static assert(is(typeof(strides.median!int()) == double));
    static assert(is(typeof(strides.interquartileRange!int()) == double));
    assert(strides.median!int == 4 && strides.interquartileRange!int == 5.5);
    auto matrix = rcQuantileTable(strided[].sliced(2, 4));
    assert(matrix.length == 8 && matrix.median == rcMedian(strided));
    const long[2] extremes = [long.min, long.max];
    auto exact = rcQuantileTable(extremes);
    assert(exact.median == -0.5);
    assert(exact.interquartileRange!(ulong, QuantileAlgo.type1) == ulong.max);
    const long[4] adjacent = [long.max - 3, long.max - 1, long.max - 2, long.max];
    auto narrow = rcQuantileTable(adjacent);
    assert(narrow.interquartileRange == 1.5);
    const float[4] floats = [1, 1 + float.epsilon, 1 + 2 * float.epsilon, 1 + 3 * float.epsilon];
    auto small = rcQuantileTable(floats);
    assert(small.interquartileRange == 1.5f * float.epsilon);
    // Explicit integral output on floating observations must still use the
    // cached selector, preserving every previously established boundary.
    assert(small.interquartileRange!(int, QuantileAlgo.type1) == 0);
    assert(small.interquartileRange == 1.5f * float.epsilon);
    const int[1] singleton = [7];
    auto one = rcQuantileTable(singleton);
    assert(one.quantile(0.0) == 7 && one.quantile(1.0) == 7 && one.median == 7);
    assert(one.interquartileRange == 0);
}

version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.math: isNaN;
    const int[4] input = [10, 0, 6, 2];
    QuantileTestAllocator!() allocator;
    auto table = makeQuantileTable(allocator, input);
    assert(allocator.allocations == 2 && allocator.releases == 0);
    assert(table.median == 4 && table.interquartileRange == 5.5);
    assert(allocator.allocations == 2 && allocator.releases == 0);
    table.dispose(allocator);
    assert(allocator.releases == 2 && table.length == 0);
    table.dispose(allocator);
    assert(allocator.releases == 2);
    assertThrown!AssertError(table.median);

    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(makeQuantileTable(failing, input));
    assert(failing.allocations == 2 && failing.releases == 1);
    static int readValue(int x)
    {
        if (x == 6) throw new Exception("input read failure");
        return x;
    }
    QuantileTestAllocator!() inputFailure;
    assertThrown!Exception(makeQuantileTable(inputFailure, input[].sliced.map!readValue));
    assert(inputFailure.allocations == 2 && inputFailure.releases == 2);

    assertThrown!AssertError(quantileTable(cast(int[]) null));
    assertThrown!AssertError(quantileTable([1.0, double.nan]));
    auto gcTable = quantileTable(input);
    foreach (bad; [double.nan, double.infinity, -0.1, 1.1])
        assertThrown!AssertError(gcTable.quantile(bad));
    static assert(!__traits(compiles, gcTable.quantile!(int*, QuantileAlgo.type1)(0.5)));
    static assert(!__traits(compiles, gcTable.quantile!int(0.5)));
    auto infinite = quantileTable([double.infinity]);
    assert(infinite.quantile(0.5) == double.infinity && isNaN(infinite.interquartileRange));
}

// Every rank is selected through alternating copies, including the boundaries
// between bitmap words. Ownership changes must keep data and bitmap paired.
version(mir_stat_test)
@safe pure nothrow unittest
{
    import std.meta: AliasSeq;
    import core.lifetime: move;
    static foreach (factory; AliasSeq!(quantileTable, rcQuantileTable))
    {{
        int[129] input;
        foreach (i, ref value; input) value = cast(int)((i * 37) % input.length);
        auto first = factory(input);
        auto second = first;
        input[] = -1;
        foreach (i; 0 .. 129)
        {
            const rank = (i * 53 + 7) % 129;
            const p = (rank + 0.5) / 129;
            const actual = i % 2 ? first.quantile!(QuantileAlgo.type1)(p) :
                second.quantile!(QuantileAlgo.type1)(p);
            assert(actual == rank);
            foreach (j; 0 .. 129)
            {
                if (first.established[j / 64] & (1UL << (j % 64)))
                    assert(first.observations[j] == j && second.observations[j] == j);
            }
            foreach (j; 0 .. first.established.length)
                assert(first.established[j] == second.established[j]);
            if (i % 16 == 0)
                assert(first.median == 64 && second.interquartileRange == 64);
        }
        const int[3] replacement = [-10, -30, -20];
        first = factory(replacement);
        assert(first.median == -20);
        assert(second.median == 64 && second.interquartileRange == 64);
        auto retained = second.move;
        second = typeof(second).init;
        assert(retained.quantile(0.0) == 0 && retained.quantile(1.0) == 128);
    }}
}

version(mir_stat_test)
@system pure nothrow unittest
{
    const int[5] input = [8, 0, 6, 2, 4];
    QuantileTestAllocator!() allocator;
    auto first = makeQuantileTable(allocator, input);
    auto second = first;
    assert(first.median == 4 && second.interquartileRange == 4);
    // A custom table copy does not become a second allocation owner.
    first = typeof(first).init;
    assert(second.quantile(0.75) == 6);
    assert(allocator.allocations == 2 && allocator.releases == 0);
    second.dispose(allocator);
    assert(allocator.releases == 2);
}

/++
An owning snapshot for repeated weighted quantiles, medians, and IQRs.

Construct with $(LREF weightedQuantileTable), $(LREF rcWeightedQuantileTable),
or $(LREF makeWeightedQuantileTable). Construction copies positive-weight
observations into O(n) storage. Entries already ordered by value and then by
weight take O(n) time to prepare, including reverse-ordered entries. Other
inputs use the usual sort, as do equal-weight ties between opposite signed zeros.
Later changes to the inputs do not affect the table. Each scalar query takes
O(log n) time and allocates no memory.

Use $(LREF weightedQuantileTable) for probabilities or relative emphasis and choose the estimator at each query: scaling all weights by the same positive factor leaves the
mathematical definition unchanged. Relative tables support `type1` and
`type2`. With observations [0, 10] and equal weights, the first
selects 0 at probability 0.5. The second averages at the exact split and gives
5. Relative tables use type1 for quantiles and IQR, and type2
for the median.

Use $(LREF frequencyQuantileTable) for counts of repeated observations. With values
[0, 10] and counts [1, 3], the represented sample is [0, 10, 10, 10].
Frequency tables store exact cumulative counts so that expanded-sample
queries can locate ranks without expanding that sample. Quantiles and IQR
default to type 7. The median is the median of the expanded sample.

For one batch of known probabilities, $(LREF weightedQuantile) already shares
preparation; use a table when queries arrive separately or the data are reused.
The numerical limits of $(LREF weightedQuantile) also apply here.

Queries are read-only and can be called on a const table. Copying a table
shares its prepared storage without copying or sorting the observations
again. GC tables retain GC-managed storage;
RC copies retain reference-counted storage until the last owner is destroyed.
Custom-allocated tables require explicit disposal with their allocator.
An uninitialized or disposed table cannot be queried.
+/
struct WeightedQuantileTable(Iterator, bool customAllocated = false)
{
    private alias State = WeightedQuantileTableImpl!(Iterator, customAllocated, WeightInterpretation.relative);
    private State state;

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = optional result type; type1 defaults to the observation type
        algorithm = type1 (default) or type2
        probability = floating-point probability in [0, 1]
    Returns:
        The quantile at the requested probability. Endpoints select the positive-weight extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = QuantileAlgo.type1, P)(P probability) const
        if (__traits(compiles, state.quantile!(F, algorithm)(probability)))
    {
        return state.quantile!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = QuantileAlgo.type1, P)(P probability) const
        if (__traits(compiles, state.quantile!algorithm(probability)))
    {
        return state.quantile!algorithm(probability);
    }

    /++ Params:
        F = floating-point result type, inferred from observations when omitted
    Returns:
        The averaged inverse CDF at probability 0.5.
    +/
    auto median(F = quantileType!(typeof(state.entries[0].value), QuantileAlgo.type7))() const
        if (isFloatingPoint!F)
    {
        return state.median!F();
    }

    /++ Params:
        F = optional result type; type1 defaults to the observation type
        algorithm = type1 (default) or type2
    Returns:
        The third quartile minus the first quartile.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type1)() const
        if (__traits(compiles, state.interquartileRange!(F, algorithm)()))
    {
        return state.interquartileRange!(F, algorithm)();
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = QuantileAlgo.type1)() const
        if (__traits(compiles, state.interquartileRange!algorithm()))
    {
        return state.interquartileRange!algorithm();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            state.dispose(allocator);
        }
    }
}

/// Owning table for repeated queries over occurrence counts.
struct FrequencyQuantileTable(Iterator, bool customAllocated = false)
{
    private alias State = WeightedQuantileTableImpl!(Iterator, customAllocated, WeightInterpretation.frequency);
    private State state;

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
        algorithm = any QuantileAlgo estimator (default type7)
        probability = floating-point probability in [0, 1]
    Returns:
        The quantile at the requested probability. Endpoints select the positive-weight extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability) const
        if (__traits(compiles, state.quantile!(F, algorithm)(probability)))
    {
        return state.quantile!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability) const
        if (__traits(compiles, state.quantile!algorithm(probability)))
    {
        return state.quantile!algorithm(probability);
    }

    /++ Params:
        F = floating-point result type, inferred from observations when omitted
    Returns:
        The median of the expanded sample.
    +/
    auto median(F = quantileType!(typeof(state.entries[0].value), QuantileAlgo.type7))() const
        if (isFloatingPoint!F)
    {
        return state.median!F();
    }

    /++ Params:
        F = optional result type; types 1 and 3 preserve the observation type by default
        algorithm = any QuantileAlgo estimator (default type7)
    Returns:
        The expanded-sample third quartile minus the first, computed from the stored cumulative counts.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type7)() const
        if (__traits(compiles, state.interquartileRange!(F, algorithm)()))
    {
        return state.interquartileRange!(F, algorithm)();
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = QuantileAlgo.type7)() const
        if (__traits(compiles, state.interquartileRange!algorithm()))
    {
        return state.interquartileRange!algorithm();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            state.dispose(allocator);
        }
    }
}

private struct WeightedQuantileTableImpl(Iterator, bool customAllocated = false,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    private import std.traits: isNumeric;
    private Slice!Iterator entries;
    private alias Element = typeof(typeof(entries).DeepElement.init.value);

    private enum defaultAlgorithm = weightedTableDefault!interpretation;
    private enum supports(QuantileAlgo algorithm) =
        interpretation == WeightInterpretation.frequency
            ? validWeightedQuantileOptions!(interpretation, algorithm)
            : isWeightedInverseCDF!algorithm;

    private this(Slice!Iterator storage)
    {
        import core.lifetime: move;
        entries = storage.move;
    }

    /// Number of positive-weight input rows, including ties. A row with count 3 contributes one to length.
    @property size_t length() const @safe pure nothrow @nogc
    {
        return entries.length;
    }

    /++ Query a scalar floating-point probability in [0, 1]. The endpoints
    return the smallest and largest positive-weight observations.
    F optionally specifies the
    result type. Without F, types 1 and 3 preserve the observation type and
    interpolating algorithms use the same floating result type as weightedMedian. +/
    auto quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability) const
        if (supports!algorithm &&
            (selectsObservation!algorithm || isFloatingPoint!F) && isNumeric!F && isFloatingPoint!P)
    {
        assert(length > 0, "WeightedQuantileTable: table must not be empty");
        return weightedQuantileAt!(F, interpretation, algorithm)(entries.lightScope, probability, 1);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability) const
        if (supports!algorithm && isFloatingPoint!P)
    {
        alias F = WeightedQuantileResult!(Element[], algorithm);
        return quantile!(F, algorithm)(probability);
    }

    /// Median using type2 for relative weights or the expanded-sample median for counts.
    auto median(F = quantileType!(Element, QuantileAlgo.type7))() const
        if (isFloatingPoint!F)
    {
        static if (interpretation == WeightInterpretation.frequency)
            return quantile!(F, QuantileAlgo.type7)(0.5);
        else
            return quantile!(F, QuantileAlgo.type2)(0.5);
    }

    /// Difference between the 75th and 25th percentiles, matching weightedInterquartileRange.
    F interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)() const
        if (supports!algorithm &&
            (isFloatingPoint!F || (selectsObservation!algorithm && (interpretation == WeightInterpretation.frequency || isIntegral!Element) && isIntegral!F)))
    {
        static if (interpretation == WeightInterpretation.frequency)
        {
            assert(length, "frequencyInterquartileRange: table is empty");
            static if (isHarrellDavis!algorithm)
                return harrellDavisSpread!(F, algorithm, true)(entries.lightScope, 0.25, 0.75);
            else
            {
                alias Parts = QuantileParts!(Element, real);
                auto at(double p)
                {
                    return weightedQuantileAt!(Parts, interpretation, algorithm)(entries.lightScope, p, 1);
                }
                return quantileSpreadFromParts!(F, real)(at(0.25), at(0.75));
            }
        }
        else static if (algorithm == QuantileAlgo.type1 && isIntegral!Element)
        {
            const lower = quantile!Element(0.25);
            const upper = quantile!Element(0.75);
            const ulong distance = cast(ulong) upper - cast(ulong) lower;
            static if (isIntegral!F)
                assert(distance <= F.max, "weightedInterquartileRange: result is out of range");
            return cast(F) distance;
        }
        else
            return cast(F)(quantile!(real, algorithm)(0.75) - quantile!(real, algorithm)(0.25));
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)() const
        if (supports!algorithm)
    {
        alias F = WeightedQuantileResult!(Element[], algorithm);
        return interquartileRange!(F, algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release custom storage with the allocator used at construction.
        Call exactly once for shared storage, after all copies are no longer
        needed. Other copies become invalid. The allocator's backing state
        must remain valid until disposal. GC and RC tables do not expose
        this operation. +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            if (entries.length)
                releaseQuantiles(allocator, entries);
            entries = typeof(entries).init;
        }
    }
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
auto frequencyQuantileTable(Data, Counts)(scope auto ref Data data, scope auto ref Counts counts)
{
    return frequencyQuantileTableSortFirst(data, counts);
}

/++
Copy observations and weights into a GC-managed $(LREF WeightedQuantileTable).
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

/++ Like $(LREF weightedQuantileTable), using reference-counted storage.
Use this variant for deterministic release without the garbage collector. +/
auto rcWeightedQuantileTable(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights)
{
    return rcWeightedQuantileTableSortFirst(data, weights);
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

private enum weightedTableDefault(WeightInterpretation interpretation) =
    interpretation == WeightInterpretation.frequency ? QuantileAlgo.type7 : QuantileAlgo.type1;

/++ Prepare a reusable expanded-sample quantile table.
Params:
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


/// Queries through copies reuse the same partitions.
@safe pure nothrow unittest
{
    auto table = frequencyQuantileTableByPartition([7, 1, 4], [1, 2, 1]);
    auto copy = table;
    assert(table.median == 2.5);
    assert(copy.quantile(1.0) == 7);
}

/++ Prepare a reusable expanded-sample quantile table.
Params:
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


version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    int[257] values;
    uint[257] counts;
    foreach (i, ref value; values)
    {
        value = cast(int)((113 * i) % values.length);
        counts[i] = cast(uint)(i % 8);
    }
    auto table = rcFrequencyQuantileTableByPartition(values, counts);
    auto copy = table;
    const sorted = rcFrequencyQuantileTableSortFirst(values, counts);
    assert(table.length == sorted.length && table.median == sorted.median);
    table = typeof(table).init;
    values[] = -1;
    foreach (i; 0 .. 1025)
    {
        const p = ((i * 673) % 1025) / 1024.0;
        static foreach (a; [QuantileAlgo.type7, QuantileAlgo.type8])
            assert(copy.quantile!(real, a)(p) is sorted.quantile!(real, a)(p));
    }
    assert(copy.state.nodes.length == maxWeightedPartitions && copy.state.nodes[0].used == copy.state.nodes.length);
    assert(copy.interquartileRange == sorted.interquartileRange);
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
Params:
    allocator = allocator for scratch and any batch result
    data = one-dimensional observations, finite wherever the count is positive; zeros with the same positive count must have the same sign
    counts = aligned nonnegative whole-number counts with a positive total within the limit documented by $(LREF frequencyQuantile)
Returns:
    An owning custom-allocated table for mutable partition queries. Copies share rows and query progress. Dispose once with the original allocator after all copies are finished.
+/
auto makeFrequencyQuantileTableByPartition(Allocator, Data, Counts)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref Counts counts)
{
    return allocatePartitionTable!(QuantileAllocation.custom)(allocator, data, counts);
}


version (mir_stat_test)
@system unittest
{
    import core.exception: AssertError;
    import std.exception: assertThrown;
    double[5] values = [-0.0, 2, -0.0, 0.0, -1];
    int[5] counts = [2, 1, 3, 0, 1];
    QuantileTestAllocator!() allocator;
    auto table = makeFrequencyQuantileTableByPartition(allocator, values, counts);
    const sorted = rcFrequencyQuantileTableSortFirst(values, counts);
    foreach (i; 0 .. 129)
        static foreach (a; [QuantileAlgo.type7, QuantileAlgo.type8])
            assert(table.quantile!(real, a)(i / 128.0) is sorted.quantile!(real, a)(i / 128.0));
    auto copy = table;
    assert(copy.median is sorted.median);
    copy.dispose(allocator);
    assert(allocator.allocations == 2 && allocator.releases == 2 && !copy.length);
    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(makeFrequencyQuantileTableByPartition(failing, values, counts));
    assert(failing.releases == 1);
    auto single = makeFrequencyQuantileTableByPartition(allocator, [-0.0, 4.0], [3, 0]);
    assert(!single.state.nodes.length && single.median is -0.0 && allocator.allocations == 3);
    single.dispose(allocator);
    assert(allocator.releases == 3);
    counts[3] = 1;
    auto mixed = rcFrequencyQuantileTableByPartition(values, counts);
    const eager = rcFrequencyQuantileTableSortFirst(values, counts);
    assert(mixed.state.nodes.length == values.length);
    foreach (i; 0 .. 129)
        static foreach (a; [QuantileAlgo.type7, QuantileAlgo.type8])
            assert(mixed.quantile!(real, a)(i / 128.0) is eager.quantile!(real, a)(i / 128.0));
    counts[3] = counts[0];
    assertThrown!AssertError(rcFrequencyQuantileTableByPartition(values, counts));
}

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
    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(tryMakeWeightedQuantileTableByPartition(failing, values, weights));
    assert(failing.releases == 1);
}

private struct WeightedPartition(Mass)
{
    size_t first, end;
    ubyte left, right;
    ubyte used; // Number of occupied nodes. Only the root uses this field.
    Mass before, through;
}

// All rows in this pivot group compare equal to zero.
private bool hasOppositeZero(Rows, T)(Rows rows, T pivot)
{
    foreach (i; 0 .. rows.length)
        if (rows[i].value !is pivot) return true;
    return false;
}

private enum maxWeightedPartitions = 64;

private auto findWeightedPartition(bool byIndex = false, Rows, Nodes, Mass, Target)(Rows rows, Nodes nodes, Mass total, Target target)
{
    size_t low, high = rows.length;
    Mass base = 0;
    ubyte id = nodes[0].used ? 1 : 0, parent;
    bool left;
    while (true)
    {
        WeightedPartition!Mass hit;
        if (id)
            hit = nodes[id - 1];
        else
        {
            size_t first, end;
            Mass below, equal;
            const pivot = partitionWeightedRows(rows[low .. high], first, end, below, equal);
            static if (is(Mass == ulong) && isFloatingPoint!(typeof(pivot)))
                if (pivot == 0 && hasOppositeZero(rows[low + first .. low + end], pivot))
                {
                    size_t smaller, larger;
                    ulong smallerMass;
                    partitionFrequencyCounts(rows[low + first .. low + end],
                        smaller, larger, smallerMass, equal);
                    end = first + larger;
                    first += smaller;
                    below += smallerMass;
                }
            hit = WeightedPartition!Mass(low + first, low + end, 0, 0, 0, base + below, base + below + equal);
            if (nodes[0].used < nodes.length)
            {
                nodes[nodes[0].used] = hit;
                id = ++nodes[0].used;
                if (parent)
                {
                    if (left) nodes[parent - 1].left = id;
                    else nodes[parent - 1].right = id;
                }
            }
        }
        parent = id;
        static if (byIndex)
        {
            const goLeft = target < hit.first;
            const goRight = target >= hit.end;
        }
        else static if (is(Mass == real))
        {
            const goLeft = hit.first > low && target <= hit.before / total;
            const goRight = hit.end < high && target > hit.through / total;
        }
        else
        {
            const goLeft = target <= hit.before;
            const goRight = target > hit.through;
        }
        if (goLeft)
        {
            id = hit.left;
            high = hit.first;
            left = true;
        }
        else if (goRight)
        {
            id = hit.right;
            low = hit.end;
            base = hit.through;
            left = false;
        }
        else return hit;
    }
}

// Within a tied observation the sorted evaluator orders the raw counts.
private ulong partitionFrequencyCounts(Rows)(Rows rows, out size_t first, out size_t end,
    out ulong below, out ulong equal)
{
    import mir.utility: swap;
    const pivot = rows[rows.length / 2].cumulative;
    size_t i;
    end = rows.length;
    while (i < end)
    {
        const count = rows[i].cumulative;
        if (count < pivot)
        {
            below += count;
            swap(rows[first++], rows[i++]);
        }
        else if (count > pivot)
            swap(rows[i], rows[--end]);
        else
        {
            equal += count;
            ++i;
        }
    }
    return pivot;
}

private bool frequencyRowBoundary(Rows)(Rows rows, ulong target)
{
    while (true)
    {
        size_t first, end;
        ulong below, equal;
        const pivot = partitionFrequencyCounts(rows, first, end, below, equal);
        if (target < below)
            rows = rows[0 .. first];
        else if (target <= below + equal)
            return (target - below) % pivot == 0;
        else
        {
            target -= below + equal;
            rows = rows[end .. $];
        }
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    alias Entry = WeightedQuantileEntry!(int, WeightInterpretation.frequency, QuantileAlgo.type7);
    Entry[3] rows = [Entry(7, 1), Entry(7, 2), Entry(7, 5)];
    // Both ranks lie beyond the first three occurrences. Only rank 8 ends a row.
    assert(!frequencyRowBoundary(rows[].sliced, 4));
    assert(frequencyRowBoundary(rows[].sliced, 8));
}

version (assert)
private bool unambiguousFrequencyZeros(Rows)(Rows rows)
{
    import mir.utility: swap;
    import std.math: signbit;
    size_t zeros;
    foreach (i; 0 .. rows.length)
        if (rows[i].value == 0)
            swap(rows[zeros++], rows[i]);

    bool check(Rows group)
    {
        while (group.length > 1)
        {
            size_t first, end;
            ulong below, equal;
            partitionFrequencyCounts(group, first, end, below, equal);
            const negative = signbit(group[first].value);
            foreach (i; first + 1 .. end)
                if (signbit(group[i].value) != negative) return false;
            // Recurse only on the smaller group to bound stack use.
            auto left = group[0 .. first], right = group[end .. $];
            if (left.length > right.length) swap(left, right);
            if (!check(left)) return false;
            group = right;
        }
        return true;
    }
    return check(rows[0 .. zeros]);
}

/// Owning weighted table with shared mutable partition storage. Serialize queries through copies.
struct PartitionedWeightedQuantileTable(Iterator, StateIterator, bool customAllocated = false)
{
    private alias State = PartitionedWeightedQuantileTableImpl!(Iterator, StateIterator, customAllocated, WeightInterpretation.relative);
    private State state;

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = optional result type; type1 defaults to the observation type
        algorithm = type1 (default) or type2
        probability = floating-point probability in [0, 1]
    Returns:
        The quantile at the requested probability. Endpoints select the positive-weight extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = QuantileAlgo.type1, P)(P probability)
        if (__traits(compiles, state.quantile!(F, algorithm)(probability)))
    {
        return state.quantile!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = QuantileAlgo.type1, P)(P probability)
        if (__traits(compiles, state.quantile!algorithm(probability)))
    {
        return state.quantile!algorithm(probability);
    }

    /++ Params:
        F = floating-point result type, inferred from observations when omitted
    Returns:
        The averaged inverse CDF at probability 0.5.
    +/
    auto median(F = quantileType!(typeof(state.entries[0].value), QuantileAlgo.type7))()
        if (isFloatingPoint!F)
    {
        return state.median!F();
    }

    /++ Params:
        F = optional result type; type1 defaults to the observation type
        algorithm = type1 (default) or type2
    Returns:
        The third quartile minus the first quartile.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type1)()
        if (__traits(compiles, state.interquartileRange!(F, algorithm)()))
    {
        return state.interquartileRange!(F, algorithm)();
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = QuantileAlgo.type1)()
        if (__traits(compiles, state.interquartileRange!algorithm()))
    {
        return state.interquartileRange!algorithm();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            state.dispose(allocator);
        }
    }
}

/// Owning table for repeated queries over occurrence counts.
struct PartitionedFrequencyQuantileTable(Iterator, StateIterator, bool customAllocated = false)
{
    private alias State = PartitionedWeightedQuantileTableImpl!(Iterator, StateIterator, customAllocated, WeightInterpretation.frequency);
    private State state;

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
        algorithm = type1 through type9 (default type7)
        probability = floating-point probability in [0, 1]
    Returns:
        The quantile at the requested probability. Endpoints select the positive-weight extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability)
        if (__traits(compiles, state.quantile!(F, algorithm)(probability)))
    {
        return state.quantile!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability)
        if (__traits(compiles, state.quantile!algorithm(probability)))
    {
        return state.quantile!algorithm(probability);
    }

    /++ Params:
        F = floating-point result type, inferred from observations when omitted
    Returns:
        The median of the expanded sample.
    +/
    auto median(F = quantileType!(typeof(state.entries[0].value), QuantileAlgo.type7))()
        if (isFloatingPoint!F)
    {
        return state.median!F();
    }

    /++ Params:
        F = optional result type; types 1 and 3 preserve the observation type by default
        algorithm = type1 through type9 (default type7)
    Returns:
        The third quartile minus the first quartile.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type7)()
        if (__traits(compiles, state.interquartileRange!(F, algorithm)()))
    {
        return state.interquartileRange!(F, algorithm)();
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = QuantileAlgo.type7)()
        if (__traits(compiles, state.interquartileRange!algorithm()))
    {
        return state.interquartileRange!algorithm();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            state.dispose(allocator);
        }
    }
}

private struct PartitionedWeightedQuantileTableImpl(Iterator, StateIterator, bool customAllocated,
    WeightInterpretation interpretation = WeightInterpretation.frequency)
{
    private Slice!Iterator entries;
    private Slice!StateIterator nodes;
    private typeof(entries[0].cumulative) total;
    private enum defaultAlgorithm = weightedTableDefault!interpretation;
    private import std.traits: isNumeric;
    private enum supports(QuantileAlgo algorithm) = interpretation == WeightInterpretation.frequency
        ? isHyndmanFanQuantile!algorithm : isWeightedInverseCDF!algorithm;
    private alias Element = typeof(entries[0].value);
    private alias A = QuantileAlgo;

    /// Returns: The number of positive-weight rows.
    @property size_t length() const @safe pure nothrow @nogc { return entries.length; }

    /++ Params:
        F = result type; types 1 and 3 default to the observation type
        algorithm = type1 through type9 (default type7) for frequencies; type1 (default) or type2 for relative weights
        probability = finite scalar probability in [0, 1]
    Returns:
        The weighted quantile as F. The endpoints select the minimum and maximum.
    +/
    F quantile(F, A algorithm = defaultAlgorithm, P)(P probability)
        if (supports!algorithm && isNumeric!F && (selectsObservation!algorithm || isFloatingPoint!F) && isFloatingPoint!P)
    {
        assert(length && probability >= 0 && probability <= 1);
        auto rows = entries.lightScope;
        if (length == 1)
        {
            static if (interpretation == WeightInterpretation.frequency && algorithm == A.type2)
                if (probability > 0 && probability < 1 && frequencyQuantileRank!algorithm(total, probability).fraction)
                    return midpoint!F(rows[0].value, rows[0].value);
            return cast(F) rows[0].value;
        }
        auto cache = nodes.lightScope;
        static if (interpretation == WeightInterpretation.frequency)
            return frequencyPartitionQuantile!(F, algorithm)(rows, cache, probability);
        else
            return relativePartitionQuantile!(F, algorithm)(rows, cache, probability);
    }

    private F frequencyPartitionQuantile(F, A algorithm, Rows, Cache, P)(Rows rows, Cache cache, P probability)
    {
        const rank = probability == 0 ? FrequencyQuantileRank(0, 0) :
            probability == 1 ? FrequencyQuantileRank(total - 1, 0) :
            frequencyQuantileRank!algorithm(total, probability);
        const lower = findWeightedPartition(rows, cache, total, rank.index + 1);
        const value = rows[lower.first].value;
        if (!rank.fraction) return cast(F) value;
        if (rank.index + 1 == lower.through)
        {
            const upper = findWeightedPartition(rows, cache, total, rank.index + 2);
            static if (isQuantileParts!F)
                return F(value, rows[upper.first].value, rank.fraction);
            else static if (algorithm == A.type2)
                return midpoint!F(value, rows[upper.first].value);
            else
                return interpolateQuantile!F(value, rows[upper.first].value, rank.fraction);
        }
        static if (isQuantileParts!F)
            return F(value, value, rank.fraction);
        else static if (algorithm == A.type2)
            return midpoint!F(value, value);
        else if (lower.end - lower.first > 1)
        {
            const interpolated = interpolateQuantile!F(value, value, rank.fraction);
            if (interpolated !is cast(F) value &&
                frequencyRowBoundary(rows[lower.first .. lower.end], rank.index + 1 - lower.before))
                return interpolated;
        }
        return cast(F) value;
    }

    private F relativePartitionQuantile(F, A algorithm, Rows, Cache, P)(Rows rows, Cache cache, P probability)
    {
        const lower = findWeightedPartition(rows, cache, total, cast(real) probability);
        auto asGroup(typeof(lower) hit)
        {
            return RelativeCdfGroup!Element(hit.first, hit.end, hit.before, hit.through,
                rows[hit.first].value);
        }
        auto groupAt(size_t index)
        {
            return asGroup(findWeightedPartition!true(rows, cache, total, index));
        }
        if (probability == 0 || probability == 1) return cast(F) rows[lower.first].value;
        return finishRelativeCdfQuery!(F, algorithm, groupAt)(
            asGroup(lower), probability, total, rows.length);
    }

    /// ditto
    auto quantile(A algorithm = defaultAlgorithm, P)(P probability)
        if (supports!algorithm && isFloatingPoint!P)
    {
        return quantile!(WeightedQuantileResult!(Element[], algorithm), algorithm)(probability);
    }

    /++ Params:
        F = floating-point result type
    Returns:
        Expanded-sample type 7 median for frequencies or averaged inverse CDF at 0.5 for relative weights.
    +/
    auto median(F = quantileType!(Element, QuantileAlgo.type7))()
        if (isFloatingPoint!F)
    {
        static if (interpretation == WeightInterpretation.relative)
            return quantile!(F, A.type2)(0.5);
        else return quantile!F(0.5);
    }

    /++ Params:
        F = result type; types 1 and 3 default to the observation type
        algorithm = type1 through type9 (default type7) for frequencies; type1 (default) or type2 for relative weights
    Returns:
        The difference between the third and first quartiles as F.
    +/
    F interquartileRange(F, A algorithm = defaultAlgorithm)()
        if (supports!algorithm &&
            (isFloatingPoint!F || (selectsObservation!algorithm && (interpretation == WeightInterpretation.frequency || isIntegral!Element) && isIntegral!F)))
    {
        static if (interpretation == WeightInterpretation.frequency)
        {
            assert(length, "frequencyInterquartileRange: table is empty");
            alias Parts = QuantileParts!(Element, real);
            if (length == 1) return F(0);
            auto at(double p)
            {
                return frequencyPartitionQuantile!(Parts, algorithm)(entries.lightScope, nodes.lightScope, p);
            }
            return quantileSpreadFromParts!(F, real)(at(0.25), at(0.75));
        }
        else static if (algorithm == QuantileAlgo.type1 && isIntegral!Element)
        {
            const lower = quantile!Element(0.25);
            const upper = quantile!Element(0.75);
            const ulong distance = cast(ulong) upper - cast(ulong) lower;
            static if (isIntegral!F)
                assert(distance <= F.max, "weightedInterquartileRange: result is out of range");
            return cast(F) distance;
        }
        else
            return cast(F)(quantile!(real, algorithm)(0.75) - quantile!(real, algorithm)(0.25));
    }

    /// ditto
    auto interquartileRange(A algorithm = defaultAlgorithm)()
        if (supports!algorithm)
    {
        return interquartileRange!(WeightedQuantileResult!(Element[], algorithm), algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release table storage after all copies are finished.
        Params:
            allocator = allocator used at construction
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            if (nodes.length) releaseQuantiles(allocator, nodes);
            if (entries.length) releaseQuantiles(allocator, entries);
            nodes = typeof(nodes).init;
            entries = typeof(entries).init;
        }
    }
}

private auto allocatePartitionTable(QuantileAllocation allocation,
    WeightInterpretation interpretation = WeightInterpretation.frequency, Context, Data, Weights)(
    ref Context context, scope auto ref Data data, scope auto ref Weights weights)
{
    import core.lifetime: move;
    import mir.ndslice.slice: IteratorOf;
    import std.traits: Unqual, isNumeric;
    enum relative = interpretation == WeightInterpretation.relative;
    enum algorithm = weightedTableDefault!interpretation;
    scope auto values = quantileSlice(data);
    scope auto weightsView = quantileSlice(weights);
    static assert(typeof(values).N == 1 && typeof(weightsView).N == 1);
    alias Element = Unqual!(typeof(values).DeepElement);
    static assert(isNumeric!Element && isNumeric!(typeof(weightsView).DeepElement));
    const input = validateWeightedQuantileInput!(interpretation, algorithm, false, relative)(values.lightScope, weightsView.lightScope);
    alias Entry = WeightedQuantileEntry!(Element, interpretation, algorithm);
    alias Mass = typeof(Entry.init.cumulative);
    alias Rows = typeof(allocateQuantiles!(Entry, allocation)(context, input.count));
    alias Nodes = typeof(allocateQuantiles!(WeightedPartition!Mass, allocation)(context, 1));
    static if (relative)
        alias Table = PartitionedWeightedQuantileTable!(IteratorOf!Rows, IteratorOf!Nodes, allocation == QuantileAllocation.custom);
    else
        alias Table = PartitionedFrequencyQuantileTable!(IteratorOf!Rows, IteratorOf!Nodes, allocation == QuantileAllocation.custom);
    static if (relative)
    {
        import std.typecons: Nullable;
        import std.math: frexp, ldexp;
        if (!input.count) return Nullable!Table.init;
        int exponent;
        frexp(input.maximum, exponent);
    }
    auto rows = allocateQuantiles!(Entry, allocation)(context, input.count);
    static if (allocation == QuantileAllocation.custom)
        scope(failure) releaseQuantiles(context, rows);
    Mass total = 0;
    size_t j;
    version (assert) static if (!relative && isFloatingPoint!Element) { bool positiveZero, negativeZero; }
    foreach (i; 0 .. weightsView.length)
    {
        const weight = weightsView[i];
        if (!weight) continue;
        static if (relative)
            const mass = ldexp(cast(real) weight, 1 - exponent);
        else
            const mass = cast(ulong) weight;
        const value = values[i];
        version (assert) static if (!relative && isFloatingPoint!Element)
            if (value == 0)
            {
                import std.math: signbit;
                if (signbit(value)) negativeZero = true;
                else positiveZero = true;
            }
        rows[j++] = Entry(value, mass);
        total += mass;
    }
    version (assert) static if (!relative && isFloatingPoint!Element)
        assert(!positiveZero || !negativeZero || unambiguousFrequencyZeros(rows.lightScope),
            "ByPartition requires zero observations with the same count to have the same sign");
    Nodes nodes;
    if (input.count > 1)
    {
        const capacity = input.count < maxWeightedPartitions ? input.count : maxWeightedPartitions;
        nodes = allocateQuantiles!(WeightedPartition!Mass, allocation)(context, capacity);
    }
    auto table = Table(Table.State(rows.move, nodes.move, total));
    static if (relative) return Nullable!Table(table.move);
    else return table;
}

private auto allocatedWeightedQuantileTable(QuantileAllocation allocation, WeightInterpretation interpretation,
    Context, Data, Weights)(
    ref Context context, scope auto ref Data data, scope auto ref Weights weights)
{
    import std.traits: Unqual, isNumeric;
    import mir.ndslice.slice: IteratorOf;
    import core.lifetime: move;
    scope auto values = quantileSlice(data);
    scope auto masses = quantileSlice(weights);
    static assert(typeof(values).N == 1 && typeof(masses).N == 1,
        "Weighted quantiles require one-dimensional observations and weights");
    alias Element = Unqual!(typeof(values).DeepElement);
    alias Weight = Unqual!(typeof(masses).DeepElement);
    static assert(isNumeric!Element && isNumeric!Weight,
        "Weighted quantiles require numeric observations and weights");
    enum algorithm = weightedTableDefault!interpretation;
    alias Entry = WeightedQuantileEntry!(Element, interpretation, algorithm);
    const input = validateWeightedQuantileInput!(interpretation, algorithm)(values.lightScope, masses.lightScope);
    auto storage = allocateQuantiles!(Entry, allocation)(context, input.count);
    static if (allocation == QuantileAllocation.custom)
        scope(failure) releaseQuantiles(context, storage);
    prepareWeightedQuantileWorkspace!(interpretation, algorithm)(
        storage.lightScope, values.lightScope, masses.lightScope, input.maximum);
    alias Iterator = IteratorOf!(typeof(storage));
    static if (interpretation == WeightInterpretation.frequency)
        alias Table = FrequencyQuantileTable!(Iterator, allocation == QuantileAllocation.custom);
    else
        alias Table = WeightedQuantileTable!(Iterator, allocation == QuantileAllocation.custom);
    return Table(Table.State(storage.move));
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

private enum QuantileAllocation { gc, rc, custom }
private struct QuantileContext {}

private auto quantileSlice(T)(return scope auto ref T value)
{
    import mir.ndslice.slice: isSlice, toSlice;
    static if (isSlice!T)
        return value;
    else
        return value.toSlice;
}

private auto allocateQuantiles(T, QuantileAllocation allocation, Context)(
    ref Context context, size_t length)
{
    static if (allocation == QuantileAllocation.gc)
    {
        import mir.ndslice.slice: sliced;
        return (new T[length]).sliced;
    }
    else static if (allocation == QuantileAllocation.rc)
    {
        import mir.ndslice.allocation: rcslice;
        return rcslice!T([length], T.init);
    }
    else
    {
        import mir.ndslice.allocation: makeSlice;
        return makeSlice!T(context, length);
    }
}

private void releaseQuantiles(Context, Storage)(ref Context context, Storage storage)
{
    import std.experimental.allocator: dispose;
    context.dispose(storage.field);
}

private template canScanEndpoints(Values, Levels, Result)
{
    import mir.ndslice.slice: IteratorOf;
    import std.traits: isPointer, Unqual;
    alias T = Unqual!(Values.DeepElement);
    enum canScanEndpoints = (isIntegral!T || isFloatingPoint!T) &&
        (isIntegral!Result || isFloatingPoint!Result) &&
        isPointer!(IteratorOf!Values) && isPointer!(IteratorOf!Levels);
}

private enum QuantileEndpoints { none, minimum, maximum, both }

private QuantileEndpoints quantileEndpoints(P)(scope P levels)
{
    if (levels.length < 2) return QuantileEndpoints.none;
    bool minimum, maximum;
    foreach (i; 0 .. levels.length)
    {
        const p = levels[i];
        if (p == 0) minimum = true;
        else if (p == 1) maximum = true;
        else return QuantileEndpoints.none;
    }
    if (!minimum) return QuantileEndpoints.maximum;
    return maximum ? QuantileEndpoints.both : QuantileEndpoints.minimum;
}

private bool tryScanQuantileEndpoints(V, P, T)(scope V values, scope P levels,
    out T low, out T high)
{
    const endpoints = quantileEndpoints(levels);
    if (endpoints == QuantileEndpoints.none) return false;
    static if (isIntegral!T)
    {
        low = high = values[0];
        foreach (i; 1 .. values.length)
        {
            const value = values[i];
            if (endpoints != QuantileEndpoints.maximum && value < low) low = value;
            if (endpoints != QuantileEndpoints.minimum && value > high) high = value;
        }
    }
    else static if (is(T == real))
    {
        // real need not use the IEEE binary32/binary64 representation.
        // Resolve zero ties consistently with the float/double key scan.
        import std.math: isNaN, signbit;
        if (__ctfe) return false;
        low = high = values[0];
        foreach (i; 0 .. values.length)
        {
            const value = values[i];
            if (isNaN(value)) return false;
            if (endpoints != QuantileEndpoints.maximum &&
                (value < low || (value == 0 && low == 0 && signbit(value))))
                low = value;
            if (endpoints != QuantileEndpoints.minimum &&
                (value > high || (value == 0 && high == 0 && !signbit(value))))
                high = value;
        }
    }
    else
    {
        if (__ctfe) return false;
        return scanFloatingExtrema(values, low, high, null);
    }
    return true;
}

// When a copy is requested, fill it completely even if selection must fall back.
private bool scanFloatingExtrema(bool hasInteriorRank = false, V, T, Copy)(
    scope V values, out T low, out T high, scope Copy copy)
{
    static assert(is(T == float) || is(T == double));
    static if (is(T == float)) alias Word = uint;
    else alias Word = ulong;
    union Representation { T value; Word bits; }
    enum signShift = Word.sizeof * 8 - 1;
    enum Word sign = Word(1) << signShift;

    // Flipping the sign bit of positives and all bits of negatives maps
    // IEEE values to unsigned keys in ascending order, with -0 before +0.
    static if (hasInteriorRank) bool negativeZero;
    Word lowest = Word.max, highest = 0;
    foreach (i; 0 .. values.length)
    {
        Representation repr;
        repr.value = values[i];
        static if (!is(Copy == typeof(null)))
            copy[i] = repr.value;
        static if (hasInteriorRank)
            negativeZero |= repr.bits == sign;
        const key = repr.bits ^ (sign | (0 - (repr.bits >> signShift)));
        if (key < lowest) lowest = key;
        if (key > highest) highest = key;
    }

    // Skipping an endpoint partition can change which zero an interior rank
    // selects, even when both extrema are nonzero.
    static if (hasInteriorRank)
        if (negativeZero) return false;

    Representation infinity;
    infinity.value = T.infinity;
    // NaNs lie outside the infinity keys. The key order already resolves zero ties.
    if (lowest < ~(sign | infinity.bits) || highest > (sign | infinity.bits))
        return false;

    Representation minimum, maximum;
    minimum.bits = lowest ^ (lowest & sign ? sign : Word.max);
    maximum.bits = highest ^ (highest & sign ? sign : Word.max);
    low = minimum.value;
    high = maximum.value;
    return true;
}

// A scan can decline to supply extrema without running selection on unordered input.
version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    const double[2] levels = [0, 1];
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const T[3] values = [1, T.nan, 2];
        T low, high;
        assert(!tryScanQuantileEndpoints(values[], levels[], low, high));
    }}
}

private void writeQuantileEndpoints(P, O, T)(scope P levels, scope O output, T low, T high)
{
    foreach (i; 0 .. levels.length)
        output[i] = cast(O.DeepElement)(levels[i] == 0 ? low : high);
}

// Return the interior index of an eligible endpoint-first mixed batch.
// Zero means ordinary selection: eligible interior indices are always 1 or 2.
private size_t mixedQuantileInterior(P)(size_t observationCount, scope P levels)
{
    if (__ctfe || observationCount < 64 || levels.length != 3 ||
        (levels[0] != 0 && levels[0] != 1))
        return 0;
    const other = 1 - levels[0];
    const interior = levels[1] == other ? 2 : 1;
    const p = levels[interior];
    return levels[3 - interior] == other && p > 0 && p < 1 ? interior : 0;
}

// Complete the observation copy even when floating data require ordinary
// selection. False means the copied workspace is ready, but extrema are unusable.
private bool copyQuantileExtrema(bool hasInteriorRank, V, W, T)(scope V values, scope W workspace,
    out T low, out T high)
{
    static if (isIntegral!T)
    {
        T minimum = values[0], maximum = minimum;
        foreach (i; 0 .. values.length)
        {
            const value = values[i];
            workspace[i] = value;
            if (value < minimum) minimum = value;
            if (value > maximum) maximum = value;
        }
        low = minimum;
        high = maximum;
        return true;
    }
    else
        return scanFloatingExtrema!hasInteriorRank(values, low, high, workspace);
}

// Keep scratch ownership alive until all partitioning and output writes finish.
private auto allocatedQuantile(F, QuantileAlgo algorithm, bool modify,
    QuantileAllocation allocation, Context, Data, Probability)(
    ref Context context, scope auto ref Data data, scope auto ref Probability probability)
{
    import mir.ndslice.topology: flattened;
    import mir.primitives: DeepElementType;
    import mir.ndslice.slice: IteratorOf;
    import std.traits: Unqual;

    alias Result = Unqual!(quantileType!(F, algorithm));
    scope auto source = quantileSlice(data);
    static if (!isFloatingPoint!(Unqual!Probability) &&
               canScanEndpoints!(typeof(source.flattened), Probability, Result))
    {
        if (source.elementCount > 1)
        {
            Unqual!(typeof(source).DeepElement) low, high;
            if (tryScanQuantileEndpoints(source.flattened, probability, low, high))
            {
                auto result = allocateQuantiles!(Result, allocation)(context, probability.length);
                writeQuantileEndpoints(probability, result.lightScope, low, high);
                return result;
            }
        }
    }
    static if (modify)
        scope auto workspace = source.flattened;
    else
    {
        alias Element = Unqual!(DeepElementType!(typeof(source)));
        auto scratch = allocateQuantiles!(Element, allocation)(context, source.elementCount);
        static if (allocation == QuantileAllocation.custom)
            scope(exit) releaseQuantiles(context, scratch);
        scope auto flat = source.lightScope.flattened;
        scope auto workspace = scratch.lightScope;
        static if (!isFloatingPoint!(Unqual!Probability) &&
                   (isIntegral!Element || is(Element == float) || is(Element == double)) &&
                   canScanEndpoints!(typeof(flat), Probability, Result))
        {
            const interior = mixedQuantileInterior(flat.length, probability);
            if (interior != 0)
            {
                const p = probability[interior];
                Element low, high;
                static if (isIntegral!Element)
                {
                    copyQuantileExtrema!true(flat, workspace, low, high);
                    enum usable = true;
                }
                else
                    const usable = copyQuantileExtrema!true(flat, workspace, low, high);
                auto result = allocateQuantiles!(Result, allocation)(context, 3);
                // Numeric selection and direct writes cannot throw after allocation.
                if (usable)
                {
                    foreach (i; 0 .. 3)
                        if (i == interior)
                            result[i] = selectQuantileImpl!(algorithm, Result, false)(workspace, p, null);
                        else
                            result[i] = cast(Result)(probability[i] == 0 ? low : high);
                }
                else
                    quantileIntoImpl!(algorithm, false, false)(workspace, probability, result.lightScope, null);
                return result;
            }
        }
        workspace[] = flat;
    }

    static if (isFloatingPoint!(Unqual!Probability))
        return quantileImpl!(Result, algorithm, IteratorOf!(typeof(workspace)),
            Unqual!Probability)(workspace, probability);
    else
    {
        auto result = allocateQuantiles!(Result, allocation)(context, probability.length);
        static if (allocation == QuantileAllocation.custom)
            scope(failure) releaseQuantiles(context, result);
        // Keep small batches and tiny inputs on the allocation-free selector.
        // Larger batches amortize a bitmap allocation across their selections.
        // This is an internal tuning choice, not part of the public contract.
        static if (isIntegral!(DeepElementType!(typeof(workspace))))
            const adaptiveBatch = probability.length == 3 && workspace.length >= 256;
        else
            enum adaptiveBatch = false;
        if (adaptiveBatch || (probability.length >= 5 && workspace.length >= 16) ||
            (probability.length == 4 && workspace.length >= 32))
        {
            auto bitmap = allocateQuantiles!(ulong, allocation)(context,
                quantileScratchLength(workspace.length));
            static if (allocation == QuantileAllocation.custom)
                scope(exit) releaseQuantiles(context, bitmap);
            static if (isIntegral!(DeepElementType!(typeof(workspace))))
            {
                if (adaptiveBatch)
                {
                    quantileIntoImpl!(algorithm, true, false, PartitionPivotStrategy.adaptive)(
                        workspace, probability, result.lightScope, bitmap.lightScope.field);
                    return result;
                }
            }
            quantileIntoImpl!(algorithm, true, false)(workspace, probability, result.lightScope, bitmap.lightScope.field);
        }
        else
            quantileIntoImpl!(algorithm, false, false)(workspace, probability, result.lightScope, null);
        return result;
    }
}

// Keep ordered-range dispatch and result inference common to both mutation policies.
private auto selectQuantile(F, QuantileAlgo algorithm, bool modify, QuantileAllocation allocation,
    Context, Data, P...)(ref Context context, scope auto ref Data data, scope auto ref P probabilities)
{
    static if (isHarrellDavis!algorithm)
        return sortFirstQuantile!(F, algorithm, modify, allocation)(context, data, probabilities);
    else static if (isPhobosSortedRange!Data)
    {
        scope auto values = sortedQuantileValues(data);
        static if (is(F == void))
            alias Result = quantileType!(typeof(values[0]), algorithm);
        else
            alias Result = F;
        return dispatchQuantile!(Result, algorithm, false, allocation, true)(context, values, probabilities);
    }
    else
    {
        static if (is(F == void))
            alias Result = quantileType!(typeof(quantileSlice(data)), algorithm);
        else
            alias Result = F;
        return dispatchQuantile!(Result, algorithm, modify, allocation)(context, data, probabilities);
    }
}

private auto dispatchQuantile(F, QuantileAlgo algorithm, bool modify,
    QuantileAllocation allocation, bool assumeSorted = false, Context, Data, P...)(
    ref Context context, scope auto ref Data data, scope auto ref P probabilities)
{
    import std.traits: CommonType, Unqual;
    import mir.ndslice.slice: sliced;
    auto compute(Probability)(scope auto ref Probability probability)
    {
        static if (assumeSorted)
            return sortedQuantileResult!(F, algorithm, allocation)(context, data, probability);
        else
            return allocatedQuantile!(F, algorithm, modify, allocation)(context, data, probability);
    }
    static if (P.length == 0)
    {
        const double[5] levels = [0, 0.25, 0.5, 0.75, 1];
        return compute(levels[].sliced);
    }
    else static if (P.length == 1)
    {
        static if (isFloatingPoint!(Unqual!(P[0])))
            return compute(probabilities[0]);
        else
            return compute(quantileSlice(probabilities[0]));
    }
    else
    {
        alias G = CommonType!P;
        static assert(isFloatingPoint!(Unqual!G), "Probabilities must be floating-point values");
        G[P.length] levels = [probabilities];
        return compute(levels[].sliced);
    }
}

/++
Number of `ulong` elements needed by the scratch-buffer overload of
$(LREF quantileInto). The buffer uses one bit per observation: 1 to 64
observations need one element, 65 to 128 need two, and so on.
The calculation is valid for every `size_t` observation count.
+/
size_t quantileScratchLength(size_t observationCount) @safe pure nothrow @nogc
{
    return observationCount / 64 + (observationCount % 64 != 0);
}

private void copyQuantilesInto(alias writeQuantiles, QuantileAlgo algorithm, Data, P, Output, Workspace)(
    scope auto ref Data data, scope auto ref P probabilities, scope auto ref Output output, scope auto ref Workspace storage)
{
    scope auto levels = quantileSlice(probabilities);
    scope auto destination = quantileSlice(output);
    static assert(typeof(levels).N == 1 && typeof(destination).N == 1,
        "Probabilities and output must be one-dimensional");
    assert(destination.length == levels.length, "Output length must match probabilities");
    if (!levels.length)
        return;
    static if (isPhobosSortedRange!Data)
        writeQuantiles!algorithm(data, levels, destination);
    else
    {
        import mir.ndslice.topology : flattened;
        import std.traits : Unqual;
        scope auto source = quantileSlice(data);
        alias Element = Unqual!(typeof(source).DeepElement);
        const n = source.elementCount;
        static if (isHarrellDavis!algorithm)
            assert(n > 0, "Harrell-Davis requires at least one observation");
        else
            assert(n >= 2, "A quantile request needs at least two observations");
        scope auto supplied = quantileSlice(storage).flattened;
        static assert(is(typeof(supplied).DeepElement == Element),
            "Observation workspace must have the mutable observation element type");
        assert(supplied.length >= n, "Observation workspace is too small");
        scope auto workspace = supplied[0 .. n];
        scope auto flat = source.lightScope.flattened;
        import mir.ndslice.slice : IteratorOf;
        import std.traits : isPointer;
        static if (!isHarrellDavis!algorithm && __traits(isSame, writeQuantiles, quantileInto) &&
            (isIntegral!Element || is(Element == float) || is(Element == double)) &&
            canScanEndpoints!(typeof(flat), typeof(levels), Unqual!(typeof(destination).DeepElement)) &&
            isPointer!(IteratorOf!(typeof(workspace))) && isPointer!(IteratorOf!(typeof(destination))))
        {
            if (!__ctfe)
            {
                if (quantileEndpoints(levels) == QuantileEndpoints.none)
                {
                    workspace[] = flat;
                    quantileIntoImpl!(algorithm, false, false)(workspace, levels, destination, null);
                    return;
                }
                Element low, high;
                const usable = copyQuantileExtrema!false(flat, workspace, low, high);
                assert(usable, "quantileCopyInto: observations must not contain NaNs");
                writeQuantileEndpoints(levels, destination, low, high);
                return;
            }
        }
        workspace[] = flat;
        writeQuantiles!algorithm(workspace, levels, destination);
    }
}

/++ Select quantiles on a copy of the observations and write them to caller-provided output.
A default ascending, sized random-access Phobos SortedRange is read directly.
The caller supplies output and observation workspace. For an empty probability batch,
output must be empty and the workspace may have zero length.

Params:
    algorithm = estimator, default type7; string estimator names are also accepted
+/
template quantileCopyInto(QuantileAlgo algorithm = QuantileAlgo.type7)
{
    /++
    Params:
        data = observations as an array, Mir slice, or supported ascending SortedRange.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = one-dimensional floating-point probabilities in [0, 1]
        output = one-dimensional writable destination, disjoint from data and probabilities,
            with one element per probability. Its element type determines result precision.
        workspace = writable array or Mir slice with distinct elements of the observation type,
            disjoint from the other arguments. For an input without a sorted-range wrapper and a nonempty batch,
            its flattened length must cover every observation. Excess elements are untouched.
            A supported ascending SortedRange leaves the workspace untouched.
    Returns:
        Writes quantiles to output in caller probability order, including repeated requests.
    +/
    void quantileCopyInto(Data, P, Output, Workspace)(scope auto ref Data data,
        scope auto ref P probabilities, scope auto ref Output output, scope auto ref Workspace workspace)
    {
        copyQuantilesInto!(quantileInto, algorithm)(data, probabilities, output, workspace);
    }
}

/// ditto
template quantileCopyInto(string algorithm)
{
    alias quantileCopyInto = .quantileCopyInto!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[5] values = [4, 0, 3, 1, 2];
    const double[3] levels = [0.75, 0.25, 0.75];
    double[3] output;
    int[5] workspace;
    quantileCopyInto(values, levels, output, workspace);
    assert(output == [3, 1, 3]);
    assert(values == [4, 0, 3, 1, 2]);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const double[3] levels = [1, 0, 1];
    double[5] workspace;
    double[3] output;
    const double[4] values = [0.0, -0.0, 0.0, -0.0];
    workspace[] = -1;
    quantileCopyInto(values, levels, output, workspace);
    assert(output[0] is 0.0 && output[1] is -0.0 && output[2] is 0.0);
    foreach (i, value; values) assert(workspace[i] is value);
    assert(workspace[4] == -1);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced;
    import std.range : assumeSorted;
    const ulong[4] data = [9, 2, 7, 3];
    const double[2] levels = [1, 0];
    ulong[5] workspace = ulong.max;
    ulong[2] output;
    quantileCopyInto!"type1"(data[].sliced(2, 2), levels, output, workspace);
    assert(output == [9UL, 2UL] && workspace[$ - 1] == ulong.max);

    const ulong[3] ordered = [2, 5, 9];
    workspace[] = ulong.max;
    quantileCopyInto!(QuantileAlgo.type1)(assumeSorted(ordered[]), levels, output, workspace);
    assert(output == [9UL, 2UL]);
    foreach (value; workspace) assert(value == ulong.max);

    double[0] empty;
    quantileCopyInto(data, empty, empty, workspace[0 .. 0]);
}

version(mir_stat_test) @system unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    const int[3] data = [9, 2, 1];
    const double[1] levels = [0.5];
    double[1] output = [-1];
    static assert(!__traits(compiles, quantileCopyInto(data, levels, output)));
    int[2] shortWorkspace = -1;
    assertThrown!AssertError(quantileCopyInto(data, levels, output, shortWorkspace));
    assert(output[0] == -1 && shortWorkspace == [-1, -1]);

    double[0] empty;
    int[3] workspace = -1;
    assertThrown!AssertError(quantileCopyInto(data, levels, empty, workspace));
    assert(workspace == [-1, -1, -1]);
    const int[3] readOnlyWorkspace = [0, 0, 0];
    static assert(!__traits(compiles, quantileCopyInto(data, levels, output, readOnlyWorkspace)));
    float[3] converted;
    static assert(!__traits(compiles, quantileCopyInto(data, levels, output, converted)));
}

/++
Compute quantiles into caller-provided output without allocating.

The observations in workspace may be rearranged by partitioning; they need not
end up sorted. Probabilities are read without modification. Output must have one
element per probability, and its element type determines the result type.
The three-argument overload also accepts a default ascending Phobos `SortedRange`
and forwards to $(LREF quantileAssumeSortedInto), which reads observations directly.
Workspace, probabilities, and output must not overlap.
For types 1 through 9, the overload with scratch remembers requested ranks and intermediate pivots
during the batch, so later queries partition only unresolved intervals. Use it when requesting
several quantiles from the same observations. The three-argument overload
requires no scratch buffer. With directly stored observations, probabilities,
and output, either overload can answer endpoint-only batches with a single
scan of integer, $(D float), $(D double), or $(D real) observations. The floating-point
scan orders negative zero before positive zero. Observations must contain no NaNs.

Both Harrell-Davis estimators sort the workspace once for a nonempty batch, or read
an ascending sorted range directly. They ignore scratch, which may be empty.

For types 1 through 9, scratch must contain at least `quantileScratchLength(workspace.elementCount)`
mutable `ulong` elements and must not overlap any other argument. The function
clears the required prefix before use; any extra elements are untouched. You
need not initialize or interpret its contents. Reuse the memory for another
call, including with different observations: selection state is reset each
time. Use $(LREF QuantileTable) to retain selection state between calls.

For larger batches of ascending probabilities in direct storage, the scratch
overload may evaluate queries in a different order to reduce partitioning work.
For directly stored integer observations, the scratch overload may also select
interior quantiles before endpoints to narrow the minimum and maximum searches.
Each result still occupies the position of its corresponding probability.
Lazy views retain their original evaluation order.

Use $(LREF quantileCopyInto) to preserve the observations and write to caller-provided output.
Use $(LREF quantile), $(LREF rcquantile), or $(LREF makeQuantile) for an allocated batch result. Those functions may also
allocate selection scratch for larger batches using their allocation policy.

Params:
    algorithm = quantile algorithm, default type7
    workspace = mutable observations, as a slice or array
    probabilities = one-dimensional floating-point probabilities
    output = one-dimensional mutable result storage
+/
template quantileInto(QuantileAlgo algorithm = QuantileAlgo.type7)
{
    void quantileInto(Data, P, Output)(
        scope auto ref Data workspace, scope auto ref P probabilities, scope auto ref Output output)
    {
        static if (isHarrellDavis!algorithm)
        {
            scope auto levels = quantileSlice(probabilities);
            scope auto destination = quantileSlice(output);
            assert(destination.length == levels.length, "quantileInto: output length must match probabilities");
            if (levels.length)
                quantileSortFirstInto!algorithm(workspace, levels, destination);
        }
        else static if (isPhobosSortedRange!Data)
            quantileAssumeSortedInto!algorithm(workspace, probabilities, output);
        else
            quantileIntoImpl!(algorithm, false)(workspace, probabilities, output, null);
    }

    /++ Reuse partition boundaries within the batch using caller-provided scratch.
    Use $(LREF QuantileTable) to retain partitions across calls on the same observations.

    Params:
        workspace = mutable observations, as a slice or array
        probabilities = one-dimensional floating-point probabilities
        output = one-dimensional mutable result storage
        scratch = caller-owned selection buffer for types 1 through 9, sized with $(LREF quantileScratchLength).
            Both Harrell-Davis estimators ignore this buffer.
    +/
    void quantileInto(Data, P, Output)(
        scope auto ref Data workspace, scope auto ref P probabilities,
        scope auto ref Output output, scope ulong[] scratch)
    {
        static if (isHarrellDavis!algorithm)
            quantileInto(workspace, probabilities, output);
        else
            quantileIntoImpl!(algorithm, true)(workspace, probabilities, output, scratch);
    }
}

/// Preserve each dataset by copying it into the same workspace before computing its batch.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    const int[5][2] datasets = [[8, 2, 6, 0, 4], [15, 11, 19, 13, 17]];
    const double[3] levels = [0.75, 0.25, 0.75];
    const double[3][2] expected = [[6, 2, 6], [17, 13, 17]];

    int[5] workspace;
    ulong[quantileScratchLength(workspace.length)] scratch;
    double[levels.length] output;
    foreach (i, ref observations; datasets)
    {
        workspace[] = observations[];
        quantileInto(workspace, levels, output, scratch);
        assert(output == expected[i]);
    }
}

private void quantileIntoImpl(QuantileAlgo algorithm, bool incremental, bool checkEndpoints = true,
    PartitionPivotStrategy strategy = PartitionPivotStrategy.midpoint, Data, P, Output)(
    scope auto ref Data workspace, scope auto ref P probabilities,
    scope auto ref Output output, scope ulong[] scratch)
{
    import mir.ndslice.topology: flattened;
    import mir.primitives: DeepElementType;
    import std.traits: Unqual;
    scope auto values = quantileSlice(workspace).flattened;
    scope auto levels = quantileSlice(probabilities);
    scope auto destination = quantileSlice(output);
    static assert(typeof(levels).N == 1 && typeof(destination).N == 1,
        "Probabilities and output must be one-dimensional");
    alias F = Unqual!(DeepElementType!(typeof(destination)));
    alias G = Unqual!(DeepElementType!(typeof(levels)));
    static assert(isFloatingPoint!G, "Probabilities must be floating-point values");
    static assert(isFloatingPoint!F || algorithm == QuantileAlgo.type1 ||
        algorithm == QuantileAlgo.type3, "Interpolated quantiles require floating-point output");
    assert(destination.length == levels.length, "quantileInto: output length must match probabilities");
    static if (incremental)
    {
        const required = quantileScratchLength(values.length);
        assert(scratch.length >= required, "quantileInto: scratch buffer is too small");
        scratch = scratch[0 .. required];
        scratch[] = 0;
    }

    import mir.ndslice.slice: IteratorOf;
    import std.traits: isPointer;
    static if (checkEndpoints && canScanEndpoints!(typeof(values), typeof(levels), F) &&
               isPointer!(IteratorOf!(typeof(destination))))
    {
        if (values.length > 1)
        {
            Unqual!(typeof(values).DeepElement) low, high;
            if (tryScanQuantileEndpoints(values, levels, low, high))
            {
                writeQuantileEndpoints(levels, destination, low, high);
                return;
            }
        }
    }

    static if (incremental)
    {
        // Only direct storage can be read and written out of order without
        // changing user-defined iterator behavior. Cutoffs are internal tuning.
        static if (isPointer!(IteratorOf!(typeof(values))) &&
                   isPointer!(IteratorOf!(typeof(levels))) &&
                   isPointer!(IteratorOf!(typeof(destination))))
        {
            if (values.length >= 1024 && levels.length >= 16)
            {
                bool ordered = levels[0] >= 0 && levels[$ - 1] <= 1;
                foreach (i; 1 .. levels.length)
                    if (!(levels[i - 1] <= levels[i]))
                    {
                        ordered = false;
                        break;
                    }
                if (ordered)
                {
                    orderedQuantileBatch!(algorithm, F, strategy)(values, levels,
                        destination, scratch, 0, levels.length, G(0), G(1));
                    return;
                }
            }
            // Interior ranks bound the intervals scanned for the minimum and maximum.
            static if (isIntegral!(DeepElementType!(typeof(values))) &&
                       (isIntegral!F || isFloatingPoint!F))
            {
                if (values.length >= 64 && levels.length >= 2)
                {
                    size_t firstEndpoint = levels.length;
                    foreach (i; 0 .. levels.length)
                    {
                        const p = levels[i];
                        if (p == 0 || p == 1)
                        {
                            if (i < firstEndpoint) firstEndpoint = i;
                        }
                        else
                            destination[i] = selectQuantileImpl!(algorithm, F, true, strategy)(values, p, scratch);
                    }
                    foreach (i; firstEndpoint .. levels.length)
                    {
                        const p = levels[i];
                        if (p == 0 || p == 1)
                            destination[i] = selectQuantileImpl!(algorithm, F, true, strategy)(values, p, scratch);
                    }
                    return;
                }
            }
        }
    }
    foreach (i; 0 .. levels.length)
        destination[i] = selectQuantileImpl!(algorithm, F, incremental, strategy)(values, levels[i], scratch);
}

// Select near the midpoint of the remaining probability interval, rather
// than the middle request: a cluster near one tail should be entered from
// the side facing the unselected observations. Recurse only into the smaller
// request range, keeping stack depth logarithmic even for uneven requests.
private void orderedQuantileBatch(QuantileAlgo algorithm, F,
    PartitionPivotStrategy strategy = PartitionPivotStrategy.midpoint, S, P, O, G)(
    scope S values, scope P levels, scope O destination, scope ulong[] scratch,
    size_t lo, size_t hi, G lower, G upper)
{
    while (lo < hi)
    {
        size_t mid = lo + (hi - lo) / 2;
        if (levels[lo] != levels[hi - 1])
        {
            const target = lower + (upper - lower) / 2;
            size_t left = lo, right = hi;
            while (left < right)
            {
                const candidate = left + (right - left) / 2;
                if (levels[candidate] < target) left = candidate + 1;
                else right = candidate;
            }
            mid = left == hi ? hi - 1 : left;
            if (mid > lo && target - levels[mid - 1] < levels[mid] - target)
                --mid;
        }
        const p = levels[mid];
        destination[mid] = selectQuantileImpl!(algorithm, F, true, strategy)(values, p, scratch);
        if (mid - lo < hi - mid - 1)
        {
            orderedQuantileBatch!(algorithm, F, strategy)(values, levels, destination,
                scratch, lo, mid, lower, p);
            lo = mid + 1;
            lower = p;
        }
        else
        {
            orderedQuantileBatch!(algorithm, F, strategy)(values, levels, destination,
                scratch, mid + 1, hi, p, upper);
            hi = mid;
            upper = p;
        }
    }
}

/// Accept an algorithm name such as "type7", with or without selection scratch.
template quantileInto(string algorithm)
{
    mixin("alias quantileInto = .quantileInto!(QuantileAlgo." ~ algorithm ~ ");");
}

/// Supply reusable working memory to share selection work within each batch.
@safe pure nothrow @nogc unittest
{
    double[5] observations = [8, 0, 6, 2, 4];
    const double[4] probabilities = [0.75, 0.25, 0.5, 0.75];
    double[4] output;
    ulong[quantileScratchLength(observations.length)] scratch;
    quantileInto(observations[], probabilities[], output[], scratch[]);
    assert(output[] == [6.0, 2.0, 4.0, 6.0]);

    // The same buffer can be reused with different data; no clearing is needed.
    const double[5] replacement = [18, 10, 16, 12, 14];
    observations[] = replacement[];
    quantileInto(observations[], probabilities[], output[], scratch[]);
    assert(output[] == [16.0, 12.0, 14.0, 16.0]);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.sorting: sort;
    static assert(quantileScratchLength(0) == 0);
    static assert(quantileScratchLength(1) == 1);
    static assert(quantileScratchLength(64) == 1);
    static assert(quantileScratchLength(65) == 2);
    static assert(quantileScratchLength(size_t.max) == size_t.max / 64 + 1);
    long[129] original, workspace, sorted;
    foreach (i, ref value; original) value = cast(long)((i * 97 + 31) % 113) - 50;
    const real[11] probabilities = [1, 0.5L, 0.25L, 0.75L, 0, 0.1L, 0.9L, 0.5L, 0.25L, 0, 1];
    real[11] output;
    ulong[4] scratch;
    foreach (n; [2, 3, 63, 64, 65, 127, 128, 129])
    {
        sorted[0 .. n] = original[0 .. n];
        sorted[0 .. n].sliced.sort;
        static foreach (member; __traits(allMembers, QuantileAlgo))
        static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
        {{
            enum algorithm = __traits(getMember, QuantileAlgo, member);
            workspace[0 .. n] = original[0 .. n];
            scratch[] = ulong.max;
            quantileInto!algorithm(workspace[0 .. n], probabilities[], output[], scratch[]);
            foreach (i, p; probabilities)
                assert(output[i] == rcquantile!(real, algorithm)(original[0 .. n], p));
            foreach (rank; 0 .. n)
                if (scratch[rank / 64] & (1UL << (rank % 64)))
                    assert(workspace[rank] == sorted[rank]);
            foreach (word; scratch[quantileScratchLength(n) .. $])
                assert(word == ulong.max);
        }}
    }
}

// Ordered scheduling preserves all conventions, including repeated requests,
// tail clusters, threshold boundaries, and exact integer order statistics.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    long[1024] original, workspace;
    foreach (i, ref value; original)
        value = long.max - cast(long)((i * 97 + 31) % 1024);
    real[64] probabilities, expected, output;
    ulong[17] scratch;
    foreach (n; [1023, 1024])
    foreach (count; [15, 16, 64])
    foreach (pattern; 0 .. 7)
    {
        foreach (i; 0 .. count)
        {
            const u = cast(real)i / (count - 1);
            final switch (pattern)
            {
                case 0: probabilities[i] = u; break;
                case 1: probabilities[i] = 0.001L + 0.099L * u; break;
                case 2: probabilities[i] = 0.9L + 0.099L * u; break;
                case 3: probabilities[i] = i == count - 1 ? 0.99L : 0.04L * u; break;
                case 4: probabilities[i] = 0.5L; break;
                case 5: probabilities[i] = cast(real)(i / 4) / (count / 4); break;
                case 6: probabilities[i] = 1 - u; break;
            }
        }
        static foreach (member; __traits(allMembers, QuantileAlgo))
        static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
        {{
            enum algorithm = __traits(getMember, QuantileAlgo, member);
            workspace[0 .. n] = original[0 .. n];
            quantileInto!algorithm(workspace[0 .. n], probabilities[0 .. count], expected[0 .. count]);
            workspace[0 .. n] = original[0 .. n];
            scratch[] = ulong.max;
            quantileInto!algorithm(workspace[0 .. n], probabilities[0 .. count], output[0 .. count], scratch[]);
            assert(output[0 .. count] == expected[0 .. count]);
            assert(scratch[$ - 1] == ulong.max);
        }}
    }
    long[64] exact;
    foreach (i; 0 .. 64) probabilities[i] = cast(real)i / 63;
    quantileInto!"type1"(workspace[], probabilities[], exact[], scratch[]);
    foreach (i; 0 .. 64)
        assert(exact[i] == rcquantile!(long, QuantileAlgo.type1)(original[], probabilities[i]));
}

version(mir_stat_test)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map, stride;
    double[2048] storage;
    foreach (i; 0 .. 1024)
    {
        storage[2 * i] = (i * 97 + 31) % 1024;
        storage[2 * i + 1] = -1;
    }
    double[32] probabilities, output;
    foreach (i; 0 .. 16)
    {
        probabilities[2 * i] = cast(double)i / 15;
        probabilities[2 * i + 1] = -1;
        output[2 * i + 1] = -1;
    }
    auto values = storage[].sliced.stride(2);
    auto levels = probabilities[].sliced.stride(2);
    auto destination = output[].sliced.stride(2);
    ulong[16] scratch;
    quantileInto(values, levels, destination, scratch[]);
    foreach (i; 0 .. 16)
        assert(destination[i] == 1023 * levels[i]);
    foreach (i; 0 .. 1024) assert(storage[2 * i + 1] == -1);
    foreach (i; 0 .. 16) assert(output[2 * i + 1] == -1);

    size_t reads;
    double readProbability(double p) @safe pure nothrow @nogc
    {
        assert(reads < 16 && p == cast(double)reads / 15);
        ++reads;
        return p;
    }
    auto lazyLevels = levels.map!readProbability;
    quantileInto(values, lazyLevels, destination, scratch[]);
    assert(reads == 16);
}

// Views and explicit result types keep the same behavior with selection scratch.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: stride;
    int[8] storage = [4, 99, 1, 99, 3, 99, 2, 99];
    auto observations = storage[].sliced.stride(2);
    const double[4] levels = [0, -1, 1, -1];
    auto probabilities = levels[].sliced.stride(2);
    int[4] backing = [-1, -1, -1, -1];
    auto output = backing[].sliced(2, 2).transposed[0];
    ulong[1] scratch;
    quantileInto!"type1"(observations, probabilities, output, scratch[]);
    assert(backing[] == [1, -1, 4, -1]);
    foreach (i; 0 .. 4) assert(storage[2 * i + 1] == 99);

    long[2] extremes = [long.min, long.max];
    const double[1] middle = [0.5];
    double[1] result;
    quantileInto(extremes[], middle[], result[], scratch[]);
    assert(result[0] == -0.5);
    const double[2] endpoints = [1, 0];
    long[2] exact;
    quantileInto!"type3"(extremes[], endpoints[], exact[], scratch[]);
    assert(exact[] == [long.max, long.min]);
    const ulong[1] readOnly;
    static assert(!__traits(compiles, quantileInto(extremes[], middle[], result[], readOnly[])));
}

// Validate buffer sizes before modifying any supplied storage, and preserve
// the existing empty-batch and unsupported-singleton behavior.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import core.exception: AssertError;
    int[65] observations;
    foreach (i, ref value; observations) value = cast(int)(64 - i);
    const double[1] probabilities = [0.5];
    double[1] output = [-1];
    ulong[1] tooSmall = [ulong.max];
    bool rejected;
    try quantileInto(observations[], probabilities[], output[], tooSmall[]);
    catch (AssertError) rejected = true;
    assert(rejected && output[0] == -1 && tooSmall[0] == ulong.max);
    foreach (i, value; observations) assert(value == 64 - i);

    double[0] empty;
    ulong[2] scratch = [ulong.max, ulong.max];
    rejected = false;
    try quantileInto(observations[], probabilities[], empty[], scratch[]);
    catch (AssertError) rejected = true;
    assert(rejected && scratch[] == [ulong.max, ulong.max]);
    quantileInto(observations[], empty[], empty[], scratch[]);
    assert(scratch[] == [0UL, 0UL]);
    int[0] noObservations;
    quantileInto(noObservations[], empty[], empty[], scratch[]);

    int[1] singleton = [7];
    foreach (incremental; [false, true])
    {
        rejected = false;
        try
        {
            if (incremental) quantileInto(singleton[], probabilities[], output[], scratch[]);
            else quantileInto(singleton[], probabilities[], output[]);
        }
        catch (AssertError) rejected = true;
        assert(rejected);
    }
}

/// Compute into caller-provided output without allocating.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    double[5] workspace = [3, 1, 4, 2, 0];
    const float[2] probabilities = [0.25f, 0.75f];
    double[2] output;
    quantileInto(workspace, probabilities, output);
    assert(output[] == [1.0, 3.0]);
    assert(probabilities[] == [0.25f, 0.75f]);
}

/++ Select quantiles using writable observations as partition workspace.
An ascending random-access Phobos SortedRange with a length is read directly.

Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; accepts a QuantileAlgo or its string name
+/
template rcquantileInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (is(F == void) || isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending SortedRange.
            Writable observations must be disjoint from probabilities.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
            Omit for the minimum, quartiles, and maximum.
    Returns:
        A scalar for a scalar probability, otherwise a reference-counted slice in caller probability order.
    +/
    auto rcquantileInPlace(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return selectQuantile!(F, algorithm, true, QuantileAllocation.rc)(
            context, data, probabilities);
    }
}

/// ditto
template rcquantileInPlace(QuantileAlgo algorithm)
{
    alias rcquantileInPlace = .rcquantileInPlace!(void, algorithm);
}

/// ditto
template rcquantileInPlace(F, string algorithm)
{
    alias rcquantileInPlace = .rcquantileInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template rcquantileInPlace(string algorithm)
{
    alias rcquantileInPlace = .rcquantileInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[5] values = [4, 0, 3, 1, 2];
    auto result = rcquantileInPlace!(float, "type7")(values, 0.75, 0.25);
    assert(result == [3.0, 1.0]);
}

/++
Compute quantiles with reference-counted scratch and result storage.
A scalar probability returns a scalar; multiple probabilities return an owning
RC slice. The result remains valid after the inputs go out of scope.

A random-access Phobos `SortedRange` with a length and the default ascending
predicate uses $(LREF rcquantileAssumeSorted) and reads observations directly.

By default observations are copied before partitioning. Setting allowModifySlice
permits rearranging the input and avoids that scratch allocation. When input
modification is enabled, observations must not overlap the probabilities.
Use $(LREF quantileInto) for caller-provided output.
Quantile algorithms and inferred result types follow $(LREF QuantileAlgo).
Omitting probabilities returns the minimum, quartiles, and maximum using
`[0, 0.25, 0.5, 0.75, 1]`.

Params:
    F = explicit output type; inferred from observations when omitted
    algorithm = quantile algorithm, default type7
    allowModifySlice = allow rearranging observations, default false
+/
template rcquantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending Phobos `SortedRange`
        probabilities = a scalar, probability slice/array, or variadic probabilities; omitted for quartiles
    +/
    auto rcquantile(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return selectQuantile!(F, algorithm, allowModifySlice, QuantileAllocation.rc)(
            context, data, probabilities);
    }
}

/// ditto
template rcquantile(QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending Phobos `SortedRange`
        probabilities = a scalar, probability slice/array, or variadic probabilities; omitted for quartiles
    +/
    auto rcquantile(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return selectQuantile!(void, algorithm, allowModifySlice, QuantileAllocation.rc)(
            context, data, probabilities);
    }
}

/// Omit probabilities to obtain the minimum, quartiles, and maximum.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    int[5] data = [4, 0, 3, 1, 2];
    auto result = rcquantile(data);
    assert(result == [0.0, 1, 2, 3, 4]);
    assert(data[] == [4, 0, 3, 1, 2]);
}

/// ditto
template rcquantile(F, string algorithm, bool allowModifySlice = false)
{
    mixin("alias rcquantile = .rcquantile!(F, QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

/// ditto
template rcquantile(string algorithm, bool allowModifySlice = false)
{
    mixin("alias rcquantile = .rcquantile!(QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

/// RC allocation supports quantile calculation without the GC.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    double[5] observations = [4, 0, 3, 1, 2];
    auto result = rcquantile!float(observations[], 0.25, 0.75);
    assert(result == [1.0f, 3.0f]);
    assert(observations[] == [4.0, 0.0, 3.0, 1.0, 2.0]);
}

/++ Select quantiles using writable observations as partition workspace.
An ascending random-access Phobos SortedRange with a length is read directly.

Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; accepts a QuantileAlgo or its string name
+/
template makeQuantileInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (is(F == void) || isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        allocator = allocator for scratch and batch results
        data = observations as an array, Mir slice, or ascending SortedRange.
            Writable observations must be disjoint from probabilities.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
            Omit for the minimum, quartiles, and maximum.
    Returns:
        A scalar for a scalar probability, otherwise a caller-allocated slice in caller probability order.
        Dispose the result field with the same allocator.
    +/
    auto makeQuantileInPlace(Allocator, Data, P...)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        return selectQuantile!(F, algorithm, true, QuantileAllocation.custom)(
            allocator, data, probabilities);
    }
}

/// ditto
template makeQuantileInPlace(QuantileAlgo algorithm)
{
    alias makeQuantileInPlace = .makeQuantileInPlace!(void, algorithm);
}

/// ditto
template makeQuantileInPlace(F, string algorithm)
{
    alias makeQuantileInPlace = .makeQuantileInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template makeQuantileInPlace(string algorithm)
{
    alias makeQuantileInPlace = .makeQuantileInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    int[5] values = [4, 0, 3, 1, 2];
    auto result = makeQuantileInPlace!(QuantileAlgo.type7)(Mallocator.instance, values, 0.75, 0.25);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [3.0, 1.0]);
}

version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    QuantileTestAllocator!() allocator;
    int[5] values = [4, 0, 3, 1, 2];
    auto result = makeQuantileInPlace(allocator, values, 0.75, 0.25);
    assert(result == [3.0, 1.0]);
    assert(allocator.allocations == 1); // Only the result uses the allocator.
    allocator.dispose(result.field);
    assert(allocator.releases == 1);
}

/++
Compute quantiles using a caller-selected allocator for scratch and results.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Scratch storage is released before returning, including on failure. For multiple
probabilities, the caller owns the returned result and must release its field
through the same allocator after all uses. Construction failure releases any
result allocation as well. If passing a temporary allocator, its backing storage
and a compatible allocator for disposal must outlive the result. Attributes
depend on the allocator.

A random-access Phobos `SortedRange` with a length and the default ascending
predicate uses $(LREF makeQuantileAssumeSorted) and reads observations directly.

By default observations are copied before partitioning. Setting allowModifySlice
permits rearranging the input and avoids that scratch allocation. When input
modification is enabled, observations must not overlap the probabilities.
Use $(LREF quantileInto) for caller-provided output.
Quantile algorithms and inferred result types follow $(LREF QuantileAlgo).
Omitting probabilities returns the minimum, quartiles, and maximum using
`[0, 0.25, 0.5, 0.75, 1]`.

Params:
    F = explicit output type; inferred from observations when omitted
    algorithm = quantile algorithm, default type7
    allowModifySlice = allow rearranging observations, default false
+/
template makeQuantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        allocator = allocator used for scratch and result storage
        data = observations as an array, Mir slice, or ascending Phobos `SortedRange`
        probabilities = a scalar, probability slice/array, or variadic probabilities; omitted for quartiles
    +/
    auto makeQuantile(Allocator, Data, P...)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        return selectQuantile!(F, algorithm, allowModifySlice, QuantileAllocation.custom)(
            allocator, data, probabilities);
    }
}

/// ditto
template makeQuantile(QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
{
    /++
    Params:
        allocator = allocator used for scratch and result storage
        data = observations as an array, Mir slice, or ascending Phobos `SortedRange`
        probabilities = a scalar, probability slice/array, or variadic probabilities; omitted for quartiles
    +/
    auto makeQuantile(Allocator, Data, P...)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        return selectQuantile!(void, algorithm, allowModifySlice, QuantileAllocation.custom)(
            allocator, data, probabilities);
    }
}

/// Omit probabilities to obtain the minimum, quartiles, and maximum.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    int[5] data = [4, 0, 3, 1, 2];
    auto result = makeQuantile(Mallocator.instance, data);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [0.0, 1, 2, 3, 4]);
    assert(data[] == [4, 0, 3, 1, 2]);
}

/// ditto
template makeQuantile(F, string algorithm, bool allowModifySlice = false)
{
    mixin("alias makeQuantile = .makeQuantile!(F, QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

/// ditto
template makeQuantile(string algorithm, bool allowModifySlice = false)
{
    mixin("alias makeQuantile = .makeQuantile!(QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

/// Custom allocation releases scratch automatically; the caller releases results.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[5] observations = [4, 0, 3, 1, 2];
    auto result = makeQuantile!float(Mallocator.instance, observations[], 0.25, 0.75);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [1.0f, 3.0f]);
    // A scalar result leaves no allocation for the caller to release.
    assert(makeQuantile(Mallocator.instance, observations[], 0.5) == 2.0);
}

/++ Select quantiles using writable observations as partition workspace.
An ascending random-access Phobos SortedRange with a length is read directly.

Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; accepts a QuantileAlgo or its string name
+/
template quantileInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (is(F == void) || isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending SortedRange.
            Writable observations must be disjoint from probabilities.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
            Omit for the minimum, quartiles, and maximum.
    Returns:
        A scalar for a scalar probability, otherwise a GC-owned slice in caller probability order.
    +/
    auto quantileInPlace(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return selectQuantile!(F, algorithm, true, QuantileAllocation.gc)(
            context, data, probabilities);
    }
}

/// ditto
template quantileInPlace(QuantileAlgo algorithm)
{
    alias quantileInPlace = .quantileInPlace!(void, algorithm);
}

/// ditto
template quantileInPlace(F, string algorithm)
{
    alias quantileInPlace = .quantileInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template quantileInPlace(string algorithm)
{
    alias quantileInPlace = .quantileInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow unittest
{
    int[5] values = [4, 0, 3, 1, 2];
    auto result = quantileInPlace(values, 0.75, 0.25);
    assert(result == [3.0, 1.0]);
}

/++
Compute ordinary sample quantiles.
Floating-point observations may include infinities and must contain no NaNs.
A scalar probability returns a scalar; a probability slice/array or multiple
probabilities returns an owning GC slice. The result type is independent of the
probability type. Use $(LREF rcquantile) for the former reference-counted behavior.

A random-access Phobos `SortedRange` with a length and the default ascending
predicate uses $(LREF quantileAssumeSorted) to read the required ranks directly.
This requires no observation workspace.

When a floating-point result selects a zero-valued observation, it preserves
that observation's sign. Positive and negative zeros compare equal, so either
sign may be selected when both occur at the requested rank. Interpolated
results take their sign from the interpolation arithmetic.

For arrays and Mir slices, observations are copied before partitioning by
default. Setting allowModifySlice
permits rearranging the input and avoids that scratch allocation. When input
modification is enabled, observations must not overlap the probabilities.
Use $(LREF quantileInto) for caller-provided output.
Quantile algorithms and inferred result types follow $(LREF QuantileAlgo).
Omitting probabilities returns the minimum, quartiles, and maximum using
`[0, 0.25, 0.5, 0.75, 1]`.

$(H4 Choosing a weighted counterpart)

With equal positive relative weights, all eleven estimators have the same
mathematical definition as their ordinary counterparts.

Weighted quantiles with relative weights default to `type1`. Select
weighted `type7` to use the ordinary default definition with equal weights.
At a cumulative probability boundary, rounding can cause the two
implementations to select different observations.
If the weights count repeated observations, frequency interpretation supports
all eleven estimators and matches the corresponding quantile of the expanded
sample. The `QuantileAlgo` documentation describes each weighted
definition.

Params:
    F = explicit output type; inferred from observations when omitted
    algorithm = quantile algorithm, default type7
    allowModifySlice = allow rearranging observations, default false
+/
template quantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending Phobos `SortedRange`
        probabilities = a scalar, probability slice/array, or variadic probabilities; omitted for quartiles
    +/
    auto quantile(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return selectQuantile!(F, algorithm, allowModifySlice, QuantileAllocation.gc)(
            context, data, probabilities);
    }
}

/// ditto
template quantile(QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending Phobos `SortedRange`
        probabilities = a scalar, probability slice/array, or variadic probabilities; omitted for quartiles
    +/
    auto quantile(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return selectQuantile!(void, algorithm, allowModifySlice, QuantileAllocation.gc)(
            context, data, probabilities);
    }
}

version(mir_stat_test)
@safe unittest
{
    import std.range : assumeSorted;
    int[4] data = [1, 3, 5, 8];
    auto ordered = assumeSorted(data[]);
    assert(quantile(ordered, 0.75) == quantileAssumeSorted(data, 0.75));
    assert(quantile!real(ordered, 0.25) == quantileAssumeSorted!real(data, 0.25));
}

version(mir_stat_test)
@safe unittest
{
    import std.range : assumeSorted;
    foreach (first; [-0.0, 0.0])
    foreach (last; [-0.0, 0.0])
    {
        double[2] data = [first, last];
        auto endpoints = quantile(data, 0.0, 1.0);
        auto mixed = quantile(data, 0.5, 1.0, 0.0);
        foreach (i, p; [0.0, 1.0])
        {
            const sorted = quantileAssumeSorted(data, p);
            assert(sorted is data[i]);
            assert(quantile(assumeSorted(data[]), p) is sorted);
            foreach (value; [quantile(data, p), endpoints[i], mixed[2 - i]])
            {
                assert(value == 0);
                if (first is last) assert(value is first);
            }
        }
    }
}

private template isPhobosSortedRange(T)
{
    import std.range : SortedRange;
    import std.traits : isInstanceOf;
    enum isPhobosSortedRange = isInstanceOf!(SortedRange, T);
}

private auto sortedQuantileValues(Data)(return scope auto ref Data data)
{
    static if (isPhobosSortedRange!Data)
    {
        import std.traits : TemplateArgsOf;
        static assert(is(typeof(TemplateArgsOf!Data[1]) == string) &&
            TemplateArgsOf!Data[1] == "a < b", "expected the default ascending SortedRange predicate");
        return data;
    }
    else
    {
        import mir.ndslice.topology : flattened;
        return quantileSlice(data).flattened;
    }
}

// Present ordinary order statistics to the beta kernel without storing unit weights.
private struct OrdinaryHarrellDavisRows(V)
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

private F sortedQuantileAt(F, QuantileAlgo algorithm, V, P)(scope V values, P probability)
{
    static if (isHarrellDavis!algorithm)
    {
        assert(values.length > 0, "Harrell-Davis requires at least one observation");
        assert(probability >= 0 && probability <= 1, "probability must be in [0, 1]");
        if (probability == 0 || values.length == 1) return cast(F) values[0];
        if (probability == 1) return cast(F) values[values.length - 1];
        auto rows = OrdinaryHarrellDavisRows!V(values);
        return weightedHarrellDavisAt!(F, algorithm == QuantileAlgo.trimmedHarrellDavis)(
            rows, probability, values.length, values.length);
    }
    else
        return quantileRanks!algorithm(values.length, probability).evaluate!(F, algorithm)(values);
}

version(mir_stat_test)
@safe unittest
{
    import std.math : fabs, isNaN, sqrt;
    import std.range : assumeSorted;
    alias A = QuantileAlgo;
    const int[3] values = [9, 0, 0], ordered = [0, 0, 9], unitWeights = [1, 1, 1];
    const double[4] levels = [0.5, 1, 0, 0.5];
    // At the median the beta(2,2) CDF is 3x² - 2x³.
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

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    int[3] workspace = [3, 1, 2];
    double[] empty;
    ulong[1] scratch = [42];
    static foreach (algorithm; [QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
    {
        quantileInto!algorithm(workspace, empty, empty);
        assert(workspace == [3, 1, 2]);
        quantileInto!algorithm(workspace, empty, empty, scratch[]);
        assert(workspace == [3, 1, 2] && scratch[0] == 42);
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    const double[3] levels = [1, 0.5, 0];
    const double[3] data = [double.max, 0, -double.max];
    double[3] workspace, output;
    quantileSortFirstCopyInto!(A.harrellDavis)(data, levels, output, workspace);
    assert(output[0] == double.max && output[2] == -double.max);
    assert(output[1] / double.max < 1e-14 && output[1] / double.max > -1e-14);
}

version(mir_stat_test)
unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    const int[3] data = [5, 1, 4];
    auto result = makeQuantile!(float, QuantileAlgo.trimmedHarrellDavis)(
        Mallocator.instance, data, 0.75, 0.25);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == rcquantileSortFirst!(float, QuantileAlgo.trimmedHarrellDavis)(data, 0.75, 0.25));
}

private auto sortedQuantileResult(F, QuantileAlgo algorithm, QuantileAllocation allocation, Context, Values, Probability)(
    ref Context context, scope auto ref Values values, scope auto ref Probability probability)
{
    import std.traits : Unqual;
    alias Result = Unqual!(quantileType!(F, algorithm));
    static if (isFloatingPoint!(Unqual!Probability))
        return sortedQuantileAt!(Result, algorithm)(values, probability);
    else
    {
        auto result = allocateQuantiles!(Result, allocation)(context, probability.length);
        static if (allocation == QuantileAllocation.custom)
            scope(failure) releaseQuantiles(context, result);
        writeSortedQuantiles!algorithm(values, probability, result.lightScope);
        return result;
    }
}

private void writeSortedQuantiles(QuantileAlgo algorithm, V, P, O)(scope V values, scope P levels, scope O output)
{
    import std.traits : Unqual;
    alias F = Unqual!(typeof(output[0]));
    static assert(P.N == 1 && O.N == 1, "Probabilities and output must be one-dimensional");
    static assert(isFloatingPoint!(Unqual!(typeof(levels[0]))), "Probabilities must be floating-point values");
    static assert(isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3,
        "Interpolated quantiles require floating-point output");
    assert(output.length == levels.length, "Output length must match probabilities");
    foreach (i; 0 .. levels.length)
        output[i] = sortedQuantileAt!(F, algorithm)(values, levels[i]);
}

// The scratch owner must outlive sorted rank evaluation.
private auto sortFirstQuantile(F, QuantileAlgo algorithm, bool modify, QuantileAllocation allocation,
    Context, Data, P...)(ref Context context, scope auto ref Data data, scope auto ref P probabilities)
{
    auto evaluate(V)(scope auto ref V values)
    {
        static if (is(F == void))
            alias Result = quantileType!(typeof(values[0]), algorithm);
        else
            alias Result = F;
        return dispatchQuantile!(Result, algorithm, false, allocation, true)(context, values, probabilities);
    }
    static if (isPhobosSortedRange!Data)
    {
        scope auto values = sortedQuantileValues(data);
        return evaluate(values);
    }
    else
    {
        import mir.ndslice.sorting : sort;
        import mir.ndslice.topology : flattened;
        import std.traits : Unqual;
        scope auto source = quantileSlice(data);
        static if (modify)
            scope auto workspace = source.flattened;
        else
        {
            alias Element = Unqual!(typeof(source).DeepElement);
            auto scratch = allocateQuantiles!(Element, allocation)(context, source.elementCount);
            static if (allocation == QuantileAllocation.custom)
                scope(exit) releaseQuantiles(context, scratch);
            scope auto workspace = scratch.lightScope;
            workspace[] = source.lightScope.flattened;
        }
        sort(workspace);
        return evaluate(workspace);
    }
}

/++ Sort writable observations in ascending order and evaluate their quantiles.
An ascending random-access Phobos SortedRange with a length is read directly.

Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; accepts a QuantileAlgo or its string name
+/
template quantileSortFirstInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (is(F == void) || isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending SortedRange.
            Writable observations must be disjoint from probabilities.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
            Omit for the minimum, quartiles, and maximum.
    Returns:
        A scalar for a scalar probability, otherwise a GC-owned slice in caller probability order.
    +/
    auto quantileSortFirstInPlace(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return sortFirstQuantile!(F, algorithm, true, QuantileAllocation.gc)(
            context, data, probabilities);
    }
}

/// ditto
template quantileSortFirstInPlace(QuantileAlgo algorithm)
{
    alias quantileSortFirstInPlace = .quantileSortFirstInPlace!(void, algorithm);
}

/// ditto
template quantileSortFirstInPlace(F, string algorithm)
{
    alias quantileSortFirstInPlace = .quantileSortFirstInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template quantileSortFirstInPlace(string algorithm)
{
    alias quantileSortFirstInPlace = .quantileSortFirstInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow unittest
{
    int[5] values = [4, 0, 3, 1, 2];
    auto result = quantileSortFirstInPlace(values, 0.75, 0.25);
    assert(result == [3.0, 1.0]);
    assert(values[] == [0, 1, 2, 3, 4]);
}

version(mir_stat_test) @safe unittest
{
    import std.range : assumeSorted;
    const int[5] ordered = [0, 1, 2, 3, 4];
    auto values = assumeSorted(ordered[]);
    assert(quantileInPlace!"type1"(values, 0.5) == quantile!("type1", true)(values, 0.5));
    assert(quantileSortFirstInPlace!"type1"(values, 0.5) == 2);
}

/++ Compute quantiles by sorting the observations before looking up ranks.
Observations must contain no NaNs.
A random-access Phobos SortedRange with a length and the default ascending predicate is read directly.
Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; string estimator names are also accepted
    allowModifySlice = sort writable observations in place when true (default false).
        In-place observations must be disjoint from probabilities.
+/
template quantileSortFirst(F, QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations orderable by ascending comparison in flattened iteration order.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1];
            omit for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar request, otherwise a GC-owned slice in caller probability order.
    +/
    auto quantileSortFirst(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return sortFirstQuantile!(F, algorithm, allowModifySlice, QuantileAllocation.gc)(
            context, data, probabilities);
    }
}

/// ditto
template quantileSortFirst(QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
{
    /// ditto
    auto quantileSortFirst(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return sortFirstQuantile!(void, algorithm, allowModifySlice, QuantileAllocation.gc)(
            context, data, probabilities);
    }
}

/// ditto
template quantileSortFirst(F, string algorithm, bool allowModifySlice = false)
{
    alias quantileSortFirst = .quantileSortFirst!(F, __traits(getMember, QuantileAlgo, algorithm), allowModifySlice);
}

/// ditto
template quantileSortFirst(string algorithm, bool allowModifySlice = false)
{
    alias quantileSortFirst = .quantileSortFirst!(__traits(getMember, QuantileAlgo, algorithm), allowModifySlice);
}

/// Sort a private copy once for a batch of probabilities.
version(mir_stat_test) @safe unittest
{
    int[3] values = [9, 1, 4];
    assert(quantileSortFirst(values, 0.75, 0.25) == [6.5, 2.5]);
    assert(values == [9, 1, 4]);
}

version(mir_stat_test) @safe unittest
{
    import mir.ndslice : sliced;
    import std.math : signbit;
    import std.traits : EnumMembers;
    const int[6] data = [9, 2, 7, 2, -1, 4];
    const int[6] ordered = [-1, 2, 2, 4, 7, 9];
    const double[6] levels = [1, 0.125, 0, 0.5, 0.25, 0.5];
    static foreach (algorithm; EnumMembers!QuantileAlgo)
    static if (isHyndmanFanQuantile!algorithm)
    {
        assert(quantileSortFirst!algorithm(data[].sliced(2, 3), levels) ==
            quantileAssumeSorted!algorithm(ordered, levels));
    }
    const double[3] observations = [1.0, -0.0, -1.0];
    assert(signbit(quantileSortFirst!(QuantileAlgo.type1)(observations, 0.5)));
}

/++ Sort writable observations in ascending order and evaluate their quantiles.
An ascending random-access Phobos SortedRange with a length is read directly.

Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; accepts a QuantileAlgo or its string name
+/
template rcquantileSortFirstInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (is(F == void) || isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations as an array, Mir slice, or ascending SortedRange.
            Writable observations must be disjoint from probabilities.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
            Omit for the minimum, quartiles, and maximum.
    Returns:
        A scalar for a scalar probability, otherwise a reference-counted slice in caller probability order.
    +/
    auto rcquantileSortFirstInPlace(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return sortFirstQuantile!(F, algorithm, true, QuantileAllocation.rc)(
            context, data, probabilities);
    }
}

/// ditto
template rcquantileSortFirstInPlace(QuantileAlgo algorithm)
{
    alias rcquantileSortFirstInPlace = .rcquantileSortFirstInPlace!(void, algorithm);
}

/// ditto
template rcquantileSortFirstInPlace(F, string algorithm)
{
    alias rcquantileSortFirstInPlace = .rcquantileSortFirstInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template rcquantileSortFirstInPlace(string algorithm)
{
    alias rcquantileSortFirstInPlace = .rcquantileSortFirstInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[5] values = [4, 0, 3, 1, 2];
    auto result = rcquantileSortFirstInPlace!(float, "type7")(values, 0.75, 0.25);
    assert(result == [3.0, 1.0]);
    assert(values[] == [0, 1, 2, 3, 4]);
}

/++ Compute quantiles by sorting the observations before looking up ranks.
A random-access Phobos SortedRange with a length and the default ascending predicate is read directly.
Params:
    F = optional result type, inferred as for $(LREF rcquantile) when omitted
    algorithm = estimator, default type7; string estimator names are also accepted
    allowModifySlice = sort writable observations in place when true (default false).
        In-place observations must be disjoint from probabilities.
+/
template rcquantileSortFirst(F, QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        data = observations orderable by ascending comparison in flattened iteration order.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1];
            omit for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar request, otherwise a reference-counted slice in caller probability order.
    +/
    auto rcquantileSortFirst(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return sortFirstQuantile!(F, algorithm, allowModifySlice, QuantileAllocation.rc)(
            context, data, probabilities);
    }
}

/// ditto
template rcquantileSortFirst(QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
{
    /// ditto
    auto rcquantileSortFirst(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
    {
        QuantileContext context;
        return sortFirstQuantile!(void, algorithm, allowModifySlice, QuantileAllocation.rc)(
            context, data, probabilities);
    }
}

/// ditto
template rcquantileSortFirst(F, string algorithm, bool allowModifySlice = false)
{
    alias rcquantileSortFirst = .rcquantileSortFirst!(F, __traits(getMember, QuantileAlgo, algorithm), allowModifySlice);
}

/// ditto
template rcquantileSortFirst(string algorithm, bool allowModifySlice = false)
{
    alias rcquantileSortFirst = .rcquantileSortFirst!(__traits(getMember, QuantileAlgo, algorithm), allowModifySlice);
}

/// Reuse writable input as the sorting workspace.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    int[3] values = [9, 1, 4];
    assert(rcquantileSortFirst!("type1", true)(values, 0.5) == 4);
    assert(values == [1, 4, 9]);
}

/++ Sort writable observations in ascending order and evaluate their quantiles.
An ascending random-access Phobos SortedRange with a length is read directly.

Params:
    F = optional result type, inferred as for $(LREF quantile) when omitted
    algorithm = estimator, default type7; accepts a QuantileAlgo or its string name
+/
template makeQuantileSortFirstInPlace(F = void, QuantileAlgo algorithm = QuantileAlgo.type7)
    if (is(F == void) || isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        allocator = allocator for scratch and batch results
        data = observations as an array, Mir slice, or ascending SortedRange.
            Writable observations must be disjoint from probabilities.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1].
            Omit for the minimum, quartiles, and maximum.
    Returns:
        A scalar for a scalar probability, otherwise a caller-allocated slice in caller probability order.
        Dispose the result field with the same allocator.
    +/
    auto makeQuantileSortFirstInPlace(Allocator, Data, P...)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        return sortFirstQuantile!(F, algorithm, true, QuantileAllocation.custom)(
            allocator, data, probabilities);
    }
}

/// ditto
template makeQuantileSortFirstInPlace(QuantileAlgo algorithm)
{
    alias makeQuantileSortFirstInPlace = .makeQuantileSortFirstInPlace!(void, algorithm);
}

/// ditto
template makeQuantileSortFirstInPlace(F, string algorithm)
{
    alias makeQuantileSortFirstInPlace = .makeQuantileSortFirstInPlace!(F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template makeQuantileSortFirstInPlace(string algorithm)
{
    alias makeQuantileSortFirstInPlace = .makeQuantileSortFirstInPlace!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    int[5] values = [4, 0, 3, 1, 2];
    auto result = makeQuantileSortFirstInPlace!(QuantileAlgo.type7)(Mallocator.instance, values, 0.75, 0.25);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [3.0, 1.0]);
    assert(values[] == [0, 1, 2, 3, 4]);
}

/++ Compute quantiles by sorting the observations before looking up ranks.
A random-access Phobos SortedRange with a length and the default ascending predicate is read directly.
Params:
    F = optional result type, inferred as for $(LREF makeQuantile) when omitted
    algorithm = estimator, default type7; string estimator names are also accepted
    allowModifySlice = sort writable observations in place when true (default false).
        In-place observations must be disjoint from probabilities.
+/
template makeQuantileSortFirst(F, QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    /++
    Params:
        allocator = allocator for observation scratch and batch output
        data = observations orderable by ascending comparison in flattened iteration order.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = scalar, one-dimensional array or slice, or variadic probabilities in [0, 1];
            omit for the minimum, quartiles, and maximum
    Returns:
        A scalar for a scalar request, otherwise a custom-allocated slice in caller probability order.
        Dispose the result field with the same allocator.
    +/
    auto makeQuantileSortFirst(Allocator, Data, P...)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        return sortFirstQuantile!(F, algorithm, allowModifySlice, QuantileAllocation.custom)(
            allocator, data, probabilities);
    }
}

/// ditto
template makeQuantileSortFirst(QuantileAlgo algorithm = QuantileAlgo.type7, bool allowModifySlice = false)
{
    /// ditto
    auto makeQuantileSortFirst(Allocator, Data, P...)(auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        return sortFirstQuantile!(void, algorithm, allowModifySlice, QuantileAllocation.custom)(
            allocator, data, probabilities);
    }
}

/// ditto
template makeQuantileSortFirst(F, string algorithm, bool allowModifySlice = false)
{
    alias makeQuantileSortFirst = .makeQuantileSortFirst!(F, __traits(getMember, QuantileAlgo, algorithm), allowModifySlice);
}

/// ditto
template makeQuantileSortFirst(string algorithm, bool allowModifySlice = false)
{
    alias makeQuantileSortFirst = .makeQuantileSortFirst!(__traits(getMember, QuantileAlgo, algorithm), allowModifySlice);
}

/// Release a custom batch result with its allocator.
version(mir_stat_test) @system pure nothrow @nogc unittest
{
    import std.experimental.allocator : dispose;
    import std.experimental.allocator.mallocator : Mallocator;
    const int[3] values = [9, 1, 4];
    auto result = makeQuantileSortFirst!(float, "type7")(Mallocator.instance, values);
    scope(exit) Mallocator.instance.dispose(result.field);
    assert(result == [1.0f, 2.5f, 4, 6.5f, 9]);
}

version(mir_stat_test) @system unittest
{
    import std.exception : assertThrown;
    import std.experimental.allocator : dispose;
    import std.range : assumeSorted;
    const int[3] values = [9, 1, 4];
    QuantileTestAllocator!true allocator;
    allocator.failAt = 2;
    assertThrown!Exception(makeQuantileSortFirst(allocator, values, 0.25, 0.75));
    assert(allocator.allocations == 2 && allocator.releases == 1);
    const int[3] ordered = [1, 4, 9];
    assert(makeQuantileSortFirst(allocator, assumeSorted(ordered[]), 0.5) == 4);
    assert(allocator.allocations == 2);
}

/++ Sort a copy of the observations and write quantiles to caller-provided output.
A default ascending, sized random-access Phobos SortedRange is read directly.
The caller supplies output and observation workspace. For an empty probability batch,
output must be empty and the workspace may have zero length.

Params:
    algorithm = estimator, default type7; string estimator names are also accepted
+/
template quantileSortFirstCopyInto(QuantileAlgo algorithm = QuantileAlgo.type7)
{
    /++
    Params:
        data = observations as an array, Mir slice, or supported ascending SortedRange.
            A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
        probabilities = one-dimensional floating-point probabilities in [0, 1]
        output = one-dimensional writable destination, disjoint from data and probabilities,
            with one element per probability. Its element type determines result precision.
        workspace = writable array or Mir slice with distinct elements of the observation type,
            disjoint from the other arguments. For an input without a sorted-range wrapper and a nonempty batch,
            its flattened length must cover every observation. Excess elements are untouched.
            A supported ascending SortedRange leaves the workspace untouched.
    Returns:
        Writes quantiles to output in caller probability order, including repeated requests.
    +/
    void quantileSortFirstCopyInto(Data, P, Output, Workspace)(scope auto ref Data data,
        scope auto ref P probabilities, scope auto ref Output output, scope auto ref Workspace workspace)
    {
        copyQuantilesInto!(quantileSortFirstInto, algorithm)(data, probabilities, output, workspace);
    }
}

/// ditto
template quantileSortFirstCopyInto(string algorithm)
{
    alias quantileSortFirstCopyInto = .quantileSortFirstCopyInto!(__traits(getMember, QuantileAlgo, algorithm));
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    const int[3] values = [9, 1, 5];
    const double[2] levels = [0.75, 0.25];
    int[8] storage = -1;
    double[2] output;
    quantileSortFirstCopyInto(values, levels, output, storage[].sliced.stride(2));
    assert(storage == [1, -1, 5, -1, 9, -1, -1, -1]);
    assert(output == [7, 3]);
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.range : assumeSorted;
    int[4] values = [2, 1, 9, 3];
    const double[2] levels = [1, 0];
    int[2] output;
    int[4] workspace;
    static assert(!__traits(compiles, quantileSortFirstCopyInto!"type1"(values, levels, output)));
    quantileSortFirstCopyInto!"type1"(values, levels, output, workspace);
    assert(values == [2, 1, 9, 3] && output == [9, 1]);
    const int[3] ordered = [3, 5, 7];
    quantileSortFirstCopyInto!(QuantileAlgo.type1)(assumeSorted(ordered[]), levels, output, workspace[0 .. 0]);
    assert(output == [7, 3]);
}

/++ Sort a writable observation workspace and write quantiles to caller storage.
Use $(LREF quantileSortFirstCopyInto) to sort a copy and preserve the original observation order.
Params:
    algorithm = estimator, default type7
    workspace = mutable array or Mir slice to sort in ascending flattened order,
        or a random-access Phobos SortedRange with a length and the default ascending predicate.
        A nonempty request requires two observations for types 1–9 or one for Harrell-Davis.
    probabilities = one-dimensional floating-point probabilities in [0, 1]
    output = writable destination with one element per probability. Its element type determines
        result precision. Workspace, probabilities, and output must be disjoint.
Returns:
    Quantiles are written to output in caller probability order. Workspace is left sorted.
+/
template quantileSortFirstInto(QuantileAlgo algorithm = QuantileAlgo.type7)
{
    /// ditto
    void quantileSortFirstInto(Data, P, Output)(scope auto ref Data workspace,
        scope auto ref P probabilities, scope auto ref Output output)
    {
        static if (isPhobosSortedRange!Data)
            quantileAssumeSortedInto!algorithm(workspace, probabilities, output);
        else
        {
            import mir.ndslice.sorting : sort;
            import mir.ndslice.topology : flattened;
            scope auto values = quantileSlice(workspace).flattened;
            sort(values);
            quantileAssumeSortedInto!algorithm(values, probabilities, output);
        }
    }
}

/// ditto
template quantileSortFirstInto(string algorithm)
{
    alias quantileSortFirstInto = .quantileSortFirstInto!(__traits(getMember, QuantileAlgo, algorithm));
}

/// Sort a strided workspace while writing results in request order.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    int[6] storage = [9, 99, 1, 99, 4, 99];
    const double[3] levels = [0.75, 0.25, 0.75];
    double[6] output = -1;
    quantileSortFirstInto!"type7"(storage[].sliced.stride(2), levels, output[].sliced.stride(2));
    assert(storage == [1, 99, 4, 99, 9, 99]);
    assert(output == [6.5, -1, 2.5, -1, 6.5, -1]);
}

version(mir_stat_test) @safe unittest
{
    import std.range : assumeSorted;
    const int[6] ordered = [-1, 2, 2, 4, 7, 9];
    const double[6] levels = [1, 0.125, 0, 0.5, 0.25, 0.5];
    double[6] output;
    quantileSortFirstInto(assumeSorted(ordered[]), levels, output);
    assert(output[] == quantileAssumeSorted(ordered, levels));
}

// Keep data and probability types deducible when an estimator is bound as a template alias.
private template bindSortedQuantileOptions(alias query, Options...)
{
    auto bindSortedQuantileOptions(Args...)(scope auto ref Args args)
    {
        return query!Options(args);
    }
}

/++ Write quantiles of ascending observations into caller-provided output without allocating.
The observations may be read-only. Output must have one element per probability and must
not overlap the observations or probabilities. The output element type determines the result precision.
+/
void quantileAssumeSortedInto(QuantileAlgo algorithm = QuantileAlgo.type7, Data, P, Output)(
    scope auto ref Data data, scope auto ref P probabilities, scope auto ref Output output)
{
    writeSortedQuantiles!algorithm(sortedQuantileValues(data), quantileSlice(probabilities), quantileSlice(output));
}

/// ditto
template quantileAssumeSortedInto(string algorithm)
{
    alias quantileAssumeSortedInto = bindSortedQuantileOptions!(.quantileAssumeSortedInto, __traits(getMember, QuantileAlgo, algorithm));
}

version(mir_stat_test)
@safe unittest
{
    import mir.ndslice : sliced, stride;
    const int[6] data = [1, 99, 3, 99, 7, 99];
    const double[2] levels = [0.75, 0.25];
    auto values = data[].sliced.stride(2);
    double[4] storage = [-1, -1, -1, -1];
    auto output = storage[].sliced.stride(2);
    quantileAssumeSortedInto(values, levels, output);
    assert(storage == [5.0, -1, 2, -1]);
    storage[] = -1;
    quantileAssumeSortedInto!"type7"(values, levels, output);
    assert(storage == [5.0, -1, 2, -1]);
}

/++
Compute ordinary quantiles from observations in ascending order. Arrays and Mir
slices are read in flattened iteration order. A random-access Phobos SortedRange
with a length and the default ascending predicate is also accepted. The caller
guarantees ascending order and the absence of NaNs. Selected zeros retain their
stored sign. Probability forms, result types, and the treatment of tied zeros
follow $(LREF quantile).
+/
auto quantileAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type7, Data, P...)(
    scope auto ref Data data, scope auto ref P probabilities)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    scope auto values = sortedQuantileValues(data);
    QuantileContext context;
    return dispatchQuantile!(F, algorithm, false, QuantileAllocation.gc, true)(context, values, probabilities);
}

/// ditto
auto quantileAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type7, Data, P...)(
    scope auto ref Data data, scope auto ref P probabilities)
{
    alias F = quantileType!(typeof(sortedQuantileValues(data)[0]), algorithm);
    return quantileAssumeSorted!(F, algorithm)(data, probabilities);
}

/// ditto
template quantileAssumeSorted(F, string algorithm)
{
    alias quantileAssumeSorted = bindSortedQuantileOptions!(.quantileAssumeSorted, F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template quantileAssumeSorted(string algorithm)
{
    alias quantileAssumeSorted = bindSortedQuantileOptions!(.quantileAssumeSorted, __traits(getMember, QuantileAlgo, algorithm));
}

/// Bind an estimator by name and reuse it for both quartiles.
version(mir_stat_test) @safe unittest
{
    const int[3] values = [1, 4, 9];
    alias quartiles = quantileAssumeSorted!"type7";
    assert(quartiles(values, 0.25) == 2.5);
    assert(quartiles(values, 0.75) == 6.5);
}

version(mir_stat_test) @safe unittest
{
    const int[3] values = [1, 4, 9];
    const double[2] levels = [0.75, 0.25];
    static assert(is(typeof(quantileAssumeSorted!"type1"(values, 0.5)) == int));
    assert(quantileAssumeSorted!(float, "type7")(values, levels) == [6.5f, 2.5f]);
    static assert(!__traits(compiles, quantileAssumeSorted!"unknown"(values, 0.5)));
}

/++ Return a reference-counted batch result. Scalar queries allocate no storage. Inputs and probability forms follow $(LREF quantileAssumeSorted). +/
auto rcquantileAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type7, Data, P...)(
    scope auto ref Data data, scope auto ref P probabilities)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    scope auto values = sortedQuantileValues(data);
    QuantileContext context;
    return dispatchQuantile!(F, algorithm, false, QuantileAllocation.rc, true)(context, values, probabilities);
}

/// ditto
auto rcquantileAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type7, Data, P...)(
    scope auto ref Data data, scope auto ref P probabilities)
{
    alias F = quantileType!(typeof(sortedQuantileValues(data)[0]), algorithm);
    return rcquantileAssumeSorted!(F, algorithm)(data, probabilities);
}

/// ditto
template rcquantileAssumeSorted(F, string algorithm)
{
    alias rcquantileAssumeSorted = bindSortedQuantileOptions!(.rcquantileAssumeSorted, F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template rcquantileAssumeSorted(string algorithm)
{
    alias rcquantileAssumeSorted = bindSortedQuantileOptions!(.rcquantileAssumeSorted, __traits(getMember, QuantileAlgo, algorithm));
}

version(mir_stat_test) @safe unittest
{
    const int[3] values = [1, 4, 9];
    assert(rcquantileAssumeSorted!"type7"(values, 0.5) == 4);
    assert(rcquantileAssumeSorted!(float, "type7")(values, 0.75) == 6.5f);
}

/++ Allocate the batch result with the supplied allocator. The caller releases the result. Scalar queries allocate no storage. Inputs and probability forms follow $(LREF quantileAssumeSorted). +/
auto makeQuantileAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type7, Allocator, Data, P...)(
    auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    if (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3)
{
    scope auto values = sortedQuantileValues(data);
    return dispatchQuantile!(F, algorithm, false, QuantileAllocation.custom, true)(allocator, values, probabilities);
}

/// ditto
auto makeQuantileAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type7, Allocator, Data, P...)(
    auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
{
    alias F = quantileType!(typeof(sortedQuantileValues(data)[0]), algorithm);
    return makeQuantileAssumeSorted!(F, algorithm)(allocator, data, probabilities);
}

/// ditto
template makeQuantileAssumeSorted(F, string algorithm)
{
    alias makeQuantileAssumeSorted = bindSortedQuantileOptions!(.makeQuantileAssumeSorted, F, __traits(getMember, QuantileAlgo, algorithm));
}

/// ditto
template makeQuantileAssumeSorted(string algorithm)
{
    alias makeQuantileAssumeSorted = bindSortedQuantileOptions!(.makeQuantileAssumeSorted, __traits(getMember, QuantileAlgo, algorithm));
}

version(mir_stat_test) @system unittest
{
    import std.experimental.allocator.mallocator : Mallocator;
    const int[3] values = [1, 4, 9];
    assert(makeQuantileAssumeSorted!"type7"(Mallocator.instance, values, 0.25) == 2.5);
    assert(makeQuantileAssumeSorted!(float, "type7")(Mallocator.instance, values, 0.75) == 6.5f);
}

version(mir_stat_test)
@system unittest
{
    import mir.ndslice : sliced, stride, map;
    import std.exception : assertThrown;
    import std.experimental.allocator : dispose;
    const int[6] data = [1, 99, 3, 99, 7, 99];
    const double[2] levels = [0.75, 0.25];
    auto values = data[].sliced.stride(2);
    auto owned()
    {
        const int[3] local = [1, 3, 7];
        return rcquantileAssumeSorted(local, 0.75, 0.25);
    }
    assert(owned() == [5.0, 2]);
    QuantileTestAllocator!() allocator;
    assert(makeQuantileAssumeSorted(allocator, values, 0.5) == 3);
    assert(allocator.allocations == 0);
    auto result = makeQuantileAssumeSorted!real(allocator, values, levels);
    assert(result == [5.0L, 2] && allocator.allocations == 1);
    allocator.dispose(result.field);
    double readLevel(double p)
    {
        if (p == 0.25) throw new Exception("probability read failure");
        return p;
    }
    assertThrown!Exception(makeQuantileAssumeSorted(allocator, values, levels[].sliced.map!readLevel));
    assert(allocator.allocations == 2 && allocator.releases == 2);
}

version(mir_stat_test)
@system unittest
{
    import mir.ndslice : sliced, stride;
    import std.range : assumeSorted;
    import std.experimental.allocator : dispose;
    const int[6] data = [1, 99, 3, 99, 7, 99];
    const double[2] levels = [0.75, 0.25];
    auto values = data[].sliced.stride(2);
    auto ordered = assumeSorted(values);
    double[4] storage = [-1, -1, -1, -1];
    auto output = storage[].sliced.stride(2);
    quantileInto(ordered, levels, output);
    assert(storage == [5.0, -1, 2, -1]);
    assert(rcquantile!real(ordered, levels) == [5.0L, 2]);
    QuantileTestAllocator!() allocator;
    auto result = makeQuantile!real(allocator, ordered, levels);
    assert(result == [5.0L, 2]);
    allocator.dispose(result.field);
}

version(mir_stat_test)
@safe unittest
{
    import mir.ndslice : sliced, strided, universal;
    import std.range : assumeSorted;
    import std.traits : EnumMembers;
    int[6] backing = [1, 99, 3, 99, 7, 99];
    auto values = backing[].sliced.universal.strided(2);
    const double[4] levels = [0.75, 0, 0.5, 1];
    static foreach (algorithm; EnumMembers!QuantileAlgo)
    static if (isHyndmanFanQuantile!algorithm)
    {{
        auto expected = quantile!algorithm(values, levels);
        assert(quantileAssumeSorted!algorithm(values, levels) == expected);
        assert(quantileAssumeSorted!algorithm(assumeSorted(values), 0.75) == expected[0]);
    }}
    assert(quantileAssumeSorted(values) == [1.0, 2, 3, 5, 7]);
    assert(quantileAssumeSorted!real(values, 1.0, 0.0) == [7.0L, 1.0L]);
    static assert(!__traits(compiles, quantileAssumeSorted(assumeSorted!"a > b"(values), 0.5)));
}

/// Omit probabilities to obtain the minimum, quartiles, and maximum.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    int[5] data = [4, 0, 3, 1, 2];
    auto result = quantile(data);
    assert(result == [0.0, 1, 2, 3, 4]);
    assert(data[] == [4, 0, 3, 1, 2]);
}

/// ditto
template quantile(F, string algorithm, bool allowModifySlice = false)
{
    mixin("alias quantile = .quantile!(F, QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

/// ditto
template quantile(string algorithm, bool allowModifySlice = false)
{
    mixin("alias quantile = .quantile!(QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

// Defaults preserve result precision, algorithm selection, and owning storage.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.primitives: DeepElementType;
    import std.meta: AliasSeq;
    static foreach (factory; AliasSeq!(quantile, rcquantile))
    {{
        const float[6] data = [9, 0, 7, 2, 5, 3];
        const double[5] levels = [0, 0.25, 0.5, 0.75, 1];
        auto result = factory(data[].sliced);
        static assert(is(DeepElementType!(typeof(result)) == float));
        assert(result == factory(data, levels));
        auto precise = factory!real(data[]);
        static assert(is(DeepElementType!(typeof(precise)) == real));
        assert(precise == factory!real(data, levels));
        assert(factory!"type1"(data) == factory!"type1"(data, levels));
        float[6] workspace = data;
        assert((factory!(QuantileAlgo.type7, true)(workspace) == result));
    }}
    auto escaped = () @safe pure nothrow {
        double[5] local = [4, 3, 2, 1, 0];
        return quantile(local);
    }();
    assert(escaped == [0.0, 1, 2, 3, 4]);
}

version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    import mir.primitives: DeepElementType;
    const int[6] data = [9, 0, 7, 2, 5, 3];
    const double[5] levels = [0, 0.25, 0.5, 0.75, 1];
    auto result = makeQuantile!real(Mallocator.instance, data);
    scope(exit) Mallocator.instance.dispose(result.field);
    static assert(is(DeepElementType!(typeof(result)) == real));
    assert(result == rcquantile!real(data, levels));
    auto discrete = makeQuantile!"type1"(Mallocator.instance, data);
    scope(exit) Mallocator.instance.dispose(discrete.field);
    assert(discrete == rcquantile!"type1"(data, levels));
}

/// GC results own their storage independently of local inputs.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: IteratorOf;
    static auto fromLocal()
    {
        double[5] observations = [4, 0, 3, 1, 2];
        const float[3] probabilities = [0.25f, 0.5f, 0.75f];
        auto result = quantile(observations[], probabilities[]);
        static assert(is(IteratorOf!(typeof(result)) == double*));
        observations[] = -1;
        return result;
    }
    auto result = fromLocal();
    assert(result == [1.0, 2.0, 3.0]);
}

version(mir_stat_test)
private struct QuantileTestAllocator(bool throwing = false)
{
    import std.experimental.allocator.mallocator: Mallocator;
    enum alignment = Mallocator.alignment;
    size_t allocations;
    size_t releases;
    size_t failAt;

    auto allocate(size_t bytes)
    {
        ++allocations;
        static if (throwing)
            if (failAt && allocations == failAt)
                throw new Exception("quantile allocation failure");
        return Mallocator.instance.allocate(bytes);
    }

    bool deallocate(void[] memory) @system pure nothrow @nogc
    {
        ++releases;
        return Mallocator.instance.deallocate(memory);
    }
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

// Scratch is released before return, while result storage remains caller-owned.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator: dispose;
    double[5] observations = [4, 0, 3, 1, 2];
    const float[3] probabilities = [0.25f, 0.5f, 0.75f];
    QuantileTestAllocator!() allocator;
    auto result = makeQuantile!double(allocator, observations[], probabilities[]);
    assert(allocator.allocations == 2 && allocator.releases == 1);
    assert(result == [1.0, 2.0, 3.0]);
    allocator.dispose(result.field);
    assert(allocator.releases == 2);

    assert(makeQuantile(allocator, observations[], 0.5) == 2.0);
    assert(allocator.allocations == 3 && allocator.releases == 3);

    // Small batches need no temporary allocation when observations are mutable.
    auto inPlace = makeQuantile!(double, "type7", true)(
        allocator, observations[], probabilities[]);
    assert(allocator.allocations == 4 && allocator.releases == 3);
    assert(inPlace == [1.0, 2.0, 3.0]);
    allocator.dispose(inPlace.field);
    assert(makeQuantile!(QuantileAlgo.type7, true)(
        allocator, observations[], 0.5) == 2.0);
    assert(allocator.allocations == 4 && allocator.releases == 4);
}

// Three probabilities over integer observations use adaptive caching at the threshold.
version(mir_stat_test)
@system pure nothrow unittest
{
    import std.experimental.allocator: dispose;
    int[257] observations;
    foreach (i, ref value; observations) value = cast(int)((i * 173) % 257) - 128;
    static foreach (member; __traits(allMembers, QuantileAlgo))
    static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
    {{
        enum algorithm = __traits(getMember, QuantileAlgo, member);
        foreach (n; [255, 256, 257])
        foreach (levels; [[0.83, 0.17, 0.51], [0.0001, 0.0002, 0.0003],
                         [0.9999, 0.9998, 0.9997], [0.37, 0.37, 0.37],
                         [0.23, 1.0, 0.67], [0.5, 0.0, 1.0]])
        {
            const original = observations;
            auto gc = quantile!algorithm(observations[0 .. n], levels[]);
            auto rc = rcquantile!algorithm(observations[0 .. n], levels[]);
            QuantileTestAllocator!() allocator;
            auto custom = makeQuantile!algorithm(allocator, observations[0 .. n], levels[]);
            assert(allocator.allocations == (n >= 256 ? 3 : 2));
            assert(allocator.releases == allocator.allocations - 1);
            foreach (i, p; levels)
            {
                const expected = rcquantile!algorithm(observations[0 .. n], p);
                assert(gc[i] == expected && rc[i] == expected && custom[i] == expected);
            }
            assert(observations == original);
            allocator.dispose(custom.field);
            assert(allocator.allocations == allocator.releases);

            auto workspace = observations;
            auto inPlace = makeQuantile!(algorithm, true)(allocator, workspace[0 .. n], levels[]);
            assert(allocator.allocations == (n >= 256 ? 5 : 3));
            foreach (i; 0 .. 3) assert(inPlace[i] == rc[i]);
            allocator.dispose(inPlace.field);
            assert(allocator.allocations == allocator.releases);
        }
    }}

    // Floating observations retain the uncached three-probability allocation path.
    double[256] floating;
    foreach (i, ref v; floating) v = observations[i];
    double[3] levels = [0.2, 0.5, 0.8];
    QuantileTestAllocator!() allocator;
    auto result = makeQuantile(allocator, floating[], levels[]);
    assert(allocator.allocations == 2 && allocator.releases == 1);
    allocator.dispose(result.field);
}

// Larger batches share selection work across all allocation policies, with
// prompt disposal of custom scratch and unchanged output ordering.
version(mir_stat_test)
@system pure nothrow unittest
{
    import std.experimental.allocator: dispose;
    long[16] observations;
    foreach (i, ref value; observations) value = long.max - cast(long)((i * 7) % 16);
    double[17] probabilities;
    foreach (i, ref p; probabilities) p = cast(double)((i * 7) % 17) / 16;
    static foreach (member; __traits(allMembers, QuantileAlgo))
    static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, member)))
    {{
        enum algorithm = __traits(getMember, QuantileAlgo, member);
        auto gc = quantile!algorithm(observations[], probabilities[]);
        auto rc = rcquantile!algorithm(observations[], probabilities[]);
        QuantileTestAllocator!() allocator;
        auto custom = makeQuantile!algorithm(allocator, observations[], probabilities[]);
        assert(allocator.allocations == 3 && allocator.releases == 2);
        foreach (i, p; probabilities)
        {
            const expected = rcquantile!algorithm(observations[], p);
            assert(gc[i] == expected && rc[i] == expected && custom[i] == expected);
        }
        allocator.dispose(custom.field);
        assert(allocator.releases == 3);

        long[16] workspace = observations;
        auto inPlace = makeQuantile!(algorithm, true)(allocator, workspace[], probabilities[]);
        assert(allocator.allocations == 5 && allocator.releases == 4);
        foreach (i; 0 .. probabilities.length) assert(inPlace[i] == rc[i]);
        allocator.dispose(inPlace.field);
        assert(allocator.releases == 5);
    }}
}

version(mir_stat_test)
@system unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    const int[16] observations = [3, 0, 2, 1, 7, 4, 6, 5, 11, 8, 10, 9, 15, 12, 14, 13];
    double[16] probabilities;
    probabilities[] = 0.5;
    QuantileTestAllocator!true failing;
    failing.failAt = 3;
    assertThrown!Exception(makeQuantile(failing, observations[], probabilities[]));
    assert(failing.allocations == 3 && failing.releases == 2);

    static double failRead(double p) { throw new Exception("probability read failure"); }
    QuantileTestAllocator!() readFailure;
    assertThrown!Exception(makeQuantile(readFailure, observations[], probabilities[].sliced.map!failRead));
    assert(readFailure.allocations == 3 && readFailure.releases == 3);
}

// Endpoint-only integral batches need only result storage.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator: dispose;
    const long[4] values = [1, long.max, 0, long.min];
    const double[3][3] batches = [[1.0, 0, 1], [0.0, 0, 0], [1.0, 1, 1]];
    foreach (ref levels; batches)
    {
        QuantileTestAllocator!() allocator;
        auto result = makeQuantile!(QuantileAlgo.type1)(allocator, values[], levels[]);
        assert(allocator.allocations == 1);
        foreach (i, p; levels)
            assert(result[i] == (p == 0 ? long.min : long.max));
        allocator.dispose(result.field);
        assert(allocator.releases == 1);
    }
    long[4] mutableValues = values;
    auto endpoints = rcquantile!(QuantileAlgo.type7, true)(mutableValues[], 1.0, 0.0);
    assert(endpoints[0] == cast(double)long.max && endpoints[1] == cast(double)long.min);
}

// Direct endpoint queries preserve the workspace and honor the scratch contract.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import core.exception: AssertError;
    int[5] values = [8, 2, 5, 1, 9];
    const original = values;
    const double[3] levels = [1, 0, 1];
    double[3] output = [-1, -1, -1];
    ulong[2] scratch = [ulong.max, ulong.max];
    bool rejected;
    try quantileInto(values[], levels[], output[], scratch[0 .. 0]);
    catch (AssertError) rejected = true;
    assert(rejected && output[] == [-1.0, -1.0, -1.0] && values == original);
    quantileInto(values[], levels[], output[], scratch[]);
    assert(output[] == [9.0, 1.0, 9.0] && values == original);
    assert(scratch[0] == 0 && scratch[1] == ulong.max);
    output[] = 0;
    quantileInto(values[], levels[], output[]);
    assert(output[] == [9.0, 1.0, 9.0] && values == original);
}

// Interleaved extrema use the same cached partitions as explicit endpoints-last order.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    int[97] values;
    foreach (i, ref value; values) value = cast(int)((37 * i) % values.length);
    auto reordered = values;
    const double[6] mixed = [1, 0.25, 0, 0.75, 1, 0.5];
    const double[6] interiorFirst = [0.25, 0.75, 0.5, 1, 0, 1];
    double[6] output, reference;
    ulong[2] scratch, referenceScratch;
    quantileInto(values[], mixed[], output[], scratch[]);
    quantileInto(reordered[], interiorFirst[], reference[], referenceScratch[]);
    assert(output[] == [96.0, 24.0, 0.0, 72.0, 96.0, 48.0]);
    assert(reference[] == [24.0, 72.0, 48.0, 96.0, 0.0, 96.0]);
    assert(values == reordered && scratch == referenceScratch);
}

// Floating extrema include subnormals and infinities.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator: dispose;
    const double[3] levels = [1, 0, 1];
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[4] values = [T.min_normal / 2, -T.min_normal / 2, 0, T.infinity];
        QuantileTestAllocator!() allocator;
        auto result = makeQuantile(allocator, values[], levels[]);
        assert(allocator.allocations == 1 && result[0] == T.infinity &&
            result[1] == -T.min_normal / 2 && result[2] == result[0]);
        allocator.dispose(result.field);
        T[3] output;
        ulong[1] scratch = [ulong.max];
        quantileInto(values[], levels[], output[], scratch[]);
        assert(output[0] == T.infinity && output[1] == -T.min_normal / 2 && scratch[0] == 0);

        // Repeated requests, either input order, and single-sign zero inputs.
        foreach (first; [-T(0), T(0)])
        foreach (last; [-T(0), T(0)])
        {
            values = [first, last, first, last];
            const minZero = first is -T(0) || last is -T(0) ? -T(0) : T(0);
            const maxZero = first is T(0) || last is T(0) ? T(0) : -T(0);
            quantileInto(values[], levels[], output[], scratch[]);
            assert(output[0] is maxZero && output[1] is minZero && output[2] is maxZero);
            result = makeQuantile(allocator, values[], levels[]);
            foreach (i; 0 .. levels.length) assert(result[i] is output[i]);
            allocator.dispose(result.field);
        }
        assert(allocator.releases == allocator.allocations);
    }}
}

// Keep real extrema in their original precision and leave direct storage intact.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator: dispose;
    const real[4] original = [1 + real.epsilon, 1, 1 - real.epsilon, 1];
    const real[3][3] batches = [[0.0L, 1, 0], [0.0L, 0, 0], [1.0L, 1, 1]];
    foreach (ref levels; batches)
    {
        real[4] values = original;
        real[3] output;
        quantileInto(values[], levels[], output[]);
        assert(values == original);
        QuantileTestAllocator!() allocator;
        auto allocated = makeQuantile!real(allocator, values[], levels[]);
        auto counted = rcquantile!(real, QuantileAlgo.type7, true)(values[], levels[]);
        assert(allocator.allocations == 1 && values == original);
        foreach (i, p; levels)
        {
            const expected = p == 0 ? 1 - real.epsilon : 1 + real.epsilon;
            assert(output[i] == expected && allocated[i] == expected && counted[i] == expected);
        }
        allocator.dispose(allocated.field);
        assert(allocator.releases == 1);
    }
}

// Two endpoints and one interior quantile use only the ordinary copy and
// result allocations. A negative zero at an interior rank requires fallback.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator: dispose;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double))
    {{
        T[65] values;
        foreach (i, ref value; values) value = cast(T)(cast(int)((i * 37) % 65) - 32);
        const double[3][2] batches = [[1.0, 0.25, 0], [0.0, 1, 0.25]];
        foreach (ref levels; batches)
        {
            QuantileTestAllocator!() allocator;
            auto result = makeQuantile(allocator, values[], levels[]);
            foreach (i, p; levels) assert(result[i] == (p == 0 ? -32 : p == 1 ? 32 : -16));
            assert(allocator.allocations == 2 && allocator.releases == 1);
            allocator.dispose(result.field);
        }
        values[] = 0;
        values[0] = -1;
        values[1] = 1;
        values[2] = -T(0);
        const double[3] levels = [1, 0.5, 0];
        auto reference = values;
        T[3] expected;
        quantileInto(reference[], levels[], expected[]);
        auto result = rcquantile(values[], levels[]);
        foreach (i; 0 .. 3) assert(result[i] is expected[i]);
    }}
}

// Integral mixed batches collect extrema during copying without changing
// interpolation, allocation ownership, or caller ordering.
version(mir_stat_test)
@system unittest
{
    import std.experimental.allocator: dispose;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(int, long, ulong))
    {{
        T[65] original;
        foreach (i, ref value; original) value = cast(T)((i * 37) % 65);
        original[0] = T.min;
        original[1] = T.max;
        const double[3][6] batches = [
            [0.0, 0.25, 1], [1.0, 0.25, 0], [0.0, 1, 0.25],
            [1.0, 0, 0.25], [0.25, 0, 1], [0.25, 1, 0]];
        foreach (n; [63, 64, 65])
        foreach (ref levels; batches)
        static foreach (algorithm; AliasSeq!(QuantileAlgo.type1, QuantileAlgo.type2,
            QuantileAlgo.type3, QuantileAlgo.type4, QuantileAlgo.type5,
            QuantileAlgo.type6, QuantileAlgo.type7, QuantileAlgo.type8, QuantileAlgo.type9))
        {{
            auto values = original;
            double[3] expected;
            quantileIntoImpl!(algorithm, false, false)(values[0 .. n], levels[], expected[], null);
            QuantileTestAllocator!() allocator;
            auto result = makeQuantile!(double, algorithm)(allocator, original[0 .. n], levels[]);
            assert(result.field == expected[]);
            assert(allocator.allocations == 2 && allocator.releases == 1);
            allocator.dispose(result.field);
            assert(allocator.releases == 2);
            assert(rcquantile!(double, algorithm)(original[0 .. n], levels[]).field == expected[]);
            assert(quantile!(double, algorithm)(original[0 .. n], levels[]).field == expected[]);
        }}
        auto saved = original;
        auto exact = rcquantile!(T, QuantileAlgo.type1)(original[], batches[0][]);
        assert(exact[0] == T.min && exact[2] == T.max && original == saved);
        QuantileTestAllocator!() inPlace;
        auto result = makeQuantile!(double, QuantileAlgo.type7, true)(inPlace, original[], batches[0][]);
        assert(inPlace.allocations == 1);
        inPlace.dispose(result.field);
        assert(inPlace.releases == 1);
    }}
}

// Both the input and the batch must be large enough to amortize automatic
// scratch allocation. Explicit scratch remains usable below either cutoff.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator: dispose;
    int[32] original;
    foreach (i, ref value; original) value = cast(int)((i * 7) % 32);
    double[16] probabilities;
    foreach (i, ref p; probabilities) p = cast(double)((i * 11) % 16) / 15;
    foreach (n; [15, 16, 31, 32])
    foreach (count; [3, 4, 5])
    {
        QuantileTestAllocator!() allocator;
        auto result = makeQuantile(allocator, original[0 .. n], probabilities[0 .. count]);
        const expectedAllocations = (count == 5 && n >= 16) || (count == 4 && n == 32) ? 3 : 2;
        assert(allocator.allocations == expectedAllocations);
        assert(allocator.releases == expectedAllocations - 1);
        auto inPlaceWorkspace = original;
        QuantileTestAllocator!() inPlaceAllocator;
        auto inPlace = makeQuantile!(QuantileAlgo.type7, true)(
            inPlaceAllocator, inPlaceWorkspace[0 .. n], probabilities[0 .. count]);
        assert(inPlace == result);
        assert(inPlaceAllocator.allocations == expectedAllocations - 1);
        inPlaceAllocator.dispose(inPlace.field);
        assert(inPlaceAllocator.releases == inPlaceAllocator.allocations);
        auto workspace = original;
        double[16] output;
        ulong[1] scratch;
        quantileInto(workspace[0 .. n], probabilities[0 .. count], output[0 .. count], scratch[]);
        foreach (i; 0 .. count)
        {
            const expected = rcquantile(original[0 .. n], probabilities[i]);
            assert(result[i] == expected && output[i] == expected);
        }
        allocator.dispose(result.field);
        assert(allocator.releases == expectedAllocations);
    }
}

// A safe allocator gives the custom factory an @safe usage path.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import std.experimental.allocator.gc_allocator: GCAllocator;
    struct SafeAllocator
    {
        enum alignment = GCAllocator.alignment;
        size_t releases;
        void[] allocate(size_t bytes) @safe pure nothrow
        {
            return GCAllocator.instance.allocate(bytes);
        }
        bool deallocate(void[] memory) @safe pure nothrow @nogc
        {
            // Reclamation belongs to the GC; existing aliases remain valid.
            ++releases;
            return true;
        }
    }
    SafeAllocator allocator;
    const double[4] observations = [3, 0, 2, 1];
    const float[2] probabilities = [0.25f, 0.75f];
    auto result = makeQuantile(allocator, observations, probabilities);
    assert(result == [0.75, 2.25] && allocator.releases == 1);
}

// Results survive local stack-backed observations and probabilities.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static auto fromLocal()
    {
        double[3] observations = [2, 0, 1];
        const float[2] probabilities = [0, 1];
        return rcquantile(observations[], probabilities[]);
    }
    auto result = fromLocal();
    assert(result == [0.0, 2.0]);
}

// Exceptions during allocation/copying and invalid probabilities release storage.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    import core.exception: AssertError;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    double[3] observations = [2, 0, 1];
    float[2] probabilities = [0.25f, 0.75f];

    QuantileTestAllocator!true allocator;
    allocator.failAt = 2;
    assertThrown!Exception(makeQuantile(allocator, observations[], probabilities[]));
    assert(allocator.allocations == 2 && allocator.releases == 1);

    static double failCopy(double value) @safe pure
    {
        throw new Exception("quantile observation failure");
    }
    QuantileTestAllocator!() copyAllocator;
    assertThrown!Exception(makeQuantile(copyAllocator,
        observations[].sliced.map!failCopy, probabilities[]));
    assert(copyAllocator.allocations == 1 && copyAllocator.releases == 1);

    QuantileTestAllocator!() invalidAllocator;
    probabilities[1] = 2;
    assertThrown!AssertError(makeQuantile(invalidAllocator, observations[], probabilities[]));
    assert(invalidAllocator.allocations == 2 && invalidAllocator.releases == 2);
}

// Every algorithm shares the same results across allocation policies.
version(mir_stat_test)
@system pure nothrow
unittest
{
    import std.meta: AliasSeq;
    import std.experimental.allocator: dispose;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    static foreach (algorithm; AliasSeq!(QuantileAlgo.type1, QuantileAlgo.type2,
        QuantileAlgo.type3, QuantileAlgo.type4, QuantileAlgo.type5, QuantileAlgo.type6,
        QuantileAlgo.type7, QuantileAlgo.type8, QuantileAlgo.type9))
    {{
        const int[6] observations = [5, 0, 4, 1, 3, 2];
        const float[3] probabilities = [0, 0.5f, 1];
        auto data = observations[].sliced(2, 3).transposed;
        auto gc = quantile(data, probabilities[]);
        auto rc = rcquantile!algorithm(data, probabilities[]);
        auto typedGc = quantile!algorithm(data, probabilities[]);
        QuantileTestAllocator!() allocator;
        auto custom = makeQuantile!algorithm(allocator, data, probabilities[]);
        scope(exit) allocator.dispose(custom.field);
        foreach (i; 0 .. probabilities.length)
        {
            const expected = rcquantile!algorithm(data, probabilities[i]);
            assert(rc[i] == expected && typedGc[i] == expected && custom[i] == expected);
        }
        assert(gc[0] == 0 && gc[1] == 2.5 && gc[2] == 5);
        assert(observations[] == [5, 0, 4, 1, 3, 2]);
    }}
}

// Into supports strided outputs and independent probability/result element types.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    int[4] observations = [4, 1, 3, 2];
    const double[2] probabilities = [0, 1];
    int[4] backing = [-1, -1, -1, -1];
    auto output = backing[].sliced(2, 2).transposed[0];
    quantileInto!"type1"(observations[], probabilities[], output);
    assert(backing[] == [1, -1, 4, -1]);

    double[0] noProbabilities;
    double[0] noOutput;
    quantileInto(observations[], noProbabilities[], noOutput[]);
    static assert(!__traits(compiles,
        quantileInto(observations[], probabilities[], probabilities[])));
}

// Reject the wrong destination size before modifying observations or output.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import core.exception: AssertError;
    double[3] observations = [2, 0, 1];
    double[2] probabilities = [0.25, 0.75];
    double[1] output = [-1];
    // Catching AssertError requires @system; the calculation itself is @safe.
    bool rejected;
    try
        quantileInto(observations[], probabilities[], output[]);
    catch (AssertError)
        rejected = true;
    assert(rejected);
    assert(observations[] == [2.0, 0.0, 1.0] && output[0] == -1);
}

// Scalar quantiles need no allocation when observations may be rearranged.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    double[5] observations = [4, 0, 3, 1, 2];
    assert(quantile!(QuantileAlgo.type7, true)(observations, 0.5) == 2.0);
    assert(quantile!(float, "type7", true)(observations, 0.25) == 1.0f);

    // The default RC path preserves observations without using the GC.
    const double[5] original = [4, 0, 3, 1, 2];
    assert(rcquantile(original, 0.5) == 2.0);
    assert(original[] == [4.0, 0.0, 3.0, 1.0, 2.0]);
}

// Probability precision must not select the allocated quantile result type.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced, IteratorOf;
    import mir.rc.array: RCI;
    import std.meta: AliasSeq;

    static foreach (F; AliasSeq!(float, double, real))
    {{
        static foreach (G; AliasSeq!(float, double, real))
        {{
            double[4] data = [0, 1, 2, 3];
            const G[2] probabilities = [G(0.25), G(0.75)];
            auto result = data[].sliced.rcquantile!F(probabilities[].sliced);
            auto variadic = data[].sliced.rcquantile!F(probabilities[0], probabilities[1]);
            static assert(is(IteratorOf!(typeof(result)) == RCI!F));
            static assert(is(IteratorOf!(typeof(variadic)) == RCI!F));
            foreach (i; 0 .. probabilities.length)
            {
                const expected = data[].sliced.rcquantile!F(probabilities[i]);
                assert(result[i] == expected && variadic[i] == expected);
            }
            assert(data[] == [0.0, 1.0, 2.0, 3.0]);
            assert(probabilities[0] == G(0.25) && probabilities[1] == G(0.75));
        }}
    }}
}

// Discontinuous quantiles preserve integers that float cannot represent exactly.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced, IteratorOf;
    import mir.rc.array: RCI;
    static foreach (algorithm; [QuantileAlgo.type1, QuantileAlgo.type3])
    {{
        int[2] data = [16777217, 16777219];
        float[2] probabilities = [0.25f, 0.75f];
        auto result = data[].sliced.rcquantile!algorithm(probabilities[].sliced);
        auto variadic = data[].sliced.rcquantile!algorithm(0.25f, 0.75f);
        static assert(is(IteratorOf!(typeof(result)) == RCI!int));
        static assert(is(IteratorOf!(typeof(variadic)) == RCI!int));
        foreach (i; 0 .. probabilities.length)
        {
            const expected = data[].sliced.rcquantile!algorithm(probabilities[i]);
            assert(result[i] == expected && variadic[i] == expected);
        }
        assert(result[0] == 16777217);
    }}
}

// An integral result must not round the probabilities before quantile selection.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    int[4] data = [1, 2, 3, 4];
    double[2] probabilities = [0.5, 1.0];
    auto result = data[].sliced.rcquantile!(int, QuantileAlgo.type1)(probabilities[].sliced);
    auto variadic = data[].sliced.rcquantile!(int, QuantileAlgo.type1)(0.5, 1.0);
    assert(result[0] == 2 && result[1] == 4);
    assert(variadic[0] == 2 && variadic[1] == 4);
}

/// Simple example
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;

    assert(x.quantile(0.5).approxEqual(2.0));

    auto qtile = [0.25, 0.75].sliced;

    assert(x.quantile(qtile).all!approxEqual([1.0, 3.0]));
    assert(x.quantile(0.25, 0.75).all!approxEqual([1.0, 3.0]));
}

//no change in x by default
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;
    auto x_copy = x.dup;
    auto result = x.quantile(0.5);

    assert(result.approxEqual(2.0));
    assert(x.all!approxEqual(x_copy));
}

/// Quantile of vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
              2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5].sliced;

    assert(x.quantile(0.5).approxEqual(5.20));

    auto qtile = [0.25, 0.75].sliced;

    assert(x.quantile(qtile).all!approxEqual([3.250, 8.500]));
}

/// Quantile of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.slice: sliced;

    auto x = [
        [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2],
        [2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5]
    ].fuse;

    assert(x.quantile(0.5).approxEqual(5.20));

    auto qtile = [0.25, 0.75].sliced;

    assert(x.quantile(qtile).all!approxEqual([3.250, 8.500]));
}

/// Row quantile of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: alongDim, byDim, map, flattened;

    auto x = [
        [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2],
        [2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5]
    ].fuse;

    auto result0 = [5.200, 5.700];

    // Use byDim or alongDim with map to compute median of row/column.
    assert(x.byDim!0.map!(a => a.quantile(0.5)).all!approxEqual(result0));
    assert(x.alongDim!1.map!(a => a.quantile(0.5)).all!approxEqual(result0));

    auto qtile = [0.25, 0.75].sliced;
    auto result1 = [[3.750, 7.600], [2.825, 9.025]];

    assert(x.byDim!0.map!(a => a.quantile(qtile)).all!(all!approxEqual)(result1));
}

/// Allow modification of input
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;
    auto x_copy = x.dup;

    auto result = x.quantile!(QuantileAlgo.type7, true)(0.5);
    assert(!x.all!approxEqual(x_copy));
}

/// Double-check probability is not modified
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;

    auto qtile = [0.25, 0.75].sliced;
    auto qtile_copy = qtile.dup;

    auto result = x.quantile!("type7", false)(qtile);
    assert(result.all!approxEqual([1.0, 3.0]));
    assert(qtile.all!approxEqual(qtile_copy));
}

// Multi-probability results own their storage after the inputs go out of scope.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced, IteratorOf;
    import mir.rc.array: RCI;

    static auto fromLocalInputs(bool variadic, bool modifyInput)()
    {
        import mir.ndslice.allocation: rcslice;
        static immutable samples = [4.0, 0, 3, 1, 2];
        static immutable levels = [0.25, 0.5, 0.75];
        auto values = rcslice!double(samples);
        auto probabilities = rcslice!double(levels);
        static if (variadic)
            auto result = values.rcquantile!(double, QuantileAlgo.type7, modifyInput)(
                probabilities[0], probabilities[1], probabilities[2]);
        else
            auto result = values.rcquantile!(double, QuantileAlgo.type7, modifyInput)(
                probabilities);

        // This also catches the old borrowed return type deterministically,
        // without depending on whether an allocator reuses the freed block.
        static assert(is(IteratorOf!(typeof(result)) == RCI!double));
        values[] = -1;
        probabilities[] = 0;
        return result;
    }

    static foreach (variadic; [false, true])
    {
        static foreach (modifyInput; [false, true])
        {
            {
                auto result = fromLocalInputs!(variadic, modifyInput)();
                assert(result == [1.0, 2.0, 3.0]);
                // Copies must retain ownership when the original is released.
                auto retained = result;
                result = typeof(result).init;
                assert(retained == [1.0, 2.0, 3.0]);
            }
        }
    }


}

/// Can also set algorithm type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
              2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5].sliced;

    assert(x.quantile!"type1"(0.5).approxEqual(5.20));
    assert(x.quantile!"type2"(0.5).approxEqual(5.20));
    assert(x.quantile!"type3"(0.5).approxEqual(5.20));
    assert(x.quantile!"type4"(0.5).approxEqual(5.20));
    assert(x.quantile!"type5"(0.5).approxEqual(5.20));
    assert(x.quantile!"type6"(0.5).approxEqual(5.20));
    assert(x.quantile!"type7"(0.5).approxEqual(5.20));
    assert(x.quantile!"type8"(0.5).approxEqual(5.20));
    assert(x.quantile!"type9"(0.5).approxEqual(5.20));
}

/// Can also set algorithm or output type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;

    auto a = [1, 1e100, 1, -1e100].sliced;

    auto x = a * 10_000;

    auto result0 = x.quantile!float(0.5);
    assert(result0 == 10_000f);
    static assert(is(typeof(result0) == float));

    auto result1 = x.quantile!(float, "type8")(0.5);
    assert(result1 == 10_000f);
    static assert(is(typeof(result1) == float));
}

/// Support for integral and user-defined types for type 1 & 3
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.topology: repeat;

    auto x = uint.max.repeat(3);
    assert(x.quantile!(uint, "type1")(0.5) == uint.max);
    assert(x.quantile!(uint, "type3")(0.5) == uint.max);

    static struct Foo {
        float x;
        alias x this;
    }

    Foo[] foo = [Foo(1f), Foo(2f), Foo(3f)];
    assert(foo.quantile!"type1"(0.5) == 2f);
    assert(foo.quantile!"type3"(0.5) == 2f);
}

/// Compute quantile along specified dimention of tensors
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: as, iota, alongDim, map, repeat;

    auto x = [
        [0.0, 1, 3],
        [4.0, 5, 7]
    ].fuse;

    assert(x.quantile(0.5).approxEqual(3.5));

    auto m0 = [2.0, 3.0, 5.0];
    assert(x.alongDim!0.map!(a => a.quantile(0.5)).all!approxEqual(m0));
    assert(x.alongDim!(-2).map!(a => a.quantile(0.5)).all!approxEqual(m0));

    auto m1 = [1.0, 5.0];
    assert(x.alongDim!1.map!(a => a.quantile(0.5)).all!approxEqual(m1));
    assert(x.alongDim!(-1).map!(a => a.quantile(0.5)).all!approxEqual(m1));

    assert(iota(2, 3, 4, 5).as!double.alongDim!0.map!(a => a.quantile(0.5)).all!approxEqual(iota([3, 4, 5], 3 * 4 * 5 / 2)));
}

/// Support for array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    double[] x = [3.0, 1.0, 4.0, 2.0, 0.0];

    assert(x.quantile(0.5).approxEqual(2.0));

    double[] qtile = [0.25, 0.75];

    assert(x.quantile(qtile).all!approxEqual([1.0, 3.0]));
}

//@nogc test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    static immutable x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
                          2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5];

    assert(x.sliced.rcquantile(0.5).approxEqual(5.20));

    static immutable qtile = [0.25, 0.75];
    static immutable result = [3.250, 8.500];

    assert(x.sliced.rcquantile(qtile).all!approxEqual(result));
}

// withAsSlice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static immutable a = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
                          2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5];

    auto x = RCArray!double(20);
    foreach(i, ref e; x)
        e = a[i];

    assert(x.rcquantile(0.5).approxEqual(5.20));

    auto qtile = RCArray!double(2);
    qtile[0] = 0.25;
    qtile[1] = 0.75;
    static immutable result = [3.250, 8.500];

    assert(x.rcquantile(qtile).all!approxEqual(result));
}

//x.length = 20, qtile at tenths
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
              2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5].sliced;
    auto qtile = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].sliced;

    assert(x.quantile!"type1"(qtile.dup).all!approxEqual([0.2, 1.0, 2.2, 3.5, 4.5, 5.2, 5.8, 8.2, 8.5, 9.2, 9.8]));
    assert(x.quantile!"type2"(qtile.dup).all!approxEqual([0.2, 1.4, 2.35, 3.65, 4.85, 5.2, 6.0, 8.35, 8.85, 9.2, 9.8]));
    assert(x.quantile!"type3"(qtile.dup).all!approxEqual([0.2, 1.0, 2.2, 3.5, 4.5, 5.2, 5.8, 8.2, 8.5, 9.2, 9.8]));
    assert(x.quantile!"type4"(qtile.dup).all!approxEqual([0.2, 1.0, 2.2, 3.5, 4.5, 5.2, 5.8, 8.2, 8.5, 9.2, 9.8]));
    assert(x.quantile!"type5"(qtile.dup).all!approxEqual([0.20, 1.40, 2.35, 3.65, 4.85, 5.20, 6.00, 8.35, 8.85, 9.20, 9.80]));
    assert(x.quantile!"type6"(qtile.dup).all!approxEqual([0.20, 1.08, 2.26, 3.59, 4.78, 5.20, 6.04, 8.41, 9.06, 9.20, 9.80]));
    assert(x.quantile!"type7"(qtile.dup).all!approxEqual([0.20, 1.72, 2.44, 3.71, 4.92, 5.20, 5.96, 8.29, 8.64, 9.20, 9.80]));
    assert(x.quantile!"type8"(qtile.dup).all!approxEqual([0.200000, 1.293333, 2.320000, 3.630000, 4.826667, 5.200000, 6.013333, 8.370000, 8.920000, 9.200000, 9.800000]));
    assert(x.quantile!"type9"(qtile.dup).all!approxEqual([0.2000, 1.3200, 2.3275, 3.6350, 4.8325, 5.2000, 6.0100, 8.3650, 8.9025, 9.200, 9.800]));
}

//x.length = 20, qtile at 5s
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
              2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5].sliced;
    auto qtile = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95].sliced;

    assert(x.quantile!"type1"(qtile.dup).all!approxEqual([0.2, 1.8, 2.5, 3.8, 5.2, 5.2, 6.2, 8.5, 9.2, 9.2]));
    assert(x.quantile!"type2"(qtile.dup).all!approxEqual([0.60, 2.00, 3.00, 4.15, 5.20, 5.50, 7.20, 8.50, 9.20, 9.50]));
    assert(x.quantile!"type3"(qtile.dup).all!approxEqual([0.2, 1.8, 2.5, 3.8, 5.2, 5.2, 6.2, 8.5, 9.2, 9.2]));
    assert(x.quantile!"type4"(qtile.dup).all!approxEqual([0.2, 1.8, 2.5, 3.8, 5.2, 5.2, 6.2, 8.5, 9.2, 9.2]));
    assert(x.quantile!"type5"(qtile.dup).all!approxEqual([0.60, 2.00, 3.00, 4.15, 5.20, 5.50, 7.20, 8.50, 9.20, 9.50]));
    assert(x.quantile!"type6"(qtile.dup).all!approxEqual([0.240, 1.860, 2.750, 4.045, 5.200, 5.530, 7.500, 8.500, 9.200, 9.770]));
    assert(x.quantile!"type7"(qtile.dup).all!approxEqual([0.960, 2.140, 3.250, 4.255, 5.200, 5.470, 6.900, 8.500, 9.200, 9.230]));
    assert(x.quantile!"type8"(qtile.dup).all!approxEqual([0.480000, 1.953333, 2.916667, 4.115000, 5.200000, 5.510000, 7.300000, 8.500000, 9.200000, 9.590000]));
    assert(x.quantile!"type9"(qtile.dup).all!approxEqual([0.51000, 1.96500, 2.93750, 4.12375, 5.20000, 5.50750, 7.27500, 8.50000, 9.20000, 9.56750]));
}

//x.length = 21, qtile at tenths
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [ 1.0, 9.3, 0.2, 8.1, 5.5, 3.3, 4.3, 7.9, 5.0, 5.0,
              10.0, 2.4, 1.7, 2.1, 3.6, 5.0, 8.8, 9.8, 6.0, 8.8,
               8.8].sliced;
    auto qtile = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].sliced;

    assert(x.quantile!"type1"(qtile.dup).all!approxEqual([0.2, 1.7, 2.4, 3.6, 5.0, 5.0, 6.0, 8.1, 8.8, 9.3, 10.0]));
    assert(x.quantile!"type2"(qtile.dup).all!approxEqual([0.2, 1.7, 2.4, 3.6, 5.0, 5.0, 6.0, 8.1, 8.8, 9.3, 10.0]));
    assert(x.quantile!"type3"(qtile.dup).all!approxEqual([0.2, 1.0, 2.1, 3.3, 4.3, 5.0, 6.0, 8.1, 8.8, 9.3, 10.0]));
    assert(x.quantile!"type4"(qtile.dup).all!approxEqual([0.20, 1.07, 2.16, 3.39, 4.58, 5.00, 5.80, 8.04, 8.80, 9.25, 10.00]));
    assert(x.quantile!"type5"(qtile.dup).all!approxEqual([0.20, 1.42, 2.31, 3.54, 4.93, 5.00, 6.19, 8.24, 8.80, 9.50, 10.00]));
    assert(x.quantile!"type6"(qtile.dup).all!approxEqual([0.20, 1.14, 2.22, 3.48, 4.86, 5.00, 6.38, 8.38, 8.80, 9.70, 10.00]));
    assert(x.quantile!"type7"(qtile.dup).all!approxEqual([0.2, 1.7, 2.4, 3.6, 5.0, 5.0, 6.0, 8.1, 8.8, 9.3, 10.0]));
    assert(x.quantile!"type8"(qtile.dup).all!approxEqual([0.200000, 1.326667, 2.280000, 3.520000, 4.906667, 5.000000, 6.253333, 8.286667, 8.800000, 9.566667, 10.000000]));
    assert(x.quantile!"type9"(qtile.dup).all!approxEqual([0.2000, 1.3500, 2.2875, 3.5250, 4.9125, 5.0000, 6.2375, 8.2750, 8.8000, 9.5500, 10.0000]));
}

//x.length = 21, qtile at 5s
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [ 1.0, 9.3, 0.2, 8.1, 5.5, 3.3, 4.3, 7.9, 5.0, 5.0,
              10.0, 2.4, 1.7, 2.1, 3.6, 5.0, 8.8, 9.8, 6.0, 8.8,
               8.8].sliced;
    auto qtile = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95].sliced;

    assert(x.quantile!"type1"(qtile.dup).all!approxEqual([1.0, 2.1, 3.3, 4.3, 5.0, 5.5, 7.9, 8.8, 8.8, 9.8]));
    assert(x.quantile!"type2"(qtile.dup).all!approxEqual([1.0, 2.1, 3.3, 4.3, 5.0, 5.5, 7.9, 8.8, 8.8, 9.8]));
    assert(x.quantile!"type3"(qtile.dup).all!approxEqual([0.2, 1.7, 2.4, 3.6, 5.0, 5.5, 7.9, 8.8, 8.8, 9.8]));
    assert(x.quantile!"type4"(qtile.dup).all!approxEqual([0.240, 1.760, 2.625, 3.845, 5.000, 5.275, 7.235, 8.625, 8.800, 9.775]));
    assert(x.quantile!"type5"(qtile.dup).all!approxEqual([0.640, 1.960, 3.075, 4.195, 5.000, 5.525, 7.930, 8.800, 8.975, 9.890]));
    assert(x.quantile!"type6"(qtile.dup).all!approxEqual([0.28, 1.82, 2.85, 4.09, 5.00, 5.55, 7.96, 8.80, 9.15, 9.98]));
    assert(x.quantile!"type7"(qtile.dup).all!approxEqual([1.0, 2.1, 3.3, 4.3, 5.0, 5.5, 7.9, 8.8, 8.8, 9.8]));
    assert(x.quantile!"type8"(qtile.dup).all!approxEqual([0.520000, 1.913333, 3.000000, 4.160000, 5.000000, 5.533333, 7.940000, 8.800000, 9.033333, 9.920000]));
    assert(x.quantile!"type9"(qtile.dup).all!approxEqual([0.55000, 1.92500, 3.01875, 4.16875, 5.00000, 5.53125, 7.93750, 8.80000, 9.01875, 9.91250]));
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

// The GC adapter preserves interpolation precision.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    int[2] values = [16_777_216, 16_777_218];
    assert(quantile(values, 0.5f) == 16_777_217);
}

// Mallocator requires @system, but custom interpolation remains @nogc.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    int[2] values = [16_777_216, 16_777_218];
    assert(makeQuantile(Mallocator.instance, values, 0.5f) == 16_777_217);
}

// Subtract integral quantiles before rounding their common large offset.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    enum long base = 1L << 53;
    long[3] values = [base + 2, base, base + 1];
    const original = values;
    assert(rcInterquartileRange(values[].sliced) == 1);
    assert(rcInterquartileRange(values[].sliced, 0.25f) == 1);
    assert(rcInterquartileRange(values[].sliced, 0.25, 0.75) == 1);
    assert(rcInterquartileRange!(QuantileAlgo.type1)(values[].sliced) == 2);
    assert(rcInterquartileRange!(double, QuantileAlgo.type1)(values[].sliced) == 2);
    // Type 6 clamps these probabilities to the endpoints. Preserve their
    // exact difference even when floating-point conversion would lose it.
    long[2] endpoints = [base, base + 1];
    assert(rcInterquartileRange!(QuantileAlgo.type6)(endpoints[].sliced, 0, 1) == 1);
    assert(values == original);
    assert(rcInterquartileRange!(QuantileAlgo.type7, true)(values[].sliced) == 1);
    ulong[3] top = [ulong.max - 2, ulong.max - 1, ulong.max];
    assert(rcInterquartileRange(top[].sliced) == 1);
    long[3] bottom = [long.min, long.min + 1, long.min + 2];
    assert(rcInterquartileRange(bottom[].sliced) == 1);
    assert(rcInterquartileRange!(QuantileAlgo.type1)(bottom[].sliced, 0.75, 0.25) == -2);
}

// Integer probability arguments select endpoints just like floating literals.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    int[3] integers = [2, 4, 8];
    double[3] floating = [2, 4, 8];
    assert(rcInterquartileRange(integers[].sliced, 0, 1) == 6);
    assert(rcInterquartileRange(floating[].sliced, 0, 1) == 6);
    assert(rcInterquartileRange(integers[].sliced, 0) == 6);
    assert(rcInterquartileRange(floating[].sliced, 0) == 6);
    assert(rcInterquartileRange!float(floating[].sliced, 0, 1) == 6);
    assert(rcInterquartileRange!(QuantileAlgo.type1)(integers[].sliced, 0, 1) == 6);
    assert(rcInterquartileRange!double(floating[].sliced, 0, 0.5L) == 2);
}

// Floating spreads retain interpolation offsets until the final subtraction.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    double[2] adjacent = [0x1p60, 0x1p60 + 256];
    assert(rcInterquartileRange(adjacent[].sliced) == 128);
    assert(rcInterquartileRange(adjacent[].sliced, 0.75, 0.25) == -128);
    assert(rcInterquartileRange(adjacent[].sliced, 0.5, 0.5) == 0);
    double[5] values = [0x1p60, 0x1p60 + 256, 0x1p60 + 512,
        0x1p60 + 768, 0x1p60 + 1024];
    const original = values;
    assert(rcInterquartileRange!float(values[].sliced) == 512);
    assert(values == original);
    assert(rcInterquartileRange!(float, QuantileAlgo.type7, true)(values[].sliced) == 512);
    assert(rcInterquartileRange!(QuantileAlgo.type1)(adjacent[].sliced) == 256);
}

// Weighted endpoint distances can fit even when their subtraction overflows.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[2] extremes = [-T.max, T.max];
        assert(rcInterquartileRange(extremes[].sliced) == T.max);
        assert(rcInterquartileRange(extremes[].sliced, 0, 1) == T.infinity);
        assert(rcInterquartileRange(extremes[].sliced, 0.5, 0.5) == 0);
        T[2] infinite = [T.infinity, T.infinity];
        assert(rcInterquartileRange(infinite[].sliced).isNaN);
    }}
}

// Scale a finite endpoint distance without overflowing the subtraction when
// the weighted distance still fits. Zero weight contributes nothing, even
// when the unweighted distance would overflow.
private W weightedQuantileGap(W, T, G)(T a, T b, G fraction)
{
    const W weight = fraction;
    if (weight == 0)
        return 0;
    const W x = a, y = b, gap = y - x;
    import std.math: isFinite;
    return isFinite(gap) ? gap * weight : y * weight - x * weight;
}

// Shared with robustScale so integral spreads are not reconstructed by
// subtracting two separately rounded quantiles.
package(mir.stat) auto quantileSpread(F, QuantileAlgo algorithm, bool modify,
    QuantileAllocation allocation = QuantileAllocation.rc, S, P, Q)(
    S source, P lo, Q hi)
{
    static if (modify)
        return interquartileRangeInPlace!(F, algorithm)(source, lo, hi);
    else
    {
        QuantileContext context;
        return allocatedQuantileSpread!(F, algorithm, allocation)(context, source, lo, hi);
    }
}

private auto allocatedQuantileSpread(F, QuantileAlgo algorithm, QuantileAllocation allocation,
    Context, S, P...)(ref Context context, S source, scope auto ref P bounds)
{
    import mir.primitives: DeepElementType;
    import mir.ndslice.topology: flattened;
    import std.traits: Unqual;
    alias T = Unqual!(DeepElementType!S);
    auto owner = allocateQuantiles!(T, allocation)(context, source.elementCount);
    static if (allocation == QuantileAllocation.custom)
        scope(exit) releaseQuantiles(context, owner);
    scope auto flat = source.lightScope.flattened;
    owner.lightScope[] = flat;
    return interquartileRangeInPlace!(F, algorithm)(owner.lightScope, bounds);
}

// Test symmetry in the common argument precision without changing either query.
private bool centralSymmetricQuantilePair(P, Q)(P lo, Q hi)
{
    import std.traits: CommonType;
    alias Level = CommonType!(P, Q, float);
    const Level first = lo, second = hi;
    const Level lower = first < second ? first : second;
    const Level upper = first < second ? second : first;
    return lower >= cast(Level) 0.25 && upper <= cast(Level) 0.75 &&
        upper == cast(Level)(1 - lower);
}

// Central symmetric spreads reuse requested ranks without allocating a bitmap.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    assert(centralSymmetricQuantilePair(0.25, 0.75));
    assert(centralSymmetricQuantilePair(0.75, 0.25));
    assert(centralSymmetricQuantilePair(0.4f, 1 - 0.4f));
    assert(centralSymmetricQuantilePair(0.5, 0.5));
    assert(!centralSymmetricQuantilePair(0.1, 0.9));
    assert(!centralSymmetricQuantilePair(0.3, 0.6));
    assert(!centralSymmetricQuantilePair(double.nan, 0.5));
    assert(!centralSymmetricQuantilePair(0.5, double.nan));
    long[1025] original, reference, workspace;
    foreach (i, ref value; original)
        value = long.max - cast(long)((i * 97 + 13) % 1025);
    const double[2][6] pairs = [[0.25, 0.75], [0.75, 0.25], [0.4, 0.6],
                               [0.5, 0.5], [0.1, 0.9], [0.3, 0.6]];
    foreach (n; [1023, 1024, 1025])
    foreach (pair; pairs)
    static foreach (algorithm; __traits(allMembers, QuantileAlgo))
    static if (isHyndmanFanQuantile!(__traits(getMember, QuantileAlgo, algorithm)))
    {{
        enum algo = __traits(getMember, QuantileAlgo, algorithm);
        reference[] = original[];
        workspace[] = original[];
        const expected = preparedQuantileSpread!(double, algo, false)(
            reference[0 .. n].sliced, pair[0], pair[1], null);
        assert((rcInterquartileRange!(double, algo, true)(
            workspace[0 .. n].sliced, pair[0], pair[1])) == expected);
    }}
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import std.meta: AliasSeq;
    import std.math: isNaN;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[1024] original, reference, workspace;
        foreach (shape; 0 .. 3)
        {
            foreach (i, ref value; original)
                value = shape == 0 ? cast(T)(i % 2 ? T.max : -T.max) :
                    shape == 1 ? T.infinity :
                    (i % 2 ? cast(T) 0 : -cast(T) 0.0);
            const double[2][3] pairs = [[0.25, 0.75], [0.75, 0.25], [0.5, 0.5]];
            foreach (pair; pairs)
            {
                reference[] = original[];
                workspace[] = original[];
                const expected = preparedQuantileSpread!(T, QuantileAlgo.type7, false)(
                    reference[].sliced, pair[0], pair[1], null);
                const actual = rcInterquartileRange!(T, QuantileAlgo.type7, true)(
                    workspace[].sliced, pair[0], pair[1]);
                assert(actual == expected || (isNaN(actual) && isNaN(expected)));
            }
        }
    }}
    int[2048] storage;
    foreach (i; 0 .. 1024) { storage[2 * i] = cast(int)i; storage[2 * i + 1] = -1; }
    assert(rcInterquartileRange!(QuantileAlgo.type7, true)(storage[].sliced.stride(2)) == 511.5);
    foreach (i; 0 .. 1024) assert(storage[2 * i + 1] == -1);
}

version(mir_stat_test)
@system pure nothrow unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.ndslice.slice: sliced;
    struct Allocator
    {
        size_t allocations, releases;
        void[] allocate(size_t bytes) nothrow @nogc
        {
            ++allocations;
            return Mallocator.instance.allocate(bytes);
        }
        bool deallocate(void[] memory) nothrow @nogc
        {
            ++releases;
            return Mallocator.instance.deallocate(memory);
        }
    }
    int[1024] original;
    foreach (i, ref value; original) value = cast(int)(1023 - i);
    auto input = original;
    assert(interquartileRange(input[].sliced) == 511.5);
    assert(rcInterquartileRange(input[].sliced) == 511.5);
    Allocator allocator;
    assert(makeInterquartileRange(allocator, input[]) == 511.5);
    assert(allocator.allocations == 1 && allocator.releases == 1);
    assert(input == original);
    assert(makeInterquartileRange!(QuantileAlgo.type7, true)(allocator, input[]) == 511.5);
    assert(allocator.allocations == 1 && allocator.releases == 1);
}


/++ Compute a quantile spread directly from ascending observations without scratch.
Indexed reads must be callable from $(D @safe pure nothrow @nogc) code.
Params:
    F = result type promoted as for interquartileRange, inferred when omitted
    algorithm = quantile convention, default type7
    data = ascending array, Mir slice in ascending flattened order, or indexed Phobos
        SortedRange with its default ascending predicate. At least two observations are required.
    probabilities = optional lower bound or lower and upper bounds in [0, 1].
        The defaults are 0.25 and 0.75. A single bound uses its complement as the upper bound.
Returns:
    The upper quantile minus the lower quantile using the spread arithmetic of $(LREF interquartileRange).
+/
auto interquartileRangeAssumeSorted(F, QuantileAlgo algorithm = QuantileAlgo.type7, Data, P...)(
    scope auto ref Data data, scope auto ref P probabilities)
    if (P.length <= 2)
{
    alias Result = quantileType!(F, algorithm);
    scope auto values = sortedQuantileValues(data);
    static if (P.length) auto lo = probabilities[0];
    else enum lo = 0.25;
    static if (P.length == 2) auto hi = probabilities[1];
    else auto hi = 1 - lo;
    static if (isHarrellDavis!algorithm)
    {
        assert(values.length >= 2, "interquartileRange requires at least two observations");
        auto rows = OrdinaryHarrellDavisRows!(typeof(values))(values);
        return harrellDavisSpread!(Result, algorithm, false)(rows, lo, hi);
    }
    else
        return preparedQuantileSpread!(Result, algorithm, false, false, true)(values, lo, hi, null);
}

/// ditto
auto interquartileRangeAssumeSorted(QuantileAlgo algorithm = QuantileAlgo.type7, Data, P...)(
    scope auto ref Data data, scope auto ref P probabilities)
    if (P.length <= 2)
{
    alias Element = typeof(sortedQuantileValues(data)[0]);
    return interquartileRangeAssumeSorted!(Element, algorithm)(data, probabilities);
}

///
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    const long[6] data = [long.max - 4, 0, long.max - 2, 0, long.max, 0];
    auto observations = data[].sliced.stride(2);
    assert(interquartileRangeAssumeSorted(observations) == 2);
    assert(interquartileRangeAssumeSorted!(double, QuantileAlgo.type1)(observations, 1, 0) == -4);
    const int[4] values = [1, 2, 4, 8];
    assert(interquartileRangeAssumeSorted(values, 0) == 7);
}

// Shared spread arithmetic for ordinary calls, tables, and histogram queries.
// Incremental callers retain a bitmap; sparse callers supply four zeroed ranks.
package(mir.stat) auto preparedQuantileSpread(F, QuantileAlgo algorithm, bool incremental,
    bool sparse = false, bool assumeSorted = false,
    S, P, Q)(S workspace, P lo, Q hi, scope ulong[] established)
{
    import std.traits: isIntegral, Unqual, CommonType;
    alias T = Unqual!(typeof(workspace[0]));
    // Accept integer probability arguments while retaining floating precision.
    alias Probability = CommonType!(P, Q);
    static if (isIntegral!Probability) alias Level = double;
    else alias Level = Probability;
    auto at(R)(Level p)
    {
        static if (assumeSorted)
            return quantileRanks!algorithm(workspace.length, p).evaluate!(R, algorithm)(workspace);
        else
            return selectQuantileImpl!(algorithm, R, incremental, PartitionPivotStrategy.midpoint, sparse)(
                workspace, p, established);
    }
    const lowerProbability = cast(Level) lo;
    const upperProbability = cast(Level) hi;
    static if (isIntegral!T || (isFloatingPoint!T && isFloatingPoint!F))
    {
        auto lower = at!void(lowerProbability);
        auto upper = at!void(upperProbability);
        return quantileSpreadFromParts!(F, Level)(lower, upper, lowerProbability > upperProbability);
    }
    else
    {
        const lower = at!F(lowerProbability);
        const upper = at!F(upperProbability);
        return upper - lower;
    }
}

private F quantileSpreadFromParts(F, Level, T, G)(QuantileParts!(T, G) lower,
    QuantileParts!(T, G) upper, bool reversed = false)
{
    import std.traits: CommonType;
    static if (isIntegral!T)
    {
        const negative = upper.low < lower.low;
        const ulong distance = negative ?
            cast(ulong) lower.low - cast(ulong) upper.low :
            cast(ulong) upper.low - cast(ulong) lower.low;
        static if (isIntegral!F)
        {
            // Selection algorithms have integral results. Do not round a large
            // exact difference through floating point or silently wrap it.
            if (negative)
            {
                static if (F.min < 0)
                {
                    const ulong limit = cast(ulong) F.max + 1;
                    assert(distance <= limit, "interquartileRange: result is out of range");
                    if (distance == limit) return F.min;
                    return cast(F) -cast(long) distance;
                }
                else assert(false, "interquartileRange: negative unsigned result");
            }
            assert(distance <= F.max, "interquartileRange: result is out of range");
            return cast(F) distance;
        }
        else
        {
            const real anchor = negative ? -cast(real) distance : cast(real) distance;
            const real upperOffset = upper.fraction *
                cast(real)(cast(ulong) upper.high - cast(ulong) upper.low);
            const real lowerOffset = lower.fraction *
                cast(real)(cast(ulong) lower.high - cast(ulong) lower.low);
            return cast(F)(anchor + (upperOffset - lowerOffset));
        }
    }
    else static if (isFloatingPoint!T && isFloatingPoint!F)
    {
        alias Work = CommonType!(T, F, Level, double);
        import std.math: isFinite;
        if (!isFinite(lower.low) || !isFinite(lower.high) ||
            !isFinite(upper.low) || !isFinite(upper.high))
        {
            const Work a = lower.fraction == 0 ? cast(Work)lower.low :
                interpolateQuantile!Work(lower.low, lower.high, lower.fraction);
            const Work b = upper.fraction == 0 ? cast(Work)upper.low :
                interpolateQuantile!Work(upper.low, upper.high, upper.fraction);
            return cast(F)(b - a);
        }
        const negative = reversed;
        if (negative)
        {
            auto tmp = lower;
            lower = upper;
            upper = tmp;
        }
        // Retain the selected observations until subtraction. Separately
        // rounded quantiles can lose a small spread around a large offset.
        // For ordered probabilities, combine nonnegative interval lengths.
        Work value;
        if (lower.low == upper.low && lower.high == upper.high)
            value = weightedQuantileGap!Work(lower.low, lower.high, upper.fraction - lower.fraction);
        else
            value = (cast(Work)upper.low - cast(Work)lower.high) +
                weightedQuantileGap!Work(lower.low, lower.high, 1 - lower.fraction) +
                weightedQuantileGap!Work(upper.low, upper.high, upper.fraction);
        return cast(F)(negative ? -value : value);
    }
    else
    {
        // Integral output is available only for a selection estimator.
        // Convert the selected observations, then check their distance.
        alias Selected = QuantileParts!(F, G);
        return quantileSpreadFromParts!(F, Level)(Selected(cast(F)lower.low), Selected(cast(F)upper.low));
    }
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto rcFrequencyMedian(Rows)(scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return rcFrequencyQuantile!F(rows, 0.5);
    }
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
With equal weights it follows the ordinary $(LREF median) convention.
With whole-number counts it follows the median of the expanded sample:
[0, 10] with counts [1, 3] represents [0, 10, 10, 10].

Weights are relative masses: multiplying every weight by the same positive
factor leaves the mathematical result unchanged. This function is equivalent
to $(D rcWeightedQuantile!(F, QuantileAlgo.type2)(data, weights, 0.5)).
It has one fixed convention, just as $(LREF median) does. To choose another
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
            borrowed with $(LREF assumeWeightedSorted)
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

private auto sortedWeightedSpread(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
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

private F allocatedWeightedSpread(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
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

/++
Difference between the weighted 75th and 25th percentiles.

Use this measure of spread when the middle half of the weighted distribution
is more useful than a standard deviation that is sensitive to extreme values.
The result has the same units as the observations. Inputs are not modified.

Choose a function family and quantile estimator:
$(UL
    $(LI With relative weights, $(D type1), the default, selects observed values at the two
        cumulative-weight thresholds. Use it to describe a weighted distribution.)
    $(LI $(LREF rcFrequencyInterquartileRange) with types 1 through 9 (default type7) uses
        whole-number occurrence counts and the corresponding expanded-sample
        quantile convention. Rescaling counts changes the sample.)
    $(LI For relative estimators, scaling
        all weights by a common positive factor leaves the mathematical result
        unchanged. See $(LREF QuantileAlgo) for their definitions.)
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
            borrowed with $(LREF assumeWeightedSorted)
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
    import mir.stat.descriptive.univariate.quantiles: QuantileAlgo;
    import mir.math.common: approxEqual;
    double[2] values = [0, 10];
    int[2] counts = [1, 3];
    double[2] probabilities = [0.25, 0.75];
    assert(rcWeightedInterquartileRange(values, counts) == 10);
    assert(rcWeightedInterquartileRange(values, probabilities) == 10);
    assert(rcFrequencyInterquartileRange!(QuantileAlgo.type7)(values, counts).approxEqual(2.5));
}

/++
Computes the interquartile range of the input.

For integral observations, the difference is computed before converting a common
large offset to floating point. Selection algorithms retain integral results;
the difference must fit the result type. Probabilities remain floating point
regardless of the result type.

For floating-point observations, interpolation and subtraction are combined
before rounding to the result type. This preserves small spreads around large
common offsets that can be lost by subtracting separately rounded quantiles.

By default, this function computes the result defined by $(LREF quantile), i.e.
`result = quantile(x, 0.75) - quantile(x, 0.25)`. There are also overloads for
providing a low value, as in `result = quantile(x, 1 - low) - quantile(x, low)`
and both a low and high value, as in `result = quantile(x, high) - quantile(x, low)`.

For ordinary Hyndman-Fan estimators other than $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 #.QuantileAlgo.type3, $(D QuantileAlgo.type3)),
by default, if `F` is not floating point type or complex type, then the result
will have a `double` type if `F` is implicitly convertible to a floating point
type or a type for which `isComplex!F` is true.

For $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 #.QuantileAlgo.type3, $(D QuantileAlgo.type3)), the return type is the
$(MATHREF sum, elementType) of the input.

Params:
    F = controls type of output
    quantileAlgo = algorithm for calculating quantile (default: $(LINK2 #.QuantileAlgo.type7, $(D QuantileAlgo.type7)))
    allowModifySlice = controls whether the input is modified in place, default is false

Returns:
    The interquartile range of the input.

See_also:
    $(LREF quantile)
+/
template rcInterquartileRange(F, QuantileAlgo quantileAlgo = QuantileAlgo.type7,
                            bool allowModifySlice = false)
{
    import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;

    /++
    Params:
        slice = slice
    +/
    @fmamath quantileType!(F, quantileAlgo) rcInterquartileRange(
        Iterator, size_t N, SliceKind kind)(
            Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return quantileSpread!(FF, quantileAlgo, allowModifySlice)(slice.move, 0.25, 0.75);
    }

    /++
    Params:
        slice = slice
        lo = low value
    +/
    @fmamath quantileType!(F, quantileAlgo) rcInterquartileRange(
        Iterator, size_t N, SliceKind kind, P)(
            Slice!(Iterator, N, kind) slice,
            P lo)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return quantileSpread!(FF, quantileAlgo, allowModifySlice)(slice.move, lo, 1 - lo);
    }

    /++
    Params:
        slice = slice
        lo = low value
        hi = high value
    +/
    @fmamath quantileType!(F, quantileAlgo) rcInterquartileRange(
        Iterator, size_t N, SliceKind kind, P, Q)(
            Slice!(Iterator, N, kind) slice,
            P lo,
            Q hi)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return quantileSpread!(FF, quantileAlgo, allowModifySlice)(slice.move, lo, hi);
    }

    /++
    Params:
        array = array
    +/
    @fmamath quantileType!(F[], quantileAlgo) rcInterquartileRange(scope F[] array...)
    {
        import mir.ndslice.slice: sliced;

        alias FF = typeof(return);
        return .rcInterquartileRange!(FF, quantileAlgo, allowModifySlice)(array.sliced);
    }

    /// ditto
    @fmamath auto rcInterquartileRange(SliceLike)(SliceLike x)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return .rcInterquartileRange!(F, quantileAlgo, allowModifySlice)(x.toSlice);
    }

    /++ Compute a spread directly from an ascending range.
    Indexed reads must be callable from $(D @safe pure nothrow @nogc) code.
    Params:
        data = Phobos SortedRange with the default ascending predicate and at least two observations
        probabilities = optional lower bound, or lower and upper bounds in [0, 1].
            The defaults are 0.25 and 0.75. A single bound selects its complement as the upper bound.
    Returns:
        The upper quantile minus the lower quantile, using the usual IQR result type.
    +/
    @fmamath auto rcInterquartileRange(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
        if (isPhobosSortedRange!Data && P.length <= 2)
    {
        return interquartileRangeAssumeSorted!(F, quantileAlgo)(data, probabilities);
    }
}

/// ditto
template rcInterquartileRange(QuantileAlgo quantileAlgo = QuantileAlgo.type7,
                            bool allowModifySlice = false)
{
    import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;

    /// ditto
    @fmamath quantileType!(Slice!(Iterator), quantileAlgo)
        rcInterquartileRange(Iterator, size_t N, SliceKind kind)(
            Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;

        alias F = typeof(return);
        return .rcInterquartileRange!(F, quantileAlgo, allowModifySlice)(slice.move);
    }

    /// ditto
    @fmamath quantileType!(Slice!(Iterator), quantileAlgo)
        rcInterquartileRange(Iterator, size_t N, SliceKind kind, F)(
            Slice!(Iterator, N, kind) slice,
            F lo)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return .rcInterquartileRange!(FF, quantileAlgo, allowModifySlice)(slice.move, lo);
    }

    /// ditto
    @fmamath quantileType!(Slice!(Iterator), quantileAlgo)
        rcInterquartileRange(Iterator, size_t N, SliceKind kind, F)(
            Slice!(Iterator, N, kind) slice,
            F lo,
            F hi)
    {
        import core.lifetime: move;

        alias FF = typeof(return);
        return .rcInterquartileRange!(FF, quantileAlgo, allowModifySlice)(slice.move, lo, hi);
    }

    /// ditto
    @fmamath quantileType!(T[], quantileAlgo)
        rcInterquartileRange(T)(scope T[] array...)
        if (!isPhobosSortedRange!T)
    {
        import core.lifetime: move;

        alias F = typeof(return);
        return .rcInterquartileRange!(F, quantileAlgo, allowModifySlice)(array);
    }

    /// ditto
    @fmamath auto rcInterquartileRange(SliceLike)(SliceLike x)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        alias F = quantileType!(typeof(x.toSlice), quantileAlgo);
        return .rcInterquartileRange!(F, quantileAlgo, allowModifySlice)(x);
    }

    /// ditto
    @fmamath auto rcInterquartileRange(Data, P...)(scope auto ref Data data, scope auto ref P probabilities)
        if (isPhobosSortedRange!Data && P.length <= 2)
    {
        return interquartileRangeAssumeSorted!quantileAlgo(data, probabilities);
    }
}

/// ditto
template rcInterquartileRange(F, string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias rcInterquartileRange = .rcInterquartileRange!(F, QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
}

/// ditto
template rcInterquartileRange(string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias rcInterquartileRange = .rcInterquartileRange!(QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
}

/// Simple example
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;

    assert(x.rcInterquartileRange.approxEqual(2.0));
    assert(x.rcInterquartileRange(0.25).approxEqual(2.0));
    assert(x.rcInterquartileRange(0.25, 0.75).approxEqual(2.0));
}

//no change in x by default
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;
    auto x_copy = x.dup;
    auto result = x.rcInterquartileRange;

    assert(x.all!approxEqual(x_copy));
}

/// Interquartile Range of vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
              2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5].sliced;

    assert(x.rcInterquartileRange.approxEqual(5.25));
}

/// Interquartile Range of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.slice: sliced;

    auto x = [
        [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2],
        [2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5]
    ].fuse;

    assert(x.rcInterquartileRange.approxEqual(5.25));
}

/// Allow modification of input
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [3.0, 1.0, 4.0, 2.0, 0.0].sliced;
    auto x_copy = x.dup;

    auto result = x.rcInterquartileRange!(QuantileAlgo.type7, true);
    assert(!x.all!approxEqual(x_copy));
}

/// Can also set algorithm type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
              2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5].sliced;

    assert(x.rcInterquartileRange!"type1".approxEqual(6.0));
    assert(x.rcInterquartileRange!"type2".approxEqual(5.5));
    assert(x.rcInterquartileRange!"type3".approxEqual(6.0));
    assert(x.rcInterquartileRange!"type4".approxEqual(6.0));
    assert(x.rcInterquartileRange!"type5".approxEqual(5.5));
    assert(x.rcInterquartileRange!"type6".approxEqual(5.75));
    assert(x.rcInterquartileRange!"type7".approxEqual(5.25));
    assert(x.rcInterquartileRange!"type8".approxEqual(5.583333));
    assert(x.rcInterquartileRange!"type9".approxEqual(5.5625));
}

/// Can also set algorithm or output type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto a = [1, 1e34, 1, -1e34, 0].sliced;

    auto x = a * 10_000;

    auto result0 = x.rcInterquartileRange!float;
    assert(result0.approxEqual(10_000));
    static assert(is(typeof(result0) == float));

    auto result1 = x.rcInterquartileRange!(float, "type8");
    assert(result1.approxEqual(6.666667e37));
    static assert(is(typeof(result1) == float));
}

/// Support for array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;

    double[] x = [3.0, 1.0, 4.0, 2.0, 0.0];

    assert(x.rcInterquartileRange.approxEqual(2.0));
}

// withAsSlice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static immutable a = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
                          2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5];

    auto x = RCArray!double(20);
    foreach(i, ref e; x)
        e = a[i];

    assert(x.rcInterquartileRange.approxEqual(5.25));
    assert(x.rcInterquartileRange!double.approxEqual(5.25));
    // The asSlice adapter must forward both result type and algorithm.
    auto selected = x.rcInterquartileRange!(float, QuantileAlgo.type1);
    static assert(is(typeof(selected) == float));
    assert(selected == 6);
}

// Arbitrary test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;

    assert(rcInterquartileRange(3.0, 1.0, 4.0, 2.0, 0.0).approxEqual(2.0));
}

// @nogc test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    static immutable x = [1.0, 9.8, 0.2, 8.5, 5.8, 3.5, 4.5, 8.2, 5.2, 5.2,
                          2.5, 1.8, 2.2, 3.8, 5.2, 9.2, 6.2, 9.2, 9.2, 8.5];

    assert(x.sliced.rcInterquartileRange.approxEqual(5.25));
}

/++
Compute a median using caller-selected scratch allocation.
An allocator variable is passed by reference; a temporary allocator is also accepted.

The median convention, result type, and numerical behavior follow $(LREF median).
Use this function to direct temporary storage to an allocator, for example a
pool shared by repeated calculations. The scalar result owns no storage and
requires no disposal. Scratch is released before return, including on exceptions.
Attributes depend on the allocator's allocation and deallocation operations.

By default inputs are unchanged. Setting allowModify permits rearranging the
observations and avoids scratch allocation. One or two observations also need
no scratch when inputs are preserved. An unused allocator is not invoked.
Arrays and Mir slices are accepted; multidimensional slices are flattened for
selection, as in median. A default ascending Phobos SortedRange is read
directly at its middle positions and requires no allocator calls.

Params:
    F = output type, promoted as for median
    allowModify = permit input rearrangement, default false
+/
template makeMedian(F, bool allowModify = false)
{
    /++
    Params:
        allocator = allocator for temporary storage
        data = observations
    +/
    meanType!F makeMedian(Allocator, Data)(auto ref Allocator allocator, scope auto ref Data data)
    {
        static if (isPhobosSortedRange!Data)
            return medianAssumeSorted!F(data);
        else
            return allocatedMedian!(F, allowModify, QuantileAllocation.custom)(allocator, data);
    }
}

/// ditto
template makeMedian(bool allowModify = false)
{
    /// ditto
    auto makeMedian(Allocator, Data)(auto ref Allocator allocator, scope auto ref Data data)
    {
        static if (isPhobosSortedRange!Data)
            return medianAssumeSorted(data);
        else
        {
            alias F = meanType!(typeof(quantileSlice(data)));
            return .makeMedian!(F, allowModify)(allocator, data);
        }
    }
}

/// Compute a median over ascending observations in a strided slice.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    import std.experimental.allocator.mallocator : Mallocator;
    import std.range : assumeSorted;
    const int[6] data = [1, 0, 3, 0, 7, 0];
    auto ordered = assumeSorted(data[].sliced.stride(2));
    assert(makeMedian(Mallocator.instance, ordered) == 3);
}

// Check allocator use, result types, and wide-integer midpoint arithmetic.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    import std.range : assumeSorted;
    const long[8] data = [long.min, 0, long.min, 0, long.max, 0, long.max, 0];
    auto ordered = assumeSorted(data[].sliced.stride(2));
    QuantileTestAllocator!() allocator;
    assert(median(ordered) == -0.5);
    assert(rcMedian!real(ordered) == -0.5L);
    assert(makeMedian(allocator, ordered) == -0.5);
    assert(allocator.allocations == 0);
    const float[3] odd = [1, 3, 7];
    static assert(is(typeof(median(assumeSorted(odd[]))) == float));
    assert(rcMedian(assumeSorted(odd[])) == 3);
    assert(makeMedian!double(allocator, assumeSorted(odd[0 .. 1])) == 1);
    static assert(!__traits(compiles, median(assumeSorted!"a > b"(odd[]))));
}

// Count only reads performed by the query on the constructed wrapper.
version(mir_stat_test) @safe unittest
{
    import mir.ndslice : sliced, map;
    import std.range : assumeSorted;
    const float[3] odd = [1, 3, 7];
    static size_t reads;
    static float observe(float value) { ++reads; return value; }
    auto counted = assumeSorted(odd[].sliced.map!observe);
    reads = 0;
    assert(median(counted) == 3 && reads == 1);
    auto pair = assumeSorted(odd[0 .. 2].sliced.map!observe);
    reads = 0;
    assert(rcMedian(pair) == 2 && reads == 2);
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
    Returns:
        The expanded-sample median as a scalar.
    +/
    auto makeFrequencyMedian(Allocator, Rows)(auto ref Allocator allocator, scope auto ref Rows rows)
        if (isSortedWeightedObservations!Rows)
    {
        return makeFrequencyQuantile!F(allocator, rows, 0.5);
    }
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
            borrowed with $(LREF assumeWeightedSorted)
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
Compute an interquartile range using caller-selected scratch allocation.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Uses the definitions, result types, and numerical safeguards of
$(LREF interquartileRange). Omitted probabilities select 0.25 and 0.75;
one probability lo selects lo and 1 - lo; two select lo and hi.
The spread calculation preserves small differences at large integral or
floating-point offsets before rounding the result.

For a Phobos SortedRange with the default ascending predicate, both quantiles
are read directly from the input. This requires no scratch or allocator calls.
Indexed reads must be callable from $(D @safe pure nothrow @nogc) code.

For arrays and Mir slices, both selections share a temporary copy by default.
The allocator supplies this copy, which is released before return, including
on exceptions. Set allowModifySlice to permit selection in the input and avoid
the copy. The scalar result requires no disposal.

Params:
    F = output type, inferred as for interquartileRange when omitted
    quantileAlgo = quantile convention, default type7
    allowModifySlice = permit input rearrangement, default false
+/
template makeInterquartileRange(F, QuantileAlgo quantileAlgo = QuantileAlgo.type7,
    bool allowModifySlice = false)
{
    /++
    Params:
        allocator = allocator for temporary storage
        data = observations as an array, Mir slice, or default ascending Phobos SortedRange
        probabilities = optional lo, or lo and hi
    +/
    @fmamath quantileType!(F, quantileAlgo) makeInterquartileRange(Allocator, Data, P...)(
        auto ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
        if (P.length <= 2)
    {
        static if (allowModifySlice || isPhobosSortedRange!Data)
            return interquartileRangeInPlace!(F, quantileAlgo)(data, probabilities);
        else
        {
            scope auto source = quantileSlice(data);
            return allocatedQuantileSpread!(F, quantileAlgo, QuantileAllocation.custom)(
                allocator, source, probabilities);
        }
    }
}

/// ditto
template makeInterquartileRange(QuantileAlgo quantileAlgo = QuantileAlgo.type7,
    bool allowModifySlice = false)
{
    /// ditto
    @fmamath auto makeInterquartileRange(Allocator, Data, P...)(auto ref Allocator allocator,
        scope auto ref Data data, scope auto ref P probabilities)
        if (P.length <= 2)
    {
        static if (isPhobosSortedRange!Data) alias F = typeof(data[0]);
        else alias F = quantileType!(typeof(quantileSlice(data)), quantileAlgo);
        return .makeInterquartileRange!(F, quantileAlgo, allowModifySlice)(allocator, data, probabilities);
    }
}

// Sorted lookup shares spread arithmetic with selection for all nine estimators.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.ndslice : sliced, stride;
    import std.range : assumeSorted;
    import std.traits : EnumMembers;
    const long[8] data = [long.max - 9, 0, long.max - 7, 0, long.max - 2, 0, long.max, 0];
    auto values = data[].sliced.stride(2);
    auto ordered = assumeSorted(values);
    QuantileTestAllocator!() allocator;
    static foreach (algo; EnumMembers!QuantileAlgo)
    static if (isHyndmanFanQuantile!algo)
    {
        assert(interquartileRange!algo(ordered) == rcInterquartileRange!algo(values));
        assert(rcInterquartileRange!algo(ordered, 0.125f) == rcInterquartileRange!algo(values, 0.125f));
        assert(makeInterquartileRange!(double, algo)(allocator, ordered, 1, 0) == -9);
    }
    static assert(is(typeof(makeInterquartileRange!"type1"(allocator, ordered)) == long));
    assert(makeInterquartileRange(allocator, ordered, 0.5, 0.5) == 0);
    assert(allocator.allocations == 0);
    const double[2] ends = [-double.max, double.max];
    assert(interquartileRange(assumeSorted(ends[])) == double.max);
    static assert(!__traits(compiles, interquartileRange(assumeSorted!"a > b"(ends[]))));
}

/// ditto
template makeInterquartileRange(F, string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias makeInterquartileRange = .makeInterquartileRange!(F, QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
}

/// ditto
template makeInterquartileRange(string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias makeInterquartileRange = .makeInterquartileRange!(QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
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
        rows = observations and counts borrowed with $(LREF assumeWeightedSorted)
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
            borrowed with $(LREF assumeWeightedSorted)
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

version(mir_stat_test) @system unittest
{
    import mir.math.common : approxEqual;
    import std.experimental.allocator.mallocator : Mallocator;
    import std.math : abs;
    import std.range : assumeSorted;
    alias A = QuantileAlgo;
    const int[5] values = [30, 2, 500, 7, 0], counts = [1, 2, 0, 1, 2];
    const int[6] expanded = [0, 0, 2, 2, 7, 30];
    static foreach (a; [A.harrellDavis, A.trimmedHarrellDavis])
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

/// A custom allocator controls scratch; all four results are scalars.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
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

/++
Compute raw median absolute deviation using caller-selected scratch allocation.
An allocator variable is passed by reference; a temporary allocator is also accepted.

Uses the convention, result types, and numerical safeguards of
$(LREF medianAbsoluteDeviation). For values [0, 2, 6, 10], the median is 4,
the absolute deviations are [4, 2, 2, 6], and their median is 3.
No normal-distribution scaling factor is applied.

Use this function when an application supplies its own allocator for temporary
storage. All scratch uses allocator and is released before return, including
on exceptions. The scalar result requires no disposal. Attributes depend on
the allocator and input operations. Inputs remain unchanged; there is no
allowModify option, since replacing observations with deviations is different
from rearranging them and can require a different element type.

Integral observations retain exact differences where supported by the ordinary
MAD calculation. The output type does not narrow the center before deviations
are computed. Arrays and Mir slices are accepted, including multidimensional
slices. Small inputs can need no scratch and therefore make no allocator calls.

Params:
    F = output type, promoted as for medianAbsoluteDeviation
+/
template makeMedianAbsoluteDeviation(F)
{
    /++
    Params:
        allocator = allocator for temporary storage
        data = observations
    +/
    @fmamath meanType!F makeMedianAbsoluteDeviation(Allocator, Data)(
        auto ref Allocator allocator, scope auto ref Data data)
    {
        scope auto source = quantileSlice(data);
        return allocatedMAD!(F, QuantileAllocation.custom)(allocator, source.lightScope);
    }
}

/// ditto
@fmamath auto makeMedianAbsoluteDeviation(Allocator, Data)(
    auto ref Allocator allocator, scope auto ref Data data)
{
    alias F = meanType!(typeof(quantileSlice(data)));
    return .makeMedianAbsoluteDeviation!F(allocator, data);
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
    import std.experimental.allocator.mallocator: Mallocator;
    const double[4] values = [0, 2, 6, 10];
    const int[4] weights = [1, 1, 1, 1];
    assert(makeMedianAbsoluteDeviation(Mallocator.instance, values) == 3);
    assert(makeWeightedMedianAbsoluteDeviation(Mallocator.instance, values, weights) == 3);
    const int[2] pair = [0, 10], equal = [1, 1];
    assert(makeWeightedMedianAbsoluteDeviation(Mallocator.instance, pair, equal) == 5);
    assert(makeWeightedMedianAbsoluteDeviation!(QuantileAlgo.type1)(Mallocator.instance, pair, equal) == 0);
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

// At p = 1/2 the Hyndman-Fan ranks select one observation or average two.
// Integral observations therefore share a common fractional deviation (0 or 1/2).
private struct IntegralMADCenter(T)
{
    private enum ulong bias = T.min < 0 ? 1UL << 63 : 0;
    private ulong anchor, half;

    this(G)(QuantileParts!(T, G) center)
    {
        assert(center.fraction == 0 || center.fraction == 0.5);
        const low = cast(ulong)center.low ^ bias;
        const gap = (cast(ulong)center.high ^ bias) - low;
        anchor = low + gap / 2;
        half = gap & 1;
    }

    ulong opCall(T observation) const
    {
        const value = cast(ulong)observation ^ bias;
        return value <= anchor ? anchor - value : value - anchor - half;
    }

    F finish(F, G)(QuantileParts!(ulong, G) deviations) const
    {
        assert(deviations.fraction == 0 || deviations.fraction == 0.5);
        if (!half && !deviations.fraction)
            return cast(F)deviations.low;
        // A half-integral center bounds every stored distance by ulong.max-1.
        // Restore that half before rounding the selected distance or midpoint.
        return midpoint!F(deviations.low + half, deviations.high);
    }
}

// No positive-mass observation lies between adjacent median ranks. Distances
// from the midpoint therefore share half the gap between the selected values.
private struct FloatingMADCenter(Work)
{
    Work low, high;

    this(Work low, Work high)
    {
        import std.math : isFinite;
        this.low = low;
        this.high = high;
        if (low == high || !isFinite(low) || !isFinite(high)) return;

        // FastTwoSum: subtract the larger-magnitude addend from the rounded
        // sum to check whether the smaller addend survived exactly.
        Work larger = high >= -low ? high : low;
        Work smaller = high >= -low ? low : high;
        Work sum = larger + smaller;
        if (!isFinite(sum))
        {
            // An overflowing sum has two normal, same-sign addends.
            larger /= 2;
            smaller /= 2;
            sum = larger + smaller;
            if (sum - larger == smaller) this.low = this.high = sum;
        }
        else
        {
            const middle = sum / 2;
            if (sum - larger == smaller && middle + middle == sum)
                this.low = this.high = middle;
        }
    }

    Work distance(Work x) const
    {
        return x <= low ? low - x : x - high;
    }

    Work halfDistance(Work x) const
    {
        return x <= low ? low / 2 - x / 2 : x / 2 - high / 2;
    }

    Work finish(Work first, Work last, bool halved = false) const
    {
        import std.math : isFinite;
        if (low == high)
        {
            const middle = midpoint!Work(first, last);
            return halved ? middle * 2 : middle;
        }
        // If halving the gap loses a subnormal unit, add the three terms
        // before division. A subnormal result has an exactly representable
        // doubled value, even when one selected distance is normal.
        const gap = high - low;
        if (!halved && gap / 2 + gap / 2 != gap && last <= Work.max / 4)
        {
            Summator!(Work, Summation.precise) total;
            total.put(first);
            total.put(last);
            total.put(gap);
            return total.sum / 2;
        }
        const middle = midpoint!Work(first, last);
        const halfGap = isFinite(gap) ? gap / 2 : high / 2 - low / 2;
        return (halved ? middle * 2 : middle) + halfGap;
    }
}

private meanType!F allocatedWeightedMAD(F, WeightInterpretation interpretation, QuantileAlgo algorithm,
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
    else static if (isIntegral!Element && algorithm != QuantileAlgo.trimmedHarrellDavis)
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
        static if (interpretation == WeightInterpretation.frequency && algorithm == QuantileAlgo.harrellDavis)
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
        else static if (algorithm == QuantileAlgo.trimmedHarrellDavis)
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

/++
Weighted median of the absolute distances from the weighted median.

Use this raw measure of spread when extreme observations should have less
influence than they have on standard deviation. The same
$(LREF QuantileAlgo) is used to find the center and to summarize the
absolute deviations. Each deviation retains its observation's original weight.
The result has the same units as the observations; no normal-distribution
consistency factor or sample-variance correction is applied.

The relative-weight default, $(D type2), uses the same convention as
$(LREF weightedMedian) for both stages: average adjacent observations when their
cumulative boundary matches the half-mass query. With equal weights this follows ordinary
$(LREF medianAbsoluteDeviation); whole-number counts follow the MAD of the
expanded sample. For values [0, 10] with equal weights, the center is 5,
both absolute deviations are 5, and MAD is 5.

Choose $(D type1) when both quantile stages should select an observed
value instead of averaging at a boundary. For the same example it selects
center 0, then deviation 0, giving MAD 0. Use $(LREF rcFrequencyMedianAbsoluteDeviation) with
types 1 through 9 to use expanded-sample quantiles with whole-number counts.
The default, type7, also gives MAD 5. Fractional relative weights are
accepted by the default, so no frequency option is needed just to match the
usual median convention.

Other relative-weight definitions are described in $(LREF QuantileAlgo).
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
    import mir.stat.descriptive.univariate.quantiles: QuantileAlgo;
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

private @fmamath meanType!F allocatedMAD(F, QuantileAllocation allocation,
    Context, S)(ref Context context, scope S slice)
{
    import mir.math.common: fabs;
    import mir.ndslice.topology: map;
    import std.traits: Unqual, isIntegral, CommonType;

    alias G = typeof(return);
    static assert(isFloatingPoint!G, "medianAbsoluteDeviation: output type must be floating point");
    alias Element = Unqual!(typeof(slice).DeepElement);
    static if (isIntegral!Element && Element.sizeof == 8)
    {
        import mir.ndslice.topology: flattened;
        scope auto flat = slice.lightScope.flattened;
        assert(flat.length > 0, "medianAbsoluteDeviation: slice must have length greater than zero");
        if (flat.length == 1) return G(0);
        if (flat.length == 2)
        {
            const a = flat[0], b = flat[1];
            const ulong gap = a < b ? cast(ulong) b - cast(ulong) a :
                cast(ulong) a - cast(ulong) b;
            return cast(G) gap / 2;
        }
        // Bias signed integers into unsigned sort order. Distances remain
        // unchanged, and unsigned storage can hold the full-domain gap.
        enum ulong bias = Element.min < 0 ? 1UL << 63 : 0;
        auto owner = allocateQuantiles!(ulong, allocation)(context, flat.length);
        static if (allocation == QuantileAllocation.custom)
            scope(exit) releaseQuantiles(context, owner);
        foreach (i; 0 .. flat.length) owner[i] = cast(ulong) flat[i] ^ bias;
        scope auto workspace = owner.lightScope;
        const middle = selectQuantile!(QuantileAlgo.type7)(workspace, 0.5);
        const center = IntegralMADCenter!ulong(middle);
        foreach (ref value; workspace)
            value = center(value);
        const deviations = selectQuantile!(QuantileAlgo.type7)(workspace, 0.5);
        return center.finish!G(deviations);
    }
    else static if (isFloatingPoint!Element)
    {
        import mir.ndslice.topology : flattened;
        import std.math : isFinite;
        alias Work = CommonType!(G, Element);
        scope auto flat = slice.lightScope.flattened;
        assert(flat.length > 0, "medianAbsoluteDeviation: slice must have length greater than zero");
        if (flat.length == 1)
        {
            const x = flat[0];
            return cast(G)fabs(x - x);
        }
        if (flat.length == 2)
        {
            const Work x = flat[0], y = flat[1];
            if (isFinite(x) && isFinite(y)) return cast(G)fabs(midpoint!Work(x, -y));
            const middle = midpoint!Work(x, y);
            return midpoint!G(fabs(x - middle), fabs(y - middle));
        }

        auto owner = allocateQuantiles!(Work, allocation)(context, flat.length);
        static if (allocation == QuantileAllocation.custom)
            scope(exit) releaseQuantiles(context, owner);
        scope auto workspace = owner.lightScope;
        foreach (i; 0 .. flat.length) workspace[i] = flat[i];
        partitionMedianRanks(workspace);
        const center = FloatingMADCenter!Work(workspace[(flat.length - 1) / 2], workspace[flat.length / 2]);
        if (!isFinite(center.low) || !isFinite(center.high))
        {
            const middle = midpoint!Work(center.low, center.high);
            foreach (ref x; workspace) x = fabs(x - middle);
            return medianInPlace!G(workspace);
        }
        // Partitioning already places every row on its side of the center.
        foreach (ref x; workspace[0 .. flat.length / 2]) x = fabs(center.low - x);
        foreach (ref x; workspace[flat.length / 2 .. $]) x = fabs(x - center.high);
        partitionMedianRanks(workspace);
        return cast(G)center.finish(workspace[(flat.length - 1) / 2], workspace[flat.length / 2]);
    }
    else
    {
        // Match center's arithmetic without a closure over the allocator.
        import mir.ndslice.topology: vmap;
        import mir.ndslice.internal: LeftOp, ImplicitlyUnqual;
        static if (isIntegral!Element) alias Work = CommonType!(G, double);
        else alias Work = G;
        static if (allocation == QuantileAllocation.custom)
            const center = makeMedian!Work(context, slice);
        else static if (allocation == QuantileAllocation.rc)
            const center = rcMedian!Work(slice);
        else
            const center = median!Work(slice);
        scope auto deviations = slice.vmap(LeftOp!("-", ImplicitlyUnqual!(typeof(center)))(center)).map!fabs;
        static if (allocation == QuantileAllocation.custom)
            return makeMedian!G(context, deviations);
        else static if (allocation == QuantileAllocation.rc)
            return rcMedian!G(deviations);
        else
            return median!G(deviations);
    }
}

/++
Calculates the median absolute deviation about the median of the input.

The input is not modified. Integral observations retain their differences before
conversion to floating point, so a large common offset does not hide a small
spread. Choosing a narrower floating-point output type does not narrow the
center before the deviations are calculated.

By default, if `F` is not floating point type, then the result will have a
`double` type if `F` is implicitly convertible to a floating point type.

Params:
    F = output type

Returns:
    The median absolute deviation of the input
+/
template rcMedianAbsoluteDeviation(F)
{
    /++
    Params:
        slice = slice
    +/
    @fmamath meanType!F rcMedianAbsoluteDeviation(Iterator, size_t N, SliceKind kind)(
            Slice!(Iterator, N, kind) slice)
    {
        QuantileContext context;
        return allocatedMAD!(F, QuantileAllocation.rc)(context, slice.lightScope);
    }
}

/// ditto
@fmamath meanType!(Slice!(Iterator, N, kind))
    rcMedianAbsoluteDeviation(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice)
{
    import core.lifetime: move;

    alias F = typeof(return);
    return rcMedianAbsoluteDeviation!F(slice.move);
}

/// ditto
@fmamath meanType!(T[]) rcMedianAbsoluteDeviation(T)(scope const T[] ar...)
{
    import mir.ndslice.slice: sliced;

    alias G = typeof(return);
    return rcMedianAbsoluteDeviation!G(ar.sliced);
}

/// ditto
@fmamath auto rcMedianAbsoluteDeviation(SliceLike)(SliceLike x)
    if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
{
    import mir.ndslice.slice: toSlice;
    return rcMedianAbsoluteDeviation(x.toSlice);
}

/// medianAbsoluteDeviation of vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
              2.0, 7.5, 5.0, 1.0, 1.5, 0.0].sliced;

    assert(x.rcMedianAbsoluteDeviation.approxEqual(1.25));
}

// dynamic array test
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;

    auto x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
              2.0, 7.5, 5.0, 1.0, 1.5, 0.0];

    assert(x.rcMedianAbsoluteDeviation.approxEqual(1.25));
}

/// Median Absolute Deviation of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;

    auto x = [
        [0.0, 1.0, 1.5, 2.0, 3.5, 4.25],
        [2.0, 7.5, 5.0, 1.0, 1.5, 0.0]
    ].fuse;

    assert(x.rcMedianAbsoluteDeviation.approxEqual(1.25));
}

/// Median Absolute Deviation of dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.common: approxEqual;

    auto x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
              2.0, 7.5, 5.0, 1.0, 1.5, 0.0];

    assert(x.rcMedianAbsoluteDeviation.approxEqual(1.25));
}

// @nogc test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    static immutable x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
                          2.0, 7.5, 5.0, 1.0, 1.5, 0.0];

    assert(x.sliced.rcMedianAbsoluteDeviation.approxEqual(1.25));
}

// withAsSlice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static immutable a = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
                          2.0, 7.5, 5.0, 1.0, 1.5, 0.0];

    auto x = RCArray!double(12);
    foreach(i, ref e; x)
        e = a[i];

    assert(a.rcMedianAbsoluteDeviation.approxEqual(1.25));
}

// Translation must not hide the spread of nearby 64-bit integers.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;

    foreach (base; [long.min, 0L, 1L << 60, long.max - 8])
    {
        long[8] data;
        foreach (i, ref value; data)
            value = base + cast(long) i;
        foreach (n; 1 .. 9)
        {
            // Exact deviations for the consecutive samples of lengths 1..8.
            static immutable expected = [0.0, 0.5, 1, 1, 1, 1.5, 2, 2];
            const exact = expected[n - 1];
            assert(rcMedianAbsoluteDeviation(data[0 .. n].sliced) == exact);
            assert(rcMedianAbsoluteDeviation!float(data[0 .. n].sliced) == exact);
        }
        foreach (i, value; data)
            assert(value == base + cast(long) i); // Selection only rearranges our copy.
    }

    ulong[5] upper = [ulong.max - 4, ulong.max - 3, ulong.max - 2,
                      ulong.max - 1, ulong.max];
    assert(rcMedianAbsoluteDeviation(upper[].sliced) == 1);
    assert(rcMedianAbsoluteDeviation(upper[3 .. 5].sliced) == 0.5);
    assert(rcMedianAbsoluteDeviation(upper[4 .. 5].sliced) == 0);

    long[2] extremes = [long.min, long.max];
    assert(rcMedianAbsoluteDeviation(extremes[].sliced) == 0x1p63);
    assert(rcMedianAbsoluteDeviation!float(extremes[].sliced) == 0x1p63f);
    long[4] wide = [long.min, long.min, long.max, long.max];
    assert(rcMedianAbsoluteDeviation(wide[].sliced) == 0x1p63);
    // Combining the median deviation and its shared half after conversion
    // would round twice and lose one here. The exact MAD is 2^52 + 1.
    ulong[4] rounding = [0, 1UL << 53, (1UL << 53) + 3, (1UL << 54) + 2];
    assert(rcMedianAbsoluteDeviation(rounding[].sliced) == 0x1.0000000000001p52);

    ulong[4] unsignedWide = [0, 0, ulong.max, ulong.max];
    assert(rcMedianAbsoluteDeviation(unsignedWide[].sliced) == 0x1p63);
}

// Two-element deviations must be independent of input order.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;

    long[2] reversed = [long.max, long.min];
    assert(rcMedianAbsoluteDeviation(reversed[].sliced) == 0x1p63);
    assert(reversed[0] == long.max && reversed[1] == long.min);
    ulong[2] adjacent = [ulong.max, ulong.max - 1];
    assert(rcMedianAbsoluteDeviation(adjacent[].sliced) == 0.5);
    long[2] equal = [long.min, long.min];
    assert(rcMedianAbsoluteDeviation(equal[].sliced) == 0);
}

// A narrow result must not round the center before subtraction.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;

    double[5] data = [0x1p60, 0x1p60 + 256, 0x1p60 + 512,
                      0x1p60 + 768, 0x1p60 + 1024];
    auto result = rcMedianAbsoluteDeviation!float(data[].sliced);
    static assert(is(typeof(result) == float));
    assert(result == 256);
    int[5] integers = [int.max - 4, int.max - 3, int.max - 2,
                      int.max - 1, int.max];
    assert(rcMedianAbsoluteDeviation!float(integers[].sliced) == 1);
}

// Integer centering also works through strided, const, and slice-like inputs.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.rc.array: RCArray;

    enum long base = 1L << 60;
    const long[6] data = [base, base + 1, base + 2,
                          base + 3, base + 4, base + 5];
    auto matrix = data[].sliced(2, 3).transposed;
    assert(rcMedianAbsoluteDeviation(matrix) == 1.5);
    assert(rcMedianAbsoluteDeviation(matrix[1]) == 1.5);
    auto owner = RCArray!long(6);
    foreach (i, ref value; owner)
        value = data[i];
    assert(rcMedianAbsoluteDeviation(owner) == 1.5);
}

// A linear reference search locates the first represented rank/n reaching p.
version(mir_stat_test)
@safe pure nothrow @nogc
private void testQuantileRankBoundaries(G)()
{
    import mir.ndslice.slice: sliced;
    import std.math: nextafter;
    import std.traits: CommonType;

    alias W = CommonType!(G, double);
    foreach (n; 2 .. 33)
    {
        double[32] values;
        foreach (i; 0 .. n) values[i] = i;
        foreach (j; 0 .. n + 1)
        {
            const G center = cast(G)j / n;
            foreach (G p; [nextafter(center, cast(G)0), center,
                          nextafter(center, cast(G)1)])
            {
                size_t rank = 1;
                while (rank < n && cast(W)p > cast(W)rank / n) ++rank;
                const double lower = rank - 1;
                const double average = lower +
                    (rank < n && cast(W)p * (1 + 4 * W.epsilon) >= cast(W)rank / n ? 0.5 : 0);
                auto sample = values[0 .. n].sliced;
                assert((quantileImpl!(double, QuantileAlgo.type1)(sample, p)) == lower);
                assert((quantileImpl!(double, QuantileAlgo.type2)(sample, p)) == average);
                auto parts = selectQuantile!(QuantileAlgo.type2)(sample, p);
                assert(parts.low + (parts.high - parts.low) * parts.fraction == average);
            }
        }
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    testQuantileRankBoundaries!float();
    testQuantileRankBoundaries!double();
    testQuantileRankBoundaries!real();
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextDown, nextUp;
    enum algo = QuantileAlgo.type2;
    const int[10] ten = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    assert(quantileAssumeSorted!algo(ten, 0.1 * (1 - 8 * double.epsilon)) == 1);
    assert(quantileAssumeSorted!algo(ten, nextDown(0.1)) == 1.5);
    assert(quantileAssumeSorted!algo(ten, 0.1) == 1.5);
    assert(quantileAssumeSorted!algo(ten, nextUp(0.1)) == 2);

    const int[3] three = [1, 2, 3];
    const int[9] repeated = [1, 1, 1, 2, 2, 2, 3, 3, 3];
    foreach (p; [nextDown(1.0 / 3), 1.0 / 3, nextUp(1.0 / 3)])
    {
        const expected = p > 1.0 / 3 ? 2.0 : 1.5;
        assert(quantileAssumeSorted!algo(three, p) == expected);
        assert(quantileAssumeSorted!algo(repeated, p) == expected);
    }

    static if (size_t.sizeof == 8)
    {
        // The tolerance spans several ranks. Average only with the successor
        // of the observation selected by the probability itself.
        enum size_t n = 1UL << 53;
        const ranks = quantileRanks!algo(n, nextUp(0.5));
        assert(ranks.lower == n / 2 && ranks.upper == n / 2 + 1 && ranks.fraction == 0.5);
        assert(quantileRanks!algo(size_t.max, 1.0).lower == size_t.max - 1);

        // The two middle observations are both ten. Rounding the length
        // to double first would put the last zero at probability one half.
        import mir.ndslice.topology: iota, map;
        enum size_t length = 2 * n + 2;
        auto sample = iota(length).map!(i => i < n ? 0 : 10);
        assert(quantileAssumeSorted!algo(sample, 0.5) == 10);
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    static if (size_t.sizeof == 8)
    {
        import mir.ndslice.topology: iota;
        import std.math: nextDown, nextUp;
        enum n = 1UL << 53;
        enum k = 3UL << 51;
        // iota exposes each selected zero-based index without allocating.
        auto integers = iota(n - 4);
        enum first = QuantileAlgo.type1;
        assert(quantileAssumeSorted!first(integers, nextDown(0.75)) == k - 5);
        assert(quantileAssumeSorted!first(integers, 0.75) == k - 4);
        assert(quantileAssumeSorted!first(integers, nextUp(0.75)) == k - 3);

        auto halfRanks = iota(n - 2);
        enum nearest = QuantileAlgo.type3;
        assert(quantileAssumeSorted!nearest(halfRanks, nextDown(0.75)) == k - 3);
        assert(quantileAssumeSorted!nearest(halfRanks, 0.75) == k - 3);
        assert(quantileAssumeSorted!nearest(halfRanks, nextUp(0.75)) == k - 1);

        // Several adjacent half ranks round to 0.5 at this length in double.
        // Resolve them at the exact half rank, choosing the even sample rank.
        enum midpoint = 1UL << 63;
        assert(quantileRanks!nearest(size_t.max, 0.5).lower == midpoint - 1);
        static if (real.mant_dig == 64)
        {
            assert(quantileRanks!first(size_t.max, 0.5L).lower == midpoint - 1);
            assert(quantileRanks!nearest(size_t.max, 0.5L).lower == midpoint - 1);
        }
    }
}

// Type 3 uses half-rank boundaries, with ties resolved by one-based parity.
version(mir_stat_test)
@safe pure nothrow @nogc
private void testNearestEvenQuantileBoundaries(G)()
{
    import mir.ndslice.slice: sliced;
    import std.math: nextafter;
    import std.traits: CommonType;

    alias W = CommonType!(G, double);
    foreach (n; 2 .. 33)
    {
        long[32] values;
        // Exercise selection on unsorted integral observations as well.
        foreach (i; 0 .. n) values[i] = n - 1 - i;
        foreach (j; 0 .. n + 1)
        {
            const G center = j == 0 ? 0 : j == n ? 1 : (cast(G)j + 0.5) / n;
            foreach (G p; [nextafter(center, cast(G)0), center,
                          nextafter(center, cast(G)1)])
            {
                size_t rank = 1;
                while (rank < n && cast(W)p > (cast(W)rank + 0.5) / n) ++rank;
                long expected = rank - 1;
                if (rank < n && cast(W)p == (cast(W)rank + 0.5) / n && rank % 2)
                    ++expected;
                auto sample = values[0 .. n].sliced;
                assert((quantileImpl!(long, QuantileAlgo.type3)(sample, p)) == expected);
                auto parts = selectQuantile!(QuantileAlgo.type3)(sample, p);
                assert(parts.low == expected && parts.high == expected && parts.fraction == 0);
            }
        }
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    testNearestEvenQuantileBoundaries!float();
    testNearestEvenQuantileBoundaries!double();
    testNearestEvenQuantileBoundaries!real();

    import std.math: nextDown, nextUp;
    const int[10] values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    assert(quantileAssumeSorted!(QuantileAlgo.type3)(values, nextDown(0.25)) == 2);
    assert(quantileAssumeSorted!(QuantileAlgo.type3)(values, 0.25) == 2);
    assert(quantileAssumeSorted!(QuantileAlgo.type3)(values, nextUp(0.25)) == 3);
}

// Type 7 must preserve a positive interpolation fraction near probability zero.
version(mir_stat_test)
@safe pure nothrow @nogc
private void testTinyType7Probabilities(T)()
{
    import mir.ndslice.slice: sliced;

    T[2] values = [0, 1];
    foreach (T p; [T.epsilon / 4, cast(T)1e-20, T.min_normal,
                  T.min_normal * T.epsilon])
    {
        assert(p > 0);
        assert((quantileImpl!(T, QuantileAlgo.type7)(values[].sliced, p)) == p);
        auto parts = selectQuantile!(QuantileAlgo.type7)(values[].sliced, p);
        assert(parts.low == 0 && parts.high == 1 && parts.fraction == p);
        assert(rcInterquartileRange!T(values[].sliced, T(0), p) == p);
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    testTinyType7Probabilities!float();
    testTinyType7Probabilities!double();
    testTinyType7Probabilities!real();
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

/// Allocation families preserve results for strided inputs.
version(mir_stat_test)
@safe pure nothrow unittest
{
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
    real[8] levels;
    foreach (i, ref p; levels)
        p = cast(real) i / 7;
    static foreach (algorithm; [A.type7, A.type8])
    {{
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
