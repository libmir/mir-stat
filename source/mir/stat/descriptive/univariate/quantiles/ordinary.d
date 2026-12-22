/++ Ordinary quantiles, medians, interquartile ranges, and median absolute deviations.

Macros:
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
+/
module mir.stat.descriptive.univariate.quantiles.ordinary;

public import mir.stat.descriptive.univariate.quantiles.common : QuantileAlgo;

import mir.stat.descriptive.univariate.quantiles.common;
import mir.stat.descriptive.univariate.quantiles.harrell_davis;

import mir.internal.utility: isFloatingPoint;
import mir.math.common: fmamath;
import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;
import std.traits: isMutable, isIntegral;
import mir.stat.descriptive.univariate.internal.partition: PartitionPivotStrategy;
import mir.stat.descriptive.univariate.internal.types: meanType;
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
with unequal weights, see $(REF weightedMedian, mir, stat, descriptive, univariate, quantiles, weighted).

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

/++
An owning snapshot for repeated unweighted quantiles, medians, and IQRs.

Construct with $(LREF quantileTable), $(LREF rcQuantileTable), or
$(LREF makeQuantileTable). Construction copies the observations without
sorting them. A query selects the required ranks and remembers intermediate
pivots established along the way. Later queries search only unresolved
intervals; querying an established rank again requires no selection.
Interpolation may require two ranks. Quantiles and IQR support types 1
through 9 (default type 7) and both trimmed Harrell-Davis estimators.
For a trimmed median, query the chosen estimator at 0.5. The median method
continues to use the middle observation or the midpoint of the middle pair.

An interior trimmed query establishes both extrema and orders the ranks
in its trimming window, reusing any earlier partitions. The direct and
corrected midpoint estimators share this work with each other and with
rank queries. Each estimate still evaluates its own beta weights. For
untrimmed Harrell-Davis, use $(LREF quantileAssumeSorted) on sorted data
or $(LREF quantile) to sort a copy.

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
rules. Positive and negative zero compare equal. When both occur, the
sign of a selected zero can depend on prior queries and can differ from
a full sort. An established rank retains its selected zero across queries.
Singleton tables return their observation for every quantile; their
IQR is zero for finite values and NaN for an infinite value.
+/
struct QuantileTable(Iterator, BitmapIterator, bool customAllocated = false)
{
    private import std.traits: isNumeric, Unqual;
    private Slice!Iterator observations;
    private Slice!BitmapIterator established;
    private alias Element = Unqual!(typeof(observations).DeepElement);

    private enum supports(QuantileAlgo algorithm) =
        isHyndmanFanQuantile!algorithm || isTrimmedHarrellDavis!algorithm;

    private this(Slice!Iterator values, Slice!BitmapIterator bitmap)
    {
        import core.lifetime: move;
        observations = values.move;
        established = bitmap.move;
    }

    /// Number of retained observations.
    @property size_t length() const @safe pure nothrow @nogc { return observations.length; }

    /++ Query a nonempty table, retaining established ranks for subsequent queries.
    Params:
        F = optional result type, floating-point except for types 1 and 3
        algorithm = type 1 through 9 (default type 7) or either trimmed Harrell-Davis estimator
        probability = scalar floating-point probability in [0, 1]
    Returns:
        The estimate at probability, defaulting to the observation type for types 1 and 3
        and the mean type otherwise. Zero and one select the extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability)
        if (supports!algorithm && isNumeric!F && isFloatingPoint!P &&
            (isFloatingPoint!F || algorithm == QuantileAlgo.type1 || algorithm == QuantileAlgo.type3))
    {
        assert(length > 0, "QuantileTable: table must not be empty");
        assert(probability >= 0 && probability <= 1, "QuantileTable: probability must be in [0, 1]");
        if (length == 1) return cast(F) observations[0];
        static if (isTrimmedHarrellDavis!algorithm)
        {
            scope auto values = observations.lightScope;
            scope auto marks = established.lightScope.field;
            if (probability == 0 || probability == 1)
            {
                const rank = probability == 0 ? 0 : length - 1;
                partitionQuantileRank!true(values, marks, rank, length);
                return cast(F) values[rank];
            }
            scope auto rows = OrdinaryHarrellDavisRows!(typeof(values), true)(values, marks);
            return weightedHarrellDavisAt!(F, true, false, usesHDMidpoint!algorithm)(
                rows, probability, length, length);
        }
        else
            return selectQuantileImpl!(algorithm, F, true)(
                observations.lightScope, probability, established.lightScope.field);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = QuantileAlgo.type7, P)(P probability)
        if (supports!algorithm && isFloatingPoint!P)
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

    /++ Query the interquartile range of a nonempty table.
    Params:
        F = numeric type used to infer the result type, defaulting to the observation type
        algorithm = type 1 through 9 (default type 7) or either trimmed Harrell-Davis estimator
    Returns:
        The third quartile minus the first, using F for types 1 and 3 and its mean type
        otherwise. A singleton returns the observation minus itself.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = QuantileAlgo.type7)()
        if (supports!algorithm && isNumeric!F)
    {
        alias Result = quantileType!(F, algorithm);
        assert(length > 0, "QuantileTable: table must not be empty");
        if (length == 1) return cast(Result)(observations[0] - observations[0]);
        static if (isTrimmedHarrellDavis!algorithm)
        {
            scope auto values = observations.lightScope;
            scope auto rows = OrdinaryHarrellDavisRows!(typeof(values), true)(values, established.lightScope.field);
            return harrellDavisSpread!(Result, algorithm, false)(rows, 0.25, 0.75);
        }
        else
            return cast(Result) preparedQuantileSpread!(Result, algorithm, true)(
                observations.lightScope, 0.25, 0.75, established.lightScope.field);
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = QuantileAlgo.type7)()
        if (supports!algorithm)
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

/// Share partitions between ordinary ranks and trimmed Harrell-Davis windows.
@safe pure nothrow unittest
{
    alias A = QuantileAlgo;
    const int[5] values = [8, 0, 6, 2, 4];
    auto table = quantileTable(values);
    assert(table.median == 4);
    assert(table.quantile!(A.trimmedHarrellDavis)(0.75) ==
        quantile!(A.trimmedHarrellDavis)(values, 0.75));
    assert(table.interquartileRange!(A.trimmedHarrellDavisMidpoint) ==
        interquartileRange!(A.trimmedHarrellDavisMidpoint)(values));
    assert(table.quantile(0.25) == 2);
}

/++ Copy observations for repeated queries. Construction leaves the input
unchanged. Queries partition the copy on demand. Serialize queries through
all copies of the table because they share mutable storage.

Params:
    data = nonempty numeric observations without NaNs, flattened in iteration order
Returns:
    A GC-managed $(LREF QuantileTable) supporting types 1 through 9 (default
    type 7) and both trimmed Harrell-Davis estimators.
+/
auto quantileTable(Data)(scope auto ref Data data)
{
    QuantileContext context;
    return allocatedQuantileTable!(QuantileAllocation.gc)(context, data);
}

/++ Like $(LREF quantileTable), with reference-counted storage.
Serialize queries through all copies. The last owner releases the storage.

Params:
    data = nonempty numeric observations without NaNs, copied in iteration order
Returns:
    A reference-counted $(LREF QuantileTable) supporting types 1 through 9
    (default type 7) and both trimmed Harrell-Davis estimators.
+/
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

/++ Like $(LREF quantileTable), using a custom allocator. Serialize queries
through all copies. Call `table.dispose(allocator)` once after the last use
of any copy.

Params:
    allocator = allocator for the observations and bitmap. Its backing state
        must remain valid through disposal.
    data = nonempty numeric observations without NaNs, copied in iteration order
Returns:
    A custom-allocated $(LREF QuantileTable) supporting types 1 through 9
    (default type 7) and both trimmed Harrell-Davis estimators.
+/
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

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math: nextDown, nextUp;
    alias A = QuantileAlgo;
    enum direct = A.trimmedHarrellDavis;
    enum midpoint = A.trimmedHarrellDavisMidpoint;
    // The middle window crosses a bitmap word and contains a cached rank.
    // Ties and overlapping windows exercise reuse through a second owner.
    double[1024] values, ordered;
    foreach (i, ref x; ordered) x = i / 3;
    foreach (i, ref x; values) x = ordered[(i * 379 + 17) % values.length];
    auto table = rcQuantileTable(values);
    auto copy = table;
    static assert(!__traits(compiles, table.quantile!(A.harrellDavis)(0.5)));
    static assert(!__traits(compiles, table.interquartileRange!(A.harrellDavisMidpoint)()));
    static assert(!__traits(compiles, table.quantile!(int, direct)(0.5)));
    assert(table.quantile!(A.type1)(0.5) == ordered[511]);
    // Only the central window needs to be ordered. Check the observations
    // too, since a full sort could leave the bitmap partially marked.
    const center = copy.quantile!direct(0.5);
    assert(center is quantileAssumeSorted!direct(ordered, 0.5));
    foreach (i; 496 .. 528)
        assert(table.established[i / 64] & (1UL << (i % 64)));
    bool unordered;
    foreach (i; 1 .. values.length)
        if (table.observations[i] < table.observations[i - 1])
            unordered = true;
    assert(unordered);
    ulong[quantileScratchLength(values.length)] cached;
    bool unresolved;
    foreach (i; 0 .. cached.length)
    {
        cached[i] = table.established[i];
        if (cached[i] != ulong.max) unresolved = true;
    }
    assert(unresolved);
    assert(table.quantile!direct(0.5) is center);
    foreach (i; 0 .. cached.length) assert(table.established[i] == cached[i]);
    assert(copy.quantile!midpoint(0.5) is quantileAssumeSorted!midpoint(ordered, 0.5));
    foreach (i; 0 .. cached.length) assert(table.established[i] == cached[i]);

    foreach (p; [0.5, nextDown(0.5), nextUp(0.5), 0.51, 0.125, 0.99, 0., 1., 0.5])
    {
        assert(copy.quantile!(real, direct)(p) is quantileAssumeSorted!(real, direct)(ordered, p));
        assert(table.quantile!midpoint(p) is quantileAssumeSorted!midpoint(ordered, p));
        assert(copy.quantile(p) == quantileAssumeSorted(ordered, p));
        foreach (i; 0 .. values.length)
        {
            if (table.established[i / 64] & (1UL << (i % 64)))
                assert(table.observations[i] == ordered[i]);
            assert(values[i] == ordered[(i * 379 + 17) % values.length]);
        }
    }
    assert(table.interquartileRange!midpoint is interquartileRangeAssumeSorted!midpoint(ordered));
    assert(copy.median == medianAssumeSorted(ordered));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    alias A = QuantileAlgo;
    const ulong[4] values = [ulong.max, ulong.max - 2, ulong.max - 3, ulong.max - 1];
    const ulong[4] ordered = [ulong.max - 3, ulong.max - 2, ulong.max - 1, ulong.max];
    auto table = rcQuantileTable(values);
    static foreach (a; [A.trimmedHarrellDavis, A.trimmedHarrellDavisMidpoint])
    {{
        const spread = table.interquartileRange!a;
        assert(spread > 0 && spread == interquartileRangeAssumeSorted!a(ordered));
    }}
    // Unordered endpoints can agree even when the sample is not constant.
    const double[4] tails = [0, double.infinity, -double.infinity, 0];
    auto extremes = rcQuantileTable(tails);
    assert(extremes.quantile!(A.trimmedHarrellDavis)(0.5) == 0);
    assert(extremes.quantile!(A.trimmedHarrellDavis)(0.01) == -double.infinity);
    assert(extremes.quantile!(A.trimmedHarrellDavis)(0.99) == double.infinity);
    // Keep a previously selected zero in place even across a full window.
    const double[4] zeros = [-0.0, 1, -1, 0.0];
    auto tied = rcQuantileTable(zeros);
    const selected = tied.quantile!(A.type1)(0.5);
    assert(tied.quantile!(A.trimmedHarrellDavis)(0.5) == 0);
    assert(tied.quantile!(A.type1)(0.5) is selected);
    // A constant sample returns the established minimum, whichever sign
    // the preceding rank selection left there.
    const double[3] mixed = [0.0, 0.0, -0.0];
    auto constant = rcQuantileTable(mixed);
    const middle = constant.quantile!(A.type1)(0.5);
    const center = constant.quantile!(A.trimmedHarrellDavis)(0.5);
    assert(center == 0 && center is constant.quantile!(A.type1)(0.0));
    assert(constant.quantile!(A.trimmedHarrellDavisMidpoint)(0.5) is center);
    assert(constant.quantile!(A.type1)(0.5) is middle);
    const float[1] singleton = [-0.0f];
    auto one = rcQuantileTable(singleton);
    assert(one.quantile!(A.trimmedHarrellDavis)(0.5) is -0.0f);
    assert(one.interquartileRange!(A.trimmedHarrellDavis) == 0);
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
    assert(second.quantile!(QuantileAlgo.trimmedHarrellDavis)(0.0) == 0);
    assert(second.interquartileRange!(QuantileAlgo.trimmedHarrellDavisMidpoint) > 0);
    assert(allocator.allocations == 2 && allocator.releases == 0);
    second.dispose(allocator);
    assert(allocator.releases == 2);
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

// Return the interior index, or levels.length for ordinary selection.
private size_t mixedQuantileInterior(Element, P)(size_t observationCount, scope P levels)
{
    if (__ctfe || observationCount < 64 || levels.length != 3)
        return levels.length;
    if (levels[0] != 0 && levels[0] != 1)
    {
        // Keep interior-first integer batches on the usual selection path,
        // which can reuse cached ranks for both endpoints.
        static if (isFloatingPoint!Element)
            if (levels[0] > 0 && levels[0] < 1 &&
                ((levels[1] == 0 && levels[2] == 1) || (levels[1] == 1 && levels[2] == 0)))
                return 0;
        return levels.length;
    }
    const other = 1 - levels[0];
    const interior = levels[1] == other ? 2 : 1;
    const p = levels[interior];
    return levels[3 - interior] == other && p > 0 && p < 1 ? interior : levels.length;
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    const double[3][2] mixed = [[0.25, 0, 1], [0.25, 1, 0]];
    foreach (ref levels; mixed)
    {
        assert(mixedQuantileInterior!double(63, levels[]) == levels.length);
        assert(mixedQuantileInterior!double(64, levels[]) == 0);
        assert(mixedQuantileInterior!float(64, levels[]) == 0);
        assert(mixedQuantileInterior!int(256, levels[]) == levels.length);
    }
    const double[3][3] other = [[0.25, 0, 0], [0.25, 1, 1], [0.25, 0, 0.75]];
    foreach (ref levels; other)
        assert(mixedQuantileInterior!double(64, levels[]) == levels.length);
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
            const interior = mixedQuantileInterior!Element(flat.length, probability);
            if (interior < probability.length)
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
Quantile algorithms and inferred result types follow $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common).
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
Quantile algorithms and inferred result types follow $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common).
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
Quantile algorithms and inferred result types follow $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common).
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

/++ Select the estimator by its $(REF QuantileAlgo, mir, stat, descriptive, univariate, quantiles, common) member name.
Params:
    F = optional result element type
    algorithm = estimator name, for example `"type7"`
    allowModifySlice = whether selection may modify writable input; defaults to false
Returns:
    The same scalar or batch as the corresponding enum overload of $(LREF quantile).
+/
template quantile(F, string algorithm, bool allowModifySlice = false)
{
    mixin("alias quantile = .quantile!(F, QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
}

/// ditto
template quantile(string algorithm, bool allowModifySlice = false)
{
    mixin("alias quantile = .quantile!(QuantileAlgo." ~ algorithm ~ ", allowModifySlice);");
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

private F sortedQuantileAt(F, QuantileAlgo algorithm, V, P)(scope V values, P probability)
{
    static if (isHarrellDavis!algorithm)
    {
        assert(values.length > 0, "Harrell-Davis requires at least one observation");
        assert(probability >= 0 && probability <= 1, "probability must be in [0, 1]");
        if (probability == 0 || values.length == 1) return cast(F) values[0];
        if (probability == 1) return cast(F) values[values.length - 1];
        auto rows = OrdinaryHarrellDavisRows!V(values);
        return weightedHarrellDavisAt!(F, isTrimmedHarrellDavis!algorithm, false, usesHDMidpoint!algorithm)(
            rows, probability, values.length, values.length);
    }
    else
        return quantileRanks!algorithm(values.length, probability).evaluate!(F, algorithm)(values);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    alias A = QuantileAlgo;
    real[1021] values;
    // Beta(511,511) upper probabilities at the rows straddling the
    // switch from midpoint integration to the direct upper tail.
    const real[3] expected = [5.56772739676741601e-5L,
        4.28762792565742098e-5L, 3.28894562991157082e-5L];
    foreach (j, target; expected)
    {
        values[0 .. 572 + j] = 0;
        values[572 + j .. $] = 1;
        const q = quantileAssumeSorted!(real, A.harrellDavisMidpoint)(values, 0.5L);
        assert(fabs(q / target - 1) < 2e-11L);
    }
    // Only part of row 526 survives the upper edge of the median window.
    values[0 .. 526] = 0;
    values[526 .. $] = 1;
    const clipped = quantileAssumeSorted!(real, A.trimmedHarrellDavisMidpoint)(values, 0.5L);
    assert(fabs(clipped / 0.0107312668941386685674L - 1) < 2e-12L);
    values[] = 0;
    values[$ - 1] = 1e300L;
    const tail = quantileAssumeSorted!(real, A.harrellDavisMidpoint)(values, 0.9L);
    assert(fabs(tail / 8.93407951446650036e134L - 1) < 2e-11L);
    assert(quantileAssumeSorted!(real, A.trimmedHarrellDavisMidpoint)(values, 0.9L) == 0);
    foreach (i, ref v; values) v = i;
    const spread = interquartileRangeAssumeSorted!(real, A.trimmedHarrellDavisMidpoint)(values);
    assert(fabs(spread - interquartileRangeAssumeSorted!(real, A.trimmedHarrellDavis)(values)) < 1e-8L);
    // Small queries use the direct evaluator, including its rounding.
    assert(quantileAssumeSorted!"harrellDavisMidpoint"(values[0 .. 9], 0.3) is
        quantileAssumeSorted!(A.harrellDavis)(values[0 .. 9], 0.3));
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.math : fabs;
    alias A = QuantileAlgo;
    // The first midpoint interval starts at 104/1023. Check the direct
    // lower tail on either side of the switch and its reflected upper tail.
    // Reference: binomial probabilities P(X >= 128) for n = 1023, p = k/n.
    const real[3] expected = [0.006617703196051815L, 0.008887133060336762L, 0.011792480599850804L];
    real[1023] values;
    foreach (j, target; expected)
    {
        const k = 103 + j;
        values[0 .. k] = -1;
        values[k .. $] = 0;
        const lower = quantileAssumeSorted!(real, A.harrellDavisMidpoint)(values, 0.125L);
        values[0 .. $ - k] = 0;
        values[$ - k .. $] = 1;
        const upper = quantileAssumeSorted!(real, A.harrellDavisMidpoint)(values, 0.875L);
        assert(fabs(lower / target + 1) < 2e-11L);
        assert(fabs(upper / target - 1) < 2e-11L);
    }
}

version(mir_stat_test) @safe unittest
{
    import std.math : fabs;
    // A sorted unit step isolates the cumulative weight above the split.
    // Reference: the upper Beta(50000.5, 50000.5) tail at 49998/100000.
    auto values = new ubyte[100_000];
    values[49_998 .. $] = 1;
    const q = quantileAssumeSorted!(QuantileAlgo.harrellDavisMidpoint)(values, 0.5);
    assert(fabs(q - 0.5050461430968946) < 1e-12);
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
        const double[3][6] batches = [
            [0.0, 0.25, 1], [1.0, 0.25, 0], [0.0, 1, 0.25],
            [1.0, 0, 0.25], [0.25, 0, 1], [0.25, 1, 0]];
        const original = values;
        foreach (ref levels; batches)
        {
            QuantileTestAllocator!() allocator;
            auto result = makeQuantile(allocator, values[], levels[]);
            foreach (i, p; levels) assert(result[i] == (p == 0 ? -32 : p == 1 ? 32 : -16));
            assert(allocator.allocations == 2 && allocator.releases == 1);
            allocator.dispose(result.field);
            assert(allocator.allocations == allocator.releases);
            assert(values == original);
        }
        const double[3][3] zeroBatches = [[1, 0.5, 0], [0.5, 0, 1], [0.5, 1, 0]];
        // Exercise negative zero both inside the sample and at the extrema.
        foreach (extent; 0 .. 2)
        {
            values[] = 0;
            values[2] = -T(0);
            if (extent)
            {
                values[0] = -1;
                values[1] = 1;
            }
            T[65] copy;
            T low, high;
            assert(!copyQuantileExtrema!true(values[], copy[], low, high));
            foreach (i; 0 .. values.length) assert(copy[i] is values[i]);
            foreach (ref levels; zeroBatches)
            {
                auto reference = values;
                T[3] expected;
                quantileInto(reference[], levels[], expected[]);
                auto result = rcquantile(values[], levels[]);
                foreach (i; 0 .. 3) assert(result[i] is expected[i]);
            }
        }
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

For ordinary Hyndman-Fan estimators other than $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type3, $(D QuantileAlgo.type3)),
by default, if `F` is not floating point type or complex type, then the result
will have a `double` type if `F` is implicitly convertible to a floating point
type or a type for which `isComplex!F` is true.

For $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type3, $(D QuantileAlgo.type3)), the return type is the
$(MATHREF sum, elementType) of the input.

Params:
    F = controls type of output
    quantileAlgo = algorithm for calculating quantile (default: $(LINK2 mir_stat_descriptive_univariate_quantiles_common.html#.QuantileAlgo.type7, $(D QuantileAlgo.type7)))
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
