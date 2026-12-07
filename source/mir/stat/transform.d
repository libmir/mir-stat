/++
This module contains algorithms for transforming data that are useful in
statistical applications.

$(SCRIPT inhibitQuickIndex = 1;)
$(DIVC quickindex,
$(BOOKTABLE ,
$(TR $(TH Function Name) $(TH Description)
)
    $(TR $(TD $(LREF center))
        $(TD Subtracts the mean (or using some other function) from each element
        of a slice.
    ))
    $(TR $(TD $(LREF robustScale))
        $(TD Subtracts the median and divides by the difference between a lower
        and upper quantile from each element of a slice.
    ))
    $(TR $(TD $(LREF scale))
        $(TD Subtracts the mean (or using some other function) and divides by
        the standard deviation (or using some other function) from each element
        of a slice.
    ))
    $(TR $(TD $(LREF sweep))
        $(TD Applies a function and an operation to each element of a slice.
    ))
    $(TR $(TD $(LREF zscore))
        $(TD Subtracts the mean and divides by the standard deviation from each
        element of a slice.
    ))
))

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

The $(LREF center) function is borrowed from $(HTTP mir-algorithm.$(MIR_SITE)/mir_math_stat.html, mir.math.stat).

Authors: John Michael Hall, Ilya Yaroshenko

Copyright: 2022-3 Mir Stat Authors.

Macros:
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
SUB2REF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, descriptive, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))

+/

module mir.stat.transform;

import mir.math.common: fmamath;
import mir.stat.internal.standardize: FloatingScale;
import mir.math.sum: Summation;
import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;
import mir.stat.descriptive.univariate: mean, QuantileAlgo, standardDeviation, VarianceAlgo;

/++
Centers `slice`, which must be a finite iterable.

By default, `slice` is centered by the mean. A custom function may also be
provided using `centralTendency`.

Returns:
    The elements in the slice with the average subtracted from them.

See_also:
    $(SUB2REF univariate, mean)
+/
template center(alias centralTendency = mean!(Summation.appropriate))
{
    import mir.ndslice.slice: isConvertibleToSlice, isSlice, Slice, SliceKind;
    /++
    Params:
        slice = slice
    +/
    auto center(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;
        import mir.ndslice.internal: LeftOp, ImplicitlyUnqual;
        import mir.ndslice.topology: vmap;

        auto m = centralTendency(slice.lightScope);
        alias T = typeof(m);
        return slice.move.vmap(LeftOp!("-", ImplicitlyUnqual!T)(m));
    }
    
    /// ditto
    auto center(T)(T x)
        if (isConvertibleToSlice!T && !isSlice!T)
    {
        import mir.ndslice.slice: toSlice;
        return center(x.toSlice);
    }
}

/// Center vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: gmean, hmean, median;

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;
    assert(x.center.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    
    // Can center using different functions
    assert(x.center!hmean.all!approxEqual([-1.44898, -0.44898, 0.55102, 1.55102, 2.55102, 3.55102]));
    assert(x.center!gmean.all!approxEqual([-1.99379516, -0.99379516, 0.00620483, 1.00620483, 2.00620483, 3.00620483]));
    assert(x.center!median.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));

    // center operates lazily, if original slice is changed, then 
    auto y = x.center;
    assert(y.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    x[0]++;
    assert(y.all!approxEqual([-1.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
}

/// Example of lazy behavior of center
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.allocation: slice;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;
    auto y = x.center;
    auto z = x.center.slice;
    assert(y.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    x[0]++;
    // y changes, while z does not
    assert(y.all!approxEqual([-1.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(z.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));   
}

/// Center dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    auto x = [1.0, 2, 3, 4, 5, 6];
    assert(x.center.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
}

/// Center matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice: fuse;
    
    auto x = [
        [0.0, 1, 2], 
        [3.0, 4, 5]
    ].fuse;
    
    auto y = [
        [-2.5, -1.5, -0.5], 
        [ 0.5,  1.5,  2.5]
    ].fuse;
    
    assert(x.center.all!approxEqual(y));
}

/// Column center matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all, equal;
    import mir.math.common: approxEqual;
    import mir.ndslice: fuse;
    import mir.ndslice.topology: alongDim, byDim, map;

    auto x = [
        [20.0, 100.0, 2000.0],
        [10.0,   5.0,    2.0]
    ].fuse;

    auto result = [
        [ 5.0,  47.5,  999],
        [-5.0, -47.5, -999]
    ].fuse;

    // Use byDim with map to compute average of row/column.
    auto xCenterByDim = x.byDim!1.map!center;
    auto resultByDim = result.byDim!1;
    assert(xCenterByDim.equal!(equal!approxEqual)(resultByDim));

    auto xCenterAlongDim = x.alongDim!0.map!center;
    auto resultAlongDim = result.alongDim!0;
    assert(xCenterAlongDim.equal!(equal!approxEqual)(resultAlongDim));
}

/// Can also pass arguments to average function used by center
version(mir_stat_test)
pure @safe nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: mean;

    //Set sum algorithm or output type
    auto a = [1, 1e100, 1, -1e100];

    auto x = a.sliced * 10_000;

    //Due to Floating Point precision, subtracting the mean from the second
    //and fourth numbers in `x` does not change the value of the result
    auto result = [5000, 1e104, 5000, -1e104].sliced;

    assert(x.center!(mean!"kbn") == result);
    assert(x.center!(mean!"kb2") == result);
    assert(x.center!(mean!"precise") == result);
}

/++
Passing a centered input to `variance` or `standardDeviation` with the
`assumeZeroMean` algorithm is equivalent to calculating `variance` or
`standardDeviation` on the original input.
+/
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: standardDeviation, variance;

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;
    assert(x.center.variance!"assumeZeroMean".approxEqual(x.variance));
    assert(x.center.standardDeviation!"assumeZeroMean".approxEqual(x.standardDeviation));
}

// dynamic array test
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    double[] x = [1.0, 2, 3, 4, 5, 6];

    assert(x.center.all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
}

// withAsSlice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static immutable a = [1.0, 2, 3, 4, 5, 6];
    static immutable result = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5];

    auto x = RCArray!double(6);
    foreach(i, ref e; x)
        e = a[i];

    assert(x.center.all!approxEqual(result));
}

/++
For each `e` of the input, applies `e op m` where `m` is the result of `fun` and
`op` is an operation, such as `"+"`, `"-"`, `"*"`, or `"/"`. For instance, if
`op = "-"`, then this function computes `e - m` for each `e` of the input and
where `m` is the result of applying `fun` to the input.
Overloads are provided to directly provide `m` to the function, rather than
calculate it using `fun`.

Params:
    fun = function used to sweep
    op = operation
Returns:
    The input 
See_also:
    $(LREF center),
    $(LREF scale)
+/
template sweep(alias fun, string op)
{
    /++
    Params:
        slice = slice
    +/
    @fmamath auto sweep(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;

        auto m = fun(slice.lightScope);
        return .sweep!op(slice.move, m);
    }

    /// ditto
    @fmamath auto sweep(SliceLike)(SliceLike x)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return sweep(x.toSlice);
    }
}

/++
Params:
    op = operation
+/
template sweep(string op)
{
    /++
    Params:
        slice = slice
        m = value to pass to vmap
    +/
    @fmamath auto sweep(Iterator, size_t N, SliceKind kind, T)(
               Slice!(Iterator, N, kind) slice, T m)
    {
        import core.lifetime: move;
        import mir.ndslice.internal: LeftOp, ImplicitlyUnqual;
        import mir.ndslice.topology: vmap;

        return slice.move.vmap(LeftOp!(op, ImplicitlyUnqual!T)(m));
    }

    /// ditto
    @fmamath auto sweep(SliceLike, T)(SliceLike x, T m)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return sweep(x.toSlice, m);
    }
}

/// Sweep vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    static double f(T)(T x) {
        return 3.5;
    }

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;
    assert(x.sweep!(f, "-").all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(x.sweep!"-"(3.5).all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(x.sweep!(f, "+").all!approxEqual([4.5, 5.5, 6.5, 7.5, 8.5, 9.5]));
}

/// Sweep dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    static double f(T)(T x) {
        return 3.5;
    }

    auto x = [1.0, 2, 3, 4, 5, 6];
    assert(x.sweep!(f, "-").all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(x.sweep!"-"(3.5).all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(x.sweep!(f, "+").all!approxEqual([4.5, 5.5, 6.5, 7.5, 8.5, 9.5]));
}

/// Sweep matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;

    static double f(T)(T x) {
        return 3.5;
    }

    auto x = [
        [1.0, 2, 3],
        [4.0, 5, 6]
    ].fuse;

    auto y0 = [
        [-2.5, -1.5, -0.5],
        [ 0.5,  1.5,  2.5]
    ];

    auto y1 = [
        [4.5, 5.5, 6.5],
        [7.5, 8.5, 9.5]
    ];

    assert(x.sweep!(f, "-").all!approxEqual(y0));
    assert(x.sweep!"-"(3.5).all!approxEqual(y0));
    assert(x.sweep!(f, "+").all!approxEqual(y1));
}

/// Column sweep matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all, equal;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: alongDim, byDim, map;

    static double f(T)(T x) {
        return 0.5 * (x[0] +x[1]);
    }

    auto x = [
        [20.0, 100.0, 2000.0],
        [10.0,   5.0,    2.0]
    ].fuse;

    auto result = [
        [ 5.0,  47.5,  999],
        [-5.0, -47.5, -999]
    ].fuse;

    // Use byDim with map to sweep mean of row/column.
    auto xSweepByDim = x.byDim!1.map!(sweep!(f, "-"));
    auto resultByDim = result.byDim!1;
    assert(xSweepByDim.equal!(equal!approxEqual)(resultByDim));

    auto xSweepAlongDim = x.alongDim!0.map!(sweep!(f, "-"));
    auto resultAlongDim = result.alongDim!0;
    assert(xSweepAlongDim.equal!(equal!approxEqual)(resultAlongDim));
}

/// Can also pass arguments to sweep function
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    static double f(T)(T x, double a) {
        return a;
    }

    static double g(double a, T)(T x) {
        return a;
    }

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;
    assert(x.sweep!(a => f(a, 3.5), "-").all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(x.sweep!(a => f(a, 3.5), "+").all!approxEqual([4.5, 5.5, 6.5, 7.5, 8.5, 9.5]));
    assert(x.sweep!(a => g!3.5(a), "-").all!approxEqual([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]));
    assert(x.sweep!(a => g!3.5(a), "+").all!approxEqual([4.5, 5.5, 6.5, 7.5, 8.5, 9.5]));
}

/// Sweep withAsSlice
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static double f(T)(T x) {
        return 3.5;
    }

    auto x = RCArray!double(6);
    foreach(i, ref e; x)
        e = i + 1;

    static immutable result1 = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5];
    assert(x.sweep!(f, "-").all!approxEqual(result1));
    assert(x.sweep!"-"(3.5).all!approxEqual(result1));
    static immutable result2 = [4.5, 5.5, 6.5, 7.5, 8.5, 9.5];
    assert(x.sweep!(f, "+").all!approxEqual(result2));
}

/++
Scales the input.

By default, the input is first centered using the mean of the input. A custom
function may also be provided using `centralTendency`. The centered input is
then divided by the sample standard deviation of the input. A custom function
may also be provided using `dispersion`.

Overloads are also provided to scale with variables `m` and `d`, which
correspond to the results of `centralTendency` and `dispersion`. This function
is equivalent to `center` when passing `d = 1`.

Params:
    centralTendency = function used to center input, default is `mean`
    dispersion = function used as divisor, default is `standardDeviation`
Returns:
    The scaled result
See_also:
    $(LREF center),
    $(SUB2REF univariate, VarianceAlgo),
    $(MATHREF sum, Summation),
    $(SUB2REF univariate, mean),
    $(SUB2REF univariate, standardDeviation),
    $(SUB2REF univariate, median),
    $(SUB2REF univariate, gmean),
    $(SUB2REF univariate, hmean),
    $(SUB2REF univariate, variance),
    $(SUB2REF univariate, dispersion)
+/
template scale(alias centralTendency = mean!(Summation.appropriate),
               alias dispersion = standardDeviation!(VarianceAlgo.hybrid, Summation.appropriate))
{
    /++
    Params:
        slice = slice
    +/
    @fmamath auto scale(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice)
    {
        import core.lifetime: move;

        auto m = centralTendency(slice.lightScope);
        auto d = dispersion(slice.lightScope);
        return .scale!(Iterator, N, kind, typeof(m))(slice.move, m, d);
    }
    
    /// ditto
    @fmamath auto scale(SliceLike)(SliceLike x)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return scale(x.toSlice);
    }
}

/++
When both the observations and `m` are integral and `d` is floating point,
subtract the integer values before converting the distance to the result type.
This preserves small differences near large integer values and avoids wrapping
subtraction. Mixed signed and unsigned values are compared by their numerical
values. Distances exceeding `ulong.max` are formed from floating-point magnitudes
and may incur additional rounding.

For floating-point subtraction, a very large finite center can make the
subtraction overflow even when division would bring the result back into range.
In that case, this function prepares a lazy view that halves the observation,
center, and divisor before evaluating the ratio. Ordinary inputs use a multiplier
of one. The decision is made once when the view is created, and the divisor is
only halved when doing so keeps it normal (or infinite).

Params:
    slice = slice
    m = value to subtract from slice
    d = value to divide slice by
+/
@fmamath auto scale(Iterator, size_t N, SliceKind kind, T, U)(
           Slice!(Iterator, N, kind) slice, T m, U d)
{
    import core.lifetime: move;
    import mir.ndslice.internal: LeftOp, ImplicitlyUnqual;
    import mir.ndslice.topology: vmap;
    import std.traits: isIntegral, isFloatingPoint, Unqual;
    
    assert(d > 0, "scale: cannot divide by zero");

    static if (isIntegral!(slice.DeepElement) && isIntegral!T && isFloatingPoint!U)
    {
        alias Result = typeof((slice.DeepElement.init - T.init) / U.init);
        IntegralScale!(Unqual!T, Result) operation;
        operation.center = m;
        operation.divisor = d;
        return slice.move.vmap(operation);
    }
    else static if ((isFloatingPoint!(slice.DeepElement) || isIntegral!(slice.DeepElement)) &&
                    (isFloatingPoint!T || isIntegral!T) &&
                    (isFloatingPoint!U || isIntegral!U) &&
                    (isFloatingPoint!(slice.DeepElement) || isFloatingPoint!T))
    {
        alias Difference = typeof(slice.DeepElement.init - T.init);
        alias Result = typeof(Difference.init / U.init);
        FloatingScale!(Difference, Result) operation;
        operation.prepare(m, d);
        return slice.move.vmap(operation);
    }
    else
        return slice.move.sweep!"-"(m).sweep!"/"(d);
}

/// ditto
@fmamath auto scale(SliceLike, T, U)(SliceLike x, T m, U d)
    if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
{
    import mir.ndslice.slice: toSlice;
    return scale(x.toSlice, m, d);
}

// Own the supplied scalars, keeping the transformation lazy and allocation-free.
private struct IntegralScale(T, F)
{
    T center;
    F divisor;

    F opCall(E)(E value) const @safe pure nothrow @nogc
    {
        import std.traits: isUnsigned;
        static if (isUnsigned!E != isUnsigned!T)
        {
            // D's usual signed/unsigned comparison would reinterpret a negative
            // operand as unsigned. Handle that case before comparing magnitudes.
            static if (isUnsigned!E)
            {
                const signedValue = center;
                const ulong positive = value;
            }
            else
            {
                const signedValue = value;
                const ulong positive = center;
            }
            if (signedValue < 0)
            {
                const ulong magnitude = 0UL - cast(ulong) signedValue;
                const ulong distance = positive + magnitude;
                // Only mixed signed/unsigned inputs can require 65 bits. There
                // is no cancellation here, so convert the two magnitudes if the
                // exact distance cannot fit in ulong.
                const F converted = distance < positive ?
                    cast(F) positive + cast(F) magnitude : cast(F) distance;
                static if (isUnsigned!E)
                    return converted / divisor;
                else
                    return -converted / divisor;
            }
            const negative = cast(ulong) value < cast(ulong) center;
        }
        else
            const negative = value < center;

        return negative ?
            -cast(F)(cast(ulong) center - cast(ulong) value) / divisor :
            cast(F)(cast(ulong) value - cast(ulong) center) / divisor;
    }
}

// Protect subtraction before division, including exceptional values and the
// threshold where a finite subtraction first becomes capable of overflowing.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import std.math: isNaN, nextUp, nextDown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;

    static foreach (F; AliasSeq!(float, double, real))
    {{
        F[4] input = [F.max, -F.max, 0, F.max / 2];
        auto view = input[].scale(-F.max, F.max);
        static assert(is(typeof(view[0]) == F));
        assert(view[0] == 2);
        assert(view[1] == 0);
        assert(view[2] == 1);
        assert(view[3] == F(1.5));
        assert(input[].scale(F.max, F.max)[1] == -2);
        assert(input[].scale(-F.max, F(0.5))[0] == F.infinity);

        // An infinite divisor must produce zero for finite inputs, even when
        // the original subtraction would produce infinity / infinity.
        auto zero = input[].scale(-F.max, F.infinity);
        assert(zero[0] == 0);
        F[3] exceptional = [F.infinity, -F.infinity, F.nan];
        auto special = exceptional[].scale(-F.max, F.max);
        assert(special[0] == F.infinity);
        assert(special[1] == -F.infinity);
        assert(special[2].isNaN);
        assert(exceptional[].scale(F.infinity, F(2))[0].isNaN);
        assert(input[].scale(F.nan, F(2))[0].isNaN);

        const F cutoff = F.max * (F.epsilon / 4);
        assert(input[].scale(-cutoff, F.max)[0] == 1);
        assert(input[].scale(-nextUp(cutoff), F.max)[0] == nextUp(F(1)));
        assert(input[].scale(F.max, F.max)[3] == F(-0.5));

        // Halving a tiny divisor would underflow or round it. Preserve the
        // unscaled calculation, including exact cancellation at the center.
        const F tiny = F.min_normal * F.epsilon;
        assert(input[].scale(F.max, tiny)[0] == 0);
        F[2] small = [tiny, -tiny];
        auto ordinary = small[].scale(F(0), F(1));
        assert(ordinary[0] == tiny && ordinary[1] == -tiny);
        assert(input[].scale(F.max, F.min_normal)[0] == 0);
        assert(input[].scale(F.max, F.min_normal * 2)[0] == 0);

        F[2] close = [F.max, nextDown(F.max)];
        auto centered = close[].scale(F.max, F.max);
        assert(centered[1] == (nextDown(F.max) - F.max) / F.max);
        auto matrix = input[].sliced(2, 2).transposed.scale(-F.max, F.max);
        assert(matrix[1, 1] == F(1.5));
        input[3] = F.max;
        assert(matrix[1, 1] == 2);
    }}

    // A wider divisor/result can make the ratio finite even for divisors <= 1.
    const(float)[1] narrow = [float.max];
    auto wider = narrow[].scale(-float.max, 1.0);
    static assert(is(typeof(wider[0]) == double));
    assert(wider[0] == 2.0 * float.max);
    assert(narrow[].scale(-float.max, 0.5)[0] == 4.0 * float.max);
    assert(narrow[].scale(-float.max, 1e-100)[0] == (2.0 * float.max) / 1e-100);
    auto integralDivisor = narrow[].scale(-float.max, 2);
    static assert(is(typeof(integralDivisor[0]) == float));
    assert(integralDivisor[0] == float.max);
    int[2] integers = [1, 5];
    assert(integers[].scale(0.5, 2.0)[1] == 2.25);
    float[1] ordinaryInput = [1];
    auto widerCenter = ordinaryInput[].scale(0.5, 2.0f);
    static assert(is(typeof(widerCenter[0]) == double));
    assert(widerCenter[0] == 0.25);
}

// Explicit integral centers preserve offsets without overflowing subtraction.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;

    static foreach (F; AliasSeq!(float, double, real))
    {{
        enum long base = 1L << 60;
        const(long)[3] nearby = [base - 1, base, base + 1];
        auto view = nearby[].sliced.scale(base, F(2));
        static assert(is(typeof(view[0]) == F));
        assert(view[0] == F(-0.5));
        assert(view[1] == 0);
        assert(view[2] == F(0.5));

        long[2] extremes = [long.min, long.max];
        assert(extremes[].scale(long.min, F(2))[1] == cast(F) ulong.max / F(2));
        assert(extremes[].scale(long.max, F(2))[0] == -cast(F) ulong.max / F(2));
        ulong[2] unsignedValues = [ulong.max - 1, ulong.max];
        assert(unsignedValues[].scale(ulong.max, F(2))[0] == F(-0.5));

        // Mixed signedness includes negative centers, negative observations,
        // positive operands, and distances that require more than 64 bits.
        ulong[3] unsignedMixed = [0, 7, ulong.max];
        auto positive = unsignedMixed[].scale(-1L, F(2));
        assert(positive[0] == F(0.5));
        assert(positive[1] == F(4));
        assert(positive[2] == F(0x1p63));
        long[3] signedMixed = [-1, 0, 7];
        auto negative = signedMixed[].scale(ulong.max, F(2));
        assert(negative[0] == -F(0x1p63));
        assert(negative[1] == -cast(F) ulong.max / F(2));
        assert(unsignedMixed[].scale(7L, F(2))[0] == F(-3.5));
        assert(signedMixed[].scale(3UL, F(2))[2] == F(2));
        assert(signedMixed[].scale(3UL, F(2))[0] == F(-2));
        ulong[1] mixedNearby = [cast(ulong) base + 1];
        assert(mixedNearby[].scale(base, F(2))[0] == F(0.5));
        assert(nearby[].scale(cast(ulong) base, F(2))[0] == F(-0.5));
        assert(unsignedMixed[].scale(long.min, F(2))[2].approxEqual(F(0x1.8p63)));
        assert(extremes[].scale(ulong.max, F(2))[0].approxEqual(-F(0x1.8p63)));

        int[2] small = [int.min, int.max];
        assert(small[].scale(int.min, F(1))[1] == cast(F) uint.max);
        assert(small[].scale(0L, F(2))[0] == F(int.min) / 2);
        assert(small[].scale(1U, F(2))[0] == -(F(0x1p31) + 1) / 2);
    }}

    long[6] input = [0, 1, 2, 3, 4, 5];
    auto matrix = input[].sliced(2, 3).transposed;
    auto result = matrix.scale(2L, 2.0);
    assert(result.shape == matrix.shape);
    assert(result[2, 1] == 1.5);
    input[5] = 7;
    assert(result[2, 1] == 2.5); // The returned view still reads the input lazily.

    int[2] integers = [1, 5];
    auto integerResult = integers[].scale(1, 2);
    static assert(is(typeof(integerResult[0]) == int));
    assert(integerResult[1] == 2);
    auto floatingCenter = integers[].scale(0.5, 2.0);
    assert(floatingCenter[0] == 0.25);
}

/// Scale vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: mean, gmean, hmean, median, standardDeviation;

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;

    assert(x.scale.all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
    assert(x.scale(3.5, 1.87083).all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
    
    // Can scale using different `centralTendency` functions
    assert(x.scale!hmean.all!approxEqual([-0.774512, -0.23999, 0.294533, 0.829055, 1.363578, 1.898100]));
    assert(x.scale!gmean.all!approxEqual([-1.065728, -0.531206, 0.003317, 0.537839, 1.072362, 1.606884]));
    assert(x.scale!median.all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
    
    // Can scale using different `centralTendency` and `dispersion` functions
    assert(x.scale!(mean, a => a.standardDeviation(true)).all!approxEqual([-1.46385, -0.87831, -0.29277, 0.29277, 0.87831, 1.46385]));
    assert(x.scale!(hmean, a => a.standardDeviation(true)).all!approxEqual([-0.848436, -0.262896, 0.322645, 0.908185, 1.493725, 2.079265]));
    assert(x.scale!(gmean, a => a.standardDeviation(true)).all!approxEqual([-1.167447, -0.581907, 0.003633, 0.589173, 1.174713, 1.760253]));
    assert(x.scale!(median, a => a.standardDeviation(true)).all!approxEqual([-1.46385, -0.87831, -0.29277, 0.29277, 0.87831, 1.46385]));
}

/// Scale dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    auto x = [1.0, 2, 3, 4, 5, 6];
    assert(x.scale.all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
    assert(x.scale(3.5, 1.87083).all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
}

/// Scale matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    
    auto x = [
        [1.0, 2, 3], 
        [4.0, 5, 6]
    ].fuse;
    
    assert(x.scale.all!approxEqual([[-1.336306, -0.801784, -0.267261], [0.267261, 0.801784, 1.336306]]));
    assert(x.scale(3.5, 1.87083).all!approxEqual([[-1.336306, -0.801784, -0.267261], [0.267261, 0.801784, 1.336306]]));
}

/// Column scale matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all, equal;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: alongDim, byDim, map;

    auto x = [
        [20.0, 100.0, 2000.0],
        [10.0,   5.0,    2.0]
    ].fuse;

    auto result = [
        [ 0.707107,  0.707107,  0.707107],
        [-0.707107, -0.707107, -0.707107]
    ].fuse;

    // Use byDim with map to scale by row/column.
    auto xScaleByDim = x.byDim!1.map!scale;
    auto resultByDim = result.byDim!1;
    assert(xScaleByDim.equal!(equal!approxEqual)(resultByDim));

    auto xScaleAlongDim = x.alongDim!0.map!scale;
    auto resultAlongDim = result.alongDim!0;
    assert(xScaleAlongDim.equal!(equal!approxEqual)(resultAlongDim));
}

/// Can also pass arguments to `mean` and `standardDeviation` functions used by scale
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: mean, standardDeviation;

    //Set sum algorithm
    auto a = [1, 1e100, 1, -1e100];

    auto x = a.sliced * 10_000;

    auto result = [6.123724e-101, 1.224745, 6.123724e-101, -1.224745].sliced;

    assert(x.scale!(mean!"kbn", standardDeviation!("online", "kbn")).all!approxEqual(result));
    assert(x.scale!(mean!"kb2", standardDeviation!("online", "kb2")).all!approxEqual(result));
    assert(x.scale!(mean!"precise", standardDeviation!("online", "precise")).all!approxEqual(result));
}

// Scale withAsSlice
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    auto x = RCArray!double(6);
    foreach(i, ref e; x)
        e = i + 1;

    static immutable result = [-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306];
    assert(x.scale.all!approxEqual(result));
    assert(x.scale(3.5, 1.87083).all!approxEqual(result));
}

/++
Computes the Z-score of the input.

The Z-score is computed by first calculating the mean and standard deviation of
the input, by default in one pass, and then scaling the input using those values.

Params:
    F = controls type of output
    varianceAlgo = algorithm for calculating variance (default: VarianceAlgo.hybrid)
    summation = algorithm for calculating sums (default: Summation.appropriate)
Returns:
    The z-score of the input
See_also:
    $(LREF scale),
    $(MATHREF stat, mean),
    $(MATHREF stat, standardDeviation),
    $(MATHREF stat, variance)
+/
template zscore(F, 
                VarianceAlgo varianceAlgo = VarianceAlgo.hybrid,
                Summation summation = Summation.appropriate)
{
    /++
    Params:
        slice = slice
        isPopulation = true if population standard deviation, false is sample (default)
    +/
    @fmamath auto zscore(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice, 
        bool isPopulation = false)
    {
        import core.lifetime: move;
        import mir.math.common: sqrt;
        import mir.math.sum: ResolveSummationType;
        import mir.stat.descriptive.univariate: meanType, VarianceAccumulator;

        alias G = meanType!F;
        alias T = typeof(slice);
        auto varianceAccumulator = VarianceAccumulator!(
            G, varianceAlgo, ResolveSummationType!(summation, T, G))(
            slice.lightScope);
        return scale(slice,
                     varianceAccumulator.mean,
                     varianceAccumulator.variance(isPopulation).sqrt);
    }
    
    /// ditto
    @fmamath auto zscore(SliceLike)(SliceLike x, bool isPopulation = false)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return zscore(x.toSlice, isPopulation);
    }
}

/// ditto
template zscore(VarianceAlgo varianceAlgo = VarianceAlgo.hybrid,
                Summation summation = Summation.appropriate)
{
    import mir.stat.descriptive.univariate: meanType;

    /// ditto
    @fmamath auto zscore(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice, 
        bool isPopulation = false)
    {
        import core.lifetime: move;
        alias F = meanType!(Slice!(Iterator, N, kind));
        return .zscore!(F, varianceAlgo, summation)(slice.move, isPopulation);
    }

    /// ditto
    @fmamath auto zscore(SliceLike)(SliceLike x, bool isPopulation = false)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        alias F = meanType!(SliceLike);
        return .zscore!(F, varianceAlgo, summation)(x.toSlice, isPopulation);
    }
}

/// ditto
template zscore(F, string varianceAlgo, string summation = "appropriate")
{
    mixin("alias zscore = .zscore!(F, VarianceAlgo." ~ varianceAlgo ~ ", Summation." ~ summation ~ ");");
}

/// ditto
template zscore(string varianceAlgo, string summation = "appropriate")
{
    mixin("alias zscore = .zscore!(VarianceAlgo." ~ varianceAlgo ~ ", Summation." ~ summation ~ ");");
}

/// zscore vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;

    auto x = [1.0, 2, 3, 4, 5, 6].sliced;

    assert(x.zscore.all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
    assert(x.zscore(true).all!approxEqual([-1.46385, -0.87831, -0.29277, 0.29277, 0.87831, 1.46385]));
}

/// zscore dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    auto x = [1.0, 2, 3, 4, 5, 6];
    assert(x.zscore.all!approxEqual([-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306]));
    assert(x.zscore(true).all!approxEqual([-1.46385, -0.87831, -0.29277, 0.29277, 0.87831, 1.46385]));
}

/// zscore matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    
    auto x = [
        [1.0, 2, 3], 
        [4.0, 5, 6]
    ].fuse;
    
    assert(x.zscore.all!approxEqual([[-1.336306, -0.801784, -0.267261], [0.267261, 0.801784, 1.336306]]));
    assert(x.zscore(true).all!approxEqual([[-1.46385, -0.87831, -0.29277], [0.29277, 0.87831, 1.46385]]));
}

/// Column zscore matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all, equal;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: alongDim, byDim, map;

    auto x = [
        [20.0, 100.0, 2000.0],
        [10.0,   5.0,    2.0]
    ].fuse;

    auto result = [
        [ 0.707107,  0.707107,  0.707107],
        [-0.707107, -0.707107, -0.707107]
    ].fuse;

    // Use byDim with map to scale by row/column.
    auto xZScoreByDim = x.byDim!1.map!zscore;
    auto resultByDim = result.byDim!1;
    assert(xZScoreByDim.equal!(equal!approxEqual)(resultByDim));

    auto xZScoreAlongDim = x.alongDim!0.map!zscore;
    auto resultAlongDim = result.alongDim!0;
    assert(xZScoreAlongDim.equal!(equal!approxEqual)(resultAlongDim));
}

/// Can control how `mean` and `standardDeviation` are calculated and output type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: repeat;

    //Set sum algorithm or output type
    auto a = [1, 1e100, 1, -1e100];

    auto x = a.sliced * 10_000;

    auto result = [6.123724e-101, 1.224745, 6.123724e-101, -1.224745].sliced;

    assert(x.zscore!("online", "kbn").all!approxEqual(result));
    assert(x.zscore!("online", "kb2").all!approxEqual(result));
    assert(x.zscore!("online", "precise").all!approxEqual(result));
    assert(x.zscore!(double, "online", "precise").all!approxEqual(result));

    auto y = [uint.max, uint.max / 2, uint.max / 3].sliced;
    assert(y.zscore!ulong.all!approxEqual([1.120897, -0.320256, -0.800641]));
}

// zscore withAsSlice
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    auto x = RCArray!double(6);
    foreach(i, ref e; x)
        e = i + 1;

    static immutable result1 = [-1.336306, -0.801784, -0.267261, 0.267261, 0.801784, 1.336306];
    assert(x.zscore.all!approxEqual(result1));
    static immutable result2 = [-1.46385, -0.87831, -0.29277, 0.29277, 0.87831, 1.46385];
    assert(x.zscore(true).all!approxEqual(result2));
}

// Own only scalar summary values; the returned view must not borrow the
// temporary quantile workspace. Unsigned magnitudes also cover differences
// spanning the entire signed integer range without overflowing subtraction.
private struct IntegralRobustScale(T, F)
{
    T anchor;
    F half, divisor;

    F opCall(T value) const @safe pure nothrow @nogc
    {
        const negative = value < anchor;
        const ulong distance = negative ?
            cast(ulong) anchor - cast(ulong) value :
            cast(ulong) value - cast(ulong) anchor;
        const F centered = negative ? -(cast(F) distance + half) :
            cast(F) distance - half;
        return centered / divisor;
    }
}

// Keep the rounding error of the median in scaled units. In particular,
// an even sample can have a midpoint halfway between adjacent observations.
private struct FloatingRobustScale(F, R)
{
    FloatingScale!(F, R) scale;
    R correction;

    this(F low, F high, R divisor, bool halfWidth)
    {
        import mir.stat.descriptive.univariate.means : midpoint;
        import std.math : fabs, isFinite;
        assert(divisor > 0, "scale: cannot divide by zero");
        const center = midpoint!F(low, high);
        if (halfWidth)
        {
            scale.factor = 0.5;
            scale.center = center / 2;
            scale.divisor = divisor;
        }
        else scale.prepare(center, divisor);
        correction = 0;
        if (low == high || !isFinite(low) || !isFinite(high)) return;

        // FastTwoSum recovers the part of the larger plus smaller endpoint
        // lost to rounding. Halve first only when the full sum overflows.
        F larger = fabs(low) > fabs(high) ? low : high;
        F smaller = fabs(low) > fabs(high) ? high : low;
        F sum = larger + smaller;
        const overflow = !isFinite(sum);
        if (overflow)
        {
            larger /= 2;
            smaller /= 2;
            sum = larger + smaller;
        }
        F residual = smaller - (sum - larger);
        if (!overflow) residual += (sum - center) - center;
        if (residual != 0)
        {
            const factor = (overflow ? 1.0 : 0.5) * (halfWidth ? 0.5 : 1.0);
            correction = cast(R)((residual / divisor) * factor);
        }
    }

    R opCall(E)(E value) const { return scale(value) - correction; }
}

// Integral translations must not change robust scaling, even when floating
// conversion would make all observations equal. Compare every quantile rule
// with the same small, exactly representable floating-point observations.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.math.common: approxEqual;
    import std.meta: AliasSeq;
    enum long base = 1L << 60;
    long[6] shifted = [base + 5, base, base + 4, base + 1, base + 3, base + 2];
    double[6] small = [5, 0, 4, 1, 3, 2];
    static foreach (F; AliasSeq!(float, double, real))
    static foreach (algorithm; AliasSeq!(QuantileAlgo.type1, QuantileAlgo.type2,
        QuantileAlgo.type3, QuantileAlgo.type4, QuantileAlgo.type5,
        QuantileAlgo.type6, QuantileAlgo.type7, QuantileAlgo.type8, QuantileAlgo.type9))
    {{
        auto result = shifted[].sliced.robustScale!(F, algorithm);
        auto expected = small[].sliced.robustScale!(F, algorithm);
        foreach (i; 0 .. shifted.length)
            assert(approxEqual(result[i], expected[i]));
    }}
    assert(shifted == [base + 5, base, base + 4, base + 1, base + 3, base + 2]);
}

// Preserve signed/unsigned endpoint differences, half-integer medians, shape,
// and lazy reads without retaining references to the selection workspace.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    enum long base = 1L << 60;
    long[5] values = [base, base + 1, base + 2, base + 3, base + 4];
    auto view = values[].sliced.robustScale;
    assert(view[0] == -1 && view[4] == 1);
    values[0] = base + 1;
    assert(view[0] == -0.5);
    assert(view.lightConst[0] == -0.5);

    const ulong[5] upper = [ulong.max - 4, ulong.max - 3, ulong.max - 2, ulong.max - 1, ulong.max];
    auto upperView = upper[].sliced.robustScale;
    assert(upperView[0] == -1 && upperView[2] == 0 && upperView[4] == 1);

    long[5] full = [long.min, -1, 0, 1, long.max];
    auto fullView = full[].sliced.robustScale!(long, "type1")(0.1);
    assert(fullView[0] == -0.5 && fullView[2] == 0 && fullView[4] == 0.5);
    long[2] endpoints = [long.min, long.max];
    auto midpointView = endpoints[].sliced.robustScale;
    endpoints[0] = 0;
    // The saved median is -0.5, not zero, even when real equals double.
    assert(midpointView[0] == 0x1p-64);

    long[4] matrix = [base, base + 1, base + 2, base + 3];
    auto transposedView = matrix[].sliced(2, 2).transposed.robustScale;
    assert(transposedView.shape == [2, 2]);
    assert(transposedView[0, 0] == -1 && transposedView[1, 1] == 1);
    assert(transposedView[0, 1] == 1.0 / 3 && transposedView[1, 0] == -1.0 / 3);

    long[5] unordered = [base + 4, base + 1, base, base + 3, base + 2];
    auto reordered = unordered[].sliced.robustScale!true;
    foreach (i; 0 .. unordered.length)
        assert(reordered[i] == (cast(double)(unordered[i] - base) - 2) / 2);
}

/++
Scales input using robust statistics.

This function centers the input using the `median` and then `scale`s the data
according to the quantile range defined by (`low_quartile`, 1 - `low_quartile`).
By default, it uses the interquartile range, whereby `low_quartile` equals 0.25.

For integral observations, the median and quantile spread retain small
differences even when the observations share a large offset. Conversion to the
floating-point result type happens after removing the integer median anchor.
The returned view remains lazy: its median and spread are fixed when the
function is called, while subsequent changes to the input are reflected in
the transformed elements.

For floating-point observations, the distance between two finite quantiles can
exceed the range of their type. In that case, the view uses half the quantile
distance and half the centered observation, preserving their ratio without
forming the overflowing distance. Harrell–Davis estimators sort the workspace once
and compute the spread directly to preserve differences smaller than the spacing
between representable quartiles.

Params:
    F = controls type of output
    quantileAlgo = algorithm for calculating quantile (default: `QuantileAlgo.type7`)
    allowModifySlice = controls whether the input is modified in place, default is false
Returns:
    The robust scaled input
See_also:
    $(LREF scale),
    $(SUB2REF univariate, median),
    $(SUB2REF univariate, quantile),
    $(SUB2REF univariate, interquartileRange)
+/
template robustScale(F,
                     QuantileAlgo quantileAlgo = QuantileAlgo.type7, 
                     bool allowModifySlice = false)
{
    import mir.stat.descriptive.univariate: meanType;
    /++
    Params:
        slice = slice
        low_quartile = lower end of quartile range
    +/
    @fmamath auto robustScale(Iterator, size_t N, SliceKind kind, T)(
        Slice!(Iterator, N, kind) slice, 
        T low_quartile = 0.25)
    {
        assert(low_quartile > 0.0, "robustScale: low_quartile must be greater than zero");
        assert(low_quartile < 0.5, "robustScale: low_quartile must be less than 0.5");

        import mir.ndslice.topology: flattened;
        import mir.stat.descriptive.univariate: medianInPlace, meanType, rcquantileInPlace, quantileType;

        static if (!allowModifySlice) {
            import mir.ndslice.allocation: rcslice;
            import mir.ndslice.topology: as;
            import std.traits: Unqual;

            auto view = slice.lightScope;
            auto val = view.as!(Unqual!(slice.DeepElement)).rcslice;
            auto temp = val.lightScope.flattened;
        } else {
            auto temp = slice.flattened;
        }

        import std.traits: isIntegral, isFloatingPoint, Unqual;
        static if (isIntegral!(slice.DeepElement) && isFloatingPoint!(meanType!F))
        {
            import mir.ndslice.topology: vmap;
            import mir.stat.descriptive.univariate: selectQuantile, quantileSpread;
            alias Element = Unqual!(slice.DeepElement);
            alias Result = meanType!F;

            // Both selections may reuse the workspace: it is either our copy
            // or caller storage that we have permission to rearrange.
            const spread = quantileSpread!(Result, quantileAlgo, true)(
                temp, low_quartile, 1 - low_quartile);
            assert(spread > 0, "scale: cannot divide by zero");
            // Select the median last: partition order affects the cost of
            // repeated selections in this shared workspace.
            const middle = selectQuantile!(QuantileAlgo.type7)(temp, 0.5);

            // An integer sample's median is an integer or half-integer.
            // Split its midpoint without adding signed endpoints or rounding
            // the large common offset through floating point.
            const ulong gap = cast(ulong) middle.high - cast(ulong) middle.low;
            IntegralRobustScale!(Element, Result) operation;
            operation.anchor = middle.fraction == 0 ? middle.low :
                cast(Element)(cast(ulong) middle.low + gap / 2);
            operation.half = middle.fraction == 0 ? Result(0) : Result(gap & 1) / 2;
            operation.divisor = spread;
            static if (allowModifySlice) return temp.vmap(operation);
            else return slice.vmap(operation);
        }
        else static if (isFloatingPoint!(slice.DeepElement) &&
            (quantileAlgo == QuantileAlgo.harrellDavis || quantileAlgo == QuantileAlgo.trimmedHarrellDavis))
        {
            import mir.ndslice.sorting: sort;
            import mir.ndslice.topology: map, vmap;
            import mir.stat.descriptive.univariate: interquartileRangeAssumeSorted;
            import std.math: isInfinity;

            sort(temp);
            const lowMiddle = temp[(temp.length - 1) / 2], highMiddle = temp[temp.length / 2];
            alias Difference = typeof(slice.DeepElement.init - (meanType!F).init);
            alias Result = typeof(Difference.init / (meanType!F).init);
            alias Operation = FloatingRobustScale!(Difference, Result);
            const high = 1 - low_quartile;
            const spread = interquartileRangeAssumeSorted!(F, quantileAlgo)(temp, low_quartile, high);
            static if (allowModifySlice) alias output = temp;
            else alias output = slice;

            if (isInfinity(spread))
            {
                // Reuse the sorted workspace when finite observations span
                // more than the summary type can represent.
                auto halves = temp.map!(x => cast(real)x / 2);
                const halfSpread = interquartileRangeAssumeSorted!(Result, quantileAlgo)(
                    halves, low_quartile, high);
                if (halfSpread > 0 && halfSpread < Result.infinity)
                {
                    return output.vmap(Operation(lowMiddle, highMiddle, halfSpread, true));
                }
            }
            return output.vmap(Operation(lowMiddle, highMiddle, spread, false));
        }
        else
        {
            // temp is either our private copy or caller storage that may be
            // rearranged. Reuse it for all three selections.
            quantileType!(F, quantileAlgo) low_quartile_value = temp.rcquantileInPlace!(F, quantileAlgo)(low_quartile);
            enum floating = isFloatingPoint!(slice.DeepElement) &&
                isFloatingPoint!(typeof(low_quartile_value)) && isFloatingPoint!(meanType!F);
            static if (floating)
            {
                import mir.stat.descriptive.univariate: selectQuantile;
                const middle = selectQuantile!(QuantileAlgo.type7)(temp, 0.5);
            }
            else meanType!F median_value = temp.medianInPlace!F;
            quantileType!(F, quantileAlgo) high_quartile_value = temp.rcquantileInPlace!(F, quantileAlgo)(cast(F) 1 - low_quartile);

            static if (floating)
            {
                import std.math: isFinite;
                import mir.ndslice.topology: vmap;
                alias Difference = typeof(slice.DeepElement.init - (meanType!F).init);
                alias Result = typeof(Difference.init / (meanType!F).init);
                alias Operation = FloatingRobustScale!(Difference, Result);
                static if (allowModifySlice) alias output = temp;
                else alias output = slice;
                const spread = high_quartile_value - low_quartile_value;
                if (!isFinite(spread) && isFinite(low_quartile_value) &&
                    isFinite(high_quartile_value))
                {
                    // The quantiles are finite, but their distance is too
                    // large. Store half the distance and halve the numerator
                    // too, so the ratio never needs the overflowing spread.
                    // This decision only affects construction of the view.
                    return output.vmap(Operation(middle.low, middle.high,
                        high_quartile_value / 2 - low_quartile_value / 2, true));
                }
                return output.vmap(Operation(middle.low, middle.high, spread, false));
            }
            else static if (allowModifySlice) {
                return scale(temp, median_value, cast(meanType!F) (high_quartile_value - low_quartile_value));
            } else {
                return scale(slice, median_value, cast(meanType!F) (high_quartile_value - low_quartile_value));
            }
        }
    }

    /// ditto
    @fmamath auto robustScale(SliceLike)(SliceLike x, meanType!F low_quartile = 0.25)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        return robustScale(x.toSlice, low_quartile);
    }
}

/++
Params:
    quantileAlgo = algorithm for calculating quantile (default: `QuantileAlgo.type7`)
    allowModifySlice = controls whether the input is modified in place, default is false
+/
template robustScale(QuantileAlgo quantileAlgo = QuantileAlgo.type7, 
                     bool allowModifySlice = false)
{
    import mir.stat.descriptive.univariate: meanType;

    /++
    Params:
        slice = slice
        low_quartile = lower end of quartile range
    +/
    @fmamath auto robustScale(Iterator, size_t N, SliceKind kind)(
        Slice!(Iterator, N, kind) slice, 
        double low_quartile = 0.25)
    {
        import core.lifetime: move;
        alias F = meanType!(Slice!(Iterator, N, kind));
        return .robustScale!(F, quantileAlgo, allowModifySlice)(slice.move, cast(F) low_quartile);
    }

    /// ditto
    @fmamath auto robustScale(SliceLike)(SliceLike x, double low_quartile = 0.25)
        if (isConvertibleToSlice!SliceLike && !isSlice!SliceLike)
    {
        import mir.ndslice.slice: toSlice;
        alias F = meanType!(SliceLike);
        return .robustScale!(F, quantileAlgo, allowModifySlice)(x.toSlice, cast(F) low_quartile);
    }
}

/// ditto
template robustScale(F, string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias robustScale = .robustScale!(F, QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
}

/// ditto
template robustScale(string quantileAlgo, bool allowModifySlice = false)
{
    mixin("alias robustScale = .robustScale!(QuantileAlgo." ~ quantileAlgo ~ ", allowModifySlice);");
}

/// ditto
template robustScale(bool allowModifySlice)
{
    mixin("alias robustScale = .robustScale!(QuantileAlgo.type7, allowModifySlice);");
}

// Compare the scaled observations before and after an exactly representable shift.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    static foreach (algorithm; [QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
    {{
        // The lower probability keeps the distinct observation inside the
        // upper trimmed window as well.
        double[6] small = [1, 0, 0, 0, 0, 0];
        double[6] shifted;
        foreach (i, x; small) shifted[i] = 0x1p52 + x;
        enum p = algorithm == QuantileAlgo.harrellDavis ? 0.25 : 0.1;
        auto reference = small[].robustScale!algorithm(p);
        auto view = shifted[].robustScale!algorithm(p);
        assert(approxEqual(view[0], reference[0]));
        assert(view[1] == 0 && shifted[0] == 0x1p52 + 1);
        auto reordered = shifted[].robustScale!(algorithm, true)(p);
        assert(approxEqual(reordered[5], reference[0]));
        double[4] extremes = [-double.max, -double.max, double.max, double.max];
        auto wide = extremes[].robustScale!algorithm;
        double[4] unit = [-1, -1, 1, 1];
        assert(approxEqual(wide[3], unit[].robustScale!algorithm[3]));
    }}
}

version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import mir.math.common: approxEqual;
    double[4] small = [0, 0, 1, 1];
    double[4] shifted = [0x1p52, 0x1p52, 0x1p52 + 1, 0x1p52 + 1];
    static foreach (a; [QuantileAlgo.type7, QuantileAlgo.harrellDavis, QuantileAlgo.trimmedHarrellDavis])
    {{
        auto expected = small[].robustScale!a;
        auto actual = shifted[].robustScale!a;
        assert(approxEqual(actual[0], expected[0]) && approxEqual(actual[3], expected[3]));
    }}
}

// The two central values sum beyond real.max, but their IQR is one ulp.
version(mir_stat_test) @safe pure nothrow @nogc unittest
{
    import std.math : nextDown;
    const high = real.max, low = nextDown(high);
    real[4] values = [low, low, high, high];
    auto scaled = values[].robustScale;
    assert(scaled[0] == -0.5L && scaled[3] == 0.5L);
}

// Normalize finite quantile endpoints before their difference overflows.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;

    static foreach (F; AliasSeq!(float, double, real))
    {{
        F[4] input = [-F.max, -F.max, F.max, F.max];
        auto view = input[].robustScale;
        assert(view[0] == -0.5 && view[3] == 0.5);
        auto matrix = input[].sliced(2, 2).transposed.robustScale;
        assert(matrix.shape == [2, 2]);
        assert(matrix[0, 1] == 0.5);
        input[0] = F.max / 2;
        assert(view[0] == 0.25);

        F[4] asymmetric = [-F.max, -F.max, 0, F.max];
        auto centered = asymmetric[].robustScale;
        assert(approxEqual(centered[0], F(-0.4)));
        assert(approxEqual(centered[3], F(1.2)));
        F[4] reorder = [F.max, -F.max, F.max, -F.max];
        auto modified = reorder[].robustScale!true;
        foreach (i; 0 .. reorder.length)
            assert(modified[i] == (reorder[i] < 0 ? F(-0.5) : F(0.5)));

        const F[4] finiteSpread = [-F.max / 2, -F.max / 2, F.max / 2, F.max / 2];
        auto ordinary = finiteSpread[].robustScale;
        assert(ordinary[0] == -0.5 && ordinary[3] == 0.5);
    }}
    // Preserve the existing wider arithmetic result for narrower summaries.
    double[4] wide = [-float.max, -float.max, float.max, float.max];
    auto narrowSummary = wide[].robustScale!float;
    static assert(is(typeof(narrowSummary[0]) == double));
    assert(narrowSummary[0] == -0.5 && narrowSummary[3] == 0.5);
}

// The probability argument stays floating point even with an integral F.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.rc.array: RCArray;
    const long[5] values = [0, 1, 2, 3, 4];
    auto arrayView = values[].robustScale!long;
    auto sliceView = values[].sliced.robustScale!long;
    assert(arrayView[0] == -1 && arrayView[4] == 1);
    assert(arrayView[0] == sliceView[0]);
    assert(values[].robustScale!(long, "type1")(0.1)[0] == -0.5);
    auto owned = RCArray!long(5);
    foreach (i; 0 .. values.length)
        owned[i] = values[i];
    assert(owned.robustScale!long[0] == -1);
}

/// robustScale vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all, findIndex;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    
    static immutable input = [100.0, 16, 12, 13, 15, 12, 16, 9, 3, -100];
    auto x = input.dup.sliced;
    auto y = x.robustScale;

    assert(y.all!approxEqual([14.583333, 0.583333, -0.083333, 0.083333, 0.416667, -0.083333, 0.583333, -0.583333, -1.583333, -18.750000]));
    assert(x.robustScale(0.15).all!approxEqual([8.02752, 0.321101, -0.0458716, 0.0458716, 0.229358, -0.0458716, 0.321101, -0.321101, -0.87156, -10.3211]));

    // When allowModifySlice = true, this modifies both the original input and
    // the order of the output
    auto yCopy = y.idup;
    auto z = x.robustScale!true;
    size_t j;
    foreach(i, ref e; input) {
        j = x.findIndex!(a => a == e);
        assert(z[j].approxEqual(yCopy[i]));
    }
}

/// robustScale dynamic array
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;

    auto x = [100.0, 16, 12, 13, 15, 12, 16, 9, 3, -100];
    assert(x.robustScale.all!approxEqual([14.583333, 0.583333, -0.083333, 0.083333, 0.416667, -0.083333, 0.583333, -0.583333, -1.583333, -18.750000]));
}

/// robustScale matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;

    auto x = [
        [100.0, 16, 12, 13,   15], 
        [ 12.0, 16,  9,  3, -100]
    ].fuse;

    assert(x.robustScale.all!approxEqual([[14.583333, 0.583333, -0.083333, 0.083333, 0.416667], [-0.083333, 0.583333, -0.583333, -1.583333, -18.750000]]));
}

/// Column robustScale matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all, equal;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: alongDim, byDim, map;

    auto x = [
        [100.0, 16, 12, 13,   15], 
        [ 12.0, 16,  9,  3, -100]
    ].fuse;

    auto result = [
        [28.333333, 0.333333, -1.0, -0.666667,  0.0], 
        [ 0.333333, 0.777778,  0.0, -0.666667, -12.111111]
    ].fuse;

    // Use byDim with map to scale by row/column.
    auto xRobustScaleByDim = x.byDim!0.map!robustScale;
    auto resultByDim = result.byDim!0;
    assert(xRobustScaleByDim.equal!(equal!approxEqual)(resultByDim));

    auto xRobustScaleAlongDim = x.alongDim!1.map!robustScale;
    auto resultAlongDim = result.alongDim!1;
    assert(xRobustScaleAlongDim.equal!(equal!approxEqual)(resultAlongDim));
}

/// Can control `QuantileAlgo` and output type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: repeat;

    //Set `QuantileAlgo` algorithm or output type
    auto x = [100.0, 16, 12, 13, 15, 12, 16, 9, 3, -100].sliced;

    assert(x.robustScale!("type9").all!approxEqual([11.864407, 0.474576, -0.0677966, 0.0677966, 0.338983, -0.0677966, 0.474576, -0.474576, -1.288136, -15.254237]));
    assert(x.robustScale!("type1").all!approxEqual([12.500000, 0.500000, -0.0714286, 0.0714286, 0.357143, -0.0714286, 0.500000, -0.500000, -1.357143, -16.071429]));
    assert(x.robustScale!(float, "type6").all!approxEqual([10.294118f, 0.411765f, -0.0588235f, 0.0588235f, 0.294118f, -0.0588235f, 0.411765f, -0.411765f, -1.117647f, -13.235294f]));

    auto y = [uint.max, uint.max / 2, uint.max / 3].sliced;
    assert(y.robustScale!"type1".all!approxEqual([0.75, 0, -0.25]));

    auto z = [ulong.max, ulong.max / 2, ulong.max / 3].sliced;
    assert(z.robustScale!(ulong, "type1").all!approxEqual([0.75, 0, -0.25]));
}

// robustScale withAsSlice
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.rc.array: RCArray;

    static immutable value = [100.0, 16, 12, 13, 15, 12, 16, 9, 3, -100];

    auto x = RCArray!double(10);
    foreach(i, ref e; x)
        e = value[i];

    static immutable result = [14.583333, 0.583333, -0.083333, 0.083333, 0.416667, -0.083333, 0.583333, -0.583333, -1.583333, -18.750000];
    assert(x.robustScale.all!approxEqual(result));
}

// Private scratch may be rearranged while the returned view keeps the original
// order, shape, and connection to caller storage.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import mir.ndslice.dynamic: transposed;
    import mir.math.common: approxEqual;
    double[12] data = [5, 99, 0, 99, 4, 99, 1, 99, 3, 99, 2, 99];
    auto samples = data[].sliced.stride(2);
    auto view = samples.robustScale;
    foreach (i; 0 .. samples.length)
        assert(view[i].approxEqual((samples[i] - 2.5) / 2.5));
    assert(data == [5, 99, 0, 99, 4, 99, 1, 99, 3, 99, 2, 99]);
    data[0] = 7.5;
    assert(view[0] == 2);
    const double[6] matrixData = [5, 0, 4, 1, 3, 2];
    auto matrix = matrixData[].sliced(2, 3).transposed;
    auto scaled = matrix.robustScale;
    assert(scaled.shape == matrix.shape);
    foreach (i; 0 .. 3)
        foreach (j; 0 .. 2)
            assert(scaled[i, j].approxEqual((matrix[i, j] - 2.5) / 2.5));
}
