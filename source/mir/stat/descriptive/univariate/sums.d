/++
Weighted sums, cumulative sums, and their accumulators.

Use `weightedSum(values, weights)` to sum observation-weight products without
normalization, or $(REF ProductSummator, mir, stat, summation) to accumulate them through `put`.
When migrating from `WSummator`, use `ProductSummator` with the same template
arguments and replace `.wsum` and `.wsummator` with `.sum` and `.summator`.
For ordinary sums and summation algorithms, see $(GMREF mir-algorithm, mir, math, sum).
For weighted means, see $(REF weightedMean, mir, stat, descriptive, univariate, means).

Import `mir.stat.descriptive.univariate.sums` directly, or use
$(MREF mir,stat,descriptive,univariate) for the complete univariate API.

$(BOOKTABLE,
$(TR $(TH Task) $(TH Declaration))
$(TR $(TD Weighted sum) $(TD $(LREF weightedSum)))
$(TR $(TD Cumulative sum into caller storage) $(TD $(LREF cumulativeSumInto)))
$(TR $(TD Cumulative weighted sum into caller storage) $(TD $(LREF weightedCumulativeSumInto)))
$(TR $(TD Accumulator) $(TD $(REF ProductSummator, mir, stat, summation)))
)

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall
Copyright: 2022 Mir Stat Authors.

Macros:
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
SUB2REF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, descriptive, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, ndslice, $1)$(NBSP)
+/
module mir.stat.descriptive.univariate.sums;

public import mir.math.sum: Summation;
public import mir.stat.summation: ProductSummator;
import mir.math.sum: ResolveSummationType, Summator;
import mir.ndslice.slice: isConvertibleToSlice;
import std.traits: isStaticArray;

// Read weights twice only for ordinary numeric storage. Preserve the
// traversal of computed inputs and multidimensional strided slices.
package template canSumWeightedProducts(T, U, X, W)
{
    import mir.ndslice.slice: Contiguous, isSlice, toSlice;
    import std.traits: isDynamicArray, isFloatingPoint, isNumeric, isPointer;

    static if (isFloatingPoint!T && isNumeric!U &&
        (isDynamicArray!X || isSlice!X) && (isDynamicArray!W || isSlice!W))
    {
        alias A = typeof(X.init.toSlice);
        alias B = typeof(W.init.toSlice);
        enum canSumWeightedProducts = A.N == B.N && A.kind == B.kind &&
            (A.N == 1 || A.kind == Contiguous) &&
            isPointer!(typeof(A.init._iterator)) && isPointer!(typeof(B.init._iterator)) &&
            isNumeric!(typeof(A.init._iterator[0])) && isNumeric!(typeof(B.init._iterator[0]));
    }
    else
        enum canSumWeightedProducts = false;
}

package T pairwiseWeighted(T, U, bool normalize, X, W)(X values, W weights)
{
    import mir.ndslice.slice: toSlice;
    import mir.ndslice.topology: flattened;
    import mir.stat.summation: sumOfProducts;

    auto x = values.toSlice;
    auto w = weights.toSlice;
    assert(x.shape == w.shape, "Weighted inputs must have matching shapes");
    auto terms = x.flattened;
    auto factors = w.flattened;
    const product = sumOfProducts!(T, Summation.pairwise, U)(terms, factors);
    static if (normalize)
    {
        import mir.stat.internal.summation: pairwiseSum;

        const total = cast(T) pairwiseSum!U(factors);
        assert(total != 0, "weight must not equal zero");
        return product / total;
    }
    else
        return product;
}

/++
Computes the weighted sum of the input. $(LREF wsum) is a short alias.

See $(REF descriptive, mir, stat) for guidance on choosing frequency or relative
weights and on how scaling weights affects different statistics.

Weights are algebraic multipliers: signed weights are permitted and no
normalization or finite/nonnegative-weight validation is performed.
Zero weights do not exclude observations. Under IEEE arithmetic, multiplying
NaN or infinity by zero contributes NaN. With `Summation.fast`, optimizations
may assume finite operands and results, so NaN propagation is not guaranteed.

Params:
    F = explicit result type before `sumType` promotion. By default the
        result type is inferred from the observations.
    summation = algorithm for calculating sums (default: Summation.appropriate)
    G = weight conversion type, defaulting to `F` when supplied or
        inferred from the weights using `sumType` otherwise
Returns:
    The sum of observation-weight products, or zero for empty input.
    The result has type `sumType!F` or the inferred sum type.

See_also:
    $(MATHREF sum, Summation)
+/
template weightedSum(F, Summation summation = Summation.appropriate, G = F)
{
    import mir.math.common: fmamath;
    import mir.math.sum: sumType;
    import mir.ndslice.slice: isConvertibleToSlice;
    import std.traits: isIterable;

    /++
    Params:
        s = observations as an array or Mir slice
        w = weights with the same shape and slice kind as `s`. Multidimensional
            strided slices must also have matching strides.
    Returns:
        The sum of observation-weight products using the selected summation policy.
    +/
    @fmamath sumType!F weightedSum(SliceA, SliceB)(SliceA s, SliceB w)
        if (isConvertibleToSlice!SliceA && isConvertibleToSlice!SliceB)
    {
        import core.lifetime: move;

        alias H = typeof(return);
        enum mode = ResolveSummationType!(summation, SliceA, H);
        static if (mode == Summation.pairwise && canSumWeightedProducts!(H, G, SliceA, SliceB))
            return pairwiseWeighted!(H, G, false)(s, w);
        else
        {
            ProductSummator!(H, mode, G) products;
            products.put(s.move, w.move);
            return products.sum;
        }
    }

    /++
    Params:
        r = finite iterable of observations with implicit unit weights
    Returns:
        The sum of the observations, or zero for empty input.
    +/
    @fmamath sumType!F weightedSum(Range)(Range r)
        if (isIterable!Range)
    {
        import core.lifetime: move;

        alias H = typeof(return);
        ProductSummator!(H, ResolveSummationType!(summation, Range, H), G) products;
        products.put(r.move);
        return products.sum;
    }
}

/// ditto
template weightedSum(Summation summation = Summation.appropriate)
{
    import mir.math.common: fmamath;
    import mir.math.sum: sumType;
    import mir.ndslice.slice: isConvertibleToSlice;
    import std.traits: isIterable;

    /++
    Params:
        s = observations as an array or Mir slice
        w = weights with the same shape and slice kind as `s`. Multidimensional
            strided slices must also have matching strides.
    Returns:
        The sum of observation-weight products using the selected summation policy.
    +/
    @fmamath sumType!SliceA weightedSum(SliceA, SliceB)(SliceA s, SliceB w)
        if (isConvertibleToSlice!SliceA && isConvertibleToSlice!SliceB)
    {
        import core.lifetime: move;
        import mir.math.sum: sumType;

        alias F = typeof(return);
        return .weightedSum!(F, summation, sumType!SliceB)(s.move, w.move);
    }

    /++
    Params:
        r = finite iterable of observations with implicit unit weights
    Returns:
        The sum of the observations, or zero for empty input.
    +/
    @fmamath sumType!Range weightedSum(Range)(Range r)
        if (isIterable!Range)
    {
        import core.lifetime: move;

        alias F = typeof(return);
        return .weightedSum!(F, summation, F)(r.move);
    }
}

/// ditto
template weightedSum(F, string summation, G = F)
{
    mixin("alias weightedSum = .weightedSum!(F, Summation." ~ summation ~ ", G);");
}

/// ditto
template weightedSum(string summation)
{
    mixin("alias weightedSum = .weightedSum!(Summation." ~ summation ~ ");");
}

///
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.complex;
    import mir.math.common: approxEqual;
    import mir.ndslice.slice: sliced;
    import mir.test: should;
    alias C = Complex!double;

    weightedSum([1, 2, 3], [1, 2, 3]).should == (1 + 4 + 9);
    weightedSum([C(1, 3), C(2), C(3)], [1, 2, 3]).should == C((1 + 4 + 9), 3);

    weightedSum!float([0, 1, 2, 3, 4, 5].sliced(3, 2), [1, 2, 3, 4, 5, 6].sliced(3, 2)).should == 70;

    static assert(is(typeof(weightedSum!float([1, 2, 3], [1, 2, 3])) == float));
}

/// Signed weights contribute algebraically; zero weights do not filter NaNs.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import std.math: isNaN;
    assert(weightedSum([2.0, 8.0], [-1.0, 2.0]) == 14);
    assert(weightedSum([2.0, 8.0], [0.0, 0.0]) == 0);
    assert(weightedSum([double.nan, 8.0], [0.0, 1.0]).isNaN);
}

// Optimized batch multiplication must not fold NaN * 0 or infinity * 0 to zero.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import std.meta: AliasSeq;
    import std.math: isNaN;
    static foreach (T; AliasSeq!(float, double, real))
        static foreach (mode; [Summation.naive, Summation.pairwise])
        {
            assert(wsum!(T, mode)([T.nan, T(8)], [T(0), T(1)]).isNaN);
            assert(wsum!(T, mode)([T.infinity, T(8)], [T(0), T(1)]).isNaN);
        }
}

// A strided vector with a partial block must convert observations and
// weights separately before multiplying, just like scalar insertion.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;

    float[134] data;
    int[134] weights;
    auto x = data[].sliced(67, 2).universal.transposed[0];
    auto w = weights[].sliced(67, 2).universal.transposed[1];
    ProductSummator!(double, Summation.pairwise, int) reference;
    foreach (i; 0 .. x.length)
    {
        x[i] = i % 3 == 0 ? 0x1p54f : i % 3 == 1 ? 1 : -0x1p54f;
        w[i] = i % 2 ? 3 : -1;
        reference.put(x[i], w[i]);
    }
    assert(weightedSum!(double, Summation.pairwise, int)(x, w) is reference.sum);

    // Isolate one product in a full block. Multiplication in float would
    // round down to 50_331_644 before conversion to double.
    data[] = 0;
    x[1] = 16_777_215f;
    assert(weightedSum!(double, Summation.pairwise, int)(x, w) == 50_331_645);
}

/// If weights are not provided, then behaves like sum
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.complex;
    import mir.ndslice.slice: sliced;
    import mir.test: should;
    alias C = Complex!double;

    weightedSum([1.0, 2, 3]).should == 6;
    weightedSum([C(1, 3), C(2), C(3)]).should == C(6, 3);

    weightedSum!float([0, 1, 2, 3, 4, 5].sliced(3, 2)).should == 15;

    static assert(is(typeof(weightedSum!float([1, 2, 3])) == float));
}

/// Weighted sum of vector
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: iota, map;
    import mir.test: should;

    auto x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
              2.0, 7.5, 5.0, 1.0, 1.5, 0.0].sliced;
    auto w = iota([12], 1);

    x.weightedSum.should == 29.25;
    x.weightedSum(w).should == 203;
}

/// Weighted sum of matrix
version(mir_stat_test)
@safe pure
unittest
{
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: iota;
    import mir.test: should;

    auto x = [
        [0.0, 1.0, 1.5, 2.0, 3.5, 4.25],
        [2.0, 7.5, 5.0, 1.0, 1.5, 0.0]
    ].fuse;
    auto w = iota([2, 6], 1);

    x.weightedSum.should == 29.25;
    x.weightedSum(w).should == 203;
}

/// Column sum of matrix.
/// The mapped result is lazy; see the $(MREF mir,stat,descriptive,univariate)
/// overview for storing results in allocated or caller-provided memory.
version(mir_stat_test)
@safe pure
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual;
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.topology: alongDim, byDim, iota, map, universal;

    auto x = [
        [0.0, 1.0, 1.5, 2.0, 3.5, 4.25],
        [2.0, 7.5, 5.0, 1.0, 1.5, 0.0]
    ].fuse;
    auto w = iota([2], 1).universal;
    auto result = [4, 16, 11.5, 4, 6.5, 4.25];

    // Apply the same row weights to each column separately.
    assert(x.byDim!1.map!(a => a.weightedSum(w)).all!approxEqual(result));
    assert(x.alongDim!0.map!(a => a.weightedSum(w)).all!approxEqual(result));
}

/// Can also set algorithm or output type
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: repeat, universal;
    import mir.test: should;

    //Set sum algorithm (also for weights) or output type

    auto a = [1, 1e100, 1, -1e100].sliced;

    auto x = a * 10_000;
    auto w1 = [1, 1, 1, 1].sliced;
    auto w2 = [0.25, 0.25, 0.25, 0.25].sliced;

    x.weightedSum!"kbn"(w1).should == 20_000;
    x.weightedSum!"kbn"(w2).should == 20_000 / 4;
    x.weightedSum!"kb2"(w1).should == 20_000;
    x.weightedSum!"precise"(w1).should == 20_000;
    x.weightedSum!(double, "precise")(w1).should == 20_000;

    auto y = uint.max.repeat(3);
    y.weightedSum!ulong([1, 1, 1].sliced.universal).should == 12884901885;
}

/++
wsum works for complex numbers and other user-defined types
+/
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.complex;
    import mir.ndslice.slice: sliced;
    import mir.test: should;
    alias C = Complex!double;

    auto x = [C(1.0, 2), C(2, 3), C(3, 4), C(4, 5)].sliced;
    auto w = [1, 2, 3, 4].sliced;
    x.wsum(w).should == C(30, 40);
}

/// Compute weighted sum tensors along specified dimention of tensors
version(mir_stat_test)
@safe pure
unittest
{
    import mir.ndslice.fuse: fuse;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: alongDim, as, iota, map, universal;
    /++
      [[0,1,2],
       [3,4,5]]
     +/
    auto x = [
        [0, 1, 2],
        [3, 4, 5]
    ].fuse.as!double;
    auto w = [
        [1, 2, 3],
        [4, 5, 6]
    ].fuse;
    auto w1 = [1, 2].sliced.universal;
    auto w2 = [1, 2, 3].sliced;

    assert(x.weightedSum(w) == 70);

    auto m0 = [(0 + 6), (1 + 8), (2 + 10)];
    assert(x.alongDim!0.map!(a => a.weightedSum(w1)) == m0);
    assert(x.alongDim!(-2).map!(a => a.weightedSum(w1)) == m0);

    auto m1 = [(0 + 2 + 6), (3 + 8 + 15)];
    assert(x.alongDim!1.map!(a => a.weightedSum(w2)) == m1);
    assert(x.alongDim!(-1).map!(a => a.weightedSum(w2)) == m1);
}

// test chaining
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.test: should;
    [1.0, 2, 3, 4].wsum.should == 10;
}

// additional alongDim tests
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.math.sum: sumType;
    import mir.ndslice.topology: iota, alongDim, map;

    auto x = iota([2, 2], 1);
    auto w = iota([2], 2);
    auto y = x.alongDim!1.map!(a => a.wsum(w));
    static assert(is(sumType!(typeof(y)) == long));
}

// @nogc test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;

    static immutable x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
                          2.0, 7.5, 5.0, 1.0, 1.5, 0.0];
    static immutable w = [1.0, 2, 3,  4,  5,  6,
                            7, 8, 9, 10, 11, 12];

    x.wsum.should == 29.25;
    x.wsum(w).should == 203.0;
}

// Batch products use accumulator operand types, just as scalar insertion does.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.univariate.means: wmean, WMeanAccumulator, AssumeWeights;
    static foreach (method; [Summation.naive, Summation.pairwise])
    {{
        int[] values = [50_000, 50_000];
        int[] weights = [50_000, 50_000];
        assert(wsum!(double, method)(values, weights) == 5_000_000_000.0);
        assert((wmean!(double, method, AssumeWeights.primary, double, method)(values, weights)) == 50_000);

        static foreach (assumption; [AssumeWeights.primary, AssumeWeights.sumToOne])
        {{
            WMeanAccumulator!(double, method, assumption) batch, scalar;
            batch.put(values, weights);
            foreach (i; 0 .. values.length)
                scalar.put(values[i], weights[i]);
            assert(batch.wsum == scalar.wsum);
            assert(batch.wmean == scalar.wmean);
        }}

        // The inputs are finite floats, but their product exceeds float.max.
        float[] large = [1e20f];
        ProductSummator!(double, method) batchSum, scalarSum;
        batchSum.put(large, large);
        scalarSum.put(large[0], large[0]);
        assert(batchSum.sum == scalarSum.sum);
        assert(batchSum.sum > 0.999e40 && batchSum.sum < 1.001e40);

        static foreach (assumption; [AssumeWeights.primary, AssumeWeights.sumToOne])
        {{
            WMeanAccumulator!(double, method, assumption) batch, scalar;
            batch.put(large, large);
            scalar.put(large[0], large[0]);
            assert(batch.wsum == scalar.wsum);
            assert(batch.wmean == scalar.wmean);
        }}
    }}
}

// Slice-convertible operands may independently be arrays or existing slices.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice : sliced;

    const double[3] values = [1, 2, 4];
    immutable double[3] weights = [2, 1, 3];
    assert(wsum(values[], weights[].sliced) == 16);
    assert(wsum(values[].sliced, weights[]) == 16);
    assert(wsum!float(values[], weights[].sliced) == 16f);
    static assert(is(typeof(wsum!float(values[].sliced, weights[])) == float));

    ProductSummator!(double, Summation.pairwise) a, b;
    a.put(values[], weights[].sliced);
    b.put(values[].sliced, weights[]);
    assert(a.sum == 16 && b.sum == 16);
    a.put(values[0 .. 0], weights[0 .. 0].sliced);
    b.put(values[0 .. 0].sliced, weights[0 .. 0]);
    assert(a.sum == 16 && b.sum == 16);
    assert(wsum(values[0 .. 0], weights[0 .. 0].sliced) == 0);

    // Conversions still precede multiplication in the mixed-input adapter.
    int[1] large = [50_000];
    assert(wsum!double(large[], large[].sliced) == 2_500_000_000.0);
    assert(wsum!double(large[].sliced, large[]) == 2_500_000_000.0);
}

// Mixed input forms retain the slice length check.
version(mir_stat_test)
unittest
{
    import core.exception : AssertError;
    import std.exception : assertThrown;
    import mir.ndslice.slice : sliced;

    double[2] values = [1, 2];
    double[1] weights = [1];
    // Contracts are deliberately disabled by the release test configuration.
    debug
    {
        assertThrown!AssertError(wsum(values[], weights[].sliced));
        assertThrown!AssertError(wsum(values[].sliced, weights[]));
    }
}

/// Short alias for $(LREF weightedSum).
alias wsum = weightedSum;

/++
Writes inclusive cumulative sums into caller-provided storage.

For values `[2, 3, 1]`, writes `[2, 5, 6]`. Each output includes the current
input. Empty input writes nothing. Input and destination must be one-dimensional
arrays or Mir slices with equal lengths; strided slices are supported. Traversal
follows logical index order. No output storage is allocated.

By default the accumulator type follows `mir.math.sum.sumType` for the input;
`F` selects that type explicitly using the same promotion rules. Each prefix is
converted to the destination element type only when written. The summation
option is resolved as for ordinary sums, but observations are inserted one at
a time. Results need not match repeatedly invoking a bulk sum on each prefix,
whose grouping may differ.

The overload taking `ref Summator` continues the supplied state, including its
compensation. Use it to process successive chunks without discarding low-order
corrections. An empty chunk leaves the state unchanged. Do not resume from only
the rounded final prefix when compensation matters.

The destination may be disjoint from the input or refer to exactly the same
logical elements in the same order. Other overlapping layouts are unsupported.
Input elements must not change independently during the call.

Params:
    F = accumulator element type before ordinary sum promotion
    summation = summation algorithm; defaults to `Summation.appropriate`
    values = observations in accumulation order
    destination = writable output with one element per input
    accumulator = persistent summation state for chunked processing
+/
void cumulativeSumInto(F, Summation summation = Summation.appropriate, Values, Destination)(
    scope auto ref Values values, scope auto ref Destination destination)
    if ((isConvertibleToSlice!Destination || isStaticArray!Destination) &&
        (isConvertibleToSlice!Values || isStaticArray!Values))
{
    import mir.math.sum: sumType;
    alias T = sumType!F;
    Summator!(T, ResolveSummationType!(summation, Values, T)) accumulator;
    cumulativeSumInto(values, destination, accumulator);
}

/// ditto
void cumulativeSumInto(Summation summation = Summation.appropriate, Values, Destination)(
    scope auto ref Values values, scope auto ref Destination destination)
    if ((isConvertibleToSlice!Destination || isStaticArray!Destination) &&
        (isConvertibleToSlice!Values || isStaticArray!Values))
{
    import mir.math.sum: sumType;
    cumulativeSumInto!(sumType!Values, summation)(values, destination);
}

/// ditto
void cumulativeSumInto(Values, Destination, T, Summation summation)(
    scope auto ref Values values, scope auto ref Destination destination,
    ref Summator!(T, summation) accumulator)
    if ((isConvertibleToSlice!Destination || isStaticArray!Destination) &&
        (isConvertibleToSlice!Values || isStaticArray!Values))
{
    import mir.ndslice.slice: toSlice;
    scope auto output = destination.toSlice;
    scope auto input = values.toSlice;
    static assert(typeof(output).N == 1 && typeof(input).N == 1,
        "cumulativeSumInto requires one-dimensional input and output");
    assert(output.length == input.length, "cumulativeSumInto: lengths must match");
    foreach (i; 0 .. input.length)
    {
        accumulator.put(cast(T) input[i]);
        output[i] = accumulator.sum;
    }
}

/// Inclusive sums use the caller's output storage, including in-place output.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    int[3] values = [2, 3, 1], output;
    cumulativeSumInto(values, output);
    assert(output == [2, 5, 6]);
    assert(values == [2, 3, 1]);
    cumulativeSumInto(values, values);
    assert(values == [2, 5, 6]);
}

/++
Writes inclusive cumulative observation-weight products into caller storage.

For values `[2, 3, 1]` and weights `[1, 2, 4]`, writes `[2, 8, 12]`.
There is no division by total weight. For cumulative weights themselves,
use `cumulativeSumInto(weights, destination)` instead.

Weights have the same meaning as for $(LREF weightedSum): signed weights are allowed,
and no finite/nonnegative validation is performed. Zero weights do not exclude
observations. As with `weightedSum`, `Summation.fast` does not guarantee NaN propagation.

Input, weights, and destination must be one-dimensional arrays or Mir slices
with equal lengths. Strided slices are supported. Each product is inserted into
$(REF ProductSummator, mir, stat, summation) in logical index order, then its current weighted sum is written.
The destination element type does not determine accumulator precision.

The inferred overload uses ordinary sum promotion separately for observations
and weights. With explicit `F`, the weight type `G` defaults to `F`, as in
$(LREF weightedSum). The overload taking a caller-owned accumulator retains all state
between chunks. Empty input writes nothing and leaves supplied state unchanged.

No output storage is allocated. The destination may be disjoint from either
input or coincide with its exact logical elements in the same order. Shifted or
otherwise differing overlapping layouts are unsupported. Both operands are
read before writing each result. Output conversion follows normal assignment
rules; no overflow checking is added.

Params:
    F = accumulator type before ordinary sum promotion
    summation = summation algorithm; defaults to `Summation.appropriate`
    G = weight conversion type; defaults to `F` with explicit type arguments
    values = observations
    weights = algebraic multipliers
    destination = writable output with one element per observation
    accumulator = persistent weighted-sum state for chunked processing
+/
void weightedCumulativeSumInto(F, Summation summation = Summation.appropriate, G = F,
    Values, Weights, Destination)(scope auto ref Values values,
    scope auto ref Weights weights, scope auto ref Destination destination)
    if ((isConvertibleToSlice!Destination || isStaticArray!Destination) &&
        (isConvertibleToSlice!Values || isStaticArray!Values) &&
        (isConvertibleToSlice!Weights || isStaticArray!Weights))
{
    import mir.math.sum: sumType;
    alias T = sumType!F;
    ProductSummator!(T, ResolveSummationType!(summation, Values, T), G) accumulator;
    weightedCumulativeSumInto(values, weights, destination, accumulator);
}

/// ditto
void weightedCumulativeSumInto(Summation summation = Summation.appropriate,
    Values, Weights, Destination)(scope auto ref Values values,
    scope auto ref Weights weights, scope auto ref Destination destination)
    if ((isConvertibleToSlice!Destination || isStaticArray!Destination) &&
        (isConvertibleToSlice!Values || isStaticArray!Values) &&
        (isConvertibleToSlice!Weights || isStaticArray!Weights))
{
    import mir.math.sum: sumType;
    weightedCumulativeSumInto!(sumType!Values, summation, sumType!Weights)(
        values, weights, destination);
}

/// ditto
void weightedCumulativeSumInto(Values, Weights, Destination, T, Summation summation, U)(
    scope auto ref Values values, scope auto ref Weights weights,
    scope auto ref Destination destination, ref ProductSummator!(T, summation, U) accumulator)
    if ((isConvertibleToSlice!Destination || isStaticArray!Destination) &&
        (isConvertibleToSlice!Values || isStaticArray!Values) &&
        (isConvertibleToSlice!Weights || isStaticArray!Weights))
{
    import mir.ndslice.slice: toSlice;
    scope auto output = destination.toSlice;
    scope auto input = values.toSlice;
    scope auto mass = weights.toSlice;
    static assert(typeof(output).N == 1 && typeof(input).N == 1 && typeof(mass).N == 1,
        "weightedCumulativeSumInto requires one-dimensional input and output");
    assert(output.length == input.length && input.length == mass.length,
        "weightedCumulativeSumInto: lengths must match");
    foreach (i; 0 .. input.length)
    {
        accumulator.put(cast(T) input[i], cast(U) mass[i]);
        output[i] = accumulator.sum;
    }
}

/// Inclusive weighted sums accumulate products without normalization.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    int[3] values = [2, 3, 1], weights = [1, 2, 4], output;
    weightedCumulativeSumInto(values, weights, output);
    assert(output == [2, 8, 12]);
    assert(values == [2, 3, 1] && weights == [1, 2, 4]);
}

// Shared regression: continue compensated state across chunks, including empty chunks.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    double[3] values = [0x1p54, 1.0, -0x1p54], weights = [1.0, 1, 1];
    double[3] whole, chunks, weighted;
    cumulativeSumInto!(double, Summation.kbn)(values, whole);
    Summator!(double, Summation.kbn) accumulator;
    cumulativeSumInto(values[0 .. 2], chunks[0 .. 2], accumulator);
    cumulativeSumInto(values[2 .. 2], chunks[2 .. 2], accumulator);
    cumulativeSumInto(values[2 .. $], chunks[2 .. $], accumulator);
    assert(chunks == whole && chunks[2] == 1);
    ProductSummator!(double, Summation.kbn) weightedState;
    weightedCumulativeSumInto(values[0 .. 2], weights[0 .. 2], weighted[0 .. 2], weightedState);
    weightedCumulativeSumInto(values[2 .. $], weights[2 .. $], weighted[2 .. $], weightedState);
    assert(weighted == whole && weightedState.sum == 1);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    import std.math: isNaN;
    double[6] values = [2, -99, 3, -99, 1, -99];
    double[6] weights = [1, -99, -2, -99, 4, -99];
    double[6] output;
    output[] = -99;
    weightedCumulativeSumInto(values[].sliced.stride(2),
        weights[].sliced.stride(2), output[].sliced.stride(2));
    assert(output == [2, -99, -4, -99, 0, -99]);
    weightedCumulativeSumInto(values[].sliced.stride(2),
        weights[].sliced.stride(2), weights[].sliced.stride(2));
    assert(weights == output);
    const double[2] special = [double.infinity, 1], zero = [0.0, 1];
    double[2] nonfinite;
    weightedCumulativeSumInto(special, zero, nonfinite);
    assert(isNaN(nonfinite[0]) && isNaN(nonfinite[1]));
    long[2] large = [int.max, 1], total;
    cumulativeSumInto(large, total);
    assert(total[1] == cast(long) int.max + 1);
}


// Check all concrete summation modes against scalar insertion, not bulk sums.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    const double[4] values = [0x1p54, 1.0, -0x1p54, 3.0];
    const float[4] weights = [1, 2, -1, 0];
    static foreach (algorithm; [Summation.naive, Summation.fast, Summation.pairwise,
        Summation.kahan, Summation.kbn, Summation.kb2, Summation.precise,
        Summation.decimal])
    {{
        double[4] ordinary, weighted;
        cumulativeSumInto!algorithm(values, ordinary);
        weightedCumulativeSumInto!(double, algorithm, float)(values, weights, weighted);
        Summator!(double, algorithm) reference;
        ProductSummator!(double, algorithm, float) weightedReference;
        foreach (i; 0 .. values.length)
        {
            reference.put(values[i]);
            weightedReference.put(values[i], weights[i]);
            assert(ordinary[i] == reference.sum && weighted[i] == weightedReference.sum);
        }
    }}
    // Explicitly retain fractional products when observations are integral.
    int[2] integers = [3, 4];
    double[2] fractions = [0.5, 0.25], output;
    weightedCumulativeSumInto!double(integers, fractions, output);
    assert(output == [1.5, 2.5]);
    float[4] rounded;
    cumulativeSumInto!(double, Summation.kbn)(values, rounded);
    assert(rounded[2] == 1 && rounded[3] == 4);
}

// Length errors must be detected before modifying output or persistent state.
version(mir_stat_test)
@system unittest
{
    import core.exception: AssertError;
    import std.exception: assertThrown;
    double[2] values = [2, 3], weights = [1, 1], output = [-1, -1];
    Summator!(double, Summation.kbn) state;
    state.put(7);
    assertThrown!AssertError(cumulativeSumInto(values, output[0 .. 1], state));
    assert(output == [-1, -1] && state.sum == 7);
    ProductSummator!(double, Summation.kbn) weightedState;
    weightedState.put(7);
    assertThrown!AssertError(weightedCumulativeSumInto(values, weights[0 .. 1], output, weightedState));
    assert(output == [-1, -1] && weightedState.sum == 7);
    weightedCumulativeSumInto(values[0 .. 0], weights[0 .. 0], output[0 .. 0], weightedState);
    assert(weightedState.sum == 7);
}


// A mapped input can read and normalize the same field receiving each prefix.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map, vmap;
    struct Entry { real mass; int sentinel; }
    struct Normalize
    {
        real divisor;
        this(real divisor) @safe pure nothrow @nogc { this.divisor = divisor; }
        real opCall(real value) const @safe pure nothrow @nogc
        {
            return value / divisor;
        }
    }
    Entry[3] entries = [Entry(1, 10), Entry(2, 20), Entry(3, 30)];
    auto masses = entries[].sliced.map!"a.mass";
    auto normalized = masses.vmap(Normalize(2));
    Summator!(real, Summation.kahan) state;
    cumulativeSumInto(normalized, masses, state);
    assert(entries == [Entry(0.5, 10), Entry(1.5, 20), Entry(3, 30)]);
    assert(state.sum == 3);
}
