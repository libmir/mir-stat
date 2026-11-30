/++
Factories for histograms with reference-counted count storage.

Use $(LREF rchistogram) for counts or per-bin accumulator cells,
$(LREF rcRelativeFrequencyHistogram) for normalized counts, and
$(LREF rcpercentogram) for quantile-based bins. Weighted variants take
observations before weights. $(LREF rcQuantileAxis) prepares reusable boundaries,
and $(LREF rcMarginal) projects joint counts onto selected axes.

Count storage is released automatically when its last owner is destroyed.
Copies share their backing counts; allocating counts does not take ownership
of borrowed axis boundaries. See $(MREF mir, stat, descriptive, histogram, api)
for argument conventions and the corresponding GC and custom-allocation APIs.

Bin-count rules are supplied as template aliases, such as functions or function
templates. Runtime callbacks that capture local variables are not supported.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2026 Mir Stat Authors.

Macros:
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
MATHREF = $(REF_ALTTEXT $(TT $2), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(REF_ALTTEXT $(TT $2), $2, mir, ndslice, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))
+/

module mir.stat.descriptive.histogram.api.rc;

private import mir.stat.descriptive.weighting: WeightInterpretation;

version(mir_stat_test) private import std.typecons: tuple;

// Automatic weighted-percentogram resolution policy.
public import mir.stat.descriptive.histogram.api.factory: WeightedBinCountBasis;

private import mir.stat.descriptive.univariate: WeightedQuantileAlgo, QuantileAlgo;
private import mir.stat.descriptive.histogram.axis: isQuantileAxis;

// Joint numeric batches preserve pairing, numeric types, and axis lifetimes.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testJointNumericFactories;
    testJointNumericFactories!(rchistogram, rcWeightedHistogram)();
    testJointNumericFactories!(rcRelativeFrequencyHistogram, rcWeightedRelativeFrequencyHistogram)();
}

// Arrays preserve counting, counter selection, and observation/axis lifetimes.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testArrayHistogramFactories;
    testArrayHistogramFactories!(rchistogram, rcRelativeFrequencyHistogram)();
}

private import mir.stat.descriptive.histogram.api.factory: HistogramBatchFactory, HistogramBatchKind, isSampleCellSelection, isAdaptiveCountSelection;
private mixin HistogramBatchFactory!(allocateCells) batchImplementation;

// Exercise shared batch insertion checks with reference-counted cells.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testSampleFactories;
    testSampleFactories!(rchistogram, rcWeightedHistogram)();
}

import mir.ndslice.slice: Slice, SliceKind;
import mir.rc.array: RCI;
import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
import mir.stat.descriptive.histogram.axis: AxisOptions,
    inverseTransformMapping, hasInverseTransformMapping, isTransformFunction,
    TransformAxis, acceptsTransformedBreakFunction;
import mir.stat.descriptive.histogram.traits: isAxis, storageExtent, acceptsBreakFunction;

import mir.ndslice.allocation: mininitRcslice;
import mir.stat.descriptive.histogram.api.factory: HistogramFactory, NoAllocationContext;

private auto allocateRC(T)(ref NoAllocationContext context, size_t length)
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    static if (is(T == AdaptiveCounts!Initial, Initial))
    {
        import mir.stat.descriptive.histogram.internal.shared_counts: sharedCountSlice;
        return sharedCountSlice!Initial(length);
    }
    else
        return mininitRcslice!T(length);
}

private mixin HistogramFactory!allocateRC implementation;
private import mir.stat.descriptive.histogram.api.factory: AxisHistogramFactory, areHistogramAxes;
private auto allocateCells(T)(ref NoAllocationContext context, size_t length)
{
    import mir.ndslice.allocation: rcslice;
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    static if (is(T == AdaptiveCounts!Initial, Initial))
    {
        import mir.stat.descriptive.histogram.internal.shared_counts: sharedCountSlice;
        return sharedCountSlice!Initial(length);
    }
    else
        return rcslice!T(length);
}
private mixin AxisHistogramFactory!allocateCells axisImplementation;

// Retain the existing construction entry point.
auto rchistogramImplBasic(Data, Axis)(Data data, Axis axis)
{
    NoAllocationContext context;
    return implementation.factoryImplBasic(context, data, axis);
}

// Check rchistogramImplBasic
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.rc.array: RCI;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: AxisOptions, IntegralAxis;

    auto integralAxis = IntegralAxis!(double, AxisOptions())(5, 2.0);
    auto x = [2.0, 2.5, 3.0, 3.5].sliced;

    auto h = rchistogramImplBasic(x, integralAxis);
    assert(h.counts == [2, 2, 0, 0, 0]);
    static assert(is(typeof(h.counts) == Slice!(RCI!size_t)));
}

/++
Construct a histogram with reference-counted count storage.
For equal-width bins, use data.rchistogram!RegularAxis(n, low, high), where data
is a built-in array or Mir slice. Each observation increments its selected bin.
Counters default
to size_t. Counts start at zero before insertion, including enabled
underflow/overflow bins. Axis boundaries retain the caller's ownership policy.

Use AdaptiveCounts!() in place of an explicit counter type for unweighted counters
that widen together from the selected unsigned type to ulong.
Use AdaptiveCounts!ushort to start wider when larger counts are expected. Read numeric values through bins or
counts[index].count(); counts are not assignable numeric cells. Promotion
preserves saved proxies and views. Both state and buffers use RC ownership;
construction and insertion remain @nogc.

Supply an axis instance as `data.rchistogram(axis)`, or select an axis template:
$(UL
$(LI `data.rchistogram!RegularAxis(n, low, high)`)
$(LI `data.rchistogram!IntegralAxis(n, low)`)
$(LI `data.rchistogram!VariableAxis(boundaries)`)
$(LI `data.rchistogram!EnumAxis()` or `data.rchistogram!CategoryAxis()`)
$(LI `data.rchistogram!(TransformAxis, transform, inverse)(n, low, high)`))

Counters default to size_t, independently of the bin-count argument and axis.
A concrete axis type can replace the axis template. Explicit template arguments
select the counter type first and optionally the coordinate type second, for example
`rchistogram!(uint, double, RegularAxis)` or `rchistogram!uint(data, axis)`; axis options follow the axis (and transforms,
when supplied). A supported transform may omit its inverse. A bin-count rule
can replace the explicit bin count; see the examples below. Data may be an
ndslice of any rank; its elements are counted as one-dimensional observations.

To populate numeric joint counts, use rchistogram(x, y, xAxis, yAxis),
with one coordinate collection per explicit axis. Arrays and Mir slices must
have matching ranks and shapes; strided slices are paired by logical position.
An optional leading numeric template argument selects the counter type.

Supply only axis instances to allocate an empty one-dimensional or joint
histogram: rchistogram!Cell(axis, ...). Cell defaults to size_t. Numeric cells
start at zero; accumulator structs retain their default initialization.
No observations are inserted. Use putSample or putWeightedSample to accumulate
measurements in nonnumeric cells. Cell storage is reference-counted; borrowed
axis boundaries must still outlive the histogram and its views.

With an accumulator Cell type, rchistogram!Cell(samples, coordinates, axis)
populates cells from recorded measurements. Supply one coordinate collection
per axis, followed by explicit axis instances. Arrays, Mir slices, matching
shapes, and sample lifetime rules follow
$(REF histogram, mir, stat, descriptive, histogram, api, gc).
+/
template rchistogram(Options...)
{
    // Borrow lvalue handles without an extra RC copy. Pass arguments directly:
    // core.lifetime.forward can hide borrowed-memory escapes from DIP1000.
    auto rchistogram(Args...)(auto ref Args args)
    {
        NoAllocationContext context;
        static if (areHistogramAxes!Args)
        {
            static assert(Options.length <= 1, "Axis-only construction accepts one cell type");
            return axisImplementation.axisFactory!Options(context, args);
        }
        else static if (isSampleCellSelection!Options)
            return batchImplementation.batchFactory!(Options[0], HistogramBatchKind.samples)(context, args);
        else static if (Options.length)
            return implementation.factory!Options(context, args);
        else
            return implementation.factory(context, args);
    }
}

/// Construct two equal-width bins, then count additional observations.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.rc.array: RCI;
    import mir.stat.descriptive.histogram.axis: RegularAxis;

    auto data = [0.0, 1, 2, 3].sliced;
    auto h = data.rchistogram!RegularAxis(2u, 0.0, 4.0);
    assert(h.counts == [2u, 2]);
    static assert(is(typeof(h.counts.iterator) == RCI!size_t));
    h.put(0.5);
    assert(h.counts == [3u, 2]);
    h.put(3.5);
    assert(h.counts == [3u, 3]);
}

/++
Pass built-in static or dynamic arrays directly, including const observations.
Construction reads the observations and owns fresh counts; no conversion to a
Mir slice is needed at the call site.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    const double[4] values = [0, 1, 1, 3];
    auto fromStatic = values.rchistogram!RegularAxis(2u, 0.0, 4.0);
    auto fromDynamic = values[].rchistogram!RegularAxis(2u, 0.0, 4.0);
    assert(fromStatic.counts == [3, 1]);
    assert(fromDynamic.counts == fromStatic.counts);
}

/++
Pair coordinate collections elementwise to populate a joint histogram. Each
pair selects one bin; the first two pairs below both select (0, 1).
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    alias A = IntegralAxis!(int, AxisOptions());
    int[3] x = [0, 0, 1], y = [1, 1, 0];
    auto h = rchistogram(x, y, A(2, 0), A(2, 0));
    assert(h.counts[0, 1] == 2);
    assert(h.counts[1, 0] == 1);
    assert(h.counts[0, 0] == 0);
}

/// Supply an existing axis to reuse its bin boundaries when counting observations.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: regularAxis;
    double[4] observations = [0, 1, 1, 3];
    auto axis = regularAxis(2u, 0.0, 4.0);
    auto h = rchistogram(observations[].sliced, axis);
    assert(h.counts == [3, 1]);
}

// Compare axis-template construction, explicit axes, and a bin-count rule.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.allocation: rcslice;
    import mir.primitives: DeepElementType;
    import mir.stat.descriptive.histogram.axis: RegularAxis, regularAxis;
    import mir.stat.descriptive.histogram.breaks: sturges;

    static immutable a = [0.0, 1, 4, 5, 6, 9, 10, 13, 14];
    static immutable b = [3, 3, 3];
    static immutable c = [2, 2, 1, 2, 2];

    auto x = rcslice!double(a);
    auto result1 = rcslice!size_t(b);
    auto result2 = rcslice!size_t(c);

    auto h1 = x.rchistogram!RegularAxis(3u, 0.0, 15.0);
    assert(h1.counts == result1);
    static assert(is(h1.CountType == size_t));

    // Pass axis directly
    auto regularAxis2 = regularAxis(3u, 0.0, 15.0);
    auto h2 = x.rchistogram(regularAxis2);
    assert(h2.counts == result1);

    // Use function to calculate N_bin
    auto regularAxis3 = x.regularAxis!sturges(0.0, 15.0);
    auto h3 = rchistogram(x, regularAxis3);
    assert(h3.counts == result2);
}

/++
Adaptive counts avoid allocating wide counters for every bin when most bins
receive few observations. Select AdaptiveCounts!() to start small and widen when
needed; saved proxies and bin views continue to refer to the same counts.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import mir.ndslice.slice: sliced;
    alias A = IntegralAxis!(int, AxisOptions());
    int[255] values;
    auto h = values[].sliced.rchistogram!(AdaptiveCounts!())(A(2, 0));
    auto saved = h.counts[0];
    auto bins = h.bins;
    assert(saved.count() == 255);
    h.put(0); // Widen the count buffer from ubyte to ushort.
    assert(saved.count() == 256 && bins[0].count == 256);
    assert(bins[1].count == 0);
}

/++
Start with ushort when bins are expected to receive hundreds of observations.
This avoids the first promotion and copy, while still allowing counts to grow
beyond ushort.max. The initial type changes storage, not the ulong read type.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import mir.ndslice.slice: sliced;
    double[300] values;
    values[] = 0.5;
    auto h = values[].sliced.rchistogram!(AdaptiveCounts!ushort, RegularAxis)(2u, 0.0, 2.0);
    static assert(is(h.CountType == ulong));
    assert(h.bins[0].count == 300);
    h.put(1.5);
    assert(h.bins[1].count == 1);
}

// Shared factory coverage also checks the ownership-specific attributes.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testAdaptiveFactory;
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    alias A = IntegralAxis!(int, AxisOptions());
    testAdaptiveFactory!rchistogram();
    int[1] data;
    static assert(!__traits(compiles, rcWeightedHistogram!(AdaptiveCounts!())(data, data, A(2, 0))));
}

// Exercise shared empty-axis construction checks with reference-counted cells.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testAxisOnlyFactory;
    testAxisOnlyFactory!rchistogram();
}

// Cell destructors run only when the last owning histogram/view is released.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.allocation: rcslice;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    static struct Cell
    {
        size_t[] destroyed;
        ~this() @safe pure nothrow @nogc
        {
            if (destroyed.length) ++destroyed[0];
        }
    }
    auto destructionCount = rcslice!size_t(1);
    {
        auto h = rchistogram!Cell(IntegralAxis!(int, AxisOptions())(2, 0));
        foreach (ref cell; h.counts.field)
            cell.destroyed = destructionCount.lightScope.field;
        auto view = h.bins;
        h = typeof(h).init;
        assert(destructionCount[0] == 0);
        // The view retains the cells even after the histogram releases them.
        assert(view.length == 2);
    }
    assert(destructionCount[0] == 2);
}

/// Integral Axis example
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.allocation: rcslice;
    import mir.primitives: DeepElementType;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, integralAxis;
    import mir.stat.descriptive.histogram.breaks: sturges;

    static immutable a = [0.0, 0.5, 1, 1.5, 2];
    static immutable b = [2, 2, 1];
    static immutable c = [2, 2, 1, 0];

    auto x = rcslice!double(a);
    auto result1 = rcslice!size_t(b);
    auto result2 = rcslice!size_t(c);

    auto h1 = x.rchistogram!IntegralAxis(3u, 0.0);
    assert(h1.counts == result1);
    static assert(is(h1.CountType == size_t));

    // Pass axis directly
    auto iAxis = integralAxis(3u, 0.0);
    auto h2 = x.rchistogram(iAxis);
    assert(h2.counts == result1);

    // Use function to calculate N_bin
    auto iAxis2 = x.integralAxis!sturges(0.0);
    auto h3 = x.rchistogram(iAxis2);
    assert(h3.counts == result2);
}

/// Variable Axis example
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.allocation: rcslice;
    import mir.primitives: DeepElementType;
    import mir.stat.descriptive.histogram.axis: VariableAxis, variableAxis;

    static immutable a = [0.0, 0.5, 1, 1.5, 2];
    static immutable b = [0.0, 1, 2, 3];
    static immutable c = [2, 2, 1];

    auto x = rcslice!double(a);
    auto breaks = rcslice!double(b);
    auto result = rcslice!size_t(c);

    auto h1 = x.rchistogram!VariableAxis(breaks);
    assert(h1.counts == result);
    static assert(is(h1.CountType == size_t));

    // Pass axis directly
    auto vAxis = variableAxis(breaks);
    auto h2 = x.rchistogram(vAxis);
    assert(h2.counts == result);
}

/// Enum Axis example
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.allocation: rcslice;
    import mir.primitives: DeepElementType;
    import mir.stat.descriptive.histogram.axis: EnumAxis, enumAxis;

    enum Foo {
        A,
        B
    }

    static immutable a = [Foo.A, Foo.B, Foo.A, Foo.A, Foo.B];
    static immutable b = [3, 2];

    auto x = rcslice!Foo(a);
    auto result = rcslice!size_t(b);

    auto h1 = x.rchistogram!EnumAxis;
    assert(h1.counts == result);
    static assert(is(h1.CountType == size_t));

    // Pass axis directly
    auto eAxis = enumAxis!Foo;
    auto h2 = x.rchistogram(eAxis);
    assert(h2.counts == result);
}

/// Category Axis example
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.allocation: rcslice;
    import mir.primitives: DeepElementType;
    import mir.stat.descriptive.histogram.axis: CategoryAxis, categoryAxis;

    enum Foo {
        A,
        B
    }

    static immutable a = [Foo.A, Foo.B, Foo.A, Foo.A, Foo.B];
    static immutable b = ["A", "B", "A", "A", "B"];
    static immutable c = [3, 2];

    auto x = rcslice!Foo(a);
    auto y = rcslice!string(b);
    auto result = rcslice!size_t(c);

    auto h1 = x.rchistogram!CategoryAxis;
    assert(h1.counts == result);
    static assert(is(h1.CountType == size_t));

    // Can handle string inputs
    auto h2 = y.rchistogram!(size_t, Foo, CategoryAxis);
    assert(h2.counts == result);

    // Pass axis directly
    auto cAxis = categoryAxis!Foo();
    auto h3 = x.rchistogram(cAxis);
    assert(h3.counts == result);
}

/// Override the counter type and include underflow and overflow bins.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: AxisOptions, RegularAxis;

    alias Axis = RegularAxis!(double, AxisOptions(false, true, true));
    auto h = [-1.0, 0, 1, 2, 3, 4].sliced.rchistogram!(ulong, Axis)(2, 0.0, 4.0);
    assert(h.counts == [1UL, 2, 2, 1]);
    assert(h.underflow == 1 && h.overflow == 1);
    static assert(is(h.CountType == ulong));
}

/// Choose a regular-bin count using Sturges, retaining explicit bounds.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import mir.stat.descriptive.histogram.breaks: sturges;
    static immutable values = [0.0, 1, 4, 5, 6, 9, 10, 13, 14];
    auto data = values[].sliced;
    auto h = data.rchistogram!(RegularAxis, sturges)(0.0, 15.0);
    // Sturges selects five bins, each of width three.
    assert(h.axis[0].N_bin == 5);
    assert(h.counts == [2, 2, 1, 2, 2]);
}

/// Transform Axis example
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.common: log10;
    import mir.ndslice.allocation: rcslice;
    import mir.primitives: DeepElementType;
    import mir.stat.descriptive.histogram.axis: TransformAxis, transformAxis, inverseTransformMapping;
    import mir.stat.descriptive.histogram.breaks: sturges;


    static immutable a = [10.0 ^^ 2.0, 10.0 ^^ 2.5, 10.0 ^^ 5.0, 10.0 ^^ 11.5];
    static immutable b = [2, 1, 0, 1];
    static immutable c = [3, 0, 1];

    auto x = rcslice!double(a);
    auto result1 = rcslice!size_t(b);
    auto result2 = rcslice!size_t(c);

    auto h1 = x.rchistogram!(TransformAxis, log10, inverseTransformMapping!log10)(4u, 10.0 ^^ 2.0, 10.0 ^^ 12.0);
    assert(h1.counts == result1);
    static assert(is(h1.CountType == size_t));

    // Pass axis directly
    auto regularAxis2 = transformAxis!(log10, inverseTransformMapping!log10)(4u, 10.0 ^^ 2.0, 10.0 ^^ 12.0);
    auto h2 = x.rchistogram(regularAxis2);
    assert(h2.counts == result1);

    // Use function to calculate N_bin
    auto regularAxis3 = x.transformAxis!(log10, inverseTransformMapping!log10, sturges)(10.0 ^^ 2.0, 10.0 ^^ 12.0);
    auto h3 = x.rchistogram(regularAxis3);
    assert(h3.counts == result2);

    // Can also supply lambda
    auto h4 = x.rchistogram!(TransformAxis, a => log10(a), a => (10.0 ^^ a))(4u, 10.0 ^^ 2.0, 10.0 ^^ 12.0);
    assert(h4.counts == result1);

    // Or string lambda
    auto h5 = x.rchistogram!(TransformAxis, "log10(a)", "10.0 ^^ a")(4u, 10.0 ^^ 2.0, 10.0 ^^ 12.0);
    assert(h5.counts == result1);

    // For some functions, inverseTransform is not needed
    auto h6 = x.rchistogram!(TransformAxis, log10)(4u, 10.0 ^^ 2.0, 10.0 ^^ 12.0);
    assert(h6.counts == result1);
    static assert(is(h6.CountType == size_t));

    // Pass axis directly without inverseTransform
    auto regularAxis4 = transformAxis!log10(4u, 10.0 ^^ 2.0, 10.0 ^^ 12.0);
    auto h7 = x.rchistogram(regularAxis4);
    assert(h7.counts == result1);

    // Same, but use function to calculate N_bin
    auto regularAxis5 = x.transformAxis!(log10, sturges)(10.0 ^^ 2.0, 10.0 ^^ 12.0);
    auto h8 = x.rchistogram(regularAxis5);
    assert(h8.counts == result2);

}

// A locally evaluated capturing rule need not allocate a GC closure. Keep
// observations in static storage to test the factory rather than array setup.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;

    static immutable double[8] values = [0, 1, 2, 3, 4, 5, 6, 7];
    auto data = values[].sliced;
    size_t observationsPerBin = 2;
    // scope prevents the captured setting from requiring a GC closure.
    scope auto rule = (typeof(data) observations) => observations.length / observationsPerBin;
    auto first = data.rchistogram!RegularAxis(rule(data), 0.0, 8.0);
    assert(first.axis[0].N_bin == 4);
    foreach (i; 0 .. 4)
        assert(first.counts[i] == 2);

    // Changing the captured setting affects the next evaluation, not the
    // histogram already built from the previous result.
    observationsPerBin = 4;
    auto second = data.rchistogram!RegularAxis(rule(data), 0.0, 8.0);
    assert(second.axis[0].N_bin == 2);
    assert(second.counts[0] == 4 && second.counts[1] == 4);
    assert(first.axis[0].N_bin == 4 && first.counts[0] == 2);
}

/// Choose logarithmic bins using a rule evaluated in logarithmic coordinates.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.math.common: log2, exp2;
    import mir.stat.descriptive.histogram.axis: TransformAxis;
    import mir.stat.descriptive.histogram.breaks: freedmanDiaconis;
    auto data = [1.0, 2, 4, 8, 16, 32, 64, 128, 256].sliced;

    // The rule sees [0, 1, ..., 8], choosing three bins in log2 space.
    // Bounds and inserted values are still in the original units.
    auto h = data.rchistogram!(TransformAxis, log2, freedmanDiaconis)(1.0, 512.0);
    assert(h.counts == [3, 3, 3]);
    assert(h.axis[0].bin(0).low == 1 && h.axis[0].bin(0).high == 8);

    // An explicit inverse produces the same histogram.
    auto explicitInverse = data.rchistogram!(TransformAxis, log2, exp2,
        freedmanDiaconis)(1.0, 512.0);
    assert(explicitInverse.counts == h.counts);
}

/// Supply a custom rule and override count types and axis options.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    static size_t threePerBin(S)(S data)
    {
        import mir.primitives: elementCount;
        const n = data.elementCount;
        return n / 3 + (n % 3 != 0);
    }
    static immutable values = [0.0, 1, 4, 5, 6, 9, 10, 13, 14];
    auto data = values[].sliced;
    enum options = AxisOptions(false, true, true);
    auto h = data.rchistogram!(ulong, double, RegularAxis, threePerBin, options)(0.0, 15.0);
    // Nine observations give three ordinary bins. End bins are stored too.
    static assert(is(h.CountType == ulong));
    assert(h.counts == [0, 3, 3, 3, 0]);
    assert(h.underflow == 0 && h.overflow == 0);
}

/// Evaluate a rule using runtime settings before constructing the histogram.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;

    auto data = [1.0, 2, 3, 4, 5, 6, 7, 8, 9].sliced;
    size_t observationsPerBin = 3; // A positive runtime setting.
    auto rule = (typeof(data) values) => values.length / observationsPerBin +
        (values.length % observationsPerBin != 0);

    // Evaluate the capturing rule ourselves, then pass its result as a count.
    const n = rule(data);
    auto h = data.rchistogram!RegularAxis(n, 0.0, 12.0);
    assert(h.axis[0].N_bin == 3);
    // The rule selects the number of equal-width bins, not their occupancy.
    assert(h.counts == [3, 4, 2]);
}

/// Build a relative frequency accumulator sharing the histogram's reference-counted counts.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;

    auto h = [0.0, 1, 2, 3].sliced.rchistogram!RegularAxis(2u, 0.0, 4.0);
    auto f = RelativeFrequencyAccumulator!(typeof(h.counts), typeof(h.axis[0]))(
        h.counts, h.axis[0]);
    assert(f.total == 4);
    // Make subsequent updates through f so its total stays synchronized.
    f.put(1.0);
    assert(f.total == 5);
    assert(h.counts == [3u, 2]); // The count storage is shared.
}

/// Compute quantile boundaries first to construct a percentogram's counts.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: rcquantile;
    import mir.stat.descriptive.histogram.axis: VariableAxis;
    import std.math: nextUp;

    auto data = [0.0, 1, 2, 3, 4, 8, 12, 16].sliced;
    // Probabilities can be selected at runtime; here each interval spans 25%.
    auto probabilities = [0.0, 0.25, 0.5, 0.75, 1.0].sliced;
    // Rcquantile returns owning boundaries; the histogram retains that ownership.
    auto boundaries = data.rcquantile(probabilities);
    assert(boundaries == [0.0, 1.75, 3.5, 9.0, 16.0]);

    // VariableAxis uses [low, high) bins by default. Extend the last boundary
    // by one representable step so the sample maximum belongs to the last bin.
    boundaries[$ - 1] = nextUp(boundaries[$ - 1]);
    auto h = data.rchistogram!VariableAxis(boundaries);
    assert(h.counts == [2, 2, 2, 2]);

    // These bins have unequal widths. For a percentogram, plot probability
    // divided by width as height, so each bar's AREA represents probability.
    // Ties can produce repeated quantiles: combine those boundaries before
    // constructing VariableAxis, which requires strictly increasing edges.
    // With ties or other sample sizes, equal probabilities need not yield
    // exactly equal observed counts.
}

/++
Allocate mean-latency bins before requests arrive. Temperature selects a bin;
response time updates its mean. Reference-counted storage owns the cells and
keeps them alive while histogram copies or bin views still reference them.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.sum: Summation;
    import mir.stat.descriptive.univariate: MeanAccumulator;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    alias Cell = MeanAccumulator!(double, Summation.pairwise);
    auto temperature = RegularAxis!(double, AxisOptions())(2, 20.0, 60.0);
    auto timings = rchistogram!Cell(temperature);
    assert(timings.counts[0].count == 0);
    timings.putSample(100.0, 25.0);
    timings.putSample(200.0, 35.0);
    assert(timings.bins.front.value.mean == 150.0);
}

/++
Populate accumulator cells from Mir slices with
`rchistogram!Cell(samples, coordinates, axis)`. Corresponding elements form one
observation: the coordinate selects the bin, and the sample updates its cell.

For example, compare average request latency across temperature bands. Each
latency measurement has a corresponding temperature. Temperatures select the
intervals [20, 40) and [40, 60); MeanAccumulator cells summarize the latencies.
The first bin averages 100 and 200 to give 150, while the second contains only
the measurement 400. Cell storage is reference-counted.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.univariate: MeanAccumulator;
    import mir.math.sum: Summation;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    double[3] latency = [100, 200, 400];
    double[3] temperature = [25, 35, 45];
    auto timings = rchistogram!(MeanAccumulator!(double, Summation.pairwise))(
        latency[].sliced, temperature[].sliced,
        RegularAxis!(double, AxisOptions())(2, 20, 60));
    assert(timings.bins[0].value.count == 2);
    assert(timings.bins[0].value.mean == 150);
    assert(timings.bins[1].value.mean == 400);
}


// The result owns counts independently of the factory's local observations.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;

    static auto makeOwned() @safe pure nothrow @nogc
    {
        double[4] values = [0, 1, 2, 3];
        return values[].sliced.rchistogram!RegularAxis(2u, 0.0, 4.0);
    }
    auto h = makeOwned();
    assert(h.counts == [2, 2]);
    static void update(H)(ref H value) @safe pure nothrow @nogc
    {
        value.put(0.5);
    }
    update(h);
    assert(h.counts == [3, 2]);
}

/++
Construct a relative-frequency accumulator with reference-counted count storage.
Accepts the numeric-count forms and axis options of $(LREF rchistogram).
Pass observations as a built-in array or Mir slice to populate a one-axis
histogram. Supply one coordinate collection per explicit axis to populate joint
counts, or only axis instances to allocate empty counts. The argument order
and shape requirements follow the underlying histogram factory.
Accumulator-valued cells, such as MeanAccumulator, are not supported: relative
frequencies require numeric counts that can be summed and normalized.
The total is calculated from the stored counts, including enabled underflow
and overflow bins. Out-of-range observations follow the underlying histogram
factory's axis rules. This scans the bins once without allocating another count
buffer. Axis ownership is unchanged.
Counter types must accommodate both each bin and the total.
Use relativeFrequency!(double, Normalization.ordinary) to exclude underflow and
overflow counts from the denominator; total continues to include those counts.
The result provides relativeFrequency and relativeFrequencyBins, plus cumulative
relative-frequency accessors for one-dimensional histograms. Numeric axes with
supported bin geometry also provide density and densityBins. Updates through
put and putWeighted keep the total synchronized.
A zero normalization total produces NaN relative frequencies.

Select AdaptiveCounts!() (or AdaptiveCounts!ushort, !uint, or !ulong) in place
of a fixed counter type for automatically widening unweighted counts. Counts use
RC ownership; the total remains ulong and must fit in that type. Weighted
insertion and merging are unavailable for adaptive counts.
+/
template rcRelativeFrequencyHistogram(Options...)
{
    auto rcRelativeFrequencyHistogram(Args...)(auto ref Args args)
    {
        import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
        import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
        auto h = rchistogram!Options(args);
        static if (is(typeof(h) == HistogramAccumulator!Types, Types...))
            return RelativeFrequencyAccumulator!Types(h.counts, h.axis);
    }
}

/// Construct relative frequencies directly and keep the total updated.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    double[4] values = [0, 1, 1, 3];
    auto f = values[].sliced.rcRelativeFrequencyHistogram!RegularAxis(2u, 0.0, 4.0);
    assert(f.total == 4);
    assert(f.relativeFrequency(0) == 0.75);
    f.put(3.5);
    assert(f.total == 5);
    assert(f.relativeFrequency(1) == 0.4);
}


/// Use your own quantile boundaries for percentogram densities.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: rcquantile;
    import mir.stat.descriptive.histogram.axis: VariableAxis;
    import std.math: nextUp;

    double[8] values = [0, 1, 2, 3, 4, 8, 12, 16];
    double[5] levels = [0, 0.25, 0.5, 0.75, 1];
    // Replace this calculation with your preferred quantiles or supplied edges.
    auto boundaries = values[].sliced.rcquantile(levels[].sliced);
    assert(boundaries == [0.0, 1.75, 3.5, 9.0, 16.0]);
    // Combine duplicate quantiles first if the data contain ties.
    // Include the maximum in the final left-closed, right-open bin.
    boundaries[$ - 1] = nextUp(boundaries[$ - 1]);
    auto f = values[].sliced.rcRelativeFrequencyHistogram!VariableAxis(boundaries);
    assert(f.counts == [2, 2, 2, 2]);
    assert(f.total == 8);
    assert(f.relativeFrequency(0) == 0.25);
    assert(f.density(0) == 0.25 / 1.75);
    // Density is the bar height: width times height is probability.
    f.put(1.0);
    assert(f.total == 9 && f.counts[0] == 3);
    // Updates change counts and normalization, but retain the original edges.
}

/// Use adaptive counts when collecting an unknown number of observations.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    double[4] values = [0, 1, 2, 3];
    auto f = values[].sliced.rcRelativeFrequencyHistogram!(AdaptiveCounts!(), RegularAxis)(2u, 0.0, 4.0);
    foreach (i; 0 .. 254) f.put(1.0);
    assert(f.bins()[0].count == 256 && f.total == 258);
    assert(f.relativeFrequency(0) == 256.0 / 258);
}

/++
Supply two axis instances to start with empty joint counts, then insert coordinate
pairs. Each insertion updates one bin and the total used for relative frequencies.
An explicit double counter type also permits later fractional-weight updates.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    alias A = IntegralAxis!(int, AxisOptions());
    auto f = rcRelativeFrequencyHistogram!double(A(2, 0), A(2, 0));
    assert(f.total == 0);
    f.put(0, 1);
    f.put(1, 0);
    assert(f.total == 2);
    assert(f.relativeFrequency(0, 1) == 0.5);
    f.putWeighted(0, 1, 0.5);
    assert(f.total == 2.5);
    assert(f.relativeFrequency(0, 1) == 0.6);
}

private import mir.stat.descriptive.histogram.api.factory: WeightedHistogramFactory;
private mixin WeightedHistogramFactory!(allocateRC) weightedImplementation;

/++
Construct a weighted histogram with reference-counted counts.
Supply observations, weights, and the usual histogram axis arguments.
Built-in arrays and Mir slices are accepted. Their shapes must match; matching
multidimensional slices are traversed elementwise into a one-axis histogram.
For joint counts, use rcWeightedHistogram(x, y, weights, xAxis, yAxis).
Supply one coordinate collection per explicit axis. All coordinate collections
and weights must have matching ranks and shapes. The default counter type
remains double; an explicit leading numeric type overrides it.
Weights must be finite, nonnegative, and implicitly convertible to the counter
type. Axis templates default to `double` counters, independently of the bin-count
argument. An explicit leading counter type overrides this default, including with a supplied
axis instance or concrete axis type. Axes never select counter storage.
Integral counters require integral weights. Counts must accommodate their sums.
Bin-count rules operate on observations, without weighting the rule itself.
Axis ownership and count ownership follow $(LREF rchistogram).

With an accumulator Cell type, rcWeightedHistogram!Cell(samples, coordinates,
weights, axis) summarizes weighted measurements. Supply one coordinate
collection per axis and then explicit axis instances. Argument ordering,
cell insertion, shape, and lifetime rules follow
$(REF weightedHistogram, mir, stat, descriptive, histogram, api, gc).
+/
template rcWeightedHistogram(Options...)
{
    static assert(!isAdaptiveCountSelection!Options,
        "AdaptiveCounts supports only unweighted histogram construction");
    auto rcWeightedHistogram(Args...)(auto ref Args args)
    {
        import mir.stat.descriptive.histogram.api.factory: weightedHistogramWeightIndex;
        enum weightIndex = weightedHistogramWeightIndex!(isSampleCellSelection!Options, Args);
        NoAllocationContext context;
        static if (isSampleCellSelection!Options)
            return batchImplementation.batchFactory!(Options[0], HistogramBatchKind.weightedSamples)(
                context, args[weightIndex], args[0 .. weightIndex], args[weightIndex + 1 .. $]);
        else
            return weightedImplementation.weightedFactory!Options(
                context, args[weightIndex], args[0 .. weightIndex], args[weightIndex + 1 .. $]);
    }
}

/++
Combine weighted sensor reports on a two-dimensional grid.
Pass measurements, coordinates, weights, then axes. At (0, 1), the combined
mean is (2 * 10 + 6 * 30) / (2 + 6) = 25; at (1, 0), it is 50.
The cell retains weighted sum and total weight rather than a numeric bin count.
The histogram owns reference-counted cells.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.univariate.means: WMeanAccumulator, AssumeWeights;
    import mir.math.sum: Summation;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    double[3] measurements = [10, 30, 50], weights = [2, 6, 1];
    int[3] latitude = [0, 0, 1], longitude = [1, 1, 0];
    alias A = IntegralAxis!(int, AxisOptions());
    alias Cell = WMeanAccumulator!(double, Summation.pairwise, AssumeWeights.primary);
    auto readings = rcWeightedHistogram!Cell(
        measurements, latitude, longitude, weights, A(2, 0), A(2, 0));
    assert(readings.counts[0, 1].wmean == 25);
    assert(readings.counts[0, 1].weight == 8);
    assert(readings.counts[1, 0].wmean == 50);
}

/// Total observation weights in two equal-width bins.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    double[3] observations = [0.25, 0.75, 1.25];
    double[3] weights = [0.5, 1.5, 2.0];
    auto h = rcWeightedHistogram!RegularAxis(
        observations, weights, 2u, 0.0, 2.0);
    assert(h.counts == [2.0, 2.0]);
}

/// Integral weights still default to double counters, allowing fractional updates later.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    double[3] observations = [0.25, 0.75, 1.25];
    uint[3] weights = [1, 3, 2];
    auto h = rcWeightedHistogram!RegularAxis(observations, weights, 2u, 0.0, 2.0);
    static assert(is(h.CountType == double)); // 2u selects the number of bins only.
    assert(h.counts == [4.0, 2.0]);
    h.putWeighted(1.25, 0.5);
    assert(h.counts == [4.0, 2.5]);
}

/// Override the counter type when building an axis from a template.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    double[3] observations = [0.25, 0.75, 1.25];
    double[3] weights = [0.5, 1.5, 2.0];
    auto h = rcWeightedHistogram!(real, RegularAxis)(
        observations[].sliced, weights[].sliced, 2u, 0.0, 2.0);
    static assert(is(h.CountType == real));
    assert(h.counts == [2.0L, 2.0L]);
}

/// Select integral counters independently of a supplied axis for integral weights.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    double[3] observations = [0.25, 0.75, 1.25];
    uint[3] weights = [1, 3, 2];
    auto axis = RegularAxis!(double, AxisOptions())(2, 0.0, 2.0);
    auto h = rcWeightedHistogram!uint(observations[], weights[], axis);
    static assert(is(h.CountType == uint));
    assert(h.counts == [4u, 2]);
    // Fractional weights require floating-point counters, as in the first example.
    static assert(!__traits(compiles, h.putWeighted(0.25, 0.5)));
}

/++
For weighted joint counts, pass all coordinate collections, then weights,
then axis instances. Each bin stores
the sum of weights for its coordinate pairs.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    alias A = IntegralAxis!(int, AxisOptions());
    int[3] x = [0, 0, 1], y = [1, 1, 0];
    double[3] weights = [0.5, 1.5, 3.0];
    auto h = rcWeightedHistogram(x, y, weights, A(2, 0), A(2, 0));
    assert(h.counts[0, 1] == 2.0);
    assert(h.counts[1, 0] == 3.0);
    assert(h.counts[0, 0] == 0);
}

/++
Construct relative frequencies from weighted counts. Accepts the numeric-count
arguments and counter-type choices of $(LREF rcWeightedHistogram). The total is the sum of
stored weights, including enabled underflow/overflow bins. Normalization and
subsequent weighted insertion use the existing relative-frequency accumulator.
Built-in arrays and Mir slices are accepted. Accumulator-valued cells are not
supported. A single observation collection populates one axis. For joint counts,
use the weighted histogram factory's coordinate/weight ordering and explicit axes.
Use relativeFrequency!(double, Normalization.ordinary) to normalize by ordinary
bin weights only, without discarding the underflow/overflow counts.
The result supports the same relative-frequency, cumulative, and density accessors
as the unweighted relative-frequency factory. Use putWeighted(coordinates..., weight)
for subsequent weighted observations; put adds unit weight. Both update the total.
If the selected normalization total is zero, relative frequencies are NaN.
+/
template rcWeightedRelativeFrequencyHistogram(Options...)
{
    static assert(!isAdaptiveCountSelection!Options,
        "AdaptiveCounts supports only unweighted histogram construction");
    auto rcWeightedRelativeFrequencyHistogram(Args...)(auto ref Args args)
    {
        import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
        import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
        auto h = rcWeightedHistogram!Options(args);
        static if (is(typeof(h) == HistogramAccumulator!Types, Types...))
            return RelativeFrequencyAccumulator!Types(h.counts, h.axis);
    }
}

/// Relative frequencies divide bin weights by their total, not by the number of observations.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    double[3] observations = [0.25, 0.75, 1.25];
    double[3] weights = [0.5, 1.5, 2.0];
    auto f = rcWeightedRelativeFrequencyHistogram!RegularAxis(
        observations, weights, 2u, 0.0, 2.0);
    assert(f.total == 4.0);
    assert(f.relativeFrequency(0) == 0.5);
    assert(f.relativeFrequency(1) == 0.5);
    // Later weighted observations update both the bin and the denominator.
    f.putWeighted(0.25, 2.0);
    assert(f.total == 6.0);
    assert(f.relativeFrequency(0) == 2.0 / 3);
}

/++
Keep out-of-range observations in underflow/overflow bins, then choose whether
those weights contribute to normalization. The ordinary bins contain weights
2 and 3, while the tails contain 1 and 4. Excluding the tails changes the first
bin's relative frequency from 2 / 10 to 2 / 5 without changing the stored counts.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import mir.stat.descriptive.histogram.relative_frequency: Normalization;
    double[4] observations = [-1, 0.5, 1.5, 2];
    double[4] weights = [1, 2, 3, 4];
    enum options = AxisOptions(false, true, true);
    auto f = rcWeightedRelativeFrequencyHistogram!(RegularAxis, options)(
        observations, weights, 2u, 0.0, 2.0);
    assert(f.relativeFrequency(0) == 0.2);
    assert(f.relativeFrequency!(double, Normalization.ordinary)(0) == 0.4);
    assert(f.total == 10);
    assert(f.counts == [1, 2, 3, 4]);
}

// Weighted construction preserves logical pairing, qualifiers, and axis options.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.stat.descriptive.histogram.axis: RegularAxis, VariableAxis, TransformAxis, AxisOptions;
    import mir.stat.descriptive.histogram.relative_frequency: Normalization;
    double[4] values = [-1, 0.5, 1.5, 2];
    double[4] weights = [1, 2, 3, 4];
    const data = values[].sliced(2, 2).transposed;
    const masses = weights[].sliced(2, 2).transposed;
    enum options = AxisOptions(false, true, true);
    auto f = rcWeightedRelativeFrequencyHistogram!(RegularAxis, options)(data, masses, 2u, 0.0, 2.0);
    assert(f.counts == [1, 2, 3, 4]);
    assert(f.total == 10);
    assert(f.relativeFrequency(0) == 0.2);
    assert(f.relativeFrequency!(double, Normalization.ordinary)(0) == 0.4);
    double[2] cumulative;
    f.cumulativeRelativeFrequencies(cumulative[]);
    assert(cumulative == [0.3, 0.6]);
    auto column = rcWeightedHistogram!(RegularAxis, options)(data[0], masses[0], 2u, 0.0, 2.0);
    assert(column.counts == [1, 0, 3, 0]);

    const(double)[3] edges = [0, 1, 2];
    auto variable = rcWeightedHistogram!VariableAxis(values[1 .. 3], weights[1 .. 3], edges[].sliced);
    assert(variable.counts == [2, 3]);
    static assert(is(variable.CountType == double));

    double[2] powers = [1, 4];
    auto transformed = rcWeightedHistogram!(TransformAxis, "log2(a)", "exp2(a)")(
        powers, weights[1 .. 3], 2u, 1.0, 16.0);
    assert(transformed.counts == [2, 3]);

    double[0] empty;
    auto zero = rcWeightedRelativeFrequencyHistogram!RegularAxis(empty, empty, 2u, 0.0, 2.0);
    assert(zero.counts == [0, 0] && zero.total == 0);
    import std.math: isNaN;
    assert(isNaN(zero.relativeFrequency(0)));
    const(uint)[2] integralWeights = [1, 2];
    auto integral = rcWeightedHistogram!(uint, RegularAxis)(powers, integralWeights, 2u, 0.0, 8.0);
    static assert(is(integral.CountType == uint));
    assert(integral.counts == [1, 2]);
}

// Temporary inputs may disappear; the result owns its counts, including under DIP1000.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    static auto build() @safe pure nothrow @nogc
    {
        const(double)[2] data = [0.5, 1.5];
        const(double)[2] weights = [0.5, 1.5];
        return rcWeightedRelativeFrequencyHistogram!RegularAxis(data, weights, 2u, 0.0, 2.0);
    }
    auto f = build();
    assert(f.counts == [0.5, 1.5] && f.total == 2);
}

// Check weighted counter selection, conversion constraints, and supported axis types.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis, IntegralAxis, CategoryAxis, EnumAxis, AxisOptions;
    import mir.ndslice.slice: sliced;
    double[2] data = [0.5, 1.5];
    float[2] weights = [0.5f, 1.5f];
    alias Axis = RegularAxis!(double, AxisOptions());
    auto concrete = rcWeightedHistogram!(float, Axis)(data, weights, 2u, 0.0, 2.0);
    auto instance = rcWeightedHistogram!float(data, weights, Axis(2, 0, 2));
    static assert(is(concrete.CountType == float));
    assert(concrete.counts == instance.counts && instance.counts == [0.5f, 1.5f]);
    double[2] wideWeights = [0.5, 1.5];
    static assert(!__traits(compiles, rcWeightedHistogram!uint(data, wideWeights, RegularAxis!(double, AxisOptions())(2, 0, 2))));
    static assert(!__traits(compiles, rcWeightedHistogram!RegularAxis(
        data[].sliced(1, 2), weights, 2u, 0.0, 2.0)));
    auto integral = rcWeightedHistogram!IntegralAxis(data, weights, 2u, 0.0);
    assert(integral.counts == [0.5, 1.5]);
    static uint two(S)(S samples) @safe pure nothrow @nogc { return 2; }
    auto rule = rcWeightedHistogram!(RegularAxis, two)(data, weights, 0.0, 2.0);
    assert(rule.counts == [0.5, 1.5]);
    enum Label { first, second }
    Label[2] labels = [Label.first, Label.second];
    auto enumerated = rcWeightedHistogram!EnumAxis(labels, weights);
    auto categorized = rcWeightedHistogram!CategoryAxis(labels, weights);
    assert(enumerated.counts == [0.5, 1.5]);
    assert(categorized.counts == [0.5, 1.5]);
}

// Borrowed variable-axis boundaries must not escape their source lifetime.
version(mir_stat_test_lifetime)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: VariableAxis;
    static assert(!__traits(compiles, () @safe {
        double[3] edges = [0, 1, 2];
        double[1] data = [0.5];
        double[1] weights = [1];
        return rcWeightedHistogram!VariableAxis(data, weights, edges[].sliced);
    }));
    static assert(!__traits(compiles, () @safe {
        double[3] edges = [0, 1, 2];
        double[1] data = [0.5];
        double[1] weights = [1];
        return rcWeightedRelativeFrequencyHistogram!VariableAxis(data, weights, edges[].sliced);
    }));
}

// Floating-point counters must work with every view and both snapshot APIs.
version(mir_stat_test)
private void testWeightedFactoryViews()()
{
    import std.meta: AliasSeq;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import mir.stat.descriptive.histogram.accumulator: BinCoverage;
    import mir.stat.descriptive.histogram.relative_frequency: Normalization;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        double[4] data = [-1, 0.5, 1.5, 2];
        T[4] weights = [1, 2, 3, 4];
        enum options = AxisOptions(false, true, true);
        static if (is(T == double))
            auto h = rcWeightedHistogram!(RegularAxis, options)(data, weights, 2u, 0.0, 2.0);
        else
            auto h = rcWeightedHistogram!(T, RegularAxis, options)(data, weights, 2u, 0.0, 2.0);
        auto hb = h.bins();
        assert(hb.length == 2 && hb.front.count == 2 && hb.back.count == 3);
        auto all = h.bins!(BinCoverage.all)();
        assert(all.length == 4 && all.front.count == 1 && all.back.count == 4);
        static if (is(T == double))
            auto f = rcWeightedRelativeFrequencyHistogram!(RegularAxis, options)(data, weights, 2u, 0.0, 2.0);
        else
            auto f = rcWeightedRelativeFrequencyHistogram!(T, RegularAxis, options)(data, weights, 2u, 0.0, 2.0);
        auto counts = f.bins();
        auto frequencies = f.relativeFrequencyBins();
        auto densities = f.densityBins();
        auto cumulative = f.cumulativeRelativeFrequencyBins();
        assert(counts.front.count == 2 && frequencies.length == 2);
        assert(frequencies.front.relativeFrequency == 0.2);
        assert(densities.front.density == 0.2);
        assert(cumulative.front.cumulativeRelativeFrequency == 0.3);
        cumulative.popFront();
        assert(cumulative.front.cumulativeRelativeFrequency == 0.6);
        auto snapshot = f.cumulativeRelativeFrequencies();
        assert(snapshot == [0.3, 0.6]);
        double[2] output;
        f.cumulativeRelativeFrequencies!(Normalization.ordinary)(output[]);
        assert(output == [0.4, 1.0]);
    }}
}

// Check weighted views with DIP1000 safety checking, or the legacy system fallback.
version(mir_stat_test_lifetime)
@safe pure nothrow @nogc
unittest
{
    testWeightedFactoryViews();
}
else version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    testWeightedFactoryViews();
}

/// Reuse one axis with different counter storage; bin counts and indices stay integral.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    double[3] data = [0.25, 0.75, 1.25];
    float[3] weights = [0.5f, 1.5f, 2.0f];
    auto axis = RegularAxis!(double, AxisOptions())(2, 0.0, 2.0);
    auto counts = rchistogram!uint(data[].sliced, axis);
    auto weighted = rcWeightedHistogram!float(data, weights, axis);
    auto relative = rcWeightedRelativeFrequencyHistogram(data, weights, axis);
    static assert(is(typeof(axis.N_bin()) == size_t));
    static assert(is(typeof(axis.index(0.5)) == size_t));
    static assert(is(counts.CountType == uint));
    static assert(is(weighted.CountType == float));
    static assert(is(relative.CountType == double));
    assert(counts.counts == [2u, 1]);
    assert(weighted.counts == [2.0f, 2.0f]);
    assert(relative.total == 4 && relative.relativeFrequency(0) == 0.5);
}

// Weighted factories share mixed-bound inference without changing counter defaults.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis, TransformAxis;
    double[3] values = [0.25, 1.25, 2.25];
    uint[3] weights = [1, 2, 3];
    double low = 0;
    float high = 4;
    auto h = rcWeightedHistogram!RegularAxis(values, weights, 2u, low, high);
    auto f = rcWeightedRelativeFrequencyHistogram!(TransformAxis, "a", "a")(
        values, weights, 2u, float(0), double(4));
    static assert(is(h.axis[0].BinType == double));
    static assert(is(f.CountType == double));
    static assert(is(h.CountType == double));
    assert(h.counts == [3.0, 3.0]);
    assert(f.counts == h.counts && f.total == 6);
}

// Custom axes supply geometry and integral indices, without counter metadata.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    struct TwoBins
    {
        alias BinType = double;
        enum uint N_bin = 2;
        uint index(double value) const @safe pure nothrow @nogc
        {
            assert(value >= 0 && value < 2);
            return value < 1 ? 0u : 1u;
        }
    }
    double[2] data = [0.5, 1.5];
    uint[2] weights = [2, 3];
    auto h = rchistogram!ubyte(data[].sliced, TwoBins());
    auto f = rcWeightedRelativeFrequencyHistogram!float(data, weights, TwoBins());
    static assert(is(h.CountType == ubyte));
    static assert(is(f.CountType == float));
    assert(h.counts == [1, 1]);
    assert(f.total == 5 && f.counts == [2, 3]);
}

/++
Construct a percentogram using quantile boundaries and observed relative frequencies.
Returns a relative-frequency accumulator with RC-owned boundaries and counts.
Construction supports `@nogc` for ordinary numeric inputs.
Use `density` or `densityBins` for bar heights: area represents observed probability.

The probabilities argument supplies probability levels, not precomputed quantile
boundaries. Alternatively, pass an axis from $(LREF rcQuantileAxis) or
$(LREF rcQuantileAxisFromBoundaries) to reuse prepared boundaries. For direct control
of variable-axis boundaries, the $(LREF rcRelativeFrequencyHistogram) examples show
the individual preparation steps. Use $(LREF rchistogram) for raw counts.

Omitting probabilities requests `ceil(cuberoot(n))` ordinary bins for `n` observations,
with equally spaced probabilities from zero to one. This is a sample-size heuristic.
Tied boundaries can reduce the number of ordinary bins.

Observations must be nonempty and finite and are not modified. Supply a positive
bin count or strictly increasing probabilities within zero to one. The default
quantile algorithm is type7. Equal boundaries are combined, so fewer bins may be
returned; constant observations are rejected. Counts need not be equal, especially
with ties. Observations are converted to the quantile boundary type for counting;
integral inputs use double boundaries, so sufficiently large integers may lose
precision or yield coincident boundaries. Later updates retain the original boundaries.

Both underflow and overflow counters are always enabled, including for full-range
probabilities. Raw counts contain underflow first and overflow last; ordinary-bin
indices used by relativeFrequency and density still start at zero.
Bins are left-closed and right-open. The final boundary is increased by one
representable step to include observations equal to the upper quantile cutoff;
this slightly increases its width. A cutoff without a finite successor is rejected.
Observations equal to either outer quantile cutoff are included in ordinary bins.
Values below or above the selected interval are counted in underflow/overflow.
By default they remain in the normalization total. Use `Normalization.ordinary`
on relative-frequency, density, or cumulative accessors to exclude them from the
probability distribution. With ties, actual retained counts can differ from the
requested probability span.

Use rcpercentogram!(AdaptiveCounts!()) to widen counts automatically, or select
a larger initial width such as AdaptiveCounts!ushort. Boundaries retain their
usual allocation policy; only the count storage selection changes. The default
remains fixed size_t counts.

Params:
    Counts = fixed counter type (size_t by default), or an AdaptiveCounts selection
    data = one-dimensional observations, as an array or slice
    probabilities = positive bin count or probability array/slice
+/
auto rcpercentogram(Counts = size_t, Data, P)(scope auto ref Data data, scope auto ref P probabilities)
    if (!isQuantileAxis!P)
{
    import mir.stat.descriptive.histogram.api.factory: buildPercentogram;
    return buildPercentogram!(allocateCells, computeAxisQuantiles!(QuantileAlgo.type7),
        rcRelativeFrequencyHistogram, Counts)(data, probabilities);
}

/// ditto
auto rcpercentogram(Counts = size_t, Data)(scope auto ref Data data)
{
    import mir.stat.descriptive.histogram.api.factory: defaultPercentogramBinCount;
    return rcpercentogram!Counts(data, defaultPercentogramBinCount(data.length));
}

/// Choose the bin count from the sample size and use density as bar height.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    double[8] data = [0, 1, 2, 3, 4, 8, 12, 16];
    // Eight observations request two bins, with probabilities [0, 0.5, 1].
    auto p = rcpercentogram(data);
    assert(p.total == 8 && p.counts == [0, 4, 4, 0]);
    assert(p.relativeFrequency(0) == 0.5);
    // The first bin spans [0, 3.5); height times width equals its probability.
    assert(p.density(0) == 0.5 / 3.5);
    // Construction preserves the observations; later updates keep the same bins.
    assert(data[] == [0.0, 1, 2, 3, 4, 8, 12, 16]);
    p.put(1.0);
    assert(p.total == 9 && p.counts[1] == 5);

    // Override the default with four ordinary bins: probabilities [0, 0.25, 0.5, 0.75, 1].
    auto quartiles = rcpercentogram(data, 4);
    // The first and last counters are underflow and overflow, both zero here.
    assert(quartiles.counts == [0, 2, 2, 2, 2, 0]);
    assert(quartiles.relativeFrequency(0) == 0.25);
    assert(quartiles.density(0) == 0.25 / 1.75);
}

/// Keep quantile boundaries fixed while adaptive counts grow with later observations.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.ndslice.slice: sliced;
    double[5] values = [0, 0, 1, 2, 2];
    auto p = rcpercentogram!(AdaptiveCounts!ushort)(values[].sliced, 2);
    p.put(0.0);
    assert(p.total == 6 && p.bins()[0].count == 3);
    assert(p.relativeFrequency(0) == 0.5);
}

/// Built-in dynamic arrays can be passed directly, without conversion to Mir slices.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    double[4] observations = [0, 1, 2, 3];
    const double[3] levels = [0, 0.5, 1];
    // A dynamic array is a length/pointer view; it need not use GC storage.
    double[] data = observations[];
    const(double)[] probabilities = levels[];
    auto p = rcpercentogram(data, probabilities);
    assert(p.total == 4 && p.counts == [0, 2, 2, 0]);
    // Mutating the original data does not change the stored boundaries or counts.
    data[] = -1;
    assert(p.bins()[0].bin.low == 0 && p.counts == [0, 2, 2, 0]);
}

/// Select probability intervals explicitly using Mir slices.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    double[8] observations = [0, 1, 2, 3, 4, 8, 12, 16];
    const double[3] levels = [0, 0.25, 1];
    // These Mir slices borrow the input arrays; the result owns its storage.
    auto p = rcpercentogram(observations[].sliced, levels[].sliced);
    assert(p.total == 8 && p.counts == [0, 2, 6, 0]);
    assert(p.relativeFrequency(0) == 0.25);
    assert(p.relativeFrequency(1) == 0.75);
}

// Boundaries and counts survive local inputs; tied boundaries are combined.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static auto fromLocal()
    {
        const double[5] data = [0, 0, 0, 1, 2];
        const double[5] probabilities = [0, 0.25, 0.5, 0.75, 1];
        return rcpercentogram(data, probabilities);
    }
    auto p = fromLocal();
    assert(p.total == 5 && p.counts == [0, 3, 2, 0]);
    double area = 0;
    foreach (i; 0 .. p.axis.N_bin)
    {
        auto bin = p.bins()[i].bin;
        area += p.density(i) * (bin.high - bin.low);
    }
    assert(area > 0.999999 && area < 1.000001);
}

// Boundary precision follows observations; both endpoints are counted.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: stride;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[6] values = [0, 99, 1, 99, 2, 99];
        const double[3] probabilities = [0, 0.5, 1];
        auto p = rcpercentogram(values[].sliced.stride(2), probabilities);
        assert(p.total == 3 && p.counts == [0, 1, 2, 0]);
        static assert(is(typeof(p.bins()[0].bin.low) == T));
        auto one = rcpercentogram(values[].sliced.stride(2), 1);
        assert(one.total == 3 && one.counts == [0, 3, 0]);
    }}
}

// Invalid inputs are rejected rather than producing degenerate density bins.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testPercentogramRejections;
    testPercentogramRejections!rcpercentogram();
}

// Combine duplicate quantiles before extending the maximum and constructing the axis.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testPercentogramDuplicates;
    testPercentogramDuplicates!rcpercentogram();
}

/// Keep excluded tails in underflow/overflow and choose the normalization explicitly.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.relative_frequency: Normalization;
    double[9] data = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    const double[3] probabilities = [0.25, 0.5, 0.75];
    auto p = rcpercentogram(data, probabilities);
    // Cutoffs are 2 and 6, both included. Raw counts also contain the two tails.
    assert(p.counts == [2, 2, 3, 2]);
    assert(p.underflow == 2 && p.overflow == 2 && p.total == 9);
    assert(p.relativeFrequency(0) == 2.0 / 9);
    // Condition on the five retained observations without changing any counts.
    assert(p.relativeFrequency!(double, Normalization.ordinary)(0) == 2.0 / 5);
    assert(p.density!(double, Normalization.ordinary)(0) == 0.2);
    assert(p.cumulativeRelativeFrequency!(double, Normalization.ordinary)(1) == 1);
}

// Check restricted probability intervals and tail normalization.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testPercentogramIntervals;
    testPercentogramIntervals!rcpercentogram();
}

// Sample-size defaults match explicit probabilities, including tied boundaries.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    const double[8] data = [0, 0, 0, 0, 0, 2, 3, 4];
    const double[3] levels = [0, 0.5, 1];
    auto automatic = rcpercentogram(data[].sliced);
    auto explicit = rcpercentogram(data, levels);
    assert(automatic.counts == explicit.counts);
    assert(automatic.axis.N_bin == 1);
    foreach (i; 0 .. automatic.axis.N_bin)
        assert(automatic.density(i) == explicit.density(i));
    // Use the logical length of a strided view: nine observations request three bins.
    import mir.ndslice.topology: stride;
    double[18] backing;
    foreach (i, ref value; backing)
        value = i;
    auto strided = rcpercentogram(backing[].sliced.stride(2));
    assert(strided.total == 9);
    assert(strided.axis.N_bin == 3);
    assert(strided.counts == [0, 3, 3, 3, 0]);
}

/++
Project a histogram onto selected axes using fresh reference-counted storage.
Axis selection, cell merging, underflow/overflow treatment, and relative
frequency totals follow $(REF marginal, mir, stat, descriptive, histogram, api, gc).
The source allocation strategy does not affect the result's ownership.
Owning axis boundaries remain owned; borrowed boundaries must remain valid.
Use h.rcMarginal!dimension() through UFCS; this is the replacement for calls
to the former marginal member that require reference-counted results.
Params:
    dimensions = source axes to retain, in result order
    source = histogram with mergeable cells, or relative frequency accumulator
+/
template rcMarginal(dimensions...)
{
    import mir.stat.descriptive.histogram.api.factory: acceptsMarginal;
    auto rcMarginal(H)(auto ref const H source)
        if (acceptsMarginal!(H, dimensions))
    {
        NoAllocationContext context;
        return source.projectMarginal!(axisImplementation.axisFactory, null,
            NoAllocationContext, dimensions)(context);
    }
}

/++
Combine server-specific request counts into a temperature summary with RC storage.
The summary keeps its count buffer alive independently of the original histogram.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import mir.rc.array: RCI;
    alias A = IntegralAxis!(int, AxisOptions());
    auto requests = rchistogram(A(2, 0), A(2, 0));
    requests.put(0, 0);
    requests.put(0, 1);
    auto byTemperature = requests.rcMarginal!0();
    static assert(is(typeof(byTemperature.counts.iterator) == RCI!size_t));
    requests = typeof(requests).init;
    assert(byTemperature.counts == [2, 0]);
}

/++
Combine server-specific latency summaries to compare temperatures without
distinguishing servers. Servers can handle different numbers of requests, so
the marginal merges counts and sums rather than averaging the server means.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.math.sum: Summation;
    import mir.stat.descriptive.univariate: MeanAccumulator;
    import mir.stat.descriptive.histogram.axis: RegularAxis, IntegralAxis, AxisOptions;
    import std.math: isNaN;
    alias Cell = MeanAccumulator!(double, Summation.pairwise);
    auto temperature = RegularAxis!(double, AxisOptions())(2, 20.0, 60.0);
    auto server = IntegralAxis!(int, AxisOptions())(2, 0);
    auto timings = rchistogram!Cell(temperature, server);
    timings.putSample(100.0, 25.0, 0); // Server 0 handled one request.
    foreach (i; 0 .. 3)
        timings.putSample(300.0, 25.0, 1); // Server 1 handled three requests.

    auto byTemperature = timings.rcMarginal!0();
    assert(byTemperature.counts[0].count == 4);
    assert(byTemperature.counts[0].mean == 250.0);
    // Averaging the two server means would incorrectly give 200 ms.
    assert(byTemperature.counts[1].count == 0);
    assert(isNaN(byTemperature.counts[1].mean));

    timings.putSample(500.0, 25.0, 0);
    assert(byTemperature.counts[0].mean == 250.0);
    byTemperature.putSample(50.0, 25.0);
    assert(byTemperature.counts[0].mean == 210.0);
    assert(timings.counts[0, 0].count == 2);
}

// Exercise shared marginalization checks with reference-counted result storage.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testMarginalFactory;
    testMarginalFactory!rcMarginal();
}

// Adaptive selection preserves relative-frequency and percentogram behavior.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testAdaptiveRelativeFactory, testAdaptivePercentogram;
    testAdaptiveRelativeFactory!rcRelativeFrequencyHistogram();
    testAdaptivePercentogram!rcpercentogram();
}

/++
Construct a weighted percentogram with RC-owned boundaries and counts.
Uses the algorithms, input requirements, bin-count heuristic, and boundary
rules of $(REF weightedPercentogram, mir, stat, descriptive, histogram, api, gc).
See $(REF api, mir, stat, descriptive, histogram) for examples choosing a bin
count from effective sample size or total frequency.
The result owns its storage independently of the inputs and supports @nogc use.

Params:
    Counts = numeric counter type, double by default
    interpretation = relative weights (default) or occurrence counts
    algorithm = inverseCDF for relative weights by default, type7 for frequency counts
+/
template rcWeightedPercentogram(Counts, WeightInterpretation interpretation,
    WeightedQuantileAlgo algorithm)
{
    /++
    Params:
        data = one-dimensional observations, as an array or Mir slice
        weights = probability masses, or occurrence counts with frequency interpretation
        probabilities = positive bin count or probability array/slice
    +/
    auto rcWeightedPercentogram(Data, Weights, P)(scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isQuantileAxis!P && !is(P : WeightedBinCountBasis))
    {
        import mir.stat.descriptive.histogram.api.factory: buildWeightedPercentogram;
        return buildWeightedPercentogram!(allocateCells, computeWeightedAxisQuantiles!(interpretation, algorithm),
            rcRelativeFrequencyHistogram, Counts)(weights, data, probabilities);
    }

    /++
    Params:
        data = one-dimensional observations, as an array or Mir slice
        weights = probability masses, or occurrence counts with frequency interpretation
        binCountBasis = sample-size basis for automatic bin selection (default: positiveRows)
    +/
    auto rcWeightedPercentogram(Data, Weights)(scope auto ref Data data, scope auto ref Weights weights,
        WeightedBinCountBasis binCountBasis = WeightedBinCountBasis.positiveRows)
    {
        import mir.stat.descriptive.histogram.api.factory: weightedPercentogramBinCount;
        return .rcWeightedPercentogram!(Counts, interpretation, algorithm)(data, weights, weightedPercentogramBinCount(weights, binCountBasis));
    }
}

/// ditto
template rcWeightedPercentogram(Counts = double, WeightInterpretation interpretation = WeightInterpretation.relative)
{
    static if (interpretation == WeightInterpretation.frequency)
        alias rcWeightedPercentogram = .rcWeightedPercentogram!(Counts, interpretation, WeightedQuantileAlgo.type7);
    else
        alias rcWeightedPercentogram = .rcWeightedPercentogram!(Counts, interpretation, WeightedQuantileAlgo.inverseCDF);
}

/// ditto
template rcWeightedPercentogram(Counts, WeightedQuantileAlgo algorithm,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    alias rcWeightedPercentogram = .rcWeightedPercentogram!(Counts, interpretation, algorithm);
}

/// ditto
template rcWeightedPercentogram(WeightInterpretation interpretation,
    WeightedQuantileAlgo algorithm)
{
    alias rcWeightedPercentogram = .rcWeightedPercentogram!(double, interpretation, algorithm);
}

/// ditto
template rcWeightedPercentogram(WeightInterpretation interpretation)
{
    alias rcWeightedPercentogram = .rcWeightedPercentogram!(double, interpretation);
}

/// ditto
template rcWeightedPercentogram(WeightedQuantileAlgo algorithm,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    alias rcWeightedPercentogram = .rcWeightedPercentogram!(double, interpretation, algorithm);
}

/// Reweighting outcomes changes the median boundary and the observed bin masses.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    const double[4] values = [0, 10, 20, 30];
    const double[4] equal = [1, 1, 1, 1], weights = [1, 1, 6, 2];
    auto original = rcWeightedPercentogram(values, equal, 2);
    auto reweighted = rcWeightedPercentogram(values[].sliced, weights[].sliced, 2);
    assert(original.bins()[0].bin.high == 10);
    assert(reweighted.bins()[0].bin.high == 20);
    assert(reweighted.counts == [0.0, 2, 8, 0]);
    assert(reweighted.relativeFrequency(1) == 0.8);
    reweighted.putWeighted(15.0, 2.0);
    assert(reweighted.total == 12 && reweighted.counts[1] == 4);
}

/// Select the quantile definition explicitly; frequency interpretation treats weights as counts.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.univariate: WeightedQuantileAlgo;
    import mir.stat.descriptive.weighting: WeightInterpretation;
    const int[2] values = [0, 10], weights = [2, 2];
    const double[3] levels = [0, 0.25, 1];
    auto probability = rcWeightedPercentogram!(double, WeightedQuantileAlgo.type7)(values, weights, levels);
    auto frequency = rcWeightedPercentogram!(uint, WeightInterpretation.frequency, WeightedQuantileAlgo.type7)(values, weights, levels);
    assert(probability.bins()[0].bin.high == 2.5);
    assert(probability.axis.N_bin == 2);
    // The repeated sample [0,0,10,10] has first quartile 0; duplicate edges collapse.
    assert(frequency.axis.N_bin == 1 && frequency.total == 4);
}

// Each definition selects the same boundaries as its weighted-quantile API.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.univariate: rcWeightedQuantile;
    const double[4] values = [0, 10, 20, 30];
    const int[4] weights = [1, 2, 3, 4];
    const double[3] levels = [0, 0.5, 1];
    static foreach (quantileOptions; [
        tuple(WeightInterpretation.relative, WeightedQuantileAlgo.inverseCDF),
        tuple(WeightInterpretation.relative, WeightedQuantileAlgo.harrellDavis),
        tuple(WeightInterpretation.relative, WeightedQuantileAlgo.trimmedHarrellDavis),
        tuple(WeightInterpretation.relative, WeightedQuantileAlgo.type7),
        tuple(WeightInterpretation.relative, WeightedQuantileAlgo.type8),
        tuple(WeightInterpretation.relative, WeightedQuantileAlgo.averagedInverseCDF),
        tuple(WeightInterpretation.frequency, WeightedQuantileAlgo.type7),
        tuple(WeightInterpretation.frequency, WeightedQuantileAlgo.type8)])
    {{
        enum interpretation = quantileOptions[0];
        enum choice = quantileOptions[1];
        auto p = rcWeightedPercentogram!(double, interpretation, choice)(values, weights, levels);
        static if (interpretation == WeightInterpretation.frequency)
            import mir.stat.descriptive.univariate: expected = rcFrequencyQuantile;
        else
            alias expected = rcWeightedQuantile;
        assert(p.bins()[0].bin.high == expected!choice(values, weights, 0.5));
        assert(p.total == 10);
    }}
    static auto fromLocal()
    {
        float[2] x = [0, 10];
        int[2] w = [1, 1];
        return rcWeightedPercentogram(x, w, 1);
    }
    auto owned = fromLocal();
    static assert(is(typeof(owned.bins()[0].bin.low) == float));
    assert(owned.total == 2);
}

// Invalid weights, shapes, levels, and degenerate boundaries are rejected.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import core.exception: AssertError;
    static void rejects(scope void delegate() @system pure nothrow @nogc operation)
    {
        bool rejected;
        try { operation(); } catch (AssertError) { rejected = true; }
        assert(rejected);
    }
    const double[3] values = [0, 10, 20], weights = [1, 2, 1];
    rejects(() { rcWeightedPercentogram(values, weights[0 .. 2], 2); });
    rejects(() { rcWeightedPercentogram(values, weights, 0); });
    rejects(() { rcWeightedPercentogram(values, weights, size_t.max); });
    rejects(() { double[3] zero = [0, 0, 0]; rcWeightedPercentogram(values, zero); });
    foreach (bad; [-1.0, double.nan, double.infinity])
    {
        double[3] w = [1, bad, 1];
        rejects(() { rcWeightedPercentogram(values, w); });
    }
    rejects(() { double[2] levels = [0.5, 0.5]; rcWeightedPercentogram(values, weights, levels); });
    rejects(() { double[3] same = [1, 1, 1]; rcWeightedPercentogram(same, weights, 2); });
    const int[2] integers = [0, 10];
    const double[2] fractional = [0.5, 1.5];
    static assert(!__traits(compiles, rcWeightedPercentogram!uint(integers, fractional, 1)));
}

// Weighted boundaries, ties, tails, zero weights, and strided inputs.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testWeightedPercentograms;
    testWeightedPercentograms!rcWeightedPercentogram();
}


/++
Choose quantile boundaries once, then reuse them to compare samples against the
same reference distribution. Returns reference-counted boundaries in a prepared quantile axis.
Supply probability levels or a positive bin count for equally spaced levels.
Inputs are unchanged; the selected quantile algorithm defaults to type7.
Equal boundaries are combined and the upper endpoint extended once to include
its quantile value. Both underflow and overflow are enabled.
+/
auto rcQuantileAxis(QuantileAlgo algorithm = QuantileAlgo.type7, Data, P)(
    scope auto ref Data data, scope auto ref P probabilities)
{
    import mir.stat.descriptive.histogram.api.factory: computeQuantileAxisEdges;
    import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
    NoAllocationContext context;
    auto edges = computeQuantileAxisEdges!(allocateCells, computeAxisQuantiles!algorithm)(
        context, data, probabilities);
    return preparedQuantileAxis(edges);
}

/// Compare a later sample with fixed reference quantile intervals.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;

    double[5] reference = [0, 1, 2, 3, 4];
    double[3] levels = [0, 0.5, 1];
    double[4] later = [-1, 1, 3, 5];
    auto prepared = rcQuantileAxis(reference[].sliced, levels);
    auto p = rcpercentogram(later, prepared);
    assert(p.counts == [1, 1, 1, 1]);
    assert(p.relativeFrequency(0) == 0.25);
    assert(p.density(0) == 0.125);
    p.put(2.5);
    assert(p.total == 5 && p.counts[2] == 2);
}

/++
Copy precomputed quantile boundaries into reference-counted storage.
Use this when another calculation supplies the quantiles. Input boundaries must
be finite and nondecreasing, with at least two distinct values. Duplicates are
combined. Floating-point maxima are extended by one representable step and must
have a finite successor. Integral boundaries retain their exact type and values;
the last ordinary bin includes its upper endpoint without extending it.
The input is unchanged.
+/
auto rcQuantileAxisFromBoundaries(Data)(scope auto ref Data boundaries)
{
    import mir.stat.descriptive.histogram.api.factory: copyQuantileAxisEdges;
    import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
    NoAllocationContext context;
    auto edges = copyQuantileAxisEdges!(allocateCells)(context, boundaries);
    return preparedQuantileAxis(edges);
}

/// Use quantiles supplied by another calculation without modifying its boundary array.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: nextUp;
    const double[5] edges = [0, 0, 1, 2, 2];
    auto prepared = rcQuantileAxisFromBoundaries(edges[].sliced);
    assert(prepared.N_bin == 2);
    assert(prepared.high == nextUp(2.0));
    assert(edges == [0, 0, 1, 2, 2]); // Compaction and nextUp affect only the copy.
    double[5] values = [0, 0, 1, 2, 2];
    auto p = rcpercentogram(values, prepared);
    assert(p.counts == [0, 2, 3, 0]);
    assert(p.axis.high == nextUp(2.0)); // Reusing the axis does not extend it again.
}

private template computeAxisQuantiles(QuantileAlgo algorithm)
{
    auto computeAxisQuantiles(Data, P)(
        ref NoAllocationContext context, scope auto ref Data data, scope auto ref P probabilities)
    {
        import mir.stat.descriptive.univariate: rcquantile;
        return rcquantile!algorithm(data, probabilities);
    }
}

/++
Count observations against an already-prepared quantile axis. Boundaries are
reused without recalculating quantiles, compacting them, or extending the endpoint.
The result exposes relative frequencies and densities. Empty counting samples
are allowed; subsequent put calls retain the same axis.
+/
auto rcpercentogram(Counts = size_t, Data, Axis)(
    scope auto ref Data data, Axis axis)
    if (isQuantileAxis!Axis)
{
    import mir.stat.descriptive.histogram.api.factory: percentogramOnAxis;
    return percentogramOnAxis!(rcRelativeFrequencyHistogram, Counts)(data, axis);
}

/++
Choose fixed quantile boundaries from a weighted reference sample. Observations
come before weights. Algorithm semantics are those of WeightedQuantileAlgo;
relative weights default to inverseCDF and frequency counts to type7.
WeightInterpretation and WeightedQuantileAlgo may be supplied in either order.
Supply probability levels or a positive bin count.
Zero-weight observations are ignored. Inputs are unchanged.
The axis can subsequently count a different sample with different weights.
+/
template rcWeightedQuantileAxis(WeightInterpretation interpretation,
    WeightedQuantileAlgo algorithm)
{
    /// ditto
    auto rcWeightedQuantileAxis(Data, Weights, P)(scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
    {
        import mir.stat.descriptive.histogram.api.factory: computeQuantileAxisEdges;
        import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
        NoAllocationContext context;
        auto edges = computeQuantileAxisEdges!(allocateCells, computeWeightedAxisQuantiles!(interpretation, algorithm))(
            context, weights, data, probabilities);
        return preparedQuantileAxis(edges);
    }
}

/// ditto
template rcWeightedQuantileAxis(WeightInterpretation interpretation = WeightInterpretation.relative)
{
    static if (interpretation == WeightInterpretation.frequency)
        alias rcWeightedQuantileAxis = .rcWeightedQuantileAxis!(interpretation, WeightedQuantileAlgo.type7);
    else
        alias rcWeightedQuantileAxis = .rcWeightedQuantileAxis!(interpretation, WeightedQuantileAlgo.inverseCDF);
}

/// ditto
template rcWeightedQuantileAxis(WeightedQuantileAlgo algorithm,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    alias rcWeightedQuantileAxis = .rcWeightedQuantileAxis!(interpretation, algorithm);
}

/// Reuse a weighted reference median when comparing a later sample.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    double[4] reference = [0, 10, 20, 30], weights = [1, 1, 6, 2];
    auto prepared = rcWeightedQuantileAxis(reference, weights, 2);
    assert(prepared.bin(0).high == 20);
    double[3] later = [double.nan, 10, 25], laterWeights = [0, 3, 1];
    auto p = rcWeightedPercentogram(later, laterWeights, prepared);
    assert(p.counts == [0, 3, 1, 0] && p.total == 4);
    assert(p.relativeFrequency(0) == 0.75);
}

private template computeWeightedAxisQuantiles(WeightInterpretation interpretation, WeightedQuantileAlgo algorithm)
{
    auto computeWeightedAxisQuantiles(Weights, Data, P)(
        ref NoAllocationContext context, scope auto ref Weights weights,
        scope auto ref Data data, scope auto ref P probabilities)
    {
        static if (interpretation == WeightInterpretation.frequency)
            import mir.stat.descriptive.univariate: query = rcFrequencyQuantile;
        else
            import mir.stat.descriptive.univariate: query = rcWeightedQuantile;
        return query!algorithm(
            data, weights, probabilities);
    }
}

/++
Accumulate weights against a prepared quantile axis without recalculating boundaries.
The counting weights need not be those used to construct the axis. They must be
finite and nonnegative; zero-weight observations are ignored, including nonfinite
values. Positive-weight observations must be finite. Shapes must match.
No quantile algorithm is selected here because the boundaries are already fixed.
+/
auto rcWeightedPercentogram(Counts = double, Data, Weights, Axis)(
    scope auto ref Data data, scope auto ref Weights weights, Axis axis)
    if (isQuantileAxis!Axis)
{
    import mir.stat.descriptive.histogram.api.factory: weightedPercentogramOnAxis;
    return weightedPercentogramOnAxis!(rchistogram, Counts)(
        weights, data, axis);
}

// Reuse prepared axes across counts, densities, weights, and read-only views.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testQuantileAxes;
    testQuantileAxes!(rcQuantileAxis, rcQuantileAxisFromBoundaries, rcpercentogram, rchistogram, rcWeightedQuantileAxis, rcWeightedPercentogram)();
}

// RC axes and bin views keep local construction storage alive.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static auto build()
    {
        double[3] edges = [0, 1, 2];
        return rcQuantileAxisFromBoundaries(edges);
    }
    auto axis = build();
    static auto view()
    {
        double[3] data = [0, 1, 2];
        return rcpercentogram(data, build()).bins();
    }
    auto bins = view();
    assert(bins[1].count == 2 && axis.index(1.5) == 1);
}

// Invalid input is rejected before counting; catches require @system.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testQuantileAxisRejections;
    testQuantileAxisRejections!(rcQuantileAxis, rcQuantileAxisFromBoundaries, rcpercentogram, rcWeightedPercentogram)();
}
