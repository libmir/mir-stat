/++
Construct histograms using a caller-selected allocator.

Use $(LREF makeHistogram) for counts or per-bin accumulator cells,
$(LREF makeRelativeFrequencyHistogram) for normalized counts, and
$(LREF makePercentogram) for quantile-based bins. The allocator is the first
argument; weighted variants take observations before weights.
$(LREF makeQuantileAxis) prepares reusable boundaries, and $(LREF makeMarginal)
projects joint counts onto selected axes.

Fixed count storage requires explicit disposal through the allocator after all
histograms and views using it are finished. Convenience percentograms and
quantile-axis owners provide dispose methods for their owned allocations.
Adaptive counts are an exception: they use reference-counted state and buffers,
independently of the supplied allocator, and must not be disposed through it.
See each factory for the ownership of its result and
$(MREF mir, stat, descriptive, histogram, api) for the storage-policy comparison.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.descriptive.histogram.api.custom;

private import mir.stat.descriptive.weighting: WeightInterpretation;

// Automatic weighted-percentogram resolution policy.
public import mir.stat.descriptive.histogram.api.factory: WeightedBinCountBasis;

private import mir.stat.descriptive.univariate: WeightedQuantileAlgo, QuantileAlgo;
private import mir.stat.descriptive.histogram.axis: isQuantileAxis;

// Joint numeric batches preserve pairing, numeric types, and axis lifetimes.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testJointNumericFactories;
    template makeHistogramAdapter(Options...)
    {
        static auto makeHistogramAdapter(Args...)(auto ref Args args)
        {
            SafeAllocator allocator;
            return makeHistogram!Options(allocator, args);
        }
    }
    template makeWeightedHistogramAdapter(Options...)
    {
        static auto makeWeightedHistogramAdapter(Args...)(auto ref Args args)
        {
            SafeAllocator allocator;
            return makeWeightedHistogram!Options(allocator, args);
        }
    }
    template makeRelativeFrequencyHistogramAdapter(Options...)
    {
        static auto makeRelativeFrequencyHistogramAdapter(Args...)(auto ref Args args)
        {
            SafeAllocator allocator;
            return makeRelativeFrequencyHistogram!Options(allocator, args);
        }
    }
    template makeWeightedRelativeFrequencyHistogramAdapter(Options...)
    {
        static auto makeWeightedRelativeFrequencyHistogramAdapter(Args...)(auto ref Args args)
        {
            SafeAllocator allocator;
            return makeWeightedRelativeFrequencyHistogram!Options(allocator, args);
        }
    }
    testJointNumericFactories!(makeHistogramAdapter, makeWeightedHistogramAdapter)();
    testJointNumericFactories!(makeRelativeFrequencyHistogramAdapter, makeWeightedRelativeFrequencyHistogramAdapter)();
}

// Joint shape failures precede allocation; insertion exceptions release counts.
version(mir_stat_test)
@system pure
unittest
{
    import std.meta: AliasSeq;
    import std.exception: assertThrown;
    import core.exception: AssertError;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    alias A = IntegralAxis!(int, AxisOptions());
    int[2] x = [0, 1], y = [0, 1], weights = [1, 2];
    int[1] shortInput = [0];
    static int fail(int value) @safe pure { throw new Exception("coordinate insertion"); }
    CountingAllocator allocator;
    static foreach (make; AliasSeq!(makeHistogram, makeRelativeFrequencyHistogram))
    {
        assertThrown!AssertError(make(allocator, x, shortInput, A(2, 0), A(2, 0)));
    }
    static foreach (make; AliasSeq!(makeWeightedHistogram, makeWeightedRelativeFrequencyHistogram))
    {
        assertThrown!AssertError(make(allocator, x, shortInput, weights, A(2, 0), A(2, 0)));
        assertThrown!AssertError(make(allocator, x, y, shortInput, A(2, 0), A(2, 0)));
    }
    assert(allocator.allocations == 0);
    static foreach (make; AliasSeq!(makeHistogram, makeRelativeFrequencyHistogram))
    {
        assertThrown!Exception(make(allocator, x, y[].sliced.map!fail, A(2, 0), A(2, 0)));
    }
    static foreach (make; AliasSeq!(makeWeightedHistogram, makeWeightedRelativeFrequencyHistogram))
    {
        assertThrown!Exception(make(allocator, x, y[].sliced.map!fail, weights, A(2, 0), A(2, 0)));
    }
    assert(allocator.allocations == 4 && allocator.releases == 4);
}

// Arrays preserve counting, counter selection, and observation/axis lifetimes.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testArrayHistogramFactories;
    template factory(Options...)
    {
        static auto factory(Args...)(auto ref Args args)
        {
            SafeAllocator allocator;
            return makeHistogram!Options(allocator, args);
        }
    }
    template relativeFactory(Options...)
    {
        static auto relativeFactory(Args...)(auto ref Args args)
        {
            SafeAllocator allocator;
            return makeRelativeFrequencyHistogram!Options(allocator, args);
        }
    }
    testArrayHistogramFactories!(factory, relativeFactory)();
}

private import mir.stat.descriptive.histogram.api.factory: HistogramBatchFactory, HistogramBatchKind, isSampleCellSelection, isAdaptiveCountSelection;
private mixin HistogramBatchFactory!(allocateCounts, releaseCounts) batchImplementation;

// Exercise shared batch insertion checks with caller-allocated cells and explicit disposal.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testSampleFactories;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    static auto factory(Cell, Args...)(auto ref Args args)
    {
        return makeHistogram!Cell(Mallocator.instance, args);
    }
    static auto weightedFactory(Cell, Args...)(auto ref Args args)
    {
        return makeWeightedHistogram!Cell(Mallocator.instance, args);
    }
    static void release(H)(ref H h) { Mallocator.instance.dispose(h.counts.field); }
    testSampleFactories!(factory, weightedFactory, release)();
}

// A safe allocator preserves safe construction; ref samples reach the cell
// without a copy, just as they do with direct putSample calls.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator: dispose;
    static struct Cell
    {
        int sum;
        void put(ref int sample) @safe pure nothrow @nogc
        {
            sum += sample;
            sample = 0;
        }
    }
    int[2] samples = [3, 7], coordinates = [0, 0];
    SafeAllocator allocator;
    auto h = makeHistogram!Cell(allocator, samples, coordinates,
        IntegralAxis!(int, AxisOptions())(1, 0));
    assert(h.counts[0].sum == 10);
    assert(samples == [0, 0]);
    allocator.dispose(h.counts.field);
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// Release partially populated custom storage when either insertion path throws.
version(mir_stat_test)
@system pure
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.exception: assertThrown;
    static struct Cell
    {
        int sum;
        void put(int sample) @safe pure
        {
            if (sample < 0) throw new Exception("invalid sample");
            sum += sample;
        }
        void put(int sample, int weight) @safe pure { put(sample * weight); }
    }
    alias A = IntegralAxis!(int, AxisOptions());
    int[2] samples = [3, -1], coordinates = [0, 0], weights = [1, 1];
    CountingAllocator allocator;
    assertThrown!Exception(makeHistogram!Cell(allocator, samples, coordinates, A(1, 0)));
    assert(allocator.allocations == 1 && allocator.releases == 1);
    assertThrown!Exception(makeWeightedHistogram!Cell(allocator, samples, coordinates, weights, A(1, 0)));
    assert(allocator.allocations == 2 && allocator.releases == 2);
}

private import mir.stat.descriptive.histogram.api.factory: HistogramFactory;
private mixin HistogramFactory!(allocateCounts, releaseCounts) implementation;
private import mir.stat.descriptive.histogram.api.factory: AxisHistogramFactory, areHistogramAxes;
private mixin AxisHistogramFactory!(allocateCounts, releaseCounts) axisImplementation;

private auto allocateCounts(T, Allocator)(ref Allocator allocator, size_t extent)
{
    import mir.ndslice.allocation: makeSlice;
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    static if (is(T == AdaptiveCounts!Initial, Initial))
    {
        import mir.stat.descriptive.histogram.internal.shared_counts: sharedCountSlice;
        return sharedCountSlice!Initial(extent);
    }
    else
        return makeSlice!T(allocator, extent);
}

private void releaseCounts(Allocator, Storage)(ref Allocator allocator, Storage counts)
{
    import std.experimental.allocator: dispose;
    import mir.stat.descriptive.histogram.internal.shared_counts: isSharedCountStorage;
    // Adaptive counts release their own RC owner, including during unwinding.
    static if (!isSharedCountStorage!Storage)
        allocator.dispose(counts.field);
}

/++
Allocate fixed counts with a caller-selected allocator.
AdaptiveCounts is an explicit exception: it uses reference-counted state and
buffers, independent of the supplied allocator. Do not dispose adaptive counts
through that allocator. Their proxies and views retain RC ownership. Use
makeHistogram!(AdaptiveCounts!(), RegularAxis)(allocator, data, n, low, high), or
makeHistogram!(AdaptiveCounts!())(allocator, axis, ...), to select this policy.
The allocation/disposal rules below apply to fixed counter and accumulator cells.

Use makeHistogram(allocator, data, axis) to count a built-in array or Mir slice
into an existing
axis. Each observation increments its selected bin. Release counts.field through
the same allocator after the histogram and its views are no longer used.
Accepts the same axis instances, axis templates, counter/coordinate overrides,
transforms, rules, and axis options as
$(REF rchistogram, mir, stat, descriptive, histogram, api, rc), with the allocator
as the first function argument.
Counts start at zero, including enabled underflow/overflow bins. All elements
of the observation array or slice are inserted into the one-dimensional histogram;
a multidimensional slice is not interpreted as joint coordinates.

To populate numeric joint counts, use makeHistogram(allocator, x, y, xAxis, yAxis),
with one coordinate collection per explicit axis. Arrays and Mir slices must
have matching ranks and shapes; strided slices are paired by logical position.
An optional leading numeric template argument selects the counter type.

Supply only axis instances after the allocator to allocate an empty histogram:
makeHistogram!Cell(allocator, axis, ...). Multiple axes produce joint storage.
Cell defaults to size_t. Numeric cells start at zero; accumulator structs retain
their default initialization. Dispose of counts.field through the same allocator
to destroy cells and release storage when no histogram or view uses it.

To summarize recorded samples, use makeHistogram!Cell(allocator, samples,
coordinates, axis), with one coordinate collection per axis followed by explicit
axis instances. Input shapes, cell insertion, and sample lifetime rules follow
$(REF histogram, mir, stat, descriptive, histogram, api, gc).

The allocator follows $(REF makeSlice, mir, ndslice, allocation) conventions.
It is passed by reference and is not stored in the result. The returned count
slice does not own its allocation: the caller must keep the storage valid and
release it through the same allocator when no histogram or view uses it.
Axis boundary ownership is unchanged.

If initialization or insertion throws, the factory disposes of the allocated
counts. Attributes are inferred from allocation, cleanup, and insertion;
allocators with `@system` deallocation make this factory `@system` as well.

Params:
    Options = axis template/type, counter/coordinate types, transforms, rules, and options, or an accumulator cell type
+/
template makeHistogram(Options...)
{
    import mir.ndslice.slice: Slice, SliceKind;
    import mir.stat.descriptive.histogram.traits: isAxis;
    import std.traits: isArray, isNumeric, Unqual;

    // Preserve the direct construction path for an explicitly supplied axis.
    // Shared overload dispatch is only needed when the axis must be deduced.
    /++
    Params:
        allocator = allocator instance providing allocation and deallocation
        observations = observations to count
        axis = axis defining the bins
    +/
    auto makeHistogram(Allocator, Iterator, size_t N, SliceKind kind, Axis)(
        ref Allocator allocator, Slice!(Iterator, N, kind) observations, Axis axis)
        if (isAxis!Axis && (!Options.length ||
            (Options.length == 1 && is(Options[0]) && (isNumeric!(Options[0]) || isAdaptiveCountSelection!Options))))
    {
        import mir.stat.descriptive.histogram.traits: storageExtent;
        import mir.stat.descriptive.histogram.api.factory: initializeHistogram;

        static if (Options.length)
            alias CountType = Unqual!(Options[0]);
        else
            alias CountType = size_t;
        auto counts = allocateCounts!CountType(allocator, storageExtent(axis));
        scope(failure) releaseCounts(allocator, counts);
        return initializeHistogram(counts, axis, observations);
    }

    /// ditto
    auto makeHistogram(Allocator, Data, Axis)(ref Allocator allocator,
        scope auto ref Data observations, Axis axis)
        if (isArray!Data && isAxis!Axis && (!Options.length ||
            (Options.length == 1 && is(Options[0]) && (isNumeric!(Options[0]) || isAdaptiveCountSelection!Options))))
    {
        import mir.ndslice.slice: sliced;
        return makeHistogram(allocator, observations[].sliced, axis);
    }

    // Borrow lvalue handles without an extra RC copy. Pass arguments directly:
    // core.lifetime.forward can hide borrowed-memory escapes from DIP1000.
    // Value arguments match the shared overloads and preserve escape inference.
    /++
    Params:
        allocator = allocator instance providing allocation and deallocation
        args = axis instances, an observation array or slice followed by axis construction arguments, or samples and coordinate collections followed by axis instances
    +/
    auto makeHistogram(Allocator, Args...)(ref Allocator allocator, auto ref Args args)
        if (areHistogramAxes!Args || !(Args.length == 2 && isAxis!(Args[1]) &&
            (!Options.length || (Options.length == 1 && is(Options[0]) && (isNumeric!(Options[0]) || isAdaptiveCountSelection!Options)))))
    {
        static if (areHistogramAxes!Args)
        {
            static assert(Options.length <= 1, "Axis-only construction accepts one cell type");
            return axisImplementation.axisFactory!Options(allocator, args);
        }
        else static if (isSampleCellSelection!Options)
            return batchImplementation.batchFactory!(Options[0], HistogramBatchKind.samples)(allocator, args);
        else static if (Options.length)
            return implementation.factory!Options(allocator, args);
        else
            return implementation.factory(allocator, args);
    }
}

/// Allocate and count without using the GC, then release the count storage.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;

    double[4] data = [0, 1, 2, 3];
    auto axis = RegularAxis!(double, AxisOptions())(2u, 0.0, 4.0);
    auto h = makeHistogram(Mallocator.instance, data[].sliced, axis);
    scope(exit) Mallocator.instance.dispose(h.counts.field);
    assert(h.counts == [2u, 2]);
    h.put(0.5);
    assert(h.counts == [3u, 2]);
}

/++
Pass built-in static or dynamic arrays directly, including const observations.
Construction reads the observations and owns fresh counts; no conversion to a
Mir slice is needed at the call site.
+/
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    const double[4] values = [0, 1, 1, 3];
    auto fromStatic = makeHistogram!RegularAxis(Mallocator.instance, values, 2u, 0.0, 4.0);
    scope(exit) Mallocator.instance.dispose(fromStatic.counts.field);
    auto fromDynamic = makeHistogram!RegularAxis(Mallocator.instance, values[], 2u, 0.0, 4.0);
    scope(exit) Mallocator.instance.dispose(fromDynamic.counts.field);
    assert(fromStatic.counts == [3, 1]);
    assert(fromDynamic.counts == fromStatic.counts);
}

/++
Pair coordinate collections elementwise to populate a joint histogram. Each
pair selects one bin; the first two pairs below both select (0, 1).
+/
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    alias A = IntegralAxis!(int, AxisOptions());
    int[3] x = [0, 0, 1], y = [1, 1, 0];
    auto h = makeHistogram(Mallocator.instance, x, y, A(2, 0), A(2, 0));
    scope(exit) Mallocator.instance.dispose(h.counts.field);
    assert(h.counts[0, 1] == 2);
    assert(h.counts[1, 0] == 1);
    assert(h.counts[0, 0] == 0);
}

/++
Select AdaptiveCounts!() when counts must widen automatically. This selection uses
RC-owned state and buffers, so the supplied allocator is not used for counts.
Do not dispose these counts through the allocator: their lifetime is automatic,
including saved proxies and views. Fixed counter types still use the allocator.
+/
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    alias A = IntegralAxis!(int, AxisOptions());
    int[255] values;
    auto h = makeHistogram!(AdaptiveCounts!())(Mallocator.instance, values, A(2, 0));
    auto saved = h.counts[0];
    h.put(0);
    assert(saved.count() == 256 && h.bins[0].count == 256);
    // No allocator.dispose: h and saved retain RC ownership.
}

// Adaptive custom-factory calls do not borrow or invoke the allocator.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testAdaptiveFactory;
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    static struct UnusedAllocator
    {
        void[] allocate(size_t) @system { assert(0, "Unexpected custom allocation"); }
        bool deallocate(void[]) @system { assert(0, "Unexpected custom disposal"); }
    }
    template factory(Options...)
    {
        static auto factory(Args...)(auto ref Args args)
        {
            UnusedAllocator allocator;
            return makeHistogram!Options(allocator, args);
        }
    }
    testAdaptiveFactory!factory();
    UnusedAllocator allocator;
    alias A = IntegralAxis!(int, AxisOptions());
    int[1] data;
    static assert(!__traits(compiles, makeWeightedHistogram!(AdaptiveCounts!())(allocator, data, data, A(2, 0))));
}

// Exercise shared empty-axis construction checks with caller-allocated cells.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testAxisOnlyFactory;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    static auto factory(Cell = size_t, Axes...)(Axes axes)
    {
        return makeHistogram!Cell(Mallocator.instance, axes);
    }
    static void release(H)(ref H h) { Mallocator.instance.dispose(h.counts.field); }
    testAxisOnlyFactory!(factory, release)();
}

/// Select an axis template while retaining caller-controlled allocation.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;

    double[5] values = [-1, 0, 1, 2, 4];
    enum options = AxisOptions(false, true, true);
    auto h = makeHistogram!(ulong, double, RegularAxis, options)(
        Mallocator.instance, values[].sliced, 2u, 0.0, 4.0);
    scope(exit) Mallocator.instance.dispose(h.counts.field);
    assert(h.counts == [1UL, 2, 1, 1]);
}


/// Compute quantile boundaries separately to count observations in equal-probability intervals.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: makeQuantile;
    import mir.stat.descriptive.histogram.axis: VariableAxis;
    import std.math: nextUp;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;

    double[8] values = [0, 1, 2, 3, 4, 8, 12, 16];
    double[5] levels = [0, 0.25, 0.5, 0.75, 1];
    // Replace this calculation with your preferred quantiles or supplied edges.
    auto boundaries = makeQuantile(Mallocator.instance, values[].sliced, levels[].sliced);
    scope(exit) Mallocator.instance.dispose(boundaries.field);
    assert(boundaries == [0.0, 1.75, 3.5, 9.0, 16.0]);
    // Combine duplicate quantiles first if the data contain ties.
    // Include the maximum in the final left-closed, right-open bin.
    boundaries[$ - 1] = nextUp(boundaries[$ - 1]);
    auto h = makeHistogram!VariableAxis(Mallocator.instance, values[].sliced, boundaries);
    // Release counts before boundaries; neither may be used after disposal.
    scope(exit) Mallocator.instance.dispose(h.counts.field);
    assert(h.counts == [2, 2, 2, 2]);
    h.put(1.0);
    assert(h.counts == [3, 2, 2, 2]);
}

/++
Combine sensor reports by region, weighting each report by the number of readings
it represents. Allocate cells without the GC, then dispose of the entire cell
buffer after all uses of the histogram and its views have finished.
+/
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.math.sum: Summation;
    import mir.stat.descriptive.univariate.means: WMeanAccumulator, AssumeWeights;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    alias Cell = WMeanAccumulator!(double, Summation.pairwise, AssumeWeights.primary);
    auto latitude = RegularAxis!(double, AxisOptions())(2, 0.0, 2.0);
    auto longitude = latitude;
    auto readings = makeHistogram!Cell(Mallocator.instance, latitude, longitude);
    scope(exit) Mallocator.instance.dispose(readings.counts.field);
    readings.putWeightedSample(10.0, 0.5, 1.5, 2.0);
    readings.putWeightedSample(30.0, 0.5, 1.5, 6.0);
    assert(readings.counts[0, 1].wmean == 25.0);
}

version(mir_stat_test)
private struct CountingAllocator
{
    import std.experimental.allocator.mallocator: Mallocator;
    enum alignment = Mallocator.alignment;
    size_t allocations;
    size_t releases;
    size_t lastBytes;

    void[] allocate(size_t bytes) @safe pure nothrow @nogc
    {
        ++allocations;
        lastBytes = bytes;
        return Mallocator.instance.allocate(bytes);
    }

    bool deallocate(void[] memory) @system pure nothrow @nogc
    {
        ++releases;
        return Mallocator.instance.deallocate(memory);
    }
}

// A GC-backed allocator whose release operation leaves reclamation to the GC.
// This permits testing genuine @safe allocation and cleanup without @trusted
// wrappers around manual frees, which could invalidate aliases.
version(mir_stat_test)
private struct SafeAllocator
{
    import std.experimental.allocator.gc_allocator: GCAllocator;
    enum alignment = GCAllocator.alignment;
    size_t allocations;
    size_t releases;

    void[] allocate(size_t bytes) @safe pure nothrow
    {
        ++allocations;
        return GCAllocator.instance.allocate(bytes);
    }

    bool deallocate(void[] memory) @safe pure nothrow @nogc
    {
        ++releases;
        return true;
    }
}

// A failed cell merge releases the partially populated marginal.
version(mir_stat_test)
@system pure
unittest
{
    import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.exception: assertThrown;
    static struct Cell
    {
        int value;
        bool fail;
        void put(ref const Cell source) @safe pure
        {
            if (source.fail) throw new Exception("cell merge failure");
            value += source.value;
        }
    }
    alias A = IntegralAxis!(int, AxisOptions());
    Cell[2][2] cells;
    cells[0][0].value = 3;
    cells[0][1].fail = true;
    auto source = HistogramAccumulator!(typeof(cells), A, A)(cells, A(2, 0), A(2, 0));
    CountingAllocator allocator;
    assertThrown!Exception(makeMarginal!0(allocator, source));
    assert(allocator.allocations == 1 && allocator.releases == 1);
    assert(source.counts[0][0].value == 3 && source.counts[0][1].fail);
}

// Safety depends on the allocator's contract, including its release operation.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import mir.math.sum: Summator, Summation;
    import std.experimental.allocator: dispose;
    alias Cell = Summator!(double, Summation.pairwise);
    alias A = IntegralAxis!(int, AxisOptions());
    SafeAllocator allocator;
    auto h = makeHistogram!Cell(allocator, A(2, 0), A(2, 0));
    h.putSample(7.0, 0, 1);
    assert(h.bins[1].value.sum == 7.0);
    allocator.dispose(h.counts.field);
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// A safe allocator supports joint construction and marginalization with balanced releases.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator: dispose;
    alias A = IntegralAxis!(int, AxisOptions());
    SafeAllocator allocator;
    auto h = makeHistogram!uint(allocator, A(2, 0), A(2, 0));
    h.put(0, 0);
    h.put(0, 1);
    auto summary = makeMarginal!0(allocator, h);
    assert(summary.counts == [2u, 0u]);
    allocator.dispose(summary.counts.field);
    allocator.dispose(h.counts.field);
    assert(allocator.allocations == 2 && allocator.releases == 2);
}

// Explicit disposal destroys every initialized cell, including unused cells.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator: dispose;
    static struct Cell
    {
        size_t* destroyed;
        int marker = 17;
        ~this() @safe pure nothrow @nogc
        {
            assert(marker == 17);
            if (destroyed) ++*destroyed;
        }
    }
    alias A = IntegralAxis!(int, AxisOptions(false, true, true));
    CountingAllocator allocator;
    size_t destroyed;
    auto h = makeHistogram!Cell(allocator, A(2, 0), A(2, 0));
    foreach (ref cell; h.counts.field)
        cell.destroyed = &destroyed;
    allocator.dispose(h.counts.field);
    assert(destroyed == 16);
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// Overflow must be rejected before invoking the allocator.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import core.exception: AssertError;
    static struct Axis
    {
        alias BinType = int;
        size_t N_bin;
        size_t index(int value) const @safe pure nothrow @nogc { return 0; }
    }
    CountingAllocator allocator;
    bool rejected;
    {
        import std.experimental.allocator: dispose;
        CountingAllocator validAllocator;
        auto h = makeHistogram!uint(validAllocator, Axis(1));
        h.put(0);
        assert(h.counts[0] == 1);
        validAllocator.dispose(h.counts.field);
        assert(validAllocator.allocations == 1 && validAllocator.releases == 1);
    }
    try { auto h = makeHistogram!uint(allocator, Axis(size_t.max)); }
    catch (AssertError) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { auto h = makeHistogram!uint(allocator, Axis(size_t.max), Axis(2)); }
    catch (AssertError) { rejected = true; }
    assert(rejected);
    assert(allocator.allocations == 0 && allocator.releases == 0);
}

// If copying axes fails after allocation, release the cell storage.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    struct Allocator
    {
        CountingAllocator base;
        bool* allocated;
        enum alignment = CountingAllocator.alignment;
        void[] allocate(size_t bytes) @safe pure nothrow @nogc
        {
            auto memory = base.allocate(bytes);
            *allocated = true;
            return memory;
        }
        bool deallocate(void[] memory) @system pure nothrow @nogc
        {
            return base.deallocate(memory);
        }
    }
    static struct Axis
    {
        alias BinType = int;
        enum N_bin = 2;
        const(bool)* allocated;
        Axis lightConst() const @safe pure nothrow @nogc { return Axis(allocated); }
        size_t index(int value) const @safe pure nothrow @nogc { return 0; }
        this(this) @safe pure
        {
            if (*allocated) throw new Exception("axis copy after allocation");
        }
    }
    bool allocated;
    Allocator allocator;
    allocator.allocated = &allocated;
    assertThrown!Exception(makeHistogram(allocator, Axis(&allocated)));
    assert(allocator.base.allocations == 1 && allocator.base.releases == 1);

    import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
    allocated = false;
    uint[2][2] counts;
    auto source = HistogramAccumulator!(typeof(counts), Axis, Axis)(
        counts, Axis(&allocated), Axis(&allocated));
    source.put(0, 0);
    assert(source.counts[0][0] == 1);
    assertThrown!Exception(makeMarginal!0(allocator, source));
    assert(allocator.base.allocations == 2 && allocator.base.releases == 2);
}

// Projection succeeds, but copying its axes into the RF wrapper can still fail.
version(mir_stat_test)
@system pure
unittest
{
    import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
    import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
    import std.exception: assertThrown;
    import std.experimental.allocator: dispose;
    static struct State { uint* counts; }
    static struct Allocator
    {
        CountingAllocator base;
        State* state;
        enum alignment = CountingAllocator.alignment;
        void[] allocate(size_t bytes) @system pure nothrow @nogc
        {
            auto memory = base.allocate(bytes);
            state.counts = cast(uint*) memory.ptr;
            return memory;
        }
        bool deallocate(void[] memory) @system pure nothrow @nogc
        {
            state.counts = null;
            return base.deallocate(memory);
        }
    }
    static struct Axis
    {
        alias BinType = int;
        enum N_bin = 1;
        const(State)* state;
        Axis lightConst() const @safe pure nothrow @nogc { return Axis(state); }
        size_t index(int value) const @safe pure nothrow @nogc { return 0; }
        this(this) @safe pure
        {
            if (state.counts !is null && *state.counts != 0)
                throw new Exception("axis copy after projection");
        }
    }
    State state;
    Allocator allocator;
    allocator.state = &state;
    uint[1][1] counts;
    auto source = HistogramAccumulator!(typeof(counts), Axis, Axis)(
        counts, Axis(&state), Axis(&state));
    source.put(0, 0);
    auto relative = RelativeFrequencyAccumulator!(typeof(counts), Axis, Axis)(
        source.counts, source.axis);

    // The same axis and allocator successfully produce an ordinary marginal.
    auto projected = makeMarginal!0(allocator, source);
    assert(projected.counts[0] == 1);
    allocator.dispose(projected.counts.field);
    assert(allocator.base.allocations == 1 && allocator.base.releases == 1);

    // Only the subsequent wrapper construction copies the populated axis.
    assertThrown!Exception(makeMarginal!0(allocator, relative));
    assert(allocator.base.allocations == 2 && allocator.base.releases == 2);
    assert(state.counts is null);
    assert(relative.total == 1 && relative.counts[0][0] == 1);
}

// Safety depends on the allocator's contract, including its release operation.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.experimental.allocator: dispose;

    SafeAllocator allocator;
    double[4] values = [0, 1, 2, 3];
    auto h = makeHistogram(allocator, values[].sliced,
        RegularAxis!(double, AxisOptions())(2u, 0.0, 4.0));
    assert(allocator.allocations == 1 && allocator.releases == 0);
    assert(h.counts == [2, 2]);
    allocator.dispose(h.counts.field);
    assert(allocator.releases == 1);
}

// A stateful allocator is not copied; every float counter starts at zero.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.meta: AliasSeq;
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.experimental.allocator: dispose;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        CountingAllocator allocator;
        double[0] empty;
        alias Axis = RegularAxis!(double, AxisOptions(false, true, true));
        auto h = makeHistogram!T(allocator, empty[].sliced, Axis(3, 0.0, 3.0));
        assert(allocator.allocations == 1 && allocator.releases == 0);
        assert(allocator.lastBytes == 5 * T.sizeof);
        assert(h.counts == [0, 0, 0, 0, 0]);
        h.put(-1.0, 0.5, 2.5, 3.0);
        assert(h.counts == [1, 1, 0, 1, 1]);
        allocator.dispose(h.counts.field);
        assert(allocator.releases == 1);
    }}
}

// Release exactly once if insertion fails after allocation.
version(mir_stat_test)
@system pure
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.exception: assertThrown;

    static double failOnTwo(double x) @safe pure
    {
        if (x == 2) throw new Exception("test insertion failure");
        return x;
    }
    double[3] values = [0, 1, 2];
    CountingAllocator allocator;
    assertThrown!Exception(makeHistogram(allocator,
        values[].sliced.map!failOnTwo, RegularAxis!(double, AxisOptions())(3u, 0.0, 3.0)));
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// Observation layout does not change the allocation shape of a one-axis histogram.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.stat.descriptive.histogram.axis: RegularAxis, AxisOptions;
    import std.experimental.allocator: dispose;

    double[6] values = [0.5, 0.25, 1.5, 0.25, 2.5, 0.25];
    auto matrix = values[].sliced(3, 2);
    auto axis = RegularAxis!(double, AxisOptions())(3u, 0.0, 3.0);
    CountingAllocator allocator;
    auto all = makeHistogram(allocator, matrix.transposed, axis);
    scope(exit) allocator.dispose(all.counts.field);
    auto column = makeHistogram(allocator, matrix.transposed[0], axis);
    scope(exit) allocator.dispose(column.counts.field);
    assert(all.counts == [4, 1, 1]);
    assert(column.counts == [1, 1, 1]);
    assert(allocator.allocations == 2);
}

// Borrowed boundaries cannot escape; a local allocator handle is not retained.
version(mir_stat_test)
// Check borrowed and owning axis lifetimes with a safe custom allocator.
version(mir_stat_test_lifetime)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.allocation: rcslice;
    import mir.stat.descriptive.histogram.axis: VariableAxis, RegularAxis, AxisOptions;
    import mir.rc.array: RCI;

    static assert(!__traits(compiles, () @safe {
        SafeAllocator allocator;
        double[3] edges = [0, 1, 3];
        double[1] values = [0.5];
        auto axis = VariableAxis!(double*, AxisOptions())(edges[].sliced);
        auto h = makeHistogram(allocator, values[].sliced, axis);
        return h;
    }));

    static auto owned() @safe pure nothrow
    {
        SafeAllocator allocator;
        double[3] edges = [0, 1, 3];
        double[1] values = [0.5];
        auto axis = VariableAxis!(RCI!double, AxisOptions())(rcslice!double(edges[]));
        // This allocator uses GC-backed memory, which survives the local handle.
        return makeHistogram(allocator, values[].sliced, axis);
    }
    auto h = owned();
    assert(h.counts == [1, 0]);
    h.put(2.0);
    assert(h.counts == [1, 1]);
    assert(h.axis[0].bin(1).high == 3.0);
}

// Adapt the public API to the common behavioral suite. GC-backed test storage
// survives the local allocator handle and needs no explicit manual free.
version(mir_stat_test)
package template customHistogramForTests(Options...)
{
    auto customHistogramForTests(Args...)(auto ref Args args)
    {
        SafeAllocator allocator;
        return makeHistogram!Options(allocator, args);
    }
}

// Rules run before allocation; forwarding preserves the caller's allocator.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis, TransformAxis;
    import mir.math.common: log2, exp2;
    import std.experimental.allocator: dispose;

    CountingAllocator allocator;
    double[4] values = [1, 2, 4, 8];
    static uint two(S)(S data) { return 2; }
    auto regular = makeHistogram!(RegularAxis, two)(allocator, values[].sliced, 0.0, 10.0);
    scope(exit) allocator.dispose(regular.counts.field);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    assert(regular.counts == [3, 1]);
    auto transformed = makeHistogram!(TransformAxis, log2, exp2, two)(
        allocator, values[].sliced, 1.0, 16.0);
    scope(exit) allocator.dispose(transformed.counts.field);
    assert(allocator.allocations == 2 && allocator.releases == 0);
    assert(transformed.counts == [2, 2]);
}

// Failure before allocation does not release storage; failure after it does.
version(mir_stat_test)
@system pure
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.exception: assertThrown;

    static uint failRule(S)(S data) { throw new Exception("test rule failure"); }
    static double failValue(double x) @safe pure
    {
        throw new Exception("test insertion failure");
    }
    double[2] values = [0, 1];
    CountingAllocator allocator;
    assertThrown!Exception(makeHistogram!(RegularAxis, failRule)(
        allocator, values[].sliced, 0.0, 2.0));
    assert(allocator.allocations == 0 && allocator.releases == 0);
    assertThrown!Exception(makeHistogram!RegularAxis(
        allocator, values[].sliced.map!failValue, 2u, 0.0, 2.0));
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// A local allocator's type and local transform aliases do not require copies.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: TransformAxis;
    import mir.math.common: log2, exp2;

    struct LocalAllocator
    {
        SafeAllocator backing;
        @disable this(this);
        void[] allocate(size_t bytes) @safe pure nothrow { return backing.allocate(bytes); }
        bool deallocate(void[] memory) @safe pure nothrow @nogc { return backing.deallocate(memory); }
    }
    LocalAllocator allocator;
    double[4] values = [1, 2, 4, 8];
    auto h = makeHistogram!(TransformAxis, x => log2(x), x => exp2(x))(
        allocator, values[].sliced, 2u, 1.0, 16.0);
    assert(allocator.backing.allocations == 1);
    assert(h.counts == [2, 2]);
    // Cleanup must also use the original noncopyable allocator instance.
    import std.experimental.allocator: dispose;
    assert(allocator.backing.releases == 0);
    allocator.dispose(h.counts.field);
    assert(allocator.backing.releases == 1);
}

// Convenience construction borrows stack boundaries for the result's lifetime.
version(mir_stat_test)
// Borrowed boundaries support local updates but cannot escape through the factory.
version(mir_stat_test_lifetime)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: VariableAxis;

    SafeAllocator allocator;
    double[3] edges = [0, 1, 3];
    double[2] values = [0.5, 2.0];
    auto h = makeHistogram!(uint, VariableAxis)(allocator,
        values[].sliced, edges[].sliced);
    assert(h.counts == [1u, 1]);
    h.put(2.5);
    assert(h.counts == [1u, 2]);

    static assert(!__traits(compiles, () @safe {
        SafeAllocator allocator;
        double[3] edges = [0, 1, 3];
        double[1] values = [0.5];
        return makeHistogram!(uint, VariableAxis)(allocator,
            values[].sliced, edges[].sliced);
    }));
}

// An owning boundary handle can outlive the caller's copy and allocator handle.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.allocation: rcslice;
    import mir.stat.descriptive.histogram.axis: VariableAxis;

    static auto fromLvalue() @safe pure nothrow
    {
        SafeAllocator allocator;
        double[1] values = [0.5];
        auto edges = rcslice!double([0.0, 1.0, 3.0]);
        auto h = makeHistogram!(uint, VariableAxis)(allocator, values[].sliced, edges);
        assert(edges.length == 3 && edges[2] == 3.0);
        // The histogram must retain its own owner when this handle is released.
        edges = typeof(edges).init;
        return h;
    }
    static auto fromTemporary() @safe pure nothrow
    {
        SafeAllocator allocator;
        double[1] values = [0.5];
        return makeHistogram!(uint, VariableAxis)(allocator, values[].sliced,
            rcslice!double([0.0, 1.0, 3.0]));
    }
    auto h = fromLvalue();
    auto temporary = fromTemporary();
    h.put(2.0);
    temporary.put(2.0);
    assert(h.counts == [1u, 1]);
    assert(temporary.counts == [1u, 1]);
}

/++
Construct a relative-frequency accumulator with caller-allocated count storage.
Accepts the numeric-count forms and axis options of $(LREF makeHistogram).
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

Counts are exposed read-only to prevent updates that bypass the running total.
For fixed counts, recover the allocated element type for final disposal with
allocator.dispose(cast(typeof(result).CountType[]) result.counts.field).
Use that cast only for cleanup after the result and its views are no longer used.
The caller owns the count allocation and must release it through the same
allocator after all uses of the accumulator and its views. The allocator is
not retained. Construction failure releases allocated counts.

Select AdaptiveCounts!() (or AdaptiveCounts!ushort, !uint, or !ulong) in place
of a fixed counter type for automatically widening unweighted counts. Counts use
RC ownership; the total remains ulong and must fit in that type. Weighted
insertion and merging are unavailable for adaptive counts.
The allocator is not used for adaptive counts, which require no explicit disposal.
+/
template makeRelativeFrequencyHistogram(Options...)
{
    auto makeRelativeFrequencyHistogram(Allocator, Args...)(ref Allocator allocator, auto ref Args args)
    {
        import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
        import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
        auto h = makeHistogram!Options(allocator, args);
        scope(failure) releaseCounts(allocator, h.counts);
        static if (is(typeof(h) == HistogramAccumulator!Types, Types...))
            return RelativeFrequencyAccumulator!Types(h.counts, h.axis);
    }
}

/// Construct relative frequencies directly and keep the total updated.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.experimental.allocator.mallocator: Mallocator;
    double[4] values = [0, 1, 1, 3];
    auto f = makeRelativeFrequencyHistogram!RegularAxis(Mallocator.instance, values[].sliced, 2u, 0.0, 4.0);
    // Counts are read-only; the cast is solely for final manual deallocation.
    scope(exit) Mallocator.instance.deallocate(cast(void[]) f.counts.field);
    assert(f.total == 4);
    assert(f.relativeFrequency(0) == 0.75);
    f.put(3.5);
    assert(f.total == 5);
    assert(f.relativeFrequency(1) == 0.4);
}


/// Use your own quantile boundaries for percentogram densities.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.descriptive.univariate: makeQuantile;
    import mir.stat.descriptive.histogram.axis: VariableAxis;
    import std.math: nextUp;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;

    double[8] values = [0, 1, 2, 3, 4, 8, 12, 16];
    double[5] levels = [0, 0.25, 0.5, 0.75, 1];
    // Replace this calculation with your preferred quantiles or supplied edges.
    auto boundaries = makeQuantile(Mallocator.instance, values[].sliced, levels[].sliced);
    scope(exit) Mallocator.instance.dispose(boundaries.field);
    assert(boundaries == [0.0, 1.75, 3.5, 9.0, 16.0]);
    // Combine duplicate quantiles first if the data contain ties.
    // Include the maximum in the final left-closed, right-open bin.
    boundaries[$ - 1] = nextUp(boundaries[$ - 1]);
    auto f = makeRelativeFrequencyHistogram!VariableAxis(Mallocator.instance, values[].sliced, boundaries);
    // Release counts before boundaries; neither may be used after disposal.
    scope(exit) Mallocator.instance.dispose(cast(typeof(f).CountType[]) f.counts.field);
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
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    double[4] values = [0, 1, 2, 3];
    auto f = makeRelativeFrequencyHistogram!(AdaptiveCounts!(), RegularAxis)(Mallocator.instance, values[].sliced, 2u, 0.0, 4.0);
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
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    alias A = IntegralAxis!(int, AxisOptions());
    auto f = makeRelativeFrequencyHistogram!double(Mallocator.instance, A(2, 0), A(2, 0));
    // Counts are read-only; cast only for final manual deallocation.
    scope(exit) Mallocator.instance.deallocate(cast(void[]) f.counts.field);
    assert(f.total == 0);
    f.put(0, 1);
    f.put(1, 0);
    assert(f.total == 2);
    assert(f.relativeFrequency(0, 1) == 0.5);
    f.putWeighted(0, 1, 0.5);
    assert(f.total == 2.5);
    assert(f.relativeFrequency(0, 1) == 0.6);
}

version(mir_stat_test)
package template customRelativeFrequencyForTests(Options...)
{
    auto customRelativeFrequencyForTests(Args...)(auto ref Args args)
    {
        SafeAllocator allocator;
        return makeRelativeFrequencyHistogram!Options(allocator, args);
    }
}

// Custom construction retains allocator identity and releases on insertion failure.
version(mir_stat_test)
@system pure
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.exception: assertThrown;

    static double fail(double value) @safe pure { throw new Exception("insertion"); }
    CountingAllocator allocator;
    double[2] values = [0.5, 1.5];
    assertThrown!Exception(makeRelativeFrequencyHistogram!RegularAxis(
        allocator, values[].sliced.map!fail, 2u, 0.0, 2.0));
    assert(allocator.allocations == 1 && allocator.releases == 1);
    auto f = makeRelativeFrequencyHistogram!RegularAxis(
        allocator, values[].sliced, 2u, 0.0, 2.0);
    assert(allocator.allocations == 2 && allocator.releases == 1);
    assert(f.total == 2 && f.relativeFrequency(0) == 0.5);
    allocator.deallocate(cast(void[]) f.counts.field);
    assert(allocator.releases == 2);
}

// Conversion failure after insertion must release the completed count allocation.
version(mir_stat_test)
@system pure
unittest
{
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;

    struct ThrowingCopyAxis
    {
        alias CountType = uint;
        alias BinType = double;
        enum N_bin = 1;
        bool populated;

        size_t index(double value) @safe pure nothrow @nogc
        {
            populated = true;
            return 0;
        }

        this(this) @safe pure
        {
            if (populated)
                throw new Exception("axis copy after insertion");
        }
    }

    CountingAllocator allocator;
    double[1] values = [0.5];
    // Plain construction succeeds: the exception is specific to copying the
    // populated axis when the relative-frequency wrapper is constructed.
    auto h = makeHistogram(allocator, values[].sliced, ThrowingCopyAxis());
    assert(h.counts[0] == 1);
    allocator.deallocate(cast(void[]) h.counts.field);
    assert(allocator.allocations == 1 && allocator.releases == 1);

    assertThrown!Exception(makeRelativeFrequencyHistogram(
        allocator, values[].sliced, ThrowingCopyAxis()));
    assert(allocator.allocations == 2 && allocator.releases == 2);

    uint[1] weights = [2];
    auto weighted = makeWeightedHistogram(allocator, values, weights, ThrowingCopyAxis());
    assert(weighted.counts[0] == 2);
    allocator.deallocate(cast(void[]) weighted.counts.field);
    assert(allocator.allocations == 3 && allocator.releases == 3);
    assertThrown!Exception(makeWeightedRelativeFrequencyHistogram(
        allocator, values, weights, ThrowingCopyAxis()));
    assert(allocator.allocations == 4 && allocator.releases == 4);
}

/++
A manually managed percentogram and the original allocations backing it.
Use `histogram` for counts, relative frequencies, densities, and traversal.
Call `dispose` exactly once across all copies, through the original allocator,
after all aliases and borrowed views have finished using either allocation.
The allocator is not retained; boundaries and fixed counts have no automatic
destructor cleanup. Adaptive counts have automatic RC cleanup, but boundaries
still require dispose.
Copies share storage; do not update independent copies of the accumulator.
+/
struct AllocatedPercentogram(Histogram, BoundaryStorage, CountStorage)
{
    /// Existing relative-frequency accumulator; do not replace it while storage is in use.
    Histogram histogram;
    private BoundaryStorage boundaries;
    private CountStorage counts;
    private bool active;

    private this(Histogram value, BoundaryStorage edges, CountStorage storage)
    {
        histogram = value;
        boundaries = edges;
        counts = storage;
        active = true;
    }

    /++
    Release fixed counts and the original boundary allocation through the same allocator.
    Adaptive counts release their RC ownership automatically.
    Duplicate compaction does not shorten the allocation passed to cleanup.
    Repeated disposal of this instance is harmless; other copies become invalid.
    Deallocation must not throw. Attributes follow the allocator's operations.
    +/
    void dispose(Allocator)(ref Allocator allocator)
    {
        import std.experimental.allocator: dispose;
        if (!active) return;
        releaseCounts(allocator, counts);
        allocator.dispose(boundaries.field);
        counts = CountStorage.init;
        boundaries = BoundaryStorage.init;
        histogram = Histogram.init;
        active = false;
    }
}

private import mir.stat.descriptive.histogram.api.factory: WeightedHistogramFactory;
private mixin WeightedHistogramFactory!(allocateCounts, releaseCounts) weightedImplementation;

/++
Construct a weighted histogram with caller-allocated counts.
Supply observations, weights, and the usual histogram axis arguments after the allocator.
Built-in arrays and Mir slices are accepted. Their shapes must match; matching
multidimensional slices are traversed elementwise into a one-axis histogram.
For joint counts, use makeWeightedHistogram(allocator, x, y, weights, xAxis, yAxis).
Supply one coordinate collection per explicit axis. All coordinate collections
and weights must have matching ranks and shapes. The default counter type
remains double; an explicit leading numeric type overrides it.
Weights must be finite, nonnegative, and implicitly convertible to the counter
type. Axis templates default to `double` counters, independently of the bin-count
argument. An explicit leading counter type overrides this default, including with a supplied
axis instance or concrete axis type. Axes never select counter storage.
Integral counters require integral weights. Counts must accommodate their sums.
Bin-count rules operate on observations, without weighting the rule itself.
Axis ownership and explicit count disposal follow $(LREF makeHistogram).

With an accumulator Cell type, makeWeightedHistogram!Cell(allocator, samples,
coordinates, weights, axis) summarizes weighted measurements. Supply one
coordinate collection per axis and then explicit axis instances. Argument
ordering, cell insertion, shape, and lifetime rules follow
$(REF weightedHistogram, mir, stat, descriptive, histogram, api, gc).
+/
template makeWeightedHistogram(Options...)
{
    static assert(!isAdaptiveCountSelection!Options,
        "AdaptiveCounts supports only unweighted histogram construction");
    auto makeWeightedHistogram(Allocator, Args...)(ref Allocator allocator, auto ref Args args)
    {
        import mir.stat.descriptive.histogram.api.factory: weightedHistogramWeightIndex;
        enum weightIndex = weightedHistogramWeightIndex!(isSampleCellSelection!Options, Args);
        static if (isSampleCellSelection!Options)
            return batchImplementation.batchFactory!(Options[0], HistogramBatchKind.weightedSamples)(
                allocator, args[weightIndex], args[0 .. weightIndex], args[weightIndex + 1 .. $]);
        else
            return weightedImplementation.weightedFactory!Options(
                allocator, args[weightIndex], args[0 .. weightIndex], args[weightIndex + 1 .. $]);
    }
}

/// Total observation weights in two equal-width bins.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[3] observations = [0.25, 0.75, 1.25];
    double[3] weights = [0.5, 1.5, 2.0];
    auto h = makeWeightedHistogram!RegularAxis(
        Mallocator.instance, observations, weights, 2u, 0.0, 2.0);
    scope(exit) Mallocator.instance.dispose(h.counts.field);
    assert(h.counts == [2.0, 2.0]);
}

/++
Populate weighted accumulator cells with
`makeWeightedHistogram!Cell(allocator, samples, coordinates..., weights, axes...)`.
Supply one coordinate collection per axis. Corresponding elements select a
joint bin and update its cell with the sample and weight.

For example, combine sensor reports on a two-dimensional grid. Each measurement
is a report's mean reading, and its weight is the number of readings represented.
The integer latitude and longitude coordinates identify grid cells. At (0, 1),
the combined mean is (2 * 10 + 6 * 30) / (2 + 6) = 25; at (1, 0), it is 50.
WMeanAccumulator retains the total weight and weighted sum for each cell.
Allocate the cells with Mallocator and dispose of the entire cell buffer after
all uses of the histogram and its views have finished.
+/
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.univariate.means: WMeanAccumulator, AssumeWeights;
    import mir.math.sum: Summation;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[3] weights = [2, 6, 1];
    double[3] measurements = [10, 30, 50];
    int[3] latitude = [0, 0, 1], longitude = [1, 1, 0];
    alias A = IntegralAxis!(int, AxisOptions());
    alias Cell = WMeanAccumulator!(double, Summation.pairwise, AssumeWeights.primary);
    auto readings = makeWeightedHistogram!Cell(
        Mallocator.instance, measurements, latitude, longitude, weights,
        A(2, 0), A(2, 0));
    scope(exit) Mallocator.instance.dispose(readings.counts.field);
    assert(readings.counts[0, 1].wmean == 25);
    assert(readings.counts[1, 0].wmean == 50);
}

/++
For weighted joint counts, pass all coordinate collections, then weights,
then axis instances. Each bin stores
the sum of weights for its coordinate pairs.
+/
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    alias A = IntegralAxis!(int, AxisOptions());
    int[3] x = [0, 0, 1], y = [1, 1, 0];
    double[3] weights = [0.5, 1.5, 3.0];
    auto h = makeWeightedHistogram(Mallocator.instance, x, y, weights, A(2, 0), A(2, 0));
    scope(exit) Mallocator.instance.dispose(h.counts.field);
    assert(h.counts[0, 1] == 2.0);
    assert(h.counts[1, 0] == 3.0);
    assert(h.counts[0, 0] == 0);
}

/++
Construct relative frequencies from weighted counts. Accepts the numeric-count
arguments and counter-type choices of $(LREF makeWeightedHistogram). The total is the sum of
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
Count ownership and final disposal of the read-only count view follow
$(LREF makeRelativeFrequencyHistogram).
+/
template makeWeightedRelativeFrequencyHistogram(Options...)
{
    static assert(!isAdaptiveCountSelection!Options,
        "AdaptiveCounts supports only unweighted histogram construction");
    auto makeWeightedRelativeFrequencyHistogram(Allocator, Args...)(ref Allocator allocator, auto ref Args args)
    {
        import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
        import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
        auto h = makeWeightedHistogram!Options(allocator, args);
        scope(failure) releaseCounts(allocator, h.counts);
        static if (is(typeof(h) == HistogramAccumulator!Types, Types...))
            return RelativeFrequencyAccumulator!Types(h.counts, h.axis);
    }
}

/// Construct weighted relative frequencies, then release the caller-allocated counts.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[3] observations = [0.25, 0.75, 1.25];
    double[3] weights = [0.5, 1.5, 2.0];
    auto f = makeWeightedRelativeFrequencyHistogram!RegularAxis(Mallocator.instance, observations, weights, 2u, 0.0, 2.0);
    // Counts are read-only; cast only for final manual deallocation.
    scope(exit) Mallocator.instance.deallocate(cast(void[]) f.counts.field);
    assert(f.total == 4.0);
    assert(f.relativeFrequency(0) == 0.5);
    // Later weighted observations update both the bin and the denominator.
    f.putWeighted(0.25, 2.0);
    assert(f.total == 6.0);
    assert(f.relativeFrequency(0) == 2.0 / 3);
}

// A safe allocator supports weighted counting and releases the count buffer once.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.experimental.allocator: dispose;
    SafeAllocator allocator;
    double[2] data = [0.5, 1.5];
    uint[2] weights = [1, 2];
    auto h = makeWeightedHistogram!RegularAxis(allocator, data, weights, 2u, 0.0, 2.0);
    assert(h.counts == [1, 2]);
    allocator.dispose(h.counts.field);
    assert(allocator.allocations == 1 && allocator.releases == 1);
}

// Reject mismatched shapes before allocation, and release counts on insertion failure.
version(mir_stat_test)
@system pure
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import mir.stat.descriptive.histogram.axis: RegularAxis;
    import std.exception: assertThrown;
    import core.exception: AssertError;
    CountingAllocator allocator;
    double[4] data = [0, 1, 2, 3];
    double[4] weights = [1, 2, 3, 4];
    assertThrown!AssertError(makeWeightedHistogram!RegularAxis(
        allocator, data, weights[0 .. 3], 4u, 0.0, 4.0));
    assertThrown!AssertError(makeWeightedHistogram!RegularAxis(
        allocator, data[].sliced(2, 2), weights[].sliced(1, 4), 4u, 0.0, 4.0));
    assert(allocator.allocations == 0 && allocator.releases == 0);
    static double failOnTwo(double x) @safe pure
    {
        if (x == 2) throw new Exception("weighted insertion failure");
        return x;
    }
    assertThrown!Exception(makeWeightedHistogram!RegularAxis(
        allocator, data[].sliced.map!failOnTwo, weights, 4u, 0.0, 4.0));
    assert(allocator.allocations == 1 && allocator.releases == 1);
    assertThrown!Exception(makeWeightedRelativeFrequencyHistogram!RegularAxis(
        allocator, data, weights[].sliced.map!failOnTwo, 4u, 0.0, 4.0));
    assert(allocator.allocations == 2 && allocator.releases == 2);
}

/++
Construct a percentogram with caller-selected allocation for scratch, boundaries,
and counts. Accepts the same observations and bin count or probabilities as
$(REF percentogram, mir, stat, descriptive, histogram, api, gc).
For precomputed quantile boundaries, use $(LREF makeQuantileAxisFromBoundaries)
and pass its axis to makePercentogram, or use $(LREF makeRelativeFrequencyHistogram)
with a variable axis, or $(LREF makeHistogram) for raw counts. Their documented
examples show how to release the separately allocated boundaries and counts.

Omitting probabilities requests `ceil(cuberoot(n))` ordinary bins for `n` observations,
with equally spaced probabilities from zero to one. This is a sample-size heuristic.
Tied boundaries can reduce the number of ordinary bins.

The result exposes a `histogram` and must be disposed through the same allocator.
Generated probabilities and quantile scratch are released before return.
Exceptions during construction release completed allocations. Invalid-input
assertions are contract violations; recovery through nothrow code is not supported.
Deallocation must not throw.
Only the active boundary slice is compacted: the full original allocation is
retained for cleanup. Attributes depend on the allocator.

Use makePercentogram!(AdaptiveCounts!()) to widen counts automatically, or select
a larger initial width such as AdaptiveCounts!ushort. Boundaries retain their
usual allocation policy; only the count storage selection changes. The default
remains fixed size_t counts.
Adaptive counts use RC ownership. Call dispose to release the caller-allocated
boundaries; adaptive count ownership is released automatically by the wrapper.

Params:
    Counts = fixed counter type (size_t by default), or an AdaptiveCounts selection
    allocator = allocator providing allocation and nonthrowing deallocation
    data = one-dimensional observations, as an array or Mir slice
    probabilities = positive bin count or probability array/slice within zero to one
+/
auto makePercentogram(Counts = size_t, Allocator, Data, P)(ref Allocator allocator,
    scope auto ref Data data, scope auto ref P probabilities)
    if (!isQuantileAxis!P)
{
    import mir.ndslice.slice: isSlice, sliced;
    import mir.ndslice.topology: map;
    import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
    import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
    import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
    import mir.stat.descriptive.histogram.api.factory: computeQuantileAxisEdges, quantileAxisCoordinate;
    auto edges = computeQuantileAxisEdges!(
        allocateCounts, computeAxisQuantiles!(QuantileAlgo.type7), releaseCounts)(
        allocator, data, probabilities);
    scope(failure) releaseCounts(allocator, edges);
    auto axis = preparedQuantileAxis(edges);
    static if (isSlice!Data) scope auto observations = data;
    else scope auto observations = data[].sliced;
    auto h = makeHistogram!Counts(allocator, observations.map!(x => quantileAxisCoordinate!(typeof(axis).BinType)(x)), axis);
    static if (is(typeof(h) == HistogramAccumulator!Args, Args...))
    {
        auto f = RelativeFrequencyAccumulator!Args(h.counts, h.axis);
        return AllocatedPercentogram!(typeof(f), typeof(edges), typeof(h.counts))(f, edges, h.counts);
    }
}

/// ditto
auto makePercentogram(Counts = size_t, Allocator, Data)(ref Allocator allocator, scope auto ref Data data)
{
    import mir.stat.descriptive.histogram.api.factory: defaultPercentogramBinCount;
    return makePercentogram!Counts(allocator, data, defaultPercentogramBinCount(data.length));
}

/// Choose the bin count from the sample size without the GC; explicitly release the result.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    double[8] data = [0, 1, 2, 3, 4, 8, 12, 16];
    // Eight observations request two bins, with probabilities [0, 0.5, 1].
    auto p = makePercentogram(Mallocator.instance, data);
    scope(exit) p.dispose(Mallocator.instance);
    assert(p.histogram.total == 8 && p.histogram.counts == [0, 4, 4, 0]);
    assert(p.histogram.density(0) == 0.5 / 3.5);

    // Override the default with four ordinary bins: probabilities [0, 0.25, 0.5, 0.75, 1].
    auto quartiles = makePercentogram(Mallocator.instance, data, 4);
    scope(exit) quartiles.dispose(Mallocator.instance);
    // The first and last counters are underflow and overflow, both zero here.
    assert(quartiles.histogram.counts == [0, 2, 2, 2, 2, 0]);
    assert(quartiles.histogram.relativeFrequency(0) == 0.25);
    assert(quartiles.histogram.density(0) == 0.25 / 1.75);
}

/// Keep quantile boundaries fixed while adaptive counts grow with later observations.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    double[5] values = [0, 0, 1, 2, 2];
    auto p = makePercentogram!(AdaptiveCounts!ushort)(Mallocator.instance, values[].sliced, 2);
    scope(exit) p.dispose(Mallocator.instance); // Releases boundaries and drops the RC counts.
    p.histogram.put(0.0);
    assert(p.histogram.total == 6 && p.histogram.bins()[0].count == 3);
    assert(p.histogram.relativeFrequency(0) == 0.5);
}

/// Mir slices and built-in dynamic arrays support explicit probability intervals.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.ndslice.slice: sliced;
    double[5] data = [0, 0, 1, 2, 2];
    const double[5] levels = [0, 0.25, 0.5, 0.75, 1];
    auto p = makePercentogram(Mallocator.instance, data[].sliced, levels[]);
    scope(exit) p.dispose(Mallocator.instance);
    // Five quantiles become three boundaries. Disposal still releases all five slots.
    assert(p.histogram.axis.N_bin == 2 && p.histogram.counts == [0, 2, 3, 0]);
}

/// Restricted quantile intervals keep tail counts available for normalization.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.stat.descriptive.histogram.relative_frequency: Normalization;
    double[9] data = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    const double[3] levels = [0.25, 0.5, 0.75];
    auto p = makePercentogram(Mallocator.instance, data, levels);
    scope(exit) p.dispose(Mallocator.instance);
    assert(p.histogram.underflow == 2 && p.histogram.overflow == 2);
    assert(p.histogram.relativeFrequency(0) == 2.0 / 9);
    assert(p.histogram.relativeFrequency!(double, Normalization.ordinary)(0) == 2.0 / 5);
}

// Manual disposal is required, and copies do not represent independent ownership.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    // This allocator records release requests but leaves reclamation to the GC.
    // Misuse can therefore be demonstrated without an unmanaged leak or double free.
    double[3] data = [0, 1, 2];
    const double[3] levels = [0, 0.5, 1];
    SafeAllocator omitted;
    {
        auto p = makePercentogram(omitted, data, levels);
        assert(p.histogram.total == 3);
        // Scratch was released automatically; boundaries and counts remain allocated.
        assert(omitted.allocations == 3 && omitted.releases == 1);
    }
    // Going out of scope does not release the result's two allocations.
    // With a manually reclaimed allocator, omitting dispose would leak them.
    assert(omitted.allocations - omitted.releases == 2);

    SafeAllocator copied;
    auto original = makePercentogram(copied, data, levels);
    auto aliasCopy = original; // Shares both allocations; does not allocate new storage.
    assert(copied.allocations == 3 && copied.releases == 1);
    original.dispose(copied);
    assert(copied.releases == copied.allocations);
    original.dispose(copied); // The same instance remembers it was disposed.
    assert(copied.releases == 3);

    // The copy still has its own active flag. Never do this with a real freeing
    // allocator: it would attempt to free the same boundaries and counts twice.
    // Do not read aliasCopy.histogram after the first disposal either.
    aliasCopy.dispose(copied);
    assert(copied.releases == 5); // Two duplicate release requests, not two new allocations.
}

// A safe allocator supports construction and cleanup in @safe code.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    SafeAllocator allocator;
    int[3] data = [0, 1, 2];
    auto p = makePercentogram(allocator, data, 2);
    assert(p.histogram.total == 3);
    p.dispose(allocator);
    assert(allocator.allocations == allocator.releases);
    p.dispose(allocator);
    assert(allocator.allocations == allocator.releases);
}

version(mir_stat_test)
private struct PercentogramAllocator(bool throwing = false)
{
    import std.experimental.allocator.mallocator: Mallocator;
    enum alignment = Mallocator.alignment;
    size_t allocations, releases, failAt;
    private void*[8] addresses;
    private size_t[8] lengths;
    private bool[8] live;
    auto allocate(size_t bytes)
    {
        ++allocations;
        static if (throwing)
            if (allocations == failAt)
                throw new Exception("percentogram allocation failure");
        auto memory = Mallocator.instance.allocate(bytes);
        const i = allocations - 1;
        assert(i < addresses.length);
        addresses[i] = memory.ptr;
        lengths[i] = memory.length;
        live[i] = true;
        return memory;
    }
    bool deallocate(void[] memory) @system pure nothrow @nogc
    {
        foreach (i; 0 .. addresses.length)
            if (live[i] && addresses[i] == memory.ptr)
            {
                // In particular, disposal must not use the compacted boundary length.
                assert(lengths[i] == memory.length);
                live[i] = false;
                ++releases;
                return Mallocator.instance.deallocate(memory);
            }
        assert(false, "unknown allocation or double release");
    }
}

// Compacted extrema and interior duplicates retain full allocation extents for disposal.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    const double[5][4] samples = [[0, 1, 1, 1, 2], [0, 0, 0, 1, 2],
        [0, 1, 2, 2, 2], [0, 0, 1, 2, 2]];
    const uint[4] firstCounts = [1, 3, 1, 2];
    const double[5] levels = [0, 0.25, 0.5, 0.75, 1];
    foreach (i; 0 .. samples.length)
    {
        PercentogramAllocator!() allocator;
        auto p = makePercentogram(allocator, samples[i], levels);
        assert(p.histogram.counts == [0, firstCounts[i], 5 - firstCounts[i], 0]);
        assert(allocator.allocations == 3 && allocator.releases == 1); // scratch only
        p.dispose(allocator);
        assert(allocator.releases == 3);
        p.dispose(allocator);
        assert(allocator.releases == 3);
    }
    PercentogramAllocator!() allocator;
    auto p = makePercentogram(allocator, samples[3], 4);
    assert(allocator.allocations == 4 && allocator.releases == 2); // levels and scratch
    assert(p.histogram.total == 5);
    p.dispose(allocator);
    assert(allocator.releases == 4);
}

// Every allocation failure releases the allocations that preceded it.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    double[3] data = [0, 1, 2];
    foreach (failure; 1 .. 5)
    {
        PercentogramAllocator!true allocator;
        allocator.failAt = failure;
        assertThrown!Exception(makePercentogram(allocator, data, 2));
        assert(allocator.allocations == failure && allocator.releases == failure - 1);
    }
}

// With exception unwinding enabled, failed boundary validation also cleans up.
version(mir_stat_test)
@system pure
unittest
{
    import core.exception: AssertError;
    PercentogramAllocator!true allocator;
    double[3] data = [1, 1, 1];
    bool rejected;
    try { makePercentogram(allocator, data, 2); }
    catch (AssertError) { rejected = true; }
    assert(rejected && allocator.allocations == 3 && allocator.releases == 3);
}

// The result owns allocations independently of local observations and probabilities.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    static auto fromLocal()
    {
        double[3] data = [2, 0, 1];
        const double[3] levels = [0, 0.5, 1];
        return makePercentogram(Mallocator.instance, data, levels);
    }
    auto p = fromLocal();
    scope(exit) p.dispose(Mallocator.instance);
    assert(p.histogram.total == 3 && p.histogram.counts == [0, 1, 2, 0]);
}

// User code can throw while validating, copying, or inserting observations.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    double[3] data = [0, 1, 2];
    const double[3] levels = [0, 0.5, 1];
    foreach (failure; [1, 4, 7])
    {
        PercentogramAllocator!() allocator;
        size_t calls;
        double read(double value)
        {
            if (++calls == failure)
                throw new Exception("percentogram observation failure");
            return value;
        }
        auto mapped = data[].sliced.map!read;
        assertThrown!Exception(makePercentogram(allocator, mapped, levels));
        assert(calls == failure);
        assert(allocator.allocations == (failure == 1 ? 0 : failure == 4 ? 1 : 3));
        assert(allocator.releases == allocator.allocations);
    }
}

version(mir_stat_test)
private auto customPercentogramIntervalFactory(Data, P)(scope auto ref Data data, scope auto ref P probabilities)
{
    import std.experimental.allocator.mallocator: Mallocator;
    return makePercentogram(Mallocator.instance, data, probabilities);
}

version(mir_stat_test)
private void releasePercentogramForTests(T)(ref T result)
{
    import std.experimental.allocator.mallocator: Mallocator;
    result.dispose(Mallocator.instance);
}

// Restricted intervals retain tail counts and the usual explicit disposal contract.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testPercentogramIntervals;
    testPercentogramIntervals!(customPercentogramIntervalFactory, releasePercentogramForTests)();
}

// Sample-size defaults match explicit probabilities, including tied boundaries.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    const double[8] data = [0, 0, 0, 0, 0, 2, 3, 4];
    const double[3] levels = [0, 0.5, 1];
    auto automatic = makePercentogram(Mallocator.instance, data[].sliced);
    scope(exit) automatic.dispose(Mallocator.instance);
    auto explicit = makePercentogram(Mallocator.instance, data, levels);
    scope(exit) explicit.dispose(Mallocator.instance);
    assert(automatic.histogram.counts == explicit.histogram.counts);
    assert(automatic.histogram.axis.N_bin == 1);
    foreach (i; 0 .. automatic.histogram.axis.N_bin)
        assert(automatic.histogram.density(i) == explicit.histogram.density(i));
    // Use the logical length of a strided view: nine observations request three bins.
    import mir.ndslice.topology: stride;
    double[18] backing;
    foreach (i, ref value; backing)
        value = i;
    auto strided = makePercentogram(Mallocator.instance, backing[].sliced.stride(2));
    scope(exit) strided.dispose(Mallocator.instance);
    assert(strided.histogram.total == 9);
    assert(strided.histogram.axis.N_bin == 3);
    assert(strided.histogram.counts == [0, 3, 3, 3, 0]);
}

/++
Project a histogram onto selected axes using a caller-selected allocator.
Axis selection, cell merging, underflow/overflow treatment, and relative
frequency totals follow $(REF marginal, mir, stat, descriptive, histogram, api, gc).
The allocator is not retained. Dispose of result.counts.field through the same
allocator after all uses of the result and its views have finished. For relative
frequency results, counts are exposed read-only. At final disposal, use
allocator.dispose(cast(typeof(result).CountType[]) result.counts.field) to release
the mutable allocation created by this factory. Do not use that cast to modify
counts while the relative frequency accumulator is in use.
Borrowed axis boundaries remain borrowed; owning boundary handles are retained.
If construction or projection throws, the allocated result storage is released.
Params:
    dimensions = source axes to retain, in result order
    allocator = allocator providing allocation and deallocation
    source = histogram with mergeable cells, or relative frequency accumulator
+/
template makeMarginal(dimensions...)
{
    import mir.stat.descriptive.histogram.api.factory: acceptsMarginal;
    auto makeMarginal(Allocator, H)(ref Allocator allocator, auto ref const H source)
        if (acceptsMarginal!(H, dimensions))
    {
        return source.projectMarginal!(axisImplementation.axisFactory, releaseCounts,
            Allocator, dimensions)(allocator);
    }
}

/++
Allocate a temperature summary with the same custom allocator used for joint
request counts. Source and summary have separate buffers; dispose of both after
their final use.
+/
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    alias A = IntegralAxis!(int, AxisOptions());
    auto requests = makeHistogram(Mallocator.instance, A(2, 0), A(2, 0));
    scope(exit) Mallocator.instance.dispose(requests.counts.field);
    requests.put(0, 0);
    requests.put(0, 1);
    auto summary = makeMarginal!0(Mallocator.instance, requests);
    scope(exit) Mallocator.instance.dispose(summary.counts.field);
    assert(summary.counts == [2, 0]);
}

// Exercise shared marginalization checks with caller-allocated result storage.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.api.factory: testMarginalFactory;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    template project(dimensions...)
    {
        static auto project(H)(auto ref const H source)
        {
            return makeMarginal!dimensions(Mallocator.instance, source);
        }
    }
    static void release(H)(ref H h)
    {
        // Custom allocation creates mutable numeric cells; the RF wrapper exposes
        // only a const view. Recover the allocation type solely for disposal.
        Mallocator.instance.dispose(cast(H.CountType[]) h.counts.field);
    }
    testMarginalFactory!(project, release)();
}

// Failed adaptive construction unwinds RC storage without custom deallocation.
version(mir_stat_test)
@safe pure
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: IntegralAxis, AxisOptions;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.exception: assertThrown;
    static struct UnusedAllocator
    {
        void[] allocate(size_t) @system { assert(0, "Unexpected custom allocation"); }
        bool deallocate(void[]) @system { assert(0, "Unexpected custom disposal"); }
    }
    static int reject(int value) @safe pure { throw new Exception("input failure"); }
    UnusedAllocator allocator;
    int[1] input;
    alias A = IntegralAxis!(int, AxisOptions());
    assertThrown!Exception(makeHistogram!(AdaptiveCounts!())(allocator, input[].sliced.map!reject, A(2, 0)));
    assertThrown!Exception(makeHistogram!(AdaptiveCounts!())(allocator, input[], input[].sliced.map!reject, A(2, 0), A(2, 0)));
}

// Adaptive relative counts do not use the allocator; percentogram boundaries do.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.stat.descriptive.histogram.api.factory: testAdaptiveRelativeFactory;
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    template relative(Options...)
    {
        static auto relative(Args...)(auto ref Args args)
        {
            return makeRelativeFrequencyHistogram!Options(Mallocator.instance, args);
        }
    }
    testAdaptiveRelativeFactory!relative();
    double[5] data = [0, 0, 1, 2, 2];
    const double[3] levels = [0, 0.5, 1];
    auto p = makePercentogram!(AdaptiveCounts!())(Mallocator.instance, data, levels);
    foreach (i; 0 .. 254) p.histogram.put(0.0);
    assert(p.histogram.total == 259 && p.histogram.bins()[0].count == 256);
    p.dispose(Mallocator.instance);
    p.dispose(Mallocator.instance);
    auto inferred = makePercentogram!(AdaptiveCounts!ushort)(Mallocator.instance, data);
    scope(exit) inferred.dispose(Mallocator.instance);
    auto explicit = makePercentogram!(AdaptiveCounts!uint)(Mallocator.instance, data, 2);
    scope(exit) explicit.dispose(Mallocator.instance);
    assert(inferred.histogram.total == 5 && explicit.histogram.total == 5);
}

// Adaptive percentograms release only caller-owned allocations through the allocator.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    double[5] values = [0, 0, 1, 2, 2];
    PercentogramAllocator!() allocator;
    auto p = makePercentogram!(AdaptiveCounts!())(allocator, values, 4);
    // Generated probabilities and quantile scratch have already been released.
    assert(allocator.allocations == 3 && allocator.releases == 2);
    assert(p.histogram.axis.N_bin == 2);
    p.dispose(allocator);
    assert(allocator.releases == 3);
    p.dispose(allocator);
    assert(allocator.releases == 3);
}

// Safe allocators retain safe boundary construction and disposal with adaptive counts.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    SafeAllocator allocator;
    int[3] values = [0, 1, 2];
    auto p = makePercentogram!(AdaptiveCounts!())(allocator, values, 2);
    p.dispose(allocator);
    assert(allocator.allocations == allocator.releases);
}

// Adaptive selection still unwinds quantile allocation failures completely.
version(mir_stat_test)
@system pure
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import std.exception: assertThrown;
    double[3] values = [0, 1, 2];
    foreach (failure; 1 .. 4)
    {
        PercentogramAllocator!true allocator;
        allocator.failAt = failure;
        assertThrown!Exception(makePercentogram!(AdaptiveCounts!())(allocator, values, 2));
        assert(allocator.allocations == failure && allocator.releases == failure - 1);
    }
}

/++
Construct a weighted percentogram with caller-selected allocation.
Uses the algorithms, input requirements, bin-count heuristic, and boundary rules
of $(REF weightedPercentogram, mir, stat, descriptive, histogram, api, gc).
See $(REF api, mir, stat, descriptive, histogram) for examples choosing a bin
count from effective sample size or total frequency.
The result exposes histogram; call dispose with the same allocator after use.
Generated probabilities and quantile scratch are released before return.
Completed allocations are released on exceptions; deallocation must not throw.
As with makePercentogram, invalid-input assertions are contract violations,
and recovery through nothrow code is not supported. The full boundary allocation
is retained for disposal even when duplicate boundaries are compacted.

Params:
    Counts = numeric counter type, double by default
    interpretation = relative weights (default) or occurrence counts
    algorithm = inverseCDF for relative weights by default, type7 for frequency counts
+/
template makeWeightedPercentogram(Counts, WeightInterpretation interpretation,
    WeightedQuantileAlgo algorithm)
{
    /++
    Params:
        allocator = allocator providing allocation and nonthrowing deallocation
        data = one-dimensional observations, as an array or Mir slice
        weights = probability masses, or occurrence counts with frequency interpretation
        probabilities = positive bin count or probability array/slice
    +/
    auto makeWeightedPercentogram(Allocator, Data, Weights, P)(
        ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights,
        scope auto ref P probabilities)
        if (!isQuantileAxis!P && !is(P : WeightedBinCountBasis))
    {
        import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
        import mir.stat.descriptive.histogram.api.factory: computeQuantileAxisEdges, fillWeightedPercentogram;
        import mir.stat.descriptive.histogram.accumulator: HistogramAccumulator;
        import mir.stat.descriptive.histogram.relative_frequency: RelativeFrequencyAccumulator;
        auto edges = computeQuantileAxisEdges!(
            allocateCounts, computeWeightedAxisQuantiles!(interpretation, algorithm), releaseCounts)(
            allocator, weights, data, probabilities);
        scope(failure) releaseCounts(allocator, edges);
        auto axis = preparedQuantileAxis(edges);
        auto h = makeHistogram!Counts(allocator, axis);
        scope(failure) releaseCounts(allocator, h.counts);
        static if (is(typeof(h) == HistogramAccumulator!Args, Args...))
        {
            auto f = RelativeFrequencyAccumulator!Args(h.counts, h.axis);
            fillWeightedPercentogram(f, weights, data);
            return AllocatedPercentogram!(typeof(f), typeof(edges), typeof(h.counts))(f, edges, h.counts);
        }
    }

    /++
    Params:
        allocator = allocator providing allocation and nonthrowing deallocation
        data = one-dimensional observations, as an array or Mir slice
        weights = probability masses, or occurrence counts with frequency interpretation
        binCountBasis = sample-size basis for automatic bin selection (default: positiveRows)
    +/
    auto makeWeightedPercentogram(Allocator, Data, Weights)(
        ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights,
        WeightedBinCountBasis binCountBasis = WeightedBinCountBasis.positiveRows)
    {
        import mir.stat.descriptive.histogram.api.factory: weightedPercentogramBinCount;
        return .makeWeightedPercentogram!(Counts, interpretation, algorithm)(allocator, data, weights,
            weightedPercentogramBinCount(weights, binCountBasis));
    }
}

/// ditto
template makeWeightedPercentogram(Counts = double, WeightInterpretation interpretation = WeightInterpretation.relative)
{
    static if (interpretation == WeightInterpretation.frequency)
        alias makeWeightedPercentogram = .makeWeightedPercentogram!(Counts, interpretation, WeightedQuantileAlgo.type7);
    else
        alias makeWeightedPercentogram = .makeWeightedPercentogram!(Counts, interpretation, WeightedQuantileAlgo.inverseCDF);
}

/// ditto
template makeWeightedPercentogram(Counts, WeightedQuantileAlgo algorithm,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    alias makeWeightedPercentogram = .makeWeightedPercentogram!(Counts, interpretation, algorithm);
}

/// ditto
template makeWeightedPercentogram(WeightInterpretation interpretation,
    WeightedQuantileAlgo algorithm)
{
    alias makeWeightedPercentogram = .makeWeightedPercentogram!(double, interpretation, algorithm);
}

/// ditto
template makeWeightedPercentogram(WeightInterpretation interpretation)
{
    alias makeWeightedPercentogram = .makeWeightedPercentogram!(double, interpretation);
}

/// ditto
template makeWeightedPercentogram(WeightedQuantileAlgo algorithm,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    alias makeWeightedPercentogram = .makeWeightedPercentogram!(double, interpretation, algorithm);
}

/// Build weighted bins without the GC and release their counts and boundaries together.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    const int[4] values = [0, 10, 20, 30], weights = [1, 1, 6, 2];
    auto p = makeWeightedPercentogram(Mallocator.instance, values, weights, 2);
    scope(exit) p.dispose(Mallocator.instance);
    assert(p.histogram.bins()[0].bin.high == 20);
    assert(p.histogram.counts == [0.0, 2, 8, 0]);
    assert(p.histogram.relativeFrequency(1) == 0.8);
}

// The full compacted boundary allocation is disposed; every allocation failure cleans up.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    const int[5] data = [0, 0, 0, 10, 20], weights = [1, 1, 1, 1, 1];
    PercentogramAllocator!() allocator;
    auto p = makeWeightedPercentogram(allocator, data, weights, 4);
    assert(p.histogram.axis.N_bin == 2);
    assert(allocator.allocations == 4 && allocator.releases == 2);
    p.dispose(allocator);
    assert(allocator.releases == 4);
    foreach (failure; 1 .. 5)
    {
        PercentogramAllocator!true failing;
        failing.failAt = failure;
        assertThrown!Exception(makeWeightedPercentogram(failing, data, weights, 4));
        assert(failing.releases == failure - 1);
    }
}

// A lazy observation can throw during validation, copying, or final insertion.
version(mir_stat_test)
@system pure
unittest
{
    import std.exception: assertThrown;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    const double[3] values = [0, 10, 20], weights = [1, 2, 1], levels = [0, 0.5, 1];
    foreach (failure; [1, 4, 7])
    {
        PercentogramAllocator!() allocator;
        size_t calls;
        double read(double value)
        {
            if (++calls == failure) throw new Exception("weighted percentogram observation failure");
            return value;
        }
        auto mapped = values[].sliced.map!read;
        assertThrown!Exception(makeWeightedPercentogram(allocator, mapped, weights, levels));
        assert(calls == failure);
        assert(allocator.allocations == (failure == 1 ? 0 : failure == 4 ? 1 : 3));
        assert(allocator.releases == allocator.allocations);
    }
}

// Custom allocation preserves both option orders and frequency-only defaults.
version(mir_stat_test)
@system pure nothrow @nogc unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    alias W = WeightInterpretation;
    alias Q = WeightedQuantileAlgo;
    static assert(__traits(isSame, makeWeightedQuantileAxis!(W.frequency), makeWeightedQuantileAxis!(Q.type7, W.frequency)));
    static assert(__traits(isSame, makeWeightedQuantileAxis!(Q.type8), makeWeightedQuantileAxis!(W.relative, Q.type8)));
    static assert(__traits(isSame, makeWeightedPercentogram!(uint, W.frequency, Q.type7), makeWeightedPercentogram!(uint, Q.type7, W.frequency)));
    static assert(__traits(isSame, makeWeightedPercentogram!(W.frequency), makeWeightedPercentogram!(double, Q.type7, W.frequency)));
    static assert(__traits(isSame, makeWeightedPercentogram!(Q.type8), makeWeightedPercentogram!(double, W.relative, Q.type8)));
    const int[3] values = [0, 10, 20], counts = [1, 2, 1];
    auto axis = makeWeightedQuantileAxis!(Q.type7, W.frequency)(Mallocator.instance, values, counts, 2);
    scope(exit) axis.dispose(Mallocator.instance);
    assert(axis.axis.bin(0).high == 10);
    auto histogram = makeWeightedPercentogram!(W.frequency)(Mallocator.instance, values, counts, 2);
    scope(exit) histogram.dispose(Mallocator.instance);
    assert(histogram.histogram.total == 4);
    assert(histogram.histogram.bins()[0].bin.high == 10);
    auto automatic = makeWeightedPercentogram!(Q.type7, W.frequency)(Mallocator.instance, values, counts);
    scope(exit) automatic.dispose(Mallocator.instance);
    assert(automatic.histogram.total == 4);
    static assert(!__traits(compiles, makeWeightedQuantileAxis!(W.frequency, Q.inverseCDF)(Mallocator.instance, values, counts, 2)));
    static assert(!__traits(compiles, makeWeightedPercentogram!(W.frequency, Q.inverseCDF)(Mallocator.instance, values, counts, 2)));
}

// Custom allocator attributes propagate to weighted construction and disposal.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    SafeAllocator allocator;
    const int[3] values = [0, 10, 20], weights = [1, 1, 1];
    auto p = makeWeightedPercentogram!(double, WeightedQuantileAlgo.type7)(allocator, values, weights);
    assert(p.histogram.total == 3);
    p.dispose(allocator);
    assert(allocator.allocations == allocator.releases);
}

// Custom ownership preserves the common weighted boundary/count semantics.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.stat.descriptive.histogram.api.factory: testWeightedPercentograms;
    static auto make(D, W, P...)(scope auto ref D data, scope auto ref W weights, scope auto ref P p)
    {
        return makeWeightedPercentogram(Mallocator.instance, data, weights, p);
    }
    static void release(T)(ref T value) { value.dispose(Mallocator.instance); }
    testWeightedPercentograms!(make, release)();
}


/++
Choose quantile boundaries once, then reuse them to compare samples against the
same reference distribution. Returns caller-allocated boundaries in a prepared quantile axis.
Supply probability levels or a positive bin count for equally spaced levels.
Inputs are unchanged; the selected quantile algorithm defaults to type7.
Equal boundaries are combined and the upper endpoint extended once to include
its quantile value. Both underflow and overflow are enabled.
The result exposes axis; call dispose with the same allocator after all users
of its boundaries are finished.
+/
auto makeQuantileAxis(QuantileAlgo algorithm = QuantileAlgo.type7, Allocator, Data, P)(
    ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
{
    import mir.stat.descriptive.histogram.api.factory: computeQuantileAxisEdges;
    import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
    auto edges = computeQuantileAxisEdges!(allocateCounts, computeAxisQuantiles!algorithm, releaseCounts)(
        allocator, data, probabilities);
    return ownQuantileAxis(allocator, edges);
}

/// Compare a later sample with fixed reference quantile intervals.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;

    double[5] reference = [0, 1, 2, 3, 4];
    double[3] levels = [0, 0.5, 1];
    double[4] later = [-1, 1, 3, 5];
    auto prepared = makeQuantileAxis(Mallocator.instance, reference[].sliced, levels);
    scope(exit) prepared.dispose(Mallocator.instance);
    auto p = makePercentogram(Mallocator.instance, later, prepared.axis);
    scope(exit) Mallocator.instance.dispose(cast(typeof(p).CountType[]) p.counts.field);
    assert(p.counts == [1, 1, 1, 1]);
    assert(p.relativeFrequency(0) == 0.25);
    assert(p.density(0) == 0.125);
    p.put(2.5);
    assert(p.total == 5 && p.counts[2] == 2);
}

/++
Copy precomputed quantile boundaries into caller-allocated storage.
Use this when another calculation supplies the quantiles. Input boundaries must
be finite and nondecreasing, with at least two distinct values. Duplicates are
combined. Floating-point maxima are extended by one representable step and must
have a finite successor. Integral boundaries retain their exact type and values;
the last ordinary bin includes its upper endpoint without extending it.
The input is unchanged.
The result exposes axis; dispose its full boundary allocation only after all
borrowed axes, histograms, and bin views are no longer used.
+/
auto makeQuantileAxisFromBoundaries(Allocator, Data)(ref Allocator allocator, scope auto ref Data boundaries)
{
    import mir.stat.descriptive.histogram.api.factory: copyQuantileAxisEdges;
    import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
    auto edges = copyQuantileAxisEdges!(allocateCounts, releaseCounts)(allocator, boundaries);
    return ownQuantileAxis(allocator, edges);
}

/// Use quantiles supplied by another calculation without modifying its boundary array.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: nextUp;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    const double[5] edges = [0, 0, 1, 2, 2];
    auto prepared = makeQuantileAxisFromBoundaries(Mallocator.instance, edges[].sliced);
    scope(exit) prepared.dispose(Mallocator.instance);
    assert(prepared.axis.N_bin == 2);
    assert(prepared.axis.high == nextUp(2.0));
    assert(edges == [0, 0, 1, 2, 2]); // Compaction and nextUp affect only the copy.
    double[5] values = [0, 0, 1, 2, 2];
    auto p = makePercentogram(Mallocator.instance, values, prepared.axis);
    scope(exit) Mallocator.instance.dispose(cast(typeof(p).CountType[]) p.counts.field);
    assert(p.counts == [0, 2, 3, 0]);
    assert(p.axis.high == nextUp(2.0)); // Reusing the axis does not extend it again.
}

/++
Caller-owned quantile boundaries and their prepared axis. Histograms constructed
from axis borrow these boundaries. Call dispose exactly once across copies with
the original allocator, after all axes and views have finished using them.
Compaction preserves the full allocation handle for cleanup. There is no
automatic destructor cleanup and the allocator is not retained.
+/
struct AllocatedQuantileAxis(Axis, Storage)
{
    /// Prepared axis; do not replace it while its storage is in use.
    Axis axis;
    private Storage storage;
    private bool active;

    private this(Axis value, Storage allocation)
    {
        axis = value;
        storage = allocation;
        active = true;
    }

    /// Release the original full allocation; other copies and views become invalid.
    void dispose(Allocator)(ref Allocator allocator)
    {
        import std.experimental.allocator: dispose;
        if (!active) return;
        allocator.dispose(storage.field);
        axis = Axis.init;
        storage = Storage.init;
        active = false;
    }
}

private auto ownQuantileAxis(Allocator, Storage)(ref Allocator allocator, Storage edges)
{
    import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
    scope(failure) releaseCounts(allocator, edges);
    auto axis = preparedQuantileAxis(edges);
    return AllocatedQuantileAxis!(typeof(axis), Storage)(axis, edges);
}

private template computeAxisQuantiles(QuantileAlgo algorithm)
{
    auto computeAxisQuantiles(Allocator, Data, P)(
        ref Allocator allocator, scope auto ref Data data, scope auto ref P probabilities)
    {
        import mir.stat.descriptive.univariate: makeQuantile;
        return makeQuantile!algorithm(allocator, data, probabilities);
    }
}

/++
Count observations against an already-prepared quantile axis. Boundaries are
reused without recalculating quantiles, compacting them, or extending the endpoint.
The result exposes relative frequencies and densities. Empty counting samples
are allowed; subsequent put calls retain the same axis.
Only count storage is allocated here; boundary ownership stays with the caller.
The result is a relative-frequency accumulator, not AllocatedPercentogram.
Dispose its fixed counts as for makeRelativeFrequencyHistogram; do not dispose
the separately owned axis until every user is finished.
+/
auto makePercentogram(Counts = size_t, Allocator, Data, Axis)(
    ref Allocator allocator, scope auto ref Data data, Axis axis)
    if (isQuantileAxis!Axis)
{
    import mir.stat.descriptive.histogram.api.factory: percentogramOnAxis;
    return percentogramOnAxis!(makeRelativeFrequencyHistogram, Counts)(data, axis, allocator);
}

/++
Choose fixed quantile boundaries from a weighted reference sample. Observations
come before weights. Algorithm semantics are those of WeightedQuantileAlgo;
relative weights default to inverseCDF and frequency counts to type7.
WeightInterpretation and WeightedQuantileAlgo may be supplied in either order.
Supply probability levels or a positive bin count.
Zero-weight observations are ignored. Inputs are unchanged.
The axis can subsequently count a different sample with different weights.
The result exposes axis and requires dispose with the same allocator after
all borrowed axes, histograms, and views are finished.
+/
template makeWeightedQuantileAxis(WeightInterpretation interpretation,
    WeightedQuantileAlgo algorithm)
{
    /// ditto
    auto makeWeightedQuantileAxis(Allocator, Data, Weights, P)(ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights, scope auto ref P probabilities)
    {
        import mir.stat.descriptive.histogram.api.factory: computeQuantileAxisEdges;
        import mir.stat.descriptive.histogram.axis: preparedQuantileAxis;
        auto edges = computeQuantileAxisEdges!(allocateCounts, computeWeightedAxisQuantiles!(interpretation, algorithm), releaseCounts)(
            allocator, weights, data, probabilities);
        return ownQuantileAxis(allocator, edges);
    }
}

/// ditto
template makeWeightedQuantileAxis(WeightInterpretation interpretation = WeightInterpretation.relative)
{
    static if (interpretation == WeightInterpretation.frequency)
        alias makeWeightedQuantileAxis = .makeWeightedQuantileAxis!(interpretation, WeightedQuantileAlgo.type7);
    else
        alias makeWeightedQuantileAxis = .makeWeightedQuantileAxis!(interpretation, WeightedQuantileAlgo.inverseCDF);
}

/// ditto
template makeWeightedQuantileAxis(WeightedQuantileAlgo algorithm,
    WeightInterpretation interpretation = WeightInterpretation.relative)
{
    alias makeWeightedQuantileAxis = .makeWeightedQuantileAxis!(interpretation, algorithm);
}

/// Reuse a weighted reference median when comparing a later sample.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    double[4] reference = [0, 10, 20, 30], weights = [1, 1, 6, 2];
    auto prepared = makeWeightedQuantileAxis(Mallocator.instance, reference, weights, 2);
    scope(exit) prepared.dispose(Mallocator.instance);
    assert(prepared.axis.bin(0).high == 20);
    double[3] later = [double.nan, 10, 25], laterWeights = [0, 3, 1];
    auto p = makeWeightedPercentogram(Mallocator.instance, later, laterWeights, prepared.axis);
    scope(exit) Mallocator.instance.dispose(cast(typeof(p).CountType[]) p.counts.field);
    assert(p.counts == [0, 3, 1, 0] && p.total == 4);
    assert(p.relativeFrequency(0) == 0.75);
}

private template computeWeightedAxisQuantiles(WeightInterpretation interpretation, WeightedQuantileAlgo algorithm)
{
    auto computeWeightedAxisQuantiles(Allocator, Weights, Data, P)(
        ref Allocator allocator, scope auto ref Weights weights,
        scope auto ref Data data, scope auto ref P probabilities)
    {
        static if (interpretation == WeightInterpretation.frequency)
            import mir.stat.descriptive.univariate: query = makeFrequencyQuantile;
        else
            import mir.stat.descriptive.univariate: query = makeWeightedQuantile;
        return query!algorithm(
            allocator, data, weights, probabilities);
    }
}

/++
Accumulate weights against a prepared quantile axis without recalculating boundaries.
The counting weights need not be those used to construct the axis. They must be
finite and nonnegative; zero-weight observations are ignored, including nonfinite
values. Positive-weight observations must be finite. Shapes must match.
No quantile algorithm is selected here because the boundaries are already fixed.
Only counts are allocated here. Dispose fixed counts as for
makeWeightedRelativeFrequencyHistogram; boundary ownership stays with the caller.
+/
auto makeWeightedPercentogram(Counts = double, Allocator, Data, Weights, Axis)(
    ref Allocator allocator, scope auto ref Data data, scope auto ref Weights weights, Axis axis)
    if (isQuantileAxis!Axis)
{
    import mir.stat.descriptive.histogram.api.factory: weightedPercentogramOnAxis;
    return weightedPercentogramOnAxis!(makeHistogram, Counts, releaseCounts)(
        weights, data, axis, allocator);
}

// Safe allocation preserves const input, read-only views, and independent ownership.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.stat.descriptive.histogram.traits: AdaptiveCounts;
    import mir.stat.descriptive.histogram.axis: isQuantileAxis;
    SafeAllocator allocator;
    const int[5] values = [0, 0, 1, 2, 2];
    auto owner = makeQuantileAxis(allocator, values, 4);
    auto readOnly = owner.axis.lightConst;
    static assert(isQuantileAxis!(typeof(readOnly)));
    auto p = makePercentogram!(AdaptiveCounts!ushort)(allocator, values, readOnly);
    assert(p.total == 5 && p.bins()[1].count == 3);
    assert(allocator.allocations - allocator.releases == 1); // Only boundaries remain.
    // Drop all users before disposing custom boundaries; counts own separate RC storage.
    p = typeof(p).init;
    readOnly = typeof(readOnly).init;
    owner.dispose(allocator);
    assert(allocator.allocations == allocator.releases);
    owner.dispose(allocator); // This owner's repeated disposal is harmless.
    assert(allocator.allocations == allocator.releases);
}

// Duplicate compaction must not change the allocation passed to deallocate.
version(mir_stat_test)
@system pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    struct ExactAllocator
    {
        enum alignment = Mallocator.alignment;
        size_t bytes;
        void[] allocate(size_t n) @safe pure nothrow @nogc
        {
            bytes = n;
            return Mallocator.instance.allocate(n);
        }
        bool deallocate(void[] memory) @system pure nothrow @nogc
        {
            assert(memory.length == bytes);
            bytes = 0;
            return Mallocator.instance.deallocate(memory);
        }
    }
    ExactAllocator allocator;
    const double[5] edges = [0, 0, 1, 2, 2];
    auto owner = makeQuantileAxisFromBoundaries(allocator, edges);
    assert(owner.axis.N_bin == 2 && allocator.bytes == 5 * double.sizeof);
    owner.dispose(allocator);
    assert(allocator.bytes == 0);
}

// Allocation and lazy-input failures release scratch and partially built results.
version(mir_stat_test)
@system pure
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.exception: assertThrown;
    struct FailingAllocator
    {
        enum alignment = Mallocator.alignment;
        size_t failAt, calls, live;
        void[] allocate(size_t n)
        {
            if (++calls == failAt) throw new Exception("axis allocation");
            auto result = Mallocator.instance.allocate(n);
            ++live;
            return result;
        }
        bool deallocate(void[] memory) nothrow @nogc
        {
            --live;
            return Mallocator.instance.deallocate(memory);
        }
    }
    double[3] values = [0, 1, 2], weights = [1, 1, 1];
    foreach (failure; 1 .. 4)
    {
        FailingAllocator allocator = FailingAllocator(failure);
        assertThrown!Exception(makeQuantileAxis(allocator, values, 2));
        assert(allocator.live == 0);
        allocator = FailingAllocator(failure);
        assertThrown!Exception(makeWeightedQuantileAxis(allocator, values, weights, 2));
        assert(allocator.live == 0);
    }
    FailingAllocator allocator;
    static double fail(double x) { throw new Exception("boundary copy"); }
    assertThrown!Exception(makeQuantileAxisFromBoundaries(allocator, values[].sliced.map!fail));
    assert(allocator.live == 0);
    auto owner = makeQuantileAxisFromBoundaries(allocator, values);
    size_t calls;
    double duringInsertion(double x)
    {
        if (++calls == 4) throw new Exception("count insertion");
        return x;
    }
    assertThrown!Exception(makePercentogram(allocator, values[].sliced.map!duringInsertion, owner.axis));
    assert(allocator.live == 1); // Supplied axis ownership was not taken by the factory.
    calls = 0;
    assertThrown!Exception(makeWeightedPercentogram(allocator, values[].sliced.map!duringInsertion,
        weights, owner.axis));
    assert(allocator.live == 1);
    owner.dispose(allocator);
    assert(allocator.live == 0);
}

// Caller-owned integral boundaries retain exact endpoints and maximum values.
version(mir_stat_test)
pure nothrow @nogc
unittest
{
    import std.experimental.allocator.mallocator: Mallocator;
    import std.experimental.allocator: dispose;
    const ulong[2] values = [ulong.max - 1, ulong.max];
    const double[2] probabilities = [0, 1];
    auto prepared = makeQuantileAxis!(QuantileAlgo.type1)(Mallocator.instance, values, probabilities);
    scope(exit) prepared.dispose(Mallocator.instance);
    static assert(is(typeof(prepared.axis).BinType == ulong));
    assert(prepared.axis.high == ulong.max);
    auto histogram = makePercentogram(Mallocator.instance, values, prepared.axis);
    scope(exit) Mallocator.instance.dispose(cast(typeof(histogram).CountType[]) histogram.counts.field);
    assert(histogram.counts == [0, 2, 0]);
}
