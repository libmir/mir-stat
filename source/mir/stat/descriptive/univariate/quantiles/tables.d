/++ Sorted and partitioned storage for repeated frequency and relative quantiles. +/
module mir.stat.descriptive.univariate.quantiles.tables;

import mir.stat.descriptive.univariate.quantiles.common;
import mir.stat.descriptive.univariate.quantiles.harrell_davis;
import mir.stat.descriptive.univariate.quantiles.paired;
import mir.stat.descriptive.weighting: WeightInterpretation;
import mir.internal.utility: isFloatingPoint;
import mir.ndslice.slice: Slice;
import std.traits: isIntegral;
import mir.stat.descriptive.univariate.means: midpoint;

private F selectedSpread(F, T)(T lower, T upper)
{
    static if (isIntegral!T)
    {
        const ulong distance = cast(ulong) upper - cast(ulong) lower;
        static if (isIntegral!F)
            assert(distance <= F.max, "weightedInterquartileRange: result is out of range");
        return cast(F) distance;
    }
    else
        return cast(F)(cast(real) upper - cast(real) lower);
}

private F relativeRankSpread(F, Element, QuantileAlgo algorithm, Table)(ref Table table)
{
    static if (algorithm == QuantileAlgo.type3)
    {
        const lower = table.quantile!algorithm(0.25);
        const upper = table.quantile!algorithm(0.75);
        return selectedSpread!F(lower, upper);
    }
    else
    {
        // Keep the local origin of each quartile until subtraction.
        alias Location = QuantileLocation!Element;
        const lower = table.evaluate!(Location, algorithm)(0.25);
        const upper = table.evaluate!(Location, algorithm)(0.75);
        return cast(F)upper.difference(lower);
    }
}

/++
An owning snapshot for repeated weighted quantiles, medians, and IQRs.

Construct with $(REF weightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted), $(REF rcWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted),
or $(REF makeWeightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted). Construction copies positive-weight
observations into O(n) storage. Entries already ordered by value and then by
weight take O(n) time to prepare, including reverse-ordered entries. Other
inputs use the usual sort, as do equal-weight ties between opposite signed zeros.
Later changes to the inputs do not affect the table. Each scalar query takes
O(log n) time and allocates no memory.

Use $(REF weightedQuantileTable, mir, stat, descriptive, univariate, quantiles, weighted) for probabilities or relative emphasis and choose the estimator at each query: scaling all weights by the same positive factor leaves the
mathematical definition unchanged. The default relative table supports `type1` and
`type2`. With observations [0, 10] and equal weights, the first
selects 0 at probability 0.5. The second averages at the exact split and gives
5. This table uses type1 for quantiles and IQR, and type2
for the median. Pass type 3 to $(REF weightedQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)
to construct a $(LREF NearestEvenWeightedQuantileTable).
For types 4 through 9, pass the desired estimator to
$(REF weightedQuantileTableSortFirst, mir, stat, descriptive, univariate, quantiles, weighted)
to construct a $(LREF ContinuousWeightedQuantileTable). The default method is
Akinshin. Pass $(D RelativeQuantileMethod.fractionalRank) after the estimator
for fractional ranks. A Harrell-Davis estimator constructs a
$(LREF HarrellDavisWeightedQuantileTable). On these specialized tables the
construction estimator determines the median and the default IQR. Use
$(D interquartileRange) to preserve small spreads between large observations.

Use $(REF frequencyQuantileTable, mir, stat, descriptive, univariate, quantiles, frequency) for counts of repeated observations. With values
[0, 10] and counts [1, 3], the represented sample is [0, 10, 10, 10].
Frequency tables store exact cumulative counts so that expanded-sample
queries can locate ranks without expanding that sample. Quantiles and IQR
default to type 7. The median is the median of the expanded sample.

For one batch of known probabilities, $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted) already shares
preparation; use a table when queries arrive separately or the data are reused.
The numerical limits of $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted) also apply here.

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

/++ An owning sorted table for type 3 relative-weight quantiles.
Construct with $(D QuantileAlgo.type3) on a weightedQuantileTableSortFirst
factory. Copies share the sorted positive-weight rows. Equal weights use
ordinary ranks. Unequal weights use a binary search with an exact linear
scan for ambiguous transitions. Queries allocate no scratch.
Params:
    Iterator = iterator over owned prepared rows
    customAllocated = whether the caller disposes the storage with its allocator
+/
struct NearestEvenWeightedQuantileTable(Iterator, bool customAllocated = false)
{
    private Slice!Iterator entries;
    private FractionalRankState state;
    private alias Element = typeof(entries[0].value);

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return entries.length; }

    /++ Round the fractional rank to select an observation from a nonempty table.
    Params:
        F = integral or floating-point result type, defaulting to the observation type
        probability = floating-point probability in [0, 1]
    Returns:
        The selected observation converted to F. Halfway ties select the even
        one-based rank. Zero and one select the positive-weight extrema.
    +/
    F quantile(F = typeof(entries[0].value), P)(P probability) const
        if (validRelativeQuantileResult!(F, QuantileAlgo.type3) && isFloatingPoint!P)
    {
        assert(length, "NearestEvenWeightedQuantileTable: table must not be empty");
        return preparedWeightedQuantileAt!(F, WeightInterpretation.relative, QuantileAlgo.type3)(
            entries.lightScope, probability, state);
    }

    /++ Params:
        F = integral or floating-point result type, defaulting to the observation type
    Returns:
        The observation selected at probability 0.5 as F, breaking halfway ties toward the even rank.
    +/
    F median(F = Element)() const
        if (validRelativeQuantileResult!(F, QuantileAlgo.type3))
    {
        return quantile!F(0.5);
    }

    /++ Params:
        F = result type, defaulting to the observation type. Integral results require integral observations
            and must accommodate the difference.
    Returns:
        The difference between the observations selected at probabilities 0.75 and 0.25 as F.
    +/
    F interquartileRange(F = Element)() const
        if (isFloatingPoint!F || (isIntegral!Element && isIntegral!F))
    {
        return selectedSpread!F(quantile(0.25), quantile(0.75));
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            if (length)
                releaseQuantiles(allocator, entries);
            entries = typeof(entries).init;
        }
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedQuantile, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    enum a = A.type3;
    const long[4] x = [long.max, 0, long.max - 2, long.max - 1];
    const int[4] w = [1, 0, 1, 2];
    auto table = rcWeightedQuantileTableSortFirst!a(x, w);
    static foreach (m; [M.automatic, M.fractionalRank])
        static assert(is(typeof(table) == typeof(rcWeightedQuantileTableSortFirst!(a, m)(x, w))));
    static assert(!__traits(compiles, rcWeightedQuantileTableSortFirst!(a, M.akinshin)(x, w)));
    static assert(!__traits(compiles, table.quantile!(A.type7)(0.5)));
    static assert(!__traits(compiles, table.quantile(1)));
    static assert(is(typeof(table.quantile(0.5)) == long));
    assert(table.length == 3);
    const double[8] levels = [0, nextDown(0.5), 0.5, nextUp(0.5),
        nextDown(0.875), 0.875, nextUp(0.875), 1];
    const long[8] expected = [x[2], x[2], x[3], x[3], x[3], x[3], x[0], x[0]];
    foreach (i, p; levels)
        assert(table.quantile(p) == expected[i]);

    const int[3] values = [0, 10, 20], equal = [3, 3, 3];
    const int[3] single = [0, 1, 0];
    const one = rcWeightedQuantileTableSortFirst!a(values, single);
    assert(one.length == 1 && one.quantile(0.25) == 10);
    const ordinary = rcWeightedQuantileTableSortFirst!a(values, equal);
    const knot = 2.5 / 3;
    foreach (p; [nextDown(knot), knot, nextUp(knot)])
        assert(ordinary.quantile(p) == rcWeightedQuantile!a(values, equal, p));

    // Both boundaries of the middle row round to the same cumulative mass.
    const real[3] tiny = [1, 0x1p-200L, 1];
    const middle = rcWeightedQuantileTableSortFirst!(a, M.fractionalRank)(values, tiny);
    assert(middle.quantile(nextDown(0.5)) == 0);
    assert(middle.quantile(0.5) == 10);
    assert(middle.quantile(nextUp(0.5)) == 10);

    // Sorting equal values by increasing mass puts the transition at 3/8.
    const int[3] tied = [0, 10, 10], masses = [1, 2, 1];
    assert(rcWeightedQuantileTableSortFirst!a(tied, masses).quantile(0.4375) == 10);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : rcWeightedQuantileTableSortFirst;
    enum a = QuantileAlgo.type3;
    // Rounding both weights to binary64 would turn the first case into a tie.
    enum large = 1UL << 53;
    foreach (lowFirst; [false, true])
    {
        int[2] values = [10, 20];
        ulong[2] weights = [large + !lowFirst, large + lowFirst];
        auto owner = rcWeightedQuantileTableSortFirst!a(values, weights);
        const copy = owner;
        owner = typeof(owner).init;
        values[] = 0;
        weights[] = 0;
        assert(copy.quantile(0.75) == (lowFirst ? 20 : 10));
    }
}

version (mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : makeWeightedQuantileTableSortFirst;
    QuantileTestAllocator!() allocator;
    // The total exceeds ulong.max and the median is an exact tie.
    enum edge = (1UL << 62) + 1;
    const ulong[3] weights = [edge, 2 * edge + 1, edge];
    const int[3] values = [10, 20, 30];
    auto table = makeWeightedQuantileTableSortFirst!(QuantileAlgo.type3, RelativeQuantileMethod.fractionalRank)(
        allocator, values, weights);
    static assert(is(typeof(table.quantile!double(0.5)) == double));
    assert(table.median!double == 20);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    table.dispose(allocator);
    assert(!table.length && allocator.releases == 1);
}

/++ An owning sorted table for scalar relative-weight quantiles of types 4 through 9.
The weightedQuantileTableSortFirst factories select the method at construction.
Queries can change the estimator within that method. Copies share the sorted
positive-weight rows. Equal weights use ordinary ranks. Queries allocate no
scratch. Broad Akinshin windows and ambiguous fractional ranks with tiny
weights can require a linear scan.
Params:
    Iterator = iterator over owned prepared rows
    defaultAlgorithm = estimator selected at construction (type 4 through 9)
    method = akinshin (the factory default) or fractionalRank
    customAllocated = whether the caller disposes the storage with its allocator
+/
struct ContinuousWeightedQuantileTable(Iterator, QuantileAlgo defaultAlgorithm,
    RelativeQuantileMethod method, bool customAllocated = false)
    if (isWeightedUniformQuantile!defaultAlgorithm &&
        (method == RelativeQuantileMethod.akinshin || method == RelativeQuantileMethod.fractionalRank))
{
    private Slice!Iterator entries;
    static if (method == RelativeQuantileMethod.fractionalRank)
        private FractionalRankState state;
    else
        private AkinshinTableState state;
    private alias Element = typeof(entries[0].value);

    private F evaluate(F, QuantileAlgo algorithm, P)(P probability) const
    {
        assert(length, "ContinuousWeightedQuantileTable: table must not be empty");
        return preparedWeightedQuantileAt!(F, WeightInterpretation.relative, algorithm)(
            entries.lightScope, probability, state);
    }

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return entries.length; }

    /++ Params:
        F = floating-point result type, inferred as for weightedQuantile when omitted
        algorithm = type 4 through 9, defaulting to the estimator selected at construction
        probability = floating-point probability in [0, 1]
    Returns:
        The scalar estimate for the table's method. Zero and one select the positive-weight extrema.
    +/
    F quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability) const
        if (isFloatingPoint!F && isWeightedUniformQuantile!algorithm && isFloatingPoint!P)
    {
        return evaluate!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability) const
        if (isWeightedUniformQuantile!algorithm && isFloatingPoint!P)
    {
        alias F = quantileType!(typeof(entries[0].value), algorithm);
        return quantile!(F, algorithm)(probability);
    }

    /++ Params:
        F = floating-point result type, defaulting to the mean type of the observations
    Returns:
        The construction estimator at probability 0.5 as F.
    +/
    F median(F = WeightedQuantileResult!(Element[], defaultAlgorithm))() const
        if (isFloatingPoint!F)
    {
        return quantile!F(0.5);
    }

    /++ Params:
        F = floating-point result type, defaulting to the mean type of the observations
        algorithm = type 4 through 9, defaulting to the construction estimator
    Returns:
        The third quartile minus the first quartile as F, computed before rounding the quartiles to F.
    +/
    F interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)() const
        if (isWeightedUniformQuantile!algorithm && isFloatingPoint!F)
    {
        return relativeRankSpread!(F, Element, algorithm)(this);
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)() const
        if (isWeightedUniformQuantile!algorithm)
    {
        return interquartileRange!(WeightedQuantileResult!(Element[], algorithm), algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            if (length)
                releaseQuantiles(allocator, entries);
            entries = typeof(entries).init;
        }
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedQuantile, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias U = UniformQuantileStorage;
    const double[5] x = [2, 1, 4, 3, double.nan];
    // With sorted masses [1, 1, 1, 3], the limiting window width is
    // sum(w*w)/sum(w) = 2, exactly the mass of the first two rows.
    const double[5][4] cases = [[1., 1., 1., 1., 0.], [3., 1., 7., 2., 0.],
        [1., 1., 3., 1., 0.], [1e-25, 1., 2., 3., 0.]];
    const U[4] layouts = [U.equalMass, U.cumulative, U.expandedPrefixes, U.masses];
    foreach (i, ref w; cases)
    {
        const table = rcWeightedQuantileTableSortFirst!(A.type8)(x, w);
        assert(table.length == 4 && table.state.uniform == layouts[i]);
        static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
            foreach (p; [0., nextUp(0.), 0.25, nextDown(0.5), nextUp(0.5), 0.9, 1.])
                assert(table.quantile!(real, a)(p) == rcWeightedQuantile!(real, a)(x, w, p));
        assert(table.quantile(0.75) == rcWeightedQuantile!(A.type8)(x, w, 0.75));
        static assert(!__traits(compiles, table.quantile!(A.type2)(0.5)));
        static assert(!__traits(compiles, table.quantile!(A.harrellDavis)(0.5)));
        static assert(!__traits(compiles, table.quantile!int(0.5)));
    }
    // A copy owns its rows after both the first RC handle and the inputs expire.
    auto retained()
    {
        int[3] values = [1, 1, 9], weights = [2, 1, 4];
        auto owner = rcWeightedQuantileTableSortFirst!(A.type7)(values, weights);
        auto copy = owner;
        values[] = 0;
        weights[] = 0;
        return copy;
    }
    const copy = retained();
    assert(copy.quantile(1.0) == 9 && copy.length == 3);
}

version (mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : makeWeightedQuantileTableSortFirst;
    QuantileTestAllocator!() allocator;
    alias A = QuantileAlgo;
    const float[2] values = [4, 12], weights = [1, 1];
    auto table = makeWeightedQuantileTableSortFirst!(A.type5)(allocator, values, weights);
    assert(table.quantile(0.5) == 8 && table.quantile!(A.type9)(1.) == 12);
    assert(table.median == 8 && table.interquartileRange == 8);
    static assert(is(typeof(table.quantile(0.5)) == float));
    assert(allocator.allocations == 1 && allocator.releases == 0);
    table.dispose(allocator);
    assert(!table.length && allocator.releases == 1);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : rcWeightedQuantileTableSortFirst;
    alias A = QuantileAlgo;
    enum method = RelativeQuantileMethod.fractionalRank;

    // At p = 5/16 the target mass is 5/4, one eighth of the way
    // through the second row. Adding the six offsets to rank 1 + 1/8
    // gives distinct, exactly representable fractions of the first gap.
    const int[3] x = [0, 64, 128], w = [1, 2, 1];
    const table = rcWeightedQuantileTableSortFirst!(A.type7, method)(x, w);
    enum p = 5.0 / 16;
    assert(table.quantile!(A.type4)(p) == 8);
    assert(table.quantile!(A.type5)(p) == 40);
    assert(table.quantile!(A.type6)(p) == 28);
    assert(table.quantile(p) == 52);
    assert(table.quantile!(A.type8)(p) == 36);
    assert(table.quantile!(A.type9)(p) == 37);

    // The median lies halfway through the tiny middle mass even though
    // both of its cumulative boundaries round to 2. Its rank is 2.5.
    const int[5] values = [0, 10, 20, 30, 40];
    const real[5] weights = [1, 1, 0x1p-200L, 1, 1];
    const tiny = rcWeightedQuantileTableSortFirst!(A.type4, method)(values, weights);
    assert(tiny.quantile(0.5) == 15);
    assert(tiny.quantile!(A.type7)(0.5) == 20);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedQuantile, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const double[6] x = [2, 1, 4, 3, 2, double.nan];
    const double[6][3] cases = [[1., 1., 1., 1., 1., 0.], [7., 1., 3., 2., 1., 0.],
        [1., 1., 1., 1., 0x1p-200, 0.]];
    foreach (i, ref w; cases)
    {
        const table = rcWeightedQuantileTableSortFirst!(A.type8, M.fractionalRank)(x, w);
        assert(table.length == 5);
        assert(table.state.equalMass == (i == 0) && table.state.rawMasses == (i == 2));
        static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
            foreach (p; [0., nextUp(0.), 0.25, nextDown(0.5), 0.5, nextUp(0.5), 0.9, 1.])
                assert(table.quantile!(real, a)(p) == rcWeightedQuantile!(real, a, M.fractionalRank)(x, w, p));
        assert(table.quantile(0.75) == rcWeightedQuantile!(A.type8, M.fractionalRank)(x, w, 0.75));
        static assert(!__traits(compiles, table.quantile!(A.type3)(0.5)));
        static assert(!__traits(compiles, table.quantile!(A.harrellDavis)(0.5)));
        static assert(!__traits(compiles, table.quantile!int(0.5)));
    }

    // For binary64 real, forcing the raw-mass path changes this result by one ulp.
    double[4] values = [0, 1, 2, 3], weights = [1, 3, 5, 8];
    const p = 0.059694030596940305;
    const expected = rcWeightedQuantile!(A.type7, M.fractionalRank)(values, weights, p);
    auto owner = rcWeightedQuantileTableSortFirst!(A.type7, M.fractionalRank)(values, weights);
    const copy = owner;
    owner = typeof(owner).init;
    values[] = weights[] = 0;
    assert(copy.quantile(p) == expected);
}

version (mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : makeWeightedQuantileTableSortFirst;
    QuantileTestAllocator!() allocator;
    alias A = QuantileAlgo;
    const float[3] values = [20, 0, 10], weights = [1, 1, 2];
    auto table = makeWeightedQuantileTableSortFirst!(A.type4, RelativeQuantileMethod.fractionalRank)(
        allocator, values, weights);
    static assert(is(typeof(table.quantile(0.5)) == float));
    assert(table.quantile(0.5) == 5 && table.quantile!(A.type7)(0.5) == 10);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    table.dispose(allocator);
    assert(!table.length && allocator.releases == 1);
}

/++ An owning sorted table for repeated relative-weight Harrell-Davis quantiles.
Choose trimming at construction. Direct and corrected midpoint integration
share the same preparation within each pair. Queries allocate no scratch.
Untrimmed queries scan all rows. Trimmed queries locate the window by binary
search and scan the overlapping rows.
Params:
    Iterator = iterator over owned prepared rows
    defaultAlgorithm = direct or midpoint Harrell-Davis estimator, trimmed or untrimmed
    customAllocated = whether the caller disposes the storage with its allocator
+/
struct HarrellDavisWeightedQuantileTable(Iterator, QuantileAlgo defaultAlgorithm, bool customAllocated = false)
    if (isHarrellDavis!defaultAlgorithm)
{
    private Slice!Iterator entries;
    private HarrellDavisTableState!defaultAlgorithm state;

    // Trimming requires power-of-two normalization to preserve exact window edges.
    private enum supports(QuantileAlgo algorithm) = isHarrellDavis!algorithm &&
        isTrimmedHarrellDavis!algorithm == isTrimmedHarrellDavis!defaultAlgorithm;
    private alias Element = typeof(entries[0].value);

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return entries.length; }

    /++ Params:
        F = floating-point result type, inferred as for weightedQuantile when omitted
        algorithm = Harrell-Davis estimator with the same trimming rule, defaulting to the construction estimator
        probability = floating-point probability in [0, 1]
    Returns:
        The scalar estimate. Zero and one select the positive-weight extrema.
    +/
    F quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability) const
        if (isFloatingPoint!F && supports!algorithm && isFloatingPoint!P)
    {
        assert(length, "HarrellDavisWeightedQuantileTable: table must not be empty");
        return preparedWeightedQuantileAt!(F, WeightInterpretation.relative, algorithm)(
            entries.lightScope, probability, state);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability) const
        if (supports!algorithm && isFloatingPoint!P)
    {
        alias F = quantileType!(typeof(entries[0].value), algorithm);
        return quantile!(F, algorithm)(probability);
    }

    /++ Params:
        F = floating-point result type, defaulting to the mean type of the observations
    Returns:
        The construction estimator at probability 0.5 as F.
    +/
    F median(F = WeightedQuantileResult!(Element[], defaultAlgorithm))() const
        if (isFloatingPoint!F)
    {
        return quantile!F(0.5);
    }

    /++ Params:
        F = floating-point result type, defaulting to the mean type of the observations
        algorithm = either Harrell-Davis estimator with the same trimming rule, defaulting to the construction estimator
    Returns:
        The third quartile minus the first quartile as F, computed before rounding the quartiles to F.
    +/
    F interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)() const
        if (supports!algorithm && isFloatingPoint!F)
    {
        assert(length, "HarrellDavisWeightedQuantileTable: table must not be empty");
        return harrellDavisSpread!(F, algorithm, false)(entries.lightScope, 0.25, 0.75,
            state.effectiveSize, state.squaredMass);
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)() const
        if (supports!algorithm)
    {
        return interquartileRange!(WeightedQuantileResult!(Element[], algorithm), algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used to construct the table
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            if (length)
                releaseQuantiles(allocator, entries);
            entries = typeof(entries).init;
        }
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedInterquartileRange, rcWeightedQuantileTableSortFirst, tryRcWeightedQuantileTableByPartition;
    alias A = QuantileAlgo;
    const ulong[4] x = [ulong.max - 3, ulong.max - 2, ulong.max - 1, ulong.max];
    // Partitioning declines this grid. Both quartiles round to the same double.
    const double[4] w = [1, 0x1p-33, 1, 1];
    assert(tryRcWeightedQuantileTableByPartition!(A.trimmedHarrellDavis)(x, w).isNull);
    static foreach (direct; [A.harrellDavis, A.trimmedHarrellDavis])
    {{
        enum mid = direct == A.harrellDavis ? A.harrellDavisMidpoint : A.trimmedHarrellDavisMidpoint;
        const table = rcWeightedQuantileTableSortFirst!direct(x, w);
        assert(table.median!real == table.quantile!real(0.5));
        assert(table.interquartileRange > 0);
        assert(table.interquartileRange == rcWeightedInterquartileRange!direct(x, w));
        assert(table.interquartileRange!(real, mid) == rcWeightedInterquartileRange!(real, mid)(x, w));
        static assert(!__traits(compiles, table.interquartileRange!int()));
        static assert(!__traits(compiles, table.interquartileRange!(A.type7)()));
    }}
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedQuantile, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const double[6] x = [2, 1, 4, 3, 2, double.nan], w = [7, 1, 3, 2, 1e-25, 0];
    static foreach (direct; [A.harrellDavis, A.trimmedHarrellDavis])
    {{
        enum trimmed = direct == A.trimmedHarrellDavis;
        enum midpoint = trimmed ? A.trimmedHarrellDavisMidpoint : A.harrellDavisMidpoint;
        enum other = trimmed ? A.harrellDavis : A.trimmedHarrellDavis;
        const table = rcWeightedQuantileTableSortFirst!direct(x, w);
        assert(table.length == 5);
        static assert(!__traits(compiles, table.quantile!other(0.5)));
        static assert(!__traits(compiles, table.quantile!(real, A.type7)(0.5)));
        static assert(!__traits(compiles, table.quantile!int(0.5)));
        static assert(!__traits(compiles, rcWeightedQuantileTableSortFirst!(direct, M.fractionalRank)(x, w)));
        foreach (p; [0., 0.01, nextDown(0.5), 0.5, nextUp(0.5), 0.9, 1.])
        {
            assert(table.quantile(p) == rcWeightedQuantile!direct(x, w, p));
            assert(table.quantile!(real, midpoint)(p) == rcWeightedQuantile!(real, midpoint)(x, w, p));
        }
    }}

    // The symmetric lower edge (11 - sqrt(49)) / 2 excludes the outlier exactly.
    double[3] values = [1, -1e20, 0], weights = [6, 2, 3];
    auto owner = rcWeightedQuantileTableSortFirst!(A.trimmedHarrellDavisMidpoint)(values, weights);
    assert(values[0] == 1 && weights[0] == 6);
    const copy = owner;
    owner = typeof(owner).init;
    values[] = weights[] = 0;
    assert(copy.quantile(0.5) > 0 && copy.quantile(0.5) < 1);
    assert(copy.quantile!(A.trimmedHarrellDavis)(0.5) == copy.quantile(0.5));
}

version (mir_stat_test)
@system pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : makeWeightedQuantileTableSortFirst;
    QuantileTestAllocator!() allocator;
    const int[2] x = [3, 7], w = [0, 2];
    auto table = makeWeightedQuantileTableSortFirst!(QuantileAlgo.harrellDavisMidpoint)(allocator, x, w);
    static assert(is(typeof(table.quantile(0.5)) == double));
    assert(table.length == 1 && table.quantile(0.5) == 7);
    assert(table.median == 7 && table.interquartileRange == 0);
    assert(allocator.allocations == 1 && allocator.releases == 0);
    table.dispose(allocator);
    assert(!table.length && allocator.releases == 1);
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
            return selectedSpread!F(lower, upper);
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

package enum weightedTableDefault(WeightInterpretation interpretation) =
    interpretation == WeightInterpretation.frequency ? QuantileAlgo.type7 : QuantileAlgo.type1;

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency :
        rcFrequencyQuantileTableByPartition, rcFrequencyQuantileTableSortFirst;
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
    assert(copy.state.nodes.length == 64 && copy.state.nodes[0].used == copy.state.nodes.length);
    assert(copy.interquartileRange == sorted.interquartileRange);
}

version (mir_stat_test)
@system unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency :
        makeFrequencyQuantileTableByPartition, rcFrequencyQuantileTableByPartition, rcFrequencyQuantileTableSortFirst;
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

// Preserve the small-table budget, then reserve one pivot per 32 positive
// rows. Node links are one-based ubytes with zero reserved for a missing link.
private size_t weightedPartitionCapacity(size_t count) @safe pure nothrow @nogc
{
    import std.algorithm.comparison : min, max;
    return count < 2 ? 0 : min(count, ubyte.max, max(64, count / 32));
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    assert(weightedPartitionCapacity(1) == 0);
    assert(weightedPartitionCapacity(2) == 2);
    assert(weightedPartitionCapacity(64) == 64);
    assert(weightedPartitionCapacity(2079) == 64);
    assert(weightedPartitionCapacity(2080) == 65);
    assert(weightedPartitionCapacity(4096) == 128);
    assert(weightedPartitionCapacity(8159) == 254);
    assert(weightedPartitionCapacity(8160) == 255);
    assert(weightedPartitionCapacity(size_t.max) == 255);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : rcFrequencyQuantileTableByPartition;
    int[8192] values;
    uint[8192] counts;
    foreach (i, ref value; values)
        value = cast(int)((113 * i) % values.length);

    // Zero-count rows must not increase the cache budget.
    counts[0 .. 4096] = 1;
    auto partial = rcFrequencyQuantileTableByPartition(values, counts);
    assert(partial.state.nodes.length == 128);

    counts[] = 1;
    auto table = rcFrequencyQuantileTableByPartition(values, counts);
    auto nodes = table.state.nodes.lightScope;
    assert(nodes.length == ubyte.max);
    // With unit counts, the inverse CDF at (rank + 1) / n is exactly rank.
    foreach (i; 0 .. 512)
    {
        const rank = (673 * i) % values.length;
        assert(table.quantile!(QuantileAlgo.type1)((rank + 1.0) / values.length) == rank);
    }
    assert(nodes[0].used == ubyte.max);
    // A missing link could still give the right answer by repartitioning.
    // Follow the last pivot's rank from the root. Children are appended
    // after their parents, so each link must advance to a larger ID.
    const last = nodes[$ - 1].first;
    size_t id = 1;
    while (id < nodes.length)
    {
        const node = nodes[id - 1];
        const next = last < node.first ? node.left : node.right;
        assert(next > id);
        id = next;
    }
    assert(id == ubyte.max);
    assert(table.quantile!(QuantileAlgo.type1)((last + 1.0) / values.length) == last);
    assert(nodes[0].used == ubyte.max);
}

private auto findWeightedPartition(bool byIndex = false, bool orderTies = false, Rows, Nodes, Mass, Target)(
    Rows rows, Nodes nodes, Mass total, scope Target target, size_t firstAllowed = 0, Mass massBefore = 0)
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
            // An uncached lower pivot can lie inside this unresolved range.
            // Keep it in place while selecting the other end of a scan.
            static if (orderTies && (byIndex || is(Target == TrimBoundary!Mass)))
                if (low < firstAllowed)
                {
                    low = firstAllowed;
                    base = massBefore;
                }
            size_t first, end;
            Mass below, equal;
            const pivot = partitionWeightedRows!orderTies(rows[low .. high], first, end, below, equal);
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
        else static if (is(Target == TrimBoundary!Mass))
        {
            const goLeft = hit.first > low && !target(hit.before);
            const goRight = hit.end < high && target(hit.through);
        }
        else static if (is(Target == WindowBoundary))
        {
            const goLeft = hit.first > low && (target.reflected ?
                target.before(total - hit.before) : !target.before(hit.before));
            const goRight = hit.end < high && (target.reflected ?
                !target.before(total - hit.through) : target.before(hit.through));
        }
        else static if (orderTies)
        {
            // Compare p * total in mass units. Dividing rounded boundaries
            // by total can move a probability across a rank transition.
            const goLeft = hit.first > low && target <= WeightedQuantileExpansion(hit.before);
            const goRight = hit.end < high && target > WeightedQuantileExpansion(hit.through);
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

/++ Owning relative-weight table with shared mutable partition storage.
The default table supports types 1 and 2. Selecting a trimmed Harrell-Davis
estimator at construction supports both direct and corrected midpoint queries.
The cache grows with the number of positive-weight rows up to 255 pivots.
Serialize queries through all copies.
Params:
    Iterator = iterator over positive-weight rows
    StateIterator = iterator over cached partitions
    customAllocated = whether the caller disposes the storage with its allocator
    defaultAlgorithm = type1 or the trimmed estimator selected at construction
+/
struct PartitionedWeightedQuantileTable(Iterator, StateIterator, bool customAllocated = false,
    QuantileAlgo defaultAlgorithm = QuantileAlgo.type1)
    if (defaultAlgorithm == QuantileAlgo.type1 || isTrimmedHarrellDavis!defaultAlgorithm)
{
    private alias State = PartitionedWeightedQuantileTableImpl!(Iterator, StateIterator, customAllocated,
        WeightInterpretation.relative, defaultAlgorithm);
    private State state;

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = optional result type; type1 defaults to the observation type
        algorithm = type1 (default) or type2 for the default table, or either trimmed Harrell-Davis estimator for a trimmed table (defaults to the construction choice)
        probability = floating-point probability in [0, 1]
    Returns:
        The quantile at the requested probability. Endpoints select the positive-weight extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if (__traits(compiles, state.quantile!(F, algorithm)(probability)))
    {
        return state.quantile!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if (__traits(compiles, state.quantile!algorithm(probability)))
    {
        return state.quantile!algorithm(probability);
    }

    /++ Params:
        F = floating-point result type, inferred from observations when omitted
    Returns:
        The averaged inverse CDF at probability 0.5 for the default table, or the selected trimmed estimator at 0.5.
    +/
    auto median(F = quantileType!(typeof(state.entries[0].value), QuantileAlgo.type7))()
        if (isFloatingPoint!F)
    {
        return state.median!F();
    }

    /++ Params:
        F = optional result type; type1 defaults to the observation type
        algorithm = type1 (default) or type2 for the default table, or either trimmed Harrell-Davis estimator for a trimmed table (defaults to the construction choice)
    Returns:
        The third quartile minus the first quartile.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)()
        if (__traits(compiles, state.interquartileRange!(F, algorithm)()))
    {
        return state.interquartileRange!(F, algorithm)();
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)()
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

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedInterquartileRange, rcWeightedQuantileTableSortFirst, tryRcWeightedQuantileTableByPartition;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    enum direct = A.trimmedHarrellDavis;
    enum midpoint = A.trimmedHarrellDavisMidpoint;

    // Ties have unequal widths. Fill the cache, then keep moving the window
    // through both copies, including across a near-median trimming edge.
    int[257] x, w;
    foreach (i, ref v; x)
    {
        v = cast(int)(113 * i % 91);
        w[i] = cast(int)(i % 17);
    }
    const values = x, weights = w;
    auto candidate = tryRcWeightedQuantileTableByPartition!midpoint(x, w);
    assert(!candidate.isNull && x == values && w == weights);
    auto table = candidate.get;
    auto copy = table;
    candidate.nullify();
    x[] = w[] = 0;
    const sorted = rcWeightedQuantileTableSortFirst!direct(values, weights);
    assert(table.length == sorted.length);
    static assert(is(typeof(table.quantile(0.5)) == double));
    static assert(!__traits(compiles, table.quantile!(A.type1)(0.5)));
    static assert(!__traits(compiles, table.interquartileRange!(A.harrellDavis)()));
    static assert(!__traits(compiles, tryRcWeightedQuantileTableByPartition!(
        direct, RelativeQuantileMethod.fractionalRank)(x, w)));
    foreach (i; 0 .. 129)
    {
        const p = ((i * 83) % 129) / 128.0;
        assert(table.quantile!real(p) is sorted.quantile!(real, midpoint)(p));
        assert(copy.quantile!(real, direct)(p) is sorted.quantile!(real, direct)(p));
    }
    assert(table.state.nodes[0].used == table.state.nodes.length);
    assert(table.median is sorted.quantile!midpoint(0.5));
    assert(copy.interquartileRange is rcWeightedInterquartileRange!midpoint(values, weights));
    assert(table.interquartileRange!(real, direct)() is rcWeightedInterquartileRange!(real, direct)(values, weights));

    // The median window ends exactly at the start of the outlier row.
    // One step above the median retains a sliver of its weight.
    const double[3] outlier = [1e20, 0, 0], masses = [1, 2, 2];
    auto edge = tryRcWeightedQuantileTableByPartition!direct(outlier, masses);
    assert(!edge.isNull && edge.get.median == 0);
    const above = nextUp(0.5L);
    const retained = edge.get.quantile!real(above);
    assert(retained > 0 && retained is rcWeightedQuantileTableSortFirst!direct(
        outlier, masses).quantile!real(above));

    // A power-of-two rescaling preserves the window even for subnormals.
    // The ratios to the largest weight need not be binary fractions.
    const double[4] sample = [1e20, 0, 1, double.nan];
    foreach (unit; [0x1p-1074, 1.0, 0x1p1000])
    {
        const double[4] mass = [3 * unit, unit, 2 * unit, 0];
        auto other = tryRcWeightedQuantileTableByPartition!(direct, RelativeQuantileMethod.akinshin)(sample, mass);
        assert(!other.isNull && other.get.length == 3);
        const expected = rcWeightedQuantileTableSortFirst!direct(sample, mass);
        foreach (p; [0.01L, nextDown(0.5L), 0.5L, nextUp(0.5L), 0.99L])
            assert(other.get.quantile!real(p) is expected.quantile!real(p));
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedQuantileTableSortFirst, tryRcWeightedQuantileTableByPartition;
    enum a = QuantileAlgo.trimmedHarrellDavis;
    // Each odd weight fits the same grid and its square fits in real.
    // One more positive row exceeds the bound on the sum of squares.
    enum digits = real.mant_dig < 64 ? real.mant_dig : 64;
    enum bits = (digits - 1) / 2;
    enum limit = 1 << (digits - 2 * bits);
    enum high = (1UL << bits) - 1;
    int[limit + 1] values;
    ulong[limit + 1] weights;
    foreach (i, ref value; values)
        value = cast(int) i;
    weights[0 .. limit] = high;
    weights[0] -= 2;
    auto candidate = tryRcWeightedQuantileTableByPartition!a(values, weights);
    assert(!candidate.isNull && candidate.get.length == limit);
    const sorted = rcWeightedQuantileTableSortFirst!a(values, weights);
    foreach (p; [0.25L, 0.5L, 0.75L])
        assert(candidate.get.quantile!real(p) is sorted.quantile!real(p));
    weights[$ - 1] = high;
    assert(tryRcWeightedQuantileTableByPartition!a(values, weights).isNull);
}

version (mir_stat_test)
@system unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : tryMakeWeightedQuantileTableByPartition;
    import std.exception : assertThrown;
    enum a = QuantileAlgo.trimmedHarrellDavis;
    QuantileTestAllocator!() allocator;
    double[4] x = [2, 1, -0.0, 0.0];
    // Prefixes fit the common grid, but squares exceed its precision.
    double[4] w = [1, 0x1p-33, 0, 0];
    assert(tryMakeWeightedQuantileTableByPartition!a(allocator, x, w).isNull);
    w = [1, double.min_normal, 0, 0];
    assert(tryMakeWeightedQuantileTableByPartition!a(allocator, x, w).isNull);
    w = [1, 2, 1, 1];
    assert(tryMakeWeightedQuantileTableByPartition!a(allocator, x, w).isNull);
    assert(allocator.allocations == 0);
    w = [0, 0, 0.1, 0];
    auto one = tryMakeWeightedQuantileTableByPartition!a(allocator, x, w);
    assert(!one.isNull && one.get.median is -0.0 && one.get.interquartileRange == 0);
    one.get.dispose(allocator);
    assert(allocator.allocations == 1 && allocator.releases == 1);
    w = [1, 2, 3, 0];
    auto candidate = tryMakeWeightedQuantileTableByPartition!a(allocator, x, w);
    assert(!candidate.isNull && candidate.get.quantile(0.0) is -0.0);
    auto copy = candidate.get;
    assert(copy.quantile(1.0) == 2);
    copy.dispose(allocator);
    assert(!copy.length && allocator.allocations == 3 && allocator.releases == 3);
    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(tryMakeWeightedQuantileTableByPartition!a(failing, x, w));
    assert(failing.releases == 1);
}

/++ An owning relative-weight table for Akinshin quantiles of types 4 through 9.

Construct with $(D tryWeightedQuantileTableByPartition) or its RC or custom
allocator counterpart. The factory can decline before allocation. For unequal
weights the ratios to the largest weight must be exact binary fractions, and
the factory checks a conservative bound on squared masses. For example,
[3, 6, 12] qualifies and [1, 2, 3] declines. Use $(D weightedQuantileTableSortFirst)
when ordered accumulation is needed.

Queries partition rows by value and then by weight. They allocate no memory.
A few nearby queries can reuse partitions. Wide windows order the contributing
rows and their immediate neighbors in place. Many scattered queries can
require repeated partitioning after the cache fills. Its capacity depends
on the number of positive-weight rows and is at most 255 pivots.
Copies share mutable storage. Serialize queries through all copies.
Params:
    Iterator = iterator over positive-weight rows
    StateIterator = iterator over cached partitions
    defaultAlgorithm = estimator selected at construction
    customAllocated = whether the caller disposes the storage with its allocator
+/
struct PartitionedAkinshinQuantileTable(Iterator, StateIterator, QuantileAlgo defaultAlgorithm,
    bool customAllocated = false)
    if (isWeightedUniformQuantile!defaultAlgorithm)
{
    private alias State = PartitionedWeightedQuantileTableImpl!(Iterator, StateIterator, customAllocated,
        WeightInterpretation.relative);
    private State state;
    private alias Element = typeof(state.entries[0].value);
    private Element minimum, maximum;
    private real effectiveSize, squares;
    private real expansionScale = 0;
    private bool equalMass;

    private F evaluate(F, QuantileAlgo algorithm, P)(P probability)
    {
        assert(length && probability >= 0 && probability <= 1);
        if (length == 1 || probability == 0) return cast(F)minimum;
        if (probability == 1) return cast(F)maximum;
        auto rows = state.entries.lightScope;
        auto cache = state.nodes.lightScope;
        if (equalMass)
        {
            auto ranks = FractionalPartitionRows!(typeof(rows), typeof(cache))(rows, cache, state.total);
            return equalWeightQuantile!(F, algorithm)(ranks, probability);
        }
        auto view = AkinshinPartitionRows!(typeof(rows), typeof(cache))(
            rows, cache, state.total, minimum, maximum, expansionScale);
        if (expansionScale)
        {
            alias E = WeightedQuantileExpansion;
            return compensatedWeightedUniformAt!(F, algorithm, true)(
                view, probability, E(state.total * expansionScale), E(squares));
        }
        return weightedUniformQuantileAt!(F, algorithm)(view, probability, effectiveSize);
    }

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = floating-point result type, inferred as for weightedQuantile when omitted
        algorithm = type 4 through 9, defaulting to the estimator selected at construction
        probability = floating-point probability in [0, 1]
    Returns:
        The scalar Akinshin estimate. Zero and one select the positive-weight extrema.
    +/
    F quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if (isFloatingPoint!F && isWeightedUniformQuantile!algorithm && isFloatingPoint!P)
    {
        return evaluate!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if (isWeightedUniformQuantile!algorithm && isFloatingPoint!P)
    {
        return quantile!(quantileType!(Element, algorithm), algorithm)(probability);
    }

    /++ Params:
        F = floating-point result type, defaulting to the mean type of the observations
    Returns:
        The construction estimator at probability 0.5 as F.
    +/
    F median(F = WeightedQuantileResult!(Element[], defaultAlgorithm))()
        if (isFloatingPoint!F)
    {
        return quantile!F(0.5);
    }

    /++ Params:
        F = floating-point result type, defaulting to the mean type of the observations
        algorithm = type 4 through 9, defaulting to the construction estimator
    Returns:
        The third quartile minus the first quartile as F, computed before rounding the quartiles to F.
    +/
    F interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)()
        if (isWeightedUniformQuantile!algorithm && isFloatingPoint!F)
    {
        return relativeRankSpread!(F, Element, algorithm)(this);
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)()
        if (isWeightedUniformQuantile!algorithm)
    {
        return interquartileRange!(WeightedQuantileResult!(Element[], algorithm), algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used at construction
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            state.dispose(allocator);
        }
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    // Duplicate pairs, unequal weights within ties, and a common odd factor.
    int[257] x, w;
    foreach (i, ref v; x)
    {
        v = cast(int)(113 * i % 47);
        w[i] = 3 * cast(int)(i % 5);
    }
    auto candidate = tryRcWeightedQuantileTableByPartition!(A.type7, M.akinshin)(x, w);
    assert(!candidate.isNull && x[1] == 19 && w[1] == 3);
    auto table = candidate.get;
    static assert(is(typeof(table.quantile(0.5)) == double));
    static assert(!__traits(compiles, table.quantile!(A.type3)(0.5)));
    static assert(!__traits(compiles, table.quantile!int(0.5)));
    static assert(!__traits(compiles, table.quantile(1)));
    static assert(!__traits(compiles, tryRcWeightedQuantileTableByPartition!(A.harrellDavis)(x, w)));
    const sorted = rcWeightedQuantileTableSortFirst!(A.type7)(x, w);
    assert(table.length == sorted.length);
    candidate.nullify();
    x[] = w[] = 0;
    static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
    {
        foreach (i; 0 .. 101)
        {
            const p = ((i * 53) % 101) / 100.0L;
            assert(table.quantile!(real, a)(p) is sorted.quantile!(real, a)(p));
        }
        foreach (p; [nextUp(0.0), 1e-22, nextDown(0.5), 0.5, nextUp(0.5), nextDown(1.0)])
            assert(table.quantile!a(p) is sorted.quantile!a(p));
    }
    assert(table.state.nodes[0].used == table.state.nodes.length);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    enum a = QuantileAlgo.type7;
    // With a dominant weight of 256 the first percentile spans over 100
    // rows. Removing a unit weight puts Q/W exactly on a boundary (129).
    // A weight of 64 gives narrower windows whose edges can share one
    // uncached range, exposing a displaced lower pivot on later queries.
    enum m = 256;
    double[m] values, weights;
    const int[2][3] cases = [[m, m], [m - 1, m], [m, 64]];
    foreach (ref sample; cases)
    foreach (reflected; [false, true])
    {
        const n = sample[0], dominant = sample[1];
        foreach (i; 0 .. n)
        {
            const rank = (113 * i) % n;
            values[i] = reflected ? n - 1 - rank : rank;
            weights[i] = rank == n - 1 ? dominant : 1;
        }
        const sorted = rcWeightedQuantileTableSortFirst!a(values[0 .. n], weights[0 .. n]);
        const p = reflected ? 0.99 : 0.01;
        const expected = sorted.quantile(p);
        foreach (prefill; [false, true])
        {
            auto candidate = tryRcWeightedQuantileTableByPartition!a(values[0 .. n], weights[0 .. n]);
            assert(!candidate.isNull);
            auto table = candidate.get;
            assert((table.expansionScale != 0) == (n == m - 1));
            assert(table.state.nodes[0].used < table.state.nodes.length);
            if (prefill)
            {
                // Fill the cache from the opposite end so both selected
                // edges can fall inside the same uncached interval.
                auto rows = table.state.entries.lightScope;
                auto nodes = table.state.nodes.lightScope;
                for (size_t i; nodes[0].used < nodes.length; ++i)
                    findWeightedPartition!(true, true)(rows, nodes, table.state.total,
                        reflected ? i : n - 1 - i);
            }
            assert(table.quantile(p) is expected);
            if (!prefill && n == m)
                assert(table.state.nodes[0].used < table.state.nodes.length);
            assert(table.quantile(p) is expected);
            // Previously cached pivots must still describe their original ranks.
            foreach (i; 1 .. 20)
                assert(table.quantile(i / 20.0) is sorted.quantile(i / 20.0));
        }
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    // Q/W = 2 reaches the first row exactly. Scaling by three exercises
    // reconstruction of the power-of-two normalized expanded prefixes.
    const double[10] x = [-1e20, 0, 1, 2, 3, 4, 5, 6, 7, 8];
    const int[10] w = [6, 12, 3, 3, 3, 3, 3, 3, 3, 3];
    auto candidate = tryRcWeightedQuantileTableByPartition!(A.type4)(x, w);
    assert(!candidate.isNull && candidate.get.expansionScale == 1.5L);
    const sorted = rcWeightedQuantileTableSortFirst!(A.type4)(x, w);
    static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
        foreach (p; [nextUp(0.0), 1e-22, nextDown(0.5), 0.5, nextUp(0.5), nextDown(1.0)])
            assert(candidate.get.quantile!a(p) is sorted.quantile!a(p));
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    // In raw units Q/W = m - 1 + 1/m. The last suffix lies just below
    // this target, while the first suffix reaching it has mass m.
    enum m = 65536;
    const int[3] w = [m, 1, m - 1];
    const double[3] x = [0, 1, 1e20];
    auto candidate = tryRcWeightedQuantileTableByPartition!(QuantileAlgo.type7)(x, w);
    assert(!candidate.isNull);
    static if (real.mant_dig <= 64)
        assert(candidate.get.expansionScale == 1);
    const sorted = rcWeightedQuantileTableSortFirst!(QuantileAlgo.type7)(x, w);
    import std.math : nextDown;
    assert(candidate.get.quantile(nextDown(1.0)) is sorted.quantile(nextDown(1.0)));
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : tryRcWeightedQuantileTableByPartition;
    import mir.ndslice.slice : sliced;
    import mir.ndslice.topology : stride;
    alias A = QuantileAlgo;
    const double[8] x = [double.nan, 99, 5, 99, 3, 99, 1, 99];
    // The total is exact but the bound for squared masses would fail.
    enum weight = 0x1.00000001p0;
    const double[8] w = [0, 99, weight, 99, weight, 99, weight, 99];
    auto values = x[].sliced.stride(2);
    auto weights = w[].sliced.stride(2);
    auto candidate = tryRcWeightedQuantileTableByPartition!(A.type7)(values, weights);
    assert(!candidate.isNull && candidate.get.length == 3);
    assert(candidate.get.quantile(0.25) == 2);
    assert(candidate.get.quantile(0.5) == 3);
    assert(candidate.get.quantile(1.0) == 5);
}

// Use the same shifted CDF comparisons as the sorted window search. In the
// reflected direction the first row visited is the largest observation.
private struct WindowBoundary
{
    real target, total, shift;
    bool reflected, end;

    bool before(real mass) const @safe pure nothrow @nogc
    {
        const position = mass / total - shift;
        return end ? position < target : position <= target;
    }
}

private struct AkinshinPartitionRows(Rows, Nodes)
{
    Rows rows;
    Nodes nodes;
    real total;
    alias Element = typeof(rows[0].value);
    Element minimum, maximum;
    real expansionScale;

    // Retain copies of the window edges and nearby rows across the scale
    // and overlap passes. A later lookup may rearrange the underlying rows.
    alias Row = WeightedQuantileEntry!(Element, WeightInterpretation.relative, QuantileAlgo.type7);
    enum rowCapacity = 6;
    Row[rowCapacity] saved;
    size_t[rowCapacity] indices;
    size_t scanBegin, scanEnd, cursor;
    real massBeforeCursor;

    @property size_t length() const { return rows.length; }
    size_t opDollar() const { return length; }

    size_t windowBound(real target, bool reflected, real shift, bool end)
    {
        return bound(WindowBoundary(target, total, shift, reflected, end));
    }

    size_t bound(WindowBoundary boundary)
    {
        const reflected = boundary.reflected;
        const hit = findWeightedPartition!(false, true)(rows, nodes, total, boundary);
        const mass = rows[hit.first].cumulative;
        const start = reflected ? total - hit.through : hit.before;
        // The pivot may span multiple identical (value, weight) rows.
        size_t lo, hi = hit.end - hit.first - 1;
        while (lo < hi)
        {
            const mid = lo + (hi - lo) / 2;
            if (boundary.before(start + (mid + 1) * mass)) lo = mid + 1;
            else hi = mid;
        }
        remember(reflected ? hit.end - 1 - lo : hit.first + lo, hit);
        return (reflected ? length - hit.end : hit.first) + lo;
    }

    Row rowAt(size_t i, real before)
    {
        // Expanded prefixes use power-of-two normalization and an exact
        // zero low part. Ordinary windows read the inclusive suffix instead.
        const prefix = before + rows[i].cumulative;
        return Row(rows[i].value, expansionScale ? prefix * expansionScale : prefix,
            expansionScale ? 0 : total - before);
    }

    Row remember(size_t i, WeightedPartition!real hit)
    {
        const slot = i % saved.length;
        const mass = rows[hit.first].cumulative;
        const before = hit.before + (i - hit.first) * mass;
        indices[slot] = i + 1;
        return saved[slot] = rowAt(i, before);
    }

    void prepareScan(size_t first, size_t last)
    {
        import mir.ndslice.sorting : sort;
        import mir.primitives : DeepElementType;
        // Include the neighboring boundaries read by the overlap helpers.
        // A fresh partition during either pass could move uncached rows.
        scanBegin = first ? first - 1 : first;
        scanEnd = last < length ? last + 1 : last;
        const lower = findWeightedPartition!(true, true)(rows, nodes, total, scanBegin);
        cursor = scanBegin;
        massBeforeCursor = lower.before + (scanBegin - lower.first) * rows[lower.first].cumulative;
        if (scanEnd > lower.end)
            findWeightedPartition!(true, true)(rows, nodes, total, scanEnd - 1, lower.end, lower.through);

        // The two pivots isolate the exact rank interval. Sorting by the
        // partition comparator preserves every cached pivot and its masses.
        sort!(weightedEntryLess!(DeepElementType!Rows))(rows[scanBegin .. scanEnd]);
    }

    Row opIndex(size_t i)
    {
        if (i >= scanBegin && i < scanEnd)
        {
            // Exact partial sums allow both scan directions and the rewind
            // between passes without retaining a prefix array.
            while (cursor < i) massBeforeCursor += rows[cursor++].cumulative;
            while (cursor > i) massBeforeCursor -= rows[--cursor].cumulative;
            return rowAt(i, massBeforeCursor);
        }
        const slot = i % saved.length;
        if (indices[slot] == i + 1) return saved[slot];
        return remember(i, findWeightedPartition!(true, true)(rows, nodes, total, i));
    }
}

private F equalWeightQuantile(F, QuantileAlgo algorithm, View, P)(scope View view, P probability)
{
    const ranks = quantileRanks!algorithm(view.length, probability);
    const lower = view[ranks.lower].value;
    if (ranks.lower == ranks.upper) return cast(F)lower;
    return interpolateQuantile!F(lower, view[ranks.upper].value, ranks.fraction);
}

/++ Owning relative-weight table for fractional ranks of types 3 through 9.
Queries partition rows on demand, ordering ties by weight. Copies share
mutable rows and a cache of up to 255 pivots, depending on the number of
positive-weight rows. Serialize queries through all copies.
Params:
    Iterator = iterator over positive-weight rows
    StateIterator = iterator over cached partitions
    defaultAlgorithm = estimator selected at construction
    customAllocated = whether the caller disposes the storage with its allocator
+/
struct PartitionedFractionalRankQuantileTable(Iterator, StateIterator, QuantileAlgo defaultAlgorithm,
    bool customAllocated = false)
    if (defaultAlgorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!defaultAlgorithm)
{
    private alias State = PartitionedWeightedQuantileTableImpl!(Iterator, StateIterator, customAllocated,
        WeightInterpretation.relative);
    private State state;
    private bool equalMass, rawMasses;
    private alias Element = typeof(state.entries[0].value);

    private F evaluate(F, QuantileAlgo algorithm, P)(P probability)
    {
        assert(length && probability >= 0 && probability <= 1);
        auto rows = state.entries.lightScope;
        if (length == 1) return cast(F)rows[0].value;
        auto cache = state.nodes.lightScope;
        auto view = FractionalPartitionRows!(typeof(rows), typeof(cache))(rows, cache, state.total);
        if (probability == 0) return cast(F)view[0].value;
        if (probability == 1) return cast(F)view[length - 1].value;
        if (equalMass) return equalWeightQuantile!(F, algorithm)(view, probability);

        alias E = WeightedQuantileExpansion;
        const target = E(state.total) * E(probability);
        const hit = findWeightedPartition!(false, true)(rows, cache, state.total, target);
        const mass = rows[hit.first].cumulative;
        // A pivot can cover several identical (value, weight) pairs. Find
        // the first row reaching the target without rounding a quotient.
        size_t row = hit.first, last = hit.end - 1;
        while (row < last)
        {
            const mid = row + (last - row) / 2;
            if (target > E(hit.before + (mid + 1 - hit.first) * mass))
                row = mid + 1;
            else
                last = mid;
        }
        const before = hit.before + (row - hit.first) * mass;
        return partitionedFractionalRankAt!(F, algorithm)(view, probability, row, before,
            mass, state.total, rawMasses, target);
    }

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = result type, defaulting to the observation type for type 3 and the mean type otherwise
        algorithm = type 3 through 9, defaulting to the construction estimator
        probability = floating-point probability in [0, 1]
    Returns:
        The scalar fractional-rank estimate. Type 3 selects the nearest rank
        with ties to even. Zero and one select the positive-weight extrema.
    +/
    F quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if ((algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm) &&
            validRelativeQuantileResult!(F, algorithm) && isFloatingPoint!P)
    {
        return evaluate!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if ((algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm) && isFloatingPoint!P)
    {
        alias F = WeightedQuantileResult!(typeof(state.entries[0].value)[], algorithm);
        return quantile!(F, algorithm)(probability);
    }

    /++ Params:
        F = result type, defaulting to the observation type for type 3 and the mean type otherwise
    Returns:
        The construction estimator at probability 0.5 as F.
    +/
    F median(F = WeightedQuantileResult!(Element[], defaultAlgorithm))()
        if (validRelativeQuantileResult!(F, defaultAlgorithm))
    {
        return quantile!F(0.5);
    }

    /++ Params:
        F = result type, defaulting to the observation type for type 3 and the mean type otherwise
            Integral results require integral observations and must accommodate the difference.
        algorithm = type 3 through 9, defaulting to the construction estimator
    Returns:
        The third quartile minus the first quartile as F, computed before rounding the quartiles to F.
    +/
    F interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)()
        if ((algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm) &&
            (isFloatingPoint!F || (algorithm == QuantileAlgo.type3 && isIntegral!Element && isIntegral!F)))
    {
        return relativeRankSpread!(F, Element, algorithm)(this);
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)()
        if ((algorithm == QuantileAlgo.type3 || isWeightedUniformQuantile!algorithm))
    {
        return interquartileRange!(WeightedQuantileResult!(Element[], algorithm), algorithm)();
    }

    static if (customAllocated)
    {
        /++ Release the shared storage once, after all copies are finished.
        Params:
            allocator = allocator used at construction
        +/
        void dispose(Allocator)(auto ref Allocator allocator)
        {
            state.dispose(allocator);
        }
    }
}

// Return a copy because the next lookup can rearrange an uncached range.
private struct FractionalPartitionRows(Rows, Nodes)
{
    Rows rows;
    Nodes nodes;
    real total;

    @property size_t length() const { return rows.length; }

    auto opIndex(size_t i)
    {
        const hit = findWeightedPartition!(true, true)(rows, nodes, total, i);
        return rows[hit.first];
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedQuantileTableSortFirst, tryRcWeightedQuantileTableByPartition;
    import std.meta : AliasSeq;
    enum a = QuantileAlgo.type3;
    // Ranks 1.5 and 4.5 round to 2 and 4. Both observations round to the same float.
    enum base = 0x1p30;
    const double[6] x = [base + 1, base, base + 0.25, base + 1.25, base + 0.75, base + 0.5];
    const int[6] w = [1, 1, 1, 1, 1, 1];
    const sorted = rcWeightedQuantileTableSortFirst!a(x, w);
    auto candidate = tryRcWeightedQuantileTableByPartition!a(x, w);
    assert(!candidate.isNull);
    auto table = candidate.get;
    static foreach (t; AliasSeq!(sorted, table))
    {
        static assert(is(typeof(t.interquartileRange()) == double));
        static assert(!__traits(compiles, t.interquartileRange!int()));
        assert(t.interquartileRange == 0.5);
        assert(t.interquartileRange!float == 0.5f);
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        rcWeightedInterquartileRange, rcWeightedQuantileTableSortFirst, tryRcWeightedQuantileTableByPartition;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    const ulong[4] x = [ulong.max, ulong.max - 2, ulong.max - 1, ulong.max - 3];
    const int[4][2] cases = [[1, 1, 1, 1], [1, 2, 1, 2]];
    foreach (ref w; cases)
    {
        const nearest = rcWeightedQuantileTableSortFirst!(A.type3)(x, w);
        auto ranks = tryRcWeightedQuantileTableByPartition!(A.type3)(x, w);
        assert(!ranks.isNull);
        static assert(is(typeof(nearest.median()) == ulong));
        static assert(is(typeof(ranks.get.interquartileRange()) == ulong));
        assert(nearest.median == ranks.get.median);
        assert(nearest.interquartileRange == rcWeightedInterquartileRange!(A.type3)(x, w));
        assert(ranks.get.interquartileRange!double == nearest.interquartileRange);
        static foreach (method; [M.akinshin, M.fractionalRank])
        {{
            const sorted = rcWeightedQuantileTableSortFirst!(A.type7, method)(x, w);
            auto candidate = tryRcWeightedQuantileTableByPartition!(A.type7, method)(x, w);
            assert(!candidate.isNull);
            auto table = candidate.get;
            assert(table.median == sorted.median);
            assert(table.interquartileRange > 0);
            assert(table.interquartileRange == sorted.interquartileRange);
            assert(sorted.interquartileRange == rcWeightedInterquartileRange!(A.type7, method)(x, w));
            assert(table.interquartileRange!(real, A.type8) == sorted.interquartileRange!(real, A.type8));
            static assert(!__traits(compiles, sorted.interquartileRange!int()));
            static assert(!__traits(compiles, table.interquartileRange!(A.type2)()));
            static if (method == M.fractionalRank)
            {
                assert(table.interquartileRange!(A.type3) == nearest.interquartileRange);
                assert(ranks.get.interquartileRange!(A.type7) == sorted.interquartileRange);
            }
        }}
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    alias M = RelativeQuantileMethod;
    int[257] x, w;
    foreach (i, ref v; x)
    {
        v = cast(int)((113 * i) % 101);
        w[i] = cast(int)(i % 8);
    }
    auto candidate = tryRcWeightedQuantileTableByPartition!(A.type3)(x, w);
    assert(!candidate.isNull && x[1] == 12 && w[1] == 1);
    auto table = candidate.get;
    static assert(is(typeof(table.quantile(0.5)) == int));
    static assert(is(typeof(table.quantile!(A.type7)(0.5)) == double));
    static assert(!__traits(compiles, table.quantile!(A.type2)(0.5)));
    static assert(!__traits(compiles, table.quantile!(int, A.type7)(0.5)));
    static assert(!__traits(compiles, table.quantile!(A.harrellDavis)(0.5)));
    static assert(!__traits(compiles, tryRcWeightedQuantileTableByPartition!(A.type3, M.akinshin)(x, w)));
    const nearest = rcWeightedQuantileTableSortFirst!(A.type3)(x, w);
    const sorted = rcWeightedQuantileTableSortFirst!(A.type7, M.fractionalRank)(x, w);
    assert(table.length == sorted.length);
    candidate.nullify();
    x[] = w[] = 0;
    foreach (i; 0 .. 257)
    {
        const p = ((i * 113) % 257) / 256.0;
        assert(table.quantile(p) == nearest.quantile(p));
        static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
            assert(table.quantile!(real, a)(p) is sorted.quantile!(real, a)(p));
    }
    assert(table.state.nodes[0].used == table.state.nodes.length);

    const int[4] values = [10, 20, 30, 40], weights = [1, 1, 1, 5];
    auto ties = tryRcWeightedQuantileTableByPartition!(A.type3, M.fractionalRank)(values, weights);
    foreach (i, p; [0.1875, 0.3125, 0.6875])
    {
        assert(ties.get.quantile(nextDown(p)) == values[i]);
        assert(ties.get.quantile(p) == values[i + !(i & 1)]);
        assert(ties.get.quantile(nextUp(p)) == values[i + 1]);
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    alias A = QuantileAlgo;
    // The represented 0.3 lies on one side of 3/10, but multiplying by
    // the total in real can round onto the tie. Exercise both rank parities.
    const int[4] values = [10, 20, 30, 40];
    const int[4][2] cases = [[1, 1, 3, 0], [1, 1, 2, 6]];
    foreach (ref weights; cases)
    {
        auto table = tryRcWeightedQuantileTableByPartition!(A.type3)(values, weights);
        const sorted = rcWeightedQuantileTableSortFirst!(A.type3)(values, weights);
        assert(!table.isNull && table.get.quantile(0.3L) == sorted.quantile(0.3L));
    }
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : tryRcWeightedQuantileTableByPartition;
    // Equal positive weights use ordinary ranks, even with a skipped row.
    const int[5] values = [30, 10, 99, 0, 20], weights = [2, 2, 0, 2, 2];
    auto table = tryRcWeightedQuantileTableByPartition!(QuantileAlgo.type3)(values, weights);
    assert(!table.isNull && table.get.length == 4);
    assert(table.get.quantile(0.375) == 10);
    assert(table.get.quantile!(QuantileAlgo.type7)(0.25) == 7.5);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted : tryRcWeightedQuantileTableByPartition;
    // Targets in the first and second (10, 2) rows interpolate toward
    // different neighbors, one eighth of the way to 0 and 20 respectively.
    const int[4] values = [0, 10, 10, 20], weights = [1, 2, 2, 1];
    auto table = tryRcWeightedQuantileTableByPartition!(QuantileAlgo.type7, RelativeQuantileMethod.fractionalRank)(
        values, weights);
    assert(!table.isNull && table.get.quantile(0.1875) == 8.75);
    assert(table.get.quantile(0.8125) == 11.25);
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.weighted :
        tryRcWeightedQuantileTableByPartition, rcWeightedQuantileTableSortFirst;
    import std.math : ldexp, nextDown, nextUp;
    alias A = QuantileAlgo;
    enum method = RelativeQuantileMethod.fractionalRank;
    const double[8] x = [57, -60, -68, -5, -43, 32, -67, 84];
    // Exact partition sums still require the guarded interpolation path.
    enum digits = real.mant_dig < 64 ? real.mant_dig : 64;
    const real[8] w = [ldexp(1.0L, 5 - digits), 4, 1, 2, 3, 4, 2, 4];
    auto table = tryRcWeightedQuantileTableByPartition!(A.type8, method)(x, w);
    assert(!table.isNull);
    const sorted = rcWeightedQuantileTableSortFirst!(A.type8, method)(x, w);
    foreach (p; [nextUp(0.), 0.125, nextDown(0.5), 0.5, nextUp(0.5), 0.875, nextDown(1.)])
        static foreach (a; [A.type4, A.type5, A.type6, A.type7, A.type8, A.type9])
            assert(table.get.quantile!(real, a)(p) is sorted.quantile!(real, a)(p));
}

// The evaluator supplies the same mass comparisons used by sorted queries.
private alias TrimBoundary(Mass) = bool delegate(Mass) @safe pure nothrow @nogc;

private struct TrimmedPartitionRows(Rows, Nodes)
{
    Rows rows;
    Nodes nodes;
    alias Mass = typeof(rows[0].cumulative);
    alias Boundary = TrimBoundary!Mass;
    Mass total;
    alias Entry = typeof(rows[0]);
    alias Element = typeof(Entry.init.value);
    Element minimum, maximum;
    size_t first, end, cursor;
    Mass before, prefix;

    size_t length() const { return rows.length; }
    size_t opDollar() const { return length; }

    void prepareScan(scope Boundary lower, scope Boundary upper,
        out size_t start, out size_t stop)
    {
        import mir.ndslice.sorting : sort;
        import mir.primitives : DeepElementType;
        // Each pivot group contains identical (value, mass) pairs. Locate
        // the boundary within the group without scanning all of its rows.
        size_t locate(WeightedPartition!Mass hit, scope Boundary boundary)
        {
            const weight = rows[hit.first].cumulative;
            size_t lo, hi = hit.end - hit.first - 1;
            while (lo < hi)
            {
                const mid = lo + (hi - lo) / 2;
                if (boundary(hit.before + (mid + 1) * weight)) lo = mid + 1;
                else hi = mid;
            }
            return hit.first + lo;
        }
        const left = findWeightedPartition!(false, true)(rows, nodes, total, lower);
        const right = left.end < length && upper(left.through) ?
            findWeightedPartition!(false, true)(rows, nodes, total, upper, left.end, left.through) : left;
        first = cursor = start = locate(left, lower);
        before = prefix = left.before + (first - left.first) * rows[left.first].cumulative;
        end = stop = locate(right, upper) + 1;
        // The pivot order also orders ties by mass, so sorting this interval
        // preserves all cached pivots. Leave the row masses intact for reuse.
        if (end - first > 1)
            sort!(weightedEntryLess!(DeepElementType!Rows))(rows[first .. end]);
    }

    Entry opIndex(size_t i)
    {
        // Before selection the kernel reads the extrema and total. During
        // integration it also needs the prefix just before the first row.
        if (i == length - 1) return Entry(maximum, total);
        if (i < first || i >= end)
        {
            assert(!i || i + 1 == first);
            return Entry(minimum, before);
        }
        // Rewind between the scale and coefficient passes using exact masses.
        while (cursor < i) prefix += rows[cursor++].cumulative;
        while (cursor > i) prefix -= rows[--cursor].cumulative;
        return Entry(rows[i].value, prefix + rows[i].cumulative);
    }
}

/++ Owning table for repeated queries over occurrence counts.
The default table supports types 1 through 9. Choosing a trimmed Harrell-Davis
estimator at construction supports both direct and corrected midpoint queries.
The cache grows with the number of positive-count rows up to 255 pivots.
The cache and rows are mutable and shared. Serialize queries through all copies.
+/
struct PartitionedFrequencyQuantileTable(Iterator, StateIterator, bool customAllocated = false,
    QuantileAlgo defaultAlgorithm = QuantileAlgo.type7)
    if (defaultAlgorithm == QuantileAlgo.type7 || isTrimmedHarrellDavis!defaultAlgorithm)
{
    private alias State = PartitionedWeightedQuantileTableImpl!(Iterator, StateIterator, customAllocated,
        WeightInterpretation.frequency, defaultAlgorithm);
    private State state;

    /// Returns: The number of positive-weight rows, including ties.
    @property size_t length() const @safe pure nothrow @nogc { return state.length; }

    /++ Params:
        F = optional result type; types 1 and 3 preserve the observation type, and interpolating types promote integral observations to double
        algorithm = type1 through type9 for the default table, or either trimmed Harrell-Davis estimator for a trimmed table (defaults to the construction choice)
        probability = floating-point probability in [0, 1]
    Returns:
        The quantile at the requested probability. Endpoints select the positive-weight extrema.
    +/
    auto quantile(F, QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if (__traits(compiles, state.quantile!(F, algorithm)(probability)))
    {
        return state.quantile!(F, algorithm)(probability);
    }

    /// ditto
    auto quantile(QuantileAlgo algorithm = defaultAlgorithm, P)(P probability)
        if (__traits(compiles, state.quantile!algorithm(probability)))
    {
        return state.quantile!algorithm(probability);
    }

    /++ Params:
        F = floating-point result type, inferred from observations when omitted
    Returns:
        The expanded-sample quantile at 0.5 using the construction estimator.
    +/
    auto median(F = quantileType!(typeof(state.entries[0].value), QuantileAlgo.type7))()
        if (isFloatingPoint!F)
    {
        return state.median!F();
    }

    /++ Params:
        F = optional result type; types 1 and 3 preserve the observation type by default
        algorithm = type1 through type9 for the default table, or either trimmed Harrell-Davis estimator for a trimmed table (defaults to the construction choice)
    Returns:
        The third quartile minus the first quartile.
    +/
    auto interquartileRange(F, QuantileAlgo algorithm = defaultAlgorithm)()
        if (__traits(compiles, state.interquartileRange!(F, algorithm)()))
    {
        return state.interquartileRange!(F, algorithm)();
    }

    /// ditto
    auto interquartileRange(QuantileAlgo algorithm = defaultAlgorithm)()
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

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency :
        rcFrequencyQuantileTableByPartition, rcFrequencyQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    enum direct = A.trimmedHarrellDavis;
    enum midpoint = A.trimmedHarrellDavisMidpoint;

    // Exhaust the cache, then keep moving both boundaries across uncached
    // ranges. A second lookup must not disturb the first pivot.
    double[257] values;
    uint[257] counts;
    foreach (i, ref value; values)
    {
        value = (113 * i) % values.length;
        counts[i] = cast(uint)(1 + i % 17);
    }
    const original = values;
    const weights = counts;
    auto table = rcFrequencyQuantileTableByPartition!midpoint(values, counts);
    assert(values == original && counts == weights);
    const sorted = rcFrequencyQuantileTableSortFirst(values, counts);
    auto copy = table;
    values[] = -1;
    counts[] = 0;
    static assert(!__traits(compiles, table.quantile!(A.type7)(0.5)));
    static assert(!__traits(compiles, table.interquartileRange!(A.harrellDavis)()));
    static assert(!__traits(compiles, rcFrequencyQuantileTableByPartition!(A.harrellDavis)(values, counts)));
    foreach (i; 0 .. 129)
    {
        const p = ((i * 83) % 129) / 128.0;
        assert(table.quantile!real(p) is sorted.quantile!(real, midpoint)(p));
        assert(copy.quantile!(real, direct)(p) is sorted.quantile!(real, direct)(p));
    }
    assert(copy.state.nodes[0].used == copy.state.nodes.length);
    assert(table.median is sorted.quantile!midpoint(0.5));
    assert(copy.interquartileRange is sorted.interquartileRange!midpoint());
    assert(table.interquartileRange!(real, direct)() is sorted.interquartileRange!(real, direct)());

    // Count order breaks ties between signed zeros. Identical rows can span
    // either trimming boundary, and zero counts must ignore their values.
    const double[9] tied = [0.0, -0.0, 5, 5, 5, double.nan, 5, 7, 5];
    const uint[9] repetitions = [2, 1, 3, 3, 3, 0, 3, 1, 3];
    auto ties = rcFrequencyQuantileTableByPartition!direct(tied, repetitions);
    const ordered = rcFrequencyQuantileTableSortFirst(tied, repetitions);
    assert(ties.length == 8 && ties.quantile(0.0) is -0.0);
    foreach (p; [0.01L, 0.15L, nextDown(0.5L), 0.5L, nextUp(0.5L), 0.99L])
        assert(ties.quantile!real(p) is ordered.quantile!(real, direct)(p));
}

version (mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency :
        rcFrequencyQuantileTableByPartition, rcFrequencyQuantileTableSortFirst;
    import std.math : nextDown, nextUp;
    alias A = QuantileAlgo;
    enum n = weightedQuantileMaxFrequency;
    // Preserve the low bits of both the expanded ranks and the IQR origins.
    const ulong[5] values = [ulong.max - 3, ulong.max - 1, ulong.max - 4, ulong.max, ulong.max - 2];
    const ulong[5] counts = [1, 1, n / 4, n / 4, n - 2 * (n / 4) - 2];
    auto table = rcFrequencyQuantileTableByPartition!(A.trimmedHarrellDavis)(values, counts);
    const sorted = rcFrequencyQuantileTableSortFirst(values, counts);
    static foreach (a; [A.trimmedHarrellDavis, A.trimmedHarrellDavisMidpoint])
    {
        foreach (p; [nextDown(0.25L), 0.25L, nextUp(0.25L), 0.75L])
            assert(table.quantile!(real, a)(p) is sorted.quantile!(real, a)(p));
        assert(table.interquartileRange!(real, a)() is sorted.interquartileRange!(real, a)());
    }
}

version (mir_stat_test)
@system unittest
{
    import mir.stat.descriptive.univariate.quantiles.frequency : makeFrequencyQuantileTableByPartition;
    import std.exception : assertThrown;
    enum a = QuantileAlgo.trimmedHarrellDavis;
    QuantileTestAllocator!() allocator;
    auto table = makeFrequencyQuantileTableByPartition!a(allocator, [9, 1], [2, 3]);
    auto copy = table;
    assert(copy.quantile(1.0) == 9 && table.median == copy.quantile(0.5));
    copy.dispose(allocator);
    assert(!copy.length && allocator.allocations == 2 && allocator.releases == 2);
    auto single = makeFrequencyQuantileTableByPartition!a(allocator, [-0.0, 9.0], [2, 0]);
    assert(single.median is -0.0 && single.interquartileRange == 0 && !single.state.nodes.length);
    single.dispose(allocator);
    assert(allocator.allocations == 3 && allocator.releases == 3);
    QuantileTestAllocator!true failing;
    failing.failAt = 2;
    assertThrown!Exception(makeFrequencyQuantileTableByPartition!a(failing, [1, 2], [1, 2]));
    assert(failing.releases == 1);
}


private struct PartitionedWeightedQuantileTableImpl(Iterator, StateIterator, bool customAllocated,
    WeightInterpretation interpretation = WeightInterpretation.frequency,
    QuantileAlgo defaultAlgorithm = weightedTableDefault!interpretation)
{
    private Slice!Iterator entries;
    private Slice!StateIterator nodes;
    private typeof(entries[0].cumulative) total;
    static if (isTrimmedHarrellDavis!defaultAlgorithm)
    {
        private Element minimum, maximum;
        static if (interpretation == WeightInterpretation.relative)
            private real effectiveSize, squaredMass;

        private auto trimmedRows()
        {
            auto rows = entries.lightScope;
            auto cache = nodes.lightScope;
            return TrimmedPartitionRows!(typeof(rows), typeof(cache))(rows, cache, total, minimum, maximum);
        }
    }
    private import std.traits: isNumeric;
    private enum supports(QuantileAlgo algorithm) =
        isTrimmedHarrellDavis!defaultAlgorithm ? isTrimmedHarrellDavis!algorithm :
        interpretation == WeightInterpretation.relative ? isWeightedInverseCDF!algorithm : isHyndmanFanQuantile!algorithm;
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
        static if (isTrimmedHarrellDavis!algorithm)
        {
            static if (interpretation == WeightInterpretation.relative)
                return weightedQuantileAt!(F, interpretation, algorithm)(trimmedRows(), probability, effectiveSize, squaredMass);
            else
                return weightedQuantileAt!(F, interpretation, algorithm)(trimmedRows(), probability, total);
        }
        else
        {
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
        The construction estimator at 0.5, or type 2 for the default relative-weight table.
    +/
    auto median(F = quantileType!(Element, QuantileAlgo.type7))()
        if (isFloatingPoint!F)
    {
        static if (defaultAlgorithm == A.type1)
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
        static if (isTrimmedHarrellDavis!algorithm)
        {
            assert(length, "interquartileRange: table is empty");
            static if (interpretation == WeightInterpretation.relative)
                return harrellDavisSpread!(F, algorithm, false)(trimmedRows(), 0.25, 0.75, effectiveSize, squaredMass);
            else
                return harrellDavisSpread!(F, algorithm, true)(trimmedRows(), 0.25, 0.75);
        }
        else static if (interpretation == WeightInterpretation.frequency)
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
            return selectedSpread!F(lower, upper);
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

// In grid units every mass is below 2^^bits. This bound makes each
// square and every partial sum of squares exact in any partition order.
private bool exactPartitionSquares(size_t count, int bits) @safe pure nothrow @nogc
{
    enum digits = real.mant_dig < 64 ? real.mant_dig : 64;
    return 2 * bits <= digits && count <= (1UL << (digits - 2 * bits));
}

// On the common grid write the largest weight as odd * 2^k. Dividing by
// the maximum is exact when every weight contains that odd factor. Bound
// the sum of squares in grid units, including before division by odd, so
// both normalizations have exact partial sums in any partition order.
private bool exactAkinshinMasses(Weights)(scope Weights weights, size_t count,
    real maximum, int gridExponent, int exponent)
{
    import core.bitop : bsf;
    import std.math : ldexp;
    if (count == 1) return true;
    if (!exactPartitionSquares(count, exponent - gridExponent))
    {
        // Equal weights use ordinary ranks even for a wide significand.
        foreach (i; 0 .. weights.length)
            if (weights[i] && weights[i] != maximum) return false;
        return true;
    }
    const units = cast(ulong) ldexp(maximum, -gridExponent);
    const odd = units >> bsf(units);
    if (odd == 1) return true;
    foreach (i; 0 .. weights.length)
        if (cast(ulong) ldexp(cast(real) weights[i], -gridExponent) % odd) return false;
    return true;
}

// Only grid points can be suffixes. If a limiting window is close to one,
// locate the adjacent sorted suffixes using the table's own partitions.
// This decides which evaluator to use, never whether construction succeeds.
private bool needsExpandedPrefixes(View)(ref View view, real squares, real step)
{
    import std.math : fabs, sqrt;
    const width = squares / view.total;
    const tolerance = sqrt(real.epsilon) * view.total;
    foreach (target; [width, view.total - width])
    {
        const lower = cast(ulong)(target / step) * step;
        if (target - lower > tolerance && lower + step - target > tolerance) continue;
        const j = view.bound(WindowBoundary(target, 1, 0, true, true));
        const i = view.length - 1 - j;
        if ((i && fabs(view[i].upper - target) <= tolerance) ||
            (i + 1 < view.length && fabs(view[i + 1].upper - target) <= tolerance))
            return true;
    }
    return false;
}

package auto allocatePartitionTable(QuantileAllocation allocation,
    WeightInterpretation interpretation = WeightInterpretation.frequency,
    QuantileAlgo algorithm = weightedTableDefault!interpretation,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic, Context, Data, Weights)(
    ref Context context, scope auto ref Data data, scope auto ref Weights weights)
{
    import core.lifetime: move;
    import mir.ndslice.slice: IteratorOf;
    import std.traits: Unqual, isNumeric;
    enum relative = interpretation == WeightInterpretation.relative;
    enum trimmed = isTrimmedHarrellDavis!algorithm;
    enum akinshin = relative && isWeightedUniformQuantile!algorithm &&
        method != RelativeQuantileMethod.fractionalRank;
    enum fractional = relative && (algorithm == QuantileAlgo.type3 ||
        (isWeightedUniformQuantile!algorithm && method == RelativeQuantileMethod.fractionalRank));
    static if (relative && !isWeightedInverseCDF!algorithm)
        scope auto values = weightedObservationSlice(data);
    else
        scope auto values = quantileSlice(data);
    scope auto weightsView = quantileSlice(weights);
    static assert(typeof(values).N == 1 && typeof(weightsView).N == 1);
    alias Element = Unqual!(typeof(values).DeepElement);
    static assert(isNumeric!Element && isNumeric!(typeof(weightsView).DeepElement));
    const input = validateWeightedQuantileInput!(interpretation, algorithm, false, relative)(values.lightScope, weightsView.lightScope);
    // Partitions store one mass per row even for fractional ranks.
    alias Entry = WeightedQuantileEntry!(Element, interpretation, weightedTableDefault!interpretation);
    alias Mass = typeof(Entry.init.cumulative);
    alias Rows = typeof(allocateQuantiles!(Entry, allocation)(context, input.count));
    alias Nodes = typeof(allocateQuantiles!(WeightedPartition!Mass, allocation)(context, 1));
    static if (akinshin)
    {
        alias Table = PartitionedAkinshinQuantileTable!(IteratorOf!Rows, IteratorOf!Nodes, algorithm,
            allocation == QuantileAllocation.custom);
        Element smallest, largest;
        real squares = 0;
    }
    else static if (fractional)
    {
        alias Table = PartitionedFractionalRankQuantileTable!(IteratorOf!Rows, IteratorOf!Nodes, algorithm,
            allocation == QuantileAllocation.custom);
        real minimum = input.maximum;
    }
    else
    {
        static if (relative)
            alias Table = PartitionedWeightedQuantileTable!(IteratorOf!Rows, IteratorOf!Nodes,
                allocation == QuantileAllocation.custom, algorithm);
        else
            alias Table = PartitionedFrequencyQuantileTable!(IteratorOf!Rows, IteratorOf!Nodes,
                allocation == QuantileAllocation.custom, algorithm);
        static if (trimmed)
        {
            Entry smallest, largest;
            static if (relative) real squares = 0;
        }
    }
    static if (relative)
    {
        import std.typecons: Nullable;
        import std.math: frexp, ldexp;
        if (!input.count) return Nullable!Table.init;
        int exponent;
        const scale = 2 * frexp(input.maximum, exponent);
        static if (trimmed)
            if (input.count > 1 && !exactPartitionSquares(input.count, exponent - input.gridExponent))
                return Nullable!Table.init;
        static if (akinshin)
            if (!exactAkinshinMasses(weightsView.lightScope, input.count, input.maximum, input.gridExponent, exponent))
                return Nullable!Table.init;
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
        static if (akinshin)
            const mass = cast(real) weight / input.maximum;
        else static if (relative)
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
        static if (fractional)
            if (weight < minimum) minimum = weight;
        static if (akinshin)
        {
            if (!j || value < smallest) smallest = value;
            if (!j || value > largest) largest = value;
            squares += mass * mass;
        }
        static if (trimmed)
        {
            static if (relative) squares += mass * mass;
            const entry = Entry(value, mass);
            if (!j || weightedEntryLess(entry, smallest)) smallest = entry;
            if (!j || weightedEntryLess(largest, entry)) largest = entry;
        }
        rows[j++] = Entry(value, mass);
        total += mass;
    }
    version (assert) static if (!relative && isFloatingPoint!Element)
        assert(!positiveZero || !negativeZero || unambiguousFrequencyZeros(rows.lightScope),
            "ByPartition requires zero observations with the same count to have the same sign");
    Nodes nodes;
    const capacity = weightedPartitionCapacity(input.count);
    if (capacity)
        nodes = allocateQuantiles!(WeightedPartition!Mass, allocation)(context, capacity);
    auto table = Table(Table.State(rows.move, nodes.move, total));
    static if (trimmed)
    {
        table.state.minimum = smallest.value;
        table.state.maximum = largest.value;
        static if (relative)
        {
            import std.algorithm : min, max;
            table.state.squaredMass = squares;
            table.state.effectiveSize = min(cast(real) input.count, max(1.0L, total * total / squares));
        }
    }
    else static if (akinshin)
    {
        table.minimum = smallest;
        table.maximum = largest;
        table.equalMass = total == input.count;
        if (!table.equalMass)
        {
            table.effectiveSize = total * total / squares;
            auto entries = table.state.entries.lightScope;
            auto cache = table.state.nodes.lightScope;
            auto view = AkinshinPartitionRows!(typeof(entries), typeof(cache))(
                entries, cache, total, smallest, largest, 0);
            const step = ldexp(1.0L, input.gridExponent + 1 - exponent);
            if (needsExpandedPrefixes(view, squares, step))
            {
                table.expansionScale = scale;
                table.squares = squares * scale * scale;
            }
        }
    }
    else static if (fractional)
    {
        table.equalMass = minimum == input.maximum;
        table.rawMasses = needsRawFractionalMasses(minimum, input.maximum, input.count);
    }
    static if (relative) return Nullable!Table(table.move);
    else return table;
}

package auto allocatedWeightedQuantileTable(QuantileAllocation allocation, WeightInterpretation interpretation,
    QuantileAlgo defaultAlgorithm = weightedTableDefault!interpretation,
    RelativeQuantileMethod method = RelativeQuantileMethod.automatic,
    Context, Data, Weights)(
    ref Context context, scope auto ref Data data, scope auto ref Weights weights)
{
    import std.traits: Unqual, isNumeric;
    import mir.ndslice.slice: IteratorOf;
    import core.lifetime: move;
    enum continuous = interpretation == WeightInterpretation.relative && isWeightedUniformQuantile!defaultAlgorithm;
    enum nearestEven = interpretation == WeightInterpretation.relative && defaultAlgorithm == QuantileAlgo.type3;
    enum harrellDavis = interpretation == WeightInterpretation.relative && isHarrellDavis!defaultAlgorithm;
    static if (continuous || nearestEven || harrellDavis)
        scope auto values = weightedObservationSlice(data);
    else
        scope auto values = quantileSlice(data);
    scope auto masses = quantileSlice(weights);
    static assert(typeof(values).N == 1 && typeof(masses).N == 1,
        "Weighted quantiles require one-dimensional observations and weights");
    alias Element = Unqual!(typeof(values).DeepElement);
    alias Weight = Unqual!(typeof(masses).DeepElement);
    static assert(isNumeric!Element && isNumeric!Weight,
        "Weighted quantiles require numeric observations and weights");
    enum algorithm = continuous ? QuantileAlgo.type7 : defaultAlgorithm;
    // Type 3 retains integer masses wider than the significand of real.
    alias Entry = WeightedQuantileEntry!(Element, interpretation, algorithm, Weight);
    const input = validateWeightedQuantileInput!(interpretation, algorithm)(values.lightScope, masses.lightScope);
    auto storage = allocateQuantiles!(Entry, allocation)(context, input.count);
    static if (allocation == QuantileAllocation.custom)
        scope(failure) releaseQuantiles(context, storage);
    auto prepared = prepareWeightedQuantileWorkspace!(interpretation, algorithm, method)(
        storage.lightScope, values.lightScope, masses.lightScope, input.maximum);
    alias Iterator = IteratorOf!(typeof(storage));
    static if (nearestEven)
        return NearestEvenWeightedQuantileTable!(Iterator, allocation == QuantileAllocation.custom)(
            storage.move, prepared);
    else static if (harrellDavis)
        return HarrellDavisWeightedQuantileTable!(Iterator, defaultAlgorithm, allocation == QuantileAllocation.custom)(
            storage.move, prepared);
    else static if (continuous)
    {
        enum resolved = method == RelativeQuantileMethod.automatic ? RelativeQuantileMethod.akinshin : method;
        return ContinuousWeightedQuantileTable!(Iterator, defaultAlgorithm, resolved,
            allocation == QuantileAllocation.custom)(storage.move, prepared);
    }
    else
    {
        static if (interpretation == WeightInterpretation.frequency)
            alias Table = FrequencyQuantileTable!(Iterator, allocation == QuantileAllocation.custom);
        else
            alias Table = WeightedQuantileTable!(Iterator, allocation == QuantileAllocation.custom);
        return Table(Table.State(storage.move));
    }
}
