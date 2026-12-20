/++
Accumulators for transformed values and products.

Use $(LREF ProductSummator) for a sum of paired products and
$(REF MapSummator, mir, stat, descriptive, univariate, internal, summation)
to apply a function before summing. Both accept successive inputs through
`put` and expose the accumulated result through `sum`.

For a weighted sum in one call, see $(REF weightedSum, mir, stat, descriptive, univariate, sums).

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.summation;

public import mir.math.sum: Summation;
public import mir.stat.descriptive.univariate.internal.summation: MapSummator;
import mir.math.sum: Summator;
import std.traits: isIterable, isStaticArray;

/++
Accumulate the sum of products of corresponding elements of two inputs.
The result is unnormalized. For weighted data, pass observations on the
left and weights on the right. The accumulator does not track total weight.
A zero multiplier does not skip an input. Under IEEE arithmetic, zero times
NaN or infinity contributes NaN. With `Summation.fast`, optimizations may
assume finite operands and results, so NaN propagation is not guaranteed.

Params:
    T = left operand type and accumulator type
    summation = concrete summation algorithm for the products, such as
        `Summation.pairwise` or `Summation.kbn`
    U = right operand type, defaulting to `T`
+/
struct ProductSummator(T, Summation summation, U = T)
{
    import mir.ndslice.slice: isConvertibleToSlice, isSlice, kindOf;
    import std.range.primitives: isInputRange;

    /// Accumulated products and any partial sums or corrections.
    Summator!(T, summation) summator;

    // Convert before multiplying. String lambdas can discard NaN * 0.
    private static auto productOf(A, B)(A a, B b)
    {
        return cast(T) a * cast(U) b;
    }

    /++
    Read the accumulated sum without resetting it.

    Params:
        F = result type, defaulting to `T`
    Returns:
        The current sum converted to `F`, or zero before any insertion.
    +/
    F sum(F = T)() const @property
    {
        return cast(F) summator.sum;
    }

    /++
    Add a product or a batch of products. The operands are converted to
    `T` and `U` before multiplication. An empty batch leaves the sum unchanged.

    Either sequence may be a fixed-length array, dynamic array, Mir slice,
    or input range. When both inputs are arrays or slices, arrays are viewed
    as contiguous slices. A generic range is consumed alongside the other
    input in iteration order.

    Params:
        x = left operand or finite sequence of left operands
        y = right operand or finite sequence of right operands with the same
            length as `x`. Slice operands must have the same shape and kind.
            Multidimensional strided slices must also have matching strides.
    +/
    void put()(T x, U y)
    {
        summator.put(x * y);
    }

    /// ditto
    void put(Slice1, Slice2)(Slice1 x, Slice2 y)
        if (isSlice!Slice1 && isSlice!Slice2)
    {
        static assert(Slice1.N == Slice2.N, "x and y must have the same number of dimensions");
        static assert(kindOf!Slice1 == kindOf!Slice2, "x and y must have the same kind");

        import mir.ndslice.slice: Contiguous;
        import mir.ndslice.topology: zip, map;

        assert(x._lengths == y._lengths, "ProductSummator.put: both slices must have the same lengths");

        static if (kindOf!Slice1 != Contiguous && Slice1.N > 1)
        {
            assert(x.strides == y.strides, "ProductSummator.put: slice strides must match");
            auto combine = x.zip!true(y);
        }
        else
        {
            auto combine = x.zip!false(y);
        }

        summator.put(combine.map!productOf);
    }

    /// ditto
    void put(A, B)(A x, B y)
        if (isConvertibleToSlice!A && isConvertibleToSlice!B &&
            !(isSlice!A && isSlice!B))
    {
        import mir.ndslice.slice: toSlice;
        this.put(x.toSlice, y.toSlice);
    }

    /// ditto
    void put(A, B)(auto ref A x, auto ref B y)
        if ((isStaticArray!A || isStaticArray!B) &&
            (isStaticArray!A || isConvertibleToSlice!A || isInputRange!A) &&
            (isStaticArray!B || isConvertibleToSlice!B || isInputRange!B))
    {
        // Slice fixed arrays before forwarding to avoid copying their elements.
        static if (isStaticArray!A && isStaticArray!B)
            this.put(x[], y[]);
        else static if (isStaticArray!A)
            this.put(x[], y);
        else
            this.put(x, y[]);
    }

    /// ditto
    void put(RangeA, RangeB)(RangeA x, RangeB y)
        if (!(isConvertibleToSlice!RangeA && isConvertibleToSlice!RangeB) &&
            (isConvertibleToSlice!RangeA || isInputRange!RangeA) &&
            (isConvertibleToSlice!RangeB || isInputRange!RangeB))
    {
        import mir.ndslice.slice: toSlice;

        // A const slice needs a mutable cursor over its read-only elements.
        static if (isConvertibleToSlice!RangeA)
            auto left = x.toSlice;
        else
            alias left = x;
        static if (isConvertibleToSlice!RangeB)
            auto right = y.toSlice;
        else
            alias right = y;

        while (!left.empty && !right.empty)
        {
            this.put(left.front, right.front);
            left.popFront;
            right.popFront;
        }
        assert(left.empty && right.empty, "ProductSummator.put: lengths must match");
    }

    /++
    Add an already computed product or a sequence of products.

    Params:
        value = term or finite iterable of terms to add directly
    +/
    void put()(T value)
    {
        summator.put(value);
    }

    /// ditto
    void put(Range)(Range value)
        if (isIterable!Range)
    {
        summator.put(value);
    }

    /++
    Merge another accumulator using the same summation policy. With matching
    result types, KBN, KB2, and precise summation retain saved corrections.
    Pairwise merging adds the other sum as one term. To preserve a single
    pairwise reduction tree, insert the original batches in sequence.

    Params:
        F = result type of the source accumulator
        G = right operand type of the source accumulator
        other = source copied before merging, so self-merging is supported.
            If `F` differs from `T`, the source sum is converted to `T`.
    +/
    void put(F, G)(ProductSummator!(F, summation, G) other)
    {
        import mir.stat.internal.summation: mergeSummator;
        static if (is(T == F))
            mergeSummator(summator, other.summator);
        else
            summator.put(cast(T) other.sum);
    }
}

/// Accumulate a batch of products, a pair of scalars, and a precomputed term.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    ProductSummator!(double, Summation.pairwise, int) products;
    products.put([1.0, 2.0], [3, 4]);
    assert(products.sum == 11);
    products.put(5.0, 6);
    products.put(-1.0);
    assert(products.sum == 40);
}

/// Insert successive batches into one accumulator to retain summation corrections.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    ProductSummator!(double, Summation.kbn) accumulator;
    accumulator.put([0x1p54, 1.0], [1.0, 1.0]);
    accumulator.put([-0x1p54], [1.0]);
    assert(accumulator.sum == 1);
}

/// Insert a sequence of precomputed terms directly.
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.ndslice.slice: sliced;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    x.put([0.0, 1, 2, 3, 4].sliced);
    x.sum.should == 10;
    x.put(5);
    x.sum.should == 15;
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;

    // A batch boundary must not restart the pairwise tree or lose corrections.
    int[7] y = [1, 1, 1, 1, -1, 2, 3];
    static foreach (mode; AliasSeq!(Summation.pairwise, Summation.kbn))
    {{
        // Pairwise gives 18 across batches, but 16 if each batch is reduced
        // separately. For KBN, put a small term between the cancelling terms.
        static if (mode == Summation.pairwise)
            double[7] x = [0x1p54, -0x1p54, 1, 1, 2, 3, 4];
        else
            double[7] x = [0x1p54, 1, -0x1p54, 1, 2, 3, 4];
        ProductSummator!(double, mode, int) products;
        Summator!(double, mode) reference;
        products.put(x[0], y[0]);
        products.put(x[1 .. 4], y[1 .. 4].sliced);
        products.put(x[4 .. $], y[4 .. $]);
        foreach (i; 0 .. x.length)
            reference.put(x[i] * y[i]);
        assert(products.sum == reference.sum);
    }}
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.range: iota;

    ProductSummator!(double, Summation.fast) products;
    products.put(iota(1, 4), iota(4, 7));
    assert(products.sum == 32);
    int[2] x = [50_000, 50_000];
    products.put(x[], x[]);
    assert(products.sum == 5_000_000_032.0);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;

    static foreach (mode; AliasSeq!(Summation.kbn, Summation.kb2))
    {{
        ProductSummator!(double, mode, int) source;
        source.put(0x1p53, 2);
        source.put(1.0, 1);
        ProductSummator!(double, mode) target;
        target.put(source);
        target.put(-0x1p54, 1.0);
        assert(target.sum == 1);
        source.put(source);
        source.put(-0x1p55, 1);
        assert(source.sum == 2);
    }}

    ProductSummator!(double, Summation.pairwise) batch, total;
    batch.put(2.0, 3.0);
    batch.put(1.0, -1.0);
    foreach (i; 0 .. 100)
        total.put(batch);
    assert(total.sum == 500);
    ProductSummator!(float, Summation.pairwise) single;
    single.put(0.5f, 3f);
    total.put(single);
    assert(total.sum == 501.5);
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import std.range: chunks;

    double[3] x = [1, 2, 3];
    double[3] y = [4, 5, 6];
    ProductSummator!(double, Summation.pairwise) state;
    state.put(x[].chunks(2), y[].chunks(2));
    assert(state.sum == 32);

    // Direct updates and paired insertions share the same partial sums.
    state.summator.put(1.0);
    state.put(2.0, 3.0);
    const snapshot = state;
    assert(snapshot.summator.sum == 39);
    state.summator = typeof(state.summator).init;
    assert(state.sum == 0);
}

// dynamic array test
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    x.put([0.0, 1, 2, 3, 4], [1, 2, 3, 4, 5]);
    x.sum.should == 40;
}

// static array test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    immutable double[5] y = [0.0, 1, 2, 3, 4];
    immutable int[5] w = [1, 2, 3, 4, 5];
    x.put(y, w);
    x.sum.should == 40;
}

// Mixing arrays, slices, and ranges must work in both operand orders.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.range: iota;

    const double[3] x = [1, 2, 3];
    int[3] y = [4, 5, 6];
    auto r = iota(4, 7);
    ProductSummator!(double, Summation.pairwise) products;
    products.put(x, y[]);
    products.put(y[].sliced, x);
    products.put(x, r);
    products.put(r, x);
    products.put(x[], r);
    products.put(r, x[]);
    const view = x[].sliced;
    products.put(view, r);
    products.put(r, view);
    assert(products.sum == 8 * 32);
    assert(r.front == 4);
    products.put(x[0 .. 0], iota(0));
    assert(products.sum == 8 * 32);
}

version(mir_stat_test)
@system unittest
{
    import core.exception: AssertError;
    import std.exception: assertThrown;
    import std.range: iota;

    int[2] x = [1, 2];
    ProductSummator!(double, Summation.pairwise) products;
    assertThrown!AssertError(products.put(x, iota(1)));
    assertThrown!AssertError(products.put(iota(3), x[]));
}

// 2-d slice test
version(mir_stat_test)
@safe pure
unittest
{
    import mir.ndslice.fuse: fuse;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = [
        [0.0, 1, 2],
        [3.0, 4, 5]
    ].fuse;
    auto w = [
        [1.0, 2, 3],
        [4.0, 5, 6]
    ].fuse;
    x.put(y, w);
    x.sum.should == 70;
}

// universal slice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.topology: iota, universal;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = iota(6).universal;
    auto w = iota([6], 1).universal;
    x.put(y, w);
    x.sum.should == 70;
}

// canonical slice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.topology: canonical, iota;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = iota(6).canonical;
    auto w = iota([6], 1).canonical;
    x.put(y, w);
    x.sum.should == 70;
}

// 2-d universal slice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.topology: iota, universal;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = iota([2, 3]).universal;
    auto w = iota([2, 3], 1).universal;
    x.put(y, w);
    x.sum.should == 70;
}

// 2-d canonical slice test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.topology: canonical, iota;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = iota([2, 3]).canonical;
    auto w = iota([2, 3], 1).canonical;
    x.put(y, w);
    x.sum.should == 70;
}

// dynamic array test, assume no weights
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    x.put([0.0, 1, 2, 3, 4]);
    x.sum.should == 10;
}

// static array test, assume no weights
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    immutable double[5] y = [0.0, 1, 2, 3, 4];
    x.put(y);
    x.sum.should == 10;
}

// The rounded weighted sum alone would lose the unit correction.
version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    ProductSummator!(double, Summation.kbn) source, target;
    source.put(0x1p53, 2.0);
    source.put(1.0);
    target.put(source);
    target.put(-0x1p54);
    assert(target.sum == 1);
    source.put(-0x1p54);
    assert(source.sum == 1);
}

// Copying the precise summator by value requires @system in mir-algorithm.
version(mir_stat_test)
pure nothrow @nogc unittest
{
    ProductSummator!(double, Summation.precise) source, target;
    source.put(double.max, 1.0);
    source.put(double.max, 1.0);
    source.put(1.0);
    target.put(source);
    target.put(-double.max);
    target.put(-double.max);
    assert(target.sum == 1);
    target.put(target);
    assert(target.sum == 2);
}

// Adding ProductSummators
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.test: should;

    double[] x = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25];
    double[] y = [2.0, 7.5, 5.0, 1.0, 1.5, 0.0];

    ProductSummator!(float, Summation.pairwise) m0;
    m0.put(x);
    ProductSummator!(float, Summation.pairwise) m1;
    m1.put(y);
    m0.put(m1);
    m0.sum.should == 29.25;
}

// repeat test
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.ndslice.slice: slicedField;
    import mir.ndslice.topology: iota, repeat;
    import mir.test: should;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = iota(6);
    auto w = repeat(1.0, 6).slicedField;
    x.put(y, w);
    x.sum.should == 15;
}

// range test without shape
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.test: should;
    import std.range: iota;

    ProductSummator!(double, Summation.pairwise) x;
    auto y = iota(6);
    auto w = iota(1, 7);
    x.put(y, w);
    x.sum.should == 70;
}

// complex test
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.complex;
    import mir.test: should;
    alias C = Complex!double;

    ProductSummator!(C, Summation.pairwise, double) x;
    x.put([C(1, 3), C(2), C(3)]);
    x.sum.should == C(6, 3);
}

// Sum the products of corresponding elements of two stable indexed vectors.
// Only a fresh reduction can start the pairwise blocks at the first element.
package(mir.stat) template sumOfProducts(T, Summation summation, U = T)
{
    import mir.ndslice.slice: isSlice, kindOf;

    T sumOfProducts(X, Y)(X x, Y y)
        if (isSlice!X && isSlice!Y && X.N == 1 && Y.N == 1 && kindOf!X == kindOf!Y)
    {
        import std.traits: isFloatingPoint;

        alias Products = ProductSummator!(T, summation, U);
        static if (summation == Summation.pairwise && isFloatingPoint!T)
        {
            import mir.ndslice.topology: map, zip;
            import mir.stat.internal.summation: pairwiseSum;

            assert(x.length == y.length, "sumOfProducts: lengths must match");
            return pairwiseSum!T(x.zip(y).map!(Products.productOf));
        }
        else
        {
            Products products;
            products.put(x, y);
            return products.sum;
        }
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;

    double[2] data = [1, 2];
    auto x = data[].sliced;
    auto y = x.universal;
    static foreach (mode; [Summation.pairwise, Summation.kbn, Summation.fast])
    {{
        alias sum = sumOfProducts!(double, mode);
        assert(sum(x, x) == 5);
        assert(sum(y, y) == 5);
        static assert(!__traits(compiles, sum(x, y)));
        static assert(!__traits(compiles, sum(y, x)));
    }}
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;

    // A fresh reduction must agree with scalar insertions at each length,
    // including partial blocks. KBN keeps terms lost by pairwise addition.
    double[67] x;
    int[67] y;
    immutable double[4] terms = [0x1p54, 1, -0x1p54, 1];
    foreach (i; 0 .. x.length)
    {
        x[i] = terms[i % terms.length];
        y[i] = i % 2 ? -1 : 1;
    }
    static foreach (mode; [Summation.pairwise, Summation.kbn])
    {{
        alias sum = sumOfProducts!(double, mode, int);
        ProductSummator!(double, mode, int) reference;
        foreach (n; 0 .. x.length + 1)
        {
            assert(sum(x[0 .. n].sliced, y[0 .. n].sliced) is reference.sum);
            if (n < x.length)
                reference.put(x[n], y[n]);
        }
    }}
}
