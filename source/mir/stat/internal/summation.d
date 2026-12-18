/++
Internal reductions and summator merging for statistical accumulators.

`pairwiseSum` reduces a fresh sequence of stable indexed values, including
lazy views, in the addition order of individual pairwise summator insertions.
Do not use its result to append a batch to an existing summator. Pending
partial sums change which elements pair across the batch boundary.

`mergeSummator` combines accumulated summation state. Matching summator types
are merged directly when supported, preserving partial sums and compensation
terms. Otherwise, the source sum is converted to the destination element type
before being added. Callers manage observation counts and any additional
statistical corrections.

These helpers have `package(mir.stat)` visibility. See
$(MREF mir,stat,descriptive,univariate) for the public statistical functions.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.internal.summation;

import mir.math.sum : Summator, Summation;

private enum blockLevels = 5;
private enum pairwiseBlockSize = 1 << blockLevels;

// A complete subtree of the scalar pairwise reduction. Read adjacent
// elements together, preserving the operand order at every level.
private T pairwiseBlock(T, size_t width, R)(scope ref R values, size_t start)
{
    static if (width == 1)
        return cast(T) values[start];
    else
        return pairwiseBlock!(T, width / 2)(values, start) +
            pairwiseBlock!(T, width / 2)(values, start + width / 2);
}

// Reduce a fresh sequence of stable indexed values. Summator.put(range)
// can use a different tree for arrays, so use only scalar insertions.
package(mir.stat) T pairwiseSum(T, R)(scope R values)
    if (is(T == float) || is(T == double) || is(T == real))
{
    // Keep the short scalar loop small enough to inline into the caller.
    if (values.length >= pairwiseBlockSize)
        return pairwiseBlocks!T(values);

    Summator!(T, Summation.pairwise) sums;
    foreach (i; 0 .. values.length)
        sums.put(cast(T) values[i]);
    return sums.sum;
}

private T pairwiseBlocks(T, R)(scope ref R values)
{
    enum width = pairwiseBlockSize;
    Summator!(T, Summation.pairwise) sums;
    const n = values.length;
    size_t i;
    for (; n - i >= width; i += width)
        sums.put(pairwiseBlock!(T, width)(values, i));

    // Fold the incomplete block from the smallest (rightmost) subtree
    // to the largest, just as Summator.sum visits its pending partials.
    // Inserting that result last continues the same fold over whole blocks.
    if (i < n)
    {
        T tail = 0;
        size_t end = n;
        static foreach (level; 0 .. blockLevels)
        {{
            enum step = 1 << level;
            if (end & step)
            {
                end -= step;
                tail += pairwiseBlock!(T, step)(values, end);
            }
        }}
        sums.put(tail);
    }
    return sums.sum;
}

version(mir_stat_test) version = mir_stat_test_pairwise_sum;
version(mir_stat_test_moment_matrices) version = mir_stat_test_pairwise_sum;
version(mir_stat_test_pairwise_sum)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;

    // Check every tail length after both odd and even numbers of blocks.
    // Cancellation makes a change in the addition order observable.
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[257] values;
        const T large = 4 / T.epsilon;
        const T[7] pattern = [large, 1, -large, 2, -3, 5, -1];
        Summator!(T, Summation.pairwise) reference;
        assert(pairwiseSum!T(values[0 .. 0]) is reference.sum);
        foreach (i, ref value; values)
        {
            value = pattern[i % pattern.length];
            reference.put(value);
            assert(pairwiseSum!T(values[0 .. i + 1]) is reference.sum);
        }
    }}
}

/*
Preserve partial sums and corrections when matching summator types support a
direct merge. Otherwise retain scalar conversion to the destination element
type. In particular, decimal summators currently lack a direct merge, and
cross-type merges retain the existing conversion path and its constraints.
Pairwise sums use scalar merging because direct merges in supported dependency
releases can corrupt the counter and exceed the partial-sum buffer.

Capability detection is compile-time only. Counts and any statistical merge
corrections remain the caller's responsibility. Source and target must be
distinct summator objects; callers supporting self merges must first copy the
source, as MeanAccumulator's by-value merge parameter does. The source is not
modified.
*/
package(mir.stat) void mergeSummator(T, U, Summation mode)(
    ref Summator!(T, mode) target, ref const Summator!(U, mode) source)
{
    static if (mode != Summation.pairwise && is(T == U) &&
        __traits(compiles, target += source))
        target += source;
    else
        target.put(cast(T) source);
}

// Both paths accept a const source without changing its accumulated state.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    Summator!(double, Summation.kbn) source;
    source.put(0x1p54);
    source.put(1.0);
    const saved = source;
    Summator!(double, Summation.kbn) target;
    mergeSummator(target, saved);
    target.put(-0x1p54);
    assert(target.sum == 1);
    // The source's saved correction remains intact.
    source.put(-0x1p54);
    assert(source.sum == 1);

    Summator!(double, Summation.decimal) decimalSource;
    decimalSource.put(2.0);
    const savedDecimal = decimalSource;
    Summator!(double, Summation.decimal) decimalTarget;
    decimalTarget.put(1.0);
    mergeSummator(decimalTarget, savedDecimal);
    assert(decimalTarget.sum == 3);
    assert(savedDecimal.sum == 2);
}

// Keep repeated pairwise merges within the dependency's valid scalar path.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    Summator!(double, Summation.pairwise) source, result;
    source.put(1.0);
    source.put(1.0);
    foreach (i; 0 .. 100) {
        mergeSummator(result, source);
        assert(result.sum == 2.0 * (i + 1));
    }
    assert(source.sum == 2);
    Summator!(double, Summation.pairwise) empty;
    mergeSummator(result, empty);
    assert(result.sum == 200);
    result.put(1.0);
    assert(result.sum == 201);
}
