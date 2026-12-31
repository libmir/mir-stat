/++
Seeded rectangular QR comparisons with independent input and working layouts.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.benchmark.qr;

import mir.stat.benchmark.cases: Result, Transform;

package(mir.stat) Result[] measureQr(size_t iterations, size_t p, size_t n, ulong seed,
    string[] selected, size_t rounds, size_t warmup, bool transpose)
{
    import mir.math.internal.benchmark: benchmarkPrepared, BenchmarkSchedule;
    import mir.ndslice.allocation: uninitSlice;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import mir.random.engine.mersenne_twister: Mt19937_64;
    import mir.random.variable: NormalVariable;
    import mir.stat.benchmark.linear_algebra: algebraAlgorithms;
    import mir.stat.internal.linearAlgebra.qr;
    import std.algorithm: canFind, count, min, max;
    import std.conv: to;
    import std.exception: enforce;
    import std.math: abs, isFinite;
    import std.meta: AliasSeq;

    enforce(n > 0 && n <= size_t.max / double.sizeof / p, "Invalid QR observation count");
    auto labels = algebraAlgorithms("qr");
    bool[6] enabled;
    foreach (i, label; labels) enabled[i] = !selected.length || selected.canFind(label);
    const active = enabled[].count(true);
    auto x = transpose ? uninitSlice!double(n, p).universal.transposed
                       : uninitSlice!double(p, n).universal;
    auto design = x.transposed;
    auto rng = Mt19937_64(seed);
    auto normal = NormalVariable!double(0, 1);
    // Only one prepared factor is needed. Restore it after the untimed
    // reconstruction check so rotating the algorithms never reuses a factor.
    const prepared = enabled[1] || enabled[2] || enabled[5];
    const verifyFactors = prepared || enabled[3] || enabled[4];
    auto work = uninitSlice!double(prepared ? p : 0, n);
    auto copied = uninitSlice!double(enabled[0] ? p : 0, n);
    auto seen = new bool[verifyFactors ? p : 0];
    auto tau = uninitSlice!double(prepared || enabled[3] ? min(n, p) : 0);
    auto order = uninitSlice!size_t(prepared || enabled[3] ? p : 0);
    auto weights = tau[0 .. min(work.length, n)];
    auto plain = qrStorage(work.universal.transposed, weights);
    auto pivot = qrStorage(work.universal.transposed, weights, order[0 .. work.length]);
    auto destination = uninitSlice!double(enabled[3] ? p : 0, n);
    auto intoFactor = qrStorage(destination.universal.transposed,
        tau[0 .. (enabled[3] ? tau.length : 0)], order[0 .. destination.length]);
    typeof(pivot) allocated;
    auto reconstructed = uninitSlice!double(verifyFactors ? p : 0, n).universal.transposed;

    void resetWork()
    {
        tau[] = double.nan;
        order[] = size_t.max;
        if (prepared) work[] = x;
    }

    void prepare()
    {
        foreach (j; 0 .. p) foreach (i; 0 .. n) x[j, i] = normal(rng);
        resetWork();
        if (enabled[0]) copied[] = double.nan;
        if (enabled[3]) destination[] = double.nan;
    }

    double copy() { copied[] = x; return copied[0, 0]; }
    double unpivoted() { qrDecomposeInPlace(plain); return work[0, 0]; }
    double pivoted() { qrDecomposeInPlace(pivot); return work[0, 0]; }
    double fixedFirst() { qrDecomposeInPlace(pivot, 1); return work[0, 0]; }
    double into() { qrDecomposeInto(design, intoFactor); return destination[0, 0]; }
    double gc() { allocated = qrDecompose(design); return allocated.storage[0, 0]; }

    void verify(F)(ref F factor)
    {
        auto data = factor.storage;
        foreach (j; 0 .. p) foreach (i; 0 .. n)
            reconstructed[i, j] = i <= j ? data[i, j] : 0;
        qrApplyInPlace!false(factor, reconstructed);
        seen[] = false;
        foreach (j; 0 .. p)
        {
            static if (__traits(hasMember, F, "permutation")) const col = factor.permutation[j];
            else const col = j;
            enforce(col < p && !seen[col], "Invalid QR permutation");
            seen[col] = true;
            foreach (i; 0 .. n)
            {
                const actual = reconstructed[i, j];
                const expected = x[col, i];
                enforce(isFinite(actual) && abs(actual - expected) <=
                    128 * double.epsilon * max(n, p) * (1 + abs(expected)), "QR reconstruction failed");
            }
        }
    }

    void check(size_t index, double value)
    {
        if (index == 0) enforce(copied == x, "QR input copy failed");
        else if (index == 1) verify(plain);
        else if (index == 3) verify(intoFactor);
        else if (index == 4) verify(allocated);
        else
        {
            if (index == 5) enforce(order[0] == 0, "QR moved the fixed column");
            verify(pivot);
        }
        resetWork();
    }

    alias functions = AliasSeq!(copy, unpivoted, pivoted, into, gc, fixedFirst);
    static assert(functions.length == enabled.length);
    const id = "qr_" ~ n.to!string ~ (transpose ? "_transposed" : "_rowMajor");
    Result[] results;
    foreach (round; 0 .. rounds)
    {
        double[functions.length] values;
        const first = round % active;
        auto elapsed = benchmarkPrepared!functions(iterations, values, enabled,
            BenchmarkSchedule(round == 0 ? warmup : 0, first), &prepare, &check);
        size_t ordinal;
        foreach (i, label; labels) if (enabled[i])
        {
            results ~= Result(id, label, values[i], elapsed[i], Transform.none,
                round + 1, (ordinal + active - first) % active + 1);
            ++ordinal;
        }
    }
    return results;
}

unittest
{
    import mir.stat.benchmark.linear_algebra: runAlgebra;
    import std.exception: assertThrown;
    foreach (n; [size_t(0), size_t.max])
        assertThrown!Exception(runAlgebra("qr", 1, 3, 5489, [], 1, 0, false, n));
    foreach (n; [2, 7])
    {
        auto a = runAlgebra("qr", 2, 3, 5489, [], 6, 1, false, n);
        auto b = runAlgebra("qr", 2, 3, 5489, [], 6, 1, true, n);
        assert(a.length == 36 && b.length == 36);
        foreach (i, row; a) assert(row.value == b[i].value);
    }
    foreach (p; [1, 2, 8])
    {
        auto fixed = runAlgebra("qr", 2, p, 5489, ["fixedFirst"], 2, 1, false, 16);
        auto plain = runAlgebra("qr", 2, p, 5489, ["unpivoted"], 2, 1, false, 16);
        assert(fixed.length == 2);
        // R[0,0] depends only on the first input column in both cases.
        foreach (i, row; fixed) assert(row.value == plain[i].value);
    }
}
