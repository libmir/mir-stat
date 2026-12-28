/++
Rectangular ordinary least squares coefficient benchmarks.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.benchmark.ols;

import mir.stat.benchmark.cases: Result, Transform;

package(mir.stat) Result[] measureOls(bool transpose)(size_t iterations, size_t p,
    size_t n, ulong seed, string[] selected, size_t rounds, size_t warmup)
{
    import mir.math.internal.benchmark: benchmarkPrepared, BenchmarkSchedule;
    import mir.ndslice.allocation: uninitSlice;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import mir.random.engine.mersenne_twister: Mt19937_64;
    import mir.random.variable: NormalVariable;
    import mir.stat.benchmark.linear_algebra: algebraAlgorithms;
    import mir.stat.regression;
    import std.algorithm: canFind, count;
    import std.conv: to;
    import std.exception: enforce;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    import std.meta: AliasSeq;

    auto size = tryOlsCoefficientsWorkspaceSize!double(p, n);
    enforce(size.status == RegressionStatus.success, "Invalid OLS dimensions including intercept");
    auto labels = algebraAlgorithms("ols");
    bool[5] enabled;
    foreach (i, label; labels) enabled[i] = !selected.length || selected.canFind(label);
    const active = enabled[].count(true);
    static if (transpose) auto x = uninitSlice!double(n, p).universal.transposed;
    else auto x = uninitSlice!double(p, n);
    auto y = uninitSlice!double(n);
    auto copied = uninitSlice!double(enabled[0] ? p : 0, n);
    auto copiedY = uninitSlice!double(enabled[0] ? n : 0);
    auto beta = new double[enabled[1] ? p + 1 : 0];
    auto work = new double[enabled[1] ? size.value : 0];
    auto order = new size_t[beta.length];
    typeof(olsCoefficients(x, y)) allocated;
    typeof(rcOlsCoefficients(x, y)) owned;
    auto rng = Mt19937_64(seed);
    auto normal = NormalVariable!double(0, 1);

    // Construct a known full model. The same logical sample is generated in
    // either physical layout, and every coefficient is checked outside timing.
    void prepare()
    {
        beta[] = double.nan;
        y[] = 0.5;
        foreach (j; 0 .. p)
        foreach (i; 0 .. n)
        {
            x[j, i] = normal(rng);
            y[i] += x[j, i] / (j + 1);
        }
    }

    double copy()
    {
        copied[] = x;
        copiedY[] = y;
        return copied[0, 0];
    }
    double workspace()
    {
        olsCoefficientsWithWorkspace(x, y, beta, work, order);
        return beta[0];
    }
    double gc() { allocated = olsCoefficients(x, y); return allocated[0]; }
    double rc() { owned = rcOlsCoefficients(x, y); return owned[0]; }
    double custom()
    {
        allocated = makeOlsCoefficients(Mallocator.instance, x, y);
        return allocated[0];
    }

    void check(size_t index, double value)
    {
        if (index == 0)
        {
            enforce(copied == x && copiedY == y, "OLS copy failed");
            return;
        }
        scope(exit)
        {
            if (index == 4) Mallocator.instance.dispose(allocated.field);
            if (index == 3) owned = typeof(owned).init;
            allocated = typeof(allocated).init;
        }
        auto result = index == 1 ? beta : index == 3 ? owned.lightScope.field : allocated.field;
        enforce(result.length == p + 1, "Incorrect OLS coefficient count");
        foreach (i, b; result)
            enforce(fabs(b - (i ? 1.0 / i : 0.5)) <= 1e-9 * (p + 1), "Incorrect OLS coefficient");
    }

    alias functions = AliasSeq!(copy, workspace, gc, rc, custom);
    static assert(functions.length == enabled.length);
    const id = "ols_" ~ n.to!string ~ (transpose ? "_transposed" : "_rowMajor");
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
    foreach (n; [size_t(0), 3, size_t.max])
        assertThrown!Exception(runAlgebra("ols", 1, 3, 5489, [], 1, 0, false, n));
    auto a = runAlgebra("ols", 2, 3, 5489, [], 5, 1, false, 8);
    auto b = runAlgebra("ols", 2, 3, 5489, [], 5, 1, true, 8);
    assert(a.length == 25 && b.length == 25);
    foreach (i, row; a) assert(row.value == b[i].value);
}
