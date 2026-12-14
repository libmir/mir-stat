/++
Matrix covariance and correlation benchmarks with shared observations.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.benchmark.moment_matrices;

import mir.stat.benchmark.cases: Result, Transform;

package(mir.stat) Result[] measureMoments(bool transpose)(string name, size_t iterations,
    size_t n, size_t columns, ulong seed, string[] selected, size_t rounds, size_t warmup)
{
    import mir.math.internal.benchmark: benchmarkPrepared, BenchmarkSchedule;
    import mir.math.sum: Summation;
    import mir.ndslice.allocation: uninitSlice;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import mir.random.engine.mersenne_twister: Mt19937_64;
    import mir.random.variable: NormalVariable;
    import mir.stat.benchmark.linear_algebra: algebraAlgorithms;
    import mir.stat.descriptive.multivariate: covariance, covarianceInto, covarianceWithWorkspace,
        correlation, correlationInto, correlationWithWorkspace;
    import std.algorithm: canFind, count;
    import std.conv: to;
    import std.exception: enforce;
    import std.math: abs, isFinite, sqrt;
    import std.meta: AliasSeq;

    enforce(columns >= 2 && columns <= size_t.max / double.sizeof / n,
        "Expected at least two observations and a representable matrix size");
    auto labels = algebraAlgorithms(name);
    bool[5] enabled;
    foreach (i, label; labels) enabled[i] = !selected.length || selected.canFind(label);
    const active = enabled[].count(true);
    auto matrix(size_t rows, size_t cols)
    {
        static if (transpose) return uninitSlice!double(cols, rows).universal.transposed;
        else return uninitSlice!double(rows, cols);
    }
    auto x = matrix(n, columns);
    typeof(x) dst, work;
    if (enabled[1] || enabled[3] || enabled[4])
    {
        dst = matrix(n, n);
        dst[] = double.nan;
    }
    if (enabled[4]) work = matrix(n, columns);
    typeof(uninitSlice!double(n, n)) allocated;
    auto reference = uninitSlice!double(n, n);
    auto means = new real[n];
    auto rng = Mt19937_64(seed);
    auto normal = NormalVariable!double(0, 1);
    const pearson = name == "correlationMatrix";

    // Form the centered Gram matrix independently, keeping its diagonal
    // until every off-diagonal correlation has been normalized.
    void prepare()
    {
        foreach (i; 0 .. n)
        {
            real sum = 0;
            foreach (k; 0 .. columns)
            {
                x[i, k] = normal(rng);
                sum += x[i, k];
            }
            means[i] = sum / columns;
        }
        foreach (i; 0 .. n) foreach (j; i .. n)
        {
            real sum = 0;
            foreach (k; 0 .. columns)
                sum += (x[i, k] - means[i]) * (x[j, k] - means[j]);
            reference[i, j] = reference[j, i] = cast(double)(sum / (columns - 1));
        }
        if (pearson)
            foreach (i; 0 .. n)
            {
                foreach (j; i + 1 .. n)
                {
                    reference[i, j] /= sqrt(reference[i, i] * reference[j, j]);
                    reference[j, i] = reference[i, j];
                }
                reference[i, i] = 1;
            }
    }

    void check(size_t index, double value)
    {
        const allocating = index == 0 || index == 2;
        auto actual = allocating ? allocated.universal : dst.universal;
        foreach (i; 0 .. n) foreach (j; 0 .. n)
        {
            const expected = reference[i, j];
            enforce(isFinite(actual[i, j]) && abs(actual[i, j] - expected) <= 1e-10 * (1 + abs(expected)),
                "Incorrect matrix benchmark result for " ~ labels[index]);
        }
        // The next caller-owned form may see the same input. Make skipped
        // writes detectable without charging the reset to the timed call.
        if (!allocating) dst[] = double.nan;
    }

    Result[] measure(alias allocate, alias into, alias workspace)()
    {
        double defaultGC() { allocated = allocate(x); return allocated[0, n - 1]; }
        double defaultInto() { into(x, dst); return dst[0, n - 1]; }
        double fastGC() { allocated = allocate!(Summation.fast)(x); return allocated[0, n - 1]; }
        double fastInto() { into!(Summation.fast)(x, dst); return dst[0, n - 1]; }
        double withWorkspace() { workspace(x, dst, work); return dst[0, n - 1]; }
        alias functions = AliasSeq!(defaultGC, defaultInto, fastGC, fastInto, withWorkspace);
        static assert(functions.length == enabled.length);
        auto id = name ~ "_" ~ columns.to!string ~ (transpose ? "_transposed" : "_rowMajor");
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
    if (pearson) return measure!(correlation, correlationInto, correlationWithWorkspace)();
    return measure!(covariance, covarianceInto, covarianceWithWorkspace)();
}

unittest
{
    import mir.stat.benchmark.linear_algebra: runAlgebra;
    import std.exception: assertThrown;
    foreach (name; ["covarianceMatrix", "correlationMatrix"])
    {
        foreach (columns; [size_t(0), size_t(1), size_t.max])
            assertThrown!Exception(runAlgebra(name, 1, 2, 5489, [], 1, 0, false, columns));
        auto rows = runAlgebra(name, 1, 3, 5489, ["workspace", "fastInto"], 2, 0, true, 7);
        assert(rows.length == 4 && rows[0].functionName == name ~ "_7_transposed");
        assert(rows[0].algorithm == "fastInto" && rows[0].position == 1 && rows[2].position == 2);
        assert(runAlgebra(name, 1, 1, 5489, [], 1, 0, false, 2).length == 5);
    }
}
