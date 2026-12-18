module table_queries;

import mir.stat.descriptive.univariate.quantiles;
import mir.ndslice.allocation : makeSlice;
import mir.ndslice.sorting : sort;
import std.algorithm.comparison : min, max;
import std.algorithm.mutation : swap;
import std.datetime.stopwatch : AutoStart, StopWatch;
import std.exception : enforce;
import std.experimental.allocator : dispose;
import std.experimental.allocator.mallocator : Mallocator;
import std.format : format;
import std.getopt : defaultGetoptPrinter, getopt;
import std.random : Random, randomShuffle, uniform;
import std.stdio : writeln, writefln;

private alias A = QuantileAlgo;
private alias M = RelativeQuantileMethod;

// Count the live payload requested by the public custom factories, including
// pivot storage, without assuming a particular row layout or real precision.
private struct Storage
{
    enum alignment = Mallocator.alignment;
    size_t bytes;

    void[] allocate(size_t n)
    {
        auto block = Mallocator.instance.allocate(n);
        bytes += block.length;
        return block;
    }

    bool deallocate(void[] block)
    {
        bytes -= block.length;
        return Mallocator.instance.deallocate(block);
    }
}

double[] probabilities(uint queries, string pattern, ref Random rng)
{
    auto levels = new double[queries];
    foreach (i, ref p; levels)
    {
        switch (pattern)
        {
            case "repeat": p = 0.5; break;
            case "cluster": p = uniform(0.497, 0.503, rng); break;
            case "random": p = uniform(0.0, 1.0, rng); break;
            case "ascending", "shuffled": p = (i + 1.0) / (queries + 1.0); break;
            default: throw new Exception("Unknown probability pattern: " ~ pattern);
        }
    }
    if (pattern == "shuffled")
        foreach_reverse (i; 1 .. levels.length)
            swap(levels[i], levels[uniform(size_t(0), i + 1, rng)]);
    return levels;
}

void tableQueries(string[] args)
{
    uint rows = 4096, queries = 8, rounds = 7, seed = 379, maxTrials = 128;
    string family = "ordinary", estimator = "type7", pattern = "cluster";
    string input = "shuffled", weights;
    auto options = getopt(args,
        "family", "ordinary, frequency, or relative", &family,
        "estimator", "type7, trimmed, midpoint, or relative-only type1, type3, fractional", &estimator,
        "rows", "Number of observations (at least two)", &rows,
        "queries", "Number of probabilities", &queries,
        "pattern", "repeat, cluster, random, ascending, or shuffled", &pattern,
        "input", "shuffled or sorted", &input,
        "weights", "mixed or equal for weighted data, tiny for relative data", &weights,
        "seed", "Random seed", &seed,
        "max-trials", "Limit fresh sequences per round (default 128, use 1 to disable grouping)", &maxTrials,
        "rounds", "Measured rounds after one warm-up", &rounds);
    if (options.helpWanted)
        return defaultGetoptPrinter("Reusable quantile tables", options.options);
    enforce(args.length == 1 && rows >= 2 && queries && rounds && maxTrials,
        "Expected rows >= 2, positive queries, rounds and max-trials");
    enforce(input == "shuffled" || input == "sorted", "Unknown input order");
    if (!weights.length) weights = family == "ordinary" ? "none" : "mixed";
    if (family == "ordinary")
        enforce(weights == "none", "Ordinary observations have no weights");
    else
        enforce(weights == "mixed" || weights == "equal" ||
            (weights == "tiny" && family == "relative"), "Invalid weight case");

    auto values = new double[rows];
    foreach (i, ref x; values) x = i;
    auto rng = Random(seed);
    if (input == "shuffled") randomShuffle(values, rng);
    // Keep each mass attached to its observation in either input order.
    uint[] counts;
    double[] masses;
    if (family == "frequency") counts = new uint[rows];
    if (family == "relative") masses = new double[rows];
    foreach (i, x; values)
    {
        const weight = weights == "equal" ? 1u : 8u - cast(uint)x % 8;
        if (counts.length) counts[i] = weight;
        if (masses.length) masses[i] = weights == "tiny" && x == 0 ? 0x1p-70 : weight;
    }
    // Changing input order must not change the levels. Use distinct seeds
    // so the two shuffles do not reuse the same random draws.
    auto levelRng = Random(seed ^ 0x9E3779B9u);
    auto levels = probabilities(queries, pattern, levelRng);
    auto expected = new double[queries];

    void compare(string kind, A algorithm, M method = M.automatic)()
    {
        enum ordinary = kind == "ordinary";
        enum frequency = kind == "frequency";
        enum trimmed = algorithm == A.trimmedHarrellDavis || algorithm == A.trimmedHarrellDavisMidpoint;
        Storage storage;
        auto query(P)(P p)
        {
            static if (ordinary)
                return makeQuantile!algorithm(storage, values, p);
            else static if (frequency)
                return makeFrequencyQuantile!algorithm(storage, values, counts, p);
            else
                return makeWeightedQuantile!(algorithm, method)(storage, values, masses, p);
        }

        foreach (i, p; levels) expected[i] = query(p);
        // Time groups of independent sequences. Bound simultaneous table
        // storage by row count and avoid multiplying long or expensive runs.
        const trials = max(1u, min(maxTrials, 32768u / rows, (trimmed ? 8u : 256u) / queries));
        auto results = new double[cast(size_t) trials * queries];

        // Amortize clock resolution for cheap rank lookups. Beta integration
        // already takes multiple ticks, so avoid thousands of extra scans.
        const repeats = 1 + (trimmed ? 15 : 4095) / levels.length;
        auto replay = new double[repeats * levels.length];
        enum methods = ["scalar", "batch", "sorted", "partitioned"];
        writeln("family,estimator,rows,queries,pattern,input,weights,seed,round,method,status,",
            "build_ns,query_ns,total_ns,warm_query_ns,retained_bytes,trials");
        foreach (round; 0 .. cast(ulong) rounds + 1)
            foreach (position; 0 .. methods.length)
            {
                const name = methods[(round + position) % methods.length];
                long build, total;
                size_t retained;
                string warm;
                bool declined;

                void measure(bool partitioned)()
                {
                    auto prepare()
                    {
                        static if (ordinary && !partitioned)
                        {
                            auto sorted = makeSlice!double(storage, rows);
                            sorted[] = values[];
                            sort(sorted);
                            return sorted;
                        }
                        else static if (ordinary)
                            return makeQuantileTable(storage, values);
                        else static if (frequency)
                        {
                            static if (!partitioned)
                                return makeFrequencyQuantileTableSortFirst(storage, values, counts);
                            else static if (trimmed)
                                return makeFrequencyQuantileTableByPartition!algorithm(storage, values, counts);
                            else
                                return makeFrequencyQuantileTableByPartition(storage, values, counts);
                        }
                        else static if (partitioned)
                        {
                            static if (algorithm == A.type1)
                                return tryMakeWeightedQuantileTableByPartition(storage, values, masses);
                            else
                                return tryMakeWeightedQuantileTableByPartition!(algorithm, method)(storage, values, masses);
                        }
                        else static if (algorithm == A.type1)
                            return makeWeightedQuantileTableSortFirst(storage, values, masses);
                        else
                            return makeWeightedQuantileTableSortFirst!(algorithm, method)(storage, values, masses);
                    }

                    enum optional = !ordinary && !frequency && partitioned;
                    static if (optional) alias Table = typeof(prepare().get);
                    else alias Table = typeof(prepare());
                    double at(ref Table table, double p)
                    {
                        static if (ordinary && !partitioned)
                            return quantileAssumeSorted!algorithm(table, p);
                        else static if (ordinary || frequency)
                            return table.quantile!algorithm(p);
                        else
                            return table.quantile(p);
                    }

                    // Copies share partition state. Construct each owner separately.
                    auto tables = new Table[trials];
                    size_t built;
                    scope(exit) foreach (ref table; tables[0 .. built])
                    {
                        static if (ordinary && !partitioned) storage.dispose(table.field);
                        else table.dispose(storage);
                    }
                    auto clock = StopWatch(AutoStart.yes);
                    for (; built < trials; ++built)
                    {
                        static if (optional)
                        {
                            auto candidate = prepare();
                            if (candidate.isNull)
                            {
                                declined = true;
                                return;
                            }
                            tables[built] = candidate.get;
                        }
                        else tables[built] = prepare();
                    }
                    build = clock.peek.total!"nsecs";
                    foreach (t, ref table; tables)
                        foreach (i, p; levels)
                            results[t * levels.length + i] = at(table, p);
                    clock.stop();
                    total = clock.peek.total!"nsecs";
                    retained = storage.bytes / trials;

                    clock.reset();
                    clock.start();
                    foreach (r; 0 .. repeats)
                        foreach (i, p; levels)
                            replay[r * levels.length + i] = at(tables[$ - 1], p);
                    clock.stop();
                    foreach (r; 0 .. repeats)
                        enforce(replay[r * levels.length .. (r + 1) * levels.length] == expected,
                            "Prepared query mismatch in " ~ name);
                    warm = format!"%.3f"(cast(double) clock.peek.total!"nsecs" / replay.length);
                }

                if (name == "scalar")
                {
                    auto clock = StopWatch(AutoStart.yes);
                    foreach (t; 0 .. trials)
                        foreach (i, p; levels)
                            results[t * levels.length + i] = query(p);
                    total = clock.peek.total!"nsecs";
                }
                else if (name == "batch")
                {
                    auto batches = new typeof(query(levels))[trials];
                    size_t built;
                    scope(exit) foreach (batch; batches[0 .. built]) storage.dispose(batch.field);
                    auto clock = StopWatch(AutoStart.yes);
                    for (; built < trials; ++built) batches[built] = query(levels);
                    total = clock.peek.total!"nsecs";
                    foreach (t, batch; batches)
                        foreach (i; 0 .. levels.length)
                            results[t * levels.length + i] = batch[i];
                }
                else if (name == "sorted") measure!false();
                else measure!true();

                enforce(storage.bytes == 0, "Unreleased storage in " ~ name);
                if (!declined)
                    foreach (t; 0 .. trials)
                        enforce(results[t * levels.length .. (t + 1) * levels.length] == expected,
                            "Result mismatch in " ~ name);
                if (round)
                {
                    build = (build + trials / 2) / trials;
                    total = (total + trials / 2) / trials;
                    const timing = declined ? "declined,,,,,0" :
                        format!"ok,%s,%s,%s,%s,%s"(build, total - build, total, warm, retained);
                    writefln("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s", family, estimator, rows, queries,
                        pattern, input, weights, seed, round, name, timing, declined ? 0 : trials);
                }
            }
    }

    void select(string kind)()
    {
        switch (estimator)
        {
            case "type7": return compare!(kind, A.type7)();
            case "trimmed": return compare!(kind, A.trimmedHarrellDavis)();
            case "midpoint": return compare!(kind, A.trimmedHarrellDavisMidpoint)();
            static if (kind == "relative")
            {
                case "type1": return compare!(kind, A.type1)();
                case "type3": return compare!(kind, A.type3)();
                case "fractional": return compare!(kind, A.type7, M.fractionalRank)();
            }
            default: throw new Exception("Invalid estimator for " ~ kind ~ ": " ~ estimator);
        }
    }

    switch (family)
    {
        case "ordinary": return select!"ordinary"();
        case "frequency": return select!"frequency"();
        case "relative": return select!"relative"();
        default: throw new Exception("Unknown family: " ~ family);
    }
}
