module runner;

import mir.stat.descriptive.univariate.quantiles;
import std.algorithm.mutation : swap;
import std.datetime.stopwatch : AutoStart, StopWatch;
import std.exception : enforce;
import std.format : format;
import std.getopt : defaultGetoptPrinter, getopt;
import std.random : Random, uniform;
import std.stdio : writeln, writefln;

void main(string[] args)
{
    if (args.length > 1 && args[1] == "wide-window")
        return wideWindow(args[1 .. $]);

    uint rows = 65_536, queries = 8, rounds = 7, seed = 379;
    string pattern = "ascending", weightCase = "frequency";
    auto options = getopt(args,
        "rows", "Number of observations", &rows,
        "queries", "Number of probabilities", &queries,
        "rounds", "Measured rounds after one warm-up", &rounds,
        "seed", "Random seed", &seed,
        "weights", "frequency (default), relative-integer, or relative-fractional", &weightCase,
        "pattern", "repeat, cluster, random, ascending, or shuffled", &pattern);
    if (options.helpWanted)
    {
        defaultGetoptPrinter("Weighted quantile benchmarks (also see wide-window --help)", options.options);
        return;
    }
    enforce(args.length == 1 && rows && queries && rounds, "Expected positive rows, queries and rounds");
    auto values = new int[rows];
    auto weights = new uint[rows];
    auto rng = Random(seed);
    foreach (i, ref value; values)
    {
        value = uniform(0, int.max, rng) % (rows / 2 + 1);
        weights[i] = i % 8 == 0 && i != 0 ? 0 : uniform(1u, 9u, rng);
    }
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

    void measure(alias query, alias sortedTable, W)(W[] masses)
    {
        auto expected = new double[queries];
        foreach (i, p; levels)
            expected[i] = query(values, weights, p);
        auto results = new double[queries];
        // Time whole sequences together so short queries span many clock ticks.
        const sequences = 1 + 4095 / levels.length;
        auto repeatedLevels = new double[sequences * levels.length];
        auto repeatedResults = new double[repeatedLevels.length];
        foreach (r; 0 .. sequences)
            repeatedLevels[r * levels.length .. (r + 1) * levels.length] = levels[];
        enum methods = ["scalar", "batch", "eagerTable"];
        writeln("rows,queries,pattern,seed,round,method,build_ns,query_ns,total_ns,weights,prepared_sequence_ns");
        foreach (round; 0 .. cast(ulong) rounds + 1)
            foreach (position; 0 .. methods.length)
            {
                auto method = methods[(round + position) % methods.length];
                long build;
                string preparedSequence;
                auto clock = StopWatch(AutoStart.yes);
                if (method == "scalar")
                    foreach (i, p; levels)
                        results[i] = query(values, masses, p);
                else if (method == "batch")
                {
                    auto batch = query(values, masses, levels);
                    clock.stop();
                    foreach (i, ref result; results)
                        result = batch[i];
                }
                else
                {
                    const table = sortedTable(values, masses);
                    build = clock.peek.total!"nsecs";
                    foreach (i, p; levels)
                        results[i] = table.quantile(p);
                    clock.stop();

                    auto preparedClock = StopWatch(AutoStart.yes);
                    foreach (i, p; repeatedLevels)
                        repeatedResults[i] = table.quantile(p);
                    preparedClock.stop();
                    foreach (r; 0 .. sequences)
                        enforce(repeatedResults[r * levels.length .. (r + 1) * levels.length] == expected,
                            "Result mismatch in repeated table queries");
                    preparedSequence = format!"%.3f"(cast(double) preparedClock.peek.total!"nsecs" / sequences);
                }
                auto elapsed = clock.peek.total!"nsecs";
                enforce(results == expected, "Result mismatch in " ~ method);
                if (round)
                    writefln("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s", rows, queries, pattern, seed,
                        round, method, build, elapsed - build, elapsed, weightCase, preparedSequence);
            }
    }

    switch (weightCase)
    {
        case "frequency":
            measure!(frequencyQuantile, frequencyQuantileTableSortFirst)(weights);
            break;
        case "relative-integer":
            measure!(weightedQuantile, weightedQuantileTableSortFirst)(weights);
            break;
        case "relative-fractional":
            auto fractions = new double[rows];
            foreach (i, weight; weights)
                fractions[i] = weight / 8.0;
            measure!(weightedQuantile, weightedQuantileTableSortFirst)(fractions);
            break;
        default:
            throw new Exception("Unknown weight case: " ~ weightCase);
    }
}

// Time the first lookup and one replay separately. A wide window can
// exhaust the partition cache before the first lookup even finishes.
private void wideWindow(string[] args)
{
    import std.random : randomShuffle;
    uint rows = 4096, rounds = 3, seed = 504;
    auto options = getopt(args,
        "rows", "Power of two or one less, at least 7", &rows,
        "rounds", "Measured rounds after one warm-up", &rounds,
        "seed", "Random seed", &seed);
    if (options.helpWanted)
    {
        defaultGetoptPrinter("Wide type 7 Akinshin window", options.options);
        return;
    }
    const dominant = rows + (rows & 1);
    enforce(args.length == 1 && rounds && rows >= 7 && dominant && !(dominant & (dominant - 1)),
        "Expected positive rounds and a row count of at least 7 equal to a power of two or one less");
    auto values = new double[rows];
    auto weights = new double[rows];
    foreach (i, ref v; values) v = i;
    auto rng = Random(seed);
    randomShuffle(values, rng);
    foreach (i, v; values) weights[i] = v == rows - 1 ? dominant : 1;

    enum a = QuantileAlgo.type7;
    enum p = 0.01;
    const expected = rcWeightedQuantile!a(values, weights, p);
    writeln("rows,seed,round,method,build_ns,first_ns,repeat_ns");
    foreach (round; 0 .. cast(ulong) rounds + 1)
    {
        void measure(bool partitioned)()
        {
            auto clock = StopWatch(AutoStart.yes);
            static if (partitioned)
            {
                auto candidate = tryRcWeightedQuantileTableByPartition!a(values, weights);
                enforce(!candidate.isNull, "Row count exceeds partition eligibility on this target");
                auto table = candidate.get;
            }
            else
                auto table = rcWeightedQuantileTableSortFirst!a(values, weights);
            const build = clock.peek.total!"nsecs";
            const first = table.quantile(p);
            const elapsed = clock.peek.total!"nsecs";
            const repeated = table.quantile(p);
            const total = clock.peek.total!"nsecs";
            enforce(first is expected && repeated is expected, "Wide-window result mismatch");
            if (round)
                writefln("%s,%s,%s,%s,%s,%s,%s", rows, seed, round,
                    partitioned ? "partitioned" : "sorted", build, elapsed - build, total - elapsed);
        }
        if (round % 2) measure!true();
        measure!false();
        if (!(round % 2)) measure!true();
    }
}
