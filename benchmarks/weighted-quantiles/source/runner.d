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
        defaultGetoptPrinter("Weighted quantile benchmarks", options.options);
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

    void measure(WeightInterpretation interpretation, W)(W[] masses)
    {
        auto expected = new double[queries];
        foreach (i, p; levels)
            expected[i] = weightedQuantile!interpretation(values, weights, p);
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
                        results[i] = weightedQuantile!interpretation(values, masses, p);
                else if (method == "batch")
                {
                    auto batch = weightedQuantile!interpretation(values, masses, levels);
                    clock.stop();
                    foreach (i, ref result; results)
                        result = batch[i];
                }
                else
                {
                    const table = weightedQuantileTable!interpretation(values, masses);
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
            measure!(WeightInterpretation.frequency)(weights);
            break;
        case "relative-integer":
            measure!(WeightInterpretation.relative)(weights);
            break;
        case "relative-fractional":
            auto fractions = new double[rows];
            foreach (i, weight; weights)
                fractions[i] = weight / 8.0;
            measure!(WeightInterpretation.relative)(fractions);
            break;
        default:
            throw new Exception("Unknown weight case: " ~ weightCase);
    }
}
