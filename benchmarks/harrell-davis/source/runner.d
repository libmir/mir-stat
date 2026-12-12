module runner;

import mir.stat.descriptive.univariate.quantiles;
import std.algorithm : sort, swap;
import std.datetime.stopwatch : AutoStart, StopWatch;
import std.exception : enforce;
import std.getopt : defaultGetoptPrinter, getopt;
import std.math : fabs;
import std.random : Random, uniform;
import std.stdio : writeln, writefln;

alias Query = double delegate();

// Keep the call indirect so repeated queries on unchanged data stay in the loop.
pragma(inline, false)
private double measure(scope Query query, double expected)
{
    double sum = 0;
    size_t calls = 0;
    auto clock = StopWatch(AutoStart.yes);
    do
    {
        foreach (i; 0 .. calls + 1)
            sum += query();
        calls = 2 * calls + 1;
    }
    while (clock.peek.total!"usecs" < 2_000);
    const elapsed = clock.peek.total!"nsecs";
    enforce(fabs(sum / calls - expected) <= calls * double.epsilon,
        "Inconsistent repeated quantile");
    return cast(double) elapsed / calls;
}

void main(string[] args)
{
    uint rows = 4093, rounds = 7, seed = 379, cut = 0;
    double p = 0.5;
    string weights = "mixed";
    auto options = getopt(args,
        "rows", "Number of observations (at least two)", &rows,
        "probability", "Interior quantile probability", &p,
        "weights", "equal, mixed, or concentrated", &weights,
        "cut", "Number of zeros before a step to one (zero selects a ramp)", &cut,
        "rounds", "Measured rounds per comparison", &rounds,
        "seed", "Random seed for the permutation", &seed);
    if (options.helpWanted)
    {
        defaultGetoptPrinter("Harrell-Davis benchmarks", options.options);
        return;
    }
    enforce(args.length == 1 && rows >= 2 && rounds && cut < rows && p > 0 && p < 1,
        "Expected rows >= 2, rounds > 0, cut < rows and 0 < probability < 1");

    auto values = new double[rows];
    auto counts = new uint[rows];
    foreach (i, ref x; values)
    {
        x = cut ? (i < cut ? 0.0 : 1.0) : cast(double) i / (rows - 1);
        switch (weights)
        {
            case "equal": counts[i] = 1; break;
            case "mixed": counts[i] = 1 + cast(uint)(i % 17); break;
            case "concentrated": counts[i] = i == rows / 2 ? rows : 1; break;
            default: throw new Exception("Unknown weight pattern: " ~ weights);
        }
    }
    // AssumeSorted requires nondecreasing weights within ties.
    if (cut)
    {
        sort(counts[0 .. cut]);
        sort(counts[cut .. $]);
    }
    auto shuffled = values.dup;
    auto shuffledCounts = counts.dup;
    auto rng = Random(seed);
    foreach_reverse (i; 1 .. values.length)
    {
        const j = uniform(size_t(0), i + 1, rng);
        swap(shuffled[i], shuffled[j]);
        swap(shuffledCounts[i], shuffledCounts[j]);
    }

    writeln("rows,probability,cut,seed,family,weights,trimmed,input,round,direct_ns,midpoint_ns,direct,midpoint,abs_diff");
    void compare(alias ordered, alias regular, bool weighted)(string family)
    {
        alias A = QuantileAlgo;
        static foreach (trimmed; [false, true])
        {{
            enum direct = trimmed ? A.trimmedHarrellDavis : A.harrellDavis;
            enum midpoint = trimmed ? A.trimmedHarrellDavisMidpoint : A.harrellDavisMidpoint;
            static if (weighted)
            {
                Query[2] sortedCalls = [() => ordered!direct(values, counts, p),
                    () => ordered!midpoint(values, counts, p)];
                Query[2] shuffledCalls = [() => regular!direct(shuffled, shuffledCounts, p),
                    () => regular!midpoint(shuffled, shuffledCounts, p)];
            }
            else
            {
                Query[2] sortedCalls = [() => ordered!direct(values, p), () => ordered!midpoint(values, p)];
                Query[2] shuffledCalls = [() => regular!direct(shuffled, p), () => regular!midpoint(shuffled, p)];
            }

            double[2] result;
            foreach (i, ref q; result)
            {
                q = sortedCalls[i]();
                enforce(q >= 0 && q <= 1 && q == shuffledCalls[i](),
                    "Out-of-range result or mismatch between sorted and shuffled calls");
            }
            foreach (input; ["sorted", "shuffled"])
            {
                auto calls = input == "sorted" ? sortedCalls : shuffledCalls;
                foreach (round; 0 .. rounds)
                {
                    double[2] ns;
                    foreach (position; 0 .. 2)
                    {
                        const i = (position + round) % 2;
                        ns[i] = measure(calls[i], result[i]);
                    }
                    writefln("%s,%.17g,%s,%s,%s,%s,%s,%s,%s,%.3f,%.3f,%.17g,%.17g,%.17g",
                        rows, p, cut, seed, family, weighted ? weights : "none", trimmed, input,
                        round + 1, ns[0], ns[1], result[0], result[1], fabs(result[0] - result[1]));
                }
            }
        }}
    }

    compare!(quantileAssumeSorted, quantile, false)("ordinary");
    compare!(frequencyQuantileAssumeSorted, frequencyQuantile, true)("frequency");
    compare!(weightedQuantileAssumeSorted, weightedQuantile, true)("relative");
}
