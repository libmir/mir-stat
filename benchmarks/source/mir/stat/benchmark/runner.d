/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2026 Mir Stat Authors.
+/

module mir.stat.benchmark.runner;

import mir.stat.benchmark.cases: functionNames, weightedNames, validateFunction, runFunction, Transform, parseAlgorithms;

int main(string[] args)
{
    import std.getopt: getopt, defaultGetoptPrinter;
    import std.exception: enforce;
    import std.stdio: stderr, writefln;
    try
    {
        string selected = "all";
        string transformName = "none";
        string algorithmList = "all";
        string outputFormat = "text";
        size_t rounds = 10;
        size_t warmup = 10;
        size_t iterations = size_t.max;
        size_t size = size_t.max;
        string columnCount;
        string layout = "rowMajor";
        ulong seed = 5489;
        auto options = getopt(args,
            "rounds", "Measured rounds (default 10)", &rounds,
            "warmup", "Untimed iterations before the first round (default 10)", &warmup,
            "format", "text (default) or csv", &outputFormat,
            "transform", "none (default), center, or standardize (sample z-scores)", &transformName,
            "algorithms", "Comma-separated algorithm names, or all (default)", &algorithmList,
            "seed", "Random seed (default 5489)", &seed,
            "function", "all (unweighted statistics), weighted, weightedSum, weightedMean, weightedVariance, weightedCovariance, weightedCorrelation, linearAlgebra, qr, ols, skewness, kurtosis, covariance, correlation, covarianceMatrix, correlationMatrix, triangularLeft, triangularRight, quadratic, mahalanobis, quadraticBatch, mahalanobisBatch, multivariateNormal, symmetricVector, symmetricLeft, symmetricRight, symmetricColumn, symmetricRow, crossprod, or tcrossprod", &selected,
            "columns", "Observation count for qr, ols, covarianceMatrix, correlationMatrix or multivariateNormal (default 32, at least size + 1 for ols)", &columnCount,
            "layout", "rowMajor (default) or transposed; linear algebra only", &layout,
            "iterations", "Iterations per algorithm per round (statistics: 10000; algebra: 20)", &iterations,
            "size", "Observations or matrix order (statistics: 1000; algebra: 32)", &size);
        if (options.helpWanted)
        {
            defaultGetoptPrinter("mir-stat statistical benchmarks", options.options);
            return 0;
        }
        enforce(args.length == 1, "Unexpected positional arguments");
        enforce(outputFormat == "text" || outputFormat == "csv", "Unknown output format");
        import std.conv: to;
        auto transform = transformName.to!Transform;
        auto algorithms = parseAlgorithms(algorithmList);
        import mir.stat.benchmark.linear_algebra: algebraNames, validateAlgebra, runAlgebra;
        import std.algorithm: canFind;
        bool algebra = selected == "linearAlgebra" || algebraNames.canFind(selected);
        if (iterations == size_t.max) iterations = algebra ? 20 : 10_000;
        if (size == size_t.max) size = algebra ? 32 : 1_000;
        enforce(layout == "rowMajor" || layout == "transposed", "Unknown matrix layout");
        enforce(algebra || layout == "rowMajor", "Matrix layout applies only to linear algebra");
        enforce(columnCount is null || selected == "qr" || selected == "ols" || selected == "multivariateNormal" ||
            selected == "covarianceMatrix" || selected == "correlationMatrix",
            "--columns applies only to qr, ols, covarianceMatrix, correlationMatrix or multivariateNormal");
        const columns = columnCount is null ? 32 : columnCount.to!size_t;
        auto names = selected == "all" ? functionNames[] : selected == "weighted" ? weightedNames[]
            : selected == "linearAlgebra" ? algebraNames[] : [selected];
        // Validate the whole request before starting any benchmark.
        foreach (name; names)
            if (algebra) validateAlgebra(name, iterations, size, transform, algorithms, rounds);
            else validateFunction(name, iterations, size, transform, algorithms, rounds, warmup);
        import mir.stat.benchmark.report: csvHeader, csvRow;
        import std.stdio: writeln;
        if (outputFormat == "csv")
            writeln(csvHeader);
        else
            writefln("Rounds: %s; iterations per round: %s; warm-up: %s; input size: %s; seed: %s",
                rounds, iterations, warmup, size, seed);
        foreach (name; names)
        {
            const observations = name == "ols" && columnCount is null && columns <= size
                ? size + 1 : columns;
            auto results = algebra
                ? runAlgebra(name, iterations, size, seed, algorithms, rounds, warmup, layout == "transposed", observations, transform)
                : runFunction(name, iterations, size, seed, transform, algorithms, rounds, warmup);
            foreach (result; results)
            {
                if (outputFormat == "csv")
                    writeln(csvRow(result, iterations, size, seed, warmup));
                else
                    writefln("%s [%s] / %s: round=%s, position=%s, value=%s, elapsed=%s",
                        result.functionName, result.transform, result.algorithm,
                        result.round, result.position, result.value, result.elapsed);
            }
        }
        return 0;
    }
    catch (Exception e)
    {
        stderr.writeln(e.msg);
        return 1;
    }
}
