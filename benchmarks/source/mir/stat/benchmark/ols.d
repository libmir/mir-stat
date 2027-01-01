/++
Rectangular ordinary least squares estimation, inference, prediction and summary benchmarks.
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
    import std.math: fabs, isFinite;
    import std.meta: AliasSeq;

    auto size = tryOlsCoefficientsWorkspaceSize!double(p, n);
    enforce(size.status == RegressionStatus.success, "Invalid OLS dimensions including intercept");
    auto labels = algebraAlgorithms("ols");
    bool[45] enabled;
    foreach (i, label; labels) enabled[i] = !selected.length || selected.canFind(label);
    const k = p + 1;
    if (n == k)
    {
        enforce(!selected.length || (!enabled[10 .. 16].canFind(true) && !enabled[20 .. $].canFind(true)),
            "OLS inference requires at least one residual degree of freedom");
        enabled[10 .. 16] = false;
        enabled[20 .. $] = false;
    }
    if (n - k < 2)
    {
        enforce(!selected.length || !enabled[24 .. 30].canFind(true),
            "OLS influence benchmarks require two residual degrees of freedom");
        enabled[24 .. 30] = false;
    }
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
    const(double)[] estimates;
    const sizes = enabled[8] || enabled[16] ? olsWorkspaceSize!double(p, n) : OlsWorkspaceSize.init;
    auto retained = new double[sizes.result];
    auto fitWork = new double[sizes.work];
    auto pivots = new size_t[sizes.order];
    OlsFit!(double, OlsStorage.compact) trained;
    auto predictions = new double[enabled[9] ? n : 0];
    auto predictionWork = new double[predictions.length];
    // Omit the last slope from the response and replace its predictor
    // with a duplicate. Prepare this separate input only when requested.
    const deficient = enabled[16] || enabled[17];
    static if (transpose)
        auto dependent = uninitSlice!double(deficient ? n : 0, p).universal.transposed;
    else auto dependent = uninitSlice!double(deficient ? p : 0, n);
    auto target = uninitSlice!double(deficient ? n : 0);
    typeof(trained) reduced;
    auto projected = new double[enabled[17] ? n : 0];
    auto projectionWork = new double[enabled[17] ? n + 2*k : 0];
    const(double)[] fittedResponse;
    size_t retainedRank;
    // Keep a separate noisy training response for the inference cases.
    typeof(trained) noisyFit;
    auto errors = new double[enabled[10] ? k : 0];
    auto covariance = new double[enabled[11] ? k*k : 0];
    auto intervals = new double[enabled[12] ? 2*n : 0];
    auto inferenceWork = new double[enabled[10] || enabled[11] ? k + (enabled[11] ? k*k : k) : 0];
    auto intervalWork = new double[enabled[12] ? 2*n + 2*k : 0];
    double[] referenceErrors, referenceCovariance;
    OlsSummary!double referenceReport;
    auto reportData = new double[enabled[13] || enabled[14] ? 4*k : 0];
    auto reportWork = new double[reportData.length];
    string referenceText;
    char[] rendered;
    // The other cases generate a new design on every iteration. Retain
    // the actual training rows, preserving the requested physical layout.
    const diagnostics = enabled[18 .. $].canFind(true);
    static if (transpose)
        auto training = uninitSlice!double(diagnostics ? n : 0, p).universal.transposed;
    else auto training = uninitSlice!double(diagnostics ? p : 0, n);
    OlsFit!double standard;
    OlsFit!(double, OlsStorage.comprehensive) comprehensive;
    enum hc = CovarianceEstimator.hc3;
    enum hc0 = CovarianceEstimator.hc0;
    double[] weights, combinationWork, matrixData, matrixWork;
    double classicalVariance, hc0Variance, hc3Variance;
    double[] robustData, robustWork, robustReference;
    typeof(standard.covarianceMatrix!hc(training)) allocatedRobust;
    double[] hcReport, hcWork, hcReference;
    OlsSummary!double allocatedReport;
    OlsDiagnostics!double referenceDiagnostics, allocatedDiagnostics;
    double[] diagnosticData, diagnosticWork;
    double[] referenceLeverage;
    OlsInfluence!double referenceInfluence, allocatedInfluence;
    OlsFit!double concentrated;
    typeof(comprehensive) concentratedQR;
    double[] influenceData, influenceWork, response, exceptional;
    double deletedVariance;
    auto rng = Mt19937_64(seed);
    auto normal = NormalVariable!double(0, 1);

    double quadratic(const(double)[] matrix)
    {
        double sum = 0;
        foreach (i, a; weights)
            foreach (j, b; weights) sum += a * matrix[i*k+j] * b;
        return sum;
    }

    // Construct a known full model. The same logical sample is generated in
    // either physical layout, and every coefficient is checked outside timing.
    void prepare()
    {
        beta[] = double.nan;
        if (enabled[8]) retained[0 .. p + 1] = double.nan;
        predictions[] = double.nan;
        errors[] = double.nan;
        covariance[] = double.nan;
        intervals[] = double.nan;
        y[] = 0.5;
        foreach (j; 0 .. p)
        foreach (i; 0 .. n)
        {
            x[j, i] = normal(rng);
            y[i] += x[j, i] / (j + 1);
        }
        if (deficient)
        {
            foreach (j; 0 .. p - 1) dependent[j][] = x[j];
            foreach (i; 0 .. n)
            {
                dependent[p-1, i] = p > 1 ? x[0, i] : 1;
                target[i] = y[i] - x[p-1, i] / p;
            }
            if (enabled[17] && !reduced.coefficientCount)
            {
                reduced = ols!(OlsStorage.compact)(dependent, target);
                enforce(reduced.rank == p, "Expected one aliased coefficient");
            }
        }
        // All samples use the same coefficients. Train just once, outside
        // the timer, then predict on subsequent independently drawn rows.
        if (enabled[9] && !trained.rank)
            trained = ols!(OlsStorage.compact)(x, y);
        if (diagnostics && !standard.rank)
        {
            training[] = x;
            auto noisy = y.field.dup;
            foreach (i, ref v; noisy) v += i % 2 ? 0.25 : -0.25;
            standard = ols(training, noisy);
            if (enabled[19] || enabled[27] || enabled[33] || enabled[37] || enabled[44])
                comprehensive = ols!(OlsStorage.comprehensive)(training, noisy);
            if (enabled[30 .. 34].canFind(true))
            {
                robustReference = standard.covarianceMatrix!hc(training).field;
                const matrix = enabled[31] || enabled[33];
                robustData = new double[matrix ? k*k : k];
                robustWork = new double[matrix ? standard.covarianceMatrixWorkspaceSize!hc
                    : standard.standardErrorsWorkspaceSize!hc];
            }
            if (enabled[34 .. 38].canFind(true))
            {
                hcReport = new double[4*k];
                hcWork = new double[standard.summaryWorkspaceSize!hc];
                hcReference = standard.coefficients.field ~ standard.standardErrors!hc(training).field
                    ~ standard.tStatistics!hc(training).field ~ standard.pValues!hc(training).field;
            }
            if (enabled[38 .. $].canFind(true))
            {
                weights = new double[k];
                foreach (i, ref w; weights) w = (i % 2 ? -1.0 : 1.0) / (i+1);
                combinationWork = new double[standard.linearCombinationWorkspaceSize!hc];
                if (enabled[40] || enabled[43])
                {
                    matrixData = new double[k*k];
                    matrixWork = new double[enabled[43] ? standard.covarianceMatrixWorkspaceSize!hc
                        : standard.covarianceMatrixWorkspaceSize];
                }
                if (enabled[38 .. 41].canFind(true))
                    classicalVariance = quadratic(standard.covarianceMatrix.field);
                if (enabled[41]) hc0Variance = quadratic(standard.covarianceMatrix!hc0(training).field);
                if (enabled[42 .. $].canFind(true))
                    hc3Variance = quadratic(standard.covarianceMatrix!hc(training).field);
            }
            const all = enabled[20 .. 24].canFind(true);
            if (all)
            {
                referenceDiagnostics = standard.olsDiagnostics(training);
                referenceLeverage = referenceDiagnostics.leverage.field.dup;
            }
            else referenceLeverage = standard.leverage(training).field;
            diagnosticData = new double[all ? 3*n : n];
            import std.algorithm: max;
            diagnosticWork = new double[max(all ? standard.olsDiagnosticsWorkspaceSize
                : standard.leverageWorkspaceSize, enabled[19] ? comprehensive.leverageWorkspaceSize : 0)];
            if (enabled[24 .. 30].canFind(true))
            {
                response = noisy;
                if (enabled[24 .. 28].canFind(true))
                    referenceInfluence = standard.olsInfluence(training, response);
                influenceData = new double[7*n];
                influenceWork = new double[max(standard.olsInfluenceWorkspaceSize, 9*n)];
                if (enabled[28] || enabled[29])
                {
                    // One exceptional response. Its deletion leaves only
                    // tiny noise, forcing the cancellation recovery path.
                    exceptional = new double[n];
                    exceptional[0] = 1;
                    foreach (i; 1 .. n) exceptional[i] = i % 2 ? 0x1p-30 : -0x1p-30;
                    concentrated = ols(training, exceptional);
                    if (enabled[29])
                        concentratedQR = ols!(OlsStorage.comprehensive)(training, exceptional);
                    deletedVariance = ols(training[0 .. p, 1 .. n], exceptional[1 .. $]).residualVariance;
                }
            }
        }
        if (!noisyFit.rank && enabled[10 .. 16].canFind(true))
        {
            auto noisy = y.field.dup;
            foreach (i, ref v; noisy) v += i % 2 ? 0.25 : -0.25;
            noisyFit = ols!(OlsStorage.compact)(x, noisy);
            if (enabled[10]) referenceErrors = noisyFit.standardErrors.field;
            if (enabled[11]) referenceCovariance = noisyFit.covarianceMatrix.field;
            if (enabled[13 .. 16].canFind(true)) referenceReport = noisyFit.summary;
            if (enabled[15])
            {
                import std.format: format;
                referenceText = format("%s", referenceReport);
                rendered = new char[referenceText.length];
            }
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

    double fitted(OlsStorage storage)()
    {
        auto model = ols!storage(x, y);
        estimates = model.coefficients.field;
        return estimates[0];
    }
    double fitWorkspace()
    {
        auto model = olsWithWorkspace(x, y, retained, fitWork, pivots);
        estimates = model.coefficients.field;
        return estimates[0];
    }
    double aliasedFit()
    {
        auto model = olsWithWorkspace(dependent, target, retained, fitWork, pivots);
        retainedRank = model.rank;
        fittedResponse = model.fittedValues.field;
        return model.coefficients[0];
    }
    double aliasedPredict()
    {
        reduced.predictWithWorkspace(dependent, projected, projectionWork);
        return projected[0];
    }
    double predict()
    {
        trained.predictWithWorkspace(x, predictions, predictionWork);
        return predictions[0];
    }

    double coefficientErrors()
    {
        noisyFit.standardErrorsWithWorkspace(errors, inferenceWork);
        return errors[0];
    }
    double coefficientCovariance()
    {
        noisyFit.covarianceMatrixWithWorkspace(covariance, inferenceWork);
        return covariance[0];
    }
    double predictionBounds()
    {
        noisyFit.predictionIntervalsWithWorkspace(x, intervals, intervalWork, 0.95);
        return intervals[0];
    }
    double summarized()
    {
        auto report = noisyFit.summaryWithWorkspace(reportData, reportWork);
        return report.fTest.statistic;
    }
    double individual()
    {
        reportData[0 .. k] = noisyFit.coefficients.field[];
        noisyFit.standardErrorsWithWorkspace(reportData[k .. 2*k], reportWork);
        noisyFit.tStatisticsWithWorkspace(reportData[2*k .. 3*k], reportWork);
        noisyFit.pValuesWithWorkspace(reportData[3*k .. 4*k], reportWork);
        return noisyFit.fTest.statistic;
    }
    double formatSummary()
    {
        auto writer = rendered;
        referenceReport.toString(writer);
        return rendered.length - writer.length;
    }

    double leverageSolve()
    {
        standard.leverageWithWorkspace(training, diagnosticData[0 .. n], diagnosticWork);
        return diagnosticData[0];
    }
    double leverageReflectors()
    {
        comprehensive.leverageWithWorkspace(diagnosticData[0 .. n], diagnosticWork);
        return diagnosticData[0];
    }
    double together()
    {
        return standard.olsDiagnosticsWithWorkspace(training, diagnosticData, diagnosticWork).press;
    }
    double togetherGC()
    {
        allocatedDiagnostics = standard.olsDiagnostics(training);
        return allocatedDiagnostics.press;
    }
    double separate()
    {
        standard.leverageWithWorkspace(training, diagnosticData[0 .. n], diagnosticWork);
        standard.standardizedResidualsWithWorkspace(training, diagnosticData[n .. 2*n], diagnosticWork);
        standard.deletedResidualsWithWorkspace(training, diagnosticData[2*n .. $], diagnosticWork);
        return standard.pressWithWorkspace(training, diagnosticWork);
    }
    double score()
    {
        return standard.pressWithWorkspace(training, diagnosticWork);
    }

    double influence()
    {
        return standard.olsInfluenceWithWorkspace(training, response, influenceData, influenceWork).press;
    }
    double influenceGC()
    {
        allocatedInfluence = standard.olsInfluence(training, response);
        return allocatedInfluence.press;
    }
    double separateInfluence()
    {
        auto data = influenceData;
        auto temp = influenceWork;
        standard.leverageWithWorkspace(training, data[0 .. n], temp);
        standard.standardizedResidualsWithWorkspace(training, data[n .. 2*n], temp);
        standard.deletedResidualsWithWorkspace(training, data[2*n .. 3*n], temp);
        standard.deletedResidualVariancesWithWorkspace(training, response, data[3*n .. 4*n], temp);
        standard.studentizedResidualsWithWorkspace(training, response, data[4*n .. 5*n], temp);
        standard.cooksDistanceWithWorkspace(training, data[5*n .. 6*n], temp);
        standard.dffitsWithWorkspace(training, response, data[6*n .. $], temp);
        return standard.pressWithWorkspace(training, temp);
    }
    double influenceQR()
    {
        return comprehensive.olsInfluenceWithWorkspace(influenceData, influenceWork).press;
    }
    double recovery()
    {
        return concentrated.olsInfluenceWithWorkspace(training, exceptional,
            influenceData, influenceWork).deletedResidualVariances[0];
    }
    double recoveryQR()
    {
        return concentratedQR.olsInfluenceWithWorkspace(influenceData, influenceWork).deletedResidualVariances[0];
    }

    double hcErrors()
    {
        standard.standardErrorsWithWorkspace!hc(training, robustData[0 .. k], robustWork);
        return robustData[0];
    }
    double hcMatrix()
    {
        standard.covarianceMatrixWithWorkspace!hc(training, robustData, robustWork);
        return robustData[0];
    }
    double hcGC()
    {
        allocatedRobust = standard.covarianceMatrix!hc(training);
        return allocatedRobust[0, 0];
    }
    double hcStored()
    {
        comprehensive.covarianceMatrixWithWorkspace!hc(robustData, robustWork);
        return robustData[0];
    }

    double hcSummary()
    {
        return standard.summaryWithWorkspace!hc(training, hcReport, hcWork).fTest.statistic;
    }
    double hcIndividual()
    {
        hcReport[0 .. k] = standard.coefficients.field[];
        standard.standardErrorsWithWorkspace!hc(training, hcReport[k .. 2*k], hcWork);
        standard.tStatisticsWithWorkspace!hc(training, hcReport[2*k .. 3*k], hcWork);
        standard.pValuesWithWorkspace!hc(training, hcReport[3*k .. 4*k], hcWork);
        return standard.fTest.statistic;
    }
    double hcSummaryGC()
    {
        allocatedReport = standard.summary!hc(training);
        return allocatedReport.fTest.statistic;
    }
    double hcSummaryStored()
    {
        return comprehensive.summaryWithWorkspace!hc(hcReport, hcWork).fTest.statistic;
    }

    double combination()
    {
        return standard.linearCombinationWithWorkspace(weights, combinationWork).variance;
    }
    double combinationGC()
    {
        return standard.linearCombination(weights).variance;
    }
    double combinationMatrix()
    {
        standard.covarianceMatrixWithWorkspace(matrixData, matrixWork);
        return quadratic(matrixData);
    }
    double combinationHC0()
    {
        return standard.linearCombinationWithWorkspace!hc0(weights, training, combinationWork).variance;
    }
    double combinationHC3()
    {
        return standard.linearCombinationWithWorkspace!hc(weights, training, combinationWork).variance;
    }
    double combinationHC3Matrix()
    {
        standard.covarianceMatrixWithWorkspace!hc(training, matrixData, matrixWork);
        return quadratic(matrixData);
    }
    double combinationStored()
    {
        return comprehensive.linearCombinationWithWorkspace!hc(weights, combinationWork).variance;
    }

    void check(size_t index, double value)
    {
        if (index >= 38)
        {
            const expected = index < 41 ? classicalVariance : index == 41 ? hc0Variance : hc3Variance;
            enforce(fabs(value / expected - 1) <= 1e-9, "Incorrect linear combination variance");
            return;
        }
        if (index >= 34)
        {
            if (index == 36)
            {
                enforce(allocatedReport.covarianceEstimator == hc, "Incorrect estimator");
                hcReport[0 .. k] = allocatedReport.coefficients.field[];
                hcReport[k .. 2*k] = allocatedReport.standardErrors.field[];
                hcReport[2*k .. 3*k] = allocatedReport.tStatistics.field[];
                hcReport[3*k .. 4*k] = allocatedReport.pValues.field[];
                allocatedReport = typeof(allocatedReport).init;
            }
            enforce(value == standard.fTest.statistic && hcReport == hcReference,
                "Incorrect HC3 summary");
            hcReport[] = double.nan;
            return;
        }
        if (index >= 30)
        {
            if (index == 30)
            {
                foreach (i, v; robustData[0 .. k])
                    enforce(fabs(v*v / robustReference[i*k+i] - 1) <= 1e-10, "Incorrect HC3 error");
            }
            else
            {
                auto actual = index == 32 ? allocatedRobust.field : robustData;
                enforce(actual == robustReference, "Incorrect HC3 covariance");
                allocatedRobust = typeof(allocatedRobust).init;
            }
            robustData[] = double.nan;
            return;
        }
        if (index >= 28)
        {
            enforce(fabs(value / deletedVariance - 1) < 1e-8, "Incorrect recovered variance");
            return;
        }
        if (index >= 24)
        {
            enforce(fabs(value / referenceInfluence.press - 1) < 1e-8, "Incorrect influence PRESS");
            static foreach (j, name; ["leverage", "standardizedResiduals", "deletedResiduals",
                    "deletedResidualVariances", "studentizedResiduals", "cooksDistance", "dffits"])
            {{
                auto expected = __traits(getMember, referenceInfluence, name).field;
                auto actual = index == 25 ? __traits(getMember, allocatedInfluence, name).field
                    : influenceData[j*n .. (j+1)*n];
                foreach (i, v; actual)
                    enforce(fabs(v - expected[i]) <= 1e-8*(1 + fabs(expected[i])), "Incorrect " ~ name);
            }}
            allocatedInfluence = typeof(allocatedInfluence).init;
            influenceData[] = double.nan;
            return;
        }
        if (index >= 18)
        {
            if (index >= 20)
                enforce(value == referenceDiagnostics.press, "Incorrect PRESS");
            if (index == 23) return;
            if (index == 21)
            {
                enforce(allocatedDiagnostics.leverage == referenceDiagnostics.leverage &&
                    allocatedDiagnostics.standardizedResiduals == referenceDiagnostics.standardizedResiduals &&
                    allocatedDiagnostics.deletedResiduals == referenceDiagnostics.deletedResiduals,
                    "Incorrect allocated diagnostics");
                allocatedDiagnostics = typeof(allocatedDiagnostics).init;
                return;
            }
            double trace = 0;
            foreach (i, h; diagnosticData[0 .. n])
            {
                enforce(fabs(h - referenceLeverage[i]) <= 1e-9 * k, "Incorrect leverage");
                trace += h;
            }
            enforce(fabs(trace - k) <= 1e-9 * k, "Incorrect leverage sum");
            if (index >= 20)
                enforce(diagnosticData[n .. 2*n] == referenceDiagnostics.standardizedResiduals.field &&
                    diagnosticData[2*n .. $] == referenceDiagnostics.deletedResiduals.field,
                    "Incorrect residual diagnostics");
            diagnosticData[] = double.nan;
            return;
        }
        if (index == 0)
        {
            enforce(copied == x && copiedY == y, "OLS copy failed");
            return;
        }
        if (index == 16 || index == 17)
        {
            if (index == 16)
                enforce(retainedRank == p && fabs(value - 0.5) <= 1e-9 * k, "Incorrect deficient OLS fit");
            auto actual = index == 16 ? fittedResponse : projected;
            foreach (i, v; actual)
                enforce(fabs(v - target[i]) <= 1e-9 * k, "Incorrect deficient OLS response");
            return;
        }
        if (index == 9)
        {
            foreach (i, v; predictions)
                enforce(fabs(v - y[i]) <= 1e-9 * (p + 1), "Incorrect OLS prediction");
            return;
        }
        if (index == 10 || index == 11)
        {
            enforce(index == 10 ? errors == referenceErrors : covariance == referenceCovariance,
                "Incorrect OLS coefficient uncertainty");
            return;
        }
        if (index == 12)
        {
            auto center = intervalWork[0 .. n];
            noisyFit.predictWithWorkspace(x, center, intervalWork[n .. $]);
            foreach (i, v; center)
            {
                const lo = intervals[i], hi = intervals[n+i];
                enforce(isFinite(lo) && isFinite(hi) && lo < v && v < hi &&
                    fabs((lo + hi) / 2 - v) <= 1e-9 * (1 + fabs(v)), "Incorrect OLS prediction interval");
            }
            return;
        }
        if (index == 13 || index == 14)
        {
            enforce(value == referenceReport.fTest.statistic &&
                reportData[0 .. k] == referenceReport.coefficients.field &&
                reportData[k .. 2*k] == referenceReport.standardErrors.field &&
                reportData[2*k .. 3*k] == referenceReport.tStatistics.field &&
                reportData[3*k .. 4*k] == referenceReport.pValues.field,
                "Incorrect OLS summary");
            // Both cases reuse this block within a single iteration.
            reportData[] = double.nan;
            return;
        }
        if (index == 15)
        {
            enforce(value == referenceText.length && rendered == referenceText,
                "Incorrect OLS summary formatting");
            return;
        }
        scope(exit)
        {
            if (index == 4) Mallocator.instance.dispose(allocated.field);
            if (index == 3) owned = typeof(owned).init;
            allocated = typeof(allocated).init;
            estimates = null;
        }
        auto result = index >= 5 ? estimates :
            index == 1 ? beta : index == 3 ? owned.lightScope.field : allocated.field;
        enforce(result.length == p + 1, "Incorrect OLS coefficient count");
        foreach (i, b; result)
            enforce(fabs(b - (i ? 1.0 / i : 0.5)) <= 1e-9 * (p + 1), "Incorrect OLS coefficient");
    }

    alias functions = AliasSeq!(copy, workspace, gc, rc, custom, fitted!(OlsStorage.compact),
        fitted!(OlsStorage.standard), fitted!(OlsStorage.comprehensive), fitWorkspace, predict,
        coefficientErrors, coefficientCovariance, predictionBounds, summarized, individual, formatSummary,
        aliasedFit, aliasedPredict, leverageSolve, leverageReflectors, together, togetherGC, separate, score,
        influence, influenceGC, separateInfluence, influenceQR, recovery, recoveryQR,
        hcErrors, hcMatrix, hcGC, hcStored, hcSummary, hcIndividual, hcSummaryGC, hcSummaryStored,
        combination, combinationGC, combinationMatrix, combinationHC0, combinationHC3,
        combinationHC3Matrix, combinationStored);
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
    assert(a.length == 225 && b.length == 225);
    foreach (i, row; a) assert(row.value == b[i].value);
    assert(runAlgebra("ols", 1, 3, 5489, [], 1, 0, false, 5).length == 39);
    assertThrown!Exception(runAlgebra("ols", 1, 3, 5489, ["influence"], 1, 0, false, 5));
    auto limited = runAlgebra("ols", 3, 3, 5489, ["fitWorkspace", "predict"], 2, 1, false, 8);
    assert(limited.length == 4);
    auto inference = runAlgebra("ols", 2, 3, 5489, ["predictionIntervals"], 2, 0, true, 8);
    assert(inference.length == 2);
    auto reports = runAlgebra("ols", 2, 3, 5489, ["summary", "individual", "formatSummary"], 1, 0, false, 8);
    assert(reports.length == 3 && reports[0].value == reports[1].value && reports[2].value > 100);
    auto saturated = runAlgebra("ols", 1, 3, 5489, [], 1, 0, false, 4);
    assert(saturated.length == 14);
    foreach (name; ["leverage", "reflectorLeverage", "diagnostics", "diagnosticsGC", "separateDiagnostics", "press",
            "influence", "influenceGC", "separateInfluence", "influenceQR", "recovery", "recoveryQR",
            "hc3Errors", "hc3Covariance", "hc3CovarianceGC", "hc3CovarianceStored",
            "hc3Summary", "hc3Individual", "hc3SummaryGC", "hc3SummaryStored",
            "linearCombination", "linearCombinationGC", "linearCombinationMatrix", "hc0Combination",
            "hc3Combination", "hc3CombinationMatrix", "hc3CombinationStored"])
        assert(runAlgebra("ols", 2, 1, 5489, [name], 2, 1, true, 6).length == 2);
    assertThrown!Exception(runAlgebra("ols", 1, 3, 5489, ["press"], 1, 0, false, 4));
    foreach (name; ["aliasedFit", "aliasedPredict"])
        assert(runAlgebra("ols", 2, 1, 5489, [name], 2, 0, true, 3).length == 2);
    assertThrown!Exception(runAlgebra("ols", 1, 3, 5489, ["standardErrors"], 1, 0, false, 4));
}
