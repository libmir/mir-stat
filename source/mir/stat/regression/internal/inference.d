/++
Classical inference from a retained OLS factorization.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.inference;

import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.ols: restoreScale;
import mir.stat.internal.linearAlgebra.triangular: triangularVectorInPlace;
import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
import mir.ndslice.slice: sliced;
import std.math: frexp, isFinite, sqrt;

package(mir.stat.regression):

enum Measure { covariance, errors, t, probability, confidence, mean, prediction, point, report }

bool validLevel(real level) @safe pure nothrow @nogc
{
    return level > 0 && level < 1;
}

// Use the lower tail so that a level close to one does not round the
// requested quantile to one. Evaluate only once per interval batch.
F criticalValue(F)(real level, size_t df, out int shift) @safe pure nothrow @nogc
{
    import mir.stat.distribution.students_t: studentsTInvCDF;
    if (level < 0.5L)
    {
        // Invert the central mass directly instead of subtracting two
        // nearly equal probabilities for a narrow interval.
        import mir.stat.distribution.beta: betaInvCDF;
        import mir.math.internal.log_beta: logBeta;
        import std.math: exp;
        const nu = F(df);
        if (level < sqrt(F.epsilon) / 2)
            return cast(F) frexp(level, shift) * (sqrt(nu) * exp(logBeta(F(0.5), nu / 2)) / 2);
        const z = betaInvCDF(cast(F) level, F(0.5), nu / 2);
        return sqrt(nu) * sqrt(z / (1 - z));
    }
    return -studentsTInvCDF(cast(F)((1 - level) / 2), F(df));
}

// Combine center and width before converting either to the output
// scale. Both may round to subnormals, or one may overflow on its own.
void bounds(T, F)(F center, int base, F width, int shift, out T lo, out T hi)
    @safe pure nothrow @nogc
{
    import std.math: ldexp;
    int a, b;
    const x = frexp(center, a);
    const w = frexp(width, b);
    a += base;
    b += shift;
    const common = !w || (x && a > b) ? a : b;
    const left = x ? ldexp(x, a - common) : F(0);
    const right = w ? ldexp(w, b - common) : F(0);
    lo = cast(T) restoreScale(left - right, common);
    hi = cast(T) restoreScale(left + right, common);
}

private F statistic(F)(F estimate, F se, int scale) @safe pure nothrow @nogc
{
    if (!se) return estimate ? (estimate < 0 ? -F.infinity : F.infinity) : F.nan;
    int exponent;
    return restoreScale(frexp(estimate, exponent) / se, exponent - scale);
}

// For |t| < 1/2 the central mass is less than half, so subtracting
// it is safe. Phobos can round 1 - x to one inside the complementary
// beta function when x = t² / (df + t²) is tiny. Use t² ~ F(1, df)
// to evaluate the small mass directly for both one-parameter tests.
F centralTestPValue(F)(F square, size_t df) @safe pure nothrow @nogc
{
    import mir.stat.distribution.f: fCDF;
    return 1 - fCDF(square, F(1), F(df));
}

// Predictor divisors are powers of two. Apply them after solving so a
// small divisor cannot overflow a right-hand side before cancellation.
private int power(T)(T unit) @safe pure nothrow @nogc
{
    int e;
    frexp(unit, e);
    return e - 1;
}

// The factor is stored by column. The lower triangle of this view is
// R transpose. In comprehensive fits the unused entries hold reflectors.
auto lower(M)(return scope ref const M model)
{
    const k = model.coefficientCount;
    const stride = (model.state.layout.vectors - 4*k) / k;
    return model.values.lightScope.field[4*k .. model.state.layout.vectors]
        .sliced(k, stride)[0 .. k, 0 .. k];
}

// Consume the scaled standard error before rounding to the output type.
// Classical and robust inference use the same estimates and tail handling.
struct CoefficientWriter(Measure what, F)
{
    static if (what == Measure.confidence)
    {
        F critical;
        int criticalShift;
    }

    void prepare(real level, size_t df) @safe pure nothrow @nogc
    {
        static if (what == Measure.confidence)
            critical = criticalValue!F(level, df, criticalShift);
    }

    void put(M, T)(scope ref const M model, scope T[] result, size_t i, F se, int shift) const
    {
        static if (what == Measure.errors)
            result[i] = cast(T) restoreScale(se, shift);
        else
        {
            const k = model.coefficientCount;
            const df = model.residualDegreesOfFreedom;
            auto data = model.values.lightScope.field;
            // A summary reuses the standard error for all three inference rows.
            static if (what == Measure.report)
                result[i] = cast(T) restoreScale(se, shift);
            // Use the coefficient before conversion back to its original
            // units. A subnormal estimate can still give an accurate test.
            const base = power(model.state.responseUnit) - power(data[3*k+i]);
            F estimate = data[k+i];
            if (model.hasIntercept && !i)
            {
                // Undo predictor shifts in the same order as the solver.
                import mir.math.sum: Summator, Summation;
                Summator!(F, Summation.kbn) constant;
                constant.put(F(model.state.responseOrigin) / model.state.responseUnit);
                constant.put(estimate);
                foreach (j; 1 .. k)
                    constant.put(-(F(data[2*k+j]) / data[3*k+j]) * data[k+j]);
                estimate = constant.sum;
            }
            static if (what == Measure.confidence)
                bounds(estimate, base, critical * se, shift + criticalShift,
                    result[i], result[k+i]);
            else
            {
                const scale = shift - base;
                const t = statistic(estimate, se, scale);
                static if (what == Measure.t) result[i] = cast(T) t;
                else
                {
                    static if (what == Measure.report)
                    {
                        result[k+i] = cast(T) t;
                        const index = 2*k + i;
                    }
                    else alias index = i;
                    import mir.stat.distribution.students_t: studentsTCCDF;
                    import std.math: fabs, PI;
                    if (fabs(t) < F(0.5))
                        result[index] = cast(T) centralTestPValue(t*t, df);
                    else if (df == 1 && fabs(t) > 1 / sqrt(F.epsilon) && se)
                    {
                        // A Cauchy tail can survive overflow of t.
                        int exp;
                        const f = frexp(fabs(estimate), exp);
                        result[index] = cast(T) restoreScale((2 / F(PI)) * se / f, scale - exp);
                    }
                    else if (df == 2 && fabs(t) > 1 / sqrt(F.min_normal))
                    {
                        // The two-sided tail is 1/t² to working precision.
                        // Squaring t first would overflow.
                        const inverse = 1 / t;
                        result[index] = cast(T)(inverse * inverse);
                    }
                    else
                    {
                        const probability = 2 * studentsTCCDF(fabs(t), F(df));
                        // Recover the final bit when the one-sided tail
                        // rounded to a subnormal before doubling.
                        import mir.stat.distribution.f: fCCDF;
                        result[index] = cast(T)(probability < F.min_normal && df > 2 ?
                            fCCDF(t*t, F(1), F(df)) : probability);
                    }
                }
            }
        }
    }
}

RegressionStatus coefficientsInto(Measure what, M, T)(scope ref const M model,
    scope T[] result, scope T[] work, real level = 0)
{
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
    static if (is(T == float)) alias F = double;
    else alias F = T;

    const k = model.coefficientCount;
    const df = model.residualDegreesOfFreedom;
    const r = model.rank;
    if (!df || !r)
    {
        result[] = T.nan;
        return RegressionStatus.success;
    }

    // Work in the independent block, scattering into original dimensions.
    // This also leaves omitted entries unavailable for a perfect fit.
    auto permutation = model.order.lightScope.field[0 .. r];
    if (r < k) result[] = T.nan;
    auto residual = model.state.residual;
    const sigma = F(residual.fraction) / sqrt(F(df));
    static if (what == Measure.covariance || what == Measure.errors)
        if (!sigma)
        {
            if (r == k) result[] = 0;
            else foreach (i; permutation)
            {
                static if (what == Measure.covariance)
                    foreach (j; permutation) result[i*k+j] = 0;
                else result[i] = 0;
            }
            return RegressionStatus.success;
        }
    static if (what != Measure.covariance)
    {
        CoefficientWriter!(what, F) writer;
        writer.prepare(level, df);
    }
    auto data = model.values.lightScope.field;
    auto rt = lower(model)[0 .. r, 0 .. r];
    // A tiny off-diagonal can become an ordinary covariance after
    // restoring the residual and predictor scales. Give both solves
    // room below one for subnormal products. Preserve overflow headroom
    // instead when a small rank tolerance admitted very small pivots.
    int lift;
    static if (what == Measure.covariance)
    {
        import std.math: fabs;
        lift = T.mant_dig + 4;
        foreach (j; 0 .. r)
            if (fabs(rt[j, j]) < T.epsilon) lift = 0;
    }
    const unit = restoreScale(T(1), lift);
    auto u = work[0 .. r];
    foreach (i; 0 .. k)
    {
        if (r < k && model.isAliased(i)) continue;
        int extra;
        F se = 0;
        if (sigma)
        {
            // Each row of the back-transformation is a contrast. The
            // intercept must undo the shifts of all original predictors.
            foreach (a, j; permutation)
                u[a] = i == j ? unit : i == 0 && model.hasIntercept ?
                    -data[2*k+j] / data[3*k+j] * unit : T(0);
            triangularVectorInPlace!(true, TrianglePolicy.lower)(rt, u.sliced);
            ScaledSquares!(F, true) ss;
            foreach (v; u) ss.put(v);
            const fraction = ss.frexpNorm(extra);
            if (!isFinite(fraction)) return RegressionStatus.numericalFailure;
            se = fraction * sigma;
        }
        const e = residual.exponent - power(data[3*k+i]) - lift;
        static if (what == Measure.covariance)
        {
            // R v = u gives the remaining entries of this covariance
            // row in pivot order. Only slopes remain after row zero.
            result[i*k+i] = cast(T) restoreScale(se * se, 2 * (e + extra));
            if (i + 1 == k) break;
            // With an explicit zero rank tolerance the second solve can
            // overflow even when the residual scale makes covariance small.
            const down = extra > T.max_exp / 2 - 2 ? extra : 0;
            if (down)
            {
                import std.math: ldexp;
                foreach (ref v; u) v = ldexp(v, -down);
            }
            triangularVectorInPlace!(true, TrianglePolicy.upper)(rt.universal.transposed, u.sliced);
            foreach (a, j; permutation)
            {
                if (j <= i) continue;
                const value = u[a];
                if (!isFinite(value)) return RegressionStatus.numericalFailure;
                int exponent;
                const fraction = frexp(F(value), exponent) * sigma * sigma;
                const shift = e + residual.exponent - power(data[3*k+j]) + exponent + down;
                result[i*k+j] = result[j*k+i] = cast(T) restoreScale(fraction, shift);
            }
        }
        else writer.put(model, result, i, se, e + extra);
    }
    return RegressionStatus.success;
}

// The transformed design is [R11 R12; 0 R22] in pivot order. After
// solving R11' u = z1, an estimable point satisfies R12' u = z2.
// Use a relative rounding allowance for the triangular solve and dot
// product, local to each dependency. The discarded column norm bounds
// its discrepancy at every training observation.
private bool estimable(F, R, T)(scope R rt, scope T[] u, size_t rank, int peak, scope T[] work)
{
    import mir.math.sum: Summator, Summation;
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
    import std.algorithm.comparison: max, min;
    import std.math: fabs;
    const rounding = F(16) * u.length * T.epsilon;
    bool weightsReady;
    foreach (j; rank .. u.length)
    {
        Summator!(F, Summation.kbn) sum;
        F magnitude = 0;
        ScaledSquares!(F, true) discarded;
        foreach (a; 0 .. rank)
        {
            const term = F(rt[j, a]) * u[a];
            sum.put(term);
            magnitude += fabs(term);
        }
        foreach (a; rank .. j + 1) discarded.put(rt[j, a]);
        const tail = discarded.norm;
        const error = fabs(sum.sum - u[j]);
        const bound = rounding * max(fabs(F(u[j])), magnitude) + restoreScale(tail, -peak);
        if (error <= bound) continue;

        // QR can leave roundoff in an otherwise zero entry of R12.
        // At a zero coordinate the dot product alone then understates
        // its uncertainty. Bound that error at the column's scale, using
        // only participating coordinates of u. Training rows have unit
        // leverage or less, so cap the allowance there for extrapolation.
        // Include the earlier coordinates that entered each triangular
        // equation, even when their contributions cancelled. Reuse the
        // row buffer only on a mismatch, once per observation.
        if (!weightsReady)
        {
            foreach (a; 0 .. rank)
            {
                work[a] = fabs(u[a]);
                foreach (b; 0 .. a)
                    if (rt[a, b]) work[a] = max(work[a], work[b]);
            }
            weightsReady = true;
        }
        F column = 0, weight = 0;
        foreach (a; 0 .. rank)
            if (rt[j, a])
            {
                column = max(column, fabs(F(rt[j, a])));
                weight = max(weight, F(work[a]));
            }
        const allowance = (rounding * column) * min(weight, restoreScale(F(1), -peak));
        if (!(error <= bound + allowance)) return false;
    }
    return true;
}

// Solve R11' u = z in pivot order. For a contrast spanning the subnormal
// range, reversing both axes lets us use the checked QR substitution
// without transposing or copying the retained factor.
bool solveContrast(R, T)(scope R rt, scope T[] active, bool scaled)
{
    const r = active.length;
    auto block = rt[0 .. r, 0 .. r];
    if (scaled)
    {
        import mir.ndslice.dynamic: reversed;
        import mir.ndslice.topology: universal;
        import mir.stat.internal.linearAlgebra.qr: scaledBackSubstitution;
        return scaledBackSubstitution(block.universal.reversed!(0, 1), active.sliced.universal.reversed);
    }
    if (r) triangularVectorInPlace!(true, TrianglePolicy.lower)(block, active.sliced);
    return true;
}

// Share the scaled solve between estimability and interval leverage.
// Full-rank point prediction bypasses this routine entirely.
RegressionStatus predictionsInto(Measure what, M, X, T)(scope ref const M fit,
    scope ref X input, scope T[] result, scope T[] work, real level)
{
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
    import std.math: ldexp;
    static if (is(T == float)) alias F = double;
    else alias F = T;

    enum point = what == Measure.point;
    const n = point ? result.length : result.length / 2;
    const k = fit.coefficientCount;
    const r = fit.rank;
    static if (!point)
    {
        const df = fit.residualDegreesOfFreedom;
        const residual = fit.state.residual;
        int criticalShift;
        const critical = df ? criticalValue!F(level, df, criticalShift) : F.nan;
        const sigma = df ? F(residual.fraction) / sqrt(F(df)) : F.nan;
    }
    auto data = fit.values.lightScope.field;
    auto permutation = fit.order.lightScope.field;
    auto rt = lower(fit);
    // A user-specified rank tolerance can admit pivots so small that
    // even a subnormal right-hand side affects the leverage.
    import std.math: fabs;
    bool tinyPivot;
    foreach (j; 0 .. r)
        if (fabs(rt[j, j]) < T.min_normal / T.epsilon) tinyPivot = true;
    auto row = work[0 .. k];
    auto u = work[k .. 2*k];
    foreach (i; 0 .. n)
    {
        F center;
        int base;
        auto status = fit.predictPoint!true(input, i, center, base, row);
        if (status != RegressionStatus.success) return status;
        const prediction = cast(T) restoreScale(center, base);
        static if (!point) if (r == k && (!df || !sigma))
        {
            if (!isFinite(prediction)) return RegressionStatus.numericalFailure;
            result[i] = result[n+i] = df ? prediction : T.nan;
            continue;
        }
        if (fit.hasIntercept) row[0] = 1;
        // A zero training column (including a shifted constant) imposes
        // an exact constraint. Check before a common scale can erase a
        // tiny nonzero value relative to an unrelated large predictor.
        if (r < k)
        {
            bool mismatch;
            foreach (a; r .. k)
            {
                const j = permutation[a];
                if (row[j] == data[2*k+j]) continue;
                size_t b;
                while (b <= a && !rt[a, b]) ++b;
                if (b > a) { mismatch = true; break; }
            }
            if (mismatch)
            {
                result[i] = T.nan;
                static if (!point) result[n+i] = T.nan;
                continue;
            }
        }

        // A prediction can be finite even when a predictor divided by
        // its training unit overflows. Reuse the consumed row for powers
        // of two and put the whole right-hand side on a common scale.
        int peak = what == Measure.prediction && r == k ? 0 : int.min;
        foreach (a, j; permutation)
        {
            F delta = F(row[j]) - data[2*k+j];
            int extra;
            if (!isFinite(delta))
            {
                delta = F(row[j]) / 2 - F(data[2*k+j]) / 2;
                extra = 1;
            }
            int exponent;
            u[a] = cast(T) frexp(delta, exponent);
            exponent += extra - power(data[3*k+j]);
            row[j] = exponent;
            if (delta && exponent > peak) peak = exponent;
        }
        if (peak == int.min) peak = 0;
        int retry = peak;
        bool subnormal;
        if (tinyPivot || r < k)
        {
            import std.algorithm.comparison: min;
            // Preserve each coordinate of a dependency even beside an
            // unrelated huge predictor. Also allow for subnormal pivots.
            if (tinyPivot) retry += T.mant_dig;
            foreach (a, j; permutation)
                if (u[a]) retry = min(retry, cast(int) row[j] - T.min_exp);
            if (peak - retry > T.max_exp)
            {
                // A deficient model needs the contrast even for a point
                // prediction. Use all available headroom and verify that
                // any subnormal coordinates survive the scaling exactly.
                if (r == k) return RegressionStatus.numericalFailure;
                subnormal = true;
                retry = peak - T.max_exp;
            }
            peak = min(tinyPivot ? peak - T.mant_dig : peak, retry);
        }
        if (subnormal)
        {
            foreach (a, j; permutation)
            {
                if (!u[a]) continue;
                const shift = cast(int) row[j] - peak;
                const scaled = restoreScale(u[a], shift);
                if (!scaled || ldexp(scaled, -shift) != u[a])
                    return RegressionStatus.numericalFailure;
                u[a] = scaled;
            }
        }
        else foreach (a, j; permutation)
            if (u[a]) u[a] = ldexp(u[a], cast(int) row[j] - peak);
        if (retry > peak) row[] = u[];
        auto active = u[0 .. r];
        if (!solveContrast(rt, active, subnormal)) return RegressionStatus.numericalFailure;
        // The quotient at a tiny pivot may overflow even when the
        // residual scale makes the final interval small. Retry from the
        // saved contrast with extra headroom, without rereading input.
        if (retry > peak)
            foreach (v; u)
                if (!isFinite(v))
                {
                    foreach (a, value; row) u[a] = ldexp(value, peak - retry);
                    peak = retry;
                    solveContrast(rt, active, false);
                    break;
                }
        if (r < k)
        {
            foreach (v; active) if (!isFinite(v)) return RegressionStatus.numericalFailure;
            if (!estimable!F(rt, u, r, peak, row))
            {
                result[i] = T.nan;
                static if (!point) result[n+i] = T.nan;
                continue;
            }
        }
        if (!isFinite(prediction)) return RegressionStatus.numericalFailure;
        static if (point) result[i] = prediction;
        else
        {
            if (!df || !sigma)
            {
                result[i] = result[n+i] = df ? prediction : T.nan;
                continue;
            }
            ScaledSquares!(F, true) ss;
            static if (what == Measure.prediction)
            {
                // An individual observation adds one variance unit. Delay
                // this change of scale until after checking estimability.
                if (peak < 0 && r < k)
                {
                    foreach (ref v; active) v = restoreScale(v, peak);
                    peak = 0;
                }
                ss.put(restoreScale(F(1), -peak));
            }
            foreach (v; active) ss.put(v);
            int shift;
            const fraction = ss.frexpNorm(shift);
            if (!isFinite(fraction)) return RegressionStatus.numericalFailure;
            const width = critical * sigma * fraction;
            bounds(center, base, width, residual.exponent + shift + peak + criticalShift,
                result[i], result[n+i]);
        }
    }
    return RegressionStatus.success;
}
