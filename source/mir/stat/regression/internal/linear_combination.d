/++
Transform coefficient weights into the independent QR coordinates of an OLS fit.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2027 Mir Stat Authors.
+/
module mir.stat.regression.internal.linear_combination;

import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.ols: restoreScale;
import mir.stat.regression.internal.inference: lower, power, solveContrast;
import mir.stat.regression.internal.dependencies: coordinate, satisfies;
import mir.stat.regression.internal.fit: PredictionSum;
import std.math: fabs, isFinite;
import std.algorithm.comparison: min, max;

private alias S = RegressionStatus;

package(mir.stat.regression):

struct Combination(F)
{
    F center;
    int base;
    F correction = 0;
    int correctionBase;
    bool identified;
    bool zero;
    // The first rank entries in workspace hold R11^-T d, scaled by 2^-shift.
    int shift;
}

S prepareCombination(M, V, T, F)(scope ref const M fit, scope ref V weights,
    scope T[] work, out Combination!F value)
{
    const k = fit.coefficientCount;
    const r = fit.rank;
    auto data = fit.values.lightScope.field;
    auto order = fit.order.lightScope.field;
    auto u = work[0 .. k];
    auto row = work[k .. 2*k];

    // Read computed weights once in the original coefficient order.
    value.zero = true;
    foreach (j; 0 .. k)
    {
        const v = weights[j];
        if (!isFinite(v)) return S.nonfiniteInput;
        row[j] = v;
        if (v) value.zero = false;
    }
    value.identified = true;
    if (value.zero)
    {
        value.center = 0;
        return S.success;
    }

    const constant = fit.hasIntercept ? F(row[0]) : F(0);
    PredictionSum!(F, true) sum;
    if (constant) sum.putProduct(F(fit.state.responseOrigin), constant, -power(fit.state.responseUnit));
    int peak = int.min, least = int.max;
    auto rt = lower(fit);
    if (r < k && !satisfies!false(fit, row))
    {
        value.identified = false;
        return S.success;
    }
    bool tiny;
    foreach (a, j; order[0 .. r])
    {
        int e;
        const weight = row[j];
        const d = coordinate!F(weight, constant, data[2*k+j], data[3*k+j], data[k+j], sum, e);
        row[j] = e;
        u[a] = cast(T) d;
        if (fabs(rt[a,a]) < T.min_normal / T.epsilon) tiny = true;
        if (!d) continue;
        peak = max(peak, e);
        least = min(least, e);
    }
    value.center = sum.scaledValue(fit.state.responseUnit, value.base);
    // A future null may cancel the entire rounded estimate. Subtract
    // it from the original accumulator before discarding the bins.
    // The remainder may be too small to share the estimate's scale.
    if (value.center)
    {
        sum.putScaled(-value.center, F(1), value.base - power(fit.state.responseUnit));
        value.correction = sum.scaledValue(fit.state.responseUnit, value.correctionBase);
    }

    // Leave headroom for division by a small pivot while keeping the
    // smallest input normal if possible. Reject any lossy rescaling.
    int shift = min(peak + (tiny ? T.mant_dig + 2 : 0), least - T.min_exp);
    shift = max(shift, peak - (T.max_exp - 2));
    foreach (a, j; order[0 .. r])
    {
        if (!u[a]) continue;
        const e = cast(int) row[j] - shift;
        const scaled = restoreScale(u[a], e);
        if (!scaled || !isFinite(scaled) || (fabs(scaled) <= T.min_normal &&
            restoreScale(scaled, -e) != u[a])) return S.numericalFailure;
        u[a] = scaled;
    }
    auto active = u[0 .. r];
    if (!solveContrast(rt, active, tiny || shift < peak)) return S.numericalFailure;
    foreach (v; active) if (!isFinite(v)) return S.numericalFailure;
    value.shift = shift;
    return S.success;
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols;
    import mir.ndslice.slice: sliced;
    double[8] rows = [1,2,3,4,1,2,3,4];
    double[4] y = [2,4,6,8];
    auto fit = ols(rows[].sliced(2,4), y[]);
    assert(fit.rank == 2);
    double[6] work;
    Combination!double v;
    foreach (scale; [0x1p-700, 1.0, -0x1p700])
    {
        double[3] weights = [0, scale, scale];
        assert(prepareCombination(fit, weights, work[], v) == S.success && v.identified);
        assert(fabs(restoreScale(v.center, v.base) / scale - 2) < 1e-13);
        foreach (j; 1 .. 3)
        {
            weights[j] = 0;
            assert(prepareCombination(fit, weights, work[], v) == S.success && !v.identified);
            weights[j] = scale;
        }
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols;
    import mir.ndslice.slice: sliced;
    const h = 0x1p52;
    double[8] rows = [h,h+1,h+2,h+3,h,h+1,h+2,h+3];
    double[4] y = [h+1,h+2,h+3,h+4];
    auto fit = ols(rows[].sliced(2,4), y[]);
    double[6] work;
    double[3] c = [1.5, 0, 0];
    Combination!double v;
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);
    assert(restoreScale(v.center, v.base) == 1.5);
    c[1] = 1;
    assert(prepareCombination(fit, c, work[], v) == S.success && !v.identified);
    c[2] = 1;
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);
    assert(restoreScale(v.center, v.base) == 2.5);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols, Intercept;
    import mir.ndslice.slice: sliced;
    // The rounded products cancel, but the exact inner product is -2^44.
    const d = 0x1p-28;
    double[6] x = [1,0,0,0,1,0];
    double[3] y = [0x1p100*(1+d), -0x1p100, 0];
    auto fit = ols!(Intercept.exclude)(x[].sliced(2,3), y[]);
    double[2] c = [1-d,1];
    double[4] work;
    Combination!double v;
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);
    assert(restoreScale(v.center, v.base) == -0x1p44);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols, Intercept;
    import mir.ndslice.slice: sliced;
    const h = 0x1p52;
    double[12] x = [h,h+5,h+6,h+3, h,h+5,h+6,h+3, 1,2,3,4];
    double[4] y = [1,2,3,4], c = [1,1,0,0];
    double[8] work;
    Combination!double v;
    auto fit = ols(x[].sliced(3,4), y[]);
    assert(prepareCombination(fit, c, work[], v) == S.success && !v.identified);
    c[2] = 1;
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);

    x[0 .. 8] = [1,2,3,4,3,6,9,12];
    fit = ols(x[0 .. 8].sliced(2,4), y[]);
    c[] = [h,1,0,0];
    assert(prepareCombination(fit, c, work[], v) == S.success && !v.identified);
    c[2] = 3;
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);
    x[0 .. 4] = 0.1;
    fit = ols(x[0 .. 4], y[]);
    c[0] = 3;
    c[1] = 3*x[0];
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);

    x[] = [0,1,0,1, 0,0,1,1, 0,1,1,2];
    fit = ols(x[].sliced(3,4), y[]);
    c[] = [1,2,3,5];
    assert(prepareCombination(fit, c, work[], v) == S.success && v.identified);
    x[0..8] = [1,0,0,0,0,1,0,0];
    auto axes = ols!(Intercept.exclude)(x[0 .. 8].sliced(2,4), y[]);
    c[] = [double.max, 0x1p-1074,0,0];
    assert(prepareCombination(axes, c, work[], v) == S.numericalFailure);

    // The dependency solve encounters a subnormal off-diagonal term
    // even though the final weights and solution have ordinary scale.
    x[] = [1,0,0,0, 0x1p-1070,1,0,0, 0x1p-1070,1,0,0];
    auto copies = ols!(Intercept.exclude)(x[].sliced(3,4), y[]);
    c[] = [0,1,1,0];
    assert(copies.rank == 2);
    assert(prepareCombination(copies, c, work[], v) == S.success && v.identified);
}
