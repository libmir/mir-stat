/++
Transform coefficient weights into the independent QR coordinates of an OLS fit.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2027 Mir Stat Authors.
+/
module mir.stat.regression.internal.linear_combination;

import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.ols: restoreScale;
import mir.stat.regression.internal.inference: lower, power, estimable, solveContrast;
import mir.stat.regression.internal.fit: PredictionSum;
import std.math: fabs, frexp, isFinite;
import std.algorithm.comparison: min, max;

private alias S = RegressionStatus;

// Dekker product error for two normalized fractions. Neither the
// splitting multiplication nor the low product approaches range limits.
private F productError(F)(F a, F b, F product) @safe pure nothrow @nogc
{
    enum F splitter = 2.0L ^^ ((F.mant_dig + 1) / 2) + 1;
    const x = splitter * a;
    const y = splitter * b;
    const ah = x - (x - a), al = a - ah;
    const bh = y - (y - b), bl = b - bh;
    return (((ah * bh - product) + ah * bl) + al * bh) + al * bl;
}

// A weighted origin can cancel a term of the same magnitude. Keep
// the product's low part as a separate contribution until summation.
private void addProduct(F)(ref PredictionSum!(F, true) sum, F x, F y, int shift)
    @safe pure nothrow @nogc
{
    if (!x || !y) return;
    int a, b;
    const h = frexp(x, a), k = frexp(y, b);
    const product = h*k;
    sum.putScaled(product, F(1), shift+a+b);
    sum.putScaled(productError(h, k, product), F(1), shift+a+b);
}

// Return (weight - constant * origin) / unit as a signed fraction
// and exponent. Add its contribution to the estimate before narrowing.
private F coordinate(F)(F weight, F constant, F origin, F unit, F beta,
    ref PredictionSum!(F, true) sum, out int exponent) @safe pure nothrow @nogc
{
    int a;
    const w = frexp(weight, a);
    const scale = power(unit);
    if (!constant || !origin)
    {
        addProduct(sum, weight, beta, -scale);
        exponent = a - scale;
        return w;
    }
    int b, c;
    const h = frexp(constant, b);
    const x = frexp(origin, c);
    const product = h*x;
    const e = b+c;
    const common = weight ? max(a, e) : e;
    F delta = restoreScale(w, a-common) - restoreScale(product, e-common);
    const tail = productError(h, x, product);
    delta -= restoreScale(tail, e-common);
    // The larger term may cancel another coefficient, exposing
    // a small weight lost by subtracting the offset first.
    addProduct(sum, weight, beta, -scale);
    addProduct(sum, -product, beta, e-scale);
    addProduct(sum, -tail, beta, e-scale);
    int d;
    const fraction = frexp(delta, d);
    exponent = common + d - scale;
    return fraction;
}

// Compare two coordinates after column scaling without overflowing
// either one. Normalized copies can differ by a nonbinary factor.
private bool proportional(T)(T w, T v, int base, T ratio, T tolerance)
{
    if (!w || !v) return w == v;
    int a, b, c;
    const lhs = frexp(w, a);
    const rhs = frexp(frexp(v, b) * ratio, c);
    const gap = b + c - a - base;
    return gap >= -1 && gap <= 1 && fabs(lhs - restoreScale(rhs, gap)) <= tolerance;
}

// Compare proportional predictors before subtracting a common intercept
// offset. Otherwise a large intercept weight can mask inconsistent slopes.
// Use the column scale to ignore QR noise below the last significant entry.
private bool consistentCopies(R, P, T)(scope R rt, scope P order, size_t rank,
    scope const(T)[] data, scope const(T)[] weights)
{
    const k = weights.length;
    const tolerance = T(16) * k * T.epsilon;
    foreach (j; rank .. k)
    {
        const col = order[j];
        T scale = 0;
        foreach (b; 0 .. rank) scale = max(scale, fabs(rt[j,b]));
        size_t end = rank;
        while (end && fabs(rt[j, end-1]) <= tolerance * scale) --end;
        if (end <= 1) continue;
        const i = end - 1, other = order[i];
        T ratio = rt[j,i] / rt[i,i];
        if (!isFinite(ratio) || !ratio) continue;
        bool copy = true;
        foreach (b; 0 .. end)
            if (fabs(rt[j,b] - ratio * rt[i,b]) > tolerance * scale)
            {
                copy = false;
                break;
            }
        if (!copy) continue;
        const base = power(data[3*k+other]) - power(data[3*k+col]);
        // Distinguish exact duplicates from equal slopes separated by
        // a small but representable offset at a large common origin.
        const binary = fabs(fabs(ratio) - 1) <= tolerance;
        if (binary) ratio = ratio < 0 ? -1 : 1;
        const bound = binary ? T(0) : tolerance;
        if (!proportional(data[2*k+col], data[2*k+other], base, ratio, bound)) continue;
        if (!proportional(weights[col], weights[other], base, ratio, bound)) return false;
    }
    return true;
}

package(mir.stat.regression):

struct Combination(F)
{
    F center;
    int base;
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
    if (constant) addProduct(sum, F(fit.state.responseOrigin), constant, -power(fit.state.responseUnit));
    int peak = int.min, least = int.max;
    auto rt = lower(fit);
    if (constant && r < k && !consistentCopies(rt, order, r, data, row))
    {
        value.identified = false;
        return S.success;
    }
    bool tiny;
    foreach (a, j; order)
    {
        int e;
        const weight = row[j];
        const d = coordinate!F(weight, constant, data[2*k+j], data[3*k+j], data[k+j], sum, e);
        row[j] = e;
        u[a] = cast(T) d;
        if (a < r && fabs(rt[a,a]) < T.min_normal / T.epsilon) tiny = true;
        if (!d) continue;
        if (a >= r)
        {
            // A zero design column requires an exactly zero weight.
            size_t b;
            while (b <= a && !rt[a,b]) ++b;
            if (b > a)
            {
                // An exactly constant predictor can be multiplied by
                // a nonbinary weight only to working precision.
                if (weight && weight == cast(T)(constant * data[2*k+j]))
                {
                    u[a] = 0;
                    continue;
                }
                value.identified = false;
                return S.success;
            }
        }
        peak = max(peak, e);
        least = min(least, e);
    }
    value.center = sum.scaledValue(fit.state.responseUnit, value.base);

    // Leave headroom for division by a small pivot while keeping the
    // smallest input normal if possible. Reject any lossy rescaling.
    int shift = min(peak + (tiny ? T.mant_dig + 2 : 0), least - T.min_exp);
    shift = max(shift, peak - (T.max_exp - 2));
    foreach (a, j; order)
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
    if (r < k) value.identified = estimable!(F, true)(rt, u, r, shift, row);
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
}
