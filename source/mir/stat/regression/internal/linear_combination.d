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

// Return w*(hi-lo) in fraction/exponent form. The difference may
// overflow, as may the product even when the difference is small.
private F weightedSpan(F)(F w, F lo, F hi, out int exponent)
{
    int a, b, c;
    frexp(max(fabs(lo), fabs(hi)), a);
    const span = restoreScale(hi, -a) - restoreScale(lo, -a);
    const fraction = frexp(frexp(w, b) * span, c);
    exponent = a + b + c;
    return fraction;
}

// The endpoints of two affinely dependent predictors are paired in
// slope order. Eliminate the slope without dividing by either range:
// wb*(a1-a0) = wa*(b1-b0) + constant*(a1*b0-a0*b1).
// Compute the determinant before choosing a tolerance. The original
// offsets can dwarf all three terms, including a nonzero determinant.
private bool affine(F)(F a0, F a1, F b0, F b1, F wa, F wb, F constant,
    int columnScale, F tolerance)
{
    int p, q, r;
    const left = weightedSpan(wb, a0, a1, p);
    const right = weightedSpan(wa, b0, b1, q);
    F offset = 0;
    if (constant)
    {
        PredictionSum!(F, true) determinant;
        addProduct(determinant, a1, b0, 0);
        addProduct(determinant, -a0, b1, 0);
        int e, f, g;
        const value = determinant.scaledValue(1, e);
        // Decimal multiples can differ by a rounding error at the
        // endpoints. Permit a zero offset at the scale of the *shifted*
        // columns, but still require the slope weights to agree locally.
        if (value && fabs(restoreScale(value, e-columnScale)) <= tolerance)
        {
            const common = !right || (left && p > q) ? p : q;
            if (fabs(restoreScale(left, p-common) - restoreScale(right, q-common)) <= tolerance)
                return true;
        }
        offset = frexp(frexp(constant, f) * value, g);
        r = e + f + g;
    }
    if (!left && !right && !offset) return true;
    const common = max(left ? p : int.min, right ? q : int.min, offset ? r : int.min);
    return fabs(restoreScale(left, p-common) - restoreScale(right, q-common)
        - restoreScale(offset, r-common)) <= tolerance;
}

// R11 d = R12[:,j] expresses one omitted predictor in terms of the
// active predictors. Test only the weights that enter this relation.
// The separate R12' u test below still checks the complete QR equation.
private bool consistentDependencies(F, R, P, T)(scope R rt, scope P order, size_t rank,
    scope const(T)[] data, scope const(T)[] weights, size_t first, size_t extrema, scope T[] scratch)
{
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;
    import mir.stat.internal.linearAlgebra.qr: needsScaledSolve, scaledBackSubstitution;
    import mir.stat.internal.linearAlgebra.triangular: triangularVectorInPlace;
    import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
    import std.math: sqrt;

    const k = weights.length;
    bool inRange;
    if (first && rank > 2 && weights[0])
    {
        size_t j = 1;
        for (; j < k; ++j)
        {
            const x = weights[j] / weights[0];
            const b = extrema + 2*(j-1);
            if (x < data[b] || x > data[b+1]) break;
        }
        inRange = j == k;
    }
    const tolerance = T(16) * k * T.epsilon;
    // Distinguish roundoff in a single coefficient from the larger
    // allowance for an entire dot product. A small but resolved second
    // slope invalidates the two-endpoint formula for a single slope.
    const noise = 2 * sqrt(T(k)) * T.epsilon;
    auto d = scratch[0 .. rank];
    auto upper = rt[0 .. rank, 0 .. rank].universal.transposed;
    foreach (j; rank .. k)
    {
        const col = order[j];
        foreach (i; 0 .. rank) d[i] = rt[j,i];
        // This supplementary check must not impose a narrower exponent
        // range on a fit than the scaled contrast solve itself.
        if (needsScaledSolve(upper, d.sliced))
        {
            if (!scaledBackSubstitution(upper, d.sliced)) continue;
        }
        else triangularVectorInPlace!(true, TrianglePolicy.upper)(upper, d.sliced);
        size_t count, active;
        bool weak;
        foreach (i; first .. rank)
        {
            if (fabs(d[i]) <= noise)
            {
                // Below one unit roundoff a slope on a normalized
                // predictor is indistinguishable from a zero term.
                if (fabs(d[i]) >= T.epsilon/2 && weights[order[i]]) weak = true;
                d[i] = 0;
            }
            else { ++count; active = i; }
        }
        if (!count) continue;
        if (count > 1)
        {
            scratch[rank] = -1;
            if (!consistentSlopes!F(scratch[0 .. rank+1], order, col, data, weights, first, tolerance, noise))
                return false;
            continue;
        }
        const other = order[active];
        const ratio = d[active];
        if (first)
        {
            const a = extrema + 2*(other-1), b = extrema + 2*(col-1);
            // An unresolved slope may account for the entire weight at
            // an endpoint of a near pair. In the training ranges, leave
            // such rows to the complete QR equation. Still enforce exact
            // copies, even when an unrelated weight is very large.
            if (inRange && weak && (data[a] != data[b] || data[a+1] != data[b+1])) continue;
            const reverse = size_t(ratio < 0);
            const scalePower = power(data[3*k+other]) + power(data[3*k+col]);
            if (!affine!F(data[a], data[a+1], data[b+reverse], data[b+1-reverse],
                weights[other], weights[col], weights[0], scalePower, tolerance)) return false;
            continue;
        }
        const base = power(data[3*k+other]) - power(data[3*k+col]);
        if (!proportional(weights[col], weights[other], base, ratio, tolerance)) return false;
    }
    return true;
}

// integerScale bounds all arguments to fit in a signed long.
// std.math.round is impure on DMD.
private F nearest(F)(F v)
{
    return cast(long)(v + (v < 0 ? F(-0.5) : F(0.5)));
}

// With x3 = x1 + x2, a few ulps in either slope times a large origin
// can obscure a unit offset. Look for a common denominator in scaled
// units using continued fractions. Distinct fractions with denominators
// at most q are separated by at least 1/(q*q). Stop when the QR allowance
// could cover two such fractions, and propagate the uncertainty instead.
private F integerScale(F, T)(scope const(T)[] slopes, F largest, T tolerance)
{
    import std.math: sqrt;
    const limit = min(sqrt(F(0.5) / tolerance / largest), F(0x1p62) / largest);
    if (limit < 1) return 0;
    F scale = 1;
    foreach (v; slopes)
    {
        // Find a multiple of the current common denominator that also
        // represents this slope. The convergent denominators increase.
        const ratio = fabs(F(v)) * scale;
        F x = ratio, prev = 0, q = 1;
        while (fabs(ratio*q - nearest(ratio*q)) > tolerance * ratio*q)
        {
            const fraction = x - cast(long) x;
            if (!fraction || fraction * limit < scale) return 0;
            x = 1 / fraction;
            const next = cast(long) x * q + prev;
            if (next * scale > limit) return 0;
            prev = q;
            q = next;
        }
        scale *= q;
    }
    return scale;
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    const tolerance = 64*double.epsilon;
    double[3] slopes = [-32.0/37, 1.0/6, -1];
    assert(integerScale!double(slopes[], 1.0, tolerance) == 222);
    slopes[1] = 0x1p-32;
    assert(!integerScale!double(slopes[], 1.0, tolerance));
    slopes[1] = 0x1p50;
    assert(!integerScale!double(slopes[], slopes[1], tolerance));
}

// Include the omitted predictor with coefficient -1. Undo the shifts
// separately from the weights, so even a large intercept weight cannot
// mask a mismatch on slopes whose offsets cancel.
private bool consistentSlopes(F, P, T)(scope T[] d, scope P order, size_t col,
    scope const(T)[] data, scope const(T)[] weights, size_t first, T tolerance, T noise)
{
    import mir.math.sum: Summator, Summation;
    const k = weights.length;
    const constant = first ? weights[0] : T(0);
    F largest = 1;
    int peak = int.min;
    F smallestOrigin = F.max, largestOrigin = 0;
    foreach (i; first .. d.length)
    {
        if (!d[i]) continue;
        const j = i+1 == d.length ? col : order[i];
        largest = max(largest, fabs(F(d[i])));
        const origin = fabs(F(data[2*k+j]) / data[3*k+j]);
        smallestOrigin = min(smallestOrigin, origin);
        largestOrigin = max(largestOrigin, origin);
        if (weights[j]) peak = max(peak, power(weights[j]) - power(data[3*k+j]));
    }
    F offset = 0, uncertainty = 0;
    if (constant)
    {
        // The original intercept of a dependency is d[0] minus the
        // signed sum of scaled origins. Keep product errors through
        // cancellation, then compare on the scale of the weights.
        // Only use an integer relation when *every* contributing
        // predictor is on a sufficiently coarse grid. An unshifted
        // column can resolve small departures from integer slopes that
        // become significant when multiplied by another column's origin.
        F scale = smallestOrigin ? integerScale!F(d[first .. $], largest, tolerance) : 0;
        if (smallestOrigin*T.epsilon/2 <= tolerance * largest * scale) scale = 0;
        PredictionSum!(F, true) sum;
        addProduct(sum, F(d[0]), scale ? scale : F(1), 0);
        foreach (i; first .. d.length)
        {
            if (!d[i]) continue;
            const j = i+1 == d.length ? col : order[i];
            const origin = F(data[2*k+j]) / data[3*k+j];
            addProduct(sum, -origin, scale ? nearest(F(d[i]) * scale) : F(d[i]), 0);
        }
        int exponent;
        const fraction = sum.scaledValue(1, exponent);
        offset = restoreScale(fraction, exponent) / (scale ? scale : F(1));
        if (!isFinite(offset)) return true;
        if (fabs(offset) <= tolerance * largest) offset = 0;
        offset /= largest;
        if (!scale) uncertainty = noise * largestOrigin;
        if (uncertainty) peak = max(peak, power(constant) + power(uncertainty));
        if (offset) peak = max(peak, power(constant) + power(offset));
    }
    if (peak == int.min) return true;
    Summator!(F, Summation.kbn) sum;
    if (offset) sum.put(restoreScale(F(constant), -peak) * offset);
    foreach (i; first .. d.length)
    {
        if (!d[i]) continue;
        const j = i+1 == d.length ? col : order[i];
        sum.put((F(d[i]) / largest) * restoreScale(F(weights[j]), -peak-power(data[3*k+j])));
    }
    const allowance = uncertainty ? fabs(restoreScale(F(constant), -peak) * uncertainty) : 0;
    return fabs(sum.sum) <= tolerance + allowance;
}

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
    if (constant) addProduct(sum, F(fit.state.responseOrigin), constant, -power(fit.state.responseUnit));
    int peak = int.min, least = int.max;
    auto rt = lower(fit);
    if (r < k && !consistentDependencies!F(rt, order, r, data, row, fit.hasIntercept,
        fit.state.layout.extrema, u))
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

    // The dependency solve encounters a subnormal off-diagonal term
    // even though the final weights and solution have ordinary scale.
    x[] = [1,0,0,0, 0x1p-1070,1,0,0, 0x1p-1070,1,0,0];
    auto copies = ols!(Intercept.exclude)(x[].sliced(3,4), y[]);
    c[] = [0,1,1,0];
    assert(copies.rank == 2);
    assert(prepareCombination(copies, c, work[], v) == S.success && v.identified);
}
