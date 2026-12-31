/++
Scaled leave-one-out residual norms for the fitted OLS subspace.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.influence;

import mir.math.sum: Summator, Summation;
import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.diagnostics: readRow, tinyPivot;
import mir.stat.regression.internal.fit: OlsNorm;
import mir.stat.regression.internal.inference: lower, solveContrast;
import mir.stat.regression.internal.ols: restoreScale;
import std.math: fabs, frexp, sqrt;

private alias Sum(F) = Summator!(F, Summation.kbn);

// Remove the exceptional observation before choosing units. With an
// intercept, shift a cluster of nearby responses by an exact difference.
private void units(T, Y, F)(scope ref Y y, size_t i, bool intercept, out F origin, out int exponent)
{
    import std.algorithm.comparison: min, max;
    F lo = F.infinity, hi = -F.infinity, smallest = F.infinity;
    foreach (j; 0 .. y.length)
        if (j != i)
        {
            const v = F(y[j]);
            lo = min(lo, v);
            hi = max(hi, v);
            if (v) smallest = min(smallest, fabs(v));
        }
    origin = intercept && ((lo > 0 && lo >= hi / 2) || (hi < 0 && hi <= lo / 2)) ? lo : 0;
    frexp(max(fabs(lo - origin), fabs(hi - origin)), exponent);
    if (exponent > 0 && !origin)
    {
        // As in OLS preparation, keep tiny observations representable.
        int low;
        frexp(smallest, low);
        exponent = min(exponent, max(0, low - (T.min_exp - 1)));
    }
}

// In the trailing coordinates of Q' the only remaining direction to
// project out is the indicator for observation i. Its response is free.
private RegressionStatus orthogonal(M, T, F)(scope ref const M fit,
    size_t i, scope T[] work, out OlsNorm!F norm)
{
    import mir.ndslice.slice: sliced;
    import mir.stat.internal.linearAlgebra.qr: qrView, tryQrApplyInPlace;
    auto y = fit.response.lightScope;
    const n = y.length;
    auto w = work[0 .. n];
    auto b = work[n .. 2*n];
    F origin;
    int shift;
    units!T(y, i, fit.hasIntercept, origin, shift);
    foreach (j; 0 .. n)
        b[j] = j == i ? 0 : cast(T) restoreScale(F(y[j]) - origin, -shift);
    w[] = 0;
    w[i] = 1;
    const r = fit.rank;
    auto factor = qrView(fit.factorStorage.lightScope, fit.reflectorWeights.lightScope).leading(r);
    if (!tryQrApplyInPlace!true(factor, w.sliced) || !tryQrApplyInPlace!true(factor, b.sliced))
        return RegressionStatus.numericalFailure;
    ScaledSquares!(F, true) direction, residual;
    foreach (v; w[r .. $]) direction.put(v);
    const length = direction.norm;
    if (!length)
    {
        norm.fraction = F.nan;
        return RegressionStatus.success;
    }
    Sum!F dot;
    foreach (j; r .. n) dot.put(b[j] * (w[j] / length));
    foreach (j; r .. n) residual.put(b[j] - dot.sum * (w[j] / length));
    norm.fraction = residual.frexpNorm(norm.exponent);
    norm.exponent += shift;
    return RegressionStatus.success;
}

private RegressionStatus coordinates(M, X, R, T)(scope ref const M fit,
    scope ref X x, size_t j, scope R rt, scope T[] u, bool tiny)
{
    auto status = readRow(fit, x, j, u);
    if (status != RegressionStatus.success) return status;
    return solveContrast(rt, u, tiny)
        ? RegressionStatus.success : RegressionStatus.numericalFailure;
}

// With one nonconstant direction, project directly onto the surviving
// entries. Subtracting both the original projection and the indicator
// correction can leave a spurious residual of order (x_small/x_large)².
private RegressionStatus singlePredictor(M, X, Y, T, F)(scope ref const M fit,
    scope ref X x, scope ref Y y, size_t i, scope T[] work, out OlsNorm!F norm)
{
    import mir.stat.regression.internal.fit: PredictionSum;
    const n = fit.observations;
    auto row = work[0 .. 1];
    // A power of two preserves equal entries exactly. Normalizing
    // twice by a rounded Euclidean norm can introduce a residual
    // even when all nonzero predictor entries fit exactly.
    F largest = 0;
    foreach (j; 0 .. n)
    {
        if (j == i) continue;
        auto status = readRow(fit, x, j, row);
        if (status != RegressionStatus.success) return status;
        if (fabs(row[0]) > largest) largest = fabs(row[0]);
    }
    int scale;
    frexp(largest, scale);
    --scale;
    Sum!F xx;
    PredictionSum!F xy;
    foreach (j; 0 .. n)
    {
        if (j == i) continue;
        auto status = readRow(fit, x, j, row);
        if (status != RegressionStatus.success) return status;
        const v = restoreScale(F(row[0]), -scale);
        xx.put(v * v);
        xy.put(v, 0, 1, y[j]);
    }
    int shift;
    const slope = xy.scaledValue(1, shift) / xx.sum;
    ScaledSquares!(F, true) residual;
    foreach (j; 0 .. n)
    {
        if (j == i) continue;
        auto status = readRow(fit, x, j, row);
        if (status != RegressionStatus.success) return status;
        int power;
        const fraction = frexp(F(row[0]), power);
        residual.put(F(y[j]) - restoreScale(fraction * slope, power - scale + shift));
    }
    norm.fraction = residual.frexpNorm(norm.exponent);
    return RegressionStatus.success;
}

private void accumulate(T, F)(scope T[] high, scope T[] low, scope T[] row, F value)
{
    foreach (a, v; row)
    {
        const term = F(v) * value;
        const next = cast(T) (high[a] + term);
        low[a] += cast(T) (fabs(high[a]) >= fabs(term)
            ? (high[a] - next) + term : (term - next) + high[a]);
        high[a] = next;
    }
}

private F dot(F, T)(scope T[] x, scope T[] y)
{
    Sum!F sum;
    foreach (j, v; x) sum.put(F(v) * y[j]);
    return sum.sum;
}

// Let B be the retained orthonormal basis without row i and Z the
// corresponding transformed design. The vector w = B u_i = Z R^-1 u_i
// is tiny at high leverage. Form it in design coordinates, where a
// dominant predictor can be small on every remaining row. Remove any
// leakage into the other directions with (I - B B') w = h_i w.
// Only the direction matters, so the caller normalizes it separately.
private RegressionStatus refineDirection(M, X, R, T, F)(scope ref const M fit,
    scope ref X x, size_t i, scope R rt, const F root, scope T[] weights,
    scope T[] row, scope T[] high, scope T[] low, bool tiny)
{
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: universal;
    import mir.stat.internal.linearAlgebra.qr: scaledBackSubstitution;
    const r = weights.length;
    auto upper = rt[0 .. r, 0 .. r].universal.transposed;
    if (!scaledBackSubstitution(upper, weights.sliced)) return RegressionStatus.numericalFailure;
    high[] = 0;
    low[] = 0;
    foreach (j; 0 .. fit.observations)
    {
        if (j == i) continue;
        auto status = readRow(fit, x, j, row);
        if (status != RegressionStatus.success) return status;
        const w = dot!F(row, weights) / root;
        if (!solveContrast(rt, row, tiny)) return RegressionStatus.numericalFailure;
        accumulate(high, low, row, w);
    }
    foreach (a; 0 .. r) high[a] = cast(T) ((F(high[a]) + low[a]) * root);
    if (!scaledBackSubstitution(upper, high.sliced)) return RegressionStatus.numericalFailure;
    foreach (a; 0 .. r) weights[a] -= high[a];
    return RegressionStatus.success;
}

// For high leverage, project onto B B' plus its missing component
// h_i q q' / (q' q), where q is the refined direction above. At
// ordinary leverage use q = B u_i / sqrt(1-h_i), so q'q = h_i.
// Either the original response or the full-model residuals have
// the same projection error on the surviving rows.
private RegressionStatus projected(M, X, Y, T, F)(scope ref const M fit,
    scope ref X x, scope ref Y y, size_t i, bool refine, scope T[] work, ref Deletion!F result)
{
    import std.math: isFinite;
    const r = fit.rank;
    auto weights = work[0 .. r];
    auto row = work[r .. 2*r];
    auto b = work[2*r .. 3*r];
    auto low = work[3*r .. 4*r];
    auto rt = lower(fit);
    const tiny = tinyPivot(rt, r);
    const root = result.root;
    auto status = coordinates(fit, x, i, rt, weights, tiny);
    if (status != RegressionStatus.success) return status;
    if (refine)
    {
        status = refineDirection(fit, x, i, rt, root, weights, row, b, low, tiny);
        if (status != RegressionStatus.success) return status;
    }

    auto errors = fit.residuals.lightScope;
    const base = fit.state.residual.exponent;
    static if (is(Y == typeof(null)))
    {
        alias response = errors;
        const shift = base;
        const origin = F(0);
    }
    else
    {
        alias response = y;
        F origin;
        int shift;
        units!T(y, i, fit.hasIntercept, origin, shift);
    }
    b[] = 0;
    low[] = 0;
    Sum!F qq, qy, qe;
    ScaledSquares!(F, true) residual;
    F correction;
    foreach (pass; 0 .. 2)
    {
        foreach (j; 0 .. fit.observations)
        {
            if (j == i) continue;
            status = readRow(fit, x, j, row);
            if (status != RegressionStatus.success) return status;
            // Refined weights act on the design, ordinary ones on B.
            F q;
            if (refine) q = dot!F(row, weights) / root;
            if (!solveContrast(rt, row, tiny)) return RegressionStatus.numericalFailure;
            if (!refine) q = dot!F(row, weights) / root;
            const v = restoreScale(F(response[j]) - origin, -shift);
            if (!pass)
            {
                if (refine)
                {
                    qq.put(q * q);
                    qe.put(q * restoreScale(F(errors[j]), -base));
                }
                qy.put(q * v);
                accumulate(b, low, row, v);
            }
            else
            {
                Sum!F value;
                value.put(v);
                value.put(-q * correction);
                // Split h = 1 - root². Rounding it to one first can
                // leave a spurious term from B B' in a near-exact fit.
                if (refine) value.put(q * correction * result.root * result.root);
                foreach (a, u; row)
                {
                    value.put(-F(u) * b[a]);
                    value.put(-F(u) * low[a]);
                }
                residual.put(value.sum);
            }
        }
        if (pass) break;
        correction = qy.sum;
        if (refine)
        {
            // The ratio of surviving to omitted direction lengths is
            // sqrt((1-h)/h). Use orthogonality to recover the residual
            // at i instead of dividing its rounded value by a tiny root.
            status = readRow(fit, x, i, row);
            if (status != RegressionStatus.success) return status;
            const omitted = dot!F(row, weights);
            const length = sqrt(qq.sum);
            const ratio = root * length / omitted;
            if (!(ratio > 0) || !isFinite(ratio)) return RegressionStatus.numericalFailure;
            const h = 1 / (1 + ratio * ratio);
            result.root = ratio * sqrt(h);
            result.e = -ratio * (qe.sum / length);
            result.exponent = base;
            correction /= qq.sum;
        }
    }
    result.norm.fraction = residual.frexpNorm(result.norm.exponent);
    static if (is(Y == typeof(null)))
        if (residual.norm <= 32 * (r + 1) * T.epsilon) result.norm.fraction = F.nan;
    result.norm.exponent += shift;
    return RegressionStatus.success;
}

package(mir.stat.regression) struct Deletion(F)
{
    F root;
    F e;
    int exponent;
    OlsNorm!F norm;
}

// e * 2^^exponent is the possibly recovered residual. Preserve the exponent
// of the deleted norm through studentization even when its square rounds
// to zero or infinity. NaN represents an unavailable row, not a failed fit.
package(mir.stat.regression) RegressionStatus deletedNorm(M, X, Y, T, F)(
    scope ref const M fit, scope ref X x, scope ref Y y, size_t i,
    scope T[] work, ref Deletion!F result)
{
    const root = result.root;
    result.norm = OlsNorm!F.init;
    if (!root || fit.residualDegreesOfFreedom < 2)
    {
        result.norm.fraction = F.nan;
        return RegressionStatus.success;
    }
    const total = fit.state.residual;
    if (!total.fraction) return RegressionStatus.success;
    int b;
    const c = frexp(root, b);
    const ratio = restoreScale(result.e / (c * F(total.fraction)), result.exponent - b - total.exponent);
    const remaining = (1 - fabs(ratio)) * (1 + fabs(ratio));
    // Error in h is magnified by 1/(1-h), then again by subtraction.
    // A single predictor already uses the surviving column norm.
    const threshold = 4 * sqrt(T.epsilon);
    const sensitive = fit.rank > 1 && root < 0.5;
    if (remaining * (sensitive ? root * root : 1) > threshold)
    {
        result.norm = OlsNorm!F(total.fraction * sqrt(remaining), total.exponent);
        return RegressionStatus.success;
    }
    if (!fit.rank)
    {
        ScaledSquares!(F, true) remainingErrors;
        foreach (j, v; fit.residuals.lightScope.field)
            if (j != i) remainingErrors.put(v);
        result.norm.fraction = remainingErrors.frexpNorm(result.norm.exponent);
        return RegressionStatus.success;
    }
    static if (is(Y == typeof(null)) && __traits(hasMember, M, "response"))
    {
        if (fit.rank == 1 && !fit.hasIntercept)
        {
            auto design = fit.design.lightScope;
            auto response = fit.response.lightScope;
            return singlePredictor(fit, design, response, i, work, result.norm);
        }
        if (sensitive)
        {
            auto design = fit.design.lightScope;
            auto response = fit.response.lightScope;
            return projected(fit, design, response, i, true, work, result);
        }
        return orthogonal(fit, i, work, result.norm);
    }
    else
    {
        static if (!is(Y == typeof(null)))
            if (fit.rank == 1 && !fit.hasIntercept)
                return singlePredictor(fit, x, y, i, work, result.norm);
        return projected(fit, x, y, i, sensitive, work, result);
    }
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols, OlsStorage, Intercept;
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    double[4] x;
    double[8] work;
    typeof(null) none;
    foreach (d; [0x1p-10, 0x1p-30, 0x1p-60, 0x1p-450])
    {
        double[4] y = [1, 0, d, -d];
        auto standard = ols!"~ 1"(x[], y[]);
        auto full = ols!("~ 1", OlsStorage.comprehensive)(x[], y[]);
        auto input = x[].sliced;
        auto response = y[].sliced;
        const root = sqrt(0.75);
        auto sample = Deletion!double(root, 0.75, 0);
        assert(deletedNorm(standard, input, response, 0, work[], sample)
            == RegressionStatus.success);
        assert(fabs(sample.norm.residualScale(2, true) / (d*d) - 1) < 1e-9);
        assert(deletedNorm(full, none, none, 0, work[], sample)
            == RegressionStatus.success);
        assert(fabs(sample.norm.residualScale(2, true) / (d*d) - 1) < 1e-9);
        assert(deletedNorm(standard, input, none, 0, work[], sample)
            == RegressionStatus.success);
        if (d < double.epsilon) assert(isNaN(sample.norm.fraction));
        else assert(fabs(sample.norm.residualScale(2, true) / (d*d) - 1) < 1e-6);
    }

    const double tiny = 0x1p-70;
    double[3] design = [tiny, 1, 0], response = [1, 0, tiny];
    auto model = ols!(Intercept.exclude, OlsStorage.comprehensive)(design[], response[]);
    auto sample = Deletion!double(tiny, -tiny, 0);
    assert(deletedNorm(model, none, none, 1, work[], sample)
        == RegressionStatus.success);
    assert(sample.norm.squared == tiny*tiny);

    design[] = [1, 0, 0];
    response[] = [0x1p900, 1, 0x1p-600];
    model = ols!(Intercept.exclude, OlsStorage.comprehensive)(design[], response[]);
    sample = Deletion!double(1.0, 1.0, 0);
    assert(deletedNorm(model, none, none, 1, work[], sample)
        == RegressionStatus.success);
    assert(sample.norm.residualScale(1, false) == 0x1p-600);

    // The indicator is in the retained subspace. Also exercise the
    // checked transform's rejection of a nonfinite factor.
    assert(orthogonal(model, 0, work[], sample.norm) == RegressionStatus.success);
    assert(isNaN(sample.norm.fraction));
    model.values[model.state.layout.weights] = double.nan;
    assert(orthogonal(model, 0, work[], sample.norm) == RegressionStatus.numericalFailure);
}
