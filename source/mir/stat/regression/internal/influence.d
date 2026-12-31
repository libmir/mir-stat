/++
Scaled leave-one-out residual norms for the fitted OLS subspace.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.influence;

import mir.math.sum: Summator, Summation;
import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.diagnostics: readRow;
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

// Reconstruct Hji from two rows of the retained basis. With original y,
// project the shifted response (zero at i) and then remove the indicator.
// Without y we can only update the retained, rounded residuals.
private RegressionStatus projected(M, X, Y, T, F)(scope ref const M fit,
    scope ref X x, scope ref Y y, size_t i, F root, F ratio, scope T[] work, out OlsNorm!F norm)
{
    const n = fit.observations;
    const r = fit.rank;
    auto ui = work[0 .. r];
    auto u = work[r .. 2*r];
    auto rt = lower(fit);
    bool tiny;
    foreach (a; 0 .. r)
        if (fabs(rt[a, a]) < T.min_normal / T.epsilon) tiny = true;
    auto status = coordinates(fit, x, i, rt, ui, tiny);
    if (status != RegressionStatus.success) return status;
    static if (!is(Y == typeof(null)))
    {
        F origin;
        int shift;
        units!T(y, i, fit.hasIntercept, origin, shift);
        auto b = work[2*r .. 3*r];
        auto low = work[3*r .. 4*r];
        b[] = 0;
        low[] = 0;
        Sum!F correction;
        foreach (j; 0 .. n)
        {
            if (j == i) continue;
            status = coordinates(fit, x, j, rt, u, tiny);
            if (status != RegressionStatus.success) return status;
            const v = restoreScale(F(y[j]) - origin, -shift);
            Sum!F h;
            foreach (a, value; u)
            {
                h.put(F(value) * ui[a]);
                const term = value * v;
                const next = cast(T) (b[a] + term);
                low[a] += cast(T) (fabs(b[a]) >= fabs(term)
                    ? (b[a] - next) + term : (term - next) + b[a]);
                b[a] = next;
            }
            correction.put((h.sum / root) * v);
        }
        ratio = -correction.sum;
    }
    else auto errors = fit.residuals.lightScope;
    ScaledSquares!(F, true) residual;
    foreach (j; 0 .. n)
    {
        if (j == i) continue;
        status = coordinates(fit, x, j, rt, u, tiny);
        if (status != RegressionStatus.success) return status;
        Sum!F h, value;
        foreach (a, v; u)
        {
            h.put(F(v) * ui[a]);
            static if (!is(Y == typeof(null)))
            {
                value.put(-F(v) * b[a]);
                value.put(-F(v) * low[a]);
            }
        }
        static if (is(Y == typeof(null)))
            value.put(restoreScale(F(errors[j]), -fit.state.residual.exponent));
        else value.put(restoreScale(F(y[j]) - origin, -shift));
        value.put((h.sum / root) * ratio);
        residual.put(value.sum);
    }
    norm.fraction = residual.frexpNorm(norm.exponent);
    static if (is(Y == typeof(null)))
    {
        if (residual.norm <= 32 * (r + 1) * T.epsilon) norm.fraction = F.nan;
        norm.exponent += fit.state.residual.exponent;
    }
    else norm.exponent += shift;
    return RegressionStatus.success;
}

// A squared leverage can underflow even when its square root times
// the externally studentized residual is of order one.
package(mir.stat.regression) RegressionStatus leverageRoot(M, X, T, F)(
    scope ref const M fit, scope ref X x, size_t i, scope T[] work, out F result)
{
    static if (is(X == typeof(null))) auto input = fit.design.lightScope;
    else alias input = x;
    auto u = work[0 .. fit.rank];
    auto rt = lower(fit);
    bool tiny;
    foreach (a; 0 .. fit.rank)
        if (fabs(rt[a, a]) < T.min_normal / T.epsilon) tiny = true;
    auto status = coordinates(fit, input, i, rt, u, tiny);
    if (status != RegressionStatus.success) return status;
    ScaledSquares!(F, true) squares;
    foreach (v; u) squares.put(v);
    result = squares.norm;
    return RegressionStatus.success;
}

// e * 2^^a is the possibly recovered residual. Preserve the exponent
// of the deleted norm through studentization even when its square rounds
// to zero or infinity. NaN represents an unavailable row, not a failed fit.
package(mir.stat.regression) RegressionStatus deletedNorm(M, X, Y, T, F)(
    scope ref const M fit, scope ref X x, scope ref Y y, size_t i,
    F root, F e, int a, scope T[] work, out OlsNorm!F norm)
{
    if (!root || fit.residualDegreesOfFreedom < 2)
    {
        norm.fraction = F.nan;
        return RegressionStatus.success;
    }
    const total = fit.state.residual;
    if (!total.fraction) return RegressionStatus.success;
    int b;
    const c = frexp(root, b);
    const ratio = restoreScale(e / (c * F(total.fraction)), a - b - total.exponent);
    const remaining = (1 - fabs(ratio)) * (1 + fabs(ratio));
    // Below this threshold the subtraction loses about half the digits.
    if (remaining > 4 * sqrt(T.epsilon))
    {
        norm = OlsNorm!F(total.fraction * sqrt(remaining), total.exponent);
        return RegressionStatus.success;
    }
    if (!fit.rank)
    {
        ScaledSquares!(F, true) remainingErrors;
        foreach (j, v; fit.residuals.lightScope.field)
            if (j != i) remainingErrors.put(v);
        norm.fraction = remainingErrors.frexpNorm(norm.exponent);
        return RegressionStatus.success;
    }
    static if (is(Y == typeof(null)) && __traits(hasMember, M, "response"))
    {
        if (fit.rank == 1 && !fit.hasIntercept)
        {
            auto design = fit.design.lightScope;
            auto response = fit.response.lightScope;
            return singlePredictor(fit, design, response, i, work, norm);
        }
        return orthogonal(fit, i, work, norm);
    }
    else
    {
        static if (!is(Y == typeof(null)))
            if (fit.rank == 1 && !fit.hasIntercept)
                return singlePredictor(fit, x, y, i, work, norm);
        return projected(fit, x, y, i, root, ratio * total.fraction, work, norm);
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
        OlsNorm!double scale;
        assert(deletedNorm(standard, input, response, 0, root, 0.75, 0, work[], scale)
            == RegressionStatus.success);
        assert(fabs(scale.residualScale(2, true) / (d*d) - 1) < 1e-9);
        assert(deletedNorm(full, none, none, 0, root, 0.75, 0, work[], scale)
            == RegressionStatus.success);
        assert(fabs(scale.residualScale(2, true) / (d*d) - 1) < 1e-9);
        assert(deletedNorm(standard, input, none, 0, root, 0.75, 0, work[], scale)
            == RegressionStatus.success);
        if (d < double.epsilon) assert(isNaN(scale.fraction));
        else assert(fabs(scale.residualScale(2, true) / (d*d) - 1) < 1e-6);
    }

    const double tiny = 0x1p-70;
    double[3] design = [tiny, 1, 0], response = [1, 0, tiny];
    auto model = ols!(Intercept.exclude, OlsStorage.comprehensive)(design[], response[]);
    OlsNorm!double norm;
    assert(deletedNorm(model, none, none, 1, tiny, -tiny, 0, work[], norm)
        == RegressionStatus.success);
    assert(norm.squared == tiny*tiny);

    design[] = [1, 0, 0];
    response[] = [0x1p900, 1, 0x1p-600];
    model = ols!(Intercept.exclude, OlsStorage.comprehensive)(design[], response[]);
    assert(deletedNorm(model, none, none, 1, 1.0, 1.0, 0, work[], norm)
        == RegressionStatus.success);
    assert(norm.residualScale(1, false) == 0x1p-600);

    // The indicator is in the retained subspace. Also exercise the
    // checked transform's rejection of a nonfinite factor.
    assert(orthogonal(model, 0, work[], norm) == RegressionStatus.success);
    assert(isNaN(norm.fraction));
    model.values[model.state.layout.weights] = double.nan;
    assert(orthogonal(model, 0, work[], norm) == RegressionStatus.numericalFailure);
}
