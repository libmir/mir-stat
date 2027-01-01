/++
Heteroskedasticity-consistent OLS coefficient covariance.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.hc;

import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.inference: Measure, lower, CoefficientWriter;
import mir.stat.regression.internal.ols: restoreScale;
import std.math: fabs, frexp, isFinite, sqrt;
import mir.stat.regression.inference: CovarianceEstimator;

private alias C = CovarianceEstimator;
private alias S = RegressionStatus;

private template Wide(T)
{
    static if (is(T == float)) alias Wide = double;
    else alias Wide = T;
}

// One accumulator per requested entry. Store the sum in the output and
// its correction and binary exponent in scratch of the same element type.
// Integral exponents in this range are exact even in float workspace.
private struct Scores(C method, bool matrix, T)
{
    alias F = Wide!T;
    const(T)[] residuals;
    T[] sums, corrections, powers, shifts;
    bool tiny, unavailable, lost;

    @disable this(this);

    private void add(size_t index, F term, int exponent)
    {
        if (!term) return;
        F sum = sums[index], correction = corrections[index];
        const shift = exponent - cast(int) powers[index];
        if (!sum && !correction) powers[index] = exponent;
        else if (shift > 0)
        {
            sum = restoreScale(sum, -shift);
            correction = restoreScale(correction, -shift);
            powers[index] = exponent;
        }
        else if (shift) term = restoreScale(term, shift);
        // Neumaier correction includes rounding to the storage type.
        const next = cast(T)(sum + term);
        correction += fabs(sum) >= fabs(term) ? (sum - next) + term : (term - next) + sum;
        sums[index] = next;
        corrections[index] = cast(T) correction;
    }

    S put(M)(size_t i, T h, F root, F weight, scope ref T[] row, scope ref const M fit)
    {
        // Recovered rows enter putScaled directly. The stored residual
        // is unreliable here if conversion to response units lost bits.
        if (fit.state.roundedResidual == i + 1) lost = true;
        return putScaled(i, h, root, weight, residuals[i], 0, row, fit);
    }

    S putScaled(M)(size_t i, T h, F root, F weight, F e, int exponent,
        scope ref T[] row, scope ref const M fit)
    {
        import mir.ndslice.slice: sliced;
        import mir.ndslice.topology: universal;
        import mir.ndslice.dynamic: transposed;
        import mir.stat.internal.linearAlgebra.qr: scaledBackSubstitution;
        import mir.stat.internal.linearAlgebra.triangular: triangularVectorInPlace;
        import mir.stat.internal.linearAlgebra.types: TrianglePolicy;
        import mir.stat.regression.internal.fit: PredictionSum;

        static if (method == C.hc2 || method == C.hc3)
            if (!root) unavailable = true;
        if (unavailable) return S.success;
        // For a rank-one residual projector, e_i^2 = RSS * (1-h_i).
        // The retained norm still carries the response scale when
        // every individual residual would round to zero.
        if (fit.residualDegreesOfFreedom == 1 && root > 0)
        {
            int shift;
            e = fit.state.residual.fraction * frexp(root, shift);
            exponent = fit.state.residual.exponent + shift;
        }
        if (!e) return S.success;
        if (!isFinite(e)) return S.numericalFailure;
        int a;
        F w = frexp(e, a);
        exponent += a;
        static if (method == C.hc2 || method == C.hc3)
        {
            int rootShift;
            const f = frexp(root, rootShift);
            static if (method == C.hc2) { w /= f; exponent -= rootShift; }
            else { w /= f*f; exponent -= 2*rootShift; }
        }

        // u = R^-T z is already available. R^-1 u is the sensitivity
        // to this response in the scaled and pivoted coefficient basis.
        const r = row.length;
        auto upper = lower(fit)[0 .. r, 0 .. r].universal.transposed;
        if (tiny)
        {
            if (!scaledBackSubstitution(upper, row.sliced)) return S.numericalFailure;
        }
        else triangularVectorInPlace!(true, TrianglePolicy.upper)(upper, row.sliced);

        const k = fit.coefficientCount;
        auto order = fit.order.lightScope.field[0 .. r];
        auto data = fit.values.lightScope.field;
        // Undo the shifts before forming products. Applying a contrast
        // to an accumulated covariance can cancel the entire variance.
        PredictionSum!F constant;
        size_t intercept;
        foreach (b, j; order)
        {
            const v = row[b];
            if (!isFinite(v)) return S.numericalFailure;
            if (fit.hasIntercept)
            {
                if (!j)
                {
                    intercept = b;
                    constant.put(v, 0, 1, 1);
                }
                else constant.put(-F(data[2*k+j]), 0, data[3*k+j], v);
            }
            int p, q;
            row[b] = frexp(v, p);
            frexp(data[3*k+j], q);
            shifts[b] = exponent + p - (q - 1);
        }
        if (fit.hasIntercept)
        {
            int p, q;
            const value = constant.scaledValue(1, p);
            row[intercept] = cast(T) frexp(value, q);
            shifts[intercept] = exponent + p + q;
        }
        // Bring moderate scores to a common scale once per row instead
        // of rescaling each of their cross products. A fifth of the
        // exponent range leaves room for both factors, w^2 and a size_t
        // number of terms. Keep extreme scores in fraction/exponent form.
        static if (matrix)
            foreach (b, ref v; row)
            {
                const shift = cast(int) shifts[b];
                if (shift >= -T.max_exp / 5 && shift <= T.max_exp / 5)
                {
                    v = restoreScale(v, shift);
                    shifts[b] = 0;
                }
            }
        foreach (b, j; order)
        {
            const v = w*w * row[b];
            const p = cast(int) shifts[b];
            static if (matrix)
                foreach (c; 0 .. b+1)
                    add(j*k+order[c], v * row[c], p + cast(int) shifts[c]);
            else add(j, v * row[b], 2*p);
        }
        return S.success;
    }
}

// Two rank vectors for the design traversal, one for score exponents,
// plus two vectors for compensated accumulation of each requested entry.
package(mir.stat.regression) size_t hcScratch(Measure what)(size_t k, size_t rank)
{
    return 3*rank + 2*(what == Measure.covariance ? k*k : k);
}

package(mir.stat.regression) S hcInto(C method, Measure what, M, X, T)(
    scope ref const M fit, scope ref X input, scope T[] result, scope T[] work, real level = 0)
{
    import mir.stat.regression.internal.diagnostics: tinyPivot, visitScores;
    static assert(method != C.classical);
    enum matrix = what == Measure.covariance;
    enum complement = method == C.hc2 || method == C.hc3;
    alias F = Wide!T;
    const k = fit.coefficientCount;
    const r = fit.rank;
    const df = fit.residualDegreesOfFreedom;
    const m = matrix ? k*k : k;
    auto sums = result[0 .. m];
    auto correction = work[0 .. m];
    auto powers = work[m .. 2*m];
    auto shifts = work[2*m .. 2*m+r];
    sums[] = 0;
    correction[] = 0;
    powers[] = 0;
    auto sink = Scores!(method, matrix, T)(fit.residuals.lightScope.field,
        sums, correction, powers, shifts, tinyPivot(lower(fit), r), !df || !r);
    auto status = visitScores!complement(fit, input, work[2*m+r .. $], sink, fit);
    if (status != S.success) return status;
    if (sink.unavailable)
    {
        result[] = T.nan;
        return S.success;
    }
    // With several residual directions the norm alone cannot recover
    // individual weights lost on conversion back to response units.
    if (df > 1 && (sink.lost || fit.state.roundedResidual == size_t.max))
        return S.numericalFailure;
    // Also guard against loss within the orthogonal transformation.
    const norm = fit.state.residual;
    if (df > 1 && norm.fraction && norm.exponent < T.min_exp + 4 * int(size_t.sizeof))
    {
        import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
        ScaledSquares!(F, true) observed;
        foreach (v; sink.residuals) observed.put(restoreScale(F(v), -norm.exponent));
        if (fabs(observed.norm / norm.fraction - 1) > sqrt(T.epsilon))
            return S.numericalFailure;
    }
    static if (method == C.hc1) const factor = F(fit.observations) / df;
    else enum F factor = 1;

    static if (!matrix)
    {
        CoefficientWriter!(what, F) writer;
        writer.prepare(level, df);
    }
    if (r < k)
        foreach (i; 0 .. k)
            if (fit.isAliased(i))
            {
                static if (matrix)
                    foreach (j; 0 .. k) result[i*k+j] = result[j*k+i] = T.nan;
                else static if (what == Measure.confidence) result[i] = result[k+i] = T.nan;
                else result[i] = T.nan;
            }
    auto order = fit.order.lightScope.field[0 .. r];
    foreach (b, j; order)
    {
        static if (matrix)
            foreach (c; 0 .. b+1)
            {
                const l = order[c];
                const index = j*k+l;
                const value = (F(sums[index]) + correction[index]) * factor;
                result[index] = result[l*k+j] = cast(T) restoreScale(value, cast(int) powers[index]);
            }
        else
        {
            const value = (F(sums[j]) + correction[j]) * factor;
            const p = cast(int) powers[j];
            const se = sqrt(value);
            // Diagonal contributions always have an even binary exponent.
            writer.put(fit, result, j, se, p / 2);
        }
    }
    return S.success;
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols;
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;
    // R lm with a multivariate identity response gives A, the map
    // from y to coefficients. Compare A diag(w^2) A' by lower columns.
    enum double[6][4] reference = [
        [3.0004988585862078, -0.29823087526093844, -0.27026584807090515,
            0.044306739227594483, 0.020098050137225407, 0.16777866859155732],
        [4.8007981737379311, -0.47716940041750155, -0.4324253569134483,
            0.070890782764151172, 0.032156880219560653, 0.26844586974649176],
        [4.6727112623687166, -0.51210276360677087, -0.45020550736086457,
            0.079478802172354313, 0.034638051549634299, 0.351065708438002],
        [7.7269406226641184, -0.92550386985026734, -0.69107979833358468,
            0.14815746416083447, 0.049945900162391595, 0.78663415428178751]];
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[16] rows = [1, 2, 4, 6, 7, 9, 12, 14, 3, 0, 1, 1, -1, 2, 0, 1];
        T[8] y = [0, 1, 5, -2, 1, 6, 2, 10];
        auto x = rows[].sliced(2, 8);
        auto fit = ols(x, y[]);
        T[9] v;
        T[3] se;
        T[hcScratch!(Measure.covariance)(3, 3)] scratch;
        static foreach (m; [C.hc0, C.hc1, C.hc2, C.hc3])
        {{
            assert(hcInto!(m, Measure.covariance)(fit, x, v[], scratch[]) == S.success);
            assert(hcInto!(m, Measure.errors)(fit, x, se[], scratch[]) == S.success);
            size_t l;
            foreach (i; 0 .. 3)
            {
                assert(fabs(se[i]*se[i] / v[i*3+i] - 1) < 5*T.epsilon);
                foreach (j; i .. 3)
                {
                    assert(v[i*3+j] == v[j*3+i]);
                    assert(fabs(v[i*3+j] / reference[m - C.hc0][l++] - 1)
                        < 128 * (T.epsilon + double.epsilon));
                }
            }
        }}
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression: ols, Intercept;
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    double[14] scratch;
    double[4] v;
    // The two unit residuals have exactly zero intercept sensitivity.
    double[6] x = [1, 1, 1, 2, 2, 3], y = [1e-10, -1e-10, 0, 1, -1, 0];
    auto input = x[].sliced;
    auto fit = ols(input, y[]);
    assert(hcInto!(C.hc0, Measure.covariance)(fit, input, v[], scratch[]) == S.success);
    assert(fabs(v[0] / 5e-21 - 1) < 1e-5);

    foreach (s; [1.0, 0x1p600, 0x1p-600])
    {
        double[4] a = [s, 2*s, 3*s, 4*s], b = [s, -s, 2*s, -s];
        auto z = a[].sliced;
        auto f = ols!(Intercept.exclude)(z, b[]);
        assert(hcInto!(C.hc0, Measure.covariance)(f, z, v[0 .. 1], scratch[]) == S.success);
        assert(fabs(v[0] - 0.06502962962962963) < double.epsilon);
    }

    foreach (d; [0.0, 0x1p-32])
    {
        double[3] a = [1, d, 0], b = [0, 1, 1];
        auto z = a[].sliced;
        auto f = ols!(Intercept.exclude)(z, b[]);
        assert(hcInto!(C.hc3, Measure.errors)(f, z, v[0 .. 1], scratch[]) == S.success);
        assert(d ? fabs(v[0]*d - 1) < 8 * double.epsilon : isNaN(v[0]));
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: ldexp, sqrt;
    // The residual at x=1 vanishes by symmetry. Dividing the stored
    // roundoff by 1-h can overwhelm both genuine score contributions.
    enum d = 0x1p-30;
    double[4] x = [0, 1, d, 0], y = [2, 1, 1, 0];
    auto fit = ols(x[], y[]);
    auto se = fit.standardErrors!(C.hc3)(x[]);
    const expected = sqrt(2.0)*(1+d)/(2*(1-d+d*d));
    assert(fabs(se[1] / expected - 1) < 1e-12);

    // One residual degree of freedom determines every squared residual
    // even when the stored residuals themselves round to zero.
    const m = ldexp(1.0, -1074);
    double[4] a = [m, m, m, m], b = [m, 0, m, 0];
    auto single = ols!(Intercept.exclude)(a[0 .. 2], b[0 .. 2]);
    assert(fabs(single.standardErrors!(C.hc1)(a[0 .. 2])[0] - 0.5) < 1e-14);
    assert(fabs(single.tStatistics!(C.hc3)(a[0 .. 2])[0] - sqrt(0.5)) < 1e-14);
    auto multiple = ols!(Intercept.exclude)(a[], b[]);
    double[1] result = [42];
    double[6] work;
    assert(multiple.tryStandardErrorsWithWorkspace!(C.hc1)(a[], result[], work[]) == S.numericalFailure);
    assert(result[0] == 42);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: ldexp;
    // A third residual can dominate the norm while contributing nothing
    // to the slope. The first two residuals are +/- half a subnormal unit.
    const m = ldexp(1.0, -1074);
    double[3] x = [m, m, 0], y = [m, 0, 0x1p-100];
    auto fit = ols!(Intercept.exclude)(x[], y[]);
    assert(fabs(fit.coefficients[0] - 0.5) < double.epsilon);
    assert(fit.tryStandardErrors!(C.hc0)(x[]).status == S.numericalFailure);
    assert(fit.tryTStatistics!(C.hc1)(x[]).status == S.numericalFailure);
    assert(fit.tryCovarianceMatrix!(C.hc3)(x[]).status == S.numericalFailure);

    // A single rounded dominant residual can still be recovered from
    // the other observations by orthogonality.
    const d = 0x1p-700;
    double[3] a = [d, 1, 0], b = [d, 0, d];
    auto near = ols!(Intercept.exclude)(a[], b[]);
    assert(fabs(near.standardErrors!(C.hc3)(a[])[0] - 1) < 8 * double.epsilon);
}
