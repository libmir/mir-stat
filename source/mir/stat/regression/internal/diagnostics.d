/++
Training leverages and residual diagnostics for a fitted OLS subspace.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.diagnostics;

import mir.stat.regression.errors: RegressionStatus;
import mir.stat.regression.internal.inference: lower, solveContrast;
import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
import mir.ndslice.slice: sliced;
import mir.ndslice.dynamic: transposed;
import mir.ndslice.topology: universal;
import std.math: fabs, sqrt, isFinite;

private template Accumulator(T)
{
    static if (is(T == float)) alias Accumulator = double;
    else alias Accumulator = T;
}

// A nearly dependent column magnifies roundoff when reconstructing
// the projection. Estimate cancellation from the size of its earlier
// components compared with the surviving diagonal. A small diagonal
// alone (e.g. an orthogonal column in different units) is harmless.
private auto uncertainty(T, R)(scope R rt, size_t rank)
{
    import std.algorithm.comparison: min, max;
    alias F = Accumulator!T;
    F ratio = 1;
    foreach (j; 1 .. rank)
        foreach (a; 0 .. j)
            ratio = max(ratio, fabs(F(rt[j, a]) / rt[j, j]));
    return min(F(0.125), 8 * T.epsilon * rank * ratio);
}

private RegressionStatus emit(T, Sink, F, Args...)(ref Sink sink, size_t i, F tolerance, F h, F root,
    scope ref Args args)
{
    // Preserve the measured leverage even if the uncertainty in the
    // fitted directions makes division by its complement unreliable.
    const value = cast(T) (root < 0.5 ? 1 - root * root : h);
    return sink.put(i, value, root <= tolerance ? F(0) : root, sqrt(F(value)), args);
}

// Keep the norm for influence calculations even when its square rounds
// to zero. Evaluate the complement in accumulator precision.
private RegressionStatus smallRow(T, Sink, Args...)(ref Sink sink, size_t i,
    scope T[] row, scope ref Args args)
{
    alias F = Accumulator!T;
    ScaledSquares!(F, true) squares;
    foreach (v; row) squares.put(v);
    const weight = squares.norm;
    return sink.put(i, cast(T) (weight * weight), sqrt(1 - weight * weight), weight, args);
}

// Stream the first r columns of Q through a single vector. Later
// reflectors fix basis vector j, so only j+1 reflectors are needed.
// The accumulator may overlap the result. Consume its entries in order.
private RegressionStatus reflectors(M, T, Sink, Args...)(scope ref const M fit,
    scope T[] h, scope T[] v, scope ref Sink sink, scope ref Args args)
{
    import mir.stat.internal.linearAlgebra.qr: qrView, tryQrApplyInPlace;
    alias F = Accumulator!T;
    const n = fit.observations;
    const r = fit.rank;
    if (!r || r == n || (fit.hasIntercept && r == 1))
    {
        const value = F(r) / n;
        foreach (i; 0 .. n)
        {
            auto status = sink.put(i, cast(T) value, sqrt(1 - value), sqrt(value), args);
            if (status != RegressionStatus.success) return status;
        }
        return RegressionStatus.success;
    }
    auto factor = qrView(fit.factorStorage.lightScope, fit.reflectorWeights.lightScope);
    h[] = 0;
    foreach (j; 0 .. r)
    {
        v[] = 0;
        v[j] = 1;
        auto prefix = factor.leading(j + 1);
        if (!tryQrApplyInPlace!false(prefix, v.sliced)) return RegressionStatus.numericalFailure;
        foreach (i, x; v) h[i] = cast(T) (h[i] + F(x) * x);
    }
    auto leading = factor.leading(r);
    const tolerance = r == 1 ? F(0) : uncertainty!T(lower(fit), r);
    foreach (i, value; h)
    {
        // Forming Q can subtract nearly equal numbers (e.g. 1 - tau).
        // Below sqrt(epsilon) in row norm, solve for the row directly
        // before that absolute error dominates its significant digits.
        if (value < T.epsilon && !fit.hasIntercept)
        {
            auto input = fit.design.lightScope;
            auto row = v[0 .. r];
            auto status = readRow(fit, input, i, row);
            if (status != RegressionStatus.success) return status;
            auto rt = lower(fit);
            if (!solveContrast(rt, row, tinyPivot(rt, r))) return RegressionStatus.numericalFailure;
            status = smallRow(sink, i, row, args);
            if (status != RegressionStatus.success) return status;
            continue;
        }
        F root;
        if (1 - value > sqrt(T.epsilon) + tolerance)
            root = sqrt(1 - F(value));
        else if (r == 1)
        {
            auto x = fit.design.lightScope;
            auto status = singleDirection(fit, x, i, sink, args);
            if (status != RegressionStatus.success) return status;
            continue;
        }
        else
        {
            // ||(Q' e_i)[r..n]|| = sqrt(1-h_i), even when h_i rounds to one.
            v[] = 0;
            v[i] = 1;
            if (!tryQrApplyInPlace!true(leading, v.sliced)) return RegressionStatus.numericalFailure;
            ScaledSquares!(F, true) tail;
            foreach (x; v[r .. $]) tail.put(x);
            root = tail.norm;
        }
        auto status = emit!T(sink, i, tolerance, F(value), root, args);
        if (status != RegressionStatus.success) return status;
    }
    return RegressionStatus.success;
}

private auto entry(X)(scope ref X x, size_t j, size_t i, bool intercept)
{
    static if (X.N == 1) return intercept && !j ? typeof(x[i])(1) : x[i];
    else return intercept && !j ? typeof(x[j, i])(1) : x[j - intercept, i];
}

// With one direction and no intercept, the omitted column norm gives
// the complement without any cancellation or numerical-zero threshold.
private RegressionStatus singleDirection(M, X, Sink, Args...)(scope ref const M fit,
    scope ref X input, size_t i, scope ref Sink sink, scope ref Args args)
{
    import mir.stat.regression.internal.fit: PredictionSum;
    import std.traits: Unqual;
    alias T = Unqual!(typeof(fit.residualSumOfSquares));
    alias F = Accumulator!T;
    enum recover = __traits(hasMember, Sink, "residuals");
    static if (recover) PredictionSum!F dot, magnitude;
    const c = fit.order.lightScope[0];
    const unit = fit.values.lightScope[3*fit.coefficientCount+c];
    ScaledSquares!(F, true) squares;
    foreach (j; 0 .. fit.observations)
        if (j != i)
        {
            const value = entry(input, c, j, false);
            if (!isFinite(value)) return RegressionStatus.nonfiniteInput;
            squares.put(F(value) / unit);
            static if (recover)
            {
                dot.put(value, 0, unit, sink.residuals[j]);
                magnitude.put(fabs(F(value)), 0, unit, fabs(F(sink.residuals[j])));
            }
        }
    const root = squares.norm / fabs(lower(fit)[0, 0]);
    const h = cast(T) (1 - root * root);
    static if (recover)
    {
        // Reapplying Q can round the high-leverage residual to zero.
        // Recover it from x' e = 0, keeping the exponent separate until
        // division by the complement. Both x_j * e_j and e_i may underflow.
        const dominant = entry(input, c, i, false);
        if (!isFinite(dominant)) return RegressionStatus.nonfiniteInput;
        import mir.stat.regression.internal.ols: restoreScale;
        int exponent, scale;
        const total = dot.scaledValue(1, exponent);
        const bound = magnitude.scaledValue(1, scale);
        const fraction = -total / (F(dominant) / unit);
        // Rounding each residual before summing can remove the entire
        // fitted contribution when the response products cancel. After
        // losing half the significant bits, use the original response.
        if (bound && fabs(restoreScale(total, exponent - scale)) <= sqrt(T.epsilon) * bound)
        {
            enum retained = __traits(hasMember, M, "response");
            static if (!retained && !__traits(hasMember, Sink, "responseAt"))
                return sink.putScaled(i, h, F(0), sqrt(F(h)), fraction, exponent, args);
            else
            {
                import std.math: frexp;
                // In scaled predictor units z, e_i = (1-h_i)y_i -
                // z_i sum(j != i, z_j y_j) / R^2. Using stored fitted
                // values can reintroduce cancellation in the first row.
                PredictionSum!F xy;
                F yi;
                static if (retained) auto y = fit.response.lightScope;
                foreach (j; 0 .. fit.observations)
                {
                    F observed;
                    static if (retained) observed = y[j];
                    else if (!sink.responseAt(j, observed, args))
                        return sink.putScaled(i, h, F(0), sqrt(F(h)), fraction, exponent, args);
                    if (!isFinite(observed)) return RegressionStatus.nonfiniteInput;
                    if (j == i) yi = observed;
                    else
                    {
                        const v = entry(input, c, j, false);
                        if (!isFinite(v)) return RegressionStatus.nonfiniteInput;
                        xy.put(v, 0, unit, observed);
                    }
                }
                // Keep the complement and both terms scaled through
                // subtraction even when root squared would round to zero.
                int a, b, p, q;
                const f = frexp(root, a);
                const left = f * f * frexp(yi, b);
                const cross = xy.scaledValue(1, p);
                const diagonal = F(lower(fit)[0, 0]);
                const right = (F(dominant) / unit) * frexp(cross, q) / (diagonal * diagonal);
                b += 2*a;
                q += p;
                exponent = !right || (left && b > q) ? b : q;
                const e = restoreScale(left, b - exponent) - restoreScale(right, q - exponent);
                return sink.putScaled(i, h, root, sqrt(F(h)), e, exponent, args);
            }
        }
        return sink.putScaled(i, h, root, sqrt(F(h)), fraction, exponent, args);
    }
    else return sink.put(i, h, root, sqrt(F(h)), args);
}

package(mir.stat.regression) RegressionStatus readRow(M, X, T)(scope ref const M fit, scope ref X input,
    size_t i, scope T[] u)
{
    const k = fit.coefficientCount;
    auto data = fit.values.lightScope.field;
    foreach (a, j; fit.order.lightScope.field)
    {
        const v = entry(input, j, i, fit.hasIntercept);
        if (!isFinite(v)) return RegressionStatus.nonfiniteInput;
        if (a < u.length) u[a] = (v - data[2*k+j]) / data[3*k+j];
    }
    return RegressionStatus.success;
}

// For h near one recover the complement from the off-diagonal part of
// column i of H. Since H is a projector, sum(j != i, Hji²) = h(1-h).
// Solve R v = u_i once, then Hji = z_j' v. At a tiny pivot or if v
// loses range, use Hji = u_j' u_i with bounded coordinates instead.
private RegressionStatus offDiagonal(bool recover, M, X, R, T, F)(scope ref const M fit,
    scope ref X input, size_t i, scope R rt, scope T[] u, scope T[] other,
    bool tiny, F h, out F root, out F residual, out int exponent)
{
    import mir.math.sum: Summator, Summation;
    import mir.stat.internal.linearAlgebra.qr: scaledBackSubstitution;
    const r = u.length;
    other[] = u[];
    const direct = !tiny &&
        scaledBackSubstitution(rt[0 .. r, 0 .. r].universal.transposed, other.sliced);
    // The successful solve releases u for each row of the design.
    auto row = direct ? u : other;
    auto weights = direct ? other : u;
    static if (recover)
    {
        import mir.stat.regression.internal.fit: PredictionSum;
        PredictionSum!F dot;
        auto errors = fit.residuals.lightScope;
    }
    ScaledSquares!(F, true) squares;
    foreach (j; 0 .. fit.observations)
    {
        if (j == i) continue;
        auto status = readRow(fit, input, j, row);
        if (status != RegressionStatus.success) return status;
        if (!direct && !solveContrast(rt, row, tiny)) return RegressionStatus.numericalFailure;
        Summator!(F, Summation.kbn) sum;
        foreach (a, value; weights) sum.put(F(value) * row[a]);
        const value = sum.sum;
        if (!isFinite(value)) return RegressionStatus.numericalFailure;
        squares.put(value);
        static if (recover) dot.put(value, 0, 1, errors[j]);
    }
    // From H e = 0, recover the residual before the score divides it
    // by a tiny complement. The ordinary residual may contain only
    // absolute rounding error from applying the reflectors.
    static if (recover) residual = -dot.scaledValue(1, exponent) / h;
    root = squares.norm / sqrt(h);
    if (!(root <= 1)) return RegressionStatus.numericalFailure;
    return RegressionStatus.success;
}

package(mir.stat.regression) bool tinyPivot(R)(scope R rt, size_t r)
{
    import std.traits: Unqual;
    alias T = Unqual!(typeof(rt[0, 0]));
    foreach (a; 0 .. r)
        if (fabs(rt[a, a]) < T.min_normal / T.epsilon) return true;
    return false;
}

// Consume each solved row R' u = z before reusing the vector. The score
// sink requests a power-of-two lift for both solves. Leverage still uses
// unscaled coordinates. Even unadjusted scores may need leverage for
// single-direction recovery or one residual degree of freedom.
package(mir.stat.regression) RegressionStatus visitScores(bool complement, M, X, T, Sink, Args...)(
    scope ref const M fit, scope ref X input, scope T[] scratch,
    scope ref Sink sink, scope ref Args args)
{
    auto row = scratch[0 .. fit.rank];
    return visitLeverage!(true, complement)(fit, input, T[].init, scratch, sink, row, args);
}

// Forward any recovery inputs by scoped reference. This keeps the
// traversal independent of their types and avoids copying owning views.
package(mir.stat.regression) RegressionStatus visitLeverage(bool scores = false,
    bool complement = true, M, X, T, Sink, Args...)(
    scope ref const M fit, scope ref X input, scope T[] accumulator,
    scope T[] scratch, scope ref Sink sink, scope ref Args args)
{
    static if (is(X == typeof(null)))
        return reflectors(fit, accumulator, scratch, sink, args);
    else
    {
        import mir.math.sum: Summator, Summation;
        alias F = Accumulator!T;
        const n = fit.observations;
        const r = fit.rank;
        auto rt = lower(fit);
        const tolerance = r == 1 ? F(0) : uncertainty!T(rt, r);
        auto u = scratch[0 .. r];
        const tiny = tinyPivot(rt, r);
        static if (scores)
        {
            import std.math: ldexp;
            const factor = ldexp(T(1), sink.lift);
            const inverse = T(1) / factor;
        }
        foreach (i; 0 .. n)
        {
            auto status = readRow(fit, input, i, u);
            if (status != RegressionStatus.success) return status;
            static if (scores) u[] *= factor;
            if (!r || r == n || (fit.hasIntercept && r == 1))
            {
                static if (scores)
                    if (!solveContrast(rt, u, tiny)) return RegressionStatus.numericalFailure;
                const value = F(r) / n;
                status = sink.put(i, cast(T) value, sqrt(1 - value), sqrt(value), args);
                if (status != RegressionStatus.success) return status;
                continue;
            }
            if (!solveContrast(rt, u, tiny)) return RegressionStatus.numericalFailure;
            static if (!complement)
                if (r != 1 && fit.residualDegreesOfFreedom != 1)
                {
                    status = sink.put(i, T.nan, F.nan, F.nan, args);
                    if (status != RegressionStatus.success) return status;
                    continue;
                }
            Summator!(F, Summation.kbn) sum;
            foreach (v; u)
            {
                static if (scores) const coordinate = F(v) * inverse;
                else const coordinate = F(v);
                sum.put(coordinate * coordinate);
            }
            const h = sum.sum;
            if (h < T.min_normal)
            {
                static if (scores)
                    status = sink.put(i, cast(T) h, F(1), sqrt(h), args);
                else status = smallRow(sink, i, u, args);
                if (status != RegressionStatus.success) return status;
                continue;
            }
            if (!(h >= 0 && h <= 1 + sqrt(T.epsilon) + tolerance))
                return RegressionStatus.numericalFailure;
            F root;
            if (1 - h > sqrt(T.epsilon) + tolerance) root = sqrt(1 - h);
            else
            {
                if (r == 1)
                {
                    status = singleDirection(fit, input, i, sink, args);
                    if (status != RegressionStatus.success) return status;
                    continue;
                }
                enum recover = scores && __traits(hasMember, Sink, "putScaled");
                F residual;
                int exponent;
                static if (scores) u[] *= inverse;
                status = offDiagonal!recover(fit, input, i, rt, u, scratch[r .. 2*r], tiny,
                    h, root, residual, exponent);
                if (status != RegressionStatus.success) return status;
                // offDiagonal can reuse u when its first solve succeeds.
                static if (scores)
                {
                    status = readRow(fit, input, i, u);
                    if (status != RegressionStatus.success) return status;
                    u[] *= factor;
                    if (!solveContrast(rt, u, tiny)) return RegressionStatus.numericalFailure;
                    static if (recover)
                        if (root > tolerance)
                        {
                            const value = cast(T)(1 - root*root);
                            status = sink.putScaled(i, value, root, sqrt(F(value)), residual, exponent, args);
                            if (status != RegressionStatus.success) return status;
                            continue;
                        }
                }
            }
            status = emit!T(sink, i, tolerance, h, root, args);
            if (status != RegressionStatus.success) return status;
        }
        return RegressionStatus.success;
    }
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: ldexp;
    import std.meta: AliasSeq;

    static foreach (T; AliasSeq!(float, double, real))
    {{
        struct Capture
        {
            T[3] h, root;
            RegressionStatus put(size_t i, T value, Accumulator!T complement, Accumulator!T weight)
            {
                h[i] = value;
                root[i] = cast(T) complement;
                return RegressionStatus.success;
            }
        }
        const d = ldexp(T(1), 3 - T.mant_dig);
        T[6] x = [1, d, 0, 1, d, 0];
        T[3] y = [0, 1, 1], work, buffer;
        auto input = x[].sliced(2, 3);
        auto full = ols!(Intercept.exclude, OlsStorage.comprehensive)(input, y[]);
        assert(full.rank == 1);
        Capture a, b;
        typeof(null) none;
        assert(visitLeverage(full, none, buffer[], work[], a) == RegressionStatus.success);
        assert(visitLeverage(full, input, buffer[], work[], b) == RegressionStatus.success);
        foreach (v; [a, b])
        {
            assert(v.h[0] == 1 && v.h[2] == 0);
            assert(fabs(v.root[0] / d - 1) < 8 * T.epsilon);
            assert(v.root[2] == 1);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: ldexp;
    struct Capture
    {
        double[4] root;
        RegressionStatus put(size_t i, double h, double complement, double weight)
        {
            root[i] = complement;
            return RegressionStatus.success;
        }
    }
    double[4] y = [0, 0, 1, 1], work, buffer;
    foreach (e; [-10, -24, -1024])
    {
        const d = ldexp(1.0, e);
        double[8] x = [1, 1, 1, 1, 1+d, 1, 1, 1];
        if (e == -1024) x[] = [1, 0, 0, 0, 1, d, 0, 0];
        auto input = x[].sliced(2, 4);
        auto full = ols!(Intercept.exclude, OlsStorage.comprehensive)(input, y[], 0);
        Capture a, b;
        typeof(null) none;
        assert(visitLeverage(full, none, buffer[], work[], a) == RegressionStatus.success);
        assert(visitLeverage(full, input, buffer[], work[], b) == RegressionStatus.success);
        assert(a.root[0] == 0 && b.root[0] == 0);
        if (e == -1024) assert(a.root[1] == 0 && b.root[1] == 0);
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    alias S = RegressionStatus;
    struct Stop
    {
        size_t calls;
        RegressionStatus put(size_t i, double h, double root, double weight)
        {
            ++calls;
            return i == 1 ? S.numericalFailure : S.success;
        }
    }
    double[4] x = [1, 2, 3, 4], y = [2, 5, 7, 8], work, buffer;
    auto input = x[].sliced;
    typeof(null) none;
    foreach (constant; [false, true])
    {
        if (constant) x[] = 1;
        auto fit = ols!(OlsStorage.comprehensive)(input, y[]);
        Stop a, b;
        assert(visitLeverage(fit, none, buffer[], work[], a) == S.numericalFailure);
        assert(visitLeverage(fit, input, buffer[], work[], b) == S.numericalFailure);
        assert(a.calls == 2 && b.calls == 2);
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    struct Rows
    {
        enum lift = 0;
        size_t count;
        RegressionStatus put(size_t i, double h, double root, double weight, scope ref double[] row)
        {
            double norm = 0;
            foreach (v; row) norm += v*v;
            if (h == h) assert(fabs(norm - h) < 16 * double.epsilon);
            assert(count++ == i);
            return RegressionStatus.success;
        }
    }
    double[4] x = [1, 0, 0, 0], y = [2, 5, 7, 8], work;
    auto input = x[].sliced;
    foreach (constant; [false, true])
    {
        if (constant) x[] = 1;
        auto fit = ols(input, y[]);
        static foreach (complement; [true, false])
        {{
            Rows sink;
            assert(visitScores!complement(fit, input, work[], sink) == RegressionStatus.success);
            assert(sink.count == x.length);
        }}
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: ldexp, isNaN;
    import std.meta: AliasSeq;

    // The two surviving response products cancel exactly, so deleting
    // the dominant row gives slope zero and deleted residual one.
    static foreach (T; AliasSeq!(float, double, real))
    {{
        const d = ldexp(T(1), -T.mant_dig - 2);
        T[3] x = [1, d, d], y = [1, 1, -1];
        auto full = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        auto fit = ols!(Intercept.exclude)(x[], y[]);
        alias C = CovarianceEstimator;
        const tol = 32 * T.epsilon;
        assert(fabs(full.deletedResiduals[0] - 1) < tol);
        assert(fabs(full.deletedResiduals(x[])[0] - 1) < tol);
        assert(fabs(fit.olsInfluence(x[], y[]).deletedResiduals[0] - 1) < tol);
        assert(fabs(full.standardErrors!(C.hc3)[0] - 1) < tol);
        assert(fabs(full.covarianceMatrix!(C.hc3)(x[])[0, 0] - 1) < tol);
        assert(fabs(full.tStatistics!(C.hc3)[0] - 1) < tol);
        assert(isNaN(fit.deletedResiduals(x[])[0]));
        assert(isNaN(fit.olsInfluence(x[]).press));
        assert(isNaN(fit.standardErrors!(C.hc3)(x[])[0]));
        assert(isNaN(fit.covarianceMatrix!(C.hc2)(x[])[0, 0]));
        assert(fabs(fit.standardErrors!(C.hc0)(x[])[0] / d - sqrt(T(2))) < tol);
        x[] = [d, 1, d];
        auto permuted = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        assert(fabs(permuted.deletedResiduals[1] - 1) < tol);
        assert(fabs(permuted.standardErrors!(C.hc3)[0] - 1) < tol);
        // With a response only on the dominant observation, both other
        // errors are -d to working precision, even in the first row.
        T[3] spike = [0, 1, 0];
        foreach (n; 2 .. 4)
        {
            auto model = ols!(Intercept.exclude)(x[0 .. n], spike[0 .. n]);
            auto kept = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[0 .. n], spike[0 .. n]);
            auto compact = ols!(Intercept.exclude, OlsStorage.compact)(x[0 .. n], spike[0 .. n]);
            assert(fabs(model.residuals[0] / d + 1) < tol);
            assert(fabs(model.fittedValues[0] / d - 1) < tol);
            assert(fabs(compact.residualSumOfSquares / (d*d) - (n-1)) < tol);
            assert(fabs(model.standardErrors!(C.hc3)(x[0 .. n])[0] - 1) < tol);
            assert(fabs(kept.standardErrors!(C.hc3)[0] - 1) < tol);
            assert(fabs(kept.deletedResiduals[1] - 1) < tol);
        }
        // HC0 does not divide by the unresolved complement. Keep its
        // orthogonality correction instead of using the stored residual.
        x[0] = x[2] = T.epsilon / 2;
        auto plain = ols!(Intercept.exclude)(x[], y[]);
        assert(fabs(plain.standardErrors!(C.hc0)(x[])[0] / x[0] - sqrt(T(2))) < tol);
        // The complement itself can be smaller than the output range.
        x[0] = x[2] = ldexp(T(1), T.min_exp * 3 / 4);
        auto extreme = ols!(Intercept.exclude, OlsStorage.comprehensive)(x[], y[]);
        assert(fabs(extreme.standardErrors!(C.hc3)[0] - 1) < tol);
    }}
}
