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

enum Measure { covariance, errors }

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
private auto lower(M)(return scope ref const M model)
{
    const k = model.rank;
    const stride = (model.state.layout.vectors - 4*k) / k;
    return model.values.lightScope.field[4*k .. model.state.layout.vectors]
        .sliced(k, stride)[0 .. k, 0 .. k];
}

RegressionStatus coefficientsInto(Measure what, M, T)(scope ref const M model,
    scope T[] result, scope T[] work)
{
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: universal;
    import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
    static if (is(T == float)) alias F = double;
    else alias F = T;

    const k = model.rank;
    const df = model.residualDegreesOfFreedom;
    if (!df)
    {
        result[] = T.nan;
        return RegressionStatus.success;
    }

    auto residual = model.state.residual;
    const sigma = F(residual.fraction) / sqrt(F(df));
    auto data = model.values.lightScope.field;
    auto permutation = model.order.lightScope.field;
    auto rt = lower(model);
    auto u = work[0 .. k];
    foreach (i; 0 .. k)
    {
        // Each row of the back-transformation is a contrast. The
        // intercept must undo the shifts of all original predictors.
        foreach (a, j; permutation)
            u[a] = i == j ? T(1) : i == 0 && model.hasIntercept ?
                -data[2*k+j] / data[3*k+j] : T(0);
        triangularVectorInPlace!(true, TrianglePolicy.lower)(rt, u.sliced);
        ScaledSquares!(F, true) ss;
        foreach (v; u) ss.put(v);
        const norm = ss.norm;
        if (!isFinite(norm)) return RegressionStatus.numericalFailure;
        const e = residual.exponent - power(data[3*k+i]);
        int extra;
        const se = frexp(norm, extra) * sigma;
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
        else result[i] = cast(T) restoreScale(se, e + extra);
    }
    return RegressionStatus.success;
}
