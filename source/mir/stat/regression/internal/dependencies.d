/++
Dependencies between columns of a rank-deficient OLS design.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2027 Mir Stat Authors.
+/
module mir.stat.regression.internal.dependencies;

import mir.stat.regression.internal.fit: PredictionSum, productError;
import mir.stat.regression.internal.inference: power;
import mir.stat.regression.internal.ols: restoreScale;
import std.algorithm.comparison: max;
import std.math: fabs, frexp, isFinite, sqrt;

private alias Wide(T) = typeof(T(1) * 1.0);

// Check a proposed equation against the scaled observations, independently
// of the conditioning of R11. A residual local to each row matters when
// only a small coefficient contributes at that observation.
private bool evaluate(bool intercept, bool exact = false, X, P, T)(scope ref X x, scope P order, size_t aliasIndex,
    scope const(T)[] origins, scope const(T)[] units, scope const(T)[] d,
    scope T[] residual, out T largest)
{
    alias F = Wide!T;
    bool consistent = true;
    largest = 0;
    foreach (q; 0 .. residual.length)
    {
        PredictionSum!(F, true) sum;
        F magnitude = 0;
        foreach (a, coefficient; d)
        {
            if (!coefficient) continue;
            const j = order[a == d.length-1 ? aliasIndex : a];
            T value = 1;
            if (j >= intercept)
            {
                static if (X.N == 1) const raw = x[q];
                else const raw = x[j-intercept,q];
                value = (raw - origins[j]) / units[j];
            }
            sum.putProduct(value, coefficient);
            magnitude += fabs(F(value) * coefficient);
        }
        int e;
        const fraction = sum.scaledValue(1, e);
        const error = restoreScale(fraction, e);
        static if (exact) if (fraction) return false;
        // The residual must be negated for the correction step.
        residual[q] = cast(T) -error;
        largest = max(largest, fabs(residual[q]));
        if (fabs(error) > 4*T.epsilon*magnitude) consistent = false;
    }
    return consistent;
}

// One equation per omitted predictor, in pivot order. The final two
// entries are the omitted coefficient and a training discrepancy bound.
// The projection and rank scratch are free until the response solve.
package(mir.stat.regression)
bool dependencies(bool intercept, Factor, X, T)(scope ref Factor factor, size_t r,
    scope ref X x, scope T[] origins, scope T[] units, scope T[] equations,
    scope T[] residual, scope T[] scratch)
{
    import mir.ndslice.slice: sliced;
    import mir.stat.internal.linearAlgebra.qr: scaledBackSubstitution, tryQrSolveInto;
    alias F = Wide!T;
    const k = origins.length;
    auto order = factor.permutation;
    auto leading = factor.leading(r);
    auto matrix = factor.storage;
    auto upper = matrix[0 .. r, 0 .. r];
    auto d = scratch[0 .. r+1];
    auto correction = scratch[k .. k+r+1];
    foreach (j; r .. k)
    {
        auto equation = equations[0 .. r+1];
        foreach (i; 0 .. r) d[i] = matrix[i,j];
        d[r] = -1;
        if (!scaledBackSubstitution(upper, d[0 .. r].sliced)) return false;

        // R alone contains the same rounding error as the initial
        // solve. Correct twice against the actual columns, reusing Q.
        T largest;
        foreach (iteration; 0 .. 2)
        {
            evaluate!intercept(x, order, j, origins, units, d, residual, largest);
            if (!largest)
            {
                correction[] = 0;
                break;
            }
            if (!tryQrSolveInto(leading, residual.sliced, correction[0 .. r].sliced))
                return false;
            correction[r] = 0;
            // Keep the last correction separate until normalization.
            // In particular, do not round a float ratio twice.
            if (!iteration) foreach (i; 0 .. r)
            {
                d[i] += correction[i];
                if (!isFinite(d[i])) return false;
            }
        }

        // A small term can be solve noise or a genuine weak predictor.
        // Try removing it only if the remaining equation still holds
        // at every observation. Retain the unsimplified projection when
        // a user-selected tolerance discarded a nonzero direction.
        const noise = 2*sqrt(F(k))*T.epsilon;
        bool verified;
        foreach (cut; [noise, F(256)*T.epsilon*T.epsilon, F(0)])
        {
            foreach (i, v; d)
            {
                const refined = F(v) + correction[i];
                equation[i] = fabs(refined) <= cut ? T(0) : cast(T) refined;
                if (!isFinite(equation[i])) return false;
            }
            verified = evaluate!intercept(x, order, j, origins, units, equation, residual, largest);
            if (verified) break;
        }

        // Fixing the dropped coefficient at -1 can introduce a rounded
        // ratio such as 1/5. Try a bounded number of other normalizations
        // and accept a change only for a vanishing compensated residual.
        if (verified && largest)
        {
            foreach (i, v; equation) if (!v) d[i] = correction[i] = 0;
            // If no coefficient is a power of two, normalizing by
            // any one of them can round. Include small odd multipliers
            // for equations such as 3a + 7b = 5c. Only the observations
            // can certify a proposal, regardless of its normalization.
            size_t attempts;
            foreach (a; 0 .. r+7)
            {
                F scale;
                if (a < r)
                {
                    const anchor = F(d[a]) + correction[a];
                    if (!anchor || fabs(anchor) == 1 || attempts >= 8) continue;
                    ++attempts;
                    scale = F(1)/anchor;
                }
                else scale = 3 + 2*(a-r);
                if (!isFinite(scale)) continue;
                bool valid = true;
                foreach (i, v; d)
                {
                    const refined = F(v) + correction[i];
                    equation[i] = cast(T)(refined*scale);
                    if (!isFinite(equation[i]) || (!equation[i] && refined)) valid = false;
                }
                if (!valid) continue;
                T error;
                if (evaluate!(intercept, true)(x, order, j, origins, units, equation, residual, error))
                {
                    largest = 0;
                    break;
                }
            }
            if (largest)
                foreach (i, v; d) equation[i] = cast(T)(F(v) + correction[i]);
        }
        // Mark a zero design column explicitly. In original units it
        // may be a constant, whose product rounds just once.
        if (!largest)
        {
            size_t i;
            while (i < r && !equation[i]) ++i;
            if (i == r) equation[r] = 0;
        }
        equations[r+1] = largest;
        equations = equations[r+2 .. $];
    }
    return true;
}

// Return (weight - constant * origin) / unit as a signed fraction
// and exponent. Add its contribution to the estimate before narrowing.
package(mir.stat.regression) F coordinate(F)(F weight, F constant, F origin, F unit, F beta,
    ref PredictionSum!(F, true) sum, out int exponent) @safe pure nothrow @nogc
{
    int a;
    const w = frexp(weight, a);
    const scale = power(unit);
    if (!constant || !origin)
    {
        sum.putProduct(weight, beta, -scale);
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
    sum.putProduct(weight, beta, -scale);
    sum.putProduct(-product, beta, e-scale);
    sum.putProduct(-tail, beta, e-scale);
    int d;
    const fraction = frexp(delta, d);
    exponent = common + d - scale;
    return fraction;
}

// A relative allowance for rounding the coefficients, weights and
// products. The compensated residual and the bound can span different
// exponent ranges. Only predictions admit an absolute training error.
private bool within(F, T)(F error, int e, ref PredictionSum!(F, true) magnitude, T allowance)
{
    if (allowance) magnitude.putScaled(allowance, F(0.25)/T.epsilon, 0);
    int b;
    const scale = magnitude.scaledValue(1, b);
    return error <= restoreScale(4*T.epsilon*scale, b-e);
}

// Test in both coordinate systems. A large shared shift can hide a
// discrepancy in the original units, while translating a large intercept
// weight can swamp a genuine restriction on the slopes.
package(mir.stat.regression)
bool satisfies(bool prediction, M, T)(scope ref const M fit, scope const(T)[] row)
{
    alias F = Wide!T;
    const k = fit.coefficientCount;
    const r = fit.rank;
    if (!r)
    {
        foreach (v; row) if (v) return false;
        return true;
    }
    auto data = fit.values.lightScope.field;
    auto order = fit.order.lightScope.field;
    auto equations = data[fit.state.layout.equations .. $];
    const constant = fit.hasIntercept ? F(row[0]) : F(0);
    foreach (j; r .. k)
    {
        auto d = equations[0 .. r+2];
        equations = equations[r+2 .. $];
        if (!d[r])
        {
            const col = order[j];
            const origin = data[2*k+col];
            if (row[col] != cast(T)(constant*origin) || (!row[col] && constant && origin))
                return false;
            continue;
        }
        PredictionSum!(F, true) sum, magnitude, shifted, offset;
        bool translated;
        foreach (a, v; d[0 .. r+1])
        {
            if (!v) continue;
            const col = order[a == r ? j : a];
            const w = row[col];
            const origin = data[2*k+col], unit = data[3*k+col];
            int exponent;
            const delta = coordinate!F(w, constant, origin, unit, v, sum, exponent);
            shifted.putScaled(fabs(delta), fabs(v), exponent);
            if (!constant) continue;
            if (!col) offset.putProduct(1, v);
            else
            {
                const shift = -power(unit);
                magnitude.putScaled(fabs(w), fabs(v), shift);
                if (origin)
                {
                    translated = true;
                    offset.putProduct(-origin, v, shift);
                }
            }
        }
        int e;
        const error = fabs(sum.scaledValue(1, e));
        if (!error) continue;
        const allowance = prediction ? d[r+1] : T(0);
        if (!within(error, e, shifted, allowance)) return false;
        if (translated)
        {
            int b;
            const intercept = offset.scaledValue(1, b);
            magnitude.putScaled(fabs(constant), fabs(intercept), b);
            if (!within(error, e, magnitude, allowance)) return false;
        }
    }
    return true;
}
