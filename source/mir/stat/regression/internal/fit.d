/++
Numerical state retained by ordinary least squares fits.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.fit;

import mir.stat.regression.internal.ols: OlsDimensions;
import mir.stat.regression.errors: RegressionStatus;
import std.math: fabs, frexp, isFinite, ldexp, sqrt;

package(mir.stat.regression):

// Keep a normalized norm, even when its square would overflow or underflow.
// Both fitted and residual coordinates are still in scaled response units.
struct OlsNorm(T)
{
    T fraction = 0;
    int exponent;

    static OlsNorm from(scope const(T)[] values, T unit) @safe pure nothrow @nogc
    {
        import mir.stat.internal.linearAlgebra.norms: ScaledSquares;
        static if (is(T == float)) alias F = double;
        else alias F = T;
        ScaledSquares!(F, true) squares;
        foreach (v; values) squares.put(v);
        F norm = squares.norm;
        if (!norm) return OlsNorm.init;
        int extra;
        if (!isFinite(norm))
        {
            // Divide by a power of two greater than sqrt(length).
            extra = 1;
            for (size_t n = values.length; n > 1; n >>= 2) ++extra;
            squares = typeof(squares).init;
            foreach (v; values) squares.put(ldexp(F(v), -extra));
            norm = squares.norm;
        }
        int e, u;
        const f = frexp(norm, e);
        frexp(unit, u);
        return OlsNorm(cast(T) f, e + u - 1 + extra);
    }

    T squared() const @safe pure nothrow @nogc
    {
        return fraction ? ldexp(fraction * fraction, 2 * exponent) : 0;
    }

    T residualScale(size_t df, bool variance) const @safe pure nothrow @nogc
    {
        if (!df) return T.nan;
        if (!fraction) return 0;
        return variance ? ldexp(fraction * fraction / df, 2 * exponent)
                        : ldexp(fraction / sqrt(T(df)), exponent);
    }

    // Compute this^2 / (this^2 + other^2) in common units.
    T share(OlsNorm other) const @safe pure nothrow @nogc
    {
        if (!fraction) return other.fraction ? 0 : T.nan;
        if (!other.fraction) return 1;
        const e = exponent > other.exponent ? exponent : other.exponent;
        const a = ldexp(fraction, exponent - e);
        const b = ldexp(other.fraction, other.exponent - e);
        return a * a / (a * a + b * b);
    }
}

// Floating storage starts with coefficients, scaled coefficients, offsets
// and divisors. R (or compact QR) follows, by columns, then optional vectors,
// reflector weights and original observations. The pivot order is separate.
struct FitLayout
{
    OlsDimensions dims;
    size_t vectors;
    size_t weights;
    size_t data;
    size_t result;
    size_t work;
    bool staged;
}

RegressionStatus layout(T, bool vectors, bool full)(OlsDimensions dims, bool intercept,
    out FitLayout l, bool stage = false) @safe pure nothrow @nogc
{
    enum limit = size_t.max / T.sizeof;
    const n = dims.observations;
    const k = dims.coefficients;
    // dimensions already checked n + k*(n+5).
    l.dims = dims;
    l.vectors = 4*k + k*(full ? n : k);
    const projection = vectors ? n : k;
    if (projection > limit - dims.workspace) return RegressionStatus.invalidDimensions;
    l.work = dims.workspace + projection;
    static if (vectors)
        if (n > (limit - l.vectors) / 2) return RegressionStatus.invalidDimensions;
    l.weights = l.vectors + (vectors ? 2*n : 0);
    l.data = l.weights;
    static if (full)
    {
        if (k > limit - l.weights) return RegressionStatus.invalidDimensions;
        l.data += k;
        const raw = n * (k - intercept + 1);
        if (raw > limit - l.data || (stage && raw > limit - l.work))
            return RegressionStatus.invalidDimensions;
        // Fresh allocations can receive the original inputs directly.
        // Stage them only for the caller-owned, commit-on-success path.
        l.staged = stage;
        if (stage) l.work += raw;
        l.result = l.data + raw;
    }
    else l.result = l.data;
    return RegressionStatus.success;
}

struct FitState(T, bool vectors, bool keepData)
{
    enum full = keepData;
    FitLayout layout;
    bool hasIntercept;
    T responseOrigin;
    T responseUnit;
    OlsNorm!T residual;
    OlsNorm!T explained;

    static if (full)
    {
        T[] original(return scope T[] work, return scope T[] result, size_t row) const scope
        {
            const n = layout.dims.observations;
            if (!layout.staged)
                return result[layout.data + row*n .. layout.data + (row+1)*n];
            const start = layout.dims.workspace + n + row*n;
            return work[start .. start + n];
        }
    }

    bool finish(bool intercept, Factor)(scope ref Factor factor, scope T[] work,
        scope T[] result, scope T[] rhs, scope T[] origins, scope T[] units,
        scope T[] normalized, T origin, T unit)
    {
        import mir.ndslice.slice: sliced;
        import mir.stat.internal.linearAlgebra.qr: tryQrApplyInPlace;
        const n = layout.dims.observations;
        const k = layout.dims.coefficients;
        const start = layout.dims.workspace;
        auto projected = work[start .. start + (vectors ? n : k)];
        hasIntercept = intercept;
        responseOrigin = origin;
        responseUnit = unit;
        // The fixed first column is the constant direction. Omit its
        // projection for centered TSS. With no constant use all coordinates.
        explained = OlsNorm!T.from(projected[size_t(intercept) .. k], unit);
        residual = OlsNorm!T.from(rhs[k .. $], unit);
        static if (vectors)
        {
            rhs[0 .. k] = 0;
            projected[k .. $] = 0;
            if (!tryQrApplyInPlace!false(factor, rhs.sliced) ||
                !tryQrApplyInPlace!false(factor, projected.sliced))
                return false;
            foreach (i; 0 .. n)
            {
                rhs[i] *= unit;
                projected[i] = origin + projected[i] * unit;
                if (!isFinite(rhs[i]) || !isFinite(projected[i])) return false;
            }
        }

        // Nothing below this point can fail. Keep caller results untouched
        // until the last numerical check succeeds.
        result[k .. 2*k] = normalized[];
        result[2*k .. 3*k] = origins[];
        result[3*k .. 4*k] = units[];
        static if (full)
        {
            result[4*k .. layout.vectors] = work[0 .. n*k];
            result[layout.weights .. layout.data] = factor.tau.field[];
            if (layout.staged)
                result[layout.data .. layout.result] = work[start + n .. layout.work];
        }
        else foreach (j; 0 .. k)
        {
            auto column = result[4*k + j*k .. 4*k + (j+1)*k];
            column[0 .. j+1] = work[j*n .. j*n + j+1];
            column[j+1 .. $] = 0;
        }
        static if (vectors)
        {
            result[layout.vectors .. layout.vectors + n] = rhs[];
            result[layout.vectors + n .. layout.weights] = projected[];
        }
        return true;
    }
}
