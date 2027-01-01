/++
Numerical state retained by ordinary least squares fits.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.fit;

import mir.stat.regression.internal.ols: OlsDimensions, restoreScale;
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
        int e, u;
        const f = squares.frexpNorm(e);
        if (!f) return OlsNorm.init;
        frexp(unit, u);
        return OlsNorm(cast(T) f, e + u - 1);
    }

    T squared() const @safe pure nothrow @nogc
    {
        return restoreScale(fraction * fraction, 2 * exponent);
    }

    T residualScale(size_t df, bool variance) const @safe pure nothrow @nogc
    {
        if (!df) return T.nan;
        if (!fraction) return 0;
        return variance ? restoreScale(fraction * fraction / df, 2 * exponent)
                        : restoreScale(fraction / sqrt(T(df)), exponent);
    }

    // Add in common units before rounding either square to a subnormal.
    T combined(OlsNorm other, bool ratio) const @safe pure nothrow @nogc
    {
        if (!fraction) return ratio ? (other.fraction ? 0 : T.nan) : other.squared;
        if (!other.fraction) return ratio ? 1 : squared;
        const e = exponent > other.exponent ? exponent : other.exponent;
        const a = ldexp(fraction, exponent - e);
        const b = ldexp(other.fraction, other.exponent - e);
        const sum = a * a + b * b;
        return ratio ? restoreScale(fraction * fraction / sum, 2 * (exponent - e))
                     : restoreScale(sum, 2 * e);
    }
}

// Dekker product error for two bounded factors. Neither the
// splitting multiplication nor the low product approaches range limits.
F productError(F)(F a, F b, F product) @safe pure nothrow @nogc
{
    enum F splitter = 2.0L ^^ ((F.mant_dig + 1) / 2) + 1;
    const x = splitter * a;
    const y = splitter * b;
    const ah = x - (x - a), al = a - ah;
    const bh = y - (y - b), bl = b - bh;
    return (((ah * bh - product) + ah * bl) + al * bh) + al * bl;
}

// Dot product in transformed response units. The usual path is a
// compensated sum. Split extreme products into fraction and exponent
// before multiplying, keeping enough headroom for a size_t count of terms.
struct PredictionSum(F, bool secondOrder = false)
{
    import mir.math.sum: Summator, Summation;
    // A difference times a coefficient divided by a power of two spans
    // about three times the exponent range of F. Keep the usual terms
    // at scale one, even when other terms would overflow that scale.
    private enum int step = F.max_exp + F.max_exp / 2;
    // A coefficient combination may cancel both the main sum and its
    // first correction. Keep ordinary prediction on its cheaper path.
    private alias Sum = Summator!(F, secondOrder ? Summation.kb2 : Summation.kbn);
    private Sum[5] sums;
    private bool extended;

    void put(F x, F origin, F divisor, F coefficient) @safe pure nothrow @nogc
    {
        if (!coefficient || x == origin) return;
        // Nearby values of the same sign subtract exactly (Sterbenz).
        // Otherwise sum the products separately: subtracting first can
        // erase a small extrapolation point or overflow the difference.
        if (origin && x && ((x < 0) != (origin < 0) ||
            fabs(x) < fabs(origin) / 2 || fabs(origin) < fabs(x) / 2))
        {
            addProduct(-origin, divisor, coefficient);
            addProduct(x, divisor, coefficient);
        }
        else addProduct(x - origin, divisor, coefficient);
    }

    private void addProduct(F x, F divisor, F coefficient) @safe pure nothrow @nogc
    {
        const normalized = x / divisor;
        const term = normalized * coefficient;
        enum F limit = 2.0L ^^ (step / 2);
        if (fabs(normalized) >= F.min_normal &&
            fabs(term) >= 1 / limit && fabs(term) < limit)
        {
            sums[2].put(term);
            return;
        }

        int c;
        frexp(divisor, c);
        putScaled(x, coefficient, 1 - c);
    }

    // Cancellation in a coefficient estimate or projected HC score can
    // expose the full product error. Accumulate both parts separately.
    static if (secondOrder)
    void putProduct(F x, F y, int shift = 0) @safe pure nothrow @nogc
    {
        if (!x || !y) return;
        // In the central half of the middle bin both factors can be
        // split directly and even the low product stays normal.
        enum F limit = 2.0L ^^ (step / 4);
        if (!shift && fabs(x) >= 1 / limit && fabs(x) < limit &&
                      fabs(y) >= 1 / limit && fabs(y) < limit)
        {
            const product = x*y;
            sums[2].put(product);
            sums[2].put(productError(x, y, product));
            return;
        }
        int a, b;
        const h = frexp(x, a), k = frexp(y, b);
        const product = h*k;
        putScaled(product, F(1), shift+a+b);
        putScaled(productError(h, k, product), F(1), shift+a+b);
    }

    // Accumulate x * coefficient * 2^shift without rounding either
    // operand to the final scale. Both operands must be finite.
    void putScaled(F x, F coefficient, int shift) @safe pure nothrow @nogc
    {
        if (!x || !coefficient) return;
        int a, b, d;
        const product = frexp(x, a) * frexp(coefficient, b);
        const fraction = frexp(product, d);
        const power = a + b + shift + d - 1; // floor(log2(abs(term)))
        const index = (power + 2 * step + step / 2) / step;
        sums[index].put(ldexp(fraction, power + 1 - (index - 2) * step));
        extended = true;
    }

    // The leading sum may cancel its first correction. Combine those
    // before adding the smaller correction, including in the last bin.
    private static Sum normalized(Sum total) @safe pure nothrow @nogc
    {
        Sum carry;
        carry.put(total.s);
        static if (secondOrder)
        {
            carry.put(total.cs);
            carry.put(total.ccs);
        }
        else carry.put(total.c);
        return carry;
    }

    F scaledValue(F unit, out int exponent) @safe pure nothrow @nogc
    {
        frexp(unit, exponent);
        --exponent;
        if (!extended)
        {
            static if (secondOrder) return normalized(sums[2]).sum;
            else return sums[2].sum;
        }

        // Carry the rounded sum and its correction into the next smaller
        // scale before rounding that scale. Adjacent scales can cancel.
        auto total = sums[$ - 1];
        foreach_reverse (i; 1 .. 5)
        {
            auto carry = normalized(total);
            // At this magnitude even a size_t count of smaller terms
            // cannot affect the result. Avoid overflow on rescaling.
            enum F cutoff = 2.0L ^^ (F.max_exp - step - 1);
            if (fabs(carry.sum) >= cutoff)
            {
                exponent += (i - 2) * step;
                return carry.sum;
            }
            total = sums[i - 1];
            if (carry.s) total.put(ldexp(carry.s, step));
            static if (secondOrder)
            {
                if (carry.cs) total.put(ldexp(carry.cs, step));
                if (carry.ccs) total.put(ldexp(carry.ccs, step));
            }
            else if (carry.c) total.put(ldexp(carry.c, step));
        }
        exponent -= 2 * step;
        static if (secondOrder) return normalized(total).sum;
        else return total.sum;
    }
}

// Floating storage starts with coefficients, scaled coefficients, offsets
// and divisors. R (or compact QR) follows, by columns, then optional vectors,
// reflector weights, original observations and dependency equations.
// The pivot order is separate.
struct FitLayout
{
    OlsDimensions dims;
    size_t vectors;
    size_t weights;
    size_t data;
    size_t equations;
    size_t snapshot;
    size_t result;
    size_t work;
    bool staged;
}

RegressionStatus layout(T, bool vectors, bool full)(OlsDimensions dims, bool intercept, bool allowAliased,
    out FitLayout l, bool stage, bool copyInputs) @safe pure nothrow @nogc
{
    enum limit = size_t.max / T.sizeof;
    const n = dims.observations;
    const k = dims.coefficients;
    // dimensions already checked n + k*(n+5).
    l.dims = dims;
    l.vectors = 4*k + k*(full ? n : k);
    const dependencies = allowAliased && k > 1;
    // Reuse the projection for a column residual before solving for y.
    const projection = vectors || dependencies ? n : k;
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
        if (stage) l.work += raw;
        l.result = l.data + raw;
    }
    else
    {
        l.result = l.data;
        static if (vectors) if (n == k)
        {
            if (n > limit - l.work) return RegressionStatus.invalidDimensions;
            l.work += n;
        }
    }
    l.staged = stage;
    l.equations = l.result;
    if (dependencies)
    {
        // Reserve max (r+2)*(k-r) before the rank is known. Each
        // equation includes the dropped coefficient and a bound on
        // the discrepancy for predictions at the training points.
        const count = (k/2 + 1) * ((k+1)/2 + 1);
        if (count > limit - l.result || (stage && count > limit - l.work))
            return RegressionStatus.invalidDimensions;
        l.result += count;
        if (stage) l.work += count;
        static if (!full) if (copyInputs)
        {
            const raw = n * (k - intercept);
            if (raw > limit - l.work) return RegressionStatus.invalidDimensions;
            l.snapshot = l.work;
            l.work += raw;
        }
    }
    return RegressionStatus.success;
}

struct FitState(T, bool vectors, bool keepData)
{
    enum full = keepData;
    enum retainVectors = vectors;
    FitLayout layout;
    size_t rank;
    bool hasIntercept;
    // One-based index of a residual at risk of underflow, or size_t.max
    // for several. A single exceptional row may be recovered separately.
    static if (vectors) size_t roundedResidual;
    T responseOrigin;
    T responseUnit;
    OlsNorm!T residual;
    OlsNorm!T explained;

    // Keep staged results disjoint from the optional input snapshot.
    size_t stagedEnd() const scope @safe pure nothrow @nogc
    {
        return layout.snapshot ? layout.snapshot : layout.work;
    }

    T[] equations(return scope T[] work, return scope T[] result) const scope
    {
        const count = layout.result - layout.equations;
        if (layout.staged) return work[stagedEnd - count .. stagedEnd];
        return result[layout.equations .. layout.result];
    }

    static if (full)
    {
        T[] design(return scope T[] work, return scope T[] result, size_t p) const scope
        {
            const n = layout.dims.observations;
            const start = layout.dims.workspace + n;
            if (layout.staged) return work[start .. start + p*n];
            return result[layout.data .. layout.data + p*n];
        }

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
        scope T[] normalized, T origin, T unit, size_t active, T first)
    {
        import mir.ndslice.slice: sliced;
        import mir.stat.internal.linearAlgebra.qr: tryQrApplyInPlace;
        const n = layout.dims.observations;
        const k = layout.dims.coefficients;
        const start = layout.dims.workspace;
        auto projected = work[start .. start + (vectors ? n : k)];
        rank = active;
        hasIntercept = intercept;
        responseOrigin = origin;
        responseUnit = unit;
        // The fixed first column is the constant direction. Omit its
        // projection for centered TSS. With no constant use all coordinates.
        explained = OlsNorm!T.from(projected[size_t(intercept) .. rank], unit);
        residual = OlsNorm!T.from(rhs[rank .. $], unit);
        static if (vectors)
        {
            rhs[0 .. rank] = 0;
            if (n == rank)
            {
                // The projection is the identity. Reapplying Q could lose
                // small responses even though every residual is zero.
                static if (full) projected[] = original(work, result, k - intercept)[];
                else projected[] = work[start + n .. start + 2*n];
            }
            else
            {
                // Undo just the reflectors used in the solve. Preserve the
                // complete factor below for subsequent estimability checks.
                projected[rank .. $] = 0;
                auto leading = factor.leading(rank);
                if (!tryQrApplyInPlace!false(leading, rhs.sliced) ||
                    !tryQrApplyInPlace!false(leading, projected.sliced))
                    return false;
                // Forming 1 - tau can erase a small first predictor.
                static if (!intercept)
                    if (k == 1) projected[0] = first * normalized[0];
                foreach (i; 0 .. n)
                {
                    const scaled = rhs[i];
                    rhs[i] *= unit;
                    // A wide response range can also prevent lifting
                    // subnormals before applying the reflectors.
                    if (fabs(rhs[i]) <= T.min_normal &&
                        ((unit < 1 && rhs[i] / unit != scaled) || (unit == 1 && scaled)))
                        roundedResidual = roundedResidual ? size_t.max : i + 1;
                    projected[i] = origin + projected[i] * unit;
                    if (!isFinite(rhs[i]) || !isFinite(projected[i])) return false;
                }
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
        }
        else foreach (j; 0 .. k)
        {
            auto column = result[4*k + j*k .. 4*k + (j+1)*k];
            column[0 .. j+1] = work[j*n .. j*n + j+1];
            column[j+1 .. $] = 0;
        }
        if (layout.staged)
        {
            // Original observations (when retained) and equations share
            // a contiguous suffix of the caller's work and result buffers.
            const firstStaged = stagedEnd - (layout.result - layout.data);
            const used = layout.equations - layout.data + (rank ? (rank+2)*(k-rank) : 0);
            result[layout.data .. layout.data+used] = work[firstStaged .. firstStaged+used];
        }
        static if (vectors)
        {
            result[layout.vectors .. layout.vectors + n] = rhs[];
            result[layout.vectors + n .. layout.weights] = projected[];
        }
        return true;
    }
}
