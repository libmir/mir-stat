/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.distribution.internal.fp_multivariate_normal;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.stat.distribution.internal.fp_location_scale: addOffset, distance, position;
import mir.stat.distribution.internal.fp_pi: guardedPi;
import mir.stat.distribution.internal.fp_scaled_probability: exponentBias, scaledDecay, scaledSqrt;
import mir.stat.distribution.internal.fp_shape_transform: ShapeTransform;
import mir.stat.internal.linearAlgebra.types: asView, Element, TrianglePolicy, CovarianceRepresentation;

// Alongside each signed result, evaluate the same triangular recurrence with
// absolute values. This retains the scale of prior errors when a small solve
// residual is amplified by a later off-diagonal entry.
private struct Component(uint bits)
{
    alias B = ShapeTransform!bits;
    alias Term = B.Term;
    Term value, magnitude;

    static Component centered(Fp!bits x, Fp!bits mean) @safe pure nothrow @nogc
    {
        const side = position(x, mean);
        if (!side) return Component.init;
        const d = distance!(B.work)(x, mean);
        return Component(Term(d, side < 0, true), Term(d, false, true));
    }

    void accumulate(Component rhs, Fp!bits factor, bool subtract) @safe pure nothrow @nogc
    {
        if (!factor.coefficient || !rhs.magnitude.present) return;
        const scale = B.S.from(factor);
        magnitude = B.combine(magnitude, Term(rhs.magnitude.value.multiply(scale), false, true));
        if (rhs.value.present)
            value = B.combine(value, Term(rhs.value.value.multiply(scale),
                rhs.value.negative ^ factor.sign ^ subtract, true));
    }

    void divide(B.S scale) @safe pure nothrow @nogc
    {
        if (value.present) value.value = value.value.divide(scale);
        if (magnitude.present) magnitude.value = magnitude.value.divide(scale);
    }
}

package(mir.stat.distribution) auto factorDensity(bool logarithmic, bool batch = false, X, C, M)(scope X x, scope C mean, scope auto ref M metric)
{
    alias T = Element!X;
    import std.traits: TemplateArgsOf;
    enum bits = TemplateArgsOf!T[0];
    alias Row = Component!bits;
    alias B = Row.B;
    alias S = B.S;
    enum precision = M.form == CovarianceRepresentation.inverseCovarianceCholesky;
    enum lower = M.triangle == TrianglePolicy.lower;
    const n = mean.length;
    auto factor = metric.storage.asView;
    assert(x.length!0 == n && factor.length!0 == n && factor.length!1 == n,
        "observation, mean and factor dimensions must agree");
    static if (batch) auto values = new T[x.length!1];
    if (!n)
    {
        static if (batch)
        {
            values[] = T(logarithmic ? 0 : 1);
            return values;
        }
        else return T(logarithmic ? 0 : 1);
    }

    const nan = T(false, long.max, UInt!bits(1));

    auto determinantRoot = S.from(T(1));
    foreach (i; 0 .. n)
    {
        const diagonal = factor[i, i];
        if (diagonal.isSpecial || diagonal.sign || !diagonal.coefficient)
        {
            static if (batch)
            {
                values[] = nan;
                return values;
            }
            else return nan;
        }
        determinantRoot = determinantRoot.multiply(S.from(diagonal));
    }

    const peak = densityPeak!(precision, bits)(n, determinantRoot);
    auto rows = new Row[n];
    static if (batch)
    {
        foreach (j, ref v; values)
            v = factorObservation!(logarithmic, precision, lower, bits)(x[0 .. $, j], mean, factor, peak, rows);
        return values;
    }
    else return factorObservation!(logarithmic, precision, lower, bits)(x, mean, factor, peak, rows);
}

private Fp!bits factorObservation(bool logarithmic, bool precision, bool lower, uint bits, X, C, F)(
    scope X x, scope C mean, scope F factor, ShapeTransform!(bits).Term peak, scope Component!(bits)[] rows)
{
    alias Row = Component!bits;
    alias B = Row.B;
    alias S = B.S;
    alias Term = B.Term;
    alias T = Fp!bits;
    const n = rows.length;
    const nan = T(false, long.max, UInt!bits(1));
    foreach (i; 0 .. n)
    {
        if (x[i].isSpecial || mean[i].isSpecial) return nan;
        rows[i] = Row.centered(x[i], mean[i]);
    }
    // Allow for rounding within each row and propagation through the solve.
    import core.bitop: bsr;
    const guard = 2 * (bsr(n) + 1) + 16;
    Term squares, rateError;
    foreach (i; 0 .. n)
    {
        Row row;
        static if (precision)
        {
            // Apply L.transpose or U to the centered observation.
            foreach (j; i .. n)
            {
                static if (lower) const f = factor[j, i];
                else const f = factor[i, j];
                if (f.isSpecial) return nan;
                row.accumulate(rows[j], f, false);
            }
        }
        else
        {
            // Forward substitution in L or U.transpose.
            row = rows[i];
            foreach (j; 0 .. i)
            {
                static if (lower) const f = factor[i, j];
                else const f = factor[j, i];
                if (f.isSpecial) return nan;
                row.accumulate(rows[j], f, true);
            }
            row.divide(S.from(factor[i, i]));
            rows[i] = row;
        }
        if (row.value.present)
            squares = B.combine(squares, Term(row.value.value.multiply(row.value.value), false, true));
        if (row.magnitude.present)
        {
            // If the row has absolute error delta, the error in half its
            // square is at most |z|*delta + delta^2/2, including at z = 0.
            auto delta = row.magnitude.value;
            delta.exponent += guard;
            delta.exponent -= B.work;
            auto quadratic = delta.multiply(delta);
            quadratic.exponent -= 1;
            rateError = B.combine(rateError, Term(quadratic, false, true));
            if (row.value.present)
                rateError = B.combine(rateError, Term(row.value.value.multiply(delta), false, true));
        }
    }

    return finishDensity!(logarithmic, bits)(peak, squares, rateError, guard);
}

private auto densityPeak(bool precision, uint bits)(size_t n, ShapeTransform!(bits).S determinantRoot)
{
    alias B = ShapeTransform!bits;
    alias S = B.S;
    alias Term = B.Term;
    auto twicePi = S.from(guardedPi!(B.work)());
    twicePi.exponent += 1;
    auto normalizer = scaledSqrt(twicePi, false).power(n);
    static if (precision) normalizer = normalizer.divide(determinantRoot);
    else normalizer = normalizer.multiply(determinantRoot);
    const logNorm = B.logarithm(normalizer);
    return logNorm.coefficient ? Term(S.from(logNorm), !logNorm.sign, true) : Term.init;
}

// Keep the normalizer and squared distance at working precision. absoluteError
// bounds the caller's estimated contribution to the error in the log density.
private Fp!bits finishDensity(bool logarithmic, uint bits)(
    ShapeTransform!(bits).Term peak, ShapeTransform!(bits).Term squares,
    ShapeTransform!(bits).Term absoluteError, uint guard) @safe pure nothrow @nogc
{
    alias T = Fp!bits;
    alias B = ShapeTransform!bits;
    alias S = B.S;
    alias Term = B.Term;
    const nan = T(false, long.max, UInt!bits(1));
    if (squares.present)
    {
        squares.value.exponent -= 1;
        squares.negative = true;
    }
    const result = B.combine(peak, squares);

    // Include arithmetic in the normalization, sum of squares and final
    // subtraction. Twice the larger error scale covers their sum.
    auto errorExponent = exponentBias;
    if (peak.present && peak.value.exponent > errorExponent) errorExponent = peak.value.exponent;
    if (squares.present && squares.value.exponent > errorExponent) errorExponent = squares.value.exponent;
    errorExponent += guard;
    errorExponent -= B.work;
    if (absoluteError.present && absoluteError.value.exponent > errorExponent)
        errorExponent = absoluteError.value.exponent;
    errorExponent += 1;
    static if (logarithmic)
    {
        if (!result.present || result.value.exponent < errorExponent + bits)
            return nan;
        return addOffset!bits(T(0), result.value, result.negative);
    }
    else
    {
        // Both rounding boundaries have log magnitude between 2^^62 and
        // 2^^63. On approach, compare the whole guarded interval before
        // requiring the absolute precision needed for exponentiation.
        if (result.present && result.value.exponent >= exponentBias + 63)
        {
            S midpoint;
            if (result.negative)
            {
                // Half the smallest positive result.
                midpoint = S.from(T(false, long.min, UInt!bits(1)));
                midpoint.exponent -= 1;
            }
            else
            {
                // Largest finite value plus half its ulp, on a wider grid.
                alias I = UInt!(bits + 64);
                const significand = (I(1) << (bits + 1)) - I(1);
                midpoint = S.from(Fp!(bits + 64)(false, long.max - 2, significand));
            }
            const boundary = S.from(B.logarithm(midpoint));
            const margin = B.combine(Term(result.value, false, true), Term(boundary, true, true));
            // Include rounding in the boundary logarithm and the comparison.
            const boundaryError = boundary.exponent + 8 - B.work;
            const comparisonError = boundaryError > errorExponent ? boundaryError : errorExponent;
            if (margin.present && !margin.negative && margin.value.exponent > comparisonError + 2)
                return result.negative ? T(0) : T(false, long.max, UInt!bits(0));
        }
        if (exponentBias < errorExponent + bits)
            return nan;
        if (!result.present) return T(1);
        auto magnitude = scaledDecay(result.value);
        if (!result.negative) magnitude = S.from(T(1)).divide(magnitude);
        return addOffset!bits(T(0), magnitude, false);
    }
}

// Absolute errors follow the scaled signed values through elimination. Each
// elementary operation allows several working ulps for coefficient rounding.
private struct GuardedEntry(uint bits)
{
    alias B = ShapeTransform!bits;
    alias Term = B.Term;
    Term value, error;

    @safe pure nothrow @nogc:

    static GuardedEntry exact(Fp!bits x)
    {
        return GuardedEntry(B.term(x));
    }

    static Term product(Term a, Term b)
    {
        return a.present && b.present ?
            Term(a.value.multiply(b.value), a.negative ^ b.negative, true) : Term.init;
    }

    static Term magnitude(Term t)
    {
        t.negative = false;
        return t;
    }

    // Round the positive radius outward. Its coefficient is normalized, so
    // adding two units covers a rounded sum/product/quotient and the one
    // additional rounding when converting back to working precision.
    static Term outward(Term t)
    {
        if (!t.present) return t;
        auto c = t.value.fraction.coefficient.toSize!(B.work + 64);
        c += 2;
        auto s = B.S.from(Fp!(B.work + 64)(c));
        s.exponent += t.value.exponent - exponentBias - B.work;
        return Term(s, false, true);
    }

    static Term boundSum(Term a, Term b)
    {
        if (!a.present) return b;
        if (!b.present) return a;
        return outward(B.combine(a, b));
    }

    static Term rounding(Term t)
    {
        if (t.present) t.value.exponent -= B.work - 4;
        return magnitude(t);
    }

    GuardedEntry add(GuardedEntry b, bool subtract = false)
    {
        if (subtract) b.value.negative = !b.value.negative;
        const v = B.combine(value, b.value);
        return GuardedEntry(v, boundSum(boundSum(error, b.error), rounding(v)));
    }

    GuardedEntry multiply(GuardedEntry b) const
    {
        const v = product(value, b.value);
        auto e = boundSum(outward(product(magnitude(value), b.error)),
            outward(product(magnitude(b.value), error)));
        e = boundSum(e, outward(product(error, b.error)));
        return GuardedEntry(v, boundSum(e, rounding(v)));
    }

    // A positive lower endpoint establishes that the exact pivot is
    // positive. Halving the computed endpoint covers its own rounding.
    Term pivotLowerBound() const
    {
        if (!value.present || value.negative) return Term.init;
        if (!error.present) return value;
        const lower = B.combine(value, Term(error.value, true, true));
        if (!lower.present || lower.negative) return Term.init;
        Term bound = lower;
        bound.value.exponent -= 1;
        return bound;
    }

    GuardedEntry divide(GuardedEntry pivot, Term lower)
    {
        auto v = value;
        if (v.present) v.value = v.value.divide(pivot.value.value);
        // |a/b - q| <= (e_a + |q| e_b + |a - q b|) / lower.
        auto e = boundSum(error, outward(product(magnitude(v), pivot.error)));
        e = boundSum(e, outward(product(rounding(v), pivot.value)));
        if (e.present) e = outward(Term(e.value.divide(lower.value), false, true));
        return GuardedEntry(v, e);
    }
}

private struct RawFactor(uint bits)
{
    GuardedEntry!(bits)[][] columns;
    ShapeTransform!(bits).S determinant;
    ShapeTransform!(bits).Term logError;
    size_t failedPivot;
    bool unresolved;
}

package(mir.stat.distribution) auto factorRawMetric(M)(scope auto ref M metric)
{
    import std.traits: TemplateArgsOf;
    auto matrix = metric.storage.asView;
    alias T = Element!(typeof(matrix));
    enum bits = TemplateArgsOf!T[0];
    alias E = GuardedEntry!bits;
    alias B = E.B;
    alias S = B.S;
    alias Term = E.Term;
    const n = matrix.length!0;
    RawFactor!bits result;
    // Column i stores D[i] followed by the multipliers L[j,i]. In the
    // trailing columns, keep the Schur complement at working precision.
    result.columns = new E[][n];
    // A nonfinite entry at (i,j) excludes the leading minor of order
    // j+1. Earlier leading minors still need their positivity checks.
    size_t leading = n;
    for (size_t i = 0; i < leading; ++i)
    {
        result.columns[i] = new E[leading - i];
        foreach (j; i .. leading)
        {
            static if (M.triangle == TrianglePolicy.lower) const a = matrix[j, i];
            else const a = matrix[i, j];
            if (a.isSpecial)
            {
                leading = j;
                break;
            }
            result.columns[i][j - i] = E.exact(a);
        }
    }
    result.determinant = S.from(T(1));
    foreach (i, col; result.columns[0 .. leading])
    {
        const pivot = col[0];
        const lower = pivot.pivotLowerBound;
        if (!lower.present)
        {
            result.failedPivot = i + 1;
            // If even the upper endpoint is nonpositive, the covariance
            // is invalid. An interval spanning zero is inconclusive.
            const upper = B.combine(pivot.value, pivot.error);
            result.unresolved = upper.present && !upper.negative;
            return result;
        }
        result.determinant = result.determinant.multiply(pivot.value.value);
        if (pivot.error.present)
        {
            // Bound the log determinant contribution by integrating
            // 1/(2x) down to the positive lower endpoint.
            auto relative = pivot.error.value.divide(lower.value);
            relative.exponent -= 1;
            result.logError = E.boundSum(result.logError, E.outward(Term(relative, false, true)));
        }
        foreach (j; i + 1 .. leading)
        {
            const multiplier = col[j - i].divide(pivot, lower);
            foreach (k; j .. leading)
                result.columns[j][k - j] = result.columns[j][k - j].add(multiplier.multiply(col[k - i]), true);
            col[j - i] = multiplier;
        }
    }

    if (leading < n) result.failedPivot = leading + 1;

    return result;
}

package(mir.stat.distribution) auto rawDensity(bool logarithmic, bool batch = false, X, C, M)(scope X x, scope C mean, scope auto ref M metric, out size_t failedPivot)
{
    import std.traits: TemplateArgsOf;
    alias T = Element!X;
    enum bits = TemplateArgsOf!T[0];
    alias E = GuardedEntry!bits;
    enum precision = M.form == CovarianceRepresentation.inverseCovariance;
    auto matrix = metric.storage.asView;
    const n = mean.length;
    assert(x.length!0 == n && matrix.length!0 == n && matrix.length!1 == n,
        "observation, mean and matrix dimensions must agree");
    if (!n)
    {
        static if (batch)
        {
            auto values = new T[x.length!1];
            values[] = T(logarithmic ? 0 : 1);
            return values;
        }
        else return T(logarithmic ? 0 : 1);
    }

    auto factor = factorRawMetric(metric);
    failedPivot = factor.failedPivot;
    if (failedPivot)
    {
        static if (batch) return (T[]).init;
        else return T(false, long.max, UInt!bits(1));
    }
    const peak = densityPeak!(precision, bits)(n, scaledSqrt(factor.determinant, false));
    auto z = new E[n];
    static if (batch)
    {
        auto values = new T[x.length!1];
        foreach (j, ref v; values)
            v = rawObservation!(logarithmic, precision, bits)(x[0 .. $, j], mean, factor.columns, peak, factor.logError, z);
        return values;
    }
    else return rawObservation!(logarithmic, precision, bits)(x, mean, factor.columns, peak, factor.logError, z);
}

private Fp!bits rawObservation(bool logarithmic, bool precision, uint bits, X, C)(scope X x, scope C mean,
    scope GuardedEntry!(bits)[][] columns, ShapeTransform!(bits).Term peak,
    ShapeTransform!(bits).Term logError, scope GuardedEntry!(bits)[] z)
{
    import core.bitop: bsr;
    alias T = Fp!bits;
    alias E = GuardedEntry!bits;
    const n = z.length;
    foreach (i; 0 .. n)
    {
        if (x[i].isSpecial || mean[i].isSpecial) return T(false, long.max, UInt!bits(1));
        z[i] = E.exact(x[i]).add(E.exact(mean[i]), true);
    }
    E squares;
    foreach (i, col; columns)
    {
        auto row = z[i];
        foreach (j; i + 1 .. n)
        {
            static if (precision) row = row.add(col[j - i].multiply(z[j]));
            else z[j] = z[j].add(col[j - i].multiply(row), true);
        }
        auto square = row.multiply(row);
        static if (precision) square = square.multiply(col[0]);
        else square = square.divide(col[0], col[0].pivotLowerBound);
        squares = squares.add(square);
    }
    if (squares.error.present) squares.error.value.exponent -= 1;
    return finishDensity!(logarithmic, bits)(peak,
        squares.value, E.boundSum(logError, squares.error), 2 * (bsr(n) + 1) + 16);
}
