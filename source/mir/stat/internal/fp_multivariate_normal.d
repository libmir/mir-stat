/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.internal.fp_multivariate_normal;

import mir.bignum.fixed: UInt;
import mir.bignum.fp: Fp;
import mir.stat.internal.fp_location_scale: addOffset, distance, position;
import mir.stat.internal.fp_pi: guardedPi;
import mir.stat.internal.fp_scaled_probability: exponentBias, scaledSqrt;
import mir.stat.internal.fp_shape_transform: ShapeTransform;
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

package(mir.stat) auto factorDensity(X, C, M)(scope X x, scope C mean, scope auto ref M metric)
{
    alias T = Element!X;
    import std.traits: TemplateArgsOf;
    enum bits = TemplateArgsOf!T[0];
    alias Row = Component!bits;
    alias B = Row.B;
    alias S = B.S;
    alias Term = B.Term;
    enum precision = M.form == CovarianceRepresentation.inverseCovarianceCholesky;
    enum lower = M.triangle == TrianglePolicy.lower;
    const n = x.length;
    auto factor = metric.storage.asView;
    assert(mean.length == n && factor.length!0 == n && factor.length!1 == n,
        "observation, mean and factor dimensions must agree");
    if (!n) return T(0);

    const nan = T(false, long.max, UInt!bits(1));
    auto rows = new Row[n];
    auto determinantRoot = S.from(T(1));
    foreach (i; 0 .. n)
    {
        if (x[i].isSpecial || mean[i].isSpecial) return nan;
        rows[i] = Row.centered(x[i], mean[i]);
        const diagonal = factor[i, i];
        if (diagonal.isSpecial || diagonal.sign || !diagonal.coefficient) return nan;
        determinantRoot = determinantRoot.multiply(S.from(diagonal));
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

    auto twicePi = S.from(guardedPi!(B.work)());
    twicePi.exponent += 1;
    auto normalizer = scaledSqrt(twicePi, false).power(n);
    static if (precision) normalizer = normalizer.divide(determinantRoot);
    else normalizer = normalizer.multiply(determinantRoot);
    const logNorm = B.logarithm(normalizer);
    const peak = logNorm.coefficient ? Term(S.from(logNorm), !logNorm.sign, true) : Term.init;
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
    if (rateError.present && rateError.value.exponent > errorExponent)
        errorExponent = rateError.value.exponent;
    errorExponent += 1;
    if (!result.present || result.value.exponent < errorExponent + bits)
        return nan;
    return addOffset!bits(T(0), result.value, result.negative);
}
