/++
Writer-based regression summary formatting.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.summary_format;

import mir.stat.regression.summaries: SummaryFormat;
import mir.format: print;
import std.range.primitives: put;

// A finite real has at most 36 round-trip digits (binary128), plus a
// sign, decimal point and exponent, or at most four leading zeros.
private struct Cell
{
    char[64] bytes = void;
    size_t length;

    void put(scope const(char)[] s) @safe pure nothrow @nogc
    {
        bytes[length .. length+s.length] = s[];
        length += s.length;
    }

    @property const(char)[] text() const return @safe pure nothrow @nogc
    {
        return bytes[0 .. length];
    }
}

private Cell number(T)(T value, SummaryFormat options) @safe pure nothrow @nogc
{
    import mir.bignum.decimal: Decimal;
    import std.math: fabs, isNaN;
    Cell cell;
    if (isNaN(value))
    {
        cell.put("NA");
        return cell;
    }
    if (value < 0) cell.put("-");
    if (fabs(value) == T.infinity)
    {
        cell.put("Inf");
        return cell;
    }

    // Use the same shortest decimal as mir.format.print, preserving the
    // exponent range of real. Round its digits once, with ties to even.
    auto decimal = Decimal!(T.mant_dig < 64 ? 1 : 2)(fabs(value));
    Cell digits;
    decimal.coefficient.toString(digits);
    int exponent = cast(int)(decimal.exponent + digits.length - 1);
    const p = options.precision;
    if (digits.length > p)
    {
        const next = digits.bytes[p];
        const up = next > '5' || (next == '5' &&
            (digits.length > p+1 || (digits.bytes[p-1] & 1)));
        digits.length = p;
        if (up)
        {
            size_t i = p;
            while (i && digits.bytes[i-1] == '9') digits.bytes[--i] = '0';
            if (i) ++digits.bytes[i-1];
            else
            {
                digits.bytes[0] = '1';
                ++exponent;
            }
        }
        while (digits.length > 1 && digits.bytes[digits.length-1] == '0') --digits.length;
    }

    const d = digits.text;
    if (options.scientific || exponent < -4 || exponent >= cast(int) p)
    {
        cell.put(d[0 .. 1]);
        if (d.length > 1)
        {
            cell.put(".");
            cell.put(d[1 .. $]);
        }
        cell.put(exponent < 0 ? "e" : "e+");
        print(cell, exponent);
    }
    else if (exponent < 0)
    {
        cell.put("0.");
        foreach (i; 0 .. -1-exponent) cell.put("0");
        cell.put(d);
    }
    else
    {
        const point = cast(size_t) exponent + 1;
        if (point < d.length)
        {
            cell.put(d[0 .. point]);
            cell.put(".");
            cell.put(d[point .. $]);
        }
        else
        {
            cell.put(d);
            foreach (i; d.length .. point) cell.put("0");
        }
    }
    return cell;
}

private void spaces(W)(ref W writer, size_t count)
{
    enum padding = "                                ";
    while (count >= padding.length)
    {
        put(writer, padding);
        count -= padding.length;
    }
    put(writer, padding[0 .. count]);
}

// Count UTF-8 code points. Terminal widths of combining marks and
// double-width characters depend on the display.
private size_t labelWidth(string name) @safe pure nothrow @nogc
{
    size_t n;
    foreach (char c; name) n += (c & 0xc0) != 0x80;
    return n;
}

private Cell defaultName(size_t index) @safe pure nothrow @nogc
{
    Cell name;
    name.put("x");
    print(name, index + 1);
    return name;
}

// Measure each column first. Reformatting the stored numbers avoids
// allocating an array of strings proportional to the number of rows.
private void coefficientTable(W, T)(ref W writer, scope const(T)[] rows,
    bool intercept, scope const(string)[] names, SummaryFormat options)
{
    import std.algorithm.comparison: max;
    static immutable string[4] headers = ["Estimate", "Std. Error", "t value", "Pr(>|t|)"];
    enum constant = "(Intercept)";
    enum term = "Term";
    const k = rows.length / headers.length;
    size_t nameWidth = intercept ? constant.length : term.length;
    if (names.length)
        foreach (name; names) nameWidth = max(nameWidth, labelWidth(name));
    else if (k > intercept)
        nameWidth = max(nameWidth, defaultName(k - intercept - 1).length);
    size_t[headers.length] widths;
    foreach (j, label; headers)
    {
        widths[j] = label.length;
        foreach (value; rows[j*k .. (j+1)*k])
            widths[j] = max(widths[j], number(value, options).length);
    }
    put(writer, term);
    spaces(writer, nameWidth - term.length);
    foreach (j, label; headers)
    {
        spaces(writer, 2 + widths[j] - label.length);
        put(writer, label);
    }
    foreach (i; 0 .. k)
    {
        put(writer, "\n");
        size_t length;
        if (!i && intercept)
        {
            put(writer, constant);
            length = constant.length;
        }
        else if (names.length)
        {
            const name = names[i-intercept];
            put(writer, name);
            length = labelWidth(name);
        }
        else
        {
            auto name = defaultName(i-intercept);
            put(writer, name.text);
            length = name.length;
        }
        if (nameWidth > length) spaces(writer, nameWidth - length);
        foreach (j, width; widths)
        {
            auto value = number(rows[j*k+i], options);
            // A callback can change borrowed data after the width pass.
            spaces(writer, 2 + max(width, value.length) - value.length);
            put(writer, value.text);
        }
    }
}

private void scalar(W, T)(ref W writer, string label, T value, SummaryFormat options)
{
    put(writer, label);
    auto cell = number(value, options);
    put(writer, cell.text);
}

private void count(W)(ref W writer, size_t value)
{
    Cell cell;
    print(cell, value);
    put(writer, cell.text);
}

package(mir.stat.regression) void writeSummary(W, S)(ref W writer, scope const S report,
    scope const(string)[] names, SummaryFormat options)
{
    if (!report.coefficientCount)
    {
        put(writer, "Uninitialized OLS summary");
        return;
    }
    put(writer, "Ordinary least squares");
    if (!report.hasIntercept) put(writer, " (no intercept)");
    put(writer, "\nObservations  ");
    count(writer, report.observations);
    put(writer, "    Residual df  ");
    count(writer, report.residualDegreesOfFreedom);
    if (report.rankDeficient)
    {
        put(writer, "\nRank  ");
        count(writer, report.rank);
        put(writer, " of ");
        count(writer, report.coefficientCount);
        put(writer, "    Aliased coefficients  ");
        count(writer, report.coefficientCount - report.rank);
    }
    import mir.stat.regression.inference: CovarianceEstimator;
    alias C = CovarianceEstimator;
    const estimator = report.covarianceEstimator;
    final switch (estimator)
    {
        case C.classical: break;
        case C.hc0: put(writer, "\nCovariance estimator  HC0"); break;
        case C.hc1: put(writer, "\nCovariance estimator  HC1"); break;
        case C.hc2: put(writer, "\nCovariance estimator  HC2"); break;
        case C.hc3: put(writer, "\nCovariance estimator  HC3"); break;
    }
    put(writer, "\n\n");
    coefficientTable(writer, report.values.lightScope.field, report.hasIntercept, names, options);
    scalar(writer, "\n\nResidual standard error  ", report.residualStandardError, options);
    scalar(writer, report.hasIntercept ? "\nR-squared  " : "\nUncentered R-squared  ", report.rSquared, options);
    scalar(writer, "    Adjusted R-squared  ", report.adjustedRSquared, options);
    const test = report.fTest;
    put(writer, estimator == C.classical ? "\nF(" : "\nClassical F(");
    count(writer, test.numeratorDegreesOfFreedom);
    put(writer, ", ");
    count(writer, test.denominatorDegreesOfFreedom);
    scalar(writer, ")  ", test.statistic, options);
    scalar(writer, "    p-value  ", test.pValue, options);
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    import mir.stat.regression.summaries: OlsSummary, FormattedOlsSummary;
    alias Report = OlsSummary!double;
    static assert(!__traits(compiles,
        FormattedOlsSummary!Report(Report.init, null, SummaryFormat(0))));
    static foreach (T; AliasSeq!(float, double, real))
    {{
        enum two = SummaryFormat(2);
        assert(number(T(1.25), two).text == "1.2");
        assert(number(T(-1.75), two).text == "-1.8");
        assert(number(T(9.99), two).text == "10");
        assert(number(T(99.9), two).text == "1e+2");
        assert(number(T(0.0001), two).text == "0.0001");
        assert(number(T(0.00001), two).text == "1e-5");
        assert(number(T(0), two).text == "0");
        assert(number(-T(0), two).text == "0");
        assert(number(T(123), SummaryFormat(2, true)).text == "1.2e+2");
        assert(number(T(1.251), two).text == "1.3");
        assert(number(T(1.996), two).text == "2");
        assert(number(T.nan, two).text == "NA");
        assert(number(-T.infinity, two).text == "-Inf");
        assert(number(T.infinity, two).text == "Inf");
        assert(number(T.max, SummaryFormat(36)).text != "Inf");
        assert(number(T.min_normal * T.epsilon, two).text != "0");
    }}
    assert(labelWidth("température") == 11);
}
