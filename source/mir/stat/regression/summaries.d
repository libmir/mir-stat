/++
Numerical summaries of ordinary least squares fits.

Import `mir.stat.regression` and call `fit.summary` on any storage policy.
Each coefficient uses one triangular solve for its standard error, t-statistic
and two-sided probability. The summary copies the estimates and scalar
statistics and retains neither the fitted model nor its factorization.
The conventions for undefined statistics match $(MREF mir,stat,regression,inference).

Print the report with `writeln(fit.summary)` or `writefln("%s", fit.summary)`.
Formatting only reads stored results. The table uses NA for undefined
statistics and Inf for infinity. Small nonzero probabilities use scientific
notation. Without an intercept both R-squared statistics are uncentered.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.summaries;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.regression.coefficients: regressionBuffer;
import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.inference: OlsFTest, tryFTest, isFit, Scalar;
import mir.stat.regression.internal.inference: Measure, coefficientsInto;
import mir.stat.regression.internal.ols: validateResult;
import mir.stat.regression.internal.summary_format: writeSummary;

/// Display options for regression summaries. These do not affect inference.
struct SummaryFormat
{
    /// Maximum significant digits (1 to 36) of Mir's shortest decimal.
    uint precision = 5;
    /// Always use scientific notation. Otherwise use it for decimal
    /// exponents below -4 or at least the requested precision.
    bool scientific;
}

private bool validPredictorName(string name) @safe pure nothrow @nogc
{
    import std.typecons: Yes;
    import std.utf: decode, replacementDchar;
    if (!name.length) return false;
    size_t i;
    while (i < name.length)
    {
        const start = i;
        const c = decode!(Yes.useReplacementDchar)(name, i);
        // Distinguish a literal U+FFFD from a decoding error.
        if (c == replacementDchar && name[start .. i] != "\ufffd") return false;
        if (c < ' ' || c == 127 || c == '\u0085' || c == '\u2028' || c == '\u2029')
            return false;
    }
    return true;
}

/++
Classical OLS results in original coefficient order. The four read-only
vectors share one allocation. GC and reference-counted results can outlive
the fit. Copies and views of an RC result retain its storage. Custom and
caller-owned results require the backing storage to remain alive and unchanged.
+/
struct OlsSummary(T, Allocation allocation = Allocation.gc, bool callerOwned = false)
{
    /// Whether this summary borrows the output of summaryWithWorkspace.
    enum borrowed = callerOwned;

    package(mir.stat.regression) AllocatedSlice!(allocation, T, 1) values;
    private size_t n, numericalRank;
    private bool intercept;
    private T error, r2, adjusted;
    private OlsFTest!T test;

    /// Number of observations used for estimation.
    @property size_t observations() const { return n; }
    /// Number of explanatory variables, excluding the optional constant.
    @property size_t predictors() const { return coefficientCount - hasIntercept; }
    /// Number of original coefficients, including the optional intercept.
    @property size_t coefficientCount() const { return values.length / 4; }
    /// Numerical rank of the fitted design.
    @property size_t rank() const { return numericalRank; }
    /// Whether any original coefficient was omitted from the solve.
    @property bool rankDeficient() const { return rank < coefficientCount; }
    /// Query an original coefficient index, counting the intercept first.
    bool isAliased(size_t index) const scope
    {
        import std.math: isNaN;
        assert(index < coefficientCount);
        return isNaN(values.lightScope[0 .. coefficientCount][index]);
    }
    /// Whether the model includes a constant.
    @property bool hasIntercept() const { return intercept; }
    /// Observations minus rank.
    @property size_t residualDegreesOfFreedom() const { return n - rank; }
    /// Estimates, with the intercept first when included.
    @property auto coefficients() const { return values.lightConst[0 .. coefficientCount]; }
    /// Classical coefficient standard errors.
    @property auto standardErrors() const { return values.lightConst[coefficientCount .. 2*coefficientCount]; }
    /// Signed t-statistics testing each coefficient against zero.
    @property auto tStatistics() const { return values.lightConst[2*coefficientCount .. 3*coefficientCount]; }
    /// Two-sided Student t probabilities.
    @property auto pValues() const { return values.lightConst[3*coefficientCount .. 4*coefficientCount]; }
    /// Estimated residual standard deviation.
    @property T residualStandardError() const { return error; }
    /// Explained fraction of centered or uncentered variation.
    @property T rSquared() const { return r2; }
    /// R-squared adjusted for the residual degrees of freedom.
    @property T adjustedRSquared() const { return adjusted; }
    /// Joint test of all slopes against zero.
    @property OlsFTest!T fTest() const { return test; }

    /// Stream the default report. The writer determines the inferred attributes.
    void toString(W)(ref W writer) const scope
    {
        writeSummary(writer, this, null, SummaryFormat.init);
    }

    /++
    Choose predictor names and display precision without recomputing statistics.
    Omit names to use x1, x2, ... or pass one nonempty UTF-8 name per predictor
    in original order, excluding the intercept. ASCII control characters and
    Unicode line breaks are invalid. Padding counts one column per Unicode code point.

    The formatted view copies the summary descriptor and borrows the name
    array. Keep the names and any caller-owned or custom storage alive and
    unchanged throughout its use. Throws RegressionException for invalid input.
    For stack-backed names under DIP1000, use `view.toString(writer)` or
    `mir.format.text(view)` if Phobos rejects passing a scoped view to writeln.
    +/
    auto formatted(return scope const(string)[] names = null,
        SummaryFormat options = SummaryFormat.init) const return scope
    {
        return tryFormatted(names, options).orThrow();
    }

    /// Checked form of formatted. The view does not allocate or write output.
    auto tryFormatted(return scope const(string)[] names = null,
        SummaryFormat options = SummaryFormat.init) const return scope
    {
        alias View = FormattedOlsSummary!OlsSummary;
        alias Result = RegressionResult!View;
        if (!coefficientCount) return Result(RegressionStatus.uninitialized);
        if (!options.precision || options.precision > 36)
            return Result(RegressionStatus.invalidPrecision);
        if (names.length && names.length != predictors)
            return Result(RegressionStatus.invalidPredictorNames);
        foreach (name; names)
            if (!validPredictorName(name)) return Result(RegressionStatus.invalidPredictorNames);
        return Result(RegressionStatus.success, View(this, names, options));
    }

    private void capture(M)(scope ref const M fit) scope
    {
        n = fit.observations;
        numericalRank = fit.rank;
        intercept = fit.hasIntercept;
        error = fit.residualStandardError;
        r2 = fit.rSquared;
        adjusted = fit.adjustedRSquared;
        test = tryFTest(fit).value;
    }
}

/// Printable view returned by OlsSummary.formatted.
struct FormattedOlsSummary(S)
{
    private const(S) report;
    private const(string[]) names;
    private const SummaryFormat options;

    // Keep construction behind tryFormatted's validation.
    private this(return scope const S report, return scope const(string)[] names,
        SummaryFormat options) @safe pure nothrow @nogc
    {
        this.report = report;
        this.names = names;
        this.options = options;
    }

    /// Stream the table to an output range without allocating a report string.
    void toString(W)(ref W writer) const scope
    {
        writeSummary(writer, report, names, options);
    }
}

// Use the estimates row as the solve vector, then overwrite it with
// the original coefficients. A fit already stores at least 4*k values.
private RegressionStatus collect(M, T)(scope ref const M fit, scope T[] block)
{
    const k = fit.coefficientCount;
    auto status = coefficientsInto!(Measure.report)(fit, block[k .. $], block[0 .. k]);
    if (status == RegressionStatus.success) block[0 .. k] = fit.values.lightScope.field[0 .. k];
    return status;
}

/// Compute a GC-owned summary. Throws RegressionException on failure.
auto summary(M)(scope auto ref const M fit) if (isFit!M)
{
    return trySummary(fit).orThrow();
}

/// Checked GC-owned summary.
auto trySummary(M)(scope auto ref const M fit) if (isFit!M)
{
    int unused;
    return allocateSummary!(Allocation.gc)(fit, unused);
}

/// Compute a reference-counted summary.
auto rcSummary(M)(scope auto ref const M fit) if (isFit!M)
{
    return tryRcSummary(fit).orThrow();
}

/// Checked reference-counted summary.
auto tryRcSummary(M)(scope auto ref const M fit) if (isFit!M)
{
    int unused;
    return allocateSummary!(Allocation.rc)(fit, unused);
}

/++
Compute a custom-allocated summary. Call `disposeSummary` once after
the last use of all copies and views. The allocator must supply a
disjoint aligned block of the requested size and nonthrowing disposal.
+/
auto makeSummary(M, A)(scope auto ref const M fit, auto ref A allocator) if (isFit!M)
{
    return tryMakeSummary(fit, allocator).orThrow();
}

/// Checked custom summary. Exceptions from the allocator propagate.
auto tryMakeSummary(M, A)(scope auto ref const M fit, auto ref A allocator) if (isFit!M)
{
    return allocateSummary!(Allocation.custom)(fit, allocator);
}

/// Release a custom summary and reset its descriptor.
void disposeSummary(A, T)(auto ref A allocator, ref OlsSummary!(T, Allocation.custom) report)
{
    import std.experimental.allocator: dispose;
    if (!report.coefficientCount) return;
    allocator.dispose(report.values.field);
    report = typeof(report).init;
}

private auto allocateSummary(Allocation policy, M, A)(scope ref const M model, ref A allocator)
{
    alias T = Scalar!M;
    alias Summary = OlsSummary!(T, policy);
    alias Result = RegressionResult!Summary;
    // The allocator may replace the caller's RC fit.
    scope auto fit = model;
    if (!fit.coefficientCount) return Result(RegressionStatus.uninitialized);
    Summary report;
    auto status = RegressionStatus.success;
    report.values = regressionBuffer!(policy, T)(allocator, 4*fit.coefficientCount,
        RegressionStatus.insufficientStorage, status);
    if (status != RegressionStatus.success) return Result(status);
    static if (policy == Allocation.custom) bool transferred;
    scope(exit) static if (policy == Allocation.custom)
        if (!transferred) disposeSummary(allocator, report);
    static if (policy == Allocation.custom)
    {
        status = validateResult(fit.values.lightScope.field, fit.order.lightScope.field, report.values.field);
        if (status != RegressionStatus.success) return Result(status);
    }
    status = collect(fit, report.values.lightScope.field);
    if (status != RegressionStatus.success) return Result(status);
    report.capture(fit);
    static if (policy == Allocation.custom) transferred = true;
    return Result(status, report);
}

/++
Compute a summary using caller storage. For k = fit.coefficientCount, supply exactly
4*k output elements and at least 4*k scratch elements. The used buffers
must be disjoint from each other and the fit. Only scratch may change
on failure. Successful reuse of the output invalidates any previous
summary or view borrowing it. The scratch can be reused immediately.
+/
auto summaryWithWorkspace(M, T)(scope auto ref const M fit,
    return scope T[] output, scope T[] work) if (isFit!M && is(T == Scalar!M))
{
    return trySummaryWithWorkspace(fit, output, work).orThrow();
}

/// Checked caller-owned summary. The native D path allocates no memory.
auto trySummaryWithWorkspace(M, T)(scope auto ref const M fit,
    return scope T[] output, scope T[] work) if (isFit!M && is(T == Scalar!M))
{
    import mir.ndslice.slice: sliced;
    alias Summary = OlsSummary!(T, Allocation.gc, true);
    alias Result = RegressionResult!Summary;
    if (!fit.coefficientCount) return Result(RegressionStatus.uninitialized);
    const count = 4*fit.coefficientCount;
    if (output.length != count) return Result(RegressionStatus.invalidStorage);
    if (work.length < count) return Result(RegressionStatus.insufficientWorkspace);
    auto block = work[0 .. count];
    auto status = validateResult(fit.values.lightScope.field, fit.order.lightScope.field, output, block);
    if (status != RegressionStatus.success) return Result(status);
    status = collect(fit, block);
    if (status != RegressionStatus.success) return Result(status);
    Summary report;
    report.capture(fit);
    output[] = block[];
    report.values = output.sliced;
    return Result(status, report);
}

/// Aliased rows remain in the original order and display as NA.
version(mir_stat_test_regression)
unittest
{
    import mir.stat.regression;
    import mir.format: text;
    import std.algorithm: canFind;
    import std.math: isNaN;
    double[3] x = [0, 0, 0], y = [2, 1, 6];
    auto report = ols(x[], y[]).summary;
    assert(report.rankDeficient && report.rank == 1 && report.coefficientCount == 2);
    assert(!report.isAliased(0) && report.isAliased(1));
    assert(isNaN(report.coefficients[1]) && isNaN(report.standardErrors[1]));
    assert(isNaN(report.tStatistics[1]) && isNaN(report.pValues[1]));
    auto printed = text(report.formatted(["redundant"]));
    assert(printed.canFind("Rank  1 of 2    Aliased coefficients  1"));
    assert(printed.canFind("redundant") && printed.canFind("NA"));
    auto emptyDesign = ols!"~ . - 1"(x[], y[]).summary;
    assert(emptyDesign.rank == 0 && emptyDesign.isAliased(0));
    assert(text(emptyDesign).canFind("Rank  0 of 1"));
}

/// Compute all coefficient statistics from a compact fit.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols!(OlsStorage.compact)(x[], y[]);
    auto report = fit.summary;
    assert(report.observations == 3 && report.rank == 2 && report.coefficientCount == 2);
    assert(report.hasIntercept && report.predictors == 1);
    assert(report.residualDegreesOfFreedom == 1);
    assert(fabs(report.coefficients[1] - 2) < 1e-14);
    assert(fabs(report.standardErrors[1] - sqrt(3.0)) < 1e-14);
    assert(fabs(report.tStatistics[1] - 2/sqrt(3.0)) < 1e-14);
    assert(fabs(report.fTest.pValue - report.pValues[1]) < 1e-14);
    assert(report.rSquared == fit.rSquared);
    assert(report.adjustedRSquared == fit.adjustedRSquared);
    assert(report.residualStandardError == fit.residualStandardError);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: isNaN, ldexp;
    import std.meta: AliasSeq;
    import std.exception: assertThrown;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[8] x = [10, 12, 10, 10, 0, 1, 1, 0];
        T[4] y = [0, 5, 3, 2];
        const fit = rcOls!(OlsStorage.comprehensive)(x[].sliced(2, 4), y[]);
        assert(fit.permutation[1] == 2);
        auto report = fit.rcSummary;
        assert(report.coefficients == fit.coefficients);
        assert(report.standardErrors == fit.standardErrors);
        assert(report.tStatistics == fit.tStatistics);
        assert(report.pValues == fit.pValues);
        assert(report.fTest == fit.fTest);
        static assert(!__traits(compiles, { report.coefficients[0] = 2; }));
        auto copy = report;
        auto view = copy.pValues;
        report = typeof(report).init;
        assert(copy.coefficients == fit.coefficients);
        copy = typeof(copy).init;
        assert(view == fit.pValues);

        auto saturated = ols(y[0 .. 2], y[0 .. 2]).summary;
        assert(!saturated.residualDegreesOfFreedom && isNaN(saturated.standardErrors[0]));
        assert(isNaN(saturated.tStatistics[1]) && isNaN(saturated.pValues[0]));
        assert(isNaN(saturated.fTest.statistic) && isNaN(saturated.adjustedRSquared));
        auto constant = ols!"~ 1"(x[0 .. 4], y[]).summary;
        assert(constant.rank == 1 && !constant.predictors && isNaN(constant.fTest.pValue));
        auto exact = ols!"~ . - 1"(y[], y[]).summary;
        assert(!exact.hasIntercept && exact.predictors == 1 && exact.rSquared == 1);
    }}
    // Neither the rounded estimate nor its standard error can recover t.
    double[2] axis = [ldexp(1.0, 1022), 0];
    double[2] y = [ldexp(3.0, -54), ldexp(1.0, -54)];
    auto tiny = ols!"~ . - 1"(axis[], y[]).summary;
    assert(tiny.standardErrors[0] == 0 && tiny.tStatistics[0] == 3);

    OlsFit!double empty;
    assert(empty.trySummary.status == RegressionStatus.uninitialized);
    assertThrown!RegressionException(empty.summary);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    alias S = RegressionStatus;
    enum sizes = olsWorkspaceSize!double(1, 3);
    double[sizes.result] data;
    double[sizes.work] scratch;
    size_t[sizes.order] order;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto model = tryOlsWithWorkspace(x[], y[], data[], scratch[], order[]);
    assert(model.status == S.success);
    auto fit = model.value;
    double[8] output = 42;
    double[9] work = 17;
    assert(typeof(fit).init.trySummaryWithWorkspace(output[], work[]).status == S.uninitialized);
    assert(fit.trySummaryWithWorkspace(output[1 .. $], work[]).status == S.invalidStorage);
    assert(fit.trySummaryWithWorkspace(output[], work[0 .. 7]).status == S.insufficientWorkspace);
    assert(fit.trySummaryWithWorkspace(output[], output[]).status == S.invalidStorage);
    assert(fit.trySummaryWithWorkspace(data[0 .. 8], work[]).status == S.invalidStorage);
    assert(fit.trySummaryWithWorkspace(output[], data[]).status == S.invalidStorage);
    foreach (v; output) assert(v == 42);
    auto checked = fit.trySummaryWithWorkspace(output[], work[]);
    assert(checked.status == S.success && work[$-1] == 17);
    auto report = checked.value;
    static assert(report.borrowed);
    assert(report.coefficients.field is output[0 .. 2]);
    auto owner = fit.tryRcSummary;
    assert(owner.status == S.success);
    work[] = 0;
    data[] = 0;
    assert(report.standardErrors == owner.value.standardErrors);
    assert(report.tStatistics == owner.value.tStatistics);
    assert(report.pValues == owner.value.pValues);
    assert(report.coefficients[1] != 0 && report.rSquared == owner.value.rSquared);

    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape(OlsFit!double fit) @safe
        {
            double[8] result, work;
            return fit.trySummaryWithWorkspace(result[], work[]);
        }
    }));
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: ldexp;
    alias S = RegressionStatus;
    static struct Allocator
    {
        size_t live;
        bool enabled;
        Exception failure;
        void delegate() callback;
        void[] allocate(size_t bytes)
        {
            if (failure !is null) throw failure;
            if (!enabled) return null;
            if (callback !is null) callback();
            assert(!live);
            live = bytes;
            return Mallocator.instance.allocate(bytes);
        }
        bool deallocate(void[] block) nothrow
        {
            assert(live == block.length);
            live = 0;
            return Mallocator.instance.deallocate(block);
        }
    }
    Allocator allocator;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = rcOls(x[], y[]);
    auto expected = fit.summary;
    assert(fit.tryMakeSummary(allocator).status == S.insufficientStorage);
    allocator.failure = new Exception("summary allocation");
    try
    {
        cast(void) fit.tryMakeSummary(allocator);
        assert(0);
    }
    catch (Exception e) assert(e is allocator.failure && !allocator.live);
    allocator.failure = null;
    allocator.enabled = true;
    allocator.callback = () { fit = typeof(fit).init; };
    auto custom = fit.makeSummary(allocator);
    assert(!fit.coefficientCount && allocator.live == 8 * double.sizeof);
    assert(custom.coefficients == expected.coefficients && custom.fTest == expected.fTest);
    assert(custom.pValues == expected.pValues);
    disposeSummary(allocator, custom);
    assert(!allocator.live && !custom.rank);
    disposeSummary(allocator, custom);
    static assert(!__traits(compiles, disposeSummary(allocator, expected)));
    allocator.callback = null;
    double[3] zeros = 0;
    auto rankZero = ols!(Intercept.exclude)(zeros[], y[]).makeSummary(allocator);
    assert(!rankZero.rank && rankZero.coefficientCount == 1 && allocator.live);
    disposeSummary(allocator, rankZero);
    assert(!allocator.live && !rankZero.coefficientCount);

    double[6] a = [1, 0, 0, 1, ldexp(1.0, -1070), 0];
    double[3] b = [0, 0, ldexp(1.0, -600)];
    auto ill = ols!"~ . - 1"(a[].sliced(2, 3), b[], 0);
    assert(ill.tryMakeSummary(allocator).status == S.numericalFailure && !allocator.live);
    double[8] output = 42, work;
    assert(ill.trySummaryWithWorkspace(output[], work[]).status == S.numericalFailure);
    foreach (v; output) assert(v == 42);
    auto borrowed = ols(x[], y[]).summaryWithWorkspace(output[], work[]);
    assert(borrowed.coefficients == expected.coefficients);
}

/// Print default or named coefficient tables from the same results.
version(mir_stat_test_regression)
unittest
{
    import mir.stat.regression;
    import std.stdio: File;
    import std.string: chomp, splitLines;
    import std.format: format;
    import mir.format: text;
    import std.algorithm: canFind;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto report = ols(x[], y[]).summary;
    string[] names = ["Distance"];
    auto named = report.formatted(names, SummaryFormat(3, true));
    auto output = File.tmpfile();
    scope(exit) output.close();
    output.writeln(report);
    output.writefln("%s", named);
    output.rewind();
    enum expected = `Ordinary least squares
Observations  3    Residual df  1

Term         Estimate  Std. Error  t value  Pr(>|t|)
(Intercept)         3      1.4142   2.1213   0.28044
x1                  2      1.7321   1.1547   0.45437

Residual standard error  2.4495
R-squared  0.57143    Adjusted R-squared  0.14286
F(1, 1)  1.3333    p-value  0.45437`;
    assert(format("%s", report) == expected);
    assert(text(report) == expected);
    assert(format("%s", named).canFind("Distance         2e+0     1.73e+0  1.15e+0   4.54e-1"));
    foreach (line; splitLines(expected ~ "\n" ~ text(named)))
        assert(output.readln().chomp == line);
    assert(!output.readln().length);
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.stat.regression;
    import mir.format: text;
    import std.algorithm: canFind;
    import std.exception: assertThrown;
    import std.format: format;
    alias S = RegressionStatus;
    OlsSummary!double empty;
    assert(empty.tryFormatted.status == S.uninitialized);
    assert(text(empty) == "Uninitialized OLS summary");
    double[3] x = [1, 0, 0], y = [-1, 0, 0];
    auto report = ols!"~ . - 1"(x[], y[]).rcSummary;
    assert(report.tryFormatted(["a", "b"]).status == S.invalidPredictorNames);
    foreach (name; ["", "a\nb", "a\tb", "a\x7f", "a\u0085b", "a\u2028b", "a\u2029b",
        "\x80", "a\xc2", "\xe2\x28\xa1", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80"])
    {
        assert(report.tryFormatted([name]).status == S.invalidPredictorNames);
        assertThrown!RegressionException(report.formatted([name]));
    }
    foreach (p; [0u, 37u])
        assert(report.tryFormatted(null, SummaryFormat(p)).status == S.invalidPrecision);
    string[1] local = ["age"];
    auto checked = report.tryFormatted(local[]).orThrow();
    assert(text(checked).canFind("age"));
    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape(typeof(report) r) @safe
        {
            string[1] labels = ["age"];
            return r.tryFormatted(labels[]).orThrow();
        }
    }));
    auto view = report.formatted(["Very long predictor name spanning several words"]);
    report = typeof(report).init;
    const line = format("%s", view);
    assert(line.canFind("Ordinary least squares (no intercept)"));
    assert(line.canFind("Uncentered R-squared  1"));
    assert(line.canFind("Very long predictor name spanning several words        -1           0     -Inf         0"));
    assert(line.canFind("F(1, 2)  Inf    p-value  0"));
    y[] = 0;
    auto flat = ols!"~ 1"(x[], y[]).summary;
    assert(text(flat).canFind("F(0, 2)  NA    p-value  NA"));
    auto saturated = ols(x[0 .. 2], y[0 .. 2]).summary;
    assert(text(saturated).canFind("Residual standard error  NA"));
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    static struct Writer
    {
        char[1024] buffer;
        size_t length;
        void put(scope const(char)[] part) @safe pure nothrow @nogc
        {
            buffer[length .. length+part.length] = part[];
            length += part.length;
        }
    }
    double[3] x = [1, 0, 0], y = [1, 1e-12, 0];
    double[4] output, scratch;
    auto model = tryRcOls!"~ . - 1"(x[], y[]);
    auto checked = model.value.trySummaryWithWorkspace(output[], scratch[]);
    assert(checked.status == RegressionStatus.success);
    Writer writer;
    checked.value.toString(writer);
    assert(writer.length > 100);
    string[1] names = ["\x80"];
    assert(checked.value.tryFormatted(names[]).status == RegressionStatus.invalidPredictorNames);
    names[0] = "Mass \u00b5g \ufffd \U0001f30d";
    auto display = checked.value.tryFormatted(names[], SummaryFormat(3));
    assert(display.status == RegressionStatus.success);
    writer.length = 0;
    display.value.toString(writer);
    import std.algorithm: canFind;
    assert(writer.buffer[0 .. writer.length].canFind(names[0]));
    assert(writer.buffer[0 .. writer.length].canFind("5e-25"));

    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape(OlsSummary!double report) @safe
        {
            string[1] local = ["age"];
            return report.formatted(local[]);
        }
    }));
}
