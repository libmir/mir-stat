/++
Compile-time specifications for ordinary least squares.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.formula;

import mir.stat.regression.coefficients: Intercept;
import std.traits: Unqual;

private string compact(string formula) @safe pure
{
    string result;
    foreach (c; formula)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
            result ~= c;
    return result;
}

// Resolve the specification before instantiating the numerical solver.
// No formula or variable names are evaluated at run time.
package(mir.stat.regression) template OlsSpec(alias spec)
{
    static if (is(typeof(spec)) && is(Unqual!(typeof(spec)) == Intercept))
    {
        enum valid = spec == Intercept.include || spec == Intercept.exclude;
        enum constant = spec == Intercept.include;
        enum only = false;
    }
    else static if (is(typeof(spec) : string))
    {
        private enum text = compact(spec);
        enum only = text == "~1";
        enum constant = only || text == "~." || text == "~.+1" || text == "~1+.";
        enum valid = constant || text == "~.-1" || text == "~.+0" || text == "~0+.";
    }
    else enum valid = false;
}

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;
version(mir_stat_test_regression)
@safe pure unittest
{
    assert(compact(" \t~ .\n - 1\r") == "~.-1");
    assert(compact("~ . - age") == "~.-age");
}
