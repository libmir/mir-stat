/++
Regression models and coefficient estimation.

Import `mir.stat.regression` for both `olsCoefficients` and `ols`.
By default, `olsCoefficients` requires full column rank. A statistical
fit with `ols` instead estimates the independent subset selected by pivoted
QR and reports NaN for aliased coefficients. Use `RankPolicy.requireFull`
or `RankPolicy.allowAliased` to choose explicitly. Both entry points
require at least as many observations as original coefficients.

Code importing the former `mir.stat.regression.ols` module directly
can use `mir.stat.regression.coefficients` for coefficient estimation.

$(BOOKTABLE ,
    $(TR $(TH Modules) $(TH Description))
    $(TR $(TDNW $(MREF mir,stat,regression,coefficients)) $(TD Ordinary least squares coefficients))
    $(TR $(TDNW $(MREF mir,stat,regression,fit)) $(TD Fitted ordinary least squares models))
    $(TR $(TDNW $(MREF mir,stat,regression,inference)) $(TD Classical and heteroskedasticity-consistent OLS inference))
    $(TR $(TDNW $(MREF mir,stat,regression,linear_combination)) $(TD Linear combinations of fitted coefficients))
    $(TR $(TDNW $(MREF mir,stat,regression,diagnostics)) $(TD Training leverage, residual diagnostics and influence measures))
    $(TR $(TDNW $(MREF mir,stat,regression,summaries)) $(TD Ordinary least squares summaries))
    $(TR $(TDNW $(MREF mir,stat,regression,errors)) $(TD Checked results, status codes and exceptions))
)

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression;

///
public import mir.stat.regression.errors;
///
public import mir.stat.regression.coefficients;
///
public import mir.stat.regression.fit;
///
public import mir.stat.regression.inference;
///
public import mir.stat.regression.linear_combination;
///
public import mir.stat.regression.diagnostics;
///
public import mir.stat.regression.summaries;
