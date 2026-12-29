/++
Regression models and coefficient estimation.

$(BOOKTABLE ,
    $(TR $(TH Modules) $(TH Description))
    $(TR $(TDNW $(MREF mir,stat,regression,ols)) $(TD Ordinary least squares coefficients))
    $(TR $(TDNW $(MREF mir,stat,regression,fit)) $(TD Fitted ordinary least squares models))
    $(TR $(TDNW $(MREF mir,stat,regression,errors)) $(TD Checked results, status codes and exceptions))
)

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression;

///
public import mir.stat.regression.errors;
///
public import mir.stat.regression.ols;
