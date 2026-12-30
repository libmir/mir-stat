Ddoc

$(P Dlang Statistical Package.)

$(P The following table is a quick reference guide for which Mir Stat modules to
use for a given category of functionality.)


$(BOOKTABLE ,
    $(TR
        $(TH Modules)
        $(TH Description)
    )
    $(TR $(TDNW $(MREF mir,stat)) $(TD Publicly imports `mir.stat.*` modules ))
    $(LEADINGROW Descriptive Statistics)
    $(TR $(TDNW $(MREF mir,stat,descriptive)) $(TD Descriptive statistics ))
    $(TR $(TDNW $(MREF mir,stat,descriptive,aliases)) $(TD Aliases for common functions ))
    $(TR $(TDNW $(MREF mir,stat,descriptive,multivariate)) $(TD Multivariate Descriptive statistics ))
    $(TR $(TDNW $(MREF mir,stat,descriptive,univariate)★) $(TD Univariate Descriptive statistics ))
    $(TR $(TDNW $(MREF mir,stat,descriptive,weighted)) $(TD Descriptive statistics with weights ))
    $(LEADINGROW Regression)
    $(TR $(TDNW $(MREF mir,stat,regression)) $(TD Regression models and coefficient estimation ))
    $(TR $(TDNW $(MREF mir,stat,regression,coefficients)) $(TD Ordinary least squares coefficients ))
    $(TR $(TDNW $(MREF mir,stat,regression,fit)) $(TD Fitted ordinary least squares models ))
    $(TR $(TDNW $(MREF mir,stat,regression,inference)) $(TD Classical ordinary least squares inference ))
    $(TR $(TDNW $(MREF mir,stat,regression,summaries)) $(TD Ordinary least squares summaries ))
    $(LEADINGROW Other Statistical Modules)
    $(TR $(TDNW $(MREF mir,stat,summation)) $(TD Accumulators for transformed values and paired products ))
    $(TR $(TDNW $(MREF mir,stat,transform)) $(TD Algorithms for transforming data ))
    $(TR $(TDNW $(MREF mir,stat,inference)) $(TD Algorithms for statistical inference ))
    $(TR $(TDNW $(MREF mir,stat,constant)) $(TD Constants used in other statistical modules ))
    $(LEADINGROW Probability Distributions)
    $(TR $(TDNW $(MREF mir,stat,distribution)★) $(TD Statistical Distributions ))
    $(TR $(TDNW $(MREF mir,stat,distribution,pdf)) $(TD Probability Density Functions ))
    $(TR $(TDNW $(MREF mir,stat,distribution,cdf)) $(TD Cumulative Distribution Functions ))
    $(TR $(TDNW $(MREF mir,stat,distribution,invcdf)) $(TD Inverse Cumulative Distribution Functions ))
)

Copyright: 2026 Mir Stat Authors.

Macros:
        TITLE=Mir Stat
        WIKI=Mir Stat
        DDOC_BLANKLINE=
        _=
