/++
This package publicly imports `mir.stat.*` modules.

$(BOOKTABLE ,
    $(TR
        $(TH Modules)
        $(TH Description)
    )
    $(TR $(TDNW $(MREF mir,stat,constant)) $(TD Constants used in other statistical modules ))
    $(TR $(TDNW $(MREF mir,stat,covariance_views)) $(TD Covariance and precision matrix views ))
    $(TR $(TDNW $(MREF mir,stat,descriptive)) $(TD Descriptive Statistics ))
    $(TR $(TDNW $(MREF mir,stat,distance)) $(TD Mahalanobis distance and squared distance ))
    $(TR $(TDNW $(MREF mir,stat,distribution)) $(TD Statistical Distributions ))
    $(TR $(TDNW $(MREF mir,stat,inference)) $(TD Algorithms for statistical inference ))
    $(TR $(TDNW $(MREF mir,stat,regression)) $(TD Regression models and coefficient estimation ))
    $(TR $(TDNW $(MREF mir,stat,summation)) $(TD Accumulators for transformed values and paired products ))
    $(TR $(TDNW $(MREF mir,stat,transform)) $(TD Data transformations ))
)

## Example
------
import mir.algorithm.iteration: all;
import mir.math.common: approxEqual, pow;
import mir.stat;
import mir.test: shouldApprox;

// mir.stat.descriptive
auto x = [1.0, 2, 3, 4];
x.mean.shouldApprox == 2.5;
x.kurtosis.shouldApprox == -1.2;

// mir.stat.distribution
4.binomialPMF(6, 2.0 / 3).shouldApprox == (15.0 * pow(2.0 / 3, 4) * pow(1.0 / 3, 2));

// mir.stat.transform
assert(x.zscore.all!approxEqual([-1.161895, -0.387298, 0.387298, 1.161895]));

// mir.stat.inference
auto y = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
          2.0, 7.5, 5.0, 1.0, 1.5, 0.0];
double p;
y.dAgostinoPearsonTest(p).shouldApprox == 4.151936053369771;
------

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall, Ilya Yaroshenko

Copyright: 2026 Mir Stat Authors.

Macros:
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, ndslice, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))

+/

module mir.stat;

///
public import mir.stat.constant;
///
public import mir.stat.descriptive;
///
public import mir.stat.distribution;
///
public import mir.stat.distance;
///
public import mir.stat.inference;
///
public import mir.stat.regression;
///
public import mir.stat.summation;
///
public import mir.stat.transform;

// Match comment above to ensure no errors
version(mir_stat_test)
@safe pure nothrow
unittest
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual, pow;
    import mir.stat;
    import mir.test: shouldApprox;
    
    // mir.stat.descriptive
    auto x = [1.0, 2, 3, 4];
    x.mean.shouldApprox == 2.5;
    x.kurtosis.shouldApprox == -1.2;
    
    // mir.stat.distribution
    4.binomialPMF(6, 2.0 / 3).shouldApprox == (15.0 * pow(2.0 / 3, 4) * pow(1.0 / 3, 2));

    // mir.stat.transform
    assert(x.zscore.all!approxEqual([-1.161895, -0.387298, 0.387298, 1.161895]));

    // mir.stat.inference
    auto y = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
              2.0, 7.5, 5.0, 1.0, 1.5, 0.0];
    double p;
    y.dAgostinoPearsonTest(p).shouldApprox == 4.151936053369771;
}

version(mir_stat_test)
@safe pure nothrow @nogc unittest
{
    import aggregate = mir.stat;
    import stats = mir.stat.descriptive.univariate;
    import sums = mir.stat.summation;

    static foreach (name; ["ProductSummator", "MapSummator"])
    {
        static assert(__traits(isSame, __traits(getMember, aggregate, name),
                                      __traits(getMember, sums, name)));
        static assert(__traits(isSame, __traits(getMember, stats, name),
                                      __traits(getMember, sums, name)));
    }
}

// Categorical functions must also be available through the top-level package.
version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import aggregate = mir.stat;
    import categorical = mir.stat.distribution.categorical;

    static foreach (name; ["categoricalPMF", "categoricalCDF",
                          "categoricalCCDF", "categoricalInvCDF"])
        static assert(__traits(isSame, __traits(getMember, aggregate, name),
                                      __traits(getMember, categorical, name)));
}

/// Coefficient estimation is available through the main statistics import.
version(mir_stat_test)
@safe pure nothrow unittest
{
    import mir.stat;
    import std.math: fabs;
    const double[5] x = [-2, -1, 0, 1, 2];
    const double[5] y = [1, 3, 2, 4, 7];
    auto result = tryOlsCoefficients(x, y);
    assert(result.status == RegressionStatus.success);
    assert(fabs(result.value[0] - 3.4) < 1e-14);
    assert(fabs(result.value[1] - 1.3) < 1e-14);
}

/// Public distances are available from the main statistics import.
version(mir_stat_test)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    double[2] x = [3, 4], center = [0, 0];
    double[4] identity = [1, 0, double.nan, 1];
    auto metric = covarianceView(identity[].sliced(2, 2));
    assert(mahalanobisSquared(x[], center[], metric) == 25);
    assert(mahalanobis(x[], center[], metric) == 5);
}
