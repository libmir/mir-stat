/++
Short names for common descriptive statistics.

Weighted aliases use the prefix `w` followed by the existing abbreviation
or function name. They accept the same template arguments and inputs as
their full names. For example, `x.wvar(w, true)` computes the weighted
population variance.

$(BOOKTABLE,
$(TR $(TH Alias) $(TH Weighted function))
$(TR $(TD `wsum`) $(TD $(REF weightedSum, mir, stat, descriptive, univariate, sums)))
$(TR $(TD `wmean`) $(TD $(REF weightedMean, mir, stat, descriptive, univariate, means)))
$(TR $(TD `wvar`) $(TD $(REF weightedVariance, mir, stat, descriptive, univariate, dispersions)))
$(TR $(TD `wsd`) $(TD $(REF weightedStandardDeviation, mir, stat, descriptive, univariate, dispersions)))
$(TR $(TD `wcv`) $(TD $(REF weightedCoefficientOfVariation, mir, stat, descriptive, univariate, dispersions)))
$(TR $(TD `wskew`) $(TD $(REF weightedSkewness, mir, stat, descriptive, univariate, skewness_kurtosis)))
$(TR $(TD `wkurt`) $(TD $(REF weightedKurtosis, mir, stat, descriptive, univariate, skewness_kurtosis)))
$(TR $(TD `wrawMoment`) $(TD $(REF weightedRawMoment, mir, stat, descriptive, univariate, moments)))
$(TR $(TD `wcentralMoment`) $(TD $(REF weightedCentralMoment, mir, stat, descriptive, univariate, moments)))
$(TR $(TD `wstandardizedMoment`) $(TD $(REF weightedStandardizedMoment, mir, stat, descriptive, univariate, moments)))
$(TR $(TD `wmedian`) $(TD $(REF weightedMedian, mir, stat, descriptive, univariate, quantiles, weighted)))
$(TR $(TD `wquantile`) $(TD $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted)))
$(TR $(TD `wiqr`) $(TD $(REF weightedInterquartileRange, mir, stat, descriptive, univariate, quantiles, weighted)))
$(TR $(TD `wmad`) $(TD $(REF weightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, weighted)))
$(TR $(TD `wcov`) $(TD $(REF weightedCovariance, mir, stat, descriptive, multivariate)))
$(TR $(TD `wcor`) $(TD $(REF weightedCorrelation, mir, stat, descriptive, multivariate)))
)

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)

Authors: John Michael Hall

Copyright: 2023 Mir Stat Authors.

Macros:
SUBREF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, $1)$(NBSP)
SUB2REF = $(REF_ALTTEXT $(TT $2), $2, mir, stat, descriptive, $1)$(NBSP)
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
NDSLICEREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, ndslice, $1)$(NBSP)
T2=$(TR $(TDNW $(LREF $1)) $(TD $+))
T3=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $+))
T4=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3) $(TD $4))

+/

module mir.stat.descriptive.aliases;

import mir.stat.descriptive.univariate: standardDeviation, variance, skewness,
                                        kurtosis, coefficientOfVariation,
                                        interquartileRange, medianAbsoluteDeviation;
import mir.stat.descriptive.multivariate: covariance, correlation,
    weightedCovariance, weightedCorrelation;
import mir.stat.descriptive.univariate: weightedVariance, weightedStandardDeviation,
    weightedCoefficientOfVariation, weightedSkewness, weightedKurtosis,
    weightedRawMoment, weightedCentralMoment, weightedStandardizedMoment,
    weightedMedian, weightedQuantile, weightedInterquartileRange,
    weightedMedianAbsoluteDeviation;

// Re-export the original aliases so all imports refer to the same declarations.
public import mir.stat.descriptive.univariate.means: wmean;
public import mir.stat.descriptive.univariate.sums: wsum;

// From univariate
///
alias sd = standardDeviation;
///
alias var = variance;
///
alias skew = skewness;
///
alias kurt = kurtosis;
///
alias cv = coefficientOfVariation;
/// Interquartile range using GC-managed scratch; use rcInterquartileRange for RC scratch.
alias iqr = interquartileRange;
/// Median absolute deviation using GC-managed scratch; use rcMedianAbsoluteDeviation for RC scratch.
alias mad = medianAbsoluteDeviation;


// From multivariate
///
alias cov = covariance;
///
alias cor = correlation;

// Weighted statistics
/// Short alias for $(REF weightedVariance, mir, stat, descriptive, univariate, dispersions).
alias wvar = weightedVariance;
/// Short alias for $(REF weightedStandardDeviation, mir, stat, descriptive, univariate, dispersions).
alias wsd = weightedStandardDeviation;
/// Short alias for $(REF weightedCoefficientOfVariation, mir, stat, descriptive, univariate, dispersions).
alias wcv = weightedCoefficientOfVariation;
/// Short alias for $(REF weightedSkewness, mir, stat, descriptive, univariate, skewness_kurtosis).
alias wskew = weightedSkewness;
/// Short alias for $(REF weightedKurtosis, mir, stat, descriptive, univariate, skewness_kurtosis).
alias wkurt = weightedKurtosis;
/// Short alias for $(REF weightedRawMoment, mir, stat, descriptive, univariate, moments).
alias wrawMoment = weightedRawMoment;
/// Short alias for $(REF weightedCentralMoment, mir, stat, descriptive, univariate, moments).
alias wcentralMoment = weightedCentralMoment;
/// Short alias for $(REF weightedStandardizedMoment, mir, stat, descriptive, univariate, moments).
alias wstandardizedMoment = weightedStandardizedMoment;
/// Short alias for $(REF weightedMedian, mir, stat, descriptive, univariate, quantiles, weighted).
alias wmedian = weightedMedian;
/// Short alias for $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted).
alias wquantile = weightedQuantile;
/// Short alias for $(REF weightedInterquartileRange, mir, stat, descriptive, univariate, quantiles, weighted).
alias wiqr = weightedInterquartileRange;
/// Short alias for $(REF weightedMedianAbsoluteDeviation, mir, stat, descriptive, univariate, quantiles, weighted).
alias wmad = weightedMedianAbsoluteDeviation;
/// Short alias for $(REF weightedCovariance, mir, stat, descriptive, multivariate).
alias wcov = weightedCovariance;
/// Short alias for $(REF weightedCorrelation, mir, stat, descriptive, multivariate).
alias wcor = weightedCorrelation;

@safe pure @nogc nothrow
unittest
{
    alias a = sd;
    alias b = sd!double;
    alias c = sd!"naive";
}

@safe pure @nogc nothrow
unittest
{
    alias a = var;
    alias b = var!double;
    alias c = var!"naive";
}

@safe pure @nogc nothrow
unittest
{
    alias a = skew;
    alias b = skew!double;
    alias c = skew!"naive";
}

@safe pure @nogc nothrow
unittest
{
    alias a = kurt;
    alias b = kurt!double;
    alias c = kurt!"naive";
}

@safe pure @nogc nothrow
unittest
{
    alias a = cv;
    alias b = cv!double;
    alias c = cv!"naive";
}

@safe pure @nogc nothrow
unittest
{
    alias a = iqr;
    alias b = iqr!double;
    alias c = iqr!"type7";
}

@safe pure @nogc nothrow
unittest
{
    alias a = mad;
}

@safe pure @nogc nothrow
unittest
{
    alias a = cov;
    alias b = cov!double;
    alias c = cov!"naive";
}

@safe pure @nogc nothrow
unittest
{
    alias a = cor;
    alias b = cor!double;
    alias c = cor!"naive";
}

version(mir_stat_test)
@safe unittest
{
    import mir.math.common: approxEqual;
    import mir.math.sum: Summation;
    import mir.ndslice.slice: sliced;

    immutable double[6] data = [1, 2, 3, 3, 2, 1];
    auto x = data[].sliced(2, 3);
    auto c = cov(x, true);
    auto r = cor!(Summation.fast)(x);
    assert(approxEqual(c[0, 1], cov(x[0], x[1], true)));
    assert(approxEqual(r[0, 1], cor(x[0], x[1])));
}

version(mir_stat_test)
@safe unittest
{
    import mir.math.sum: Summation;
    import mir.stat.descriptive.univariate: weightedMean, weightedSum;

    auto x = [1.0, 2, 4, 8, 16];
    auto w = [1.0, 1, 1, 2, 1];
    auto y = [2.0, 6, 4, 8, 12];

    assert(x.wsum(w) == weightedSum(x, w));
    assert(x.wmean(w) == weightedMean(x, w));
    assert(x.wvar!double(w, true) ==
        weightedVariance!double(x, w, true));
    assert(x.wsd(w, true) == weightedStandardDeviation(x, w, true));
    assert(x.wcv(w, true) == weightedCoefficientOfVariation(x, w, true));
    assert(x.wskew(w, true) == weightedSkewness(x, w, true));
    assert(x.wkurt(w, true) == weightedKurtosis(x, w, true));
    assert(x.wrawMoment!(2, Summation.kbn)(w) == weightedRawMoment!(2, Summation.kbn)(x, w));
    assert(x.wcentralMoment!2(w) == weightedCentralMoment!2(x, w));
    assert(x.wstandardizedMoment!3(w) == weightedStandardizedMoment!3(x, w));
    assert(x.wmedian(w) == weightedMedian(x, w));
    assert(x.wquantile(w, 0.5) == weightedQuantile(x, w, 0.5));
    assert(x.wiqr(w) == weightedInterquartileRange(x, w));
    assert(x.wmad(w) == weightedMedianAbsoluteDeviation(x, w));
    assert(x.wcov(y, w, true) == weightedCovariance(x, y, w, true));
    assert(x.wcor(y, w) == weightedCorrelation(x, y, w));
}
