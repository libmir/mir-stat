/++ Shared estimator arithmetic and storage for quantile calculations.

Macros:
MATHREF = $(GREF_ALTTEXT mir-algorithm, $(TT $2), $2, mir, math, $1)$(NBSP)
T3=$(TR $(TDNW $(LREF $1)) $(TD $2) $(TD $3))
+/
module mir.stat.descriptive.univariate.quantiles.common;

import mir.math.sum: Summation, Summator;
import mir.internal.utility: isFloatingPoint;
import mir.math.common: fmamath;
import std.traits: isIntegral;
import mir.stat.descriptive.univariate.internal.types: meanType;
import mir.stat.descriptive.univariate.means: midpoint;

/++
Algorithms used to calculate the quantile of an input `x` at probability `p`.

Types 1 through 9 are the Hyndman-Fan estimators provided by R's `quantile` function.

All three quantile families support types 1 through 9 and both Harrell-Davis
estimators, including their midpoint integration options. Ordinary and frequency
quantiles default to type7. Relative quantiles default to type1. Choose the function according to what the weights represent.

To migrate from `WeightedQuantileAlgo`, use `QuantileAlgo.type1` for
`inverseCDF` and `QuantileAlgo.type2` for `averagedInverseCDF`. The other
weighted estimator names carry over to `QuantileAlgo`.

Frequency counts must be finite nonnegative whole numbers, with a positive total
N no larger than the smaller of ulong.max and 2^^real.mant_dig. This keeps every
cumulative count exact in the working precision. Zero counts are ignored. Invalid
counts and excessive totals are rejected with assertions. Splitting or combining
identical observations preserves the represented sample; multiplying every count
can change the quantiles. For larger totals, compensated rank arithmetic preserves
interpolation fractions ordinary multiplication can lose; the precision of real
determines the switch. Rank rounding can still affect fractions close to zero.

The Hyndman-Fan sample quantiles are defined as weighted averages of consecutive order
statistics. For each `quantileAlgo`, the sample quantile is given by
(using R's 1-based indexing notation):

    (1 - `gamma`) * `x$(SUBSCRIPT j)` + `gamma` * `x$(SUBSCRIPT j + 1)`


where `x$(SUBSCRIPT j)` is the `j`th order statistic. `gamma` is a function of
`j = floor(np + m)` and `g = np + m - j` where `n` is the sample size, `p` is
the probability, and `m` is a constant determined by the quantile type.

$(BOOKTABLE ,
    $(TR
        $(TH Type)
        $(TH m)
        $(TH gamma)
    )
    $(LEADINGROWN 3, Discontinuous sample quantile)
    $(T3 type1, 0, 0 if `g = 0` and 1 otherwise.)
    $(T3 type2, 0, 0.5 if `g = 0` and 1 otherwise.)
    $(T3 type3, -0.5, 0 if `g = 0` and `j` is even and 1 otherwise.)
    $(LEADINGROWN 3, Continuous sample quantile)
    $(T3 type4, 0, `gamma = g`)
    $(T3 type5, 0.5, `gamma = g`)
    $(T3 type6, `p`, `gamma = g`)
    $(T3 type7, `1 - p`, `gamma = g`)
    $(T3 type8, `(p + 1) / 3`, `gamma = g`)
    $(T3 type9, `p / 4 + 3 / 8`, `gamma = g`)
)

References:
    Hyndman, R. J. and Fan, Y. (1996) Sample quantiles in statistical packages, American Statistician 50, 361--365. 10.2307/2684934.

See_also:
    $(LINK2 https://www.rdocumentation.org/packages/stats/versions/3.6.2/topics/quantile, quantile)
+/
enum QuantileAlgo {
    /++
    $(H4 Discontinuous sample quantile)

    Inverse of empirical distribution function.

    For a sample of length n, discontinuities use the represented value of
    rank/n, calculated in the probability type promoted to at least double.
    At a discontinuity, select the lower observation; immediately above it,
    select the next observation. Comparing probabilities directly avoids
    treating neighboring probabilities as ties when n*p rounds to an integer.

    $(H4 Weighted quantiles)

    Inverse weighted empirical cumulative distribution function.

    Use this to select an observed outcome at a cumulative probability threshold.
    For example, after reweighting simulated outcomes, the 90th percentile is
    the smallest outcome at or below which at least 90 percent of the weight
    lies. This is the default when the weighted empirical distribution itself
    is the object of interest and no interpolation is wanted.

    After ignoring zero weights, sort observations by value. For probability
    $(TT 0 < p <= 1), return the smallest observed value whose cumulative weight
    divided by the total weight is at least $(TT p). At $(TT p = 0), return the
    smallest positive-weight observation. At $(TT p = 1), return the largest.

    Compare each cumulative boundary in the probability type promoted to at
    least double. If neighboring distinct outcomes have the same represented
    boundary, compare their cumulative ratios in $(TT real).
    No interpolation is performed. Equal values contribute their combined mass.
    With equal positive weights this corresponds mathematically to
    $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)), not the type7 default of $(REF quantile, mir, stat, descriptive, univariate, quantiles, ordinary).
    Quantiles can jump when a probability crosses a cumulative-weight boundary.
    +/
    type1,
    /++
    Find the first order statistic whose represented rank/n reaches p.
    For interior probabilities, average it with the following observation if
    p * (1 + 4 * epsilon) reaches the same boundary. The comparison uses
    the probability type promoted to at least double, including its epsilon.
    For ten observations and a double probability, both 0.1 and its immediate
    predecessor average the first two observations. Its successor selects the second.

    $(H4 Weighted quantiles)

    Inverse weighted empirical CDF with averaging at cumulative boundaries.

    Use this when an empirical quantile should use the midpoint if the requested
    probability falls exactly between two distinct outcomes. For example, when
    half the total weight belongs to values at or below 0 and the next observed
    value is 10, this convention gives a median of 5. Outside the boundary
    tolerance it selects an observed value.

    Treat equal observations as one value with their combined weight. As with
    $(LREF type1), select the first value whose cumulative weight reaches
    the requested probability after division by total weight. If that probability
    matches the normalized cumulative boundary through that entire group,
    average that value and the next distinct value.
    Otherwise return the selected value. Zero-weight rows are ignored.

    For equal positive weights this agrees mathematically with
    $(LINK2 #.QuantileAlgo.type2, $(D QuantileAlgo.type2)). For example, the median of equally weighted
    [0,10] is 5. A boundary inside a group of equal values does not trigger
    averaging with the next distinct value. This estimator remains discontinuous
    when probabilities or weights cross a cumulative-weight boundary.

    p=0 and p=1 return the positive-weight minimum and maximum. Isolated
    boundaries use the ordinary type 2 comparison in the probability type
    promoted to at least double. If neighboring distinct
    outcomes have the same represented boundary in that precision, use their
    $(TT real) cumulative ratios and average only at equality. Integral observations infer
    double output; floating observations retain their type. Explicit output
    types must be floating-point. No effective sample size is used.
    +/
    type2,
    /++
    SAS definition: nearest even order statistic.

    Switch between one-based ranks k and k+1 at the represented probability
    (k+0.5)/n, calculated in the probability type promoted to at least double.
    At that boundary, select the observation with the even one-based rank.
    Probabilities immediately below or above select rank k or k+1,
    respectively. If several half ranks round to the same probability,
    round the exact product of n and p to the nearest rank, with ties to even.
    Clamp to the first and last observations at the endpoints.

    Mir compares the probability directly with the represented boundary to
    keep the result monotonic. R's default rank tolerance can give a different
    result just below a boundary. For observations 1 through 10, Mir selects
    2 just below and exactly at p = 0.25, then 3 just above it.

    With unequal relative weights, round the weighted fractional rank to the
    nearest one-based rank. The transition from k to k+1 is halfway between
    their normalized cumulative weights. An exact tie selects the even rank.
    Zero-weight rows are omitted. Equal positive weights use the ordinary
    represented boundaries above. The inferred result has the observation type.
    +/
    type3,
    /++
    $(H4 Continuous sample quantile)

    Linear interpolation of the empirical cdf. With relative weights, Akinshin uses
    $(TT h = nEff*p) in the effective-size window of $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted).
    Fractional rank uses $(TT h = r), where r is the rank within the cumulative weights.
    +/
    type4,
    /++
    A piece-wise linear function where the knots are the values midway through
    the steps of the empirical cdf. Popular amongst hydrologists. With relative
    weights, Akinshin uses $(TT h = nEff*p + 1/2) in the window of $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted).
    Fractional rank uses $(TT h = r + 1/2), where r is the rank within the cumulative weights.
    +/
    type5,
    /++
    Used by Minitab and by SPSS. With relative weights, Akinshin uses
    $(TT h = (nEff + 1)*p) in the window of $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted).
    Fractional rank uses $(TT h = r + p), where r is the rank within the cumulative weights.
    +/
    type6,
    /++
    This is used by S and is the default for R.

    $(H4 Weighted quantiles)

    Type 7 interpolation for relative weights or occurrence counts.

    With relative weights, the default is Akinshin's effective-size window.
    The alternative $(D RelativeQuantileMethod.fractionalRank) uses
    $(TT h = r + 1 - p), where r is the rank within the cumulative weights.
    See $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted) for a worked comparison.

    Use the Akinshin method for probability or importance weights when ordinary type 7 is the
    desired equal-weight convention. For example, simulated outcomes can start
    with equal weights and later be reweighted to represent another scenario.
    This provides interpolation using arithmetic interval overlaps, without the
    beta-function evaluations required by Harrell-Davis. For weights recording
    how many times each outcome occurred, use $(REF frequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency).

    Compute $(TT nEff = (sum w)^2 / sum(w^2)) from the original positive-weight
    rows. Set $(TT h = (nEff - 1)*p + 1), clamped to [1, nEff]. Each sorted
    observation receives its normalized cumulative-weight interval's overlap
    with $(TT [(h-1)/nEff, h/nEff]), divided by the width $(TT 1/nEff).
    The estimate is the sum of these coefficients times observations.

    Equal weights recover $(LINK2 #.QuantileAlgo.type7, $(D QuantileAlgo.type7)). Unequal weights can
    give contributions from more than two observations. This definition uses
    probability weights, not replication counts. Rescaling all weights has no
    mathematical effect, while splitting a row can change nEff and the result.
    Zero-weight rows are ignored; interior estimates vary continuously as
    weights tend to zero. Do not combine ties before computing nEff.

    At p=0 and p=1 this API explicitly returns the positive-weight extrema.
    The interior limits need not equal these endpoints: for values [0,10,20]
    and weights [1,1,8], the limit as p approaches zero is approximately 15.45,
    while the value at p=0 is 0. This is part of the definition, not roundoff.
    Integral observations infer double output; floating observations retain
    their type. Explicit output types must be floating-point.

    With frequency weights, use the ordinary rank $(TT h = (N-1)*p + 1),
    where N is the total count. Find adjacent order statistics using cumulative
    counts and interpolate. For values [0, 10] with counts [2, 2], the represented
    sample is [0, 0, 10, 10] and its first quartile is 0. The relative-weight
    definition instead gives 2.5. Use frequency interpretation for a compact
    sample of repeated observations, such as survey ratings with response counts.
    Type 7 is the default for $(REF frequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency).

    References:
        $(LINK2 https://arxiv.org/abs/2304.07265, Akinshin (2023), Weighted quantile estimators).
    +/
    type7,
    /++
    The resulting quantile estimates are approximately median-unbiased
    regardless of the distribution of the input. Preferred by Hyndman and Fan
    (1996).

    $(H4 Weighted quantiles)

    Type 8 interpolation for relative weights or occurrence counts.

    With relative weights, the default is Akinshin's effective-size window.
    The alternative $(D RelativeQuantileMethod.fractionalRank) uses
    $(TT h = r + (1 + p)/3), where r is the rank within the cumulative weights.
    See $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted) for a worked comparison.

    Use the Akinshin method for probability or importance weights when ordinary type 8 is the
    desired equal-weight convention. Like $(LREF type7), it offers arithmetic
    interpolation as weights change, without beta-function evaluations. For
    example, use it when reweighting simulated outcomes whose original quantiles
    were calculated with type 8. Use $(REF frequencyQuantile, mir, stat, descriptive, univariate, quantiles, frequency) with type8 for repeated observations.

    Akinshin uses the same uniform-interval construction as $(LREF type7), with
    $(TT h = (nEff + 1/3)*p + 1/3), clamped to [1, nEff].

    Equal weights recover $(LINK2 #.QuantileAlgo.type8, $(D QuantileAlgo.type8)). The approximate
    median-unbiasedness of unweighted type 8 is not promised for arbitrary
    weights. The weight, output-type, and endpoint rules of $(LREF type7)
    apply, including possible jumps at p=0 and p=1. Clamping h can produce
    constant estimates over intervals of interior probabilities.

    With frequency weights, use the ordinary rank $(TT h = (N + 1/3)*p + 1/3),
    clamped to [1,N], where N is the total count. Use this when the expanded
    sample should follow ordinary type 8 rather than type 7. The count validation,
    allocation, endpoint, and output rules described above also apply.
    +/
    type8,
    /++
    For ordinary normal samples the estimates are approximately unbiased for
    the expected order statistics. With relative weights, Akinshin uses
    $(TT h = (nEff + 1/4)*p + 3/8) in the window of $(REF weightedQuantile, mir, stat, descriptive, univariate, quantiles, weighted).
    Fractional rank uses $(TT h = r + 3/8 + p/4), where r is the rank within the cumulative weights.
    +/
    type9,
    /++
    Harrell-Davis smoothing estimator with Akinshin’s extension to relative weights.

    Use this when estimating quantiles that should change smoothly as observation
    weights change. For example, a time series can give more weight to recent
    measurements and gradually less weight to older ones. Averaging contributions
    across observations avoids the abrupt switches between observed values made
    by type1, but can make the estimate sensitive to extreme observations.

    For ordinary data use the sample size n and boundaries $(TT t_i = i/n).
    For occurrence counts use the expanded sample size and cumulative count fractions.
    For relative weights, let $(TT t_i) be cumulative normalized weights of sorted observations, with
    $(TT t_0 = 0) and $(TT t_n = 1). Compute Kish effective sample size
    $(TT nEff = (sum w)^2 / sum(w^2)) from the original positive-weight rows.
    For $(TT 0 < p < 1), set $(TT a = (nEff + 1)*p) and
    $(TT b = (nEff + 1)*(1-p)). Observation i receives coefficient
    $(TT I(t_i; a, b) - I(t_(i-1); a, b)), where I is the regularized
    incomplete beta CDF. The estimate is the sum of coefficient times value.

    This smooths across observations rather than selecting an exact empirical
    quantile. Equal weights recover ordinary Harrell-Davis, not type7.
    Small changes in weights give continuous estimates at interior probabilities,
    but extreme observations can have substantial influence. It is not a robust
    replacement for type1 and does not promise greater statistical efficiency
    for every distribution.

    Do not combine tied rows before calculating nEff: splitting a weight between
    identical observations changes nEff and can change the estimate, even though
    the empirical distribution is unchanged. Rescaling every weight by the same
    positive constant does not change the mathematical estimate.

    As an explicit endpoint extension, p=0 and p=1 return the positive-weight
    minimum and maximum. These endpoint values need not be continuous as a
    weight reaches zero. Integral observations infer double output; floating
    observations retain their type. An explicit output type must be floating-point.

    References:
        $(LINK2 https://arxiv.org/abs/2304.07265, Akinshin (2023), Weighted quantile estimators).
    +/
    harrellDavis,
    /++
    Trimmed Harrell-Davis estimator following Akinshin. For ordinary data the trimming width is $(TT 1 / sqrt(n)).

    Use this when Harrell-Davis smoothing is useful but extreme observations
    should have less opportunity to influence a central estimate. For example,
    an unusually large measurement can affect an HD median even with a small
    weight; trimming can exclude its contribution. This is an optional estimate
    with restricted contributions, not a guarantee that outliers are excluded
    at every requested probability.

    Use the effective sample size and beta shapes of $(LREF harrellDavis).
    Choose the interval [L, R] of width $(TT 1 / sqrt(nEff)) that contains
    the greatest beta probability. Intersect each observation's cumulative
    weight interval with [L, R], integrate the beta density over that
    intersection, and normalize the retained coefficients to sum to one.
    The width is measured on the cumulative probability axis; it is not
    the amount of beta probability retained.

    Observations outside this interval contribute nothing to the estimate.
    This can reduce outlier influence, but upper or lower quantiles may still
    include extreme observations. Renormalization can increase their influence
    when they remain inside the interval. This does not trim histogram tails.

    Equal weights recover trimmed ordinary Harrell-Davis with this width.
    Effective size is computed before combining ties, so splitting a row can
    change the result. Weight rescaling, output types, and the explicit p=0/1
    minimum/maximum extension follow $(LREF harrellDavis).

    References:
        $(LINK2 https://arxiv.org/abs/2304.07265, Akinshin (2023), Weighted quantile estimators).
    +/
    trimmedHarrellDavis,
    /// Harrell-Davis with sixth-order corrected midpoint integration
    /// on smooth beta intervals and direct beta probabilities elsewhere.
    harrellDavisMidpoint,
    /// The same midpoint calculation on the retained intervals of
    /// trimmed Harrell-Davis. Uses the same trimming window as trimmedHarrellDavis.
    trimmedHarrellDavisMidpoint,
}

package enum usesHDMidpoint(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.harrellDavisMidpoint || algorithm == QuantileAlgo.trimmedHarrellDavisMidpoint;

package enum isTrimmedHarrellDavis(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.trimmedHarrellDavis || algorithm == QuantileAlgo.trimmedHarrellDavisMidpoint;

package(mir.stat) enum isHarrellDavis(QuantileAlgo algorithm) =
    algorithm == QuantileAlgo.harrellDavis || isTrimmedHarrellDavis!algorithm || usesHDMidpoint!algorithm;

package(mir.stat) enum isHyndmanFanQuantile(QuantileAlgo algorithm) =
    algorithm >= QuantileAlgo.type1 && algorithm <= QuantileAlgo.type9;

/++
For ordinary estimators other than $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 #.QuantileAlgo.type3, $(D QuantileAlgo.type3)),
this is an alias to the $(MATHREF stat, meanType) of `T`

For $(LINK2 #.QuantileAlgo.type1, $(D QuantileAlgo.type1)) and $(LINK2 #.QuantileAlgo.type3, $(D QuantileAlgo.type3)), this is an alias to the
$(MATHREF sum, elementType) of `T`.
+/
package(mir.stat)
template quantileType(T, QuantileAlgo quantileAlgo)
    if (isHyndmanFanQuantile!quantileAlgo || isHarrellDavis!quantileAlgo)
{
    static if (quantileAlgo == QuantileAlgo.type1 ||
               quantileAlgo == QuantileAlgo.type3)
    {
        import mir.math.sum: elementType;

        alias quantileType = elementType!T;
    }
    else
    {
        alias quantileType = meanType!T;
    }
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static assert(is(quantileType!(int[], QuantileAlgo.type1) == int));
    static assert(is(quantileType!(double[], QuantileAlgo.type1) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type1) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type2) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type2) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type2) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type3) == int));
    static assert(is(quantileType!(double[], QuantileAlgo.type3) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type3) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type4) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type4) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type4) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type5) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type5) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type5) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type6) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type6) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type6) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type7) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type7) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type7) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type8) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type8) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type8) == float));

    static assert(is(quantileType!(int[], QuantileAlgo.type9) == double));
    static assert(is(quantileType!(double[], QuantileAlgo.type9) == double));
    static assert(is(quantileType!(float[], QuantileAlgo.type9) == float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.complex: Complex;

    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type1) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type2) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type3) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type4) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type5) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type6) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type7) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type8) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type9) == Complex!float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.complex: Complex;

    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type1) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type2) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type3) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type4) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type5) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type6) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type7) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type8) == Complex!float));
    static assert(is(quantileType!(Complex!(float)[], QuantileAlgo.type9) == Complex!float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    static struct Foo {
        float x;
        alias x this;
    }

    static assert(is(quantileType!(Foo[], QuantileAlgo.type7) == float));

    static assert(is(quantileType!(Foo[], QuantileAlgo.type1) == Foo));
    static assert(is(quantileType!(Foo[], QuantileAlgo.type3) == Foo));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import mir.complex: Complex;
    static struct Foo {
        Complex!float x;
        alias x this;
    }

    static assert(is(quantileType!(Foo[], QuantileAlgo.type7) == Complex!float));
}

version(mir_stat_test)
@safe pure nothrow @nogc
unittest
{
    import std.complex: Complex;
    static struct Foo {
        Complex!float x;
        alias x this;
    }

    static assert(is(quantileType!(Foo[], QuantileAlgo.type7) == Complex!float));
}

// Keep selected observations exact until interpolation or subtraction is required.
package struct QuantileParts(T, G)
{
    T low, high;
    G fraction;

    this(T value)
    {
        this(value, value, 0);
    }

    this(T low, T high, G fraction)
    {
        this.low = low;
        this.high = high;
        this.fraction = fraction;
    }
}

package enum isQuantileParts(F) = is(F == QuantileParts!(T, G), T, G);

// Splitting 64-bit integers before conversion preserves cancellation such as the
// midpoint of long.min and long.max, even when real has only 53 significand bits.
package F interpolateQuantile(F, T, G)(T a, T b, G fraction)
{
    import std.traits: isIntegral, CommonType;
    static if (is(F == QuantileLocation!Element, Element))
    {
        const origin = a <= b ? QuantileOrigin!Element(a, b) : QuantileOrigin!Element(b, a);
        // Keep the original interpolation direction, including a tiny
        // complement supplied by the fractional-rank estimator.
        if (origin.origin == 0) return F(origin, interpolateQuantile!real(a, b, fraction));
        return F(origin, interpolateQuantile!real(origin(a), origin(b), fraction));
    }
    else static if (isIntegral!T)
    {
        enum long radix = 1L << 32;
        const real t = fraction;
        const real high = (1 - t) * (a / radix) + t * (b / radix);
        const real low = (1 - t) * (a % radix) + t * (b % radix);
        return cast(F)(high * radix + low);
    }
    else
    {
        alias Work = CommonType!(T, F, G, double);
        const Work t = fraction;
        const Work x = a, y = b;
        import std.math: isFinite;
        if (!isFinite(x) || !isFinite(y)) return cast(F)(x * (1 - t) + y * t);
        // Adding opposite signs cannot overflow. At the midpoint, add before
        // halving so subnormal operands are not rounded separately.
        if (t == 0.5 && (x < 0) != (y < 0)) return cast(F)((x + y) / 2);
        // Preserve subnormals for nearby same-sign endpoints; avoid overflow
        // in their difference when signs differ.
        return cast(F)((x < 0) != (y < 0) ?
            x * (1 - t) + y * t : x + (y - x) * t);
    }
}

private struct QuantileRanks(G, Index = size_t)
{
    Index lower, upper;
    G fraction;

    @fmamath auto evaluate(F, QuantileAlgo algorithm, Values)(Values values) const @safe pure nothrow @nogc
    {
        static if (is(F == void))
        {
            import std.traits : Unqual;
            alias Parts = QuantileParts!(Unqual!(typeof(values[0])), G);
            return Parts(values[lower], values[upper], fraction);
        }
        else
        {
            if (lower == upper) return cast(F) values[lower];
            static if (algorithm == QuantileAlgo.type2 &&
                (isIntegral!(typeof(values[0])) || isFloatingPoint!(typeof(values[0]))))
                return midpoint!F(values[lower], values[upper]);
            else
                return interpolateQuantile!F(values[lower], values[upper], fraction);
        }
    }
}

// With midpoint=true, find the first rank whose boundary rounds above p.
// The cutoff is halfway between p and its successor; equality rounds to
// the even significand. With midpoint=false, resolve coincident type 3
// boundaries directly by rounding the exact n*p to the nearest even rank.
private ulong largeQuantileRank(QuantileAlgo algorithm, bool midpoint = true, G)(
    ulong n, G p) @safe pure nothrow @nogc
{
    import mir.bignum.fixed: UInt, extendedMul;
    import std.math: frexp, ldexp;

    if (p == 0) return 1;
    int exponent;
    const significand = cast(ulong)ldexp(frexp(p, exponent), G.mant_dig);
    const shift = G.mant_dig - exponent;
    // Even the largest possible numerator is below 2^128.
    if (shift >= 128) return 1;

    auto product = extendedMul(significand, n);
    static if (midpoint)
    {
        // (significand + 1/2)*n in integer units. For odd n, retain
        // the extra half unit as a sticky bit in the comparisons below.
        product += n >> 1;
    }
    const sticky = midpoint && (n & 1);
    const whole = product >> shift;
    const remainder = product - (whole << shift);
    const integer = cast(ulong) whole;
    static if (algorithm == QuantileAlgo.type1)
        const increment = remainder != 0UL || sticky || !(significand & 1);
    else
    {
        const half = UInt!128(1) << (shift - 1);
        const roundUpOnTie = midpoint ? !(significand & 1) : (integer & 1);
        const increment = remainder > half || (remainder == half && (sticky || roundUpOnTie));
    }
    const rank = integer + increment;
    return rank ? rank : 1;
}

private ulong largeDiscontinuousQuantileIndex(QuantileAlgo algorithm, G)(
    ulong n, G probability) @safe pure nothrow @nogc
{
    // Keep this rare path out of the ordinary scalar query loop.
    pragma(inline, false);
    ulong rank = 1;
    if (probability == 1) rank = n;
    else if (probability > 0)
    {
        import std.math: nextDown;
        rank = largeQuantileRank!algorithm(n, nextDown(probability));
        static if (algorithm == QuantileAlgo.type3)
        {
            const after = largeQuantileRank!algorithm(n, probability);
            if (after - rank > 1)
                rank = largeQuantileRank!(algorithm, false)(n, probability);
            else if (after > rank && (rank & 1))
                ++rank;
        }
    }
    return rank - 1;
}

private QuantileRanks!(G, Index) largeType2QuantileRanks(G, Index)(Index n, G probability)
    @safe pure nothrow @nogc
{
    pragma(inline, false);
    import std.math: nextDown;
    alias firstAbove = largeQuantileRank!(QuantileAlgo.type1, true, G);
    alias Ranks = QuantileRanks!(G, Index);
    if (probability == 0) return Ranks(0, 0, 0);
    if (probability == 1) return Ranks(n - 1, n - 1, 0);

    // The first boundary above the predecessor is the first that reaches p.
    const rank = cast(Index) firstAbove(n, nextDown(probability));
    if (rank < n)
    {
        const G limit = probability * (1 + 4 * G.epsilon);
        // If the first boundary above the limit is later, rank/n rounded
        // into the tolerance band. Average with the immediate successor.
        if (limit >= 1 || firstAbove(n, limit) > rank)
            return Ranks(rank - 1, rank, 0.5);
    }
    return Ranks(rank - 1, rank - 1, 0);
}

// The additive term in the one-based continuous rank n*p + m.
private T continuousQuantileOffset(QuantileAlgo algorithm, T)(T p)
{
    static if (algorithm == QuantileAlgo.type4) return T(0);
    else static if (algorithm == QuantileAlgo.type5) return T(0.5);
    else static if (algorithm == QuantileAlgo.type6) return p;
    else static if (algorithm == QuantileAlgo.type8) return (p + T(1)) / T(3);
    else static if (algorithm == QuantileAlgo.type9) return p * T(0.25) + T(0.375);
    else static assert(false, "unsupported continuous rank offset");
}

@fmamath package @safe pure nothrow @nogc
auto quantileRanks(QuantileAlgo quantileAlgo, G, Index)(const Index n, G p)
    if (isHyndmanFanQuantile!quantileAlgo)
{
    assert(p >= 0 && p <= 1, "quantileImpl: p must be between 0 and 1");
    assert(n > 1, "quantile requires at least two observations");

    import mir.math.common: floor;
    import std.traits: Unqual, CommonType;
    alias GG = CommonType!(Unqual!G, double);
    const GG probability = p;

    static if (quantileAlgo == QuantileAlgo.type4 || quantileAlgo == QuantileAlgo.type5 ||
        quantileAlgo == QuantileAlgo.type6 || quantileAlgo == QuantileAlgo.type9)
    {
        // Keep the compensated fraction through interpolation in both expanded
        // and counted samples. Small ranks still use the query precision below.
        alias Ranks = QuantileRanks!(real, Index);
        if (n > frequencyRankLimitFor!GG && n <= weightedQuantileMaxFrequency)
        {
            if (p == 1) return Ranks(n - 1, n - 1, 0);
            const rank = compensatedFrequencyQuantileRank!quantileAlgo(n, p);
            const lower = cast(Index)rank.index;
            return Ranks(lower, lower + (rank.fraction != 0), rank.fraction);
        }
    }
    else
        alias Ranks = QuantileRanks!(GG, Index);

    static if ((quantileAlgo == QuantileAlgo.type1 || quantileAlgo == QuantileAlgo.type3)
            && GG.mant_dig <= Index.sizeof * 8)
    {
        // Beyond this length the nearest-rank shortcut can lose a half rank.
        if (n > (1UL << (GG.mant_dig - 1)))
        {
            const index = largeDiscontinuousQuantileIndex!quantileAlgo(n, probability);
            return QuantileRanks!(GG, Index)(cast(Index)index, cast(Index)index, 0);
        }
    }

    Index j, j_1;
    GG gamma;
    static if (quantileAlgo == QuantileAlgo.type1 || quantileAlgo == QuantileAlgo.type2)
    {
        static if (quantileAlgo == QuantileAlgo.type2 && GG.mant_dig <= 64
                && GG.mant_dig - 5 < Index.sizeof * 8)
        {
            // Reserve a quarter rank each for the tolerance and rounding
            // error. Above this cutoff the nearest rank can miss the band.
            if (n >= (1UL << (GG.mant_dig - 5)))
                return largeType2QuantileRanks!(GG, Index)(n, probability);
        }
        // Locate the nearest discontinuity, then compare probabilities directly.
        // Multiplying n*p can round a neighboring probability onto an integer.
        const GG nearest = n * probability + 0.5;
        // Clamp before converting: a rounded n can exceed Index.max.
        const Index rank = nearest >= n ? n : cast(Index)nearest;
        if (rank == 0)
        {
            j = j_1 = 0;
            gamma = 0;
        }
        else if (rank >= n)
        {
            j = j_1 = n - 1;
            gamma = 0;
        }
        else
        {
            j = rank - 1;
            j_1 = rank;
            const GG boundary = cast(GG)rank / n;
            static if (quantileAlgo == QuantileAlgo.type1)
                gamma = probability <= boundary ? 0 : 1;
            else
                gamma = probability > boundary ? 1 :
                    probability * (1 + 4 * GG.epsilon) >= boundary ? 0.5 : 0;
        }
    }
    else static if (quantileAlgo == QuantileAlgo.type3)
    {
        // Type 3 switches at half ranks and selects the even one-based rank
        // on a tie. Compare p with the boundary before multiplication can
        // round a neighboring probability onto that tie.
        const GG position = n * probability;
        const Index rank = position >= n ? n : cast(Index)position;
        if (rank == 0)
        {
            j = j_1 = 0;
            gamma = 0;
        }
        else if (rank >= n)
        {
            j = j_1 = n - 1;
            gamma = 0;
        }
        else
        {
            j = rank - 1;
            j_1 = rank;
            const GG boundary = (cast(GG)rank + 0.5) / n;
            gamma = probability < boundary ? 0 : probability > boundary ? 1 :
                (rank % 2 == 0 ? 0 : 1);
        }
    }
    else
    {
        GG g;
        static if (quantileAlgo == QuantileAlgo.type7)
        {
            // Form the zero-based rank directly. Adding and subtracting one
            // would erase tiny positive probabilities before interpolation.
            g = (n - 1) * probability;
        }
        else
        {
            g = n * probability + continuousQuantileOffset!quantileAlgo(probability) - 1;
        }

        GG pre_j = floor(g);
        GG pre_j_1 = pre_j + 1;
        if (pre_j >= (n - 1)) { //note: 0-based, not 1-based indexing
            j = n - 1;
        } else if (pre_j < 0) {
            j = 0;
        } else {
            j = cast(Index) pre_j;
        }

        // Types 4-9 have g >= -1, so floor(g) + 1 is already nonnegative.
        if (pre_j_1 >= (n - 1)) { //note: 0-based, not 1-based indexing
            j_1 = n - 1;
        } else {
            j_1 = cast(Index) pre_j_1;
        }

        g -= j;

        gamma = g;

    }

    if (gamma == 1) return Ranks(j_1, j_1, 0);
    if (gamma == 0 || j == j_1) return Ranks(j, j, 0);
    return Ranks(j, j_1, gamma);
}

// Counts must also be exact in the floating-point rank calculation.
static if (real.mant_dig < 64)
    package enum ulong weightedQuantileMaxFrequency = 1UL << real.mant_dig;
else
    package enum ulong weightedQuantileMaxFrequency = ulong.max;

// For a tight cluster, measure distances from its minimum before averaging.
// Subtract integral values before conversion and keep widely separated or
// infinite floating-point observations in their original coordinates.
package struct QuantileOrigin(T)
{
    T origin = 0;

    this(T low, T high)
    {
        import std.math : isFinite;
        const real x = low, y = high;
        origin = isFinite(x) && isFinite(y) && (x > 0 && y / 2 <= x || y < 0 && x / 2 >= y)
            ? low : 0;
    }

    real opCall(T value) const
    {
        static if (isIntegral!T)
            if (origin != 0)
                return value >= origin ? cast(real)(cast(ulong)value - cast(ulong)origin)
                                       : -cast(real)(cast(ulong)origin - cast(ulong)value);
        return cast(real)value - origin;
    }
}

// Retain the origin in the observation type until the two estimates (or
// an observation and the MAD center) have been subtracted.
package struct QuantileLocation(T)
{
    QuantileOrigin!T base;
    real offset;

    this(T value)
    {
        base = QuantileOrigin!T(value, value);
        offset = base(value);
    }

    this(QuantileOrigin!T base, real offset)
    {
        this.base = base;
        this.offset = offset;
    }

    real distance(T x) const { return base(x) - offset; }

    real halfDistance(T x) const
    {
        return (cast(real)x / 2 - cast(real)base.origin / 2) - offset / 2;
    }

    real difference(QuantileLocation lower) const
    {
        import std.math : isFinite;
        const gap = lower.base(base.origin);
        if (isFinite(gap))
            return gap + (offset - lower.offset);
        return 2 * (lower.halfDistance(base.origin) + offset / 2);
    }
}

// Two-term arithmetic for sensitive uniform-window queries. Inputs
// are normalized masses, counts and probabilities: even the splitter products
// stay far below real.max for any addressable workspace. This retains low-order
// terms, not arbitrary precision; normalized-weight underflow remains possible.
package struct WeightedQuantileExpansion
{
    @safe pure nothrow @nogc:
    real hi = 0, lo = 0;

    this(real value) { hi = value; }

    package static WeightedQuantileExpansion normalized(real a, real b)
    {
        WeightedQuantileExpansion result;
        result.hi = a + b;
        const z = result.hi - a;
        result.lo = (a - (result.hi - z)) + (b - z);
        return result;
    }

    WeightedQuantileExpansion opBinary(string op)(WeightedQuantileExpansion b) const
        if (op == "+" || op == "-" || op == "*")
    {
        static if (op == "+")
        {
            const sum = hi + b.hi, z = sum - hi;
            return normalized(sum, (hi - (sum - z)) + (b.hi - z) + lo + b.lo);
        }
        else static if (op == "-")
        {
            b.hi = -b.hi; b.lo = -b.lo;
            return this + b;
        }
        else
        {
            enum real splitter = (1UL << ((real.mant_dig + 1) / 2)) + 1.0L;
            const product = hi * b.hi, ca = splitter * hi, cb = splitter * b.hi;
            const ah = ca - (ca - hi), al = hi - ah;
            const bh = cb - (cb - b.hi), bl = b.hi - bh;
            return normalized(product, ((ah * bh - product) + ah * bl + al * bh) +
                al * bl + hi * b.lo + lo * b.hi + lo * b.lo);
        }
    }

    int opCmp(WeightedQuantileExpansion b) const
    {
        const d = this - b;
        return d.hi > 0 ? 1 : d.hi < 0 ? -1 : d.lo > 0 ? 1 : d.lo < 0 ? -1 : 0;
    }

    real value() const { return hi + lo; }
}

// Keep the estimated rank-rounding scale 4*T.epsilon*N at most 2^-30 on
// the ordinary path. This is a conservative dispatch policy, not a promise of
// correctly rounded output: output error also depends on the observation gap.
// Wider real types can represent every supported frequency below this cutoff.
private enum ulong frequencyRankLimitFor(T) = T.mant_dig >= 97 ?
    ulong.max : 1UL << (T.mant_dig - 33);
package enum ordinaryFrequencyRankLimit = frequencyRankLimitFor!real;

package struct FrequencyQuantileRank
{
    ulong index;
    real fraction;
}

package FrequencyQuantileRank frequencyQuantileRank(QuantileAlgo algorithm, P)(
    ulong total, P probability)
    if (isHyndmanFanQuantile!algorithm && algorithm != QuantileAlgo.type7 && algorithm != QuantileAlgo.type8)
{
    if (total == 1) return FrequencyQuantileRank(0, 0);
    const ranks = quantileRanks!algorithm(total, probability);
    return FrequencyQuantileRank(ranks.lower, ranks.fraction);
}

package FrequencyQuantileRank frequencyQuantileRank(QuantileAlgo algorithm)(
    ulong total, real probability)
    if (algorithm == QuantileAlgo.type7 || algorithm == QuantileAlgo.type8)
{
    import std.math: floor;
    if (total > ordinaryFrequencyRankLimit)
        return compensatedFrequencyQuantileRank!algorithm(total, probability);
    static if (algorithm == QuantileAlgo.type7)
        const rank = cast(real)(total - 1) * probability;
    else
        // Equivalent to (N+1/3)*p-2/3, with an exact zero correction at p=0.5.
        const rank = cast(real)(total - 1) * probability + (4 * probability - 2) / 3;
    if (rank <= 0) return FrequencyQuantileRank(0, 0);
    if (rank >= cast(real)(total - 1)) return FrequencyQuantileRank(total - 1, 0);
    const index = cast(ulong) floor(rank);
    const fraction = rank - index;
    return FrequencyQuantileRank(index, fraction);
}

// Keep the integer part and fractional part separate. At large total counts,
// adding a small correction to the full rank would immediately round it away.
private FrequencyQuantileRank compensatedFrequencyQuantileRank(QuantileAlgo algorithm)(
    ulong total, real probability)
{
    import std.math: floor;
    enum fromType7 = algorithm == QuantileAlgo.type7 || algorithm == QuantileAlgo.type8;
    const a = cast(real)(fromType7 ? total - 1 : total);
    const rank = a * probability;

    // Dekker's split recovers the low part lost by the product. Both operands
    // are bounded here (a <= ulong.max and 0 < probability < 1), so splitting
    // cannot overflow. Unlike a plain multiply-add, this does not require a
    // hardware fused operation for real.
    enum real splitter = (1UL << ((real.mant_dig + 1) / 2)) + 1.0L;
    const ca = splitter * a, cb = splitter * probability;
    const ah = ca - (ca - a), al = a - ah;
    const bh = cb - (cb - probability), bl = probability - bh;
    const residual = ((ah * bh - rank) + ah * bl + al * bh) + al * bl;
    auto index = cast(ulong) floor(rank);
    auto fraction = (rank - cast(real) index) + residual;
    static if (algorithm == QuantileAlgo.type8)
    {
        // Type 8 adds (4*p-2)/3 to the type 7 rank. Sum three times the
        // fractional part and that numerator with compensation. Subtract any
        // whole-rank carry BEFORE dividing by three; dividing first can erase
        // a small remainder when the quotient rounds to an integer.
        real sum = 0, error = 0;
        foreach (x; [rank - cast(real) index, 2 * (rank - cast(real) index),
                     residual, 2 * residual, 4 * probability, -2.0L])
        {
            const next = sum + x;
            const z = next - sum;
            error += (sum - (next - z)) + (x - z);
            sum = next;
        }
        const shift = cast(int) floor((sum + error) / 3);
        if (shift < 0 && index == 0) return FrequencyQuantileRank(0, 0);
        if (shift < 0) --index;
        else if (shift > 0) ++index;
        const x = -3.0L * shift;
        const next = sum + x;
        const z = next - sum;
        error += (sum - (next - z)) + (x - z);
        fraction = (next + error) / 3;
    }
    else static if (!fromType7)
    {
        // Apply the ordinary offset to the fractional part of N*p. Keep its
        // low term through the carry: (N+1)*p can be just above an integer.
        alias E = WeightedQuantileExpansion;
        const remainder = E(rank - cast(real)index) + E(residual) +
            continuousQuantileOffset!algorithm(E(probability)) - E(1);
        const shift = cast(int)floor(remainder.hi);
        if (shift < 0 && index < cast(ulong)(-shift)) return FrequencyQuantileRank(0, 0);
        if (shift < 0) index -= -shift;
        else index += shift;
        fraction = (remainder - E(shift)).value;
    }
    // Normalize rounding residuals on either side of an integer rank, then
    // clamp the upper endpoint before looking for a following observation.
    if (fraction < 0)
    {
        if (index == 0) return FrequencyQuantileRank(0, 0);
        --index;
        fraction += 1;
    }
    else if (fraction >= 1)
    {
        ++index;
        fraction -= 1;
    }
    if (index >= total - 1) return FrequencyQuantileRank(total - 1, 0);
    return FrequencyQuantileRank(index, fraction);
}

package enum QuantileAllocation { gc, rc, custom }
package struct QuantileContext {}

package auto quantileSlice(T)(return scope auto ref T value)
{
    import mir.ndslice.slice: isSlice, toSlice;
    static if (isSlice!T)
        return value;
    else
        return value.toSlice;
}

package template isPhobosSortedRange(T)
{
    import std.range : SortedRange;
    import std.traits : isInstanceOf;
    enum isPhobosSortedRange = isInstanceOf!(SortedRange, T);
}

package auto sortedQuantileValues(Data)(return scope auto ref Data data)
{
    static if (isPhobosSortedRange!Data)
    {
        import std.traits : TemplateArgsOf;
        static assert(is(typeof(TemplateArgsOf!Data[1]) == string) &&
            TemplateArgsOf!Data[1] == "a < b", "expected the default ascending SortedRange predicate");
        return data;
    }
    else
    {
        import mir.ndslice.topology : flattened;
        return quantileSlice(data).flattened;
    }
}

package auto allocateQuantiles(T, QuantileAllocation allocation, Context)(
    ref Context context, size_t length)
{
    static if (allocation == QuantileAllocation.gc)
    {
        import mir.ndslice.slice: sliced;
        return (new T[length]).sliced;
    }
    else static if (allocation == QuantileAllocation.rc)
    {
        import mir.ndslice.allocation: rcslice;
        return rcslice!T([length], T.init);
    }
    else
    {
        import mir.ndslice.allocation: makeSlice;
        return makeSlice!T(context, length);
    }
}

package void releaseQuantiles(Context, Storage)(ref Context context, Storage storage)
{
    import std.experimental.allocator: dispose;
    context.dispose(storage.field);
}

version(mir_stat_test)
package struct QuantileTestAllocator(bool throwing = false)
{
    import std.experimental.allocator.mallocator: Mallocator;
    enum alignment = Mallocator.alignment;
    size_t allocations;
    size_t releases;
    size_t failAt;

    auto allocate(size_t bytes)
    {
        ++allocations;
        static if (throwing)
            if (failAt && allocations == failAt)
                throw new Exception("quantile allocation failure");
        return Mallocator.instance.allocate(bytes);
    }

    bool deallocate(void[] memory) @system pure nothrow @nogc
    {
        ++releases;
        return Mallocator.instance.deallocate(memory);
    }
}

// Scale a finite endpoint distance without overflowing the subtraction when
// the weighted distance still fits. Zero weight contributes nothing, even
// when the unweighted distance would overflow.
private W weightedQuantileGap(W, T, G)(T a, T b, G fraction)
{
    const W weight = fraction;
    if (weight == 0)
        return 0;
    const W x = a, y = b, gap = y - x;
    import std.math: isFinite;
    return isFinite(gap) ? gap * weight : y * weight - x * weight;
}

package F quantileSpreadFromParts(F, Level, T, G)(QuantileParts!(T, G) lower,
    QuantileParts!(T, G) upper, bool reversed = false)
{
    import std.traits: CommonType;
    static if (isIntegral!T)
    {
        const negative = upper.low < lower.low;
        const ulong distance = negative ?
            cast(ulong) lower.low - cast(ulong) upper.low :
            cast(ulong) upper.low - cast(ulong) lower.low;
        static if (isIntegral!F)
        {
            // Selection algorithms have integral results. Do not round a large
            // exact difference through floating point or silently wrap it.
            if (negative)
            {
                static if (F.min < 0)
                {
                    const ulong limit = cast(ulong) F.max + 1;
                    assert(distance <= limit, "interquartileRange: result is out of range");
                    if (distance == limit) return F.min;
                    return cast(F) -cast(long) distance;
                }
                else assert(false, "interquartileRange: negative unsigned result");
            }
            assert(distance <= F.max, "interquartileRange: result is out of range");
            return cast(F) distance;
        }
        else
        {
            const real anchor = negative ? -cast(real) distance : cast(real) distance;
            const real upperOffset = upper.fraction *
                cast(real)(cast(ulong) upper.high - cast(ulong) upper.low);
            const real lowerOffset = lower.fraction *
                cast(real)(cast(ulong) lower.high - cast(ulong) lower.low);
            return cast(F)(anchor + (upperOffset - lowerOffset));
        }
    }
    else static if (isFloatingPoint!T && isFloatingPoint!F)
    {
        alias Work = CommonType!(T, F, Level, double);
        import std.math: isFinite;
        if (!isFinite(lower.low) || !isFinite(lower.high) ||
            !isFinite(upper.low) || !isFinite(upper.high))
        {
            const Work a = lower.fraction == 0 ? cast(Work)lower.low :
                interpolateQuantile!Work(lower.low, lower.high, lower.fraction);
            const Work b = upper.fraction == 0 ? cast(Work)upper.low :
                interpolateQuantile!Work(upper.low, upper.high, upper.fraction);
            return cast(F)(b - a);
        }
        const negative = reversed;
        if (negative)
        {
            auto tmp = lower;
            lower = upper;
            upper = tmp;
        }
        // Retain the selected observations until subtraction. Separately
        // rounded quantiles can lose a small spread around a large offset.
        // For ordered probabilities, combine nonnegative interval lengths.
        Work value;
        if (lower.low == upper.low && lower.high == upper.high)
            value = weightedQuantileGap!Work(lower.low, lower.high, upper.fraction - lower.fraction);
        else
            value = (cast(Work)upper.low - cast(Work)lower.high) +
                weightedQuantileGap!Work(lower.low, lower.high, 1 - lower.fraction) +
                weightedQuantileGap!Work(upper.low, upper.high, upper.fraction);
        return cast(F)(negative ? -value : value);
    }
    else
    {
        // Integral output is available only for a selection estimator.
        // Convert the selected observations, then check their distance.
        alias Selected = QuantileParts!(F, G);
        return quantileSpreadFromParts!(F, Level)(Selected(cast(F)lower.low), Selected(cast(F)upper.low));
    }
}

// At p = 1/2 the Hyndman-Fan ranks select one observation or average two.
// Integral observations therefore share a common fractional deviation (0 or 1/2).
package struct IntegralMADCenter(T)
{
    private enum ulong bias = T.min < 0 ? 1UL << 63 : 0;
    private ulong anchor, half;

    this(G)(QuantileParts!(T, G) center)
    {
        assert(center.fraction == 0 || center.fraction == 0.5);
        const low = cast(ulong)center.low ^ bias;
        const gap = (cast(ulong)center.high ^ bias) - low;
        anchor = low + gap / 2;
        half = gap & 1;
    }

    ulong opCall(T observation) const
    {
        const value = cast(ulong)observation ^ bias;
        return value <= anchor ? anchor - value : value - anchor - half;
    }

    F finish(F, G)(QuantileParts!(ulong, G) deviations) const
    {
        assert(deviations.fraction == 0 || deviations.fraction == 0.5);
        if (!half && !deviations.fraction)
            return cast(F)deviations.low;
        // A half-integral center bounds every stored distance by ulong.max-1.
        // Restore that half before rounding the selected distance or midpoint.
        return midpoint!F(deviations.low + half, deviations.high);
    }
}

// No positive-mass observation lies between adjacent median ranks. Distances
// from the midpoint therefore share half the gap between the selected values.
package struct FloatingMADCenter(Work)
{
    Work low, high;

    this(Work low, Work high)
    {
        import std.math : isFinite;
        this.low = low;
        this.high = high;
        if (low == high || !isFinite(low) || !isFinite(high)) return;

        // FastTwoSum: subtract the larger-magnitude addend from the rounded
        // sum to check whether the smaller addend survived exactly.
        Work larger = high >= -low ? high : low;
        Work smaller = high >= -low ? low : high;
        Work sum = larger + smaller;
        if (!isFinite(sum))
        {
            // An overflowing sum has two normal, same-sign addends.
            larger /= 2;
            smaller /= 2;
            sum = larger + smaller;
            if (sum - larger == smaller) this.low = this.high = sum;
        }
        else
        {
            const middle = sum / 2;
            if (sum - larger == smaller && middle + middle == sum)
                this.low = this.high = middle;
        }
    }

    Work distance(Work x) const
    {
        return x <= low ? low - x : x - high;
    }

    Work halfDistance(Work x) const
    {
        return x <= low ? low / 2 - x / 2 : x / 2 - high / 2;
    }

    Work finish(Work first, Work last, bool halved = false) const
    {
        import std.math : isFinite;
        if (low == high)
        {
            const middle = midpoint!Work(first, last);
            return halved ? middle * 2 : middle;
        }
        // If halving the gap loses a subnormal unit, add the three terms
        // before division. A subnormal result has an exactly representable
        // doubled value, even when one selected distance is normal.
        const gap = high - low;
        if (!halved && gap / 2 + gap / 2 != gap && last <= Work.max / 4)
        {
            Summator!(Work, Summation.precise) total;
            total.put(first);
            total.put(last);
            total.put(gap);
            return total.sum / 2;
        }
        const middle = midpoint!Work(first, last);
        const halfGap = isFinite(gap) ? gap / 2 : high / 2 - low / 2;
        return (halved ? middle * 2 : middle) + halfGap;
    }
}
