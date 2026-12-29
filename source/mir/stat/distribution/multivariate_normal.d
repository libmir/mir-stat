/++
Density, log density, and rectangle probabilities for a multivariate normal
distribution with a mean vector and a positive-definite covariance matrix.
The density functions accept one observation or a batch. In zero dimensions the density is one and the log density is zero.

$(LREF multivariateNormalPDF) exponentiates each log density, including
the determinant contribution. The result can underflow to zero or overflow
to positive infinity. Batch PDF calls reuse one factorization and log determinant and write the densities
into the LPDF result storage. Use $(LREF multivariateNormalPDFBatch) for observations
in columns or $(LREF multivariateNormalPDF) for selected rows or columns.
For caller-owned buffers, use $(LREF multivariateNormalPDFBatchWithWorkspace) with
a prepared factor or $(LREF tryMultivariateNormalPDFBatchWithWorkspace) with an
unfactored matrix and factor scratch. A failed pivot leaves the result buffer untouched.

For $(D Fp) observations, the GC-managed scalar and batch PDF and LPDF accept a labeled
covariance or precision matrix or a Cholesky factor of either. The corresponding
named functions also accept these inputs. A raw matrix is factored as $(D_INLINECODE L * D * L.transpose) with guarded arithmetic.
Factorization throws if a pivot cannot be resolved as positive.
The density calculation retains separate exponents and extra coefficient bits.
Severe cancellation in the density can yield NaN. Universal correct rounding
is unproven.

For repeated evaluations with the same parameters, $(LREF multivariateNormal)
captures the mean and factor and computes the normalization once. Use the
distribution's $(D lpdf) and $(D pdf) methods for individual observations or
$(D lpdfBatch) and $(D pdfBatch) for a matrix of observations in columns.
$(LREF rcMultivariateNormal) and $(LREF makeMultivariateNormal) select RC and
custom storage. For example, a custom model can evaluate each new observation
with $(D model.lpdfWithWorkspace(x, work)), reusing the same length-k buffer.
The four $(D WithWorkspace) methods are available for every storage policy.

$(H4 Matrix inputs)

Supply a dense square matrix, including a strided view. A view records the
representation and the selected triangle while referencing the existing entries.

$(TABLE
$(TR $(TH Matrix supplied) $(TH View for PDF and LPDF) $(TH PDF accepting the matrix directly) $(TH LPDF accepting the matrix directly))
$(TR $(TD Covariance matrix S) $(TD $(D_INLINECODE covarianceView(s))) $(TD $(D_INLINECODE multivariateNormalPDFFromCovariance)) $(TD $(D_INLINECODE multivariateNormalLPDFFromCovariance)))
$(TR $(TD Precision matrix P (the inverse of S)) $(TD $(D_INLINECODE precisionView(p))) $(TD $(D_INLINECODE multivariateNormalPDFFromPrecision)) $(TD $(D_INLINECODE multivariateNormalLPDFFromPrecision)))
$(TR $(TD Cholesky factor of S) $(TD $(D_INLINECODE covarianceCholeskyView(factor))) $(TD $(D_INLINECODE multivariateNormalPDFFromCovarianceCholesky)) $(TD $(D_INLINECODE multivariateNormalLPDFFromCovarianceCholesky)))
$(TR $(TD Cholesky factor of P) $(TD $(D_INLINECODE precisionCholeskyView(factor))) $(TD $(D_INLINECODE multivariateNormalPDFFromPrecisionCholesky)) $(TD $(D_INLINECODE multivariateNormalLPDFFromPrecisionCholesky)))
)

The upper triangle is the default. These equivalent calls read the lower triangle of p:
---
multivariateNormalLPDF(x, mean, precisionView!(TrianglePolicy.lower)(p));
multivariateNormalLPDFFromPrecision!(TrianglePolicy.lower)(x, mean, p);
---
For an upper precision factor U, $(D_INLINECODE P = U.transpose * U). For a lower precision
factor L, $(D_INLINECODE P = L * L.transpose).

The four view constructors are available from $(MREF mir,stat,covariance_views)
and this module.

$(H4 Factor reuse and failure)

A built-in floating-point call with an unfactored covariance or precision matrix computes its Cholesky
factor once, even for a whole batch. Reusing the view in another call reuses
the matrix entries. To reuse the factorization as well, pass a view of the
prepared factor. Each batch computes the log determinant once.

The ordinary allocating functions throw if factorization fails. With an
unfactored matrix, the $(D try) functions report the Cholesky step instead.
For a single observation, $(LREF MultivariateNormalPDFResult) holds the density
and $(LREF MultivariateNormalLPDFResult) holds the log density. Both include
$(D failedPivot). Zero means success. On failure the pivot is one-based and
the density or log density is NaN. For an allocated batch,
$(LREF MultivariateNormalPDFBatchResult) and $(LREF MultivariateNormalLPDFBatchResult)
hold the same pivot and a result vector, empty on failure. An empty batch still checks the matrix.
With custom iterators or allocators, attributes such as $(D nothrow) depend
on the operations they supply.

$(H4 Batch evaluation)

Suppose a test rig records inlet, chamber, and outlet temperatures in degrees
Celsius on each of 100 runs. Store the observations in a 100-by-3 matrix,
one run per row. The following call returns 100 log densities in run order,
so $(D result[1]) corresponds to the second run.
---
auto result = multivariateNormalLPDF(rows.byDim!0, mean, covarianceView(covariance));
---
The default result uses GC storage, the $(D rc) form returns an owning
reference-counted vector, and the $(D make) form uses the supplied allocator
for result and scratch. For a 3-by-100 matrix with one run per column, pass
the matrix directly to the corresponding $(D Batch) function.

$(H4 Batch workspace and performance)

With caller-owned storage, supply a result vector of length 100 and select
the rows of a 100-by-3 scratch matrix with $(D workRows.byDim!0). If the
second run records $(D [12, 21, 35]) and the mean is $(D [10, 20, 30]),
its scratch row holds $(D [2, 1, 5]) after centering. The batch transforms
those centered values in place. A transpose view lets the batch routine
process observations as columns while the three readings of each run stay
together in row-major storage. Subtraction takes place in the input element
type and can overflow before the factor is applied.

The full batch uses 300 observation scratch elements (100 runs × 3 readings per run).
Processing ten runs per call uses 30. The workspace call for an unfactored
matrix also needs a 3-by-3 factor workspace. A prepared factor can be shared
across the smaller calls. With a compatible layout, BLAS can transform the
full batch in one triangular solve or multiply. The faster batch size
depends on the dimensions, storage layout, and backend.

$(H4 Rectangle probabilities)

$(LREF multivariateNormalRectangleProbability) evaluates the probability that
all coordinates lie between corresponding lower and upper bounds. Pass the
mean and a labeled covariance matrix. Negative-infinite lower bounds give a
lower-orthant probability (the multivariate CDF). For example, lower bounds
$(D [-double.infinity, -double.infinity]) and upper bounds $(D [10, 20])
give the probability that the first measurement is at most 10 and the second
is at most 20 on the same draw. The result includes the probability, the numerical
status, an estimated absolute integration error when available, and the
evaluation count. $(LREF MultivariateNormalRectangleOptions) controls the
tolerances, budget, and seed for built-in inputs. The $(D Fp) overload returns
$(LREF FpMultivariateNormalRectangleResult) and evaluates products of independent
marginal intervals and correlated pairs. Both overloads also support guarded
quadrature for finite boxes with three connected bounded coordinates, optionally accompanied by one independent marginal interval.

$(H4 Probability ellipsoids)

For a normal observation in k dimensions with a specified mean and
positive-definite covariance, its squared Mahalanobis distance from the mean
has a chi-squared distribution with k degrees of freedom. The ellipsoid
containing 95% of observations consists of the points whose squared distance
is at most $(D chi2InvCDF(0.95, k)). The same cutoff applies to every
observation from that distribution.

Given a squared distance $(D d2), $(D chi2CDF(d2, k)) is the probability
inside the contour through that point. Use $(D chi2CCDF(d2, k)) for the
probability of a new observation lying farther from the mean.

For example, suppose two correlated measurements have mean $(D [0, 0]) and
a covariance with lower Cholesky factor $(D [[2, 0], [1, 1]]). For the point
$(D [4, 2]), the squared distance is 4.
---
double[2] point = [4, 2], mean = [0, 0];
double[4] lower = [2, 0, 1, 1];
auto metric = covarianceCholeskyView!(TrianglePolicy.lower)(lower[].sliced(2, 2));
const d2 = mahalanobisSquared(point[], mean[], metric);
const cutoff = chi2InvCDF(0.95, 2);
assert(d2 <= cutoff); // Inside the 95% ellipse (squared radius about 5.99).
const outside = chi2CCDF(d2, 2); // About 13.5% of draws lie farther out.
---

Now move the center of the same ellipse to $(D [2, 1]), keeping the covariance
and squared radius fixed. Squared distances of draws from the new center
follow a noncentral chi-squared distribution. Its noncentrality is the
squared Mahalanobis distance between the mean and the new center, computed
with the same factor. Here the centers are one Mahalanobis unit apart.
---
double[2] center = [2, 1];
const lambda = mahalanobisSquared(mean[], center[], metric);
const enclosed = noncentralChi2CDF(cutoff, 2, lambda);  // About 86.73% inside.
const excluded = noncentralChi2CCDF(cutoff, 2, lambda); // About 13.27% outside.
---
To enclose 95% again around the new center, use the inverse CDF to find the larger squared radius.
---
const shiftedCutoff = noncentralChi2InvCDF(0.95, 2, lambda); // About 8.64.
---
These functions are in $(MREF mir,stat,distribution,noncentral_chi2).

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.distribution.multivariate_normal;

version(mir_stat_test) version = mir_stat_test_multivariate_normal;
version(mir_stat_test_blas) version = mir_stat_test_multivariate_normal;

public import mir.stat.covariance_views: CovarianceMetric, CovarianceRepresentation, TrianglePolicy,
    covarianceView, precisionView, covarianceCholeskyView, precisionCholeskyView;
private import mir.stat.covariance_views: isCovarianceMetric, labelCovariance;
private import mir.stat.internal.linearAlgebra.types: isObservationSelection, ObservationColumns, observationColumns,
    asView, compatible, fpArray, matrix, vector, Element;
private import mir.stat.distribution.internal.fp_multivariate_normal: factorDensity, rawDensity;

private enum fpDensityInputs(X, C, M, size_t rank = 1) = isCovarianceMetric!M &&
    fpArray!(X, rank) && fpArray!(C, 1) && is(Element!X == Element!C) &&
    is(Element!X == Element!(typeof(M.init.storage)));

private import mir.stat.internal.mahalanobis: mahalanobisWithWorkspace, mahalanobisBatchWithWorkspace;
private import mir.stat.internal.linearAlgebra.cholesky: tryCholeskyDecomposeInto, logDeterminantFromCholesky;
private import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice, allocate;

/// Outcome of a multivariate normal rectangle probability calculation.
enum MultivariateNormalRectangleStatus
{
    /// The integration or standardization could not resolve the probability.
    unresolved,
    /// The rectangle has an exact boundary probability of zero or one.
    exact,
    /// A marginal interval or product of independent marginals was evaluated directly.
    direct,
    /// The estimated integration error meets the requested tolerance.
    toleranceMet,
    /// The integration reached its work limit. The estimate and estimated error are available.
    budgetExhausted,
    /// The selected covariance triangle was nonfinite or failed positive-definite factorization.
    invalidCovariance
}

/// Accuracy controls for $(LREF multivariateNormalRectangleProbability).
struct MultivariateNormalRectangleOptions
{
    /// Absolute probability tolerance. Zero selects relative tolerance alone by default.
    double absoluteTolerance = 0;
    /// Relative tolerance as a fraction of the estimated probability.
    double relativeTolerance = 0.01;
    /// Maximum integrand evaluations. Must be at least 1024.
    size_t maxEvaluations = 16384;
    /// Local random-shift seed for integration in dimensions three through eight.
    ulong seed = 5489;
}

/// Probability and numerical diagnostics for a multivariate normal rectangle.
struct MultivariateNormalRectangleResult
{
    /// How the calculation finished.
    MultivariateNormalRectangleStatus status;
    /// Probability estimate, including the last estimate on budget exhaustion.
    /// NaN when no estimate is available. An unresolved zero may indicate underflow.
    double probability;
    /// Estimated absolute integration error, zero for an exact boundary, or NaN
    /// when the method has no error estimate. The three-coordinate finite-box
    /// rule includes a roundoff allowance. Other methods estimate integration error only.
    double estimatedError;
    /// Number of integrand evaluations, including work spent before an unresolved
    /// sample. Direct evaluations and parameter preparation do not contribute.
    size_t evaluations;
}

/// Outcome of a guarded extended-precision normal rectangle calculation.
enum FpMultivariateNormalRectangleStatus
{
    /// Working precision, the integration budget, or the supported dimension was insufficient.
    unresolved,
    /// An empty or unbounded rectangle gave its exact probability.
    exact,
    /// A marginal product or bivariate calculation returned a guarded probability.
    evaluated,
    /// The selected covariance triangle was nonfinite or demonstrably not positive definite.
    invalidCovariance
}

/++
Extended-precision probability and its numerical status.

Params:
    T = Extended-precision probability type of the inputs.
+/
struct FpMultivariateNormalRectangleResult(T)
{
    /// How the calculation finished.
    FpMultivariateNormalRectangleStatus status;
    /// Probability in the input type. NaN means no estimate is available.
    T probability;
}

/++
Evaluate the probability that every coordinate of a multivariate normal observation
lies between its corresponding lower and upper bounds.

Params:
    lower = Vector of lower bounds in the original measurement units.
    upper = Vector of upper bounds, each at least its corresponding lower bound.
        Either endpoint may be infinite. A NaN endpoint yields an unresolved result
        for a valid covariance.
    mean = Vector of finite means in the same units as the bounds.
    covariance = Typed dense positive-definite covariance view. The selected triangle
        must be finite. All inputs have double elements and the same dimension
        from zero through eight.
    options = Integration controls. Tolerances must be finite and nonnegative.
        The stopping threshold is the larger of the absolute tolerance and the
        relative tolerance times the estimated probability. Defaults request 1%
        relative accuracy with a budget of 16384 integrand evaluations.

Returns:
    A $(LREF MultivariateNormalRectangleResult). Zero dimensions or a fully
    unbounded rectangle give probability one. Any zero-width coordinate gives
    zero. Covariance validation applies to these cases as well.

    A single bounded coordinate is evaluated directly in any dimension, using
    its original interval width. When exact zero cross-covariances separate the
    bounded coordinates into singletons and pairs, multiply their marginal and
    bivariate probabilities. Pairs use deterministic quadrature when needed
    and share the evaluation budget. The product error estimate includes the
    cross-products of the individual integration errors. The stopping test
    uses the scaled product and error. A positive product error too small to
    report as a positive double is reported as the smallest positive double.
    Each pair has an
    internal limit of 128 panels.
    Three connected bounded coordinates with finite endpoints can use
    tensor Gauss-Legendre quadrature when its truncation bound meets the
    requested tolerance within the evaluation budget, with an additional
    allowance for double roundoff. One independent marginal interval can multiply
    the finite-box probability. Rule selection then uses the product error and tolerance.
    Other connected groups, or budgets too
    small to reserve the starting panels for every pair, use seeded integration
    in groups of 16 evaluations.
    On that path an interval whose width loses precision during centering
    can yield an unresolved result. A fixed seed
    and inputs reproduce the result within the same build. The stopping test
    also uses bounds from the marginal probabilities if the group estimates
    agree to roundoff or the sampling is too coarse to resolve a narrow
    conditional spread. These bounds can be conservative. A toleranceMet status
    describes the method's error estimate and does not guarantee actual accuracy.
+/
MultivariateNormalRectangleResult multivariateNormalRectangleProbability(L, U, C, M)(
    scope auto ref L lower, scope auto ref U upper, scope auto ref C mean, scope auto ref M covariance,
    MultivariateNormalRectangleOptions options = MultivariateNormalRectangleOptions.init)
    if (vector!L && vector!U && vector!C && is(Element!L == double) &&
        is(Element!U == double) && is(Element!C == double) &&
        isCovarianceMetric!M && M.form == CovarianceRepresentation.covariance &&
        is(Element!(typeof(M.init.storage)) == double))
{
    import mir.math.common : sqrt;
    import mir.ndslice.slice : sliced;
    import mir.stat.distribution.internal.bivariate_normal_rectangle : normalIntervalMass, rectangleCorrelation,
        RectangleCorrelation, covarianceRectangleEstimate, rectanglePairStartBudget, factorScale,
        scaledSubnormalIntervalMass;
    import mir.stat.distribution.internal.normal_rectangle_integral : integrateNormalRectangle, rectangleMaxDimension,
        rectangleMinEvaluations, RectangleIntegralStatus;
    import mir.stat.distribution.internal.normal_rectangle_order : orderNormalRectangle, RectangleOrderStatus;
    import mir.stat.internal.standardize : standardize;
    import std.math : isFinite, isNaN;

    alias S = MultivariateNormalRectangleStatus;
    alias Result = MultivariateNormalRectangleResult;
    auto l = lower.asView, u = upper.asView, m = mean.asView;
    const n = m.length;
    assert(n <= rectangleMaxDimension && l.length == n && u.length == n);
    assert(covariance.storage.length!0 == n && covariance.storage.length!1 == n);
    assert(isFinite(options.absoluteTolerance) && options.absoluteTolerance >= 0);
    assert(isFinite(options.relativeTolerance) && options.relativeTolerance >= 0);
    assert(options.maxEvaluations >= rectangleMinEvaluations);

    bool empty, missing;
    size_t bounded;
    size_t[rectangleMaxDimension] active;
    double cross(size_t i, size_t j)
    {
        static if (M.triangle == TrianglePolicy.upper) return covariance.storage[i, j];
        else return covariance.storage[j, i];
    }
    foreach (i; 0 .. n)
    {
        assert(isFinite(m[i]) && !(u[i] < l[i]));
        empty |= l[i] == u[i];
        missing |= isNaN(l[i]) || isNaN(u[i]);
        if (l[i] != -double.infinity || u[i] != double.infinity)
            active[bounded++] = i;
        foreach (j; 0 .. i + 1)
        {
            if (!isFinite(cross(j, i))) return Result(S.invalidCovariance);
        }
    }

    RectangleCorrelation correlation;
    if (n == 1 && !(covariance.storage[0, 0] > 0)) return Result(S.invalidCovariance);
    if (n == 2)
    {
        correlation = rectangleCorrelation(covariance.storage[0, 0], cross(0, 1), covariance.storage[1, 1]);
        if (!isFinite(correlation.residual)) return Result(S.invalidCovariance);
    }
    double[rectangleMaxDimension * rectangleMaxDimension] buffer = void;
    auto factor = buffer[0 .. n * n].sliced(n, n);
    double[rectangleMaxDimension] a, b, typical;
    size_t[rectangleMaxDimension] order;
    // Validate with the same residual arithmetic used for integration.
    bool validCovariance()
    {
        a[] = -double.infinity;
        b[] = double.infinity;
        return orderNormalRectangle(covariance, a[0 .. n], b[0 .. n], order[0 .. n],
            factor, typical[0 .. n]) == RectangleOrderStatus.success;
    }
    double marginalMass(bool scaled = false)(size_t marginal)
    {
        const sd = sqrt(covariance.storage[marginal, marginal]);
        const left = standardize(l[marginal], m[marginal], sd);
        const width = standardize(u[marginal], l[marginal], sd);
        if (width < double.min_normal)
        {
            const mass = scaledSubnormalIntervalMass(left, u[marginal] - l[marginal], sd);
            return scaled ? mass : mass / factorScale;
        }
        return normalIntervalMass!scaled(left, standardize(u[marginal], m[marginal], sd), width);
    }
    if (missing || empty || bounded <= 1)
    {
        if (n > 2 && !validCovariance())
            return Result(S.invalidCovariance);
        if (missing) return Result(S.unresolved);
        if (empty || bounded == 0) return Result(S.exact, empty ? 0 : 1, 0);
        const p = marginalMass(active[0]);
        return Result(p > 0 ? S.direct : S.unresolved, p);
    }

    auto pairEstimate(bool scaled = false)(size_t x, size_t y, RectangleCorrelation corr,
        double absolute, double relative, size_t budget)
    {
        double[2] left, right, width;
        foreach (k, i; [x, y])
        {
            const sd = sqrt(covariance.storage[i, i]);
            left[k] = standardize(l[i], m[i], sd);
            right[k] = standardize(u[i], m[i], sd);
            width[k] = standardize(u[i], l[i], sd);
        }
        return covarianceRectangleEstimate!scaled(left, right, width, corr, absolute, relative, budget);
    }
    if (n == 2)
    {
        auto q = pairEstimate(0, 1, correlation,
            options.absoluteTolerance, options.relativeTolerance, options.maxEvaluations);
        if (!(q.probability > 0) || (q.evaluations && q.probability < double.min_normal))
            return Result(S.unresolved, q.probability, double.nan, q.evaluations);
        if (q.evaluations == 0) return Result(S.direct, q.probability);
        const status = q.budgetExhausted ? S.budgetExhausted : S.toleranceMet;
        return Result(status, q.probability, q.estimatedError, q.evaluations);
    }

    size_t[rectangleMaxDimension] partner;
    partner[] = n;
    size_t pairs;
    bool independentBlocks()
    {
        foreach (j; 1 .. bounded) foreach (i; 0 .. j)
        {
            const x = active[i], y = active[j];
            if (cross(x, y) == 0) continue;
            if (partner[x] != n || partner[y] != n) return false;
            partner[x] = y;
            partner[y] = x;
            ++pairs;
        }
        return pairs * rectanglePairStartBudget <= options.maxEvaluations;
    }
    if (independentBlocks())
    {
        import std.algorithm : max;
        if (!validCovariance()) return Result(S.invalidCovariance);
        // Keep the running product and its error scaled until the final
        // conversion, including products near the subnormal rounding boundary.
        double product = factorScale, error = 0;
        size_t evaluations, remaining = pairs;
        // Leave room for the mixed error terms when several pairs contribute.
        // The final stopping test uses the caller's tolerances on the product.
        const divisor = pairs > 1 ? 2 * pairs : 1;
        foreach (x; active[0 .. bounded])
        {
            const y = partner[x];
            if (y < x) continue;
            double mass, localError = 0;
            if (y == n)
                mass = marginalMass!true(x);
            else
            {
                const corr = rectangleCorrelation(covariance.storage[x, x], cross(x, y), covariance.storage[y, y]);
                if (!isFinite(corr.residual)) return Result(S.invalidCovariance);
                const budget = (options.maxEvaluations - evaluations) / remaining;
                --remaining;
                const q = pairEstimate!true(x, y, corr, options.absoluteTolerance / divisor,
                    options.relativeTolerance / divisor, budget);
                evaluations += q.evaluations;
                mass = q.probability;
                if (q.evaluations) localError = q.estimatedError;
            }
            // Expand (product + error) * (mass + localError) without
            // subtracting two nearly equal products.
            error = (error * mass + (product + error) * localError) / factorScale;
            product = product * mass / factorScale;
        }
        const probability = product / factorScale;
        if (!(probability > 0) || (evaluations && probability < double.min_normal))
            return Result(S.unresolved, probability, double.nan, evaluations);
        if (!evaluations) return Result(S.direct, probability);
        const met = error <= max(options.absoluteTolerance * factorScale, options.relativeTolerance * product);
        const reportedError = error > 0 ? max(0x1p-1074, error / factorScale) : error;
        return Result(met ? S.toleranceMet : S.budgetExhausted, probability, reportedError, evaluations);
    }

    import mir.stat.distribution.internal.normal_finite_box: finiteBoxAxes, prepareFiniteNormalBox;
    bool connected(size_t i, size_t j) { return cross(i, j) != 0; }
    size_t[3] triple;
    size_t marginalAxis;
    if ((options.absoluteTolerance > 0 || options.relativeTolerance > 0) &&
        finiteBoxAxes!connected(active[0 .. bounded], triple, marginalAxis))
    {
        if (marginalAxis != size_t.max && !(covariance.storage[marginalAxis, marginalAxis] > 0))
            return Result(S.invalidCovariance);
        double mass = 1;
        bool exactMarginal = true;
        if (marginalAxis != size_t.max)
        {
            const i = marginalAxis;
            exactMarginal = (l[i] == m[i] && u[i] == double.infinity) ||
                (l[i] == -double.infinity && u[i] == m[i]);
            mass = exactMarginal ? 0.5 : marginalMass(i);
        }
        if (mass > 0 && mass <= 1)
        {
            auto rule = prepareFiniteNormalBox(l, u, m, covariance, triple[],
                options.absoluteTolerance, options.relativeTolerance, options.maxEvaluations, mass, exactMarginal);
            if (rule.order)
            {
                if (!validCovariance()) return Result(S.invalidCovariance);
                return Result(S.toleranceMet, rule.workingMass(), rule.error, rule.evaluations);
            }
        }
    }

    bool lost;
    foreach (i; 0 .. n)
    {
        a[i] = l[i] - m[i];
        b[i] = u[i] - m[i];
        lost |= !(a[i] < b[i]) || (isFinite(l[i]) && !isFinite(a[i])) || (isFinite(u[i]) && !isFinite(b[i]));
        if (m[i] != 0 && isFinite(l[i]) && isFinite(u[i]))
        {
            import mir.math.common : fabs;
            const width = u[i] - l[i];
            const centeredWidth = b[i] - a[i];
            if (isFinite(width))
                lost |= fabs(centeredWidth - width) > 8 * double.epsilon * width;
        }
    }
    if (!lost)
    {
        const ordered = orderNormalRectangle(covariance, a[0 .. n], b[0 .. n], order[0 .. n],
            factor, typical[0 .. n]);
        if (ordered == RectangleOrderStatus.invalidFactor) return Result(S.invalidCovariance);
        if (ordered == RectangleOrderStatus.success)
        {
            const r = integrateNormalRectangle(a[0 .. n], b[0 .. n], factor, options.seed,
                options.absoluteTolerance, options.relativeTolerance, options.maxEvaluations);
            final switch (r.status)
            {
                case RectangleIntegralStatus.toleranceMet:
                    return Result(S.toleranceMet, r.probability, r.estimatedError, r.evaluations);
                case RectangleIntegralStatus.budgetExhausted:
                    return Result(S.budgetExhausted, r.probability, r.estimatedError, r.evaluations);
                case RectangleIntegralStatus.unresolved:
                    return Result(S.unresolved, r.probability, r.estimatedError, r.evaluations);
            }
        }
    }
    // A lost interval may be encountered before every covariance pivot was visited.
    if (!validCovariance())
        return Result(S.invalidCovariance);
    return Result(S.unresolved);
}

/// Probability that two measurements are both at or below their respective limits.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.math.common : fabs;
    import mir.ndslice.slice : sliced;

    double[2] lower = -double.infinity;
    double[2] upper = [10, 20], mean = [10, 20];
    double[4] entries = [4, 3, 3, 9]; // Standard deviations 2 and 3, correlation 0.5.
    auto covariance = covarianceView(entries[].sliced(2, 2));
    const result = multivariateNormalRectangleProbability(lower[], upper[], mean[], covariance);

    // With these limits at the means, one third of draws meet both limits.
    assert(result.status == MultivariateNormalRectangleStatus.toleranceMet);
    assert(fabs(result.probability - 1.0 / 3) < 0.001);
}

/// Probability that three correlated measurements each fall within one standard deviation of the mean.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    double[3] lower = -1, upper = 1, mean = 0;
    double[9] entries = [1, 0.5, 0.5, 0, 1, 0.5, 0, 0, 1];
    auto covariance = covarianceView(entries[].sliced(3, 3));
    const r = multivariateNormalRectangleProbability(lower[], upper[], mean[], covariance);
    assert(r.status == MultivariateNormalRectangleStatus.toleranceMet);
    assert(r.probability > 0.372 && r.probability < 0.380);
    assert(r.estimatedError <= 0.01 * r.probability);
}

/// A caller can inspect the estimate when the evaluation budget runs out.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    double[3] lower = -double.infinity, upper = 0, mean = 0;
    double[9] entries = [1, 0.3, -0.5, 0, 1, 0.4, 0, 0, 1];
    auto covariance = covarianceView(entries[].sliced(3, 3));
    MultivariateNormalRectangleOptions options;
    options.relativeTolerance = 1e-12;
    options.maxEvaluations = 1024;
    const r = multivariateNormalRectangleProbability(lower[], upper[], mean[], covariance, options);
    assert(r.status == MultivariateNormalRectangleStatus.budgetExhausted && r.evaluations == 1024);
    assert(r.probability > 0 && r.estimatedError > options.relativeTolerance * r.probability);
}


version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : abs, isNaN;

    alias prob = multivariateNormalRectangleProbability;
    alias S = MultivariateNormalRectangleStatus;
    double[4] entries = [1, double.nan, 1, 1 + double.epsilon];
    double[2] lower = [-double.infinity, 0], upper = [0, double.infinity], mean = 0;
    auto covariance = covarianceView!(TrianglePolicy.lower)(entries[].sliced(2, 2));
    MultivariateNormalRectangleOptions options;
    options.relativeTolerance = 1e-10;
    auto q = prob(lower[].sliced, upper[], mean[], covariance, options);
    assert(q.status == S.toleranceMet && q.evaluations > 0);
    assert(abs(q.probability / 2.3715934618099826e-9 - 1) < 1e-12);

    // Deterministic quadrature reports its own evaluations and error.
    entries[2] = 0.7;
    entries[3] = 1;
    double[2] finiteLower = [-1, -0.2], finiteUpper = [0.5, 1.4];
    options.relativeTolerance = 0;
    options.maxEvaluations = 1024;
    q = prob(finiteLower[], finiteUpper[], mean[], covariance, options);
    assert(q.status == S.budgetExhausted && q.evaluations > 0 && q.evaluations <= 1024);
    assert(q.estimatedError > 0 && abs(q.probability - 0.2699780669850152) < 1e-13);

    entries[2] = 0;
    q = prob(lower[], upper[], mean[], covariance);
    assert(q.status == S.direct && q.evaluations == 0 && isNaN(q.estimatedError));
    assert(abs(q.probability - 0.25) < 1e-15);
    upper[0] = double.infinity;
    q = prob(lower[], upper[], mean[], covariance);
    assert(q.status == S.direct && abs(q.probability - 0.5) < 1e-15);

    upper[1] = lower[1];
    q = prob(lower[], upper[], mean[], covariance);
    assert(q.status == S.exact && q.probability == 0 && q.estimatedError == 0);
    entries[2] = 2;
    assert(prob(lower[], upper[], mean[], covariance).status == S.invalidCovariance);
    static assert(!__traits(compiles, prob(lower[], upper[], mean[], precisionView(entries[].sliced(2, 2)))));

    auto one = covarianceView(entries[0 .. 1].sliced(1, 1));
    mean[0] = -1;
    lower[0] = 0;
    upper[0] = 1e-20;
    q = prob(lower[0 .. 1], upper[0 .. 1], mean[0 .. 1], one);
    assert(q.status == S.direct && abs(q.probability / 2.4197072451914334e-21 - 1) < 1e-14);
    lower[0] = 40;
    upper[0] = 41;
    q = prob(lower[0 .. 1], upper[0 .. 1], mean[0 .. 1], one);
    assert(q.status == S.unresolved && q.probability == 0 && isNaN(q.estimatedError));
    entries[0] = 0;
    assert(prob(lower[0 .. 1], upper[0 .. 1], mean[0 .. 1], one).status == S.invalidCovariance);

    auto empty = lower[0 .. 0];
    q = prob(empty, empty, empty, covarianceView(empty.sliced(0, 0)));
    assert(q.status == S.exact && q.probability == 1 && q.estimatedError == 0 && q.evaluations == 0);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : isNaN;

    alias S = MultivariateNormalRectangleStatus;
    double[3] lower = -double.infinity, upper = double.infinity, mean = 0;
    double[9] cov = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    auto metric = covarianceView(cov[].sliced(3, 3));
    auto run() { return multivariateNormalRectangleProbability(lower[], upper[], mean[], metric); }
    auto q = run();
    assert(q.status == S.exact && q.probability == 1);
    cov[8] = 0;
    assert(run().status == S.invalidCovariance);
    cov[8] = 1;
    lower[0] = double.nan;
    q = run();
    assert(q.status == S.unresolved && isNaN(q.probability));
    lower[0] = 0;
    upper[0] = 1e-20;
    mean[0] = -1;
    assert(run().status == S.direct);
    upper[0] = 1.2e-16;
    q = run();
    const marginal = multivariateNormalRectangleProbability(lower[0 .. 1], upper[0 .. 1],
        mean[0 .. 1], covarianceView(cov[0 .. 1].sliced(1, 1)));
    assert(q.status == S.direct && q.probability == marginal.probability && q.evaluations == 0);
    upper[1] = 0;
    q = run();
    assert(q.status == S.direct && q.probability == marginal.probability * 0.5);
    cov[8] = -1;
    assert(run().status == S.invalidCovariance);
    cov[8] = double.nan;
    assert(run().status == S.invalidCovariance);

    // A duplicate coordinate stays singular when an independent one is appended.
    cov = [2, 2, 0, 0, 2, 0, 0, 0, 1];
    mean[] = 0;
    lower[] = -double.infinity;
    upper[] = 0;
    assert(run().status == S.invalidCovariance);
    upper[] = double.infinity;
    assert(run().status == S.invalidCovariance);
    // Increasing one diagonal by one ulp restores positive definiteness.
    cov[4] += 2 * double.epsilon;
    assert(run().status == S.exact);
    upper[] = 0;
    assert(run().status != S.invalidCovariance);
}


version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.algorithm : nextPermutation;
    import std.math : ldexp, nextUp, nextDown;

    alias S = MultivariateNormalRectangleStatus;
    // X[2] = 2*X[0] + 3*X[1]. Raising or lowering its variance by
    // one ulp changes the determinant from zero to positive or negative.
    double[9] input = [3, 1, 9, 1, 2, 8, 9, 8, 42], entries;
    double[3] lower = -double.infinity, upper, mean = 0;
    auto metric = covarianceView(entries[].sliced(3, 3));
    foreach (variance; [42.0, nextUp(42.0), nextDown(42.0)])
    {
        input[8] = variance;
        size_t[3] axes = [0, 1, 2];
        do
        {
            foreach (i, row; axes)
                foreach (j, col; axes)
                    entries[3 * i + j] = input[3 * row + col];
            upper[] = double.infinity;
            auto q = multivariateNormalRectangleProbability(lower[], upper[], mean[], metric);
            assert(q.status == (variance > 42 ? S.exact : S.invalidCovariance));
            upper[] = 0;
            q = multivariateNormalRectangleProbability(lower[], upper[], mean[], metric);
            assert((q.status == S.invalidCovariance) == (variance <= 42));
        } while (nextPermutation(axes[]));
        // Independent changes of measurement units preserve definiteness.
        foreach (i; 0 .. 3)
            foreach (j; 0 .. 3)
                entries[3 * i + j] = ldexp(input[3 * i + j], 400 * (cast(int)(i + j) - 2));
        upper[] = double.infinity;
        auto scaled = multivariateNormalRectangleProbability(lower[], upper[], mean[], metric);
        assert(scaled.status == (variance > 42 ? S.exact : S.invalidCovariance));
    }
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : isNaN;

    double[4] entries = [0.01, 0.05, 0, 1];
    auto covariance = covarianceView(entries[].sliced(2, 2));
    double[2] lower = [0, 0], upper = [0.001, double.infinity], mean;
    foreach (location; [-1e308, 1e308])
    {
        mean = [location, 0];
        const r = multivariateNormalRectangleProbability(lower[], upper[], mean[], covariance);
        assert(r.status == MultivariateNormalRectangleStatus.unresolved);
        assert(r.probability == 0 && isNaN(r.estimatedError) && r.evaluations == 0);
    }
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : abs, acos, asin, PI;

    const rho = 1 - 1e-12, s = 1e-9;
    double[9] entries = [1, rho, s, 0, 1, s, 0, 0, 1];
    auto covariance = covarianceView(entries[].sliced(3, 3));
    double[3] lower = -double.infinity, upper = 0, mean = 0;
    const reference = 0.25 - acos(rho) / (4 * PI) + asin(s) / (2 * PI);
    MultivariateNormalRectangleOptions options;
    options.relativeTolerance = 1e-9;
    options.maxEvaluations = 1024;
    foreach (seed; [5489, 1, 2, 3])
    {
        options.seed = seed;
        const r = multivariateNormalRectangleProbability(lower[], upper[], mean[], covariance, options);
        assert(r.status == MultivariateNormalRectangleStatus.budgetExhausted);
        assert(r.evaluations == options.maxEvaluations && abs(r.probability - reference) <= r.estimatedError);
    }
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : isNaN;

    // A finite interval can cover the entire representable standardized axis.
    foreach (i; 0 .. 2)
    {
        double[4] cov = [1, 0.05, 0, 1];
        cov[i * 3] = 0.01;
        double[2] lower = 0, upper = double.infinity, mean = 0;
        lower[i] = -double.max;
        upper[i] = double.max;
        const r = multivariateNormalRectangleProbability(lower[], upper[], mean[],
            covarianceView(cov[].sliced(2, 2)));
        assert(r.status == MultivariateNormalRectangleStatus.direct && r.probability == 0.5);
        assert(r.evaluations == 0 && isNaN(r.estimatedError));
    }

    // Reflection in the origin divides this symmetric strip into equal halves.
    double[4] correlated = [1, 0.5, 0, 1];
    double[2] stripLower = [-1e-6, 0], stripUpper = [1e-6, double.infinity], center = 0;
    const strip = multivariateNormalRectangleProbability(stripLower[], stripUpper[], center[],
        covarianceView(correlated[].sliced(2, 2)));
    const marginal = multivariateNormalRectangleProbability(stripLower[0 .. 1], stripUpper[0 .. 1],
        center[0 .. 1], covarianceView(correlated[0 .. 1].sliced(1, 1)));
    import std.math : abs;
    assert(strip.status == MultivariateNormalRectangleStatus.toleranceMet && strip.evaluations > 0);
    assert(abs(2 * strip.probability / marginal.probability - 1) < 1e-14);

    // The marginal masses are representable but their joint product underflows.
    double[9] cov = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    double[3] lower = 24, upper = 25, mean = 0;
    MultivariateNormalRectangleOptions options;
    options.maxEvaluations = 1024;
    const r = multivariateNormalRectangleProbability(lower[], upper[], mean[],
        covarianceView(cov[].sliced(3, 3)), options);
    assert(r.status == MultivariateNormalRectangleStatus.unresolved && r.probability == 0);
    assert(r.evaluations == 0 && isNaN(r.estimatedError));
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : abs, isNaN;

    alias S = MultivariateNormalRectangleStatus;
    double[4] lo = -double.infinity, hi = 0, mean = 0;
    double[16] entries = 0;
    auto a = entries[].sliced(4, 4);
    foreach (i; 0 .. 4) a[i, i] = 2;
    a[2, 0] = a[3, 1] = 1;
    a[0, 2] = double.nan;
    auto metric = covarianceView!(TrianglePolicy.lower)(a);
    MultivariateNormalRectangleOptions options;
    options.maxEvaluations = 1024;
    auto run() { return multivariateNormalRectangleProbability(lo, hi, mean, metric, options); }

    // Interleaved pairs each have orthant mass 1/3, as in the Fp regression.
    auto two = run();
    assert(two.status == S.toleranceMet && two.evaluations > 0 && two.evaluations < options.maxEvaluations);
    assert(abs(two.probability - 1.0 / 9) < 1e-12 && two.estimatedError <= 0.01 * two.probability);
    options.relativeTolerance = 0;
    auto tight = run();
    assert(tight.status == S.budgetExhausted && tight.evaluations <= options.maxEvaluations);
    assert(tight.estimatedError > 0);
    options.absoluteTolerance = 1e-8;
    hi[3] = double.infinity;
    auto single = run();
    assert(single.status == S.toleranceMet && single.evaluations < two.evaluations);
    assert(abs(single.probability - 1.0 / 6) < 1e-12 && single.estimatedError <= options.absoluteTolerance);
    a[1, 0] = 0x1p-1074;
    options.absoluteTolerance = 0;
    auto connected = run();
    assert(connected.status == S.budgetExhausted && connected.evaluations == options.maxEvaluations);
    a[1, 0] = 0;
    // This axis is unbounded, but its covariance still requires validation.
    a[3, 1] = 3;
    assert(run().status == S.invalidCovariance);

    double[3] lower = -double.infinity, upper = 0, center = 0;
    double[9] identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    lower[0] = 0;
    foreach (units; [5, 6])
    {
        // Two half-planes times an interval of density 1/sqrt(2*pi).
        upper[0] = units * 0x1p-1074;
        const r = multivariateNormalRectangleProbability(lower, upper, center,
            covarianceView(identity[].sliced(3, 3)));
        assert(r.status == (units == 5 ? S.unresolved : S.direct));
        assert(r.probability == (units == 5 ? 0 : 0x1p-1074));
        assert(r.evaluations == 0 && isNaN(r.estimatedError));
    }

    // The first standardized interval is 19/4 or 20/4 exponent-floor
    // units wide. The other marginals contribute Phi(1/16) and 1/2,
    // giving joint masses of about 0.49735 and 0.52353 floor units.
    identity[0] = 16;
    upper[1] = 0.0625;
    foreach (units; [19, 20])
    {
        upper[0] = units * 0x1p-1074;
        const r = multivariateNormalRectangleProbability(lower, upper, center,
            covarianceView(identity[].sliced(3, 3)));
        assert(r.status == (units == 19 ? S.unresolved : S.direct));
        assert(r.probability == (units == 19 ? 0 : 0x1p-1074));
    }

    // The product is normal but its positive quadrature error is less
    // than half the smallest double. Only a positive tolerance accepts it.
    identity[0] = 1;
    identity[5] = 0.5;
    upper[0] = 8 * double.min_normal;
    upper[1] = 0;
    foreach (absoluteTolerance; [0.0, 0x1p-1074])
    {
        options.absoluteTolerance = absoluteTolerance;
        const r = multivariateNormalRectangleProbability(lower, upper, center,
            covarianceView(identity[].sliced(3, 3)), options);
        assert(r.status == (absoluteTolerance == 0 ? S.budgetExhausted : S.toleranceMet));
        assert(r.probability >= double.min_normal && r.estimatedError == 0x1p-1074);
        assert(r.evaluations > 0 && r.evaluations <= options.maxEvaluations);
    }
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice : sliced;
    import std.math : abs;
    alias S = MultivariateNormalRectangleStatus;
    double[8] lo = -double.infinity, hi = 0, mean = 0;
    double[64] entries = 0;
    auto a = entries[].sliced(8, 8);
    foreach (i; 0 .. 8) a[i, i] = 2;
    foreach (i; 0 .. 4) a[i, i + 4] = 1;
    auto metric = covarianceView(a);
    MultivariateNormalRectangleOptions options;
    // The minimum budget cannot reserve four worst-case starting meshes.
    options.maxEvaluations = 1024;
    options.relativeTolerance = 0;
    auto q = multivariateNormalRectangleProbability(lo, hi, mean, metric, options);
    assert(q.status == S.budgetExhausted && q.evaluations == options.maxEvaluations);
    options = MultivariateNormalRectangleOptions.init;
    q = multivariateNormalRectangleProbability(lo, hi, mean, metric, options);
    assert(q.status == S.toleranceMet && abs(q.probability - 1.0 / 81) < 1e-12);
}

/++
Evaluate a normal rectangle probability from extended-precision bounds and covariance.
Validate the entire selected covariance triangle before applying boundary or marginal reductions.

Params:
    L = Lower-bound vector type with native-word $(D Fp) coefficient width through 512 bits.
    U = Upper-bound vector type with the same element type.
    C = Mean vector type with the same element type.
    M = Labeled covariance matrix type with the same element type.
    lower = Lower bounds in the original coordinate units, possibly infinite.
    upper = Upper bounds at least as large as the lower bounds. A NaN bound gives an unresolved result.
    mean = Finite means for zero through eight coordinates.
    covariance = Square positive-definite covariance with the same dimension as mean.
        Its label selects the upper or lower triangle.

Returns:
    An $(LREF FpMultivariateNormalRectangleResult) with the probability in the input element type.
    A zero-width interval gives zero and a fully unbounded rectangle gives one.
    Exact zero cross-covariances separate the bounded coordinates into independent groups.
    Multiply marginal and bivariate group probabilities before narrowing to the result type.
    Each correlated pair has an 8192-panel budget. A connected triple with finite endpoints can use tensor
    Gauss-Legendre quadrature, alone or with one independent bounded coordinate,
    with up to 24 nodes per axis. The rule tries axis permutations until it finds
    an admissible ordering. Any independent marginal mass is multiplied before rounding.
    The triple's standardized Cholesky pivots must exceed
    1/16 before taking square roots, and the upper bound on the Gaussian exponent
    magnitude over the box must be at most four. If the truncation bound cannot
    resolve the requested width, or a larger connected group is needed, the
    result is unresolved.
    An inconclusive covariance pivot or exhausted budget also gives unresolved status.
    For a nonempty rectangle a computed zero is reported as unresolved with probability zero.
    Guarded evaluation does not establish universal correct rounding.
+/
FpMultivariateNormalRectangleResult!(Element!L) multivariateNormalRectangleProbability(L, U, C, M)(
    scope auto ref L lower, scope auto ref U upper, scope auto ref C mean, scope auto ref M covariance)
    if (fpArray!(U, 1) && is(Element!L == Element!U) && fpDensityInputs!(L, C, M) &&
        M.form == CovarianceRepresentation.covariance)
{
    import mir.stat.distribution.internal.fp_bivariate_normal: BivariateNormal;
    import mir.stat.distribution.internal.fp_location_scale: position;
    import mir.stat.distribution.internal.fp_multivariate_normal: factorRawMetric;
    import mir.stat.distribution.internal.fp_scaled_probability: scaledSqrt;
    import mir.stat.distribution.internal.normal_rectangle_integral: rectangleMaxDimension;
    alias T = Element!L;
    alias F = BivariateNormal!T;
    alias Status = FpMultivariateNormalRectangleStatus;
    alias Result = typeof(return);
    auto lo = lower.asView, hi = upper.asView, mu = mean.asView, matrix = covariance.storage.asView;
    const n = mu.length;
    assert(n <= rectangleMaxDimension && lo.length == n && hi.length == n);
    assert(matrix.length!0 == n && matrix.length!1 == n);
    size_t[rectangleMaxDimension] active;
    size_t count;
    bool empty, missing;
    T entry(size_t i, size_t j)
    {
        static if (M.triangle == TrianglePolicy.lower) return matrix[j, i];
        else return matrix[i, j];
    }
    foreach (i; 0 .. n)
    {
        const l = lo[i], u = hi[i];
        assert(!mu[i].isSpecial);
        if (l.isNaN || u.isNaN) missing = true;
        else if (l.isInfinity || u.isInfinity)
        {
            const same = l.isInfinity && u.isInfinity && l.sign == u.sign;
            assert(same || (l.isInfinity ? l.sign : !u.sign));
            empty |= same;
        }
        else
        {
            const order = position(l, u);
            assert(order <= 0);
            empty |= order == 0;
        }
        if (!(l.isInfinity && l.sign && u.isInfinity && !u.sign)) active[count++] = i;
        const d = matrix[i, i];
        if (d.isSpecial || d.sign || !d.coefficient) return Result(Status.invalidCovariance, F.nan());
    }

    // Test every two-coordinate principal minor on the original dyadic
    // grid. Each product is exact at working precision, including when
    // forming the determinant requires cancellation of all its leading bits.
    auto determinant(size_t i, size_t j)
    {
        auto product = F.times(F.B.term(matrix[i, i]), F.B.term(matrix[j, j]));
        return F.sub(product, F.square(F.B.term(entry(i, j))));
    }
    bool correlated;
    foreach (j; 1 .. n) foreach (i; 0 .. j)
    {
        const cross = entry(i, j);
        if (cross.isSpecial) return Result(Status.invalidCovariance, F.nan());
        if (!cross.coefficient) continue;
        correlated = true;
        const d = determinant(i, j);
        if (!d.present || d.negative) return Result(Status.invalidCovariance, F.nan());
    }
    if (n > 2 && correlated)
    {
        const factor = factorRawMetric(covariance);
        if (factor.failedPivot)
            return Result(factor.unresolved ? Status.unresolved : Status.invalidCovariance, F.nan());
    }
    if (missing) return Result(Status.unresolved, F.nan());
    if (empty || !count) return Result(Status.exact, T(empty ? 0 : 1));

    F.Axis axis(size_t i)
    {
        const sd = scaledSqrt(F.S.from(matrix[i, i]), false);
        return F.Axis(F.Coordinate(lo[i], mu[i], sd), F.Coordinate(hi[i], mu[i], sd));
    }
    Result evaluated(T p)
    {
        if (p.isSpecial || p.sign || position(p, T(1)) > 0) return Result(Status.unresolved, F.nan());
        return Result(p.coefficient ? Status.evaluated : Status.unresolved, p);
    }

    // A covariance graph consists of isolated vertices and disjoint pairs
    // exactly when each vertex has at most one neighbour.
    size_t[rectangleMaxDimension] partner;
    partner[] = n;
    foreach (j; 1 .. count) foreach (i; 0 .. j)
    {
        const x = active[i], y = active[j];
        if (!entry(x, y).coefficient) continue;
        if (partner[x] != n || partner[y] != n)
        {
            import mir.stat.distribution.internal.normal_finite_box: finiteBoxAxes, prepareFiniteNormalBox;
            bool connected(size_t i, size_t j) { return !!entry(i, j).coefficient; }
            size_t[3] triple;
            size_t marginalAxis;
            if (finiteBoxAxes!connected(active[0 .. count], triple, marginalAxis))
            {
                auto rule = prepareFiniteNormalBox(lo, hi, mu, covariance, triple[], 0, 0, 24*24*24);
                if (rule.order)
                {
                    F.V mass = rule.workingMass();
                    if (marginalAxis != size_t.max)
                    {
                        auto ax = axis(marginalAxis);
                        auto marginal = F.Marginal.make();
                        mass = F.times(mass, marginal.mass(F.end(ax.lo), F.end(ax.hi), ax.width));
                    }
                    return evaluated(F.finish(mass));
                }
            }
            return Result(Status.unresolved, F.nan());
        }
        partner[x] = y;
        partner[y] = x;
    }

    auto marginal = F.Marginal.make();
    auto product = F.pos(F.number(1));
    foreach (x; active[0 .. count])
    {
        const y = partner[x];
        if (y < x) continue; // Already evaluated with its partner.
        auto ax = axis(x);
        F.V mass;
        if (y == n)
            mass = marginal.mass(F.end(ax.lo), F.end(ax.hi), ax.width);
        else
        {
            const cross = entry(x, y);
            const ac = F.S.from(matrix[x, x]).multiply(F.S.from(matrix[y, y]));
            const root = scaledSqrt(ac, false);
            const r = F.pos(F.S.from(cross).divide(root));
            const residual = scaledSqrt(determinant(x, y).value, false).divide(root);
            auto ay = axis(y);
            if (cross.sign) ay = ay.reflected;
            bool resolved;
            mass = F.nonsingularMass(marginal, ax, ay, r, residual, 8192, resolved);
            if (!resolved) return Result(Status.unresolved, F.nan());
        }
        if (mass.negative) return Result(Status.unresolved, F.nan());
        product = F.times(product, mass);
    }
    return evaluated(F.finish(product));
}


/// Opposite signs have positive probability even when the correlation rounds to one.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    alias U = UInt!64;
    enum n = 1UL << 31;
    T[4] entries = [T(n * n + 1), T(n * (n + 1) + 1), T(0), T((n + 1) * (n + 1) + 1)];
    const inf = T(false, long.max, U(0));
    T[2] lo = [T(0), T(true, long.max, U(0))], hi = [inf, T(0)], mean = [T(0), T(0)];
    auto metric = covarianceView(entries[].sliced(2, 2));
    auto result = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(result.status == FpMultivariateNormalRectangleStatus.evaluated);
    assert(result.probability == T(false, -128, U(0xa2f9836d08510e4dUL)));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fp: Fp;
    import mir.bignum.fixed: UInt;
    import mir.ndslice.slice: sliced;
    import std.math: abs;
    import std.meta: AliasSeq;

    // Variances 2 and cross-covariances -1/2 give precision (2I+J)/5,
    // where J is all ones. Expand exp(-(sum x)^2/10) and integrate
    // its monomials against the three exp(-x_i^2/5) factors on the box.
    foreach (T; AliasSeq!(double, Fp!64))
    {
        T[3] lo = [T(0), T(0), T(0)], hi = T(0.015625), mean = [T(0), T(0), T(0)];
        T[9] entries = T(-0.5);
        foreach (i; 0 .. 3) entries[4*i] = T(2);
        auto metric = covarianceView!(TrianglePolicy.lower)(entries[].sliced(3, 3));
        auto r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
        static if (is(T == double))
        {
            assert(r.status == MultivariateNormalRectangleStatus.toleranceMet && r.evaluations == 64);
            assert(abs(r.probability / 0x1.a010f1321fd32p-24 - 1) < 1e-14);
            hi[] = 1;
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
            assert(r.evaluations == 64 && abs(r.probability - 0.016699672218259419) <= r.estimatedError);
            MultivariateNormalRectangleOptions options;
            options.maxEvaluations = 1024;
            options.relativeTolerance = 1e-30;
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric, options);
            assert(r.status == MultivariateNormalRectangleStatus.budgetExhausted && r.evaluations == 1024);
        }
        else
        {
            alias U = UInt!64;
            assert(r.status == FpMultivariateNormalRectangleStatus.evaluated);
            assert(r.probability == T(false, -87, U(0xd00878990fe98c90UL)));
            hi[] = T(false, -2000, U(1));
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
            assert(r.probability == T(false, -6069, U(0xd00e527df94473f5UL)));
            // With these widths the leading volume times density is about
            // 0.102 or 0.813 of the smallest representable probability.
            foreach (offset; 0 .. 2)
            {
                hi[] = T(false, long.min / 3 + offset, U(1));
                r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
                assert(r.status == (offset ? FpMultivariateNormalRectangleStatus.evaluated :
                    FpMultivariateNormalRectangleStatus.unresolved));
                assert(r.probability == (offset ? T(false, long.min, U(1)) : T(0)));
            }
            // Adjacent endpoints above a nonzero mean leave a 2^-63 width.
            lo[] = mean[] = T(1);
            auto next = T(1);
            next.coefficient += 1;
            hi[] = next;
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
            assert(r.probability == T(false, -258, U(0xd00e527df94473f5UL)));
            // Almost all mass lies on a thin ridge between quadrature nodes.
            lo[] = mean[] = T(0);
            hi[] = T(1);
            entries[] = T(1);
            entries[4] = entries[8] = T(1 + 0x1p-40);
            mean[1] = T(0.03125);
            mean[2] = T(0.0625);
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
            assert(r.status == FpMultivariateNormalRectangleStatus.unresolved && r.probability.isNaN);
            entries[4] = entries[8] = T(2);
            mean[0] = T(100);
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
            assert(r.status == FpMultivariateNormalRectangleStatus.unresolved && r.probability.isNaN);
        }

        // With correlations 7/8, 9/16 and 1/8 the last pivot falls below
        // 1/16 in some orderings. Integrating the degree-11 Taylor series
        // of exp(-x' inv(Sigma) x / 2) on the represented box gives the
        // reference; the omitted term in the density factor is < 2e-29.
        const T[3] widths = [T(0.015625), T(0.0078125), T(0.0234375)];
        const T[9] correlation = [T(1), T(0.875), T(0.5625), T(0.875), T(1),
            T(0.125), T(0.5625), T(0.125), T(1)];
        lo[] = mean[] = T(0);
        foreach (p; [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
        {
            foreach (i, axis; p)
            {
                hi[i] = widths[axis];
                foreach (j, other; p) entries[3*i+j] = correlation[3*axis+other];
            }
            r = multivariateNormalRectangleProbability(lo, hi, mean, metric);
            static if (is(T == double))
            {
                assert(r.status == MultivariateNormalRectangleStatus.toleranceMet && r.evaluations == 64);
                assert(abs(r.probability - 0x1.31cab69850a68p-20) <= r.estimatedError);
            }
            else
            {
                assert(r.status == FpMultivariateNormalRectangleStatus.evaluated);
                assert(r.probability == T(false, -83, UInt!64(0x98e55b4c28533d2bUL)));
            }
        }

        // The active centered coordinates are (X,Y-X,Z-X) for independent
        // standard normals, each bounded from 0 to 1/16. The omitted axis
        // is correlated with X and still participates in validation.
        T[4] center = [T(3), T(0), T(-1), T(2)], lower = center;
        T[4] upper = [T(3.0625), T(0), T(-0.9375), T(2.0625)];
        static if (is(T == double)) const inf = double.infinity;
        else const inf = T(false, long.max, UInt!64(0));
        upper[1] = inf;
        static if (is(T == double)) lower[1] = -inf;
        else lower[1] = T(true, long.max, UInt!64(0));
        T[16] matrix = [T(1), T(0.125), T(-1), T(-1), T(0), T(1), T(0), T(0),
            T(0), T(0), T(2), T(1), T(0), T(0), T(0), T(2)];
        auto four = covarianceView(matrix[].sliced(4, 4));
        r = multivariateNormalRectangleProbability(lower, upper, center, four);
        static if (is(T == double))
            assert(r.evaluations == 64 && abs(r.probability - 0x1.02b867fe3731fp-16) <= r.estimatedError);
        else assert(r.probability == T(false, -79, UInt!64(0x815c33ff1b98fa68UL)));
        matrix[1] = T(2);
        r = multivariateNormalRectangleProbability(lower, upper, center, four);
        assert(r.status == typeof(r.status).invalidCovariance);
    }
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import std.math: abs;
    import std.meta: AliasSeq;

    // The finite triple uses the density-series reference above with width
    // 1/64. Integrate the standard normal Taylor series from 0 to 5/8
    // independently and multiply before rounding. Rounding the triple to
    // 64 bits first changes the final coefficient by one.
    foreach (T; AliasSeq!(double, Fp!64))
    {
        T[4] lo = [T(0), T(0), T(0), T(0)], mu = lo;
        T[4] hi = [T(0.015625), T(0.625), T(0.015625), T(0.015625)];
        T[16] entries = [T(2), T(0), T(0), T(0), T(0), T(1), T(0), T(0),
            T(-0.5), T(0), T(2), T(0), T(-0.5), T(0), T(-0.5), T(2)];
        auto metric = covarianceView!(TrianglePolicy.lower)(entries[].sliced(4, 4));
        auto r = multivariateNormalRectangleProbability(lo, hi, mu, metric);
        static if (is(T == double))
        {
            assert(r.status == MultivariateNormalRectangleStatus.toleranceMet && r.evaluations == 64);
            assert(abs(r.probability - 0x1.8576477cb364ap-26) <= r.estimatedError);

            // Splitting at the represented mean scales both the probability and
            // its error by exactly one half. Either half uses the triple's rule.
            MultivariateNormalRectangleOptions options;
            options.relativeTolerance = 1e-10;
            options.maxEvaluations = 1024;
            mu[1] = 3;
            lo[1] = -double.infinity;
            hi[1] = double.infinity;
            const triple = multivariateNormalRectangleProbability(lo, hi, mu, metric, options);
            assert(triple.status == MultivariateNormalRectangleStatus.toleranceMet && triple.evaluations == 64);
            foreach (upperHalf; [false, true])
            {
                lo[1] = upperHalf ? mu[1] : -double.infinity;
                hi[1] = upperHalf ? double.infinity : mu[1];
                r = multivariateNormalRectangleProbability(lo, hi, mu, metric, options);
                assert(r.status == triple.status && r.evaluations == triple.evaluations);
                assert(r.probability == triple.probability / 2 && r.estimatedError == triple.estimatedError / 2);
            }
            // This marginal rounds to one half but still needs the allowance
            // for evaluating the interval away from the represented mean.
            mu[1] = 0;
            lo[1] = 0x1p-100;
            options.relativeTolerance = 1e-8;
            r = multivariateNormalRectangleProbability(lo, hi, mu, metric, options);
            assert(r.evaluations == triple.evaluations && r.estimatedError > triple.estimatedError / 2);

            lo[1] = 0;
            // Only the product meets this absolute tolerance at order four.
            hi[] = 1;
            hi[1] = 0x1p-16;
            options.absoluteTolerance = 1e-12;
            options.relativeTolerance = 0;
            r = multivariateNormalRectangleProbability(lo, hi, mu, metric, options);
            assert(r.status == MultivariateNormalRectangleStatus.toleranceMet && r.evaluations == 64);
            assert(r.estimatedError > 0 && r.estimatedError <= options.absoluteTolerance);
        }
        else
        {
            alias U = UInt!64;
            assert(r.status == FpMultivariateNormalRectangleStatus.evaluated);
            assert(r.probability == T(false, -89, U(0xc2bb23be59b25045UL)));
            hi[1] = T(false, -2000, U(1));
            r = multivariateNormalRectangleProbability(lo, hi, mu, metric);
            assert(r.probability == T(false, -2088, U(0xa5fc841b54158d92UL)));
            hi[1] = T(false, long.max, U(0));
            r = multivariateNormalRectangleProbability(lo, hi, mu, metric);
            assert(r.probability == T(false, -88, U(0xd00878990fe98c90UL)));
            entries[4] = T(0.25);
            r = multivariateNormalRectangleProbability(lo, hi, mu, metric);
            assert(r.status == FpMultivariateNormalRectangleStatus.unresolved);
        }
        entries[5] = T(-1);
        r = multivariateNormalRectangleProbability(lo, hi, mu, metric);
        assert(r.status == typeof(r.status).invalidCovariance);
    }
}

version(mir_stat_test_slow_numerics)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!128;
    T[3] lo = [T(0), T(0), T(0)], hi = T(1), mean = [T(0), T(0), T(0)];
    T[9] entries = T(-0.5);
    foreach (i; 0 .. 3) entries[4*i] = T(2);
    auto q = multivariateNormalRectangleProbability(lo, hi, mean, covarianceView(entries[].sliced(3, 3)));
    assert(q.status == FpMultivariateNormalRectangleStatus.evaluated);
    assert(q.probability == T(false, -133, UInt!128.fromHexString("88cdc04100c5160f3f0f98fc6c14cfff")));

    T[4] lower = [T(0), T(0), T(0), T(0)], center = lower;
    T[4] upper = [T(0.015625), T(0.015625), T(0.015625), T(0.625)];
    T[16] matrix = [T(2), T(-0.5), T(-0.5), T(0), T(0), T(2), T(-0.5), T(0),
        T(0), T(0), T(2), T(0), T(0), T(0), T(0), T(1)];
    q = multivariateNormalRectangleProbability(lower, upper, center, covarianceView(matrix[].sliced(4, 4)));
    assert(q.status == FpMultivariateNormalRectangleStatus.evaluated);
    assert(q.probability == T(false, -153, UInt!128.fromHexString("c2bb23be59b250451ee5b8218a957236")));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.math.common: fabs;
    import mir.ndslice.slice: sliced;
    import std.meta: AliasSeq;

    // At the means the probability is 1/4 + asin(1/2)/(2*pi) = 1/3.
    foreach (T; AliasSeq!(double, Fp!64))
    {
        static if (is(T == double)) const lowerBound = -double.infinity;
        else const lowerBound = T(true, long.max, UInt!64(0));
        T[2] lower = lowerBound, mean = [T(10), T(20)];
        T[4] entries = [T(4), T(3), T(3), T(9)];
        auto result = multivariateNormalRectangleProbability(lower, mean, mean,
            covarianceView(entries[].sliced(2, 2)));
        static if (is(T == double))
        {
            assert(result.status == MultivariateNormalRectangleStatus.toleranceMet);
            assert(fabs(result.probability - 1.0 / 3) < 0.001);
        }
        else
        {
            assert(result.status == FpMultivariateNormalRectangleStatus.evaluated);
            assert(result.probability == T(false, -65, UInt!64(0xaaaaaaaaaaaaaaabUL)));
        }
    }
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    alias U = UInt!64;
    alias S = FpMultivariateNormalRectangleStatus;
    alias prob = multivariateNormalRectangleProbability;
    const nan = T(false, long.max, U(1));
    const inf = T(false, long.max, U(0)), ninf = T(true, long.max, U(0));
    T[3] lo = [T(0), T(0), ninf], hi = [T(0.5), T(0.25), inf], mu = [T(0), T(0), T(0)];
    T[9] a = [T(2), nan, nan, T(1), T(3), nan, T(1), T(0), T(2)];
    auto metric = covarianceView!(TrianglePolicy.lower)(a[].sliced(3, 3));
    // Integrate exp(-(3x^2-2xy+2y^2)/10)/(2*pi*sqrt(5)) over the original bounds.
    const r = prob(lo, hi, mu, metric);
    assert(r.status == S.evaluated && r.probability == T(false, -70, U(0x8e7df920e6b8051eUL)));
    a[3].sign = true;
    lo[1] = T(-0.25); hi[1] = T(0);
    assert(prob(lo, hi, mu, metric).probability == r.probability);
    hi[2] = T(0);
    assert(prob(lo, hi, mu, metric).status == S.unresolved);
    a[3] = a[6] = T(0);
    lo[1] = lo[0] = T(0); hi[0] = hi[1] = inf;
    assert(prob(lo, hi, mu, metric).probability == T(0.125));
    lo[] = ninf; hi[] = inf;
    assert(prob(lo, hi, mu, metric).status == S.exact);
    hi[0] = ninf;
    assert(prob(lo, hi, mu, metric).probability == T(0));
    a[8] = T(-1);
    assert(prob(lo, hi, mu, metric).status == S.invalidCovariance);
    a[8] = T(2);
    a[3] = T(3);
    assert(prob(lo, hi, mu, metric).status == S.invalidCovariance);
    a[3] = T(0);
    hi[1] = nan;
    assert(prob(lo, hi, mu, metric).status == S.unresolved);
    // Every coordinate pair is positive definite but the full matrix
    // has a negative eigenvalue. Even unbounded rectangles validate it.
    a = [T(4), nan, nan, T(-3), T(4), nan, T(-3), T(-3), T(4)];
    lo[] = ninf; hi[] = inf;
    assert(prob(lo, hi, mu, metric).status == S.invalidCovariance);
    a[3] = a[6] = a[7] = T(0);
    // Both centered endpoints round to the same coordinate. Keep the width.
    lo[0] = T(0); hi[0] = T(1); hi[1] = inf;
    a[0] = T(false, 4000, U(1)); mu[0] = T(false, 2000, U(1));
    assert(prob(lo, hi, mu, metric).probability == T(false, -2066, U(0xf7c72c7198b9bb86UL)));
    // Both standardized intervals now collapse on the working grid. Their
    // original widths still determine the area at correlation one half.
    lo[1] = T(0); hi[1] = T(1); mu[1] = mu[0];
    a[4] = a[0]; a[3] = T(false, 3999, U(1));
    assert(prob(lo, hi, mu, metric).probability == T(false, -4067, U(0xc13c9dc747e7579fUL)));
    lo[0] = T(1UL << 45); hi[0] = inf; mu[0] = T(0);
    a[0] = T(1);
    auto remote = prob(lo[0 .. 1], hi[0 .. 1], mu[0 .. 1], covarianceView(a[0 .. 1].sliced(1, 1)));
    assert(remote.status == S.unresolved && remote.probability == T(0));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    alias S = FpMultivariateNormalRectangleStatus;
    T[8] lo, hi, mean;
    lo[] = T(true, long.max, UInt!64(0));
    hi[] = T(false, long.max, UInt!64(0));
    mean[] = T(0);
    T[64] a;
    a[] = T(0);
    // Unit determinant, but the final pivot is about 2^-448.
    enum ulong off = (1UL << 32) - 1;
    foreach (i; 0 .. 7)
    {
        a[8 * i + i] = T(off * off + 1);
        a[8 * i + i + 1] = T(off);
    }
    a[$ - 1] = T(1);
    auto metric = covarianceView(a[].sliced(8, 8));
    auto q = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(q.status == S.unresolved && q.probability.isNaN);
    auto empty = a[0 .. 0];
    auto zero = covarianceView(empty.sliced(0, 0));
    q = multivariateNormalRectangleProbability(empty, empty, empty, zero);
    assert(q.status == S.exact && q.probability == T(1));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    alias U = UInt!64;
    alias S = FpMultivariateNormalRectangleStatus;
    T[4] lo, hi, mean;
    lo[] = T(true, long.max, U(0));
    hi[] = mean[] = T(0);
    T[16] entries;
    entries[] = T(0);
    auto matrix = entries[].sliced(4, 4);
    foreach (i; 0 .. 4) matrix[i, i] = T(2);
    matrix[0, 2] = matrix[1, 3] = T(1);
    auto metric = covarianceView(matrix);

    // Each interleaved pair has correlation 1/2 and orthant mass 1/3.
    // Squaring the rounded Fp!64 third would give the next higher value.
    auto q = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(q.status == S.evaluated && q.probability == T(false, -67, U(0xe38e38e38e38e38eUL)));
    hi[3] = T(false, long.max, U(0));
    q = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(q.status == S.evaluated && q.probability == T(false, -66, U(0xaaaaaaaaaaaaaaabUL)));

    // The independent N(0,2) interval contributes its width times
    // 1/(2*sqrt(pi)) at the exponent floor. The pair contributes 1/3.
    lo[1] = T(0);
    hi[1] = T(false, long.min, U(6));
    q = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(q.status == S.evaluated && q.probability == T(false, long.min, U(1)));
    hi[1].coefficient = U(5);
    q = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(q.status == S.unresolved && q.probability == T(0));

    // Even the smallest represented covariance connects the first three axes.
    matrix[1, 2] = T(false, long.min, U(1));
    q = multivariateNormalRectangleProbability(lo, hi, mean, metric);
    assert(q.status == S.unresolved && q.probability.isNaN);
}

version(mir_stat_test_slow_numerics)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!128;
    alias U = UInt!128;
    auto variance = T(1);
    variance.coefficient += 1;
    T[4] a = [variance, T(1), T(1), variance];
    T[2] lo = [T(1), T(0)], hi = [T(2), T(1)], mean = [T(0), T(0)];
    // Integrate the correlation derivative of P(X > 1, Y < 1) from
    // rho to one. The excluded finite-box tails are below the final ulp.
    auto q = multivariateNormalRectangleProbability(lo, hi, mean, covarianceView(a[].sliced(2, 2)));
    assert(q.probability == T(false, -194, U.fromHexString("c5b2c10c6a8a0c7b6708bb1250ad4ed7")));
}

version(mir_stat_test_fp_multivariate_normal)
static if (size_t.sizeof == 4)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!32;
    T[2] lo = [T(0), T(0)], hi = [T(false, long.max, UInt!32(0)), T(false, long.max, UInt!32(0))];
    T[2] mean = [T(0), T(0)];
    T[4] a = [T(1), T(0), T(0), T(1)];
    auto q = multivariateNormalRectangleProbability(lo, hi, mean, covarianceView(a[].sliced(2, 2)));
    assert(q.probability == T(false, -33, UInt!32(0x80000000)));
    T[3] lower = [T(0), T(0), T(0)], upper = T(false, -6, UInt!32(1)), center = [T(0), T(0), T(0)];
    T[9] entries = T(true, -1, UInt!32(1));
    foreach (i; 0 .. 3) entries[4 * i] = T(2);
    q = multivariateNormalRectangleProbability(lower, upper, center, covarianceView(entries[].sliced(3, 3)));
    assert(q.probability == T(false, -55, UInt!32(0xd0087899)));
}

/// Whether the caller supplied a Cholesky factor.
private enum prepared(CovarianceRepresentation form) =
    form == CovarianceRepresentation.covarianceCholesky ||
    form == CovarianceRepresentation.inverseCovarianceCholesky;

/++
A multivariate normal distribution with its own mean and Cholesky factor.
Use $(LREF multivariateNormal) for GC storage or $(LREF rcMultivariateNormal)
for reference-counted storage, or $(LREF makeMultivariateNormal) for a custom allocator.
Copies share the captured parameters. GC and RC models retain their storage.
For a custom model, release the storage exactly once after the last use of
every copy. Workspace methods accept disjoint caller-owned buffers. Allocating
methods on a custom model take an explicit allocator for the evaluation. The default value is the zero-dimensional
distribution.

Params:
    T = Floating-point coordinate type.
    policy = Storage policy selected by the factory, GC by default.
+/
struct MultivariateNormal(T, Allocation policy = Allocation.gc)
    if (is(T == float) || is(T == double) || is(T == real))
{
    // One backing allocation: the first k values are the mean and the rest
    // store a k-by-k lower factor. Only its selected triangle is read.
    private AllocatedSlice!(policy, T, 1) parameters;
    private size_t k;
    private bool precision;
    private LogDensityTerms!T terms;

    private auto distances(alias evaluateDistance, X, W...)(scope auto ref X x, scope auto ref W buffers) const
    {
        import mir.ndslice.slice: sliced;
        auto data = parameters.lightScope.field;
        auto center = data[0 .. k];
        auto storage = data[k .. $].sliced(k, k);
        if (precision)
            return evaluateDistance!(CovarianceRepresentation.inverseCovarianceCholesky, TrianglePolicy.lower)(
                x, center, storage, buffers);
        return evaluateDistance!(CovarianceRepresentation.covarianceCholesky, TrianglePolicy.lower)(
            x, center, storage, buffers);
    }

    /++
    Evaluate the log density with caller-owned scratch.
    Params:
        x = One finite observation with the same length and element type as the mean.
        work = Writable vector of the same shape and type as x, disjoint from the inputs.
    Returns:
        Natural log density at x, or zero in zero dimensions.
    +/
    T lpdfWithWorkspace(X, W)(scope auto ref X x, scope auto ref W work) const
        if (vector!X && vector!W && is(Element!X == T) && is(Element!W == T))
    {
        return terms.fromDistance(distances!mahalanobisWithWorkspace(x, work));
    }

    /++
    Evaluate the density with caller-owned scratch.
    Params:
        x = One finite observation with the same length and element type as the mean.
        work = Writable vector of the same shape and type as x, disjoint from the inputs.
    Returns:
        Density at x, or one in zero dimensions. Exponentiation can underflow or overflow.
    +/
    T pdfWithWorkspace(X, W)(scope auto ref X x, scope auto ref W work) const
        if (vector!X && vector!W && is(Element!X == T) && is(Element!W == T))
    {
        import mir.math.common: exp;
        return exp(lpdfWithWorkspace(x, work));
    }

    /++
    Write one log density per observation column using caller-owned storage.
    Params:
        columns = Matrix of finite observations with k rows and the model's element type.
        result = Writable vector of one log density per column, in column order.
        work = Writable matrix of the same shape as columns. All buffers must have
            the model's element type and be disjoint from each other and the inputs.
    +/
    void lpdfBatchWithWorkspace(X, R, W)(scope auto ref X columns, scope auto ref R result,
        scope auto ref W work) const
        if (matrix!X && vector!R && matrix!W && is(Element!X == T) && is(Element!R == T) && is(Element!W == T))
    {
        distances!mahalanobisBatchWithWorkspace(columns, result, work);
        foreach (j; 0 .. result.length)
            result[j] = terms.fromDistance(result[j]);
    }

    /++
    Write one density per observation column using caller-owned storage.
    Params:
        columns = Matrix of finite observations with k rows and the model's element type.
        result = Writable vector of one density per column, in column order.
        work = Writable matrix of the same shape as columns. All buffers must have
            the model's element type and be disjoint from each other and the inputs.
    +/
    void pdfBatchWithWorkspace(X, R, W)(scope auto ref X columns, scope auto ref R result,
        scope auto ref W work) const
        if (matrix!X && vector!R && matrix!W && is(Element!X == T) && is(Element!R == T) && is(Element!W == T))
    {
        lpdfBatchWithWorkspace(columns, result, work);
        exponentiateLogDensities(result);
    }

    /++
    Evaluate the natural log density using the stored normalization.
    Params:
        x = One vector of finite coordinates matching the mean's length and element type.
    Returns:
        Log density at x, or zero in zero dimensions.
    +/
    T lpdf(X)(scope auto ref X x) const
        if (policy != Allocation.custom && vector!X && is(Element!X == T))
    {
        int allocator;
        return allocatedLogDensity!false(allocator, x);
    }

    /++
    Evaluate the density using the stored normalization.
    Params:
        x = One vector of finite coordinates matching the mean's length and element type.
    Returns:
        Density at x, or one in zero dimensions. Exponentiation can underflow or overflow.
    +/
    T pdf(X)(scope auto ref X x) const
        if (policy != Allocation.custom && vector!X && is(Element!X == T))
    {
        import mir.math.common: exp;
        return exp(lpdf(x));
    }

    /++
    Evaluate log densities for a batch using the stored normalization.
    Params:
        columns = Matrix with one observation per column and one row per coordinate,
            with the same floating-point element type as the mean.
    Returns:
        A vector of log densities in column order using the model's allocation policy.
    +/
    auto lpdfBatch(X)(scope auto ref X columns) const
        if (policy != Allocation.custom && matrix!X && is(Element!X == T))
    {
        int allocator;
        return allocatedLogDensity!true(allocator, columns);
    }

    /++
    Evaluate densities for a batch using the stored normalization.
    Params:
        columns = Matrix of finite observations in columns, with one row per coordinate
            and the same floating-point element type as the mean.
    Returns:
        A vector of densities in column order using the model's allocation policy. Exponentiation can underflow or overflow.
    +/
    auto pdfBatch(X)(scope auto ref X columns) const
        if (policy != Allocation.custom && matrix!X && is(Element!X == T))
    {
        auto values = lpdfBatch(columns);
        exponentiateLogDensities(values);
        return values;
    }

    /// Each result corresponds to one observation column.
    version(mir_stat_test_multivariate_normal)
    @safe pure nothrow unittest
    {
        import mir.ndslice.slice: sliced;
        double[1] mean = [1], factor = [2];
        double[2] data = [1, 3];
        auto model = multivariateNormal(mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
        auto batch = model.pdfBatch(data[].sliced(1, 2));
        assert(batch[0] == model.pdf(data[0 .. 1]));
        assert(batch[1] == model.pdf(data[1 .. 2]));
    }

    private auto allocatedLogDensity(bool batch, A, X)(ref A allocator, scope auto ref X x) const
    {
        import std.experimental.allocator: dispose;
        static if (batch)
        {
            // Keep the result below scratch so a region can release scratch on return.
            auto result = allocate!(policy, T)(allocator, [x.asView.length!1]);
            scope(failure) static if (policy == Allocation.custom) allocator.dispose(result.field);
            auto work = allocate!(policy, T)(allocator, x.asView.shape);
            scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
            lpdfBatchWithWorkspace(x, result, work);
            return result;
        }
        else
        {
            auto work = allocate!(policy, T)(allocator, [k]);
            scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
            return lpdfWithWorkspace(x, work);
        }
    }

    static if (policy == Allocation.custom)
    {
        /++
        Release the model's parameter storage and reset this handle. All other
        copies become invalid. Call once after the last use of every copy.
        Params:
            allocator = The allocator that supplied the parameter storage.
        +/
        void dispose(A)(auto ref A allocator) @system
        {
            import std.experimental.allocator : release = dispose;
            if (parameters.length) release(allocator, parameters.field);
            this = typeof(this).init;
        }

        /++
        Evaluate log density using the supplied allocator.
        Params:
            allocator = Allocator for scratch.
            x = Vector of k finite coordinates. Its element type must match the model's.
        Returns:
            The log density at x.
        +/
        T lpdf(A, X)(auto ref A allocator, scope auto ref X x) const
            if (vector!X && is(Element!X == T))
        {
            return allocatedLogDensity!false(allocator, x);
        }

        /++
        Evaluate density using the supplied allocator.
        Params:
            allocator = Allocator for scratch.
            x = Vector of k finite coordinates. Its element type must match the model's.
        Returns:
            The density at x.
        +/
        T pdf(A, X)(auto ref A allocator, scope auto ref X x) const
            if (vector!X && is(Element!X == T))
        {
            import mir.math.common: exp;
            return exp(lpdf(allocator, x));
        }

        /++
        Evaluate log densities using the supplied allocator.
        Params:
            allocator = Allocator for scratch and result storage.
            columns = Matrix of finite observation columns with k rows. Its element type must match the model's.
        Returns:
            A vector of log densities in column order. Release its field with the evaluation allocator.
        +/
        auto lpdfBatch(A, X)(auto ref A allocator, scope auto ref X columns) const
            if (matrix!X && is(Element!X == T))
        {
            return allocatedLogDensity!true(allocator, columns);
        }

        /++
        Evaluate densities using the supplied allocator.
        Params:
            allocator = Allocator for scratch and result storage.
            columns = Matrix of finite observation columns with k rows. Its element type must match the model's.
        Returns:
            A vector of densities in column order. Release its field with the evaluation allocator.
        +/
        auto pdfBatch(A, X)(auto ref A allocator, scope auto ref X columns) const
            if (matrix!X && is(Element!X == T))
        {
            auto result = lpdfBatch(allocator, columns);
            exponentiateLogDensities(result);
            return result;
        }
    }

}

/// Result of constructing a multivariate normal distribution.
struct MultivariateNormalResult(T, Allocation policy = Allocation.gc)
{
    import std.typecons: Nullable;
    /// Zero on success, or the one-based index of the first failed Cholesky pivot.
    size_t failedPivot;
    /// The distribution on success, including in zero dimensions. Null on factorization failure.
    Nullable!(MultivariateNormal!(T, policy)) distribution;
}

private enum modelInputs(C, M) = vector!C && isCovarianceMetric!M &&
    is(Element!C == Element!(typeof(M.storage)));

/++
Capture the parameters of a multivariate normal distribution in GC-managed storage.
Construction copies the selected matrix triangle. An unfactored input is
decomposed on the copy, and a supplied Cholesky factor is copied directly.

Params:
    mean = Vector of k finite means.
    metric = Labeled k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as mean. The matrix must be positive definite.
        A supplied factor must have finite selected entries and a positive diagonal.
Returns:
    An owning $(LREF MultivariateNormal) that reuses its factor and log determinant across evaluations.
Throws:
    Exception if Cholesky factorization fails for an unfactored input.
+/
auto multivariateNormal(C, M)(scope auto ref C mean, scope auto ref M metric)
    if (modelInputs!(C, M))
{
    return checkedModel!M(tryMultivariateNormal(mean, metric));
}

/// Evaluate two observations against the same captured parameters.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    double[2] mean = [1, 2], x = [2, 3];
    double[4] covariance = [4, 1, 1, 2];
    auto metric = covarianceView(covariance[].sliced(2, 2));
    auto model = multivariateNormal(mean[], metric);
    assert(model.lpdf(x[]) == multivariateNormalLPDF(x[], mean[], metric));
    x = [3, 5];
    auto expected = multivariateNormalPDF(x[], mean[], metric);
    mean[] = 0;
    covariance[] = 0;
    assert(model.pdf(x[]) == expected);
}

/++
Construct a distribution and report a failed Cholesky pivot. Ordinary numeric
arrays and slices support nothrow construction. A supplied factor is trusted.

Params:
    mean = Vector of k finite means.
    metric = Labeled k-by-k covariance, precision, or a prepared factor of either,
        with the same element type as mean. A prepared factor must have finite
        selected entries and a positive diagonal.
Returns:
    A $(LREF MultivariateNormalResult) with an owning distribution on success,
    or the one-based pivot index and a null distribution on factorization failure.
+/
auto tryMultivariateNormal(C, M)(scope auto ref C mean, scope auto ref M metric)
    if (modelInputs!(C, M))
{
    int allocator;
    return buildModel!(Allocation.gc)(allocator, mean, metric);
}

/// A singular covariance fails at its second pivot.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    double[2] mean = [0, 0];
    double[4] entries = [1, 1, 1, 1];
    auto outcome = tryMultivariateNormal(mean[], covarianceView(entries[].sliced(2, 2)));
    assert(outcome.failedPivot == 2 && outcome.distribution.isNull);
}

/++
Capture a multivariate normal distribution in reference-counted storage.
Params:
    mean = Vector of k finite means.
    metric = Labeled k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as mean. Prepared factors require finite
        selected entries and a positive diagonal.
Returns:
    A distribution whose copies retain their parameters. Allocated batch results
    retain their own storage independently of the model.
Throws:
    Exception if Cholesky factorization fails for an unfactored input.
+/
auto rcMultivariateNormal(C, M)(scope auto ref C mean, scope auto ref M metric)
    if (modelInputs!(C, M))
{
    return checkedModel!M(tryRcMultivariateNormal(mean, metric));
}

/// A prepared covariance factor can be captured without the GC.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[1] mean = [2], factor = [3], point = [1];
    auto metric = covarianceCholeskyView(factor[].sliced(1, 1));
    auto model = rcMultivariateNormal(mean[], metric);
    assert(model.lpdf(point[]) == rcMultivariateNormalLPDF(point[], mean[], metric));
}

/++
Capture a distribution in reference-counted storage and report a failed pivot.
Params:
    mean = Vector of k finite means.
    metric = Labeled k-by-k covariance, precision, or Cholesky factor of either,
        matching the mean's element type. Prepared factors require finite
        selected entries and a positive diagonal.
Returns:
    The reference-counted model and pivot zero on success. Factorization
    failure gives a null model and the one-based failed pivot.
+/
auto tryRcMultivariateNormal(C, M)(scope auto ref C mean, scope auto ref M metric)
    if (modelInputs!(C, M))
{
    int allocator;
    return buildModel!(Allocation.rc)(allocator, mean, metric);
}

/// A batch result retains its storage after the model leaves scope.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    auto makeModel()
    {
        double[1] mean = [2], precision = [4];
        auto result = tryRcMultivariateNormal(mean[], precisionView(precision[].sliced(1, 1)));
        assert(result.failedPivot == 0);
        return result.distribution.get;
    }
    auto evaluateCopy()
    {
        auto model = makeModel();
        auto copy = model;
        model = typeof(model).init;
        double[2] data = [1, 2];
        auto batch = copy.pdfBatch(data[].sliced(1, 2));
        assert(batch[0] == copy.pdf(data[0 .. 1]));
        return batch;
    }
    auto values = evaluateCopy();
    assert(values[0] < values[1]);
    double[1] x = [1], negative = [-1];
    auto failure = tryRcMultivariateNormal(x[], covarianceView(negative[].sliced(1, 1)));
    assert(failure.failedPivot == 1 && failure.distribution.isNull);
    auto success = tryRcMultivariateNormal(x[], precisionView(x[].sliced(1, 1)));
    auto retained = success;
    // DMD 2.098 infers @system for generated assignment of Nullable
    // with a pointer-bearing payload. Still release the original model.
    static if (__VERSION__ <= 2098)
    {
        import core.lifetime: move;
        move(failure, success);
    }
    else
        success = failure;
    assert(success.failedPivot == 1 && success.distribution.isNull);
    assert(retained.failedPivot == 0 && retained.distribution.get.pdf(x[]) > 0);
}

/++
Capture a distribution in storage supplied by an allocator.
Params:
    allocator = Allocator for the captured parameters. Use it to dispose of the model.
    mean = Vector of k finite means.
    metric = Labeled k-by-k covariance, precision, or Cholesky factor of either,
        matching the element type of mean. Prepared factors require finite selected
        entries and a positive diagonal.
Returns:
    A custom-allocated distribution. Release it with $(D model.dispose(allocator))
    once after the last use of all copies.
Throws:
    Exception if Cholesky factorization fails for an unfactored input.
+/
auto makeMultivariateNormal(A, C, M)(auto ref A allocator, scope auto ref C mean, scope auto ref M metric)
    if (modelInputs!(C, M))
{
    return checkedModel!M(tryMakeMultivariateNormal(allocator, mean, metric));
}

/// Reuse a custom model with stack scratch to score a single observation.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    double[1] mean = [1], factor = [2], x = [3], work;
    auto model = makeMultivariateNormal(Mallocator.instance, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    scope(exit) model.dispose(Mallocator.instance);
    assert(model.lpdfWithWorkspace(x[], work[]) == model.lpdf(Mallocator.instance, x[]));
}

/++
Capture a distribution using an allocator and report factorization failure.
Params:
    allocator = Allocator for the captured parameters.
    mean = Vector of k finite means.
    metric = Labeled k-by-k covariance, precision, or Cholesky factor of either,
        matching the element type of mean. Prepared factors require finite selected
        entries and a positive diagonal.
Returns:
    On success, the custom model and pivot zero. Dispose of its storage once after
    the last use of all copies. On failure, the one-based pivot and a null model;
    the parameter storage has been released.
+/
auto tryMakeMultivariateNormal(A, C, M)(auto ref A allocator, scope auto ref C mean, scope auto ref M metric)
    if (modelInputs!(C, M))
{
    return buildModel!(Allocation.custom)(allocator, mean, metric);
}

version(mir_stat_test_multivariate_normal)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.exception: assertThrown;
    struct Counter
    {
        size_t live;
        void[] allocate(size_t n)
        {
            auto block = Mallocator.instance.allocate(n);
            if (block.length)
                ++live;
            return block;
        }
        bool deallocate(void[] block)
        {
            if (block.length)
                --live;
            return Mallocator.instance.deallocate(block);
        }
    }
    Counter owner, evaluation;
    double[2] mean = [1, 2], point = [2, 1], scratch;
    double[4] entries = [4, 1, 0, 2];
    auto matrix = entries[].sliced(2, 2);
    auto model = makeMultivariateNormal(owner, mean[], precisionView(matrix));
    assert(owner.live == 1);
    auto batch = model.pdfBatch(evaluation, point[].sliced(2, 1));
    scope(exit) evaluation.dispose(batch.field);
    assert(batch[0] == model.pdf(evaluation, point[]));
    assert(evaluation.live == 1);
    auto error = new Exception("input iterator failed");
    double fail(double x) { throw error; }
    assertThrown!Exception(model.lpdfBatch(evaluation, point[].sliced(2, 1).map!fail));
    assert(evaluation.live == 1);
    model.dispose(owner);
    assert(owner.live == 0 && batch[0] > 0);
    entries[] = [1, 1, 0, 1];
    auto failed = tryMakeMultivariateNormal(owner, mean[], covarianceView(matrix));
    assert(failed.failedPivot == 2 && failed.distribution.isNull && owner.live == 0);
    assertThrown!Exception(makeMultivariateNormal(owner, mean[], covarianceView(matrix)));
    assert(owner.live == 0);
    assertThrown!Exception(makeMultivariateNormal(owner, mean[].sliced.map!fail, covarianceCholeskyView(matrix)));
    assert(owner.live == 0);
    auto empty = tryMakeMultivariateNormal(owner, mean[0 .. 0], covarianceView(entries[0 .. 0].sliced(0, 0)));
    assert(empty.failedPivot == 0 && !empty.distribution.isNull);
    empty.distribution.get.dispose(owner);
    assert(owner.live == 0);
}

// Older Phobos accepts caller-owned storage directly in Region.
version(mir_stat_test_multivariate_normal)
{
    private static import regions = std.experimental.allocator.building_blocks.region;
    static if (__traits(hasMember, regions, "BorrowedRegion"))
        private alias TestRegion = regions.BorrowedRegion!(double.alignof);
    else
    {
        private import std.experimental.allocator.building_blocks.null_allocator: NullAllocator;
        private alias TestRegion = regions.Region!(NullAllocator, double.alignof);
    }
}

// Scratch must be released while the caller still owns the batch result.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator: dispose;

    double[1] mean = [0], factor = [1], scalarWork;
    double[2] observations = [0, 1], parameters;
    double[4] batchStorage;
    auto owner = TestRegion(cast(ubyte[]) parameters[]);
    auto region = TestRegion(cast(ubyte[]) batchStorage[]);
    auto model = makeMultivariateNormal(owner, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    scope(exit) model.dispose(owner);
    auto columns = observations[].sliced(1, 2);
    foreach (attempt; 0 .. 2)
    {
        auto logs = model.lpdfBatch(region, columns);
        assert(region.available == batchStorage.sizeof - observations.sizeof);
        assert(logs[1] == model.lpdfWithWorkspace(observations[1 .. 2], scalarWork[]));
        region.dispose(logs.field);
        assert(region.available == batchStorage.sizeof);

        auto densities = model.pdfBatch(region, columns);
        assert(region.available == batchStorage.sizeof - observations.sizeof);
        assert(densities[1] == model.pdfWithWorkspace(observations[1 .. 2], scalarWork[]));
        region.dispose(densities.field);
        assert(region.available == batchStorage.sizeof);
    }
}

version(mir_stat_test_multivariate_normal)
@system unittest
{
    import core.exception: OutOfMemoryError;
    import mir.ndslice.topology: repeat;
    import std.exception: assertThrown;

    // Lazy inputs describe the shape without allocating any elements.
    enum n = size_t(1) << (size_t.sizeof * 4);
    auto mean = repeat(0.0, n);
    auto factor = covarianceCholeskyView(repeat(1.0, n, n));
    assertThrown!OutOfMemoryError(tryMultivariateNormal(mean, factor));
}

private auto checkedModel(M, R)(R outcome)
{
    static if (!prepared!(M.form))
    {
        import mir.exception: enforce;
        enforce!"Cholesky factorization failed"(outcome.failedPivot == 0);
    }
    return outcome.distribution.get;
}

private auto buildModel(Allocation policy, A, C, M)(ref A allocator, scope auto ref C mean, scope auto ref M metric)
{
    import core.exception: onOutOfMemoryError;
    import core.lifetime: move;
    import mir.ndslice.slice: sliced;
    import mir.stat.internal.linearAlgebra.cholesky: tryCholeskyDecomposeInPlace;
    import std.typecons: Nullable;
    alias T = Element!C;
    alias Model = MultivariateNormal!(T, policy);
    alias Result = MultivariateNormalResult!(T, policy);
    auto input = metric.storage.asView;
    const n = mean.length;
    assert(input.length!0 == n && input.length!1 == n);
    if (n && n > (size_t.max - n) / n)
        onOutOfMemoryError();
    Model model;
    if (!n) return Result(0, Nullable!Model(move(model)));
    model.k = n;
    model.parameters = allocate!(policy, T)(allocator, [n + n * n]);
    scope(failure) static if (policy == Allocation.custom) model.dispose(allocator);
    auto data = model.parameters.lightScope.field;
    auto storage = data[n .. $].sliced(n, n);
    foreach (i; 0 .. n)
        foreach (j; 0 .. i + 1)
            static if (M.triangle == TrianglePolicy.lower)
                storage[i, j] = input[i, j];
            else
                storage[i, j] = input[j, i];
    static if (!prepared!(M.form))
    {
        auto pivot = tryCholeskyDecomposeInPlace!(TrianglePolicy.lower)(storage);
        if (pivot)
        {
            static if (policy == Allocation.custom) model.dispose(allocator);
            return Result(pivot);
        }
    }

    foreach (i; 0 .. n)
        data[i] = mean[i];
    static if (M.form == CovarianceRepresentation.inverseCovariance ||
               M.form == CovarianceRepresentation.inverseCovarianceCholesky)
    {
        model.precision = true;
        model.terms = logDensityTerms(precisionCholeskyView!(TrianglePolicy.lower)(storage));
    }
    else
        model.terms = logDensityTerms(covarianceCholeskyView!(TrianglePolicy.lower)(storage));
    return Result(0, Nullable!Model(move(model)));
}




version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.math.common: fabs;
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;
    import std.meta: AliasSeq;

    foreach (T; AliasSeq!(float, double, real))
    foreach (triangle; AliasSeq!(TrianglePolicy.lower, TrianglePolicy.upper))
    foreach (label; AliasSeq!(covarianceView, precisionView,
        covarianceCholeskyView, precisionCholeskyView))
    {
        T[2] mean = [1, -2];
        T[4] entries = triangle == TrianglePolicy.upper
            ? [T(4), T(1), T.nan, T(2)] : [T(4), T.nan, T(1), T(2)];
        auto metric = label!triangle(entries[].sliced(2, 2));
        T[4] data = [3, 4, -1, 2];
        auto columns = data[].sliced(2, 2);
        auto expected = multivariateNormalLPDFBatch(columns, mean[], metric);
        auto densities = multivariateNormalPDFBatch(columns, mean[], metric);
        const model = tryMultivariateNormal(mean[], metric).distribution.get;
        entries[] = T.nan;
        mean[] = T.nan;
        auto logs = model.lpdfBatch(columns);
        auto probs = model.pdfBatch(columns);
        foreach (j; 0 .. columns.length!1)
        {
            auto point = columns[0 .. 2, j];
            assert(fabs(logs[j] - expected[j]) <= 64 * T.epsilon * fabs(expected[j]));
            assert(fabs(model.lpdf(point) - logs[j]) <= 64 * T.epsilon * fabs(logs[j]));
            assert(fabs(probs[j] - densities[j]) <= 128 * T.epsilon * densities[j]);
        }
    }

    double[1] mu = [1], factor = [2], tmp;
    double[2] points = [1, 3], output, scratch;
    const d = multivariateNormal(mu[], covarianceCholeskyView(factor[].sliced(1, 1)));
    void check() @safe pure nothrow @nogc
    {
        auto columns = points[].sliced(1, 2);
        d.pdfBatchWithWorkspace(columns, output[], scratch[].sliced(1, 2));
        assert(output[1] == d.pdfWithWorkspace(points[1 .. 2], tmp[]));
        d.lpdfBatchWithWorkspace(columns, output[], scratch[].sliced(1, 2));
        assert(output[0] == d.lpdfWithWorkspace(points[0 .. 1], tmp[]));
    }
    check();

    double[] empty;
    MultivariateNormal!double zero;
    assert(zero.lpdf(empty) == 0 && zero.pdf(empty) == 1);
    auto emptyModel = multivariateNormal(empty, covarianceView(empty.sliced(0, 0)));
    assert(emptyModel.pdfBatch(empty.sliced(0, 2)) == [1.0, 1.0]);
    double[2] origin = [0, 0];
    double[4] singular = [1, 1, 1, 1];
    assertThrown!Exception(multivariateNormal(origin[], covarianceView(singular[].sliced(2, 2))));
}

/++
Evaluate the multivariate normal log density using GC-managed scratch.
For covariance S and Mahalanobis distance d, the result is
$(D -0.5 * (d * d + k * log(2 * PI) + log(det(S)))).
A precision matrix contributes its log determinant with the opposite sign.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Covariance, precision, or Cholesky factor view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must be finite. Raw matrices must be positive definite,
        and supplied factors must have positive diagonal entries.

Returns:
    The natural logarithm of the density at x, in the element type of x.
    A zero-dimensional observation has log density zero.

Throws:
    Exception if Cholesky factorization of a raw covariance or precision matrix fails.
+/
Element!X multivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && compatible!(X, C, typeof(metric.storage)))
{
    int allocator;
    return evaluate!(Allocation.gc)(allocator, x.asView, mean.asView, metric);
}

/// Equivalent covariance and precision inputs give the same normalized density.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.constant: LOGSQRT2PI;
    import std.math: fabs, log, sqrt;
    double[2] x = [1, 2], mean = [0, 0];
    double[4] cov = [4, 2, double.nan, 5], cf = [2, 1, double.nan, 2];
    double[4] prec = [0.3125, -0.125, double.nan, 0.25];
    double[4] pf = [sqrt(5.0) / 4, -0.5 / sqrt(5.0), double.nan, 1 / sqrt(5.0)];
    const expected = -2 * double(LOGSQRT2PI) - log(4.0) - 0.8125 / 2;
    assert(fabs(multivariateNormalLPDF(x[], mean[], covarianceView(cov[].sliced(2, 2))) - expected) < 1e-14);
    assert(fabs(rcMultivariateNormalLPDF(x[], mean[], covarianceCholeskyView(cf[].sliced(2, 2))) - expected) < 1e-14);
    assert(fabs(rcMultivariateNormalLPDF(x[], mean[], precisionView(prec[].sliced(2, 2))) - expected) < 1e-14);
    assert(fabs(multivariateNormalLPDF(x[], mean[], precisionCholeskyView(pf[].sliced(2, 2))) - expected) < 1e-14);
}

/// Supply the lower Cholesky factor of a precision matrix.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.constant: LOGSQRT2PI;
    import std.math: fabs, log;

    double[2] x = [1, 2], mean = [0, 0];
    double[4] lower = [2, double.nan, 1, 3];
    // L.transpose * x = [4, 6] and det(L) = 6.
    const result = multivariateNormalLPDF(x[], mean[], precisionCholeskyView!(TrianglePolicy.lower)(lower[].sliced(2, 2)));
    assert(fabs(result - (log(6.0) - 2 * double(LOGSQRT2PI) - 26)) < 1e-14);
}

/++
Evaluate the log density for one extended-precision observation using a raw covariance or precision matrix.

Params:
    X = Observation vector type with native-word $(D Fp) coefficient width through 512 bits.
    C = Mean vector type with the same element type as X.
    M = Labeled upper or lower covariance or precision matrix type.
    x = Vector of k coordinates.
    mean = Vector of k means.
    metric = Dense k-by-k positive-definite matrix. Only the selected triangle is read.

Returns:
    The log density in the observation element type, or zero in dimension zero.
    Nonfinite coordinates or unresolved density cancellation give NaN.
    Evaluation uses O(k^2) GC scratch and guarded arithmetic.

Throws:
    Exception if the selected triangle contains a nonfinite entry or the
    factorization cannot resolve a positive pivot.
+/
Element!X multivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (fpDensityInputs!(X, C, M) && !prepared!(M.form))
{
    import mir.exception: enforce;
    auto result = tryMultivariateNormalLPDF(x, mean, metric);
    enforce!"Cholesky factorization failed"(result.failedPivot == 0);
    return result.logDensity;
}

/// Evaluate one observation using the selected triangle of a raw matrix.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    T[2] x = [T(3), T(1)], mean = [T(1), T(0)];
    T[4] raw = [T(4), T(2), T(0), T(5)], lower = [T(2), T(0), T(1), T(2)];
    assert(multivariateNormalLPDFFromCovariance(x[], mean[], raw[].sliced(2, 2)) ==
        multivariateNormalLPDFFromCovarianceCholesky!(TrianglePolicy.lower)(x[], mean[], lower[].sliced(2, 2)));
}

/++
Evaluate the log density for one extended-precision observation using a supplied Cholesky factor.

Params:
    X = Observation vector type with native-word $(D Fp) coefficient width through 512 bits.
    C = Mean vector type with the same element type as X.
    M = Labeled upper or lower covariance or precision Cholesky factor type.
    x = Vector of k coordinates.
    mean = Vector of k means.
    metric = Dense k-by-k factor. Only the selected triangle is read.

Returns:
    The log density in the observation element type, or zero in dimension zero.
    Nonfinite inputs in the selected data, nonpositive diagonals, and unresolved
    cancellation give NaN. Evaluation uses O(k) GC scratch and guarded arithmetic.
+/
Element!X multivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (fpDensityInputs!(X, C, M) && prepared!(M.form))
{
    return factorDensity!true(x.asView, mean.asView, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    alias T = Fp!64;
    T[1] x = [T(3)], mean = [T(1)], sd = [T(2)];
    assert(multivariateNormalLPDF(x, mean, covarianceCholeskyView(sd[].sliced(1, 1))) ==
        normalLPDF(x[0], mean[0], sd[0]));
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    alias T = Fp!64;
    alias U = UInt!64;
    const invalid = T(false, long.max, U(1));
    T[3] x = [T(3), T(1), T(7)], mean = [T(1), T(-2), T(3)];
    T[9] entries = [T(2), invalid, invalid, T(1), T(1), invalid, T(-1), T(2), T(1)];
    auto l = entries[].sliced(3, 3);
    // L^-1 (x-mean) = (1,2,1); L.transpose (x-mean) = (3,11,4).
    // det(L) = 2. Round the two closed forms at 180 decimal digits.
    const cov = T(true, -61, U(0xce66185828760d29UL));
    const prec = T(true, -57, U(0x96209925a34022ecUL));
    assert(multivariateNormalLPDFFromCovarianceCholesky!(TrianglePolicy.lower)(x, mean, l) == cov);
    assert(multivariateNormalLPDFFromPrecisionCholesky!(TrianglePolicy.lower)(x, mean, l) == prec);
    assert(multivariateNormalLPDFFromCovarianceCholesky(x, mean, l.transposed) == cov);
    assert(multivariateNormalLPDFFromPrecisionCholesky(x, mean, precisionCholeskyView(l.transposed)) == prec);
    auto empty = entries[0 .. 0];
    assert(multivariateNormalLPDFFromCovarianceCholesky(empty, empty, empty.sliced(0, 0)) == T(0));

    // The first row of U*(1,1,1) gives 2^^200 + 1 - 2^^200 = 1.
    // The log density is 200*log(2) - 3/2*(log(2*pi) + 1).
    const a = T(false, 200, U(1)), minusA = T(true, 200, U(1));
    T[9] upper = [a, T(1), minusA, T(0), T(1), T(0), T(0), T(0), T(1)];
    T[3] ones = [T(1), T(1), T(1)], zeros = [T(0), T(0), T(0)];
    assert(multivariateNormalLPDFFromPrecisionCholesky(ones, zeros, upper[].sliced(3, 3)) ==
        T(false, -56, U(0x865f640ed278361fUL)));

    // A forward solve can amplify the working error in 1/3 by 2^^500.
    // The exact second residual vanishes; its computed value is unresolved.
    T[4] ill = [T(3), invalid, T(false, 500, U(3)), T(1)];
    T[2] point = [T(1), T(false, 500, U(1))], zero = [T(0), T(0)];
    assert(multivariateNormalLPDFFromCovarianceCholesky!(TrianglePolicy.lower)(
        point, zero, ill[].sliced(2, 2)).isNaN);
    entries[3] = invalid;
    assert(multivariateNormalLPDFFromCovarianceCholesky!(TrianglePolicy.lower)(x, mean, l).isNaN);
    assert(multivariateNormalLPDFFromPrecisionCholesky!(TrianglePolicy.lower)(x, mean, l).isNaN);
    entries[0] = T(0);
    assert(multivariateNormalLPDFFromCovarianceCholesky!(TrianglePolicy.lower)(x, mean, l).isNaN);
    x[0] = invalid;
    assert(multivariateNormalLPDFFromPrecisionCholesky!(TrianglePolicy.lower)(x, mean, l).isNaN);
}

/++
Evaluate selected observation vectors with GC-managed result and scratch storage.
The selection forwards to $(LREF multivariateNormalLPDFBatch) in one batch.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A GC-managed vector of n natural log densities in selection order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has log density zero.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.gc, Element!(ObservationColumns!X), 1)
multivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!(X, true) && __traits(compiles,
        multivariateNormalLPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return multivariateNormalLPDFBatch(columns, mean, metric);
}

/// Each row contains the inlet and chamber readings for one test run.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: PI, fabs, log;
    double[4] readings = [10, 20, 12, 21], covariance = [4, 2, 2, 5];
    double[2] mean = [10, 20];
    auto rows = readings[].sliced(2, 2);
    auto values = multivariateNormalLPDF(rows.byDim!0, mean[], covarianceView(covariance[].sliced(2, 2)));
    const atMean = -log(8 * double(PI));
    assert(values.length == 2);
    assert(fabs(values[0] - atMean) < 1e-14);
    assert(fabs(values[1] - (atMean - 0.5)) < 1e-14);
}

// Diagnose a missing label only for otherwise supported arguments.
auto multivariateNormalLPDF(X, C, M)(scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalLPDF(x, mean, covarianceView(metric))))
{
    static assert(0, "Specify the matrix representation. For covariance, pass covarianceView(metric) " ~
        "or call multivariateNormalLPDFFromCovariance(x, mean, metric).");
}

/++
Evaluate the multivariate normal log density from a covariance matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k covariance matrix or matching view from $(D covarianceView).
        The selected triangle must be finite and define a positive-definite matrix.

Returns:
    A natural log density in the input element type, or a GC-managed vector of n
    log densities in selection order. Zero-dimensional observations have log density zero.

Throws:
    Exception if matrix factorization fails. For built-in types the matrix is checked even for an empty batch.
    For $(D Fp), failure includes a pivot whose positivity cannot be resolved.
+/
auto multivariateNormalLPDFFromCovariance(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalLPDF(x, mean, covarianceView!triangle(metric))))
{
    return multivariateNormalLPDF(x, mean, covarianceView!triangle(metric));
}

/// ditto
auto multivariateNormalLPDFFromCovariance(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalLPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.covariance,
        "multivariateNormalLPDFFromCovariance expects a covariance matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalLPDF(x, mean, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[1] x = [3], mean = [1], entries = [4];
    auto matrix = entries[].sliced(1, 1);
    const expected = normalLPDF(3.0, 1.0, 2.0);
    assert(fabs(multivariateNormalLPDFFromCovariance(x[], mean[], matrix) - expected) < 1e-14);
    assert(fabs(multivariateNormalLPDFFromCovariance(x[], mean[], covarianceView(matrix)) - expected) < 1e-14);
}

/++
Evaluate the multivariate normal log density from a precision matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k precision matrix or matching view from $(D precisionView).
        The selected triangle must be finite and define a positive-definite matrix.

Returns:
    A natural log density in the input element type, or a GC-managed vector of n
    log densities in selection order. Zero-dimensional observations have log density zero.

Throws:
    Exception if matrix factorization fails. For built-in types the matrix is checked even for an empty batch.
    For $(D Fp), failure includes a pivot whose positivity cannot be resolved.
+/
auto multivariateNormalLPDFFromPrecision(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalLPDF(x, mean, precisionView!triangle(metric))))
{
    return multivariateNormalLPDF(x, mean, precisionView!triangle(metric));
}

/// ditto
auto multivariateNormalLPDFFromPrecision(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalLPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.inverseCovariance,
        "multivariateNormalLPDFFromPrecision expects a precision matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalLPDF(x, mean, metric);
}

/// Select two rows and read the lower triangle of their shared precision matrix.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: fabs, log, PI;

    double[4] readings = [0, 0, 1, 1], lower = [4, double.nan, 2, 2];
    double[2] mean = [0, 0];
    auto rows = readings[].sliced(2, 2);
    auto matrix = lower[].sliced(2, 2);
    const metric = precisionView!(TrianglePolicy.lower)(matrix);
    auto values = multivariateNormalLPDFFromPrecision(rows.byDim!0, mean[], metric);
    auto fromRaw = multivariateNormalLPDFFromPrecision!(TrianglePolicy.lower)(rows.byDim!0, mean[], matrix);
    const atMean = -log(double(PI));
    assert(values == fromRaw && values.length == 2);
    assert(fabs(values[0] - atMean) < 1e-14 && fabs(values[1] - (atMean - 5)) < 1e-14);
}

/++
Evaluate the multivariate normal log density from a Cholesky factor of the covariance matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k Cholesky factor of the covariance matrix or matching view from $(D covarianceCholeskyView).
        The selected triangle must be finite and the factor must have positive diagonal entries.

Returns:
    A natural log density in the input element type, or a GC-managed vector of n
    log densities in selection order. Zero-dimensional observations have log density zero.
+/
auto multivariateNormalLPDFFromCovarianceCholesky(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalLPDF(x, mean, covarianceCholeskyView!triangle(metric))))
{
    return multivariateNormalLPDF(x, mean, covarianceCholeskyView!triangle(metric));
}

/// ditto
auto multivariateNormalLPDFFromCovarianceCholesky(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalLPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.covarianceCholesky,
        "multivariateNormalLPDFFromCovarianceCholesky expects a Cholesky factor of the covariance matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalLPDF(x, mean, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[1] x = [3], mean = [1], entries = [2];
    auto matrix = entries[].sliced(1, 1);
    const expected = normalLPDF(3.0, 1.0, 2.0);
    assert(fabs(multivariateNormalLPDFFromCovarianceCholesky(x[], mean[], matrix) - expected) < 1e-14);
    assert(fabs(multivariateNormalLPDFFromCovarianceCholesky(x[], mean[], covarianceCholeskyView(matrix)) - expected) < 1e-14);
}

/++
Evaluate the multivariate normal log density from a Cholesky factor of the precision matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k Cholesky factor of the precision matrix or matching view from $(D precisionCholeskyView).
        The selected triangle must be finite and the factor must have positive diagonal entries.

Returns:
    A natural log density in the input element type, or a GC-managed vector of n
    log densities in selection order. Zero-dimensional observations have log density zero.
+/
auto multivariateNormalLPDFFromPrecisionCholesky(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalLPDF(x, mean, precisionCholeskyView!triangle(metric))))
{
    return multivariateNormalLPDF(x, mean, precisionCholeskyView!triangle(metric));
}

/// ditto
auto multivariateNormalLPDFFromPrecisionCholesky(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalLPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.inverseCovarianceCholesky,
        "multivariateNormalLPDFFromPrecisionCholesky expects a Cholesky factor of the precision matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalLPDF(x, mean, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[1] x = [3], mean = [1], entries = [0.5];
    auto matrix = entries[].sliced(1, 1);
    const expected = normalLPDF(3.0, 1.0, 2.0);
    assert(fabs(multivariateNormalLPDFFromPrecisionCholesky(x[], mean[], matrix) - expected) < 1e-14);
    assert(fabs(multivariateNormalLPDFFromPrecisionCholesky(x[], mean[], precisionCholeskyView(matrix)) - expected) < 1e-14);
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    double[1] x, mean, entry;
    auto matrix = entry[].sliced(1, 1);
    const metric = precisionView!(TrianglePolicy.lower)(matrix);
    static assert(!__traits(compiles, multivariateNormalLPDF(x[], mean[], matrix)));
    static assert(!__traits(compiles, multivariateNormalLPDF(matrix.byDim!0, mean[], matrix)));
    static assert(!__traits(compiles, multivariateNormalLPDFFromCovariance(x[], mean[], metric)));
    static assert(!__traits(compiles, multivariateNormalLPDFFromPrecision(x[], mean[], covarianceView(matrix))));
    static assert(!__traits(compiles, multivariateNormalLPDFFromPrecisionCholesky(x[], mean[], metric)));
    static assert(!__traits(compiles, multivariateNormalLPDFFromCovarianceCholesky(x[], mean[], metric)));
    static assert(!__traits(compiles, multivariateNormalLPDFFromPrecision!(TrianglePolicy.upper)(x[], mean[], metric)));
}

/++
Evaluate the multivariate normal log density using reference-counted scratch.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Covariance, precision, or Cholesky factor view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must be finite. Raw matrices must be positive definite,
        and supplied factors must have positive diagonal entries.

Returns:
    The natural logarithm of the density at x, in the element type of x.
    A zero-dimensional observation has log density zero.

Throws:
    Exception if Cholesky factorization of a raw covariance or precision matrix fails.
+/
Element!X rcMultivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && compatible!(X, C, typeof(metric.storage)))
{
    int allocator;
    return evaluate!(Allocation.rc)(allocator, x.asView, mean.asView, metric);
}

/// Evaluate a covariance factor using reference-counted scratch.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;

    double[1] x = [3], mean = [1], factor = [2];
    const result = rcMultivariateNormalLPDF(
        x[], mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    assert(fabs(result - normalLPDF(3.0, 1.0, 2.0)) < 1e-14);
}

/++
Evaluate selected observation vectors with reference-counted result and scratch storage.
The selection forwards to $(LREF rcMultivariateNormalLPDFBatch) in one batch.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A reference-counted vector of n natural log densities in selection order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has log density zero.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.rc, Element!(ObservationColumns!X), 1)
rcMultivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        rcMultivariateNormalLPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return rcMultivariateNormalLPDFBatch(columns, mean, metric);
}

/// Use reference-counted storage for the selected rows.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], factor = [2];
    auto rows = readings[].sliced(2, 1);
    auto values = rcMultivariateNormalLPDF(
        rows.byDim!0, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalLPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/++
Evaluate the multivariate normal log density using a caller-selected allocator.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Covariance, precision, or Cholesky factor view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must be finite. Raw matrices must be positive definite,
        and supplied factors must have positive diagonal entries.
    allocator = Allocator for scratch storage, which is released on return or exception.

Returns:
    The natural logarithm of the density at x, in the element type of x.
    A zero-dimensional observation has log density zero.

Throws:
    Exception if Cholesky factorization of a raw covariance or precision matrix fails.
+/
Element!X makeMultivariateNormalLPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && compatible!(X, C, typeof(metric.storage)))
{
    return evaluate!(Allocation.custom)(allocator, x.asView, mean.asView, metric);
}

/// Custom allocation also supports raw precision input and empty observations.
version(mir_stat_test_multivariate_normal)
@system @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    float[1] x = [3], mean = [1], precision = [0.25f];
    const value = makeMultivariateNormalLPDF(
        Mallocator.instance, x[], mean[], precisionView(precision[].sliced(1, 1)));
    static assert(is(typeof(value) == const(float)));
    assert(fabs(value - normalLPDF(3f, 1f, 2f)) < 4 * float.epsilon);
    assert(makeMultivariateNormalLPDF(Mallocator.instance, x[0 .. 0], mean[0 .. 0],
        covarianceView(precision[0 .. 0].sliced(0, 0))) == 0);
}

/// Use a custom allocator for scratch with a prepared precision factor.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;

    float[1] x = [3], mean = [1], factor = [0.5f];
    const result = makeMultivariateNormalLPDF(
        Mallocator.instance, x[], mean[], precisionCholeskyView(factor[].sliced(1, 1)));
    assert(fabs(result - normalLPDF(3f, 1f, 2f)) < 4 * float.epsilon);
}

/++
Evaluate selected observation vectors with custom-allocated result and scratch storage.
The selection forwards to $(LREF makeMultivariateNormalLPDFBatch) in one batch.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A custom-allocated vector of n natural log densities in selection order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has log density zero. Release the returned
    vector's field with the supplied allocator.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.custom, Element!(ObservationColumns!X), 1)
makeMultivariateNormalLPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        makeMultivariateNormalLPDFBatch(allocator, ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return makeMultivariateNormalLPDFBatch(allocator, columns, mean, metric);
}

/// Dispose of the custom result after evaluating the selected rows.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalLPDF;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], factor = [2];
    auto rows = readings[].sliced(2, 1);
    auto values = makeMultivariateNormalLPDF(
        Mallocator.instance, rows.byDim!0, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    scope(exit) Mallocator.instance.dispose(values.field);
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalLPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/// Allocate one work vector and, for a raw metric, one factor matrix.
private auto evaluate(Allocation policy, bool reportFailure = false, A, X, C, M)(
    ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
{
    import std.experimental.allocator: dispose;
    assert(x.length == mean.length && metric.storage.length!0 == x.length && metric.storage.length!1 == x.length);
    auto work = allocate!(policy, Element!X)(allocator, [x.length]);
    scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
    static if (prepared!(M.form))
        return multivariateNormalLPDFWithWorkspace(x, mean, metric, work);
    else
    {
        auto factor = allocate!(policy, Element!X)(allocator, metric.storage.shape);
        scope(exit) static if (policy == Allocation.custom) allocator.dispose(factor.field);
        static if (reportFailure)
            return tryMultivariateNormalLPDFWithWorkspace(x, mean, metric, work, factor);
        else
            return multivariateNormalLPDFWithWorkspace(x, mean, metric, work, factor);
    }
}

/// Factor-dependent terms shared by all observations in a batch.
private struct LogDensityTerms(T)
{
    T dimensionTerm = 0;
    T halfCovarianceLogDet = 0;

    T fromDistance(T distance) const @safe pure nothrow @nogc
    {
        // Halve before squaring so the negative half-square can remain finite.
        const base = (-T(0.5) * distance) * distance - dimensionTerm;
        return base - halfCovarianceLogDet;
    }
}

private auto logDensityTerms(M)(scope auto ref M factor)
    if (isCovarianceMetric!M && prepared!(M.form))
{
    import mir.stat.constant: LOGSQRT2PI;
    auto storage = factor.storage.asView;
    alias T = Element!(typeof(storage));
    const halfLogDet = T(0.5) * logDeterminantFromCholesky(storage);
    enum precision = M.form == CovarianceRepresentation.inverseCovarianceCholesky;
    return LogDensityTerms!T(T(storage.length!0) * T(LOGSQRT2PI), precision ? -halfLogDet : halfLogDet);
}

/++
Evaluate the log density from a prepared factor using caller-owned scratch.
The elements of work must be disjoint from each other and from all inputs.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    factor = Labeled dense k-by-k Cholesky factor of the covariance or precision matrix,
        with the same element type as x. The selected triangle must be finite
        and its diagonal entries positive.
    work = Writable vector of k elements of the same type as x for the centered
        and transformed observation.

Returns:
    The natural logarithm of the density at x, in the element type of x.
    A zero-dimensional observation has log density zero.
+/
Element!X multivariateNormalLPDFWithWorkspace(X, C, M, W)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor, scope auto ref W work)
    if (isCovarianceMetric!M && prepared!(M.form) && compatible!(X, C, typeof(factor.storage)) &&
        vector!W && is(Element!X == Element!W))
{
    auto observation = x.asView;
    const distance = mahalanobisWithWorkspace!(M.form, M.triangle)(observation, mean, factor.storage, work);
    return logDensityTerms(factor).fromDistance(distance);
}

/// Reuse a lower covariance factor for successive observations.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.constant: LOGSQRT2PI;
    import std.math: fabs, log;
    double[2] mean = [1, -2], scratch;
    double[4] storage = [2, double.nan, 1, 3];
    auto factor = covarianceCholeskyView!(TrianglePolicy.lower)(storage[].sliced(2, 2));
    const atMean = -2 * double(LOGSQRT2PI) - log(6.0);

    // The second observation is mean + L * [1, 2], so its squared distance is 5.
    double[2] x = [3, 5];
    const first = multivariateNormalLPDFWithWorkspace(
        mean[], mean[], factor, scratch[]);
    const second = multivariateNormalLPDFWithWorkspace(
        x[], mean[], factor, scratch[]);
    assert(fabs(first - atMean) < 1e-14);
    assert(fabs(second - (atMean - 2.5)) < 1e-14);
}

/++
Factor a raw covariance or precision matrix and evaluate the log density.
Both scratch buffers must have nonoverlapping elements and be disjoint from
one another and from all inputs.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense, positive-definite k-by-k matrix of the same element type as x
        with finite entries in the selected triangle.
    work = Writable vector of k elements of the same type as x for the centered
        and transformed observation.
    factorWork = Writable matrix of the same shape and element type as metric.
        On success its selected triangle holds the Cholesky factor.

Returns:
    The natural logarithm of the density at x, in the element type of x.
    A zero-dimensional observation has log density zero.

Throws:
    Exception if Cholesky factorization fails. In that case factorWork may
    contain a partial factorization.
+/
Element!X multivariateNormalLPDFWithWorkspace(X, C, M, W, F)(scope auto ref X x, scope auto ref C mean,
    scope auto ref M metric, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)) &&
        vector!W && matrix!F && is(Element!X == Element!W) && is(Element!X == Element!F))
{
    import mir.exception: enforce;
    const result = tryMultivariateNormalLPDFWithWorkspace(x, mean, metric, work, factorWork);
    enforce!"Cholesky factorization failed"(result.failedPivot == 0);
    return result.logDensity;
}

/// Supply a work vector and a factor matrix to evaluate a raw covariance.
version(mir_stat_test_multivariate_normal)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;

    double[1] x = [3], mean = [1], covariance = [4];
    double[1] work, factorStorage;
    auto factorWork = factorStorage[].sliced(1, 1);
    const result = multivariateNormalLPDFWithWorkspace(
        x[], mean[], covarianceView(covariance[].sliced(1, 1)), work[], factorWork);
    assert(fabs(result - normalLPDF(3.0, 1.0, 2.0)) < 1e-14);
}

// Halving the distance before squaring preserves a finite log-density in the far tail.
version(mir_stat_test_multivariate_normal)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[1] x = [0x1p512], mean = [0], diagonal = [1], work;
    auto factor = diagonal[].sliced(1, 1);
    assert(multivariateNormalLPDFWithWorkspace(x[], mean[], covarianceCholeskyView(factor), work[]) == -0x1p1023);
}

/++
Evaluate selected rows or columns using a prepared Cholesky factor.
Select observation and scratch axes independently. Both selections are forwarded
as column views without copying. Writable elements must be disjoint from one
another and from all inputs.

Params:
    x = Rectangular selection of n observations of k finite coordinates, made with
        byDim or alongDim. For example, rows.byDim!0 selects rows.
    mean = Vector of k finite means. All buffers share the observation element type.
    factor = Labeled dense k-by-k factor with finite selected triangle and positive diagonal.
    result = Writable vector of n log densities in selection order.
    work = Writable selection of n scratch vectors of length k.

Returns:
    void. Writes one log density per selected observation.
+/
void multivariateNormalLPDFWithWorkspace(X, C, M, R, W)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor,
    scope auto ref R result, scope auto ref W work)
    if (isCovarianceMetric!M && isObservationSelection!X && isObservationSelection!W && __traits(compiles,
        multivariateNormalLPDFBatchWithWorkspace(
            ObservationColumns!X.init, mean, factor, result, ObservationColumns!W.init)))
{
    auto columns = observationColumns(x);
    auto scratch = observationColumns(work);
    multivariateNormalLPDFBatchWithWorkspace(columns, mean, factor, result, scratch);
}

/// Select two row observations and use one precision factor for both.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[2] data = [1, 3], values, scratch;
    double[1] mean = [1], factor = [0.5];
    auto rows = data[].sliced(2, 1);
    auto workRows = scratch[].sliced(2, 1);
    multivariateNormalLPDFWithWorkspace(
        rows.byDim!0, mean[], precisionCholeskyView(factor[].sliced(1, 1)), values[], workRows.byDim!0);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalLPDF(data[j], 1.0, 2.0)) < 1e-14);
}

/++
Result of evaluating a log density from a raw covariance or precision matrix.
Check `failedPivot` first. If it is zero, use `logDensity`.
For an empty observation both fields are zero.

Params:
    T = Floating-point element type of the observation.
+/
struct MultivariateNormalLPDFResult(T)
{
    /// Natural log density in the input element type, or NaN on factorization failure.
    T logDensity;
    /++
    Zero when Cholesky factorization succeeds. A value from 1 through the
    matrix dimension identifies the position where it reports numerical
    failure. For example, `failedPivot == 2` identifies the second
    diagonal position, which has index 1 in a D matrix.

    A pivot is the diagonal value after accounting for earlier factor
    entries. It must be positive before taking its square root. Singular
    or indefinite matrices can fail this check. A nonfinite value computed
    during factorization can also cause failure.
    +/
    size_t failedPivot;
}

/++
Evaluate the log density using caller-owned scratch and report Cholesky failure.
With ordinary floating-point slices for inputs and scratch, the call is `nothrow @nogc`.
Each workspace must have nonoverlapping elements and be disjoint from the
other workspace and from all inputs.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x and finite
        entries in the selected triangle.
    work = Writable scratch vector of k elements of the same type as x.
    factorWork = Writable matrix of the same shape and element type as metric.
        On success its selected triangle holds the factor. On failure it may
        contain a partial factorization.

Returns:
    A $(LREF MultivariateNormalLPDFResult). On success, `failedPivot == 0`
    and `logDensity` is the natural log density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `logDensity` is NaN. In zero dimensions both fields are zero.
+/
MultivariateNormalLPDFResult!(Element!X) tryMultivariateNormalLPDFWithWorkspace(X, C, M, W, F)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric,
    scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)) &&
        vector!W && matrix!F && is(Element!X == Element!W) && is(Element!X == Element!F))
{
    alias Result = MultivariateNormalLPDFResult!(Element!X);
    auto observation = x.asView;
    auto center = mean.asView;
    auto matrixView = metric.storage.asView;
    auto workView = work.asView;
    auto factor = factorWork.asView;
    assert(observation.length == center.length && observation.length == workView.length);
    assert(matrixView.length!0 == observation.length && matrixView.length!1 == observation.length);
    auto decomposition = tryCholeskyDecomposeInto(metric, factor);
    if (decomposition.failedPivot) return Result(Element!X.nan, decomposition.failedPivot);
    return Result(multivariateNormalLPDFWithWorkspace(
        observation, center, decomposition.factor.get, workView), 0);
}

/// A one-dimensional precision of one quarter gives a standard deviation of two.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    float[1] x = [3], mean = [1], precision = [0.25f], work, factor;
    const result = tryMultivariateNormalLPDFWithWorkspace(
        x[], mean[], precisionView(precision[].sliced(1, 1)), work[], factor[].sliced(1, 1));
    static assert(is(typeof(result.logDensity) == const(float)));
    assert(result.failedPivot == 0);
    assert(fabs(result.logDensity - normalLPDF(3f, 1f, 2f)) < 4 * float.epsilon);
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;
    import std.math: PI, fabs, isNaN, log;
    double[2] x = [1, 2], mean = [0, 0];
    double[2] work;
    double[4] factor, data = [4, double.nan, 2, 5];
    auto metric = data[].sliced(2, 2);
    // det(metric) = 16. The quadratic form is 13/16 for covariance and 32 for precision.
    const logTwoPi = log(2 * double(PI));
    static foreach (form; [CovarianceRepresentation.covariance, CovarianceRepresentation.inverseCovariance])
    {{
        static if (form == CovarianceRepresentation.covariance)
            const expected = -logTwoPi - log(4.0) - 0.5 * (13.0 / 16);
        else
            const expected = -logTwoPi + log(4.0) - 0.5 * 32;
        const result = tryMultivariateNormalLPDFWithWorkspace(
            x[], mean[], labelCovariance!(form, TrianglePolicy.lower)(metric), work[], factor[].sliced(2, 2));
        assert(result.failedPivot == 0);
        assert(fabs(result.logDensity - expected) < 1e-14);
    }}
    data[3] = 1;
    const singular = tryMultivariateNormalLPDFWithWorkspace(
        x[], mean[], covarianceView!(TrianglePolicy.lower)(metric), work[], factor[].sliced(2, 2));
    assert(singular.failedPivot == 2 && isNaN(singular.logDensity));
    assertThrown!Exception(multivariateNormalLPDF(
        x[], mean[], covarianceView!(TrianglePolicy.lower)(metric)));
    const empty = tryMultivariateNormalLPDFWithWorkspace(x[0 .. 0], mean[0 .. 0],
        covarianceView(data[0 .. 0].sliced(0, 0)), work[0 .. 0], factor[0 .. 0].sliced(0, 0));
    assert(empty.failedPivot == 0 && empty.logDensity == 0);
    x[0] = double.max;
    const tail = tryMultivariateNormalLPDFWithWorkspace(x[0 .. 1], mean[0 .. 1],
        covarianceView(data[0 .. 1].sliced(1, 1)), work[0 .. 1], factor[0 .. 1].sliced(1, 1));
    assert(tail.failedPivot == 0 && tail.logDensity == -double.infinity);
}

/++
Evaluate selected rows or columns using one shared covariance or precision matrix.
Select observation and scratch axes independently. Both selections are forwarded
as column views without copying. Writable elements must be disjoint from one
another and from all inputs.

Params:
    x = Rectangular selection of n observations of k finite coordinates, made with
        byDim or alongDim. For example, rows.byDim!0 selects rows.
    mean = Vector of k finite means. All buffers share the observation element type.
    metric = Raw covariance or precision view of a dense k-by-k matrix with finite selected triangle.
    result = Writable vector of n log densities in selection order.
    work = Writable selection of n scratch vectors of length k.
    factorWork = Writable k-by-k factor workspace. May contain a partial factor on failure.

Returns:
    Zero on success or the one-based failed pivot. Failure leaves result untouched.
+/
size_t tryMultivariateNormalLPDFWithWorkspace(X, C, M, R, W, F)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric,
    scope auto ref R result, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && isObservationSelection!X && isObservationSelection!W && __traits(compiles,
        tryMultivariateNormalLPDFBatchWithWorkspace(
            ObservationColumns!X.init, mean, metric, result, ObservationColumns!W.init, factorWork)))
{
    auto columns = observationColumns(x);
    auto scratch = observationColumns(work);
    return tryMultivariateNormalLPDFBatchWithWorkspace(columns, mean, metric, result, scratch, factorWork);
}

/// Evaluate the inlet and chamber temperatures for three test runs.
/// Each row contains the first two readings in the module's temperature example.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: PI, fabs, log;
    double[6] data = [10, 20, 12, 21, 10, 24], scratch;
    double[2] mean = [10, 20];
    double[4] covariance = [4, 2, 2, 5], factor;
    double[3] logDensities;
    auto rows = data[].sliced(3, 2);
    auto workRows = scratch[].sliced(3, 2);
    const pivot = tryMultivariateNormalLPDFWithWorkspace(rows.byDim!0, mean[],
        covarianceView(covariance[].sliced(2, 2)), logDensities[], workRows.byDim!0, factor[].sliced(2, 2));
    assert(pivot == 0);
    // The first run is at the mean. The covariance determinant is 16.
    const atMean = -log(8 * double(PI));
    assert(fabs(logDensities[0] - atMean) < 1e-14);
    // The second run's [12, 21] centers to [2, 1] and transforms to [1, 0].
    assert(fabs(logDensities[1] - (atMean - 0.5)) < 1e-14);
    // The third run's transformed row is [0, 2].
    assert(fabs(logDensities[2] - (atMean - 2)) < 1e-14);
}

/++
Outcome of batch evaluation with a raw covariance or precision matrix.

Params:
    V = Vector type for the chosen allocation strategy.
+/
struct MultivariateNormalLPDFBatchResult(V)
{
    /// One natural log density per observation on success. Empty on factorization failure.
    V logDensities;
    /// Zero on success, including an empty batch. A positive value is the one-based
    /// Cholesky step at which the selected matrix failed the positive-definiteness check.
    size_t failedPivot;
}

/++
Evaluate one observation per column with GC-managed result and scratch storage.
A raw metric is factored once. All observations share the same mean and log determinant.

Params:
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A GC-managed vector of n natural log densities in column order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has log density zero.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.gc, Element!X, 1)
multivariateNormalLPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M &&
        (batchInputs!(X, C, typeof(metric.storage)) || fpDensityInputs!(X, C, M, 2)))
{
    static if (fpDensityInputs!(X, C, M, 2))
    {
        import mir.ndslice.slice: sliced;
        static if (prepared!(M.form))
            return factorDensity!(true, true)(x.asView, mean.asView, metric).sliced;
        else
        {
            import mir.exception: enforce;
            auto result = tryMultivariateNormalLPDFBatch(x, mean, metric);
            enforce!"Cholesky factorization failed"(result.failedPivot == 0);
            return result.logDensities;
        }
    }
    else
    {
        int allocator;
        return evaluateBatch!(Allocation.gc)(allocator, x.asView, mean.asView, metric);
    }
}

/// Evaluate two columns with a shared raw precision.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], precision = [0.25];
    auto columns = readings[].sliced(1, 2);
    auto values = multivariateNormalLPDFBatch(
        columns, mean[], precisionView(precision[].sliced(1, 1)));
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalLPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

// Diagnose a missing label only for otherwise supported batch arguments.
auto multivariateNormalLPDFBatch(X, C, M)(scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalLPDFBatch(x, mean, covarianceView(metric))))
{
    static assert(0, "Specify the matrix representation. For covariance, call " ~
        "multivariateNormalLPDFBatch(x, mean, covarianceView(metric)).");
}

/++
Evaluate one observation per column with reference-counted result and scratch storage.
A raw metric is factored once. All observations share the same mean and log determinant.

Params:
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A reference-counted vector of n natural log densities in column order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has log density zero.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.rc, Element!X, 1)
rcMultivariateNormalLPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && batchInputs!(X, C, typeof(metric.storage)))
{
    int allocator;
    return evaluateBatch!(Allocation.rc)(allocator, x.asView, mean.asView, metric);
}

/// Evaluate two observations using an upper Cholesky factor of the precision matrix.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: PI, fabs, log;

    // The columns are [10, 20] (the mean) and [11, 21].
    double[4] readings = [10, 11, 20, 21];
    double[2] mean = [10, 20];
    auto columns = readings[].sliced(2, 2);

    // The precision is P = U.transpose * U, with U = [[2, 1], [0, 1]].
    double[4] upper = [2, 1, 0, 1], precision = [4, 2, 2, 2];
    auto values = rcMultivariateNormalLPDFBatch(
        columns, mean[], precisionCholeskyView(upper[].sliced(2, 2)));
    auto raw = tryRcMultivariateNormalLPDFBatch(
        columns, mean[], precisionView(precision[].sliced(2, 2)));
    assert(raw.failedPivot == 0);
    assert(values.length == 2 && raw.logDensities.length == 2);

    // det(P) = 4. For the second observation, U * [1, 1] = [3, 1],
    // so the log density drops by (3 * 3 + 1 * 1) / 2 = 5 from its value at the mean.
    const atMean = -log(double(PI));
    assert(fabs(values[0] - atMean) < 1e-14);
    assert(fabs(values[1] - (atMean - 5)) < 1e-14);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - raw.logDensities[j]) < 1e-14);
}

/++
Evaluate one observation per column with custom-allocated result and scratch storage.
A raw metric is factored once. All observations share the same mean and log determinant.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A custom-allocated vector of n natural log densities in column order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has log density zero. Release the returned
    vector's field with the supplied allocator.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.custom, Element!X, 1)
makeMultivariateNormalLPDFBatch(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && batchInputs!(X, C, typeof(metric.storage)))
{
    return evaluateBatch!(Allocation.custom)(allocator, x.asView, mean.asView, metric);
}

/// Allocate the column results with Mallocator.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], factor = [2];
    auto columns = readings[].sliced(1, 2);
    auto values = makeMultivariateNormalLPDFBatch(
        Mallocator.instance, columns, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    scope(exit) Mallocator.instance.dispose(values.field);
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalLPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.dynamic: reversed;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: alongDim;
    import std.exception: assertThrown;
    import std.math: fabs;
    alias R = CovarianceRepresentation;
    const float[6] data = [10, 20, 12, 21, 10, 24];
    const float[2] mean = [10, 20];
    const float[4] lower = [4, float.nan, 2, 5];
    auto rows = data[].sliced(3, 2).reversed!0;
    auto metric = lower[].sliced(2, 2);
    static foreach (form; [R.covariance, R.inverseCovariance])
    {{
        auto values = rcMultivariateNormalLPDF(rows.alongDim!1, mean[], labelCovariance!(form, TrianglePolicy.lower)(metric));
        static assert(is(typeof(values) == AllocatedSlice!(Allocation.rc, float, 1)));
        foreach (i; 0 .. values.length)
        {
            const expected = multivariateNormalLPDF(rows[i], mean[], labelCovariance!(form, TrianglePolicy.lower)(metric));
            assert(fabs(values[i] - expected) <= 8 * float.epsilon * (1 + fabs(expected)));
        }
    }}
    auto empty = data[0 .. 0];
    assert(multivariateNormalLPDFBatch(
        empty.sliced(2, 0), mean[], covarianceView!(TrianglePolicy.lower)(metric)).length == 0);
    assert(rcMultivariateNormalLPDFBatch(empty.sliced(0, 3), mean[0 .. 0], covarianceView(empty.sliced(0, 0))) == [0, 0, 0]);
    float[4] singular = [1, 1, 1, 1];
    assertThrown!Exception(multivariateNormalLPDFBatch(empty.sliced(2, 0), mean[], covarianceView(singular[].sliced(2, 2))));
}

/++
Evaluate one log density per observation column and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Dense k-by-n matrix of finite observations, one observation per column.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFBatchResult). On success, failedPivot is zero
    and logDensities is a GC-managed vector of n natural log densities
    in column order. Each zero-dimensional observation has log density zero.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and logDensities is empty.
+/
MultivariateNormalLPDFBatchResult!(AllocatedSlice!(Allocation.gc, Element!X, 1))
tryMultivariateNormalLPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) &&
        (batchInputs!(X, C, typeof(metric.storage)) || fpDensityInputs!(X, C, M, 2)))
{
    static if (fpDensityInputs!(X, C, M, 2))
    {
        import mir.ndslice.slice: sliced;
        typeof(return) result;
        auto values = rawDensity!(true, true)(x.asView, mean.asView, metric, result.failedPivot);
        result.logDensities = values.sliced;
        return result;
    }
    else
    {
        int allocator;
        return evaluateBatch!(Allocation.gc, true)(allocator, x.asView, mean.asView, metric);
    }
}

/// A singular covariance has no batch log densities. The pivot identifies the failed step.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [0];
    auto columns = data[].sliced(1, 2);
    auto result = tryMultivariateNormalLPDFBatch(columns, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 1);
    assert(result.logDensities.length == 0);
}

/++
Evaluate one log density per observation column and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Dense k-by-n matrix of finite observations, one observation per column.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFBatchResult). On success, failedPivot is zero
    and logDensities is a reference-counted vector of n natural log densities
    in column order. Each zero-dimensional observation has log density zero.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and logDensities is empty.
+/
MultivariateNormalLPDFBatchResult!(AllocatedSlice!(Allocation.rc, Element!X, 1))
tryRcMultivariateNormalLPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && batchInputs!(X, C, typeof(metric.storage)))
{
    int allocator;
    return evaluateBatch!(Allocation.rc, true)(allocator, x.asView, mean.asView, metric);
}

/// Evaluate two columns and check whether factorization succeeded.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto columns = data[].sliced(1, 2);
    auto result = tryRcMultivariateNormalLPDFBatch(columns, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    assert(result.logDensities.length == 2);
    assert(result.logDensities[0] > result.logDensities[1]);
}

// A copied RC result keeps its log densities alive after the original leaves scope.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;

    static auto retainedResult()
    {
        double[2] data = [0, 1];
        double[1] mean = [0], covariance = [1];
        auto original = tryRcMultivariateNormalLPDFBatch(data[].sliced(1, 2), mean[], covarianceView(covariance[].sliced(1, 1)));
        auto copy = original;
        assert(copy.logDensities.length == original.logDensities.length);
        return copy;
    }

    auto retained = retainedResult();
    assert(retained.failedPivot == 0 && retained.logDensities.length == 2);
    assert(retained.logDensities[0] > retained.logDensities[1]);
}

/++
Evaluate one log density per observation column and report a failed Cholesky step.
The observations share a single factorization.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Dense k-by-n matrix of finite observations, one observation per column.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFBatchResult). On success, failedPivot is zero
    and logDensities is a custom-allocated vector of n natural log densities
    in column order. Each zero-dimensional observation has log density zero.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and logDensities is empty. Release the successful result with
    allocator.dispose(result.logDensities.field).
+/
MultivariateNormalLPDFBatchResult!(AllocatedSlice!(Allocation.custom, Element!X, 1))
tryMakeMultivariateNormalLPDFBatch(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && batchInputs!(X, C, typeof(metric.storage)))
{
    return evaluateBatch!(Allocation.custom, true)(allocator, x.asView, mean.asView, metric);
}

/// Evaluate two columns and check whether factorization succeeded.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto columns = data[].sliced(1, 2);
    auto result = tryMakeMultivariateNormalLPDFBatch(Mallocator.instance, columns, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    scope(exit) Mallocator.instance.dispose(result.logDensities.field);
    assert(result.logDensities.length == 2);
    assert(result.logDensities[0] > result.logDensities[1]);
}

// On success only the result escapes. A failed factorization or scratch allocation releases it too.
version(mir_stat_test_multivariate_normal)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    struct CountingAllocator
    {
        size_t allocations, releases, failAfter = size_t.max;
        void[] allocate(size_t bytes)
        {
            if (allocations == failAfter) throw new Exception("test allocation failure");
            auto memory = Mallocator.instance.allocate(bytes);
            ++allocations;
            return memory;
        }
        bool deallocate(void[] memory)
        {
            ++releases;
            return Mallocator.instance.deallocate(memory);
        }
    }
    CountingAllocator allocator;
    double[2] data = [10, 14];
    double[1] mean = [10], diagonal = [4];
    auto columns = data[].sliced(1, 2);
    auto metric = diagonal[].sliced(1, 1);
    auto values = makeMultivariateNormalLPDFBatch(allocator, columns, mean[], covarianceView(metric));
    assert(allocator.allocations == 3 && allocator.releases == 2);
    allocator.dispose(values.field);
    auto outcome = tryMakeMultivariateNormalLPDFBatch(allocator, columns, mean[], covarianceView(metric));
    assert(outcome.failedPivot == 0 && outcome.logDensities.length == 2);
    allocator.dispose(outcome.logDensities.field);
    assert(allocator.allocations == allocator.releases);
    diagonal[0] = 0;
    outcome = tryMakeMultivariateNormalLPDFBatch(allocator, columns, mean[], covarianceView(metric));
    assert(outcome.failedPivot == 1 && outcome.logDensities.length == 0);
    assert(allocator.allocations == allocator.releases);
    assertThrown!Exception(makeMultivariateNormalLPDFBatch(allocator, columns, mean[], covarianceView(metric)));
    assert(allocator.allocations == allocator.releases);
    foreach (successfulAllocations; 0 .. 3)
    {
        allocator.failAfter = allocator.allocations + successfulAllocations;
        assertThrown!Exception(tryMakeMultivariateNormalLPDFBatch(allocator, columns, mean[], covarianceView(metric)));
        assert(allocator.allocations == allocator.releases);
    }
    allocator.failAfter = allocator.allocations + 2;
    assertThrown!Exception(makeMultivariateNormalLPDFBatch(allocator, columns, mean[], covarianceView(metric)));
    assert(allocator.allocations == allocator.releases);
}

// A failed pivot must leave the entire region available for the next batch.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[2] data = [10, 14];
    double[1] mean = [10], singular = [0];
    // Two results, two observation scratch elements, and one factor element.
    double[5] storage;
    auto region = TestRegion(cast(ubyte[]) storage[]);
    foreach (attempt; 0 .. 2)
    {
        auto result = tryMakeMultivariateNormalLPDFBatch(region, data[].sliced(1, 2),
            mean[], covarianceView(singular[].sliced(1, 1)));
        assert(result.failedPivot == 1 && result.logDensities.length == 0);
        assert(region.available == storage.sizeof);
    }
}

private enum batchInputs(X, C, M) = matrix!X && vector!C && matrix!M &&
    is(Element!X == Element!C) && is(Element!X == Element!M);

/// Allocate result and scratch once per batch, transferring only the result to the caller.
private auto evaluateBatch(Allocation policy, bool reportFailure = false, A, X, C, M)(
    ref A allocator, X columns, C mean, scope auto ref M metric)
{
    import std.experimental.allocator: dispose;
    alias T = Element!X;
    assert(columns.length!0 == mean.length && metric.storage.length!0 == mean.length && metric.storage.length!1 == mean.length);
    auto result = allocate!(policy, T)(allocator, [columns.length!1]);
    static if (!prepared!(M.form)) size_t pivot;
    // Register result cleanup first so both scratch buffers are released before it.
    scope(success) static if (reportFailure && policy == Allocation.custom)
    {
        if (pivot) allocator.dispose(result.field);
    }
    scope(failure) static if (policy == Allocation.custom) allocator.dispose(result.field);
    auto work = allocate!(policy, T)(allocator, columns.shape);
    scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
    static if (prepared!(M.form))
        multivariateNormalLPDFBatchWithWorkspace(columns, mean, metric, result, work);
    else
    {
        import mir.exception: enforce;
        auto factor = allocate!(policy, T)(allocator, metric.storage.shape);
        scope(exit) static if (policy == Allocation.custom) allocator.dispose(factor.field);
        pivot = tryMultivariateNormalLPDFBatchWithWorkspace(
            columns, mean, metric, result, work, factor);
        static if (reportFailure)
        {
            alias Outcome = MultivariateNormalLPDFBatchResult!(typeof(result));
            if (pivot)
                return Outcome(typeof(result).init, pivot);
            return Outcome(result, 0);
        }
        else
            enforce!"Cholesky factorization failed"(pivot == 0);
    }
    static if (!reportFailure)
        return result;
}

private enum batchBuffers(X, C, M, R, W) = batchInputs!(X, C, M) && vector!R && matrix!W &&
    is(Element!X == Element!R) && is(Element!X == Element!W);

/++
Write one log density per observation column using a shared Cholesky factor.
All writable elements must be disjoint from one another and from the inputs.

Params:
    x = Dense k-by-n matrix of finite observations. Column j is observation j.
    mean = Vector of k finite means. All buffers share the floating-point element type of x.
    factor = Labeled dense k-by-k factor with finite selected triangle and positive diagonal.
    result = Writable vector of n log densities in column order.
    work = Writable k-by-n scratch for centering and transforming the observations.

Returns:
    void. Writes each log density to result. In zero dimensions each value is zero.
+/
void multivariateNormalLPDFBatchWithWorkspace(X, C, M, R, W)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor,
    scope auto ref R result, scope auto ref W work)
    if (isCovarianceMetric!M && prepared!(M.form) && batchBuffers!(X, C, typeof(factor.storage), R, W))
{
    auto values = result.asView;
    auto columns = x.asView;
    mahalanobisBatchWithWorkspace!(M.form, M.triangle)(columns, mean, factor.storage, values, work);
    const terms = logDensityTerms(factor);
    foreach (j; 0 .. values.length)
        values[j] = terms.fromDistance(values[j]);
}

/// Two columns, each with one coordinate and standard deviation two.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;
    double[2] x = [1, 3], values, scratch;
    double[1] mean = [1], factor = [2];
    multivariateNormalLPDFBatchWithWorkspace(
        x[].sliced(1, 2), mean[], covarianceCholeskyView(factor[].sliced(1, 1)), values[], scratch[].sliced(1, 2));
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalLPDF(x[j], 1.0, 2.0)) < 1e-14);
}

/++
Factor a covariance or precision matrix once, then write one log density per column.
For a prepared factor, use $(LREF multivariateNormalLPDFBatchWithWorkspace) and omit factorWork.
All writable elements must be disjoint from one another and from the inputs.

Params:
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means. All buffers share the floating-point element type of x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with finite entries in the selected triangle.
    result = Writable vector of n log densities in column order. A failed factorization
        leaves every entry untouched.
    work = Writable k-by-n scratch for centering and transforming the observations.
    factorWork = Writable k-by-k scratch. Its selected triangle holds the factor on
        success and may contain a partial factor on failure.

Returns:
    Zero on success, or the one-based failed Cholesky pivot. The matrix is checked
    even for an empty batch. In zero dimensions each log density is zero.
+/
size_t tryMultivariateNormalLPDFBatchWithWorkspace(X, C, M, R, W, F)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric,
    scope auto ref R result, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && !prepared!(M.form) &&
        batchBuffers!(X, C, typeof(metric.storage), R, W) && matrix!F && is(Element!X == Element!F))
{
    auto columns = x.asView;
    auto matrixView = metric.storage.asView;
    auto factor = factorWork.asView;
    assert(columns.length!0 == mean.asView.length && matrixView.length!0 == columns.length!0 &&
        matrixView.length!1 == columns.length!0);
    assert(columns.shape == work.asView.shape && columns.length!1 == result.asView.length);
    auto decomposition = tryCholeskyDecomposeInto(metric, factor);
    if (decomposition.failedPivot) return decomposition.failedPivot;
    multivariateNormalLPDFBatchWithWorkspace(
        columns, mean, decomposition.factor.get, result, work);
    return 0;
}

/// A singular covariance fails before either output is written.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] x = [1, 2, 3, 4], metric = [1, 1, double.nan, 1], scratch, factor;
    double[2] mean = [0, 0], values = [7, 8];
    assert(tryMultivariateNormalLPDFBatchWithWorkspace(x[].sliced(2, 2), mean[],
        covarianceView(metric[].sliced(2, 2)), values[], scratch[].sliced(2, 2), factor[].sliced(2, 2)) == 2);
    assert(values == [7, 8]);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: alongDim;
    import std.math: fabs;
    alias R = CovarianceRepresentation;

    double[6] data = [3, 7, 1, -2, 6, 9], scratch;
    double[4] lower = [4, double.nan, 2, 5], factor;
    double[2] mean = [1, -2], vectorWork;
    double[3] values;
    auto rows = data[].sliced(3, 2);
    auto workColumns = scratch[].sliced(2, 3);
    static foreach (form; [R.covariance, R.inverseCovariance])
    {{
        const pivot = tryMultivariateNormalLPDFWithWorkspace(
            rows.alongDim!1, mean[], labelCovariance!(form, TrianglePolicy.lower)(lower[].sliced(2, 2)), values[],
            workColumns.alongDim!0, factor[].sliced(2, 2));
        assert(pivot == 0);
        enum preparedForm = form == R.covariance ? R.covarianceCholesky : R.inverseCovarianceCholesky;
        foreach (j; 0 .. values.length)
        {
            auto expected = multivariateNormalLPDFWithWorkspace(
                rows[j], mean[], labelCovariance!(preparedForm, TrianglePolicy.lower)(factor[].sliced(2, 2)), vectorWork[]);
            assert(fabs(values[j] - expected) <= 1e-13 * (1 + fabs(expected)));
        }
    }}
    lower[3] = 1;
    values[] = 17;
    const failedPivot = tryMultivariateNormalLPDFWithWorkspace(rows.alongDim!1, mean[],
        precisionView!(TrianglePolicy.lower)(lower[].sliced(2, 2)), values[],
        workColumns.alongDim!0, factor[].sliced(2, 2));
    assert(failedPivot == 2 && values == [17, 17, 17]);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[1] x = [0x1p512], mean = [0], metric = [1], work, factor, result;
    auto unit = metric[].sliced(1, 1);
    auto f = factor[].sliced(1, 1);
    assert(tryMultivariateNormalLPDFBatchWithWorkspace(x[].sliced(1, 1), mean[], covarianceView(unit),
        result[], work[].sliced(1, 1), f) == 0);
    assert(result[0] == -0x1p1023);

    auto noCoordinates = x[0 .. 0].sliced(0, 1);
    auto emptyFactor = factor[0 .. 0].sliced(0, 0);
    assert(tryMultivariateNormalLPDFBatchWithWorkspace(noCoordinates, mean[0 .. 0],
        covarianceView(metric[0 .. 0].sliced(0, 0)), result[], work[0 .. 0].sliced(0, 1), emptyFactor) == 0);
    assert(result[0] == 0);

    auto noObservations = x[0 .. 0].sliced(1, 0);
    auto emptyWork = work[0 .. 0].sliced(1, 0);
    assert(tryMultivariateNormalLPDFBatchWithWorkspace(noObservations, mean[], covarianceView(unit),
        result[0 .. 0], emptyWork, f) == 0);
    unit[0, 0] = 0;
    assert(tryMultivariateNormalLPDFBatchWithWorkspace(noObservations, mean[], covarianceView(unit),
        result[0 .. 0], emptyWork, f) == 1);
}

// Infer the return type so __traits(compiles) also rejects a prepared factor here.
auto tryMultivariateNormalLPDFBatchWithWorkspace(X, C, M, R, W, F...)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor,
    scope auto ref R result, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && prepared!(M.form) && batchBuffers!(X, C, typeof(factor.storage), R, W) &&
        (F.length == 0 || (F.length == 1 && matrix!(F[0]) && is(Element!X == Element!(F[0])))))
{
    static assert(0, "For a prepared Cholesky factor, use " ~
        "multivariateNormalLPDFBatchWithWorkspace(x, mean, factor, result, work). " ~
        "It writes the log densities and returns void.");
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[1] observations, center, metric, values, scratch, factorScratch;
    auto columns = observations[].sliced(1, 1), matrix = metric[].sliced(1, 1);
    auto work = scratch[].sliced(1, 1), factorWork = factorScratch[].sliced(1, 1);
    alias R = CovarianceRepresentation;
    static foreach (form; [R.covarianceCholesky, R.inverseCovarianceCholesky])
    {{
        auto factor = labelCovariance!(form, TrianglePolicy.upper)(matrix);
        static assert(!__traits(compiles, tryMultivariateNormalLPDFBatchWithWorkspace(
            columns, center[], factor, values[], work)));
        static assert(!__traits(compiles, tryMultivariateNormalLPDFBatchWithWorkspace(
            columns, center[], factor, values[], work, factorWork)));
        static assert(is(typeof(multivariateNormalLPDFBatchWithWorkspace(
            columns, center[], factor, values[], work)) == void));
    }}
}

/++
Evaluate the log density using GC-managed scratch and report Cholesky failure.
With ordinary floating-point slices, the call is `nothrow`.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFResult). On success, `failedPivot == 0`
    and `logDensity` is the natural log density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `logDensity` is NaN. In zero dimensions both fields are zero.
+/
MultivariateNormalLPDFResult!(Element!X) tryMultivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && (compatible!(X, C, typeof(metric.storage)) || fpDensityInputs!(X, C, M)))
{
    static if (fpDensityInputs!(X, C, M))
    {
        typeof(return) result;
        result.logDensity = rawDensity!true(x.asView, mean.asView, metric, result.failedPivot);
        return result;
    }
    else
    {
        int allocator;
        return evaluate!(Allocation.gc, true)(allocator, x.asView, mean.asView, metric);
    }
}

/// The first diagonal gives a factor entry of 2. The second pivot is 1 - (2/2) * (2/2) = 0.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    double[2] x = [1, 2], mean = [0, 0];
    double[4] covariance = [4, 2, double.nan, 1];
    const result = tryMultivariateNormalLPDF(x[], mean[], covarianceView(covariance[].sliced(2, 2)));
    assert(result.failedPivot == 2 && isNaN(result.logDensity));
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fp: Fp;
    import mir.bignum.fixed: UInt;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    T[2] x = [T(1), T(2)], mean = [T(0), T(0)];
    T[4] a = [T(4), T(2), T(0), T(1)];
    auto metric = covarianceView(a[].sliced(2, 2));
    auto result = tryMultivariateNormalLPDF(x, mean, metric);
    assert(result.failedPivot == 2 && result.logDensity.isNaN);
    T[3] z = [T(0), T(0), T(0)];
    const nan = T(false, long.max, UInt!64(1));
    // The second Schur pivot is zero before the nonfinite third row.
    T[9] lower = [T(4), T(0), T(0), T(2), T(1), T(0), nan, T(0), T(1)];
    auto mixed = covarianceView!(TrianglePolicy.lower)(lower[].sliced(3, 3));
    assert(tryMultivariateNormalLPDF(z, z, mixed).failedPivot == 2);
    lower[4] = T(2);
    assert(tryMultivariateNormalLPDF(z, z, mixed).failedPivot == 3);
    lower[4] = nan;
    assert(tryMultivariateNormalLPDF(z, z, mixed).failedPivot == 2);
    a[3] = T(5);
    x[0] = T(false, long.max, UInt!64(1));
    result = tryMultivariateNormalLPDF(x, mean, metric);
    assert(result.failedPivot == 0 && result.logDensity.isNaN);
}

/++
Evaluate one log density per selected observation and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFBatchResult). On success, failedPivot is zero
    and logDensities is a GC-managed vector of n natural log densities
    in selection order. Each zero-dimensional observation has log density zero.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and logDensities is empty.
+/
MultivariateNormalLPDFBatchResult!(AllocatedSlice!(Allocation.gc, Element!(ObservationColumns!X), 1))
tryMultivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!(X, true) && __traits(compiles,
        tryMultivariateNormalLPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return tryMultivariateNormalLPDFBatch(columns, mean, metric);
}

/// Check the pivot before using the log densities for the selected rows.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto rows = data[].sliced(2, 1);
    auto result = tryMultivariateNormalLPDF(rows.byDim!0, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    assert(result.logDensities.length == 2);
    assert(result.logDensities[0] > result.logDensities[1]);
}

/++
Evaluate the log density using reference-counted scratch and report Cholesky failure.
With ordinary floating-point slices, the call is `nothrow @nogc`.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFResult). On success, `failedPivot == 0`
    and `logDensity` is the natural log density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `logDensity` is NaN. In zero dimensions both fields are zero.
+/
MultivariateNormalLPDFResult!(Element!X) tryRcMultivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)))
{
    int allocator;
    return evaluate!(Allocation.rc, true)(allocator, x.asView, mean.asView, metric);
}

/// Evaluate a raw covariance using reference-counted scratch.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs, isNaN;

    double[1] x = [3], mean = [1], covariance = [4];
    auto metric = covariance[].sliced(1, 1);
    const result = tryRcMultivariateNormalLPDF(x[], mean[], covarianceView(metric));
    assert(result.failedPivot == 0);
    assert(fabs(result.logDensity - normalLPDF(3.0, 1.0, 2.0)) < 1e-14);

    metric[0, 0] = 0;
    const singular = tryRcMultivariateNormalLPDF(x[], mean[], covarianceView(metric));
    assert(singular.failedPivot == 1 && isNaN(singular.logDensity));
}

/++
Evaluate one log density per selected observation and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFBatchResult). On success, failedPivot is zero
    and logDensities is a reference-counted vector of n natural log densities
    in selection order. Each zero-dimensional observation has log density zero.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and logDensities is empty.
+/
MultivariateNormalLPDFBatchResult!(AllocatedSlice!(Allocation.rc, Element!(ObservationColumns!X), 1))
tryRcMultivariateNormalLPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        tryRcMultivariateNormalLPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return tryRcMultivariateNormalLPDFBatch(columns, mean, metric);
}

/// Evaluate selected rows with raw precision. A precision of 0.25 gives a standard deviation of 2.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalLPDF;
    import std.math: fabs;

    double[2] readings = [10, 14];
    double[1] mean = [10], precision = [0.25];
    auto rows = readings[].sliced(2, 1);
    auto result = tryRcMultivariateNormalLPDF(
        rows.byDim!0, mean[], precisionView(precision[].sliced(1, 1)));
    assert(result.failedPivot == 0 && result.logDensities.length == 2);
    foreach (j; 0 .. readings.length)
        assert(fabs(result.logDensities[j] - normalLPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/++
Evaluate the log density using a caller-selected scratch allocator and report Cholesky failure.
The call is `nothrow @nogc` with ordinary floating-point slices and
`Mallocator`. With other allocators or iterators, the inferred attributes depend
on their operations.

Params:
    allocator = Allocator used to obtain and release temporary storage.
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFResult). On success, `failedPivot == 0`
    and `logDensity` is the natural log density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `logDensity` is NaN. In zero dimensions both fields are zero.
+/
MultivariateNormalLPDFResult!(Element!X) tryMakeMultivariateNormalLPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)))
{
    return evaluate!(Allocation.custom, true)(allocator, x.asView, mean.asView, metric);
}

/// Evaluate a raw precision using Mallocator for scratch.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalLPDF;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs, isNaN;

    double[1] x = [3], mean = [1], precision = [0.25];
    auto metric = precision[].sliced(1, 1);
    const result = tryMakeMultivariateNormalLPDF(Mallocator.instance, x[], mean[], precisionView(metric));
    assert(result.failedPivot == 0);
    assert(fabs(result.logDensity - normalLPDF(3.0, 1.0, 2.0)) < 1e-14);

    metric[0, 0] = 0;
    const singular = tryMakeMultivariateNormalLPDF(Mallocator.instance, x[], mean[], precisionView(metric));
    assert(singular.failedPivot == 1 && isNaN(singular.logDensity));
}

/++
Evaluate one log density per selected observation and report a failed Cholesky step.
The observations share a single factorization.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalLPDFBatchResult). On success, failedPivot is zero
    and logDensities is a custom-allocated vector of n natural log densities
    in selection order. Each zero-dimensional observation has log density zero.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and logDensities is empty. Release the successful result with
    allocator.dispose(result.logDensities.field).
+/
MultivariateNormalLPDFBatchResult!(AllocatedSlice!(Allocation.custom, Element!(ObservationColumns!X), 1))
tryMakeMultivariateNormalLPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        tryMakeMultivariateNormalLPDFBatch(allocator, ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return tryMakeMultivariateNormalLPDFBatch(allocator, columns, mean, metric);
}

/// Check the pivot before using the log densities for the selected rows.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto rows = data[].sliced(2, 1);
    auto result = tryMakeMultivariateNormalLPDF(Mallocator.instance, rows.byDim!0, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    scope(exit) Mallocator.instance.dispose(result.logDensities.field);
    assert(result.logDensities.length == 2);
    assert(result.logDensities[0] > result.logDensities[1]);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.dynamic: reversed;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: alongDim;
    import std.math: fabs;
    alias R = CovarianceRepresentation;
    const float[6] data = [10, 20, 12, 21, 10, 24];
    const float[2] mean = [10, 20];
    float[4] lower = [4, float.nan, 2, 5];
    auto metric = lower[].sliced(2, 2);
    auto rows = data[].sliced(3, 2).reversed!0;
    auto empty = data[0 .. 0];
    static foreach (form; [R.covariance, R.inverseCovariance])
    {{
        auto outcome = tryRcMultivariateNormalLPDF(rows.alongDim!1, mean[], labelCovariance!(form, TrianglePolicy.lower)(metric));
        assert(outcome.failedPivot == 0 && outcome.logDensities.length == 3);
        foreach (j; 0 .. rows.length)
        {
            const scalar = tryRcMultivariateNormalLPDF(rows[j], mean[], labelCovariance!(form, TrianglePolicy.lower)(metric));
            assert(scalar.failedPivot == 0);
            assert(fabs(outcome.logDensities[j] - scalar.logDensity) <= 8 * float.epsilon * (1 + fabs(scalar.logDensity)));
        }
    }}
    auto noRuns = empty.sliced(2, 0);
    auto outcome = tryRcMultivariateNormalLPDFBatch(noRuns, mean[], covarianceView!(TrianglePolicy.lower)(metric));
    assert(outcome.failedPivot == 0 && outcome.logDensities.length == 0);
    metric[1, 1] = 1;
    outcome = tryRcMultivariateNormalLPDFBatch(noRuns, mean[], covarianceView!(TrianglePolicy.lower)(metric));
    assert(outcome.failedPivot == 2 && outcome.logDensities.length == 0);
    outcome = tryRcMultivariateNormalLPDFBatch(empty.sliced(0, 3), empty, covarianceView(empty.sliced(0, 0)));
    assert(outcome.failedPivot == 0 && outcome.logDensities == [0, 0, 0]);
}

/++
Evaluate the multivariate normal density using GC-managed scratch.
The result is computed by exponentiating the log density.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Labeled covariance, precision, or Cholesky factor view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must be finite. Raw matrices must be positive definite,
        and supplied factors must have positive diagonal entries.

Returns:
    The probability density at x, in the element type of x.
    A zero-dimensional observation has density one.

Throws:
    Exception if Cholesky factorization of a raw covariance or precision matrix fails.
+/
Element!X multivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && compatible!(X, C, typeof(metric.storage)))
{
    import mir.math.common: exp;
    return exp(multivariateNormalLPDF(x, mean, metric));
}

/// Check a correlated bivariate density at the mean.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs, PI;
    double[2] mean = [1, -2];
    double[4] covariance = [4, 2, double.nan, 5];
    const density = multivariateNormalPDF(mean[], mean[], covarianceView(covariance[].sliced(2, 2)));
    assert(fabs(density - 1 / (8 * double(PI))) < 1e-15);
}

/++
Evaluate the density for one extended-precision observation using a raw covariance or precision matrix.

Params:
    X = Observation vector type with native-word $(D Fp) coefficient width through 512 bits.
    C = Mean vector type with the same element type as X.
    M = Labeled upper or lower covariance or precision matrix type.
    x = Vector of k coordinates.
    mean = Vector of k means.
    metric = Dense k-by-k positive-definite matrix. Only the selected triangle is read.

Returns:
    The density in the observation element type, or one in dimension zero.
    Underflow can give zero and overflow can give positive infinity.
    Nonfinite coordinates or unresolved density cancellation give NaN.
    Evaluation uses O(k^2) GC scratch and guarded arithmetic.

Throws:
    Exception if the selected triangle contains a nonfinite entry or the
    factorization cannot resolve a positive pivot.
+/
Element!X multivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (fpDensityInputs!(X, C, M) && !prepared!(M.form))
{
    import mir.exception: enforce;
    auto result = tryMultivariateNormalPDF(x, mean, metric);
    enforce!"Cholesky factorization failed"(result.failedPivot == 0);
    return result.density;
}

/// Evaluate one observation using the selected triangle of a raw matrix.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    T[2] x = [T(3), T(1)], mean = [T(1), T(0)];
    T[4] raw = [T(4), T(2), T(0), T(5)], lower = [T(2), T(0), T(1), T(2)];
    assert(multivariateNormalPDFFromCovariance(x[], mean[], raw[].sliced(2, 2)) ==
        multivariateNormalPDFFromCovarianceCholesky!(TrianglePolicy.lower)(x[], mean[], lower[].sliced(2, 2)));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;
    alias T = Fp!64;
    alias U = UInt!64;
    T[2] x = [T(5), T(21)], mean = [T(0), T(0)];
    T[4] entries = [T(25), T(105), T(false, long.max, U(1)), T(441)];
    auto matrix = entries[].sliced(2, 2);
    // det = 0 exactly. A rounded LDL pivot alone can have positive sign.
    assertThrown!Exception(multivariateNormalLPDF(x[], mean[], covarianceView(matrix)));
    entries[3].coefficient -= 1;
    assertThrown!Exception(multivariateNormalPDF(x[], mean[], precisionView(matrix)));
    entries[3].coefficient += 2;
    // One ulp above 441, det = 25 * 2^-55. At (5,21) the covariance
    // quadratic is 1 and the precision quadratic is 466^2 + 441 * 2^-55.
    assert(multivariateNormalLPDFFromCovariance(x[], mean[], matrix) == T(false, -60, U(0xf1d3e5719e50b10eUL)));
    assert(multivariateNormalPDFFromCovariance(x[], mean[], matrix) == T(false, -42, U(0xdfab8828fa24fffdUL)));
    assert(multivariateNormalLPDFFromPrecision(x[], mean[], matrix) == T(true, -47, U(0xd41aa51e48133e72UL)));
    assert(multivariateNormalPDFFromPrecision(x[], mean[], matrix) == T(false, -156736, U(0x95f1b9ebc74f6b4cUL)));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;
    import std.math: fabs;
    alias T = Fp!64;
    double[2] x = [3, -1], m = [1, 0];
    double[4] a = [25, 105, 0, 442];
    T[2] fx, fm;
    T[4] fa;
    foreach (i; 0 .. x.length) { fx[i] = T(x[i]); fm[i] = T(m[i]); }
    foreach (i; 0 .. a.length) fa[i] = T(a[i]);
    auto raw = covarianceView(a[].sliced(2, 2));
    auto fp = covarianceView(fa[].sliced(2, 2));
    assert(fabs(multivariateNormalLPDF(x, m, raw) - cast(double)multivariateNormalLPDF(fx, fm, fp)) < 1e-12);
    a[3] = 441;
    fa[3] = T(441);
    assertThrown!Exception(multivariateNormalPDF(x, m, raw));
    assertThrown!Exception(multivariateNormalPDF(fx, fm, fp));

    // This tridiagonal matrix has determinant one (it is the Gram matrix
    // of a unit bidiagonal factor). The last LDL pivot is below 2^-540.
    // Its positivity is beyond the working precision of this elimination.
    enum n = 10;
    T[n * n] entries;
    T[n] zero;
    zero[] = T(0);
    entries[] = T(0);
    foreach (i; 0 .. n - 1)
    {
        entries[n*i + i] = T((1UL << 60) + 1);
        entries[n*i + i + 1] = T(1UL << 30);
    }
    entries[$ - 1] = T(1);
    assertThrown!Exception(multivariateNormalLPDFFromPrecision(zero, zero, entries[].sliced(n, n)));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import std.exception: assertThrown;
    alias T = Fp!128;
    alias U = UInt!128;
    T[3] x = [T(3), T(-2), T(1)], mean = [T(0), T(0), T(0)];
    T[9] a = [T(4), T(0), T(0), T(2), T(10), T(0), T(-2), T(5), T(6)];
    // Congruence by a diagonal with unit determinant preserves the two
    // densities when x is scaled forward (covariance) or backward (precision).
    int[3] shift = [20000, -20000, 0];
    foreach (i; 0 .. 3)
    {
        x[i].exponent += shift[i];
        foreach (j; 0 .. i + 1)
            a[3*i + j].exponent += shift[i] + shift[j];
    }
    auto matrix = a[].sliced(3, 3);
    auto covariance = covarianceView!(TrianglePolicy.lower)(matrix);
    assert(multivariateNormalLPDF(x, mean, covariance) == T(true, -123, U.fromHexString("9047098c442d41798f9a7b15bf8f5cd7")));
    assert(multivariateNormalPDF(x, mean, covariance) == T(false, -154, U.fromHexString("fcbaa2e7014bd80fdee32c4c89754fe6")));
    foreach (i; 0 .. 3) x[i].exponent -= 2 * shift[i];
    auto precision = precisionView!(TrianglePolicy.lower)(matrix);
    assert(multivariateNormalLPDF(x, mean, precision) == T(true, -124, U.fromHexString("df70deb26cfe0cc7b50386f16c31ced0")));
    assert(multivariateNormalPDF(x, mean, precision) == T(false, -148, U.fromHexString("e726493c9ac79304a8e12034d9b88367")));
    auto empty = a[0 .. 0];
    auto zero = covarianceView(empty.sliced(0, 0));
    assert(multivariateNormalPDF(empty, empty, zero) == T(1));
    assert(multivariateNormalLPDF(empty, empty, zero) == T(0));
    x[0] = T(false, long.max, U(1));
    assert(multivariateNormalLPDF(x, mean, precision).isNaN);
    a[3] = x[0];
    assertThrown!Exception(multivariateNormalPDF(x, mean, precision));
}

/++
Evaluate the density for one extended-precision observation using a supplied Cholesky factor.

Params:
    X = Observation vector type with native-word $(D Fp) coefficient width through 512 bits.
    C = Mean vector type with the same element type as X.
    M = Labeled upper or lower covariance or precision Cholesky factor type.
    x = Vector of k coordinates.
    mean = Vector of k means.
    metric = Dense k-by-k factor. Only the selected triangle is read.

Returns:
    The density in the observation element type, or one in dimension zero.
    Underflow can give zero and overflow can give positive infinity. Nonfinite
    inputs in the selected data, nonpositive diagonals, and unresolved cancellation
    give NaN. Evaluation uses O(k) GC scratch and guarded arithmetic.
+/
Element!X multivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (fpDensityInputs!(X, C, M) && prepared!(M.form))
{
    return factorDensity!false(x.asView, mean.asView, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    alias T = Fp!64;
    T[1] x = [T(3)], mean = [T(1)], inverseSD = [T(0.5)];
    assert(multivariateNormalPDF(x, mean, precisionCholeskyView(inverseSD[].sliced(1, 1))) ==
        normalPDF(x[0], mean[0], T(2)));
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    alias T = Fp!64;
    alias U = UInt!64;
    T[3] x = [T(3), T(1), T(7)], mean = [T(1), T(-2), T(3)];
    T[9] entries = [T(2), T(0), T(0), T(1), T(1), T(0), T(-1), T(2), T(1)];
    auto l = entries[].sliced(3, 3);
    // The two PDFs are exp(-3)/(2*(2*pi)^^1.5) and 2*exp(-73)/(2*pi)^^1.5.
    assert(multivariateNormalPDFFromCovarianceCholesky(x, mean, covarianceCholeskyView(l.transposed)) ==
        T(false, -73, U(0xcf2b7f60c99a95d6UL)));
    assert(multivariateNormalPDFFromPrecisionCholesky!(TrianglePolicy.lower)(x, mean, l) ==
        T(false, -172, U(0xd0ce47700ed0ee8aUL)));

    // The first component of U*(1,1,1) is 2^^80 + 1 - 2^^80.
    const large = T(false, 80, U(1));
    entries = [large, T(1), T(true, 80, U(1)), T(0), T(1), T(0), T(0), T(0), T(1)];
    x[] = T(1);
    mean[] = T(0);
    assert(multivariateNormalPDFFromPrecisionCholesky(x, mean, l) ==
        T(false, 10, U(0xe81e2706ff9384b2UL)));

    // The exact first component is A+B-A-B = 0. Losing B in A+B leaves
    // an apparent quadratic rate above the density underflow threshold.
    T a = T(false, 600, U(1)), b = T(false, 40, U(1));
    T ma = a, mb = b;
    ma.sign = mb.sign = true;
    T[16] cancel = [a, b, ma, mb, T(0), T(1), T(0), T(0),
        T(0), T(0), T(1), T(0), T(0), T(0), T(0), T(1)];
    T[4] ones, zeros;
    ones[] = T(1);
    zeros[] = T(0);
    assert(multivariateNormalPDFFromPrecisionCholesky(ones, zeros, cancel[].sliced(4, 4)).isNaN);

    // The 2^^220 solve has an exactly vanishing second residual. Its
    // uncertainty contributes quadratically to the rate; f = exp(-1/18)/(6*pi).
    T[2] zero = [T(0), T(0)], point = [T(1), T(false, 220, U(1))];
    T[4] ill = [T(3), T(0), T(false, 220, U(3)), T(1)];
    assert(multivariateNormalPDFFromCovarianceCholesky!(TrianglePolicy.lower)(
        point, zero, ill[].sliced(2, 2)) == T(false, -68, U(0xcd8e7b1aeb5df972UL)));

    // At A=2^^200, the first component A+1-A is resolved. With middle
    // entry 2^^32 the rate is 2^^63+1 and the PDF rounds to zero. At
    // A=2^^420 the row error still separates log f from that boundary.
    entries[0] = T(false, 200, U(1));
    entries[2] = T(true, 200, U(1));
    assert(multivariateNormalPDFFromPrecisionCholesky(x, mean, l) ==
        T(false, 130, U(0xe81e2706ff9384b2UL)));
    entries[1] = T(false, 32, U(1));
    foreach (e; [200, 420])
    {
        entries[0] = T(false, e, U(1));
        entries[2] = T(true, e, U(1));
        assert(multivariateNormalPDFFromPrecisionCholesky(x, mean, l) == T(0));
    }

    // A fourth diagonal factor raises the log density above the overflow
    // midpoint by hundreds of natural-log units. Its coordinate is zero.
    cancel[0] = T(false, 420, U(1));
    cancel[1] = T(1);
    cancel[2] = T(true, 420, U(1));
    cancel[3] = T(0);
    cancel[15] = T(false, long.max - 1, U(1));
    ones[3] = T(0);
    const overflow = multivariateNormalPDFFromPrecisionCholesky(ones, zeros, cancel[].sliced(4, 4));
    assert(overflow.isInfinity && !overflow.sign);
    // Moving the peak close to overflow while increasing cancellation
    // leaves the rounding boundary inside the estimated interval.
    cancel[0] = T(false, 445, U(1));
    cancel[2] = T(true, 445, U(1));
    cancel[15] = T(false, long.max - 373, U(1));
    assert(multivariateNormalPDFFromPrecisionCholesky(ones, zeros, cancel[].sliced(4, 4)).isNaN);

    // Three exponent-floor scales give an unrepresentably high peak.
    const tiny = T(false, long.min, U(1));
    entries[] = T(0);
    entries[0] = entries[4] = entries[8] = tiny;
    assert(multivariateNormalPDFFromCovarianceCholesky(mean, mean, l).isInfinity);
    assert(multivariateNormalPDFFromCovarianceCholesky(x, mean, l) == T(0));
    auto empty = entries[0 .. 0];
    assert(multivariateNormalPDFFromPrecisionCholesky(empty, empty, empty.sliced(0, 0)) == T(1));
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.bivariate_normal: bivariateNormalPDF, bivariateNormalLPDF;
    import std.math: fabs;
    alias T = Fp!64;
    alias U = UInt!64;
    // L = [[1,0],[3,4]]. The shear maps (1,5) to (1,2) with unit
    // Jacobian, leaving independent marginal standard deviations 1 and 4.
    T[4] entries = [T(1), T(0), T(3), T(4)];
    T[2] x = [T(1), T(5)], mean = [T(0), T(0)], point = [T(1), T(2)], scales = [T(1), T(4)];
    auto factor = covarianceCholeskyView!(TrianglePolicy.lower)(entries[].sliced(2, 2));
    const pdf = multivariateNormalPDF(x, mean, factor);
    assert(pdf == bivariateNormalPDF(point, mean, scales, T(0)));
    assert(multivariateNormalLPDF(x, mean, factor) == bivariateNormalLPDF(point, mean, scales, T(0)));
    double[4] l = [1, 0, 3, 4];
    double[2] xd = [1, 5], md = [0, 0];
    assert(fabs(multivariateNormalPDFFromCovarianceCholesky!(TrianglePolicy.lower)(
        xd, md, l[].sliced(2, 2)) - cast(double)pdf) < 8 * double.epsilon * cast(double)pdf);

    // At the mean with scale 2^^(long.max-1), the density is
    // 4/sqrt(2*pi) exponent-floor units and rounds to two.
    entries[0] = T(false, long.max - 1, U(1));
    auto marginal = covarianceCholeskyView(entries[0 .. 1].sliced(1, 1));
    assert(multivariateNormalPDF(mean[0 .. 1], mean[0 .. 1], marginal) == T(false, long.min, U(2)));

    // At the mean the PDF is d0*d1/(2*pi). Adjacent dyadic d1 values
    // around pi bracket half the smallest subnormal when d0 is one unit.
    entries[] = T(0);
    entries[0] = T(false, long.min, U(1));
    auto diagonal = precisionCholeskyView(entries[].sliced(2, 2));
    entries[3] = T(false, -62, U(0xc90fdaa22168c234UL));
    assert(multivariateNormalPDF(mean, mean, diagonal) == T(0));
    entries[3] = T(false, -62, U(0xc90fdaa22168c235UL));
    assert(multivariateNormalPDF(mean, mean, diagonal) == entries[0]);

    // With d0 equal to the largest finite value, these adjacent d1 values
    // put the density 0.295 and 1.568 ulps above d0, respectively.
    entries[0] = T(false, long.max - 1, U.max);
    entries[3] = T(false, -61, U(0xc90fdaa22168c235UL));
    assert(multivariateNormalPDF(mean, mean, diagonal) == entries[0]);
    entries[3] = T(false, -61, U(0xc90fdaa22168c236UL));
    assert(multivariateNormalPDF(mean, mean, diagonal).isInfinity);
}

version(mir_stat_test_fp_multivariate_normal)
static if (size_t.sizeof == 4)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    alias T = Fp!32;
    T[2] x = [T(1), T(5)], mean = [T(0), T(0)];
    T[4] entries = [T(1), T(0), T(3), T(4)];
    auto factor = covarianceCholeskyView!(TrianglePolicy.lower)(entries[].sliced(2, 2));
    assert(multivariateNormalLPDF(x, mean, factor) == T(true, -30, UInt!32(0xf658d31d)));
    assert(multivariateNormalPDF(x, mean, factor) == T(false, -37, UInt!32(0xae77d56f)));
    x[1] = T(0);
    auto precision = precisionCholeskyView!(TrianglePolicy.lower)(entries[].sliced(2, 2));
    assert(multivariateNormalLPDF(x, mean, precision) == T(true, -32, UInt!32(0xf39aec97)));
    assert(multivariateNormalPDF(x, mean, precision) == T(false, -33, UInt!32(0xc5b2c10c)));
}

version(mir_stat_test_fp_multivariate_normal)
static if (size_t.sizeof == 4)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    alias T = Fp!32;
    T[2] x = [T(1), T(5)], mean = [T(0), T(0)];
    T[4] a = [T(1), T(3), T(0), T(25)];
    auto matrix = a[].sliced(2, 2);
    assert(multivariateNormalLPDFFromCovariance(x, mean, matrix) == T(true, -30, UInt!32(0xf658d31d)));
    x[1] = T(0);
    assert(multivariateNormalPDFFromPrecision(x, mean, matrix) == T(false, -33, UInt!32(0xc5b2c10c)));
}

version(mir_stat_test_slow_numerics)
@safe pure nothrow unittest
{
    import mir.bignum.fixed: UInt;
    import mir.bignum.fp: Fp;
    import mir.ndslice.slice: sliced;
    alias T = Fp!512;
    alias U = UInt!512;
    auto base = U(1) << 511;
    T[2] mean = [T(base), T(0)], x = [T(base + U(1)), T(5)];
    T[4] l = [T(1), T(0), T(3), T(4)];
    auto factor = covarianceCholeskyView!(TrianglePolicy.lower)(l[].sliced(2, 2));
    // Centering adjacent observations gives (1,5). The log density is
    // -5/8-log(8*pi); both coefficients agree at 250 and 350 decimal digits.
    enum logC = U.fromHexString("f658d31d7be28f702f5021cca4060b698851e959c2ef20bdb469dd3764aa87c4" ~
        "847409d026fd19abf4c00945d3a7c2664ec5acc66e427dcffb5f1405444ab30c");
    enum pdfC = U.fromHexString("ae77d56f20ce0c0ec9f271578f7c9d3bf6345a29ea39d1aadaf567354198b1d9" ~
        "3dee7321fac29ed3e40dba2a379de7e59ca2c5115b07008172931ecf14532de9");
    assert(multivariateNormalLPDF(x, mean, factor) == T(true, -510, logC));
    assert(multivariateNormalPDF(x, mean, factor) == T(false, -517, pdfC));
}

/++
Evaluate selected observation vectors with GC-managed result and scratch storage.
The selection forwards to $(LREF multivariateNormalPDFBatch) in one batch.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A GC-managed vector of n densities in selection order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has density one.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.gc, Element!(ObservationColumns!X), 1)
multivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!(X, true) && __traits(compiles,
        multivariateNormalPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return multivariateNormalPDFBatch(columns, mean, metric);
}

/// Each row contains the inlet and chamber readings for one test run.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: PI, fabs, exp;
    double[4] readings = [10, 20, 12, 21], covariance = [4, 2, 2, 5];
    double[2] mean = [10, 20];
    auto rows = readings[].sliced(2, 2);
    auto values = multivariateNormalPDF(rows.byDim!0, mean[], covarianceView(covariance[].sliced(2, 2)));
    const atMean = 1 / (8 * double(PI));
    assert(values.length == 2);
    assert(fabs(values[0] - atMean) < 1e-14);
    assert(fabs(values[1] - (atMean * exp(-0.5))) < 1e-14);
}

// Diagnose a missing label only for otherwise supported arguments.
auto multivariateNormalPDF(X, C, M)(scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalPDF(x, mean, covarianceView(metric))))
{
    static assert(0, "Specify the matrix representation. For covariance, pass covarianceView(metric) " ~
        "or call multivariateNormalPDFFromCovariance(x, mean, metric).");
}

/++
Evaluate the multivariate normal density from a covariance matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k covariance matrix or matching view from $(D covarianceView).
        The selected triangle must be finite and define a positive-definite matrix.

Returns:
    A density in the input element type, or a GC-managed vector of n
    densities in selection order. Zero-dimensional observations have density one.

Throws:
    Exception if matrix factorization fails. For built-in types the matrix is checked even for an empty batch.
    For $(D Fp), failure includes a pivot whose positivity cannot be resolved.
+/
auto multivariateNormalPDFFromCovariance(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalPDF(x, mean, covarianceView!triangle(metric))))
{
    return multivariateNormalPDF(x, mean, covarianceView!triangle(metric));
}

/// ditto
auto multivariateNormalPDFFromCovariance(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.covariance,
        "multivariateNormalPDFFromCovariance expects a covariance matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalPDF(x, mean, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[1] x = [3], mean = [1], entries = [4];
    auto matrix = entries[].sliced(1, 1);
    const expected = normalPDF(3.0, 1.0, 2.0);
    assert(fabs(multivariateNormalPDFFromCovariance(x[], mean[], matrix) - expected) < 1e-14);
    assert(fabs(multivariateNormalPDFFromCovariance(x[], mean[], covarianceView(matrix)) - expected) < 1e-14);
}

/++
Evaluate the multivariate normal density from a precision matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k precision matrix or matching view from $(D precisionView).
        The selected triangle must be finite and define a positive-definite matrix.

Returns:
    A density in the input element type, or a GC-managed vector of n
    densities in selection order. Zero-dimensional observations have density one.

Throws:
    Exception if matrix factorization fails. For built-in types the matrix is checked even for an empty batch.
    For $(D Fp), failure includes a pivot whose positivity cannot be resolved.
+/
auto multivariateNormalPDFFromPrecision(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalPDF(x, mean, precisionView!triangle(metric))))
{
    return multivariateNormalPDF(x, mean, precisionView!triangle(metric));
}

/// ditto
auto multivariateNormalPDFFromPrecision(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.inverseCovariance,
        "multivariateNormalPDFFromPrecision expects a precision matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalPDF(x, mean, metric);
}

/// Select two rows and read the lower triangle of their shared precision matrix.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: fabs, exp, PI;

    double[4] readings = [0, 0, 1, 1], lower = [4, double.nan, 2, 2];
    double[2] mean = [0, 0];
    auto rows = readings[].sliced(2, 2);
    auto matrix = lower[].sliced(2, 2);
    const metric = precisionView!(TrianglePolicy.lower)(matrix);
    auto values = multivariateNormalPDFFromPrecision(rows.byDim!0, mean[], metric);
    auto fromRaw = multivariateNormalPDFFromPrecision!(TrianglePolicy.lower)(rows.byDim!0, mean[], matrix);
    const atMean = 1 / double(PI);
    assert(values == fromRaw && values.length == 2);
    assert(fabs(values[0] - atMean) < 1e-14 && fabs(values[1] - (atMean * exp(-5.0))) < 1e-14);
}

/++
Evaluate the multivariate normal density from a Cholesky factor of the covariance matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k Cholesky factor of the covariance matrix or matching view from $(D covarianceCholeskyView).
        The selected triangle must be finite and the factor must have positive diagonal entries.

Returns:
    A density in the input element type, or a GC-managed vector of n
    densities in selection order. Zero-dimensional observations have density one.
+/
auto multivariateNormalPDFFromCovarianceCholesky(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalPDF(x, mean, covarianceCholeskyView!triangle(metric))))
{
    return multivariateNormalPDF(x, mean, covarianceCholeskyView!triangle(metric));
}

/// ditto
auto multivariateNormalPDFFromCovarianceCholesky(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.covarianceCholesky,
        "multivariateNormalPDFFromCovarianceCholesky expects a Cholesky factor of the covariance matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalPDF(x, mean, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[1] x = [3], mean = [1], entries = [2];
    auto matrix = entries[].sliced(1, 1);
    const expected = normalPDF(3.0, 1.0, 2.0);
    assert(fabs(multivariateNormalPDFFromCovarianceCholesky(x[], mean[], matrix) - expected) < 1e-14);
    assert(fabs(multivariateNormalPDFFromCovarianceCholesky(x[], mean[], covarianceCholeskyView(matrix)) - expected) < 1e-14);
}

/++
Evaluate the multivariate normal density from a Cholesky factor of the precision matrix.

Params:
    triangle = Triangle of the supplied matrix to read, upper by default.
        A labeled input carries its own triangle.
    x = One vector of k finite coordinates or a rectangular selection of n such vectors.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Dense k-by-k Cholesky factor of the precision matrix or matching view from $(D precisionCholeskyView).
        The selected triangle must be finite and the factor must have positive diagonal entries.

Returns:
    A density in the input element type, or a GC-managed vector of n
    densities in selection order. Zero-dimensional observations have density one.
+/
auto multivariateNormalPDFFromPrecisionCholesky(TrianglePolicy triangle = TrianglePolicy.upper, X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalPDF(x, mean, precisionCholeskyView!triangle(metric))))
{
    return multivariateNormalPDF(x, mean, precisionCholeskyView!triangle(metric));
}

/// ditto
auto multivariateNormalPDFFromPrecisionCholesky(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && __traits(compiles, multivariateNormalPDF(x, mean, metric)))
{
    static assert(M.form == CovarianceRepresentation.inverseCovarianceCholesky,
        "multivariateNormalPDFFromPrecisionCholesky expects a Cholesky factor of the precision matrix. Received " ~ M.form.stringof ~ ".");
    return multivariateNormalPDF(x, mean, metric);
}

///
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[1] x = [3], mean = [1], entries = [0.5];
    auto matrix = entries[].sliced(1, 1);
    const expected = normalPDF(3.0, 1.0, 2.0);
    assert(fabs(multivariateNormalPDFFromPrecisionCholesky(x[], mean[], matrix) - expected) < 1e-14);
    assert(fabs(multivariateNormalPDFFromPrecisionCholesky(x[], mean[], precisionCholeskyView(matrix)) - expected) < 1e-14);
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    double[1] x, mean, entry;
    auto matrix = entry[].sliced(1, 1);
    const metric = precisionView!(TrianglePolicy.lower)(matrix);
    static assert(!__traits(compiles, multivariateNormalPDF(x[], mean[], matrix)));
    static assert(!__traits(compiles, multivariateNormalPDF(matrix.byDim!0, mean[], matrix)));
    static assert(!__traits(compiles, multivariateNormalPDFFromCovariance(x[], mean[], metric)));
    static assert(!__traits(compiles, multivariateNormalPDFFromPrecision(x[], mean[], covarianceView(matrix))));
    static assert(!__traits(compiles, multivariateNormalPDFFromPrecisionCholesky(x[], mean[], metric)));
    static assert(!__traits(compiles, multivariateNormalPDFFromCovarianceCholesky(x[], mean[], metric)));
    static assert(!__traits(compiles, multivariateNormalPDFFromPrecision!(TrianglePolicy.upper)(x[], mean[], metric)));
}

/++
Evaluate the multivariate normal density using reference-counted scratch.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Labeled covariance, precision, or Cholesky factor view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must be finite. Raw matrices must be positive definite,
        and supplied factors must have positive diagonal entries.

Returns:
    The probability density at x, in the element type of x.
    A zero-dimensional observation has density one.

Throws:
    Exception if Cholesky factorization of a raw covariance or precision matrix fails.
+/
Element!X rcMultivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && compatible!(X, C, typeof(metric.storage)))
{
    import mir.math.common: exp;
    return exp(rcMultivariateNormalLPDF(x, mean, metric));
}

/// Use a prepared precision factor with reference-counted scratch.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import mir.stat.distribution.normal: normalPDF;
    double[1] x = [3], mean = [1], factor = [0.5];
    const density = rcMultivariateNormalPDF(
        x[], mean[], precisionCholeskyView(factor[].sliced(1, 1)));
    assert(fabs(density - normalPDF(3.0, 1.0, 2.0)) < double.epsilon);
}

/++
Evaluate selected observation vectors with reference-counted result and scratch storage.
The selection forwards to $(LREF rcMultivariateNormalPDFBatch) in one batch.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A reference-counted vector of n densities in selection order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has density one.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.rc, Element!(ObservationColumns!X), 1)
rcMultivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        rcMultivariateNormalPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return rcMultivariateNormalPDFBatch(columns, mean, metric);
}

/// Use reference-counted storage for the selected rows.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], factor = [2];
    auto rows = readings[].sliced(2, 1);
    auto values = rcMultivariateNormalPDF(
        rows.byDim!0, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/++
Evaluate the multivariate normal density using a caller-selected allocator.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Labeled covariance, precision, or Cholesky factor view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must be finite. Raw matrices must be positive definite,
        and supplied factors must have positive diagonal entries.
    allocator = Allocator for scratch storage, which is released on return or exception.

Returns:
    The probability density at x, in the element type of x.
    A zero-dimensional observation has density one.

Throws:
    Exception if Cholesky factorization of a raw covariance or precision matrix fails.
+/
Element!X makeMultivariateNormalPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && compatible!(X, C, typeof(metric.storage)))
{
    import mir.math.common: exp;
    return exp(makeMultivariateNormalLPDF(allocator, x, mean, metric));
}

/// Use a custom allocator for a prepared covariance factor.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import std.experimental.allocator.mallocator: Mallocator;
    import mir.stat.distribution.normal: normalPDF;
    float[1] x = [2], mean = [0], factor = [2];
    const density = makeMultivariateNormalPDF(
        Mallocator.instance, x[], mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    static assert(is(typeof(density) == const(float)));
    assert(fabs(density - normalPDF(2f, 0f, 2f)) < float.epsilon);
}

/++
Evaluate selected observation vectors with custom-allocated result and scratch storage.
The selection forwards to $(LREF makeMultivariateNormalPDFBatch) in one batch.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A custom-allocated vector of n densities in selection order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has density one. Release the returned
    vector's field with the supplied allocator.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.custom, Element!(ObservationColumns!X), 1)
makeMultivariateNormalPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        makeMultivariateNormalPDFBatch(allocator, ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return makeMultivariateNormalPDFBatch(allocator, columns, mean, metric);
}

/// Dispose of the custom result after evaluating the selected rows.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalPDF;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], factor = [2];
    auto rows = readings[].sliced(2, 1);
    auto values = makeMultivariateNormalPDF(
        Mallocator.instance, rows.byDim!0, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    scope(exit) Mallocator.instance.dispose(values.field);
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/++
Evaluate the density from a prepared factor using caller-owned scratch.
The elements of work must be disjoint from each other and from all inputs.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    factor = Labeled dense k-by-k Cholesky factor of the covariance or precision matrix,
        with the same element type as x. The selected triangle must be finite
        and its diagonal entries positive.
    work = Writable vector of k elements of the same type as x for the centered
        and transformed observation.

Returns:
    The probability density at x, in the element type of x.
    A zero-dimensional observation has density one.
+/
Element!X multivariateNormalPDFWithWorkspace(X, C, M, W)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor, scope auto ref W work)
    if (isCovarianceMetric!M && prepared!(M.form) && compatible!(X, C, typeof(factor.storage)) &&
        vector!W && is(Element!X == Element!W))
{
    import mir.math.common: exp;
    return exp(multivariateNormalLPDFWithWorkspace(x, mean, factor, work));
}

/// Supply scratch for a lower covariance factor.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import mir.stat.distribution.normal: normalPDF;
    double[2] x = [2, 7], mean = [0, 0], work;
    double[4] factor = [2, double.nan, 1, 3];
    const density = multivariateNormalPDFWithWorkspace(x[], mean[],
        covarianceCholeskyView!(TrianglePolicy.lower)(factor[].sliced(2, 2)), work[]);
    assert(fabs(density - normalPDF(1.0) * normalPDF(2.0) / 6) < 1e-15);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[2] x = [0, 0], mean = [0, 0], work;
    double[4] data = [1e-200, 0, double.nan, 1e-200];
    assert(multivariateNormalPDFWithWorkspace(x[], mean[],
        covarianceCholeskyView(data[].sliced(2, 2)), work[]) == double.infinity);
    x[0] = 0x1p512;
    data[0] = 1;
    assert(multivariateNormalPDFWithWorkspace(x[0 .. 1], mean[0 .. 1],
        covarianceCholeskyView(data[0 .. 1].sliced(1, 1)), work[0 .. 1]) == 0);
    assert(multivariateNormalPDFWithWorkspace(x[0 .. 0], mean[0 .. 0],
        covarianceCholeskyView(data[0 .. 0].sliced(0, 0)), work[0 .. 0]) == 1);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;

    // A finite density even though the normalization alone exceeds double.max.
    enum scale = 0x1p-550;
    double[2] x = [39 * scale, 0], mean = [0, 0], work;
    double[4] factor = [scale, 0, double.nan, scale];
    const density = multivariateNormalPDFWithWorkspace(x[], mean[],
        covarianceCholeskyView(factor[].sliced(2, 2)), work[]);
    // 2^1100 * exp(-39^2 / 2) / (2 * pi), evaluated at 70 decimal digits.
    enum expected = 1.1320402656725539;
    assert(fabs(density / expected - 1) < 2e-13);
}

/++
Factor a raw covariance or precision matrix and evaluate the density.
Both scratch buffers must have nonoverlapping elements and be disjoint from
one another and from all inputs.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Labeled covariance or precision view of a dense, positive-definite k-by-k matrix of the same element type as x
        with finite entries in the selected triangle.
    work = Writable vector of k elements of the same type as x for the centered
        and transformed observation.
    factorWork = Writable matrix of the same shape and element type as metric.
        On success its selected triangle holds the Cholesky factor.

Returns:
    The probability density at x, in the element type of x.
    A zero-dimensional observation has density one.

Throws:
    Exception if Cholesky factorization fails. In that case factorWork may
    contain a partial factorization.
+/
Element!X multivariateNormalPDFWithWorkspace(X, C, M, W, F)(scope auto ref X x, scope auto ref C mean,
    scope auto ref M metric, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)) &&
        vector!W && matrix!F && is(Element!X == Element!W) && is(Element!X == Element!F))
{
    import mir.math.common: exp;
    return exp(multivariateNormalLPDFWithWorkspace(x, mean, metric, work, factorWork));
}

/// Evaluate a raw precision matrix using caller-owned scratch.
version(mir_stat_test_multivariate_normal)
@safe pure @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import mir.stat.distribution.normal: normalPDF;
    double[1] x = [3], mean = [1], precision = [0.25], work, factor;
    const density = multivariateNormalPDFWithWorkspace(
        x[], mean[], precisionView(precision[].sliced(1, 1)), work[], factor[].sliced(1, 1));
    assert(fabs(density - normalPDF(3.0, 1.0, 2.0)) < double.epsilon);
}

/++
Evaluate selected rows or columns using a prepared Cholesky factor.
Select observation and scratch axes independently. Both selections are forwarded
as column views without copying. Writable elements must be disjoint from one
another and from all inputs.

Params:
    x = Rectangular selection of n observations of k finite coordinates, made with
        byDim or alongDim. For example, rows.byDim!0 selects rows.
    mean = Vector of k finite means. All buffers share the observation element type.
    factor = Labeled dense k-by-k factor with finite selected triangle and positive diagonal.
    result = Writable vector of n densities in selection order.
    work = Writable selection of n scratch vectors of length k.

Returns:
    void. Writes one density per selected observation.
+/
void multivariateNormalPDFWithWorkspace(X, C, M, R, W)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor,
    scope auto ref R result, scope auto ref W work)
    if (isCovarianceMetric!M && isObservationSelection!X && isObservationSelection!W && __traits(compiles,
        multivariateNormalPDFBatchWithWorkspace(
            ObservationColumns!X.init, mean, factor, result, ObservationColumns!W.init)))
{
    auto columns = observationColumns(x);
    auto scratch = observationColumns(work);
    multivariateNormalPDFBatchWithWorkspace(columns, mean, factor, result, scratch);
}

/// Select two row observations and use one precision factor for both.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[2] data = [1, 3], values, scratch;
    double[1] mean = [1], factor = [0.5];
    auto rows = data[].sliced(2, 1);
    auto workRows = scratch[].sliced(2, 1);
    multivariateNormalPDFWithWorkspace(
        rows.byDim!0, mean[], precisionCholeskyView(factor[].sliced(1, 1)), values[], workRows.byDim!0);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalPDF(data[j], 1.0, 2.0)) < 1e-14);
}

/++
Result of evaluating a density from a raw covariance or precision matrix.
Check `failedPivot` first. If it is zero, use `density`.
For an empty observation the density is one and the pivot is zero.

Params:
    T = Floating-point element type of the observation.
+/
struct MultivariateNormalPDFResult(T)
{
    /// Density in the input element type, or NaN on factorization failure.
    T density;
    /++
    Zero when Cholesky factorization succeeds. A value from 1 through the
    matrix dimension identifies the position where it reports numerical
    failure. For example, `failedPivot == 2` identifies the second
    diagonal position, which has index 1 in a D matrix.

    A pivot is the diagonal value after accounting for earlier factor
    entries. It must be positive before taking its square root. Singular
    or indefinite matrices can fail this check. A nonfinite value computed
    during factorization can also cause failure.
    +/
    size_t failedPivot;
}

private MultivariateNormalPDFResult!T densityResult(T)(MultivariateNormalLPDFResult!T outcome)
{
    import mir.math.common: exp;
    if (outcome.failedPivot)
        return MultivariateNormalPDFResult!T(T.nan, outcome.failedPivot);
    return MultivariateNormalPDFResult!T(exp(outcome.logDensity), 0);
}

/++
Evaluate the density using caller-owned scratch and report Cholesky failure.
With ordinary floating-point slices for inputs and scratch, the call is `nothrow @nogc`.
Each workspace must have nonoverlapping elements and be disjoint from the
other workspace and from all inputs.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x and finite
        entries in the selected triangle.
    work = Writable scratch vector of k elements of the same type as x.
    factorWork = Writable matrix of the same shape and element type as metric.
        On success its selected triangle holds the factor. On failure it may
        contain a partial factorization.

Returns:
    A $(LREF MultivariateNormalPDFResult). On success, `failedPivot == 0`
    and `density` is the density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `density` is NaN. In zero dimensions the density is one and the pivot is zero.
+/
MultivariateNormalPDFResult!(Element!X) tryMultivariateNormalPDFWithWorkspace(X, C, M, W, F)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric,
    scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)) &&
        vector!W && matrix!F && is(Element!X == Element!W) && is(Element!X == Element!F))
{
    return densityResult(tryMultivariateNormalLPDFWithWorkspace(x, mean, metric, work, factorWork));
}

/// A one-dimensional precision of one quarter gives a standard deviation of two.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    float[1] x = [3], mean = [1], precision = [0.25f], work, factor;
    const result = tryMultivariateNormalPDFWithWorkspace(
        x[], mean[], precisionView(precision[].sliced(1, 1)), work[], factor[].sliced(1, 1));
    static assert(is(typeof(result.density) == const(float)));
    assert(result.failedPivot == 0);
    assert(fabs(result.density - normalPDF(3f, 1f, 2f)) < 4 * float.epsilon);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    double[1] x = [0x1p512], mean = [0], covariance = [1], work, factor;
    auto metric = covarianceView(covariance[].sliced(1, 1));
    auto buffer = factor[].sliced(1, 1);
    const tail = tryMultivariateNormalPDFWithWorkspace(x[], mean[], metric, work[], buffer);
    assert(tail.failedPivot == 0 && tail.density == 0);
    covariance[0] = 0;
    const singular = tryMultivariateNormalPDFWithWorkspace(x[], mean[], metric, work[], buffer);
    assert(singular.failedPivot == 1 && isNaN(singular.density));
    double[] empty;
    const zeroDim = tryMultivariateNormalPDFWithWorkspace(empty, empty,
        covarianceView(empty.sliced(0, 0)), empty, empty.sliced(0, 0));
    assert(zeroDim.failedPivot == 0 && zeroDim.density == 1);
}

/++
Evaluate selected rows or columns using one shared covariance or precision matrix.
Select observation and scratch axes independently. Both selections are forwarded
as column views without copying. Writable elements must be disjoint from one
another and from all inputs.

Params:
    x = Rectangular selection of n observations of k finite coordinates, made with
        byDim or alongDim. For example, rows.byDim!0 selects rows.
    mean = Vector of k finite means. All buffers share the observation element type.
    metric = Raw covariance or precision view of a dense k-by-k matrix with finite selected triangle.
    result = Writable vector of n densities in selection order.
    work = Writable selection of n scratch vectors of length k.
    factorWork = Writable k-by-k factor workspace. May contain a partial factor on failure.

Returns:
    Zero on success or the one-based failed pivot. Failure leaves result untouched.
+/
size_t tryMultivariateNormalPDFWithWorkspace(X, C, M, R, W, F)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric,
    scope auto ref R result, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && isObservationSelection!X && isObservationSelection!W && __traits(compiles,
        tryMultivariateNormalPDFBatchWithWorkspace(
            ObservationColumns!X.init, mean, metric, result, ObservationColumns!W.init, factorWork)))
{
    auto columns = observationColumns(x);
    auto scratch = observationColumns(work);
    return tryMultivariateNormalPDFBatchWithWorkspace(columns, mean, metric, result, scratch, factorWork);
}

/// Evaluate the inlet and chamber temperatures for three test runs.
/// Each row contains the first two readings in the module's temperature example.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: PI, fabs, exp;
    double[6] data = [10, 20, 12, 21, 10, 24], scratch;
    double[2] mean = [10, 20];
    double[4] covariance = [4, 2, 2, 5], factor;
    double[3] densities;
    auto rows = data[].sliced(3, 2);
    auto workRows = scratch[].sliced(3, 2);
    const pivot = tryMultivariateNormalPDFWithWorkspace(rows.byDim!0, mean[],
        covarianceView(covariance[].sliced(2, 2)), densities[], workRows.byDim!0, factor[].sliced(2, 2));
    assert(pivot == 0);
    // The first run is at the mean. The covariance determinant is 16.
    const atMean = 1 / (8 * double(PI));
    assert(fabs(densities[0] - atMean) < 1e-14);
    // The second run's [12, 21] centers to [2, 1] and transforms to [1, 0].
    assert(fabs(densities[1] - (atMean * exp(-0.5))) < 1e-14);
    // The third run's transformed row is [0, 2].
    assert(fabs(densities[2] - (atMean * exp(-2.0))) < 1e-14);
}

/++
Evaluate one observation per column with GC-managed result and scratch storage.
A raw metric is factored once. All observations share the same mean and log determinant.

Params:
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A GC-managed vector of n densities in column order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has density one.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.gc, Element!X, 1)
multivariateNormalPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M &&
        (batchInputs!(X, C, typeof(metric.storage)) || fpDensityInputs!(X, C, M, 2)))
{
    static if (fpDensityInputs!(X, C, M, 2))
    {
        import mir.ndslice.slice: sliced;
        static if (prepared!(M.form))
            return factorDensity!(false, true)(x.asView, mean.asView, metric).sliced;
        else
        {
            import mir.exception: enforce;
            auto result = tryMultivariateNormalPDFBatch(x, mean, metric);
            enforce!"Cholesky factorization failed"(result.failedPivot == 0);
            return result.densities;
        }
    }
    else
    {
        auto values = multivariateNormalLPDFBatch(x, mean, metric);
        exponentiateLogDensities(values);
        return values;
    }
}

/// Evaluate two columns with a shared raw precision.
version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], precision = [0.25];
    auto columns = readings[].sliced(1, 2);
    auto values = multivariateNormalPDFBatch(
        columns, mean[], precisionView(precision[].sliced(1, 1)));
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

// Diagnose a missing label only for otherwise supported batch arguments.
auto multivariateNormalPDFBatch(X, C, M)(scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if ((matrix!M || fpArray!(M, 2)) && __traits(compiles, multivariateNormalPDFBatch(x, mean, covarianceView(metric))))
{
    static assert(0, "Specify the matrix representation. For covariance, call " ~
        "multivariateNormalPDFBatch(x, mean, covarianceView(metric)).");
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;

    double[2] readings;
    double[1] mean, storage;
    auto columns = readings[].sliced(1, 2);
    auto metric = storage[].sliced(1, 1);
    static assert(!__traits(compiles, multivariateNormalPDFBatch(columns, mean[], metric)));
    static assert(__traits(compiles, multivariateNormalPDFBatch(columns, mean[], covarianceView(metric))));
}

version(mir_stat_test_multivariate_normal)
@safe pure unittest
{
    import mir.bignum.fp: Fp;
    import mir.bignum.fixed: UInt;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.exception: assertThrown;
    alias T = Fp!64;
    T[4] x = [T(5), T(21), T(0), T(0)], a = [T(25), T(105), T(0), T(441)];
    T[2] m = [T(0), T(0)];
    auto rows = x[].sliced(2, 2);
    auto matrix = a[].sliced(2, 2);
    auto raw = precisionView(matrix);
    auto empty = x[0 .. 0].sliced(2, 0);
    assert(tryMultivariateNormalPDFBatch(empty, m, raw).failedPivot == 2);
    assertThrown!Exception(multivariateNormalLPDFBatch(empty, m, raw));
    a[3].coefficient += 1;
    auto p = tryMultivariateNormalPDF(rows.byDim!0, m, raw);
    assert(p.failedPivot == 0 && p.densities.length == 2);
    assert(p.densities[0] == T(false, -156736, UInt!64(0x95f1b9ebc74f6b4cUL)));
    auto lp = multivariateNormalLPDF(rows.byDim!0, m, raw);
    foreach (i; 0 .. rows.length)
        assert(lp[i] == multivariateNormalLPDF(rows[i], m, raw));
    auto factor = covarianceCholeskyView(matrix);
    auto dens = multivariateNormalPDFBatch(rows, m, factor);
    foreach (j; 0 .. dens.length)
        assert(dens[j] == multivariateNormalPDF(rows[0 .. $, j], m, factor));
    auto logs = multivariateNormalLPDFBatch(rows, m, precisionCholeskyView(matrix));
    assert(logs[1] == multivariateNormalLPDF(rows[0 .. $, 1], m, precisionCholeskyView(matrix)));
    auto covariance = covarianceView(matrix);
    assert(tryMultivariateNormalLPDF(rows.byDim!1, m, covariance).failedPivot == 0);
    x[0] = T(false, long.max, UInt!64(1));
    auto mixed = multivariateNormalPDF(rows.byDim!0, m, covariance);
    assert(mixed[0].isNaN && mixed[1] == multivariateNormalPDF(rows[1], m, covariance));
    auto zero = covarianceView(x[0 .. 0].sliced(0, 0));
    auto units = multivariateNormalPDFBatch(x[0 .. 0].sliced(0, 2), m[0 .. 0], zero);
    assert(units.length == 2 && units[0] == T(1) && units[1] == T(1));
    auto identity = precisionCholeskyView(x[0 .. 0].sliced(0, 0));
    auto zeroLogs = multivariateNormalLPDFBatch(x[0 .. 0].sliced(0, 2), m[0 .. 0], identity);
    assert(zeroLogs.length == 2 && zeroLogs[1] == T(0));
    a[0] = T(0);
    auto invalid = multivariateNormalPDFBatch(rows, m, factor);
    assert(invalid[0].isNaN && invalid[1].isNaN);
    a[0] = T(1);
    a[1] = T(false, long.max, UInt!64(1));
    auto bad = tryMultivariateNormalLPDFBatch(rows, m, covariance);
    assert(bad.failedPivot == 2 && bad.logDensities.length == 0);
    a[0] = T(-1);
    auto earlier = tryMultivariateNormalPDFBatch(empty, m, raw);
    assert(earlier.failedPivot == 1 && earlier.densities.length == 0);
}

/++
Evaluate one observation per column with reference-counted result and scratch storage.
A raw metric is factored once. All observations share the same mean and log determinant.

Params:
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A reference-counted vector of n densities in column order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has density one.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.rc, Element!X, 1)
rcMultivariateNormalPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && batchInputs!(X, C, typeof(metric.storage)))
{
    auto values = rcMultivariateNormalLPDFBatch(x, mean, metric);
    exponentiateLogDensities(values);
    return values;
}

/// Evaluate two observations using an upper Cholesky factor of the precision matrix.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: PI, fabs, exp;

    // The columns are [10, 20] (the mean) and [11, 21].
    double[4] readings = [10, 11, 20, 21];
    double[2] mean = [10, 20];
    auto columns = readings[].sliced(2, 2);

    // The precision is P = U.transpose * U, with U = [[2, 1], [0, 1]].
    double[4] upper = [2, 1, 0, 1], precision = [4, 2, 2, 2];
    auto values = rcMultivariateNormalPDFBatch(
        columns, mean[], precisionCholeskyView(upper[].sliced(2, 2)));
    auto raw = tryRcMultivariateNormalPDFBatch(
        columns, mean[], precisionView(precision[].sliced(2, 2)));
    assert(raw.failedPivot == 0);
    assert(values.length == 2 && raw.densities.length == 2);

    // det(P) = 4. For the second observation, U * [1, 1] = [3, 1],
    // so the density is its value at the mean times exp(-5).
    const atMean = 1 / double(PI);
    assert(fabs(values[0] - atMean) < 1e-14);
    assert(fabs(values[1] - (atMean * exp(-5.0))) < 1e-14);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - raw.densities[j]) < 1e-14);
}

/++
Evaluate one observation per column with custom-allocated result and scratch storage.
A raw metric is factored once. All observations share the same mean and log determinant.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Labeled dense k-by-k covariance, precision, or Cholesky factor of either,
        with the same element type as x and finite selected triangle. Raw
        matrices must be positive definite and factors must have positive diagonals.

Returns:
    A custom-allocated vector of n densities in column order, in
    the element type of x. An empty batch gives an empty vector. Each
    zero-dimensional observation has density one. Release the returned
    vector's field with the supplied allocator.

Throws:
    Exception if factorization of a raw metric fails, including for an empty batch.
+/
AllocatedSlice!(Allocation.custom, Element!X, 1)
makeMultivariateNormalPDFBatch(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && batchInputs!(X, C, typeof(metric.storage)))
{
    auto values = makeMultivariateNormalLPDFBatch(allocator, x, mean, metric);
    exponentiateLogDensities(values);
    return values;
}

/// Allocate the column results with Mallocator.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    double[2] readings = [10, 14];
    double[1] mean = [10], factor = [2];
    auto columns = readings[].sliced(1, 2);
    auto values = makeMultivariateNormalPDFBatch(
        Mallocator.instance, columns, mean[], covarianceCholeskyView(factor[].sliced(1, 1)));
    scope(exit) Mallocator.instance.dispose(values.field);
    assert(values.length == 2);
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/++
Outcome of batch evaluation with a raw covariance or precision matrix.

Params:
    V = Vector type for the chosen allocation strategy.
+/
struct MultivariateNormalPDFBatchResult(V)
{
    /// One density per observation on success. Empty on factorization failure.
    V densities;
    /// Zero on success, including an empty batch. A positive value is the one-based
    /// Cholesky step at which the selected matrix failed the positive-definiteness check.
    size_t failedPivot;
}

/++
Evaluate one density per observation column and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Dense k-by-n matrix of finite observations, one observation per column.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFBatchResult). On success, failedPivot is zero
    and densities is a GC-managed vector of n densities
    in column order. Each zero-dimensional observation has density one.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and densities is empty.
+/
MultivariateNormalPDFBatchResult!(AllocatedSlice!(Allocation.gc, Element!X, 1))
tryMultivariateNormalPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) &&
        (batchInputs!(X, C, typeof(metric.storage)) || fpDensityInputs!(X, C, M, 2)))
{
    static if (fpDensityInputs!(X, C, M, 2))
    {
        import mir.ndslice.slice: sliced;
        typeof(return) result;
        auto values = rawDensity!(false, true)(x.asView, mean.asView, metric, result.failedPivot);
        result.densities = values.sliced;
        return result;
    }
    else
    {
        auto outcome = tryMultivariateNormalLPDFBatch(x, mean, metric);
        return densityBatchResult(outcome);
    }
}

/// A singular covariance has no batch densities. The pivot identifies the failed step.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [0];
    auto columns = data[].sliced(1, 2);
    auto result = tryMultivariateNormalPDFBatch(columns, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 1);
    assert(result.densities.length == 0);
}

/++
Evaluate one density per observation column and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Dense k-by-n matrix of finite observations, one observation per column.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFBatchResult). On success, failedPivot is zero
    and densities is a reference-counted vector of n densities
    in column order. Each zero-dimensional observation has density one.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and densities is empty.
+/
MultivariateNormalPDFBatchResult!(AllocatedSlice!(Allocation.rc, Element!X, 1))
tryRcMultivariateNormalPDFBatch(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && batchInputs!(X, C, typeof(metric.storage)))
{
    auto outcome = tryRcMultivariateNormalLPDFBatch(x, mean, metric);
    return densityBatchResult(outcome);
}

/// Evaluate two columns and check whether factorization succeeded.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto columns = data[].sliced(1, 2);
    auto result = tryRcMultivariateNormalPDFBatch(columns, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    assert(result.densities.length == 2);
    assert(result.densities[0] > result.densities[1]);
}

// The copied RC result owns the densities after the original leaves scope.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;

    static auto retainedResult()
    {
        double[2] x = [1, 3];
        double[1] mean = [1], covariance = [4];
        auto original = tryRcMultivariateNormalPDFBatch(x[].sliced(1, 2), mean[],
            covarianceView(covariance[].sliced(1, 1)));
        auto copy = original;
        assert(copy.densities.length == original.densities.length);
        return copy;
    }

    auto retained = retainedResult();
    assert(retained.failedPivot == 0 && retained.densities.length == 2);
    assert(fabs(retained.densities[0] - normalPDF(1.0, 1.0, 2.0)) < double.epsilon);
    assert(fabs(retained.densities[1] - normalPDF(3.0, 1.0, 2.0)) < double.epsilon);
}

/++
Evaluate one density per observation column and report a failed Cholesky step.
The observations share a single factorization.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Dense k-by-n matrix of finite observations, one observation per column.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFBatchResult). On success, failedPivot is zero
    and densities is a custom-allocated vector of n densities
    in column order. Each zero-dimensional observation has density one.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and densities is empty. Release the successful result with
    allocator.dispose(result.densities.field).
+/
MultivariateNormalPDFBatchResult!(AllocatedSlice!(Allocation.custom, Element!X, 1))
tryMakeMultivariateNormalPDFBatch(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && batchInputs!(X, C, typeof(metric.storage)))
{
    auto outcome = tryMakeMultivariateNormalLPDFBatch(allocator, x, mean, metric);
    return densityBatchResult(outcome);
}

/// Evaluate two columns and check whether factorization succeeded.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto columns = data[].sliced(1, 2);
    auto result = tryMakeMultivariateNormalPDFBatch(Mallocator.instance, columns, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    scope(exit) Mallocator.instance.dispose(result.densities.field);
    assert(result.densities.length == 2);
    assert(result.densities[0] > result.densities[1]);
}

/++
Evaluate the density using GC-managed scratch and report Cholesky failure.
With ordinary floating-point slices, the call is `nothrow`.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFResult). On success, `failedPivot == 0`
    and `density` is the density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `density` is NaN. In zero dimensions the density is one and the pivot is zero.
+/
MultivariateNormalPDFResult!(Element!X) tryMultivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && (compatible!(X, C, typeof(metric.storage)) || fpDensityInputs!(X, C, M)))
{
    static if (fpDensityInputs!(X, C, M))
    {
        typeof(return) result;
        result.density = rawDensity!false(x.asView, mean.asView, metric, result.failedPivot);
        return result;
    }
    else
    {
        return densityResult(tryMultivariateNormalLPDF(x, mean, metric));
    }
}

/// The first diagonal gives a factor entry of 2. The second pivot is 1 - (2/2) * (2/2) = 0.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    double[2] x = [1, 2], mean = [0, 0];
    double[4] covariance = [4, 2, double.nan, 1];
    const result = tryMultivariateNormalPDF(x[], mean[], covarianceView(covariance[].sliced(2, 2)));
    assert(result.failedPivot == 2 && isNaN(result.density));
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.bignum.fp: Fp;
    import mir.bignum.fixed: UInt;
    import mir.ndslice.slice: sliced;
    alias T = Fp!64;
    T[2] x = [T(1), T(2)], mean = [T(0), T(0)];
    T[4] a = [T(4), T(2), T(0), T(1)];
    auto metric = precisionView(a[].sliced(2, 2));
    auto result = tryMultivariateNormalPDF(x, mean, metric);
    assert(result.failedPivot == 2 && result.density.isNaN);
    a[3] = T(5);
    x[0] = T(false, long.max, UInt!64(1));
    result = tryMultivariateNormalPDF(x, mean, metric);
    assert(result.failedPivot == 0 && result.density.isNaN);
}

/++
Evaluate one density per selected observation and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFBatchResult). On success, failedPivot is zero
    and densities is a GC-managed vector of n densities
    in selection order. Each zero-dimensional observation has density one.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and densities is empty.
+/
MultivariateNormalPDFBatchResult!(AllocatedSlice!(Allocation.gc, Element!(ObservationColumns!X), 1))
tryMultivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!(X, true) && __traits(compiles,
        tryMultivariateNormalPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return tryMultivariateNormalPDFBatch(columns, mean, metric);
}

/// Check the pivot before using the densities for the selected rows.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto rows = data[].sliced(2, 1);
    auto result = tryMultivariateNormalPDF(rows.byDim!0, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    assert(result.densities.length == 2);
    assert(result.densities[0] > result.densities[1]);
}

/++
Evaluate the density using reference-counted scratch and report Cholesky failure.
With ordinary floating-point slices, the call is `nothrow @nogc`.

Params:
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFResult). On success, `failedPivot == 0`
    and `density` is the density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `density` is NaN. In zero dimensions the density is one and the pivot is zero.
+/
MultivariateNormalPDFResult!(Element!X) tryRcMultivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)))
{
    return densityResult(tryRcMultivariateNormalLPDF(x, mean, metric));
}

/// Evaluate a raw covariance using reference-counted scratch.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs, isNaN;

    double[1] x = [3], mean = [1], covariance = [4];
    auto metric = covariance[].sliced(1, 1);
    const result = tryRcMultivariateNormalPDF(x[], mean[], covarianceView(metric));
    assert(result.failedPivot == 0);
    assert(fabs(result.density - normalPDF(3.0, 1.0, 2.0)) < 1e-14);

    metric[0, 0] = 0;
    const singular = tryRcMultivariateNormalPDF(x[], mean[], covarianceView(metric));
    assert(singular.failedPivot == 1 && isNaN(singular.density));
}

/++
Evaluate one density per selected observation and report a failed Cholesky step.
The observations share a single factorization.

Params:
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFBatchResult). On success, failedPivot is zero
    and densities is a reference-counted vector of n densities
    in selection order. Each zero-dimensional observation has density one.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and densities is empty.
+/
MultivariateNormalPDFBatchResult!(AllocatedSlice!(Allocation.rc, Element!(ObservationColumns!X), 1))
tryRcMultivariateNormalPDF(X, C, M)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        tryRcMultivariateNormalPDFBatch(ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return tryRcMultivariateNormalPDFBatch(columns, mean, metric);
}

/// Evaluate selected rows with raw precision. A precision of 0.25 gives a standard deviation of 2.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;

    double[2] readings = [10, 14];
    double[1] mean = [10], precision = [0.25];
    auto rows = readings[].sliced(2, 1);
    auto result = tryRcMultivariateNormalPDF(
        rows.byDim!0, mean[], precisionView(precision[].sliced(1, 1)));
    assert(result.failedPivot == 0 && result.densities.length == 2);
    foreach (j; 0 .. readings.length)
        assert(fabs(result.densities[j] - normalPDF(readings[j], 10.0, 2.0)) < 1e-14);
}

/++
Evaluate the density using a caller-selected scratch allocator and report Cholesky failure.
The call is `nothrow @nogc` with ordinary floating-point slices and
`Mallocator`. With other allocators or iterators, the inferred attributes depend
on their operations.

Params:
    allocator = Allocator used to obtain and release temporary storage.
    x = Observation vector of k finite floating-point coordinates.
    mean = Vector of k finite means with the same element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with the same element type as x. The selected
        triangle must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFResult). On success, `failedPivot == 0`
    and `density` is the density at `x`. On factorization
    failure, `failedPivot` identifies the failed step (counting from 1)
    and `density` is NaN. In zero dimensions the density is one and the pivot is zero.
+/
MultivariateNormalPDFResult!(Element!X) tryMakeMultivariateNormalPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && !prepared!(M.form) && compatible!(X, C, typeof(metric.storage)))
{
    return densityResult(tryMakeMultivariateNormalLPDF(allocator, x, mean, metric));
}

/// Evaluate a raw precision using Mallocator for scratch.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs, isNaN;

    double[1] x = [3], mean = [1], precision = [0.25];
    auto metric = precision[].sliced(1, 1);
    const result = tryMakeMultivariateNormalPDF(Mallocator.instance, x[], mean[], precisionView(metric));
    assert(result.failedPivot == 0);
    assert(fabs(result.density - normalPDF(3.0, 1.0, 2.0)) < 1e-14);

    metric[0, 0] = 0;
    const singular = tryMakeMultivariateNormalPDF(Mallocator.instance, x[], mean[], precisionView(metric));
    assert(singular.failedPivot == 1 && isNaN(singular.density));
}

/++
Evaluate one density per selected observation and report a failed Cholesky step.
The observations share a single factorization.

Params:
    allocator = Allocator for the result and temporary storage.
    x = Rectangular selection of n observations with k finite coordinates each.
        Select rows with byDim!0 or alongDim!1, or columns with byDim!1 or alongDim!0.
    mean = Vector of k finite means with the same floating-point element type as x.
    metric = Raw covariance or precision view of a dense k-by-k matrix of the same element type. The selected triangle
        must contain finite entries and defines the symmetric matrix.

Returns:
    A $(LREF MultivariateNormalPDFBatchResult). On success, failedPivot is zero
    and densities is a custom-allocated vector of n densities
    in selection order. Each zero-dimensional observation has density one.
    On factorization failure, even for an empty batch, failedPivot is the one-based
    failed step and densities is empty. Release the successful result with
    allocator.dispose(result.densities.field).
+/
MultivariateNormalPDFBatchResult!(AllocatedSlice!(Allocation.custom, Element!(ObservationColumns!X), 1))
tryMakeMultivariateNormalPDF(A, X, C, M)(
    auto ref A allocator, scope auto ref X x, scope auto ref C mean, scope auto ref M metric)
    if (isCovarianceMetric!M && isObservationSelection!X && __traits(compiles,
        tryMakeMultivariateNormalPDFBatch(allocator, ObservationColumns!X.init, mean, metric)))
{
    auto columns = observationColumns(x);
    return tryMakeMultivariateNormalPDFBatch(allocator, columns, mean, metric);
}

/// Check the pivot before using the densities for the selected rows.
version(mir_stat_test_multivariate_normal)
@system nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    double[2] data = [10, 14];
    double[1] mean = [10], covariance = [4];
    auto rows = data[].sliced(2, 1);
    auto result = tryMakeMultivariateNormalPDF(Mallocator.instance, rows.byDim!0, mean[], covarianceView(covariance[].sliced(1, 1)));
    assert(result.failedPivot == 0);
    scope(exit) Mallocator.instance.dispose(result.densities.field);
    assert(result.densities.length == 2);
    assert(result.densities[0] > result.densities[1]);
}

/++
Write one density per observation column using a shared Cholesky factor.
All writable elements must be disjoint from one another and from the inputs.

Params:
    x = Dense k-by-n matrix of finite observations. Column j is observation j.
    mean = Vector of k finite means. All buffers share the floating-point element type of x.
    factor = Labeled dense k-by-k factor with finite selected triangle and positive diagonal.
    result = Writable vector of n densities in column order.
    work = Writable k-by-n scratch for centering and transforming the observations.

Returns:
    void. Writes each density to result. In zero dimensions each value is zero.
+/
void multivariateNormalPDFBatchWithWorkspace(X, C, M, R, W)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor,
    scope auto ref R result, scope auto ref W work)
    if (isCovarianceMetric!M && prepared!(M.form) && batchBuffers!(X, C, typeof(factor.storage), R, W))
{
    auto values = result.asView;
    multivariateNormalLPDFBatchWithWorkspace(x, mean, factor, values, work);
    exponentiateLogDensities(values);
}

/// Two columns, each with one coordinate and standard deviation two.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;
    double[2] x = [1, 3], values, scratch;
    double[1] mean = [1], factor = [2];
    multivariateNormalPDFBatchWithWorkspace(
        x[].sliced(1, 2), mean[], covarianceCholeskyView(factor[].sliced(1, 1)), values[], scratch[].sliced(1, 2));
    foreach (j; 0 .. values.length)
        assert(fabs(values[j] - normalPDF(x[j], 1.0, 2.0)) < 1e-14);
}

/++
Factor a covariance or precision matrix once, then write one density per column.
For a prepared factor, use $(LREF multivariateNormalPDFBatchWithWorkspace) and omit factorWork.
All writable elements must be disjoint from one another and from the inputs.

Params:
    x = Dense k-by-n matrix of finite observations.
    mean = Vector of k finite means. All buffers share the floating-point element type of x.
    metric = Raw covariance or precision view of a dense k-by-k matrix with finite entries in the selected triangle.
    result = Writable vector of n densities in column order. A failed factorization
        leaves every entry untouched.
    work = Writable k-by-n scratch for centering and transforming the observations.
    factorWork = Writable k-by-k scratch. Its selected triangle holds the factor on
        success and may contain a partial factor on failure.

Returns:
    Zero on success, or the one-based failed Cholesky pivot. The matrix is checked
    even for an empty batch. In zero dimensions each density is one.
+/
size_t tryMultivariateNormalPDFBatchWithWorkspace(X, C, M, R, W, F)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M metric,
    scope auto ref R result, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && !prepared!(M.form) &&
        batchBuffers!(X, C, typeof(metric.storage), R, W) && matrix!F && is(Element!X == Element!F))
{
    auto values = result.asView;
    const pivot = tryMultivariateNormalLPDFBatchWithWorkspace(x, mean, metric, values, work, factorWork);
    if (pivot == 0) exponentiateLogDensities(values);
    return pivot;
}

/// A failed second pivot preserves both entries of the density vector.
version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    double[4] x = [1, 2, 3, 4], metric = [1, 1, double.nan, 1], scratch, factor;
    double[2] mean = [0, 0], values = [7, 8];
    assert(tryMultivariateNormalPDFBatchWithWorkspace(x[].sliced(2, 2), mean[],
        covarianceView(metric[].sliced(2, 2)), values[], scratch[].sliced(2, 2), factor[].sliced(2, 2)) == 2);
    assert(values == [7, 8]);
}

version(mir_stat_test_multivariate_normal)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: reversed;
    import mir.stat.distribution.normal: normalPDF;
    import std.math: fabs;

    double[3] x = [3, 1, 0x1p512], scratch;
    double[1] mean = [1], precision = [1], factor;
    double[6] buffer = [11, 12, 13, 14, 15, 16];
    auto values = buffer[].sliced(3, 2)[0 .. $, 1].reversed;
    auto metric = precisionView(precision[].sliced(1, 1));
    const pivot = tryMultivariateNormalPDFBatchWithWorkspace(x[].sliced(1, 3), mean[],
        metric, values, scratch[].sliced(1, 3), factor[].sliced(1, 1));
    assert(pivot == 0);
    assert(fabs(buffer[5] - normalPDF(3.0, 1.0, 1.0)) < double.epsilon);
    assert(fabs(buffer[3] - normalPDF(1.0, 1.0, 1.0)) < double.epsilon);
    assert(buffer[1] == 0 && buffer[0] == 11 && buffer[2] == 13 && buffer[4] == 15);

    double[] empty;
    auto emptyMetric = covarianceView(empty.sliced(0, 0));
    auto result = tryRcMultivariateNormalPDFBatch(empty.sliced(0, 3), empty, emptyMetric);
    assert(result.failedPivot == 0 && result.densities == [1, 1, 1]);
    auto noObservations = empty.sliced(1, 0);
    result = tryRcMultivariateNormalPDFBatch(noObservations, mean[], metric);
    assert(result.failedPivot == 0 && result.densities.length == 0);
    precision[0] = 0;
    result = tryRcMultivariateNormalPDFBatch(noObservations, mean[], metric);
    assert(result.failedPivot == 1 && result.densities.length == 0);
}

// Infer the return type so __traits(compiles) also rejects a prepared factor here.
auto tryMultivariateNormalPDFBatchWithWorkspace(X, C, M, R, W, F...)(
    scope auto ref X x, scope auto ref C mean, scope auto ref M factor,
    scope auto ref R result, scope auto ref W work, scope auto ref F factorWork)
    if (isCovarianceMetric!M && prepared!(M.form) && batchBuffers!(X, C, typeof(factor.storage), R, W) &&
        (F.length == 0 || (F.length == 1 && matrix!(F[0]) && is(Element!X == Element!(F[0])))))
{
    static assert(0, "For a prepared Cholesky factor, use " ~
        "multivariateNormalPDFBatchWithWorkspace(x, mean, factor, result, work). " ~
        "It writes the densities and returns void.");
}

private MultivariateNormalPDFBatchResult!V densityBatchResult(V)(MultivariateNormalLPDFBatchResult!V outcome)
{
    if (outcome.failedPivot == 0) exponentiateLogDensities(outcome.logDensities);
    return MultivariateNormalPDFBatchResult!V(outcome.logDensities, outcome.failedPivot);
}

/// Convert successful LPDF output in its existing storage, respecting the output stride.
private void exponentiateLogDensities(R)(scope auto ref R values)
{
    import mir.math.common: exp;
    foreach (j; 0 .. values.length)
        values[j] = exp(values[j]);
}
