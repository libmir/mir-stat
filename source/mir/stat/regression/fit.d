/++
Fitted ordinary least squares models.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.fit;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.internal.linearAlgebra.types: Element, isObservationSelection, observationColumns;
import mir.stat.regression.errors: RegressionStatus, RegressionResult;
import mir.stat.regression.coefficients: Intercept, RankPolicy, regressionBuffer;
import mir.stat.regression.internal.formula: OlsSpec;
import mir.stat.regression.internal.ols: compatibleOls, OlsDimensions, validate, validateBuffers, solve;
import mir.stat.regression.internal.fit: FitState, layout;

// Revisit only ordinary addressable inputs. An opaque iterator can
// produce a different value or mutate other inputs on a later read.
private template snapshotInputs(X, Y)
{
    import std.traits: isPointer;
    enum snapshotInputs = !isPointer!(typeof(X.init.lightScope._iterator)) ||
                          !isPointer!(typeof(Y.init.lightScope._iterator));
}

/// Select the information retained after fitting, independently of allocation.
enum OlsStorage
{
    /// Coefficients, transformations, triangular factor, permutation and statistics.
    compact,
    /// Also retain residuals and fitted values. This is the default.
    standard,
    /// Also retain predictors, response and Householder reflectors.
    comprehensive
}

private template Options(alias spec, OlsStorage storage, RankPolicy rankPolicy)
{
    import std.traits: Unqual;
    static if (is(typeof(spec)) && is(Unqual!(typeof(spec)) == OlsStorage))
    {
        alias formula = OlsSpec!(Intercept.include, rankPolicy, RankPolicy.allowAliased);
        enum policy = spec;
        enum valid = formula.valid && storage == OlsStorage.standard &&
            policy >= OlsStorage.min && policy <= OlsStorage.max;
    }
    else
    {
        alias formula = OlsSpec!(spec, rankPolicy, RankPolicy.allowAliased);
        enum policy = storage;
        enum valid = formula.valid && storage >= OlsStorage.min && storage <= OlsStorage.max;
    }
}

/++
An ordinary least squares fit. Read-only slices share the model's
storage. GC-owned fits remain valid independently of the original inputs.
With k coefficients and n observations, compact storage uses O(k²) space,
standard O(k² + n), and comprehensive O(nk + k²). No dense Q is formed.

With an intercept, total variation is centered and the intercept is excluded
from the explained variation. Without an intercept both use the uncentered
convention. An undefined statistic returns NaN without invalidating the fit.
+/
struct OlsFit(T, OlsStorage retention = OlsStorage.standard, Allocation allocation = Allocation.gc,
    bool callerOwned = false)
{
    /// Whether this model borrows buffers supplied to olsWithWorkspace.
    enum borrowed = callerOwned;
    /// Compile-time storage policy.
    enum storage = retention;
    private enum vectors = retention != OlsStorage.compact;
    private enum full = retention == OlsStorage.comprehensive;
    package(mir.stat.regression) FitState!(T, vectors, full) state;
    package(mir.stat.regression) AllocatedSlice!(allocation, T, 1) values;
    package(mir.stat.regression) AllocatedSlice!(allocation, size_t, 1) order;

    /// Number of observations used for estimation.
    @property size_t observations() const { return state.layout.dims.observations; }
    /// Number of predictors, excluding the optional intercept.
    @property size_t predictors() const { return coefficientCount - hasIntercept; }
    /// Number of original coefficients, including the optional intercept.
    @property size_t coefficientCount() const { return state.layout.dims.coefficients; }
    /// Numerical rank of the fitted design.
    @property size_t rank() const { return state.rank; }
    /// Whether pivoted QR excluded any coefficients from the solve.
    @property bool rankDeficient() const { return rank < coefficientCount; }
    /// Query an original coefficient index, counting the intercept first.
    bool isAliased(size_t index) const scope
    {
        import std.math: isNaN;
        assert(index < coefficientCount);
        return isNaN(values.lightScope[0 .. coefficientCount][index]);
    }
    /// Whether the model includes a constant.
    @property bool hasIntercept() const { return state.hasIntercept; }
    /// Observations minus numerical rank.
    @property size_t residualDegreesOfFreedom() const { return observations - rank; }
    /// Estimates in original order and units, intercept first if present. Aliases are NaN.
    @property auto coefficients() const { return values.lightConst[0 .. coefficientCount]; }
    /// Original coefficient indices in QR pivot order.
    @property auto permutation() const { return order.lightConst; }

    private auto matrix(size_t start, size_t rows, size_t cols) const return scope
    {
        static if (allocation == Allocation.rc)
        {
            import mir.ndslice.topology: reshape;
            auto block = values.lightConst[start .. start + rows*cols];
            int error;
            auto view = block.reshape([cast(ptrdiff_t) rows, cast(ptrdiff_t) cols], error);
            assert(!error);
            return view;
        }
        else
        {
            import mir.ndslice.slice: sliced;
            return values.lightConst.field[start .. start + rows*cols].sliced(rows, cols);
        }
    }

    /// Offsets subtracted from predictors before QR, in coefficient order.
    /// The implicit intercept has offset zero and divisor one.
    @property auto offsets() const { return values.lightConst[2*coefficientCount .. 3*coefficientCount]; }
    /// Divisors applied after shifting predictors, in coefficient order.
    @property auto divisors() const { return values.lightConst[3*coefficientCount .. 4*coefficientCount]; }

    /// Full upper triangular R of the transformed design in pivot order.
    /// Its leading rank by rank block was used for the solve.
    @property auto triangularFactor() const return scope
    {
        import mir.ndslice.dynamic: transposed;
        import mir.ndslice.topology: universal;
        import mir.stat.internal.linearAlgebra.views: triangularView;
        return triangularView(matrix(4*coefficientCount, coefficientCount, full ? observations : coefficientCount)
            .universal.transposed[0 .. coefficientCount, 0 .. coefficientCount]);
    }

    static if (vectors)
    {
        /// Observed minus fitted responses, computed from orthogonal residual coordinates.
        @property auto residuals() const
        {
            const start = state.layout.vectors;
            return values.lightConst[start .. start + observations];
        }
        /// Least squares projection in observation order.
        @property auto fittedValues() const
        {
            const start = state.layout.vectors + observations;
            return values.lightConst[start .. state.layout.weights];
        }
    }
    static if (full)
    {
        /// Compact QR storage, with reflector tails below R.
        @property auto factorStorage() const
        {
            import mir.ndslice.dynamic: transposed;
            import mir.ndslice.topology: universal;
            return matrix(4*coefficientCount, coefficientCount, observations).universal.transposed;
        }
        /// One Householder weight per coefficient.
        @property auto reflectorWeights() const
        {
            return values.lightConst[state.layout.weights .. state.layout.data];
        }

        /// Original predictor rows, excluding the implicit intercept.
        @property auto design() const
        {
            return matrix(state.layout.data, predictors + 1, observations)[0 .. predictors, 0 .. $];
        }
        /// Original responses in observation order.
        @property auto response() const
        {
            return values.lightConst[state.layout.equations - observations .. state.layout.equations];
        }
    }

    /++
    Predict responses for new observations, returning a GC-owned vector.
    Use the training orientation, or pass a rectangular selection of
    observations. A vector represents observations of a single predictor.
    Supply predictor rows in the original order without an intercept row.
    Constant-only models use only the observation count. In a deficient
    model, supply all original predictors. Points inconsistent with the
    fitted column dependencies return NaN individually, including both
    bounds of any interval. For example, if two predictors were identical
    during training, they must agree at a new observation.

    Each dependency permits rounding and the largest absolute discrepancy
    observed in its scaled training equation. This accommodates the original
    observations after numerical rank truncation. Near zero, even a large
    relative discrepancy can fall within this absolute tolerance.

    Throws: RegressionException for incompatible dimensions, nonfinite
        predictors or numerical failure. Input exceptions propagate.
    +/
    auto predict(X)(scope auto ref X x) const scope
        if (compatibleOls!(X, T[]))
    {
        return tryPredict(x).orThrow();
    }

    /// Checked prediction with GC-owned results.
    auto tryPredict(X)(scope auto ref X x) const scope
        if (compatibleOls!(X, T[]))
    {
        int unused;
        return allocatePrediction!(Allocation.gc)(unused, x);
    }

    /// Predict into independently owned reference-counted storage.
    auto rcPredict(X)(scope auto ref X x) const scope
        if (compatibleOls!(X, T[]))
    {
        return tryRcPredict(x).orThrow();
    }

    /// Checked reference-counted prediction.
    auto tryRcPredict(X)(scope auto ref X x) const scope
        if (compatibleOls!(X, T[]))
    {
        int unused;
        return allocatePrediction!(Allocation.rc)(unused, x);
    }

    /// Predict with a custom allocator. Dispose the nonempty result's field once.
    auto makePredict(A, X)(auto ref A allocator, scope auto ref X x) const scope
        if (compatibleOls!(X, T[]))
    {
        return tryMakePredict(allocator, x).orThrow();
    }

    /// Checked custom prediction. Allocator and input exceptions propagate.
    auto tryMakePredict(A, X)(auto ref A allocator, scope auto ref X x) const scope
        if (compatibleOls!(X, T[]))
    {
        return allocatePrediction!(Allocation.custom)(allocator, x);
    }

    /// Scratch length in elements for predictWithWorkspace on n new observations.
    size_t predictWorkspaceSize(size_t n) const scope
    {
        return tryPredictWorkspaceSize(n).orThrow();
    }

    /// Checked sizing query. Empty predictions need no scratch.
    RegressionResult!size_t tryPredictWorkspaceSize(size_t n) const scope @safe pure nothrow @nogc
    {
        alias Result = RegressionResult!size_t;
        if (!coefficientCount) return Result(RegressionStatus.uninitialized);
        const extra = n && rankDeficient ? coefficientCount : 0;
        if (n > size_t.max / T.sizeof - extra) return Result(RegressionStatus.invalidDimensions);
        return Result(RegressionStatus.success, n + extra);
    }

    /++
    Predict into caller-owned storage. Supply one output per observation
    and at least predictWorkspaceSize(n) scratch elements. Nonempty
    predictions use n elements plus one per original coefficient when
    rank deficient. Both used ranges must be disjoint
    from each other, the model and all inputs, including any storage hidden
    by computed inputs. The output changes only on success.
    +/
    void predictWithWorkspace(X)(scope auto ref X x, scope T[] output, scope T[] work) const scope
        if (compatibleOls!(X, T[]))
    {
        tryPredictWithWorkspace(x, output, work).orThrow();
    }

    /// Checked prediction without allocation for ordinary arrays.
    RegressionStatus tryPredictWithWorkspace(X)(scope auto ref X x,
        scope T[] output, scope T[] work) const scope
        if (compatibleOls!(X, T[]))
    {
        import mir.ndslice.slice: toSlice;
        import mir.stat.regression.internal.ols: validatePrediction;
        // A conversion or iterator may replace the caller's model.
        scope auto snapshot = this;
        static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        size_t n;
        auto status = snapshot.predictionShape(input, n);
        if (status != RegressionStatus.success) return status;
        if (output.length != n) return RegressionStatus.invalidStorage;
        if (!n) return RegressionStatus.success;
        const size = snapshot.tryPredictWorkspaceSize(n);
        if (size.status != RegressionStatus.success) return size.status;
        if (work.length < size.value) return RegressionStatus.insufficientWorkspace;
        status = validatePrediction(input, snapshot.values.lightScope.field, snapshot.order.lightScope.field,
            output, work[0 .. size.value]);
        if (status != RegressionStatus.success) return status;
        status = snapshot.project(input, work[0 .. n], work[n .. size.value]);
        if (status == RegressionStatus.success) output[] = work[0 .. n];
        return status;
    }

    private auto allocatePrediction(Allocation policy, A, X)(ref A allocator, scope ref X x) const scope
    {
        import mir.ndslice.slice: toSlice;
        alias Result = RegressionResult!(AllocatedSlice!(policy, T, 1));
        scope auto snapshot = this;
        static if (isObservationSelection!X) auto input = observationColumns(x);
        else auto input = x.toSlice;
        size_t n;
        auto status = snapshot.predictionShape(input, n);
        if (status != RegressionStatus.success || !n) return Result(status);
        auto output = regressionBuffer!(policy, T)(allocator, n, RegressionStatus.insufficientStorage, status);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom)
        {
            import std.experimental.allocator: dispose;
            bool transferred;
        }
        scope(exit) static if (policy == Allocation.custom)
            if (!transferred) allocator.dispose(output.field);
        AllocatedSlice!(policy, T, 1) scratch;
        if (snapshot.rankDeficient)
        {
            scratch = regressionBuffer!(policy, T)(allocator, snapshot.coefficientCount,
                RegressionStatus.insufficientWorkspace, status);
            if (status != RegressionStatus.success) return Result(status);
        }
        scope(exit) static if (policy == Allocation.custom)
            if (scratch.length) allocator.dispose(scratch.field);
        static if (policy == Allocation.custom)
        {
            import mir.stat.regression.internal.ols: validatePrediction;
            status = validatePrediction(input, snapshot.values.lightScope.field, snapshot.order.lightScope.field,
                output.field, scratch.field);
            if (status != RegressionStatus.success) return Result(status);
        }
        status = snapshot.project(input, output.lightScope.field, scratch.lightScope.field);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom) transferred = true;
        return Result(status, output);
    }

    package(mir.stat.regression) RegressionStatus predictionShape(X)(scope ref X x, out size_t n) const scope
    {
        if (!coefficientCount) return RegressionStatus.uninitialized;
        static if (X.N == 1)
        {
            n = x.length;
            enum p = 1;
        }
        else
        {
            n = x.length!1;
            const p = x.length!0;
        }
        if ((predictors && p != predictors) || n > size_t.max / T.sizeof)
            return RegressionStatus.invalidDimensions;
        return RegressionStatus.success;
    }

    static if (is(T == float)) private alias PredictionType = double;
    else private alias PredictionType = T;

    private RegressionStatus project(X)(scope ref X x, scope T[] output, scope T[] scratch) const scope
    {
        import mir.stat.regression.internal.dependencies: satisfies;
        import mir.stat.regression.internal.ols: restoreScale;
        import std.math: isFinite;
        foreach (i, ref value; output)
        {
            PredictionType center;
            int base;
            auto status = rankDeficient ? predictPoint!true(x, i, center, base, scratch)
                                        : predictPoint!false(x, i, center, base);
            if (status != RegressionStatus.success) return status;
            if (rankDeficient && !satisfies!true(this, scratch))
            {
                value = T.nan;
                continue;
            }
            value = cast(T) restoreScale(center, base);
            if (!isFinite(value)) return RegressionStatus.numericalFailure;
        }
        return RegressionStatus.success;
    }

    // Intervals also need the predictor values for the leverage solve.
    // Capture them during prediction so lazy inputs are evaluated once.
    package(mir.stat.regression) RegressionStatus predictPoint(bool capture, X)(
        scope ref X x, size_t i, out PredictionType center, out int base, scope T[] row = null) const scope
    {
        import mir.stat.regression.internal.fit: PredictionSum;
        import std.math: isFinite;
        const k = coefficientCount;
        auto data = values.lightScope.field;
        // Work around the training origin to avoid cancellation between
        // the original intercept and a large common predictor offset.
        PredictionSum!PredictionType sum;
        if (hasIntercept)
        {
            static if (capture) row[0] = 1;
            sum.put(state.responseOrigin, 0, state.responseUnit, 1);
            sum.put(data[k], 0, 1, 1);
        }
        foreach (j; size_t(hasIntercept) .. k)
        {
            static if (X.N == 1) const v = x[i];
            else const v = x[j - hasIntercept, i];
            if (!isFinite(v)) return RegressionStatus.nonfiniteInput;
            static if (capture) row[j] = v;
            sum.put(v, data[2*k + j], data[3*k + j], data[k + j]);
        }
        center = sum.scaledValue(state.responseUnit, base);
        return RegressionStatus.success;
    }

    /// Sum of squared residuals.
    @property T residualSumOfSquares() const { return state.residual.squared; }
    /// Sum of squared fitted deviations from the mean, or zero baseline without a constant.
    @property T explainedSumOfSquares() const { return state.explained.squared; }
    /// Total sum of squares from the orthogonal decomposition.
    @property T totalSumOfSquares() const { return state.explained.combined(state.residual, false); }
    /// Residual sum of squares per residual degree of freedom, NaN when saturated.
    @property T residualVariance() const
    {
        return state.residual.residualScale(residualDegreesOfFreedom, true);
    }
    /// Square root of the residual variance, evaluated without first squaring the norm.
    @property T residualStandardError() const
    {
        return state.residual.residualScale(residualDegreesOfFreedom, false);
    }
    /// Explained fraction of total variation. NaN when total variation is zero.
    @property T rSquared() const { return state.explained.combined(state.residual, true); }
    /// One minus the residual to total mean square ratio. NaN when saturated.
    @property T adjustedRSquared() const
    {
        const df = residualDegreesOfFreedom;
        if (!df) return T.nan;
        return 1 - state.residual.combined(state.explained, true) * (observations - hasIntercept) / df;
    }
}

/++
Fit an ordinary least squares model using the same pivoted QR solve and
rank tolerance as `olsCoefficients`. Predictors occupy rows and observations
occupy columns. A vector supplies one predictor. Use `byDim!0` for observations
in rows. An intercept is included by default.

By default, estimate the independent columns selected by pivoted QR.
Report NaN for omitted coefficients, retaining original predictor order.
The selected subset can change with scaling or column order. The number
of observations must still be at least the original coefficient count.
Use `ols!(RankPolicy.requireFull)` to reject deficient designs, as
`olsCoefficients` does by default.

When predictors are omitted, the fit refines their dependency equations
against the original scaled observations using the retained QR factors.
Arithmetic that cannot represent a required dependency can return
`RegressionStatus.numericalFailure` even if the selected coefficients
alone are finite. Keep ordinary input storage stable during fitting.
Computed inputs are evaluated once.

Params:
    spec = An Intercept option, compile-time formula, OlsStorage or RankPolicy.
    storage = Information to retain when the first argument specifies the model.
    rankPolicy = Allow aliases or require full rank. For example,
        `ols!("~ . - 1", OlsStorage.compact, RankPolicy.requireFull)`.
    x = Predictor matrix, single predictor, or rectangular observation selection.
    y = Response vector with the same floating-point type as x.
    tolerance = Relative rank tolerance as for `olsCoefficients`.

Returns: A GC-owned OlsFit, independent of the inputs.
Throws: RegressionException for validation, rank or numerical failure.
    Exceptions from input evaluation propagate.
+/
auto ordinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y))
{
    return tryOrdinaryLeastSquares!(spec, storage, rankPolicy)(x, y, tolerance).orThrow();
}

/// Short name for ordinaryLeastSquares.
alias ols = ordinaryLeastSquares;

/// Checked fit. Inspect status before accessing the fitted value.
auto tryOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y))
{
    int unused;
    return estimateFit!(Allocation.gc, spec, storage, rankPolicy)(unused, x, y, tolerance);
}

/// Short name for tryOrdinaryLeastSquares.
alias tryOls = tryOrdinaryLeastSquares;

/++
Reference-counted fit. Copies of the model and returned slices share
ownership of their storage. Keep an owning copy alive when borrowing
a pointer or a lightScope view.
+/
auto rcOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y))
{
    return tryRcOrdinaryLeastSquares!(spec, storage, rankPolicy)(x, y, tolerance).orThrow();
}

/// Short name for rcOrdinaryLeastSquares.
alias rcOls = rcOrdinaryLeastSquares;

/// Checked reference-counted fit. Input exceptions propagate.
auto tryRcOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y)(
    scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y))
{
    int unused;
    return estimateFit!(Allocation.rc, spec, storage, rankPolicy)(unused, x, y, tolerance);
}

/// Short name for tryRcOrdinaryLeastSquares.
alias tryRcOls = tryRcOrdinaryLeastSquares;

/++
Fit with a custom allocator. Dispose exactly once with `disposeOls` after
the last use of the model, its copies and any borrowed views. Keep the
allocator and its backing storage alive until disposal.
+/
auto makeOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, A, X, Y)(
    auto ref A allocator, scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y))
{
    return tryMakeOrdinaryLeastSquares!(spec, storage, rankPolicy)(allocator, x, y, tolerance).orThrow();
}

/// Short name for makeOrdinaryLeastSquares.
alias makeOls = makeOrdinaryLeastSquares;

/++
Checked custom fit. The allocator must supply disjoint, aligned blocks of
the requested byte sizes and support nonthrowing disposal. Allocator and
input exceptions propagate. Scratch is released on every path. Only a
successful call transfers the two retained blocks to the caller.
+/
auto tryMakeOrdinaryLeastSquares(alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, A, X, Y)(
    auto ref A allocator, scope auto ref X x, scope auto ref Y y, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y))
{
    return estimateFit!(Allocation.custom, spec, storage, rankPolicy)(allocator, x, y, tolerance);
}

/// Short name for tryMakeOrdinaryLeastSquares.
alias tryMakeOls = tryMakeOrdinaryLeastSquares;

/// Release a custom fit in reverse allocation order and reset its descriptor.
void disposeOls(A, T, OlsStorage storage)(auto ref A allocator,
    ref OlsFit!(T, storage, Allocation.custom) fit)
{
    import std.experimental.allocator: dispose;
    if (!fit.coefficientCount) return;
    allocator.dispose(fit.order.field);
    allocator.dispose(fit.values.field);
    fit = typeof(fit).init;
}

private auto estimateFit(Allocation allocation, alias spec, OlsStorage storage,
    RankPolicy rankPolicy, A, X, Y)(
    ref A allocator, scope ref X x, scope ref Y y, real tolerance)
{
    static if (allocation == Allocation.custom) import std.experimental.allocator: dispose;
    import mir.ndslice.slice: toSlice;
    alias Opt = Options!(spec, storage, rankPolicy);
    alias T = Element!Y;
    alias Fit = OlsFit!(T, Opt.policy, allocation);
    alias Result = RegressionResult!Fit;
    enum constant = Opt.formula.constant;
    static if (isObservationSelection!X) auto predictors = observationColumns(x);
    else auto predictors = x.toSlice;
    auto response = y.toSlice;
    OlsDimensions dims;
    T threshold;
    auto status = validate!(constant, Opt.formula.only)(predictors, response, tolerance, dims, threshold);
    if (status != RegressionStatus.success) return Result(status);

    Fit fit;
    status = layout!(T, Fit.vectors, Fit.full)(dims, constant, Opt.formula.allowAliased, fit.state.layout,
        false, snapshotInputs!(typeof(predictors), typeof(response)));
    if (status != RegressionStatus.success) return Result(status);
    static if (allocation == Allocation.custom) bool transferred;
    fit.values = regressionBuffer!(allocation, T)(allocator, fit.state.layout.result,
        RegressionStatus.insufficientStorage, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (allocation == Allocation.custom)
        if (!transferred) allocator.dispose(fit.values.field);

    fit.order = regressionBuffer!(allocation, size_t)(allocator, dims.coefficients,
        RegressionStatus.insufficientStorage, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (allocation == Allocation.custom)
        if (!transferred) allocator.dispose(fit.order.field);

    auto work = regressionBuffer!(allocation, T)(allocator, fit.state.layout.work,
        RegressionStatus.insufficientWorkspace, status);
    if (status != RegressionStatus.success) return Result(status);
    scope(exit) static if (allocation == Allocation.custom) allocator.dispose(work.field);
    static if (allocation == Allocation.custom)
    {
        status = validateBuffers(predictors, response, fit.values.field, work.field, fit.order.field,
            fit.state.layout.result, fit.state.layout.work, dims.coefficients);
        if (status != RegressionStatus.success) return Result(status);
    }
    status = solve!constant(predictors, response, dims, threshold, fit.values.lightScope.field,
        work.lightScope.field, fit.order.lightScope.field, Opt.formula.allowAliased, fit.state);
    if (status != RegressionStatus.success) return Result(status);
    static if (allocation == Allocation.custom) transferred = true;
    return Result(status, fit);
}

/// Buffer sizes for a caller-owned fit, in elements.
struct OlsWorkspaceSize
{
    /// Exact floating-point result length.
    size_t result;
    /// Minimum floating-point scratch length.
    size_t work;
    /// Minimum size_t buffer length, half retained and half scratch.
    size_t order;
}

/++
Size a caller-owned fit. Pass predictor and observation counts before
adding the intercept. The template arguments after T match `ols`.
When aliases are permitted and k > 1, reserve up to floor((k+2)^2/4)
elements for dependency equations in both result and scratch, where k is
the coefficient count. Dimension-only sizing also allows for a copy of
the predictors when inputs are computed. Pass x and y instead of counts
to omit this scratch for ordinary arrays and pointer-backed views.
Sizing by input inspects shapes and types without reading elements.
Throws: RegressionException on invalid dimensions or size overflow.
+/
OlsWorkspaceSize ordinaryLeastSquaresWorkspaceSize(T, alias spec = Intercept.include,
    OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased)(size_t predictors, size_t observations)
    if (Options!(spec, storage, rankPolicy).valid && (is(T == float) || is(T == double) || is(T == real)))
{
    return tryOrdinaryLeastSquaresWorkspaceSize!(T, spec, storage, rankPolicy)(predictors, observations).orThrow();
}

/// ditto
OlsWorkspaceSize ordinaryLeastSquaresWorkspaceSize(T, alias spec = Intercept.include,
    OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y)(scope auto ref X x, scope auto ref Y y)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y) && is(T == Element!Y))
{
    return tryOrdinaryLeastSquaresWorkspaceSize!(T, spec, storage, rankPolicy)(x, y).orThrow();
}

/// Short name for ordinaryLeastSquaresWorkspaceSize.
alias olsWorkspaceSize = ordinaryLeastSquaresWorkspaceSize;

/// Checked sizing. All lengths are zero on failure.
RegressionResult!OlsWorkspaceSize tryOrdinaryLeastSquaresWorkspaceSize(T,
    alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased)(
    size_t predictors, size_t observations) @safe pure nothrow @nogc
    if (Options!(spec, storage, rankPolicy).valid && (is(T == float) || is(T == double) || is(T == real)))
{
    alias Opt = Options!(spec, storage, rankPolicy);
    import mir.stat.regression.internal.ols: dimensions;
    OlsDimensions dims;
    auto status = dimensions!(Opt.formula.constant, T)(
        Opt.formula.only ? 0 : predictors, observations, observations, dims);
    if (status != RegressionStatus.success) return typeof(return)(status);
    return fitSize!(T, Opt)(dims, true);
}

/// ditto
RegressionResult!OlsWorkspaceSize tryOrdinaryLeastSquaresWorkspaceSize(T,
    alias spec = Intercept.include, OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y)(scope auto ref X x, scope auto ref Y y)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y) && is(T == Element!Y))
{
    import mir.ndslice.slice: toSlice;
    alias Opt = Options!(spec, storage, rankPolicy);
    static if (isObservationSelection!X) auto predictors = observationColumns(x);
    else auto predictors = x.toSlice;
    auto response = y.toSlice;
    OlsDimensions dims;
    T threshold;
    auto status = validate!(Opt.formula.constant, Opt.formula.only)(predictors, response, -1, dims, threshold);
    if (status != RegressionStatus.success) return typeof(return)(status);
    return fitSize!(T, Opt)(dims, snapshotInputs!(typeof(predictors), typeof(response)));
}

private RegressionResult!OlsWorkspaceSize fitSize(T, alias Opt)(OlsDimensions dims, bool snapshot)
    @safe pure nothrow @nogc
{
    import mir.stat.regression.internal.fit: FitLayout;
    alias Result = RegressionResult!OlsWorkspaceSize;
    FitLayout l;
    auto status = layout!(T, Opt.policy != OlsStorage.compact, Opt.policy == OlsStorage.comprehensive)(
        dims, Opt.formula.constant, Opt.formula.allowAliased, l, true, snapshot);
    if (status != RegressionStatus.success) return Result(status);
    return Result(status, OlsWorkspaceSize(l.result, l.work, 2*dims.coefficients));
}

/// Short name for tryOrdinaryLeastSquaresWorkspaceSize.
alias tryOlsWorkspaceSize = tryOrdinaryLeastSquaresWorkspaceSize;

/++
Fit into caller storage sized by `olsWorkspaceSize`. The model and every
copy borrow `result` and the first k elements of `order`, where k is the
coefficient count. Keep those buffers alive and unchanged throughout use.
Successfully reusing either buffer invalidates every previous fit, copy
and view that borrows it. Use the newly returned fit. Earlier copies keep
their old scalar statistics even though the buffer contents have changed.

The floating-point `work` and next k elements of `order` are scratch and
may be reused immediately. No fit borrows the inputs. Comprehensive fits
copy the original observations into `result`.

Supply exactly the requested result length and at least the requested
work and order lengths. Used ranges must be disjoint from each other and
both inputs. Storage hidden by computed inputs is the caller's responsibility.
On failure retained storage is unchanged, and scratch may be overwritten.

Throws: RegressionException for regression errors. Input exceptions propagate.
+/
auto ordinaryLeastSquaresWithWorkspace(alias spec = Intercept.include,
    OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y, T)(scope auto ref X x, scope auto ref Y y,
    return scope T[] result, scope T[] work, return scope size_t[] order, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y) && is(T == Element!Y))
{
    return tryOrdinaryLeastSquaresWithWorkspace!(spec, storage, rankPolicy)(
        x, y, result, work, order, tolerance).orThrow();
}

/// Short name for ordinaryLeastSquaresWithWorkspace.
alias olsWithWorkspace = ordinaryLeastSquaresWithWorkspace;

/// Checked caller-owned fit. The native D path allocates no memory for ordinary arrays.
/// The buffer lifetimes and reuse rules of `ordinaryLeastSquaresWithWorkspace` apply.
auto tryOrdinaryLeastSquaresWithWorkspace(alias spec = Intercept.include,
    OlsStorage storage = OlsStorage.standard,
    RankPolicy rankPolicy = RankPolicy.allowAliased, X, Y, T)(scope auto ref X x, scope auto ref Y y,
    return scope T[] result, scope T[] work, return scope size_t[] order, real tolerance = -1)
    if (Options!(spec, storage, rankPolicy).valid && compatibleOls!(X, Y) && is(T == Element!Y))
{
    import mir.ndslice.slice: toSlice, sliced;
    alias Opt = Options!(spec, storage, rankPolicy);
    alias Fit = OlsFit!(T, Opt.policy, Allocation.gc, true);
    alias Result = RegressionResult!Fit;
    enum constant = Opt.formula.constant;
    static if (isObservationSelection!X) auto predictors = observationColumns(x);
    else auto predictors = x.toSlice;
    auto response = y.toSlice;
    OlsDimensions dims;
    T threshold;
    auto status = validate!(constant, Opt.formula.only)(predictors, response, tolerance, dims, threshold);
    if (status != RegressionStatus.success) return Result(status);
    Fit fit;
    status = layout!(T, Fit.vectors, Fit.full)(dims, constant, Opt.formula.allowAliased, fit.state.layout,
        true, snapshotInputs!(typeof(predictors), typeof(response)));
    if (status != RegressionStatus.success) return Result(status);
    const k = dims.coefficients;
    status = validateBuffers(predictors, response, result, work, order,
        fit.state.layout.result, fit.state.layout.work, 2*k);
    if (status != RegressionStatus.success) return Result(status);
    status = solve!constant(predictors, response, dims, threshold, result,
        work, order[k .. 2*k], Opt.formula.allowAliased, fit.state);
    if (status != RegressionStatus.success) return Result(status);
    order[0 .. k] = order[k .. 2*k];
    fit.order = order[0 .. k].sliced;
    fit.values = result.sliced;
    return Result(status, fit);
}

/// Short name for tryOrdinaryLeastSquaresWithWorkspace.
alias tryOlsWithWorkspace = tryOrdinaryLeastSquaresWithWorkspace;

/// Fit on the stack and reuse scratch while retaining the fitted values.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    enum sizes = olsWorkspaceSize!double(1, 3);
    double[sizes.result] data;
    double[sizes.work] work;
    size_t[sizes.order] order;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto result = tryOlsWithWorkspace(x[], y[], data[], work[], order[]);
    assert(result.status == RegressionStatus.success);
    work[] = 0;
    auto fit = result.value;
    assert(fabs(fit.coefficients[1] - 2) < 1e-14);
    assert(fabs(fit.fittedValues[0] - 1) < 1e-14);
}

/// Fit a line, inspect the residuals and reuse the fitted statistics.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    const double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols(x[], y[]);
    assert(fit.coefficients == olsCoefficients(x[], y[]));
    assert(fabs(fit.residuals[1] + 2) < 1e-14);
    assert(fabs(fit.fittedValues[1] - 3) < 1e-14);
    assert(fabs(fit.rSquared - 4.0 / 7) < 1e-14);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    import std.meta: AliasSeq;
    // A square design with one residual degree of freedom. The redundant
    // constant is shifted to zero and the final column pivots ahead of it.
    double[6] data = [5, 5, 5, -1, 0, 1];
    double[3] response = [2, 1, 6];
    auto x = data[].sliced(2, 3);
    auto y = response[];
    static foreach (storage; AliasSeq!(OlsStorage.compact, OlsStorage.standard,
        OlsStorage.comprehensive))
    {{
        auto fit = ols!(storage)(x, y);
        assert(fit.rankDeficient && fit.rank == 2 && fit.coefficientCount == 3);
        assert(fit.predictors == 2 && fit.residualDegreesOfFreedom == 1);
        assert(fit.isAliased(1) && !fit.isAliased(0) && !fit.isAliased(2));
        assert(fabs(fit.coefficients[0] - 3) < 1e-14 && fabs(fit.coefficients[2] - 2) < 1e-14);
        assert(fabs(fit.residualSumOfSquares - 6) < 1e-13);
        assert(fabs(fit.explainedSumOfSquares - 8) < 1e-13);
        assert(fabs(fit.adjustedRSquared - 1.0/7) < 1e-14);
        assert(fit.triangularFactor.length!0 == 3);
        static if (storage != OlsStorage.compact)
        {
            assert(fabs(fit.fittedValues[1] - 3) < 1e-14);
            assert(fabs(fit.residuals[1] + 2) < 1e-14);
        }
        static if (storage == OlsStorage.comprehensive)
        {
            assert(fit.design == x && fit.response == y);
            assert(fit.factorStorage.length!1 == 3 && fit.reflectorWeights.length == 3);
        }
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression.inference;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, isNaN;
    // Shifted predictor, aliased middle row and a nontrivial permutation.
    double[10] data = [7, 7, 7, 7, 7, 10, 11, 12, 13, 14];
    double[5] response = [2, 5, 5, 8, 9];
    auto x = data[].sliced(2, 5);
    auto y = response[];
    auto fit = ols!(OlsStorage.compact)(x, y);
    auto reduced = ols(x[1], y);
    auto cov = fit.covarianceMatrix;
    auto refCov = reduced.covarianceMatrix;
    auto ci = fit.confidenceIntervals(0.95);
    auto refCI = reduced.confidenceIntervals(0.95);
    foreach (i; 0 .. 3) assert(isNaN(cov[i, 1]) && isNaN(cov[1, i]));
    assert(isNaN(ci[0, 1]) && isNaN(ci[1, 1]));
    assert(isNaN(fit.standardErrors[1]) && isNaN(fit.tStatistics[1]) && isNaN(fit.pValues[1]));
    foreach (i; 0 .. 2)
    {
        foreach (j; 0 .. 2)
        {
            assert(fabs(cov[2*i, 2*j] - refCov[i, j]) < 1e-12);
            assert(fabs(ci[i, 2*j] - refCI[i, j]) < 1e-12);
        }
        assert(fabs(fit.pValues[2*i] - reduced.pValues[i]) < 1e-12);
    }
    assert(fit.fTest.numeratorDegreesOfFreedom == 1 && fit.fTest.denominatorDegreesOfFreedom == 3);
    assert(fabs(fit.fTest.statistic - 45.63157894736842) < 1e-11);
    response[] = 1;
    auto perfect = ols!(OlsStorage.standard)(x, y);
    assert(perfect.standardErrors[2] == 0 && isNaN(perfect.standardErrors[1]));
    auto zero = perfect.covarianceMatrix;
    assert(zero[0, 2] == 0 && isNaN(zero[1, 2]));
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.regression.inference;
    import std.math: fabs, isNaN;
    double[10] data = [1, 2, 3, 4, 5, 3, 5, 7, 9, 11];
    double[5] response = [2, 5, 5, 8, 9];
    auto x = data[].sliced(2, 5);
    auto y = response[];
    auto fit = ols!(OlsStorage.compact)(x, y);
    double[4] points = [6, 6, 13, 14];
    auto next = points[].sliced(2, 2);
    auto values = fit.predict(next);
    assert(fabs(values[0] - 10.9) < 1e-13 && isNaN(values[1]));
    auto mean = fit.meanConfidenceIntervals(next, 0.95);
    auto future = fit.predictionIntervals(next, 0.95);
    assert(fabs(future[0, 0] - 7.229824) < 1e-6 && fabs(future[1, 0] - 14.57018) < 1e-5);
    assert(mean[0, 0] > future[0, 0] && mean[1, 0] < future[1, 0]);
    foreach (i; 0 .. 2) assert(isNaN(mean[i, 1]) && isNaN(future[i, 1]));
    assert(fit.predictWorkspaceSize(2) == 5 && fit.predictWorkspaceSize(0) == 0);
    double[5] work;
    double[2] output = 42;
    alias S = RegressionStatus;
    assert(fit.tryPredictWithWorkspace(next, output[], work[0 .. 4]) == S.insufficientWorkspace);
    assert(output[0] == 42 && output[1] == 42);
    assert(fit.tryPredictWithWorkspace(next, output[], work[]) == S.success);
    assert(output[0] == values[0] && isNaN(output[1]));
    assert(fit.tryPredictWorkspaceSize(size_t.max).status == S.invalidDimensions);
    points[3] = double.infinity;
    output[] = 42;
    assert(fit.tryPredictWithWorkspace(next, output[], work[]) == S.nonfiniteInput);
    assert(output[0] == 42 && output[1] == 42);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: isNaN;
    double[9] data = [1, 0, 0, 0, 1, 0, 0, 1, 0];
    double[3] response = 0;
    auto x = data[].sliced(3, 3);
    auto y = response[];
    auto model() { return ols!(Intercept.exclude)(x, y); }
    double[3] row = [1e16, 1, 2];
    auto next = row[].sliced(3, 1);
    assert(isNaN(model().predict(next)[0]));
    row[] = [1e300, 1e-200, 2e-200];
    assert(isNaN(model().predict(next)[0]));
    row[2] = row[1];
    assert(model().predict(next)[0] == 0);
    data[7] = 0;
    assert(isNaN(model().predict(next)[0]));
    import mir.stat.regression.inference;
    auto bounds = model().predictionIntervals(next, 0.95);
    assert(isNaN(bounds[0, 0]) && isNaN(bounds[1, 0]));
    row[2] = 0;
    assert(model().meanConfidenceIntervals(next, 0.95)[0, 0] == 0);
    data[6] = 1;
    data[7] = 1e-17;
    data[4] = 0;
    auto near = model();
    assert(near.rank == 1 && near.predict(x)[1] == 0);
    response[1] = 1;
    row[] = [0.25, 0, 0.25];
    auto interval = model().predictionIntervals(next, 0.95);
    assert(interval[1, 0] > 0 && interval[0, 0] == -interval[1, 0]);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim, map;
    import std.math: fabs, isNaN;
    import std.meta: AliasSeq;
    import std.exception: assertThrown;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // Two dependent predictors, with observations in rows.
        const T[15] data = [1, 3, 1, 2, 5, 2, 3, 7, 3, 4, 9, 4, 5, 11, 5];
        const T[5] y = [2, 5, 5, 8, 9];
        auto x = data[].sliced(5, 3);
        auto fit = rcOls!(OlsStorage.comprehensive)(x.byDim!0, y[]);
        assert(fit.rank == 2 && fit.coefficientCount == 4 && fit.residualDegreesOfFreedom == 3);
        assert(fabs(fit.residualSumOfSquares - T(1.9)) < 128*T.epsilon);
        auto copy = fit;
        fit = typeof(fit).init;
        auto values = copy.rcPredict(x.byDim!0);
        foreach (i; 0 .. 5) assert(fabs(values[i] - copy.fittedValues[i]) < 128*T.epsilon);
        auto report = copy.rcSummary;
        foreach (j; 0 .. 4)
            assert(copy.isAliased(j) == report.isAliased(j));
        assertThrown!RegressionException(ols!(RankPolicy.requireFull)(x.byDim!0, y[]));

        T[5] zeros = 0;
        auto zero = ols!(Intercept.exclude)(zeros[], y[]);
        assert(zero.rank == 0 && zero.residualDegreesOfFreedom == 5);
        assert(zero.residuals == y[] && zero.fittedValues == zeros[]);
        assert(isNaN(zero.covarianceMatrix[0, 0]) && isNaN(zero.fTest.statistic));
        assert(zero.rSquared == 0 && zero.adjustedRSquared == 0);
        zeros[1] = 1;
        auto v = zero.predict(zeros[]);
        assert(v[0] == 0 && isNaN(v[1]));
    }}
    double[3] a = [1, 1, 1], b = [2, 4, 6];
    auto model = ols(a[], b[]);
    size_t reads;
    double read(double v) { ++reads; return v; }
    auto preds = model.predict(a[].sliced.map!read);
    assert(reads == 3 && fabs(preds[0] - 4) < 1e-14);
    auto intervals = model.predictionIntervals(a[].sliced.map!read, 0.95);
    assert(reads == 6 && intervals[0, 0] < 4 && intervals[1, 0] > 4);
    // The user-selected tolerance can truncate a small nonzero direction.
    double[6] data = [1, 0, 0, 1, 1e-8, 0];
    auto x = data[].sliced(2, 3);
    auto near = ols!(Intercept.exclude)(x, b[], 1e-7);
    assert(near.rank == 1 && ols!(Intercept.exclude)(x, b[], 1e-10).rank == 2);
    foreach (i, v; near.predict(x).field) assert(fabs(v - near.fittedValues[i]) < 1e-13);
}

/// Use fully qualified names with a static import.
version(mir_stat_test_regression)
@safe pure unittest
{
    static import mir.stat.regression;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = mir.stat.regression.ols(x[], y[]);
    assert(fit.coefficients == mir.stat.regression.olsCoefficients(x[], y[]));
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto compact = mir.stat.regression.ols!(OlsStorage.compact)(x[], y[]);
    static assert(!__traits(compiles, compact.residuals));
    static assert(!__traits(compiles, compact.design));
    static assert(!__traits(compiles, { compact.coefficients[0] = 1; }));
    auto full = ols!("~ .", OlsStorage.comprehensive)(x[], y[]);
    assert(full.coefficientCount == 2 && full.rank == 2 && full.observations == 3 && full.predictors == 1);
    assert(full.hasIntercept && full.residualDegreesOfFreedom == 1);
    assert(full.coefficients == compact.coefficients);
    assert(full.permutation[0] == 0);
    assert(fabs(full.residualSumOfSquares - 6) < 1e-13);
    assert(fabs(full.explainedSumOfSquares - 8) < 1e-13);
    assert(fabs(full.totalSumOfSquares - 14) < 1e-13);
    assert(fabs(full.residualVariance - 6) < 1e-13);
    assert(fabs(full.residualStandardError - 2.449489742783178) < 1e-13);
    assert(fabs(full.adjustedRSquared - 1.0 / 7) < 1e-13);
    x[] = 42;
    y[] = 42;
    assert(full.design[0, 0] == -1 && full.response[0] == 2);
    assert(tryOls!(RankPolicy.requireFull)(x[], y[]).status == RegressionStatus.rankDeficient);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim;
    import std.math: fabs, isNaN, ldexp, sqrt;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        enum tol = 64 * T.epsilon;
        const T[3] x = [1, 0, 0], y = [3, 4, 0];
        auto zero = ols!"~ . - 1"(x[], y[]);
        assert(!zero.hasIntercept && zero.rank == 1);
        assert(fabs(zero.rSquared - 0.36) < tol);
        assert(fabs(zero.adjustedRSquared - 0.04) < tol);
        assert(zero.totalSumOfSquares == 25);
        assert(zero.residualVariance == 8);
        auto mean = ols!("~ 1", OlsStorage.comprehensive)(x[], y[]);
        assert(mean.design.length == 0 && mean.predictors == 0 && mean.rSquared == 0);
        assert(mean.adjustedRSquared == 0 && mean.explainedSumOfSquares == 0);
        assert(fabs(mean.coefficients[0] - 7.0 / 3) < tol);
        const T[3] same = [7, 7, 7];
        auto flat = ols(x[], same[]);
        assert(isNaN(flat.rSquared) && isNaN(flat.adjustedRSquared));
        assert(flat.residualVariance == 0 && flat.totalSumOfSquares == 0);
        auto saturated = ols(x[0 .. 2], y[0 .. 2]);
        assert(saturated.residualDegreesOfFreedom == 0 && saturated.rSquared == 1);
        assert(isNaN(saturated.residualVariance) && isNaN(saturated.residualStandardError));
        assert(isNaN(saturated.adjustedRSquared));
        assert(saturated.residualSumOfSquares == 0);
        foreach (e; [T.min_exp + 8, T.max_exp - 8])
        {
            const a = ldexp(T(1), e);
            T[3] wide = [3*a, 4*a, 0];
            auto fit = ols!(Intercept.exclude, OlsStorage.compact)(x[], wide[]);
            assert(fabs(fit.rSquared - 0.36) < tol);
            assert(fabs(fit.residualStandardError/a - sqrt(T(8))) < tol);
        }
    }}
    const double[8] rows = [1, 1, 0, 0, 0, 0, 0, 1];
    const double[4] y = [6, 1, 1, 4];
    auto x = rows[].sliced(4, 2).byDim!0;
    auto full = ols!(OlsStorage.comprehensive)(x, y[]);
    auto compact = ols!(OlsStorage.compact)(x, y[]);
    assert(full.permutation[1] == 2 && compact.permutation == full.permutation);
    assert(full.reflectorWeights.length == 3 && full.factorStorage.length == 4);
    foreach (i; 0 .. 3)
    {
        assert(full.offsets[i] == 0 && full.divisors[i] == 1);
        foreach (j; 0 .. 3)
        {
            const r = compact.triangularFactor[i, j];
            assert(r == full.triangularFactor[i, j]);
            assert(r == (i > j ? 0 : full.factorStorage[i, j]));
        }
    }
    assert(tryOls(x, y[1 .. $]).status == RegressionStatus.invalidDimensions);
    static assert(!__traits(compiles, ols!"~ age"(x, y[])));
    static assert(!__traits(compiles, ols!(cast(OlsStorage) -1)(x, y[])));
    const OlsStorage policy = OlsStorage.compact;
    assert(rcOls!policy(x, y[]).coefficients == compact.coefficients);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: fabs, isInfinity;
    // The norm overflows, but the residual standard error fits.
    const m = double.max * 0.75;
    double[4] x = [1, 0, 0, 0], y = [double.min_normal, m, m, m];
    auto fit = ols!(Intercept.exclude)(x[], y[]);
    assert(isInfinity(fit.residualSumOfSquares));
    assert(fabs(fit.residualStandardError / m - 1) < 1e-14);

    // The first fitted value would be 1.2 times double.max.
    double[3] a = [2, 1, 0], b = [double.max, double.max, 0];
    auto failed = tryOls!(Intercept.exclude)(a[], b[]);
    assert(failed.status == RegressionStatus.numericalFailure);
    assert(tryOls!(Intercept.exclude, OlsStorage.compact)(a[], b[]).status ==
        RegressionStatus.success);
}

/// Reference-counted results and views outlive the inputs and the original fit.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    auto line()
    {
        double[3] x = [0, 1, 2], y = [1, 3, 5];
        auto result = tryRcOls!(OlsStorage.comprehensive)(x[], y[]);
        assert(result.status == RegressionStatus.success);
        return result.value;
    }
    auto fit = line();
    auto copy = fit;
    fit = typeof(fit).init;
    auto design = copy.design;
    auto residual = copy.residuals;
    auto beta = copy.coefficients;
    auto order = copy.permutation;
    auto r = copy.triangularFactor;
    copy = typeof(copy).init;
    assert(design[0, 1] == 1 && fabs(residual[1]) < 1e-14);
    assert(fabs(beta[1] - 2) < 1e-14 && order[0] == 0 && fabs(r[0, 0]) > 1);
}

/// Release both retained buffers together.
version(mir_stat_test_regression)
@system nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.experimental.allocator.mallocator: Mallocator;
    double[3] x = [1, 0, 0], y = [2, 4, 6];
    auto result = tryMakeOls!"~ . - 1"(Mallocator.instance, x[], y[]);
    assert(result.status == RegressionStatus.success);
    scope(exit) disposeOls(Mallocator.instance, result.value);
    assert(result.value.coefficients[0] == 2);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.experimental.allocator.mallocator: Mallocator;
    alias S = RegressionStatus;
    static struct Stack
    {
        void[][3] blocks;
        size_t live;
        size_t stop = 3;
        Exception failure;

        void[] allocate(size_t bytes)
        {
            if (live == stop)
            {
                if (failure !is null) throw failure;
                return null;
            }
            auto b = Mallocator.instance.allocate(bytes);
            blocks[live++] = b;
            return b;
        }

        bool deallocate(void[] block) nothrow
        {
            assert(live && blocks[live-1] is block);
            --live;
            return Mallocator.instance.deallocate(block);
        }
    }
    double[3] x = [1, 2, 3], y = [1, 3, 5];
    Stack stack;
    auto model = makeOls!(OlsStorage.comprehensive)(stack, x[], y[]);
    assert(stack.live == 2 && model.design[0, 1] == 2);
    disposeOls(stack, model);
    assert(!stack.live && !model.rank);
    auto failure = new Exception("fit evaluation");
    foreach (i; 0 .. 3)
    {
        stack.stop = i;
        stack.failure = null;
        auto result = tryMakeOls(stack, x[], y[]);
        assert(!stack.live && !result.value.rank);
        assert(result.status == (i == 2 ? S.insufficientWorkspace : S.insufficientStorage));
        stack.failure = failure;
        try
        {
            cast(void) tryMakeOls(stack, x[], y[]);
            assert(0);
        }
        catch (Exception e) assert(e is failure && !stack.live);
    }
    stack.stop = 3;
    double fail(double v) { throw failure; }
    try
    {
        cast(void) tryMakeOls(stack, x[], y[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is failure && !stack.live);
    {
        import mir.stat.regression.linear_combination: linearCombination;
        double[9] raw = [1.5,0,0, 0,1.25,0, 0,1,0];
        auto design = raw[].sliced(3,3);
        auto custom = makeOls!(Intercept.exclude)(stack, design, y[]);
        double[3] w = [0,1.25,1];
        assert(custom.linearCombination(w[]).estimable);
        disposeOls(stack, custom);
        raw[6] = double.min_normal*double.epsilon;
        assert(tryMakeOls!(Intercept.exclude)(stack, design, y[]).status == S.numericalFailure);
        assert(!stack.live);
    }
    auto owner = ols(x[], y[]);
    try
    {
        cast(void) owner.tryMakePredict(stack, x[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is failure && !stack.live);
    stack.stop = 0;
    stack.failure = null;
    assert(owner.tryMakePredict(stack, x[]).status == S.insufficientStorage);
    stack.stop = 3;
    x[] = 1;
    assert(tryMakeOls!(RankPolicy.requireFull)(stack, x[], y[]).status == S.rankDeficient && !stack.live);
    assert(tryRcOls!(RankPolicy.requireFull)(x[], y[]).status == S.rankDeficient);
    auto deficient = ols(x[], y[]);
    stack.stop = 1;
    assert(deficient.tryMakePredict(stack, x[]).status == S.insufficientWorkspace && !stack.live);
    stack.failure = failure;
    try
    {
        cast(void) deficient.tryMakePredict(stack, x[]);
        assert(0);
    }
    catch (Exception e) assert(e is failure && !stack.live);
    stack.stop = 3;
    try
    {
        cast(void) deficient.tryMakePredict(stack, x[].sliced.map!fail);
        assert(0);
    }
    catch (Exception e) assert(e is failure && !stack.live);
    import std.experimental.allocator: dispose;
    auto predictions = deficient.makePredict(stack, x[]);
    assert(stack.live == 1 && predictions.length == 3);
    stack.dispose(predictions.field);
    x[] = 0;
    auto zero = makeOls!(Intercept.exclude)(stack, x[], y[]);
    assert(!zero.rank && zero.isAliased(0) && stack.live == 2);
    disposeOls(stack, zero);
    assert(!stack.live && !zero.coefficientCount);
    auto gc = ols!"~1"(x[], y[]);
    auto rc = rcOls!"~1"(x[], y[]);
    static assert(!__traits(compiles, disposeOls(stack, gc)));
    static assert(!__traits(compiles, disposeOls(stack, rc)));
    static assert(__traits(compiles, disposeOls(stack, model)));
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: ldexp;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        T[2] x = [0, 1], y = [ldexp(T(1), T.mant_dig + 3), 1];
        static foreach (s; AliasSeq!(OlsStorage.standard, OlsStorage.comprehensive))
        {{
            auto saturated = ols!s(x[], y[]);
            assert(saturated.fittedValues == y[]);
            assert(saturated.residuals[0] == 0 && saturated.residuals[1] == 0);
        }}
    }}
    const double tiny = double.min_normal * double.epsilon;
    double[2] axis = [1, 0], response = [ldexp(1.0, -537), 1];
    auto small = ols!(Intercept.exclude)(axis[], response[]);
    assert(small.explainedSumOfSquares == tiny && small.rSquared == tiny);
    response[] = 1.4e-162;
    auto split = ols!(Intercept.exclude)(axis[], response[]);
    assert(split.totalSumOfSquares == tiny && split.rSquared == 0.5);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import std.meta: AliasSeq;
    alias S = RegressionStatus;
    enum full = OlsStorage.comprehensive;
    assert(tryOlsWorkspaceSize!double(1, 1).status == S.insufficientObservations);
    enum limit = size_t.max / double.sizeof;
    assert(tryOlsWorkspaceSize!double(0, limit/3).status == S.invalidDimensions);
    assert(tryOlsWorkspaceSize!(double, full)(0, limit/4).status == S.invalidDimensions);
    // For two slopes plus an intercept a comprehensive fit needs
    // 8*n + 15 elements before the dependency equations are included.
    enum n = (limit - 15) / 8;
    assert(tryOlsWorkspaceSize!(double, Intercept.include, full, RankPolicy.requireFull)(2, n).status ==
        S.success);
    assert(tryOlsWorkspaceSize!(double, full)(2, n).status == S.invalidDimensions);
    static foreach (policy; AliasSeq!(OlsStorage.compact, OlsStorage.standard, full))
    {{
        enum sizes = olsWorkspaceSize!(double, policy)(1, 3);
        double[sizes.result] data;
        double[sizes.work + 1] scratch;
        size_t[sizes.order + 1] order;
        scratch[] = 33;
        order[] = 42;
        data[] = 23;
        double[3] x = [1, 1, 1], y = [1, 2, 3];
        enum strict = olsWorkspaceSize!(double, RankPolicy.requireFull, policy)(1, 3);
        const needed = tryOlsWorkspaceSize!(double, policy)(x[], y[]).value;
        assert(tryOlsWithWorkspace!(RankPolicy.requireFull, policy)(
            x[], y[], data[0 .. strict.result], scratch[], order[]).status == S.rankDeficient);
        assert(tryOlsWithWorkspace!policy(x[], y[0 .. 2], data[], scratch[], order[]).status ==
            S.invalidDimensions);
        assert(tryOlsWithWorkspace!policy(x[], y[], data[], scratch[0 .. needed.work - 1], order[]).status ==
            S.insufficientWorkspace);
        assert(tryOlsWithWorkspace!policy(x[], y[], data[], scratch[], order[2 .. $]).status ==
            S.insufficientWorkspace);
        assert(tryOlsWithWorkspace!policy(x[], y[], data[1 .. $], scratch[], order[]).status ==
            S.invalidStorage);
        assert(tryOlsWithWorkspace!policy(data[0 .. 3], y[], data[], scratch[], order[]).status ==
            S.invalidStorage);
        foreach (v; data) assert(v == 23);
        assert(order[0] == 42 && order[1] == 42);
        auto deficient = tryOlsWithWorkspace!policy(x[], y[], data[], scratch[], order[]);
        assert(deficient.status == S.success && deficient.value.rank == 1);
        scratch[0 .. $-1] = 0;
        double[3] outY;
        assert(deficient.value.tryPredictWithWorkspace(x[], outY[], scratch[]) == S.success);
        assert(outY[1] > 1.99999 && outY[1] < 2.00001);
        assert(deficient.value.tryPredictWithWorkspace(x[], outY[], data[]) == S.invalidStorage);
        x[] = y[];
        auto checked = tryOlsWithWorkspace!policy(x[], y[], data[], scratch[], order[]);
        assert(checked.status == S.success);
        static assert(checked.value.borrowed);
        auto fit = checked.value;
        assert(scratch[$-1] == 33 && order[$-1] == 42);
        scratch[] = 0;
        order[2 .. $] = 7;
        x[] = 0;
        y[] = 0;
        assert(fit.permutation[0] == 0 && fit.permutation[1] == 1);
        assert(fit.triangularFactor[0, 0] != 0);
        static if (policy != OlsStorage.compact)
            assert(fit.fittedValues[0] > 0.9999 && fit.residuals[0] < 1e-12);
        assert(fit.rSquared > 0.999999999999);
        static if (policy == full)
        {
            assert(fit.response[2] == 3 && fit.design[0, 1] == 2);
            assert(fit.factorStorage[0, 0] != 0 && fit.reflectorWeights[0] > 0);
            static assert(!__traits(compiles, { fit.response[0] = 0; }));
        }
    }}
    version(mir_stat_test_lifetime) static assert(!__traits(compiles, {
        auto escape() @safe
        {
            enum size = olsWorkspaceSize!double(1, 3);
            double[3] x, y;
            double[size.result] result;
            double[size.work] work;
            size_t[size.order] order;
            return tryOlsWithWorkspace(x[], y[], result[], work[], order[]);
        }
    }));
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression.errors: RegressionException;
    import std.exception: assertThrown;
    enum sizes = olsWorkspaceSize!(double, "~ . - 1")(1, 2);
    double[sizes.result] data;
    double[sizes.work] work;
    size_t[sizes.order] order;
    double[2] x = [1, 0], y = [2, 3];
    auto fit = olsWithWorkspace!"~ . - 1"(x[], y[], data[], work[], order[]);
    assert(fit.coefficients[0] == 2);
    assertThrown!RegressionException(olsWithWorkspace!"~ . - 1"(
        x[], y[], data[], work[1 .. $], order[]));
    assertThrown!RegressionException(olsWorkspaceSize!double(2, 1));
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    alias S = RegressionStatus;
    enum spec = Intercept.exclude;
    enum policy = OlsStorage.comprehensive;
    enum sizes = olsWorkspaceSize!(double, spec, policy)(1, 4);
    auto size = tryOlsWorkspaceSize!(double, spec, policy)(1, 4);
    assert(size.status == S.success && size.value == sizes);
    double[sizes.result] data;
    double[sizes.work] work;
    size_t[sizes.order] order;
    double[4] x = [1, 2, 2, 0], y = [1, 2, 3, 4];
    auto first = tryOlsWithWorkspace!(spec, policy)(x[], y[], data[], work[], order[]);
    assert(first.status == S.success);
    auto saved = data;
    auto pivot = order[0];
    // The first residual is 10/9 times double.max. The projection fits.
    y[0] = double.max;
    y[1 .. 3] = -double.max / 2;
    y[3] = double.min_normal;
    auto failed = tryOlsWithWorkspace!(spec, policy)(x[], y[], data[], work[], order[]);
    assert(failed.status == S.numericalFailure && data == saved && order[0] == pivot);
    assert(first.value.response[3] == 4);
    assert(tryRcOls!(spec, OlsStorage.compact)(x[], y[]).status == S.success);
}

/// Predict from compact storage with predictors in rows.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs;
    const double[8] x = [0, 1, 0, 1, 0, 0, 1, 1];
    const double[4] y = [2, 5, 1, 4];
    auto fit = ols!(OlsStorage.compact)(x[].sliced(2, 4), y[]);
    const double[4] newX = [2, 3, 1, 0];
    auto predictions = fit.predict(newX[].sliced(2, 2));
    assert(fabs(predictions[0] - 7) < 1e-13);
    assert(fabs(predictions[1] - 11) < 1e-13);
}

version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: byDim, map;
    import std.math: fabs;
    alias S = RegressionStatus;
    enum sizes = olsWorkspaceSize!double(1, 3);
    double[sizes.result] data;
    double[sizes.work] work;
    size_t[sizes.order] order;
    double[3] x = [1e12, 1e12 + 1, 1e12 + 2], y = [1, 4, 7];
    auto checked = tryOlsWithWorkspace(x[], y[], data[], work[], order[]);
    assert(checked.status == S.success);
    auto fit = checked.value;
    double[3] prediction;
    auto status = fit.tryPredictWithWorkspace(x[].sliced.map!"a + 1",
        prediction[], work[]);
    assert(status == S.success);
    foreach (i; 0 .. 3) assert(fabs(prediction[i] - (4 + 3*i)) < 1e-13);
    auto expected = fit.tryRcPredict(x[].sliced(3, 1).byDim!0);
    assert(expected.status == S.success && fabs(expected.value[1] - 4) < 1e-13);
    assert(fit.tryPredictWithWorkspace(x[], prediction[], work[0 .. 2]) == S.insufficientWorkspace);
    assert(fit.tryPredictWithWorkspace(x[], prediction[0 .. 2], work[]) == S.invalidStorage);
    assert(fit.tryPredictWithWorkspace(x[], prediction[], prediction[]) == S.invalidStorage);
    assert(fit.tryPredictWithWorkspace(x[], x[], work[]) == S.invalidStorage);
    assert(fit.tryPredictWithWorkspace(x[], prediction[], data[]) == S.invalidStorage);
    assert(fit.tryPredictWithWorkspace(x[], data[0 .. 3], work[]) == S.invalidStorage);
    assert(fit.tryPredictWithWorkspace(x[0 .. 0], prediction[0 .. 0], work[]) == S.success);
    prediction[] = 42;
    x[2] = double.nan;
    assert(fit.tryPredictWithWorkspace(x[], prediction[], work[]) == S.nonfiniteInput);
    assert(prediction[0] == 42 && prediction[2] == 42);
    x[2] = double.max;
    assert(fit.tryPredictWithWorkspace(x[], prediction[], work[]) == S.numericalFailure);
    assert(prediction[0] == 42 && prediction[2] == 42);
    OlsFit!double empty;
    assert(empty.tryRcPredict(x[]).status == S.uninitialized);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.ndslice.slice: sliced;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    import std.math: fabs;
    import mir.stat.regression.errors: RegressionException;
    import std.exception: assertThrown;
    alias S = RegressionStatus;
    double[3] x = [1, 2, 3], y = [2, 4, 6];
    auto fit = rcOls!"~ . - 1"(x[], y[]);
    double[3] outp, scratch;
    fit.predictWithWorkspace(x[], outp[], scratch[]);
    auto custom = fit.makePredict(Mallocator.instance, x[]);
    scope(exit) Mallocator.instance.dispose(custom.field);
    assert(custom == outp[] && fit.rcPredict(x[]) == custom);
    assert(fabs(outp[2] - 6) < 1e-14);
    assertThrown!RegressionException(fit.predict(x[].sliced(3, 1)));
    auto empty = fit.tryPredict(x[0 .. 0]);
    assert(empty.status == S.success && !empty.value.length);
    auto mean = ols!"~ 1"(x[], y[]);
    assert(fabs(mean.predict(x[])[0] - 4) < 1e-14);
    x[1] = double.nan;
    assert(fit.tryMakePredict(Mallocator.instance, x[]).status == S.nonfiniteInput);
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map, universal;
    import mir.ndslice.dynamic: reversed;
    import std.math: fabs;
    size_t reads;
    double read(double x) @safe { ++reads; return x; }
    double[6] data = [1, 2, 3, 0, 1, 0];
    double[3] y = [2, 9, 6];
    const fit = ols!(OlsStorage.comprehensive)(data[].sliced(2, 3).map!read, y[].sliced.map!read);
    assert(reads == 9);
    auto predicted = fit.predict(fit.design.universal.reversed!1.map!read);
    assert(reads == 15);
    foreach (i; 0 .. 3) assert(fabs(predicted[i] - y[2 - i]) < 1e-13);
    double[3] output = [42, 42, 42], work;
    auto failure = new Exception("prediction failed");
    double fail(double v) @safe { if (v == 3) throw failure; return v; }
    try
    {
        cast(void) fit.tryPredictWithWorkspace(fit.design.map!fail, output[], work[]);
        assert(0);
    }
    catch (Exception e) assert(e is failure && output[0] == 42 && output[2] == 42);
}

version(mir_stat_test_regression)
@safe unittest
{
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.math: fabs;
    double[3] x = [0, 1, 2], y = [1, 4, 7], output, work;
    auto model = rcOls(x[], y[]);
    double replace(double value) @safe
    {
        model = typeof(model).init;
        return value;
    }
    auto predictions = model.predict(x[].sliced.map!replace);
    assert(!model.rank);
    foreach (i; 0 .. 3) assert(fabs(predictions[i] - y[i]) < 1e-13);
    model = rcOls(x[], y[]);
    model.predictWithWorkspace(x[].sliced(1, 3).map!replace, output[], work[]);
    assert(!model.rank && output[] == predictions);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: fabs, ldexp;
    import mir.ndslice.slice: sliced;
    const m = double.max / 16;
    double[3] x = [2, 2.5, 3], y = [5*m, 10*m, 15*m];
    double[1] at = [0];
    assert(fabs(ols(x[], y[]).predict(at[])[0] / m + 15) < 1e-13);
    double[3] large = [8*m, 10*m, 12*m], small = [1, 1.25, 1.5];
    at[0] = -double.max;
    assert(fabs(ols(large[], small[]).predict(at[])[0] + 2) < 1e-13);
    double[2] slopes = [2, -2], point = [double.max, double.max];
    double[4] identity = [1, 0, 0, 1];
    auto fit = ols!(Intercept.exclude)(identity[].sliced(2, 2), slopes[]);
    assert(fit.predict(point[].sliced(2, 1))[0] == 0);
    double[1] big = [ldexp(1.0, 1022)], tiny = [ldexp(3.0, -54)];
    auto sub = ols!(Intercept.exclude)(big[], tiny[]);
    assert(sub.predict(big[])[0] == tiny[0]);

    // The large contributions cancel exactly. A common exponent for
    // all three products would underflow the unit contribution.
    double[9] eye = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const p = ldexp(1.0, 700), q = ldexp(1.0, 1000);
    double[3] b = [p, 1, -p], atPoint = [q, 1, q];
    foreach (i; 0 .. 3)
    {
        import std.algorithm.mutation: swap;
        swap(b[1], b[i]);
        swap(atPoint[1], atPoint[i]);
        auto model = ols!(Intercept.exclude)(eye[].sliced(3, 3), b[]);
        assert(model.predict(atPoint[].sliced(3, 1))[0] == 1);
        swap(b[1], b[i]);
        swap(atPoint[1], atPoint[i]);
    }
    auto extreme = ols!(Intercept.exclude)(eye[].sliced(3, 3), b[]);
    atPoint[1] = 1 / p; // The scaled term is smaller than double.min_normal.
    assert(extreme.predict(atPoint[].sliced(3, 1))[0] == 1 / p);
    atPoint[2] = 0;
    assert(extreme.tryPredict(atPoint[].sliced(3, 1)).status == RegressionStatus.numericalFailure);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import std.math: ldexp;
    import std.meta: AliasSeq;
    // The fitted line is exactly y = x. Subtracting the training offset
    // from a distant predictor first would round away the predictor.
    foreach (h; [ldexp(1.0, 52), -ldexp(1.0, 52)])
    {
        double[4] x = [h, h+1, h+2, h+3];
        double[6] points = [0, 0.01, 0.1, 0.25, 0.375, -0.125], results, work;
        static foreach (policy; AliasSeq!(OlsStorage.compact, OlsStorage.standard,
            OlsStorage.comprehensive))
        {{
            auto fit = ols!policy(x[], x[]);
            assert(fit.predict(points[]).field == points[]);
            assert(fit.tryPredictWithWorkspace(points[], results[], work[]) == RegressionStatus.success);
            assert(results[] == points[]);
        }}
    }
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    // A large term cancels two half-sized terms. The unit contribution
    // must survive even when those terms straddle a scale boundary.
    double[25] eye = 0;
    foreach (i; 0 .. 5) eye[6*i] = 1;
    double[5] y = [1, 1, -1, -1, -1];
    auto fit = ols!(Intercept.exclude)(eye[].sliced(5, 5), y[]);
    foreach (e; [767, 768, 769, -767, -768, -769])
    {
        const p = ldexp(1.0, e);
        const small = e > 0 ? 1.0 : ldexp(1.0, -950);
        double[5] point = [p, small, p/2, p/2, 0];
        assert(fit.predict(point[].sliced(5, 1))[0] == small);
        // The second addition rounds off one ulp of p. That correction
        // must also survive when carried from the larger scale.
        const ulp = p * double.epsilon;
        point = [p, p + ulp, p, p/2, p/2];
        assert(fit.predict(point[].sliced(5, 1))[0] == ulp);
    }
}

version(mir_stat_test_regression)
@safe pure nothrow unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.topology: map;
    import std.meta: AliasSeq;
    alias S = RegressionStatus;

    // Two simultaneous dependencies. Opaque inputs must be read once
    // even if a correction or a normalization revisits a training row.
    const double[24] data = [
        0,1,0,2,3,2, 0,0,1,1,4,3, 0,1,1,3,7,5, 0,3,5,11,29,21];
    const double[6] y = [1,3,4,5,0,3];
    auto x = data[].sliced(4,6);
    size_t reads;
    double read(double v) { ++reads; return v; }
    auto mapped = x.map!read;
    static foreach (policy; AliasSeq!(OlsStorage.compact, OlsStorage.standard, OlsStorage.comprehensive))
    {{
        enum sizes = olsWorkspaceSize!(double, policy)(4, 6);
        double[sizes.result] result;
        double[sizes.work] scratch;
        size_t[sizes.order] order;
        reads = 0;
        const direct = tryOlsWorkspaceSize!(double, policy)(x, y[]);
        const computed = tryOlsWorkspaceSize!(double, policy)(mapped, y[]);
        assert(reads == 0 && computed.status == S.success && computed.value == sizes);
        assert(direct.status == S.success && direct.value.result == sizes.result);
        assert(direct.value.work + (policy == OlsStorage.comprehensive ? 0 : 24) == sizes.work);
        assert(tryOlsWorkspaceSize!(double, policy)(x, y[1 .. $]).status == S.invalidDimensions);
        assert(tryOlsWithWorkspace!policy(mapped, y[], result[], scratch[1 .. $], order[]).status ==
            S.insufficientWorkspace && reads == 0);
        auto model = tryOlsWithWorkspace!policy(mapped, y[], result[], scratch[], order[]);
        assert(model.status == S.success && model.value.rank == 3 && reads == 24);
        scratch[] = double.nan;
        double[5] w = [0,1,2,3,13];
        auto valid = model.value.tryLinearCombinationWithWorkspace(w[], scratch[]);
        assert(valid.status == S.success && valid.value.estimable);
        foreach (j; 3 .. 5)
        {
            ++w[j];
            auto invalid = model.value.tryLinearCombinationWithWorkspace(w[], scratch[]);
            assert(invalid.status == S.success && !invalid.value.estimable);
            --w[j];
        }
        auto directFit = tryOlsWithWorkspace!policy(x, y[], result[], scratch[0 .. direct.value.work], order[]);
        assert(directFit.status == S.success && directFit.value.rank == 3);
    }}
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import mir.ndslice.dynamic: transposed;
    import mir.ndslice.topology: byDim, universal;
    import std.math: isFinite, isNaN;
    const double[18] data = [
        0,1,0,2,3,2, 0,0,1,1,4,3, 1e-6,1.000002,1.000003,3.000004,7.000005,5.000006];
    const double[6] y = [1,3,4,5,0,3];
    auto x = data[].sliced(3,6);
    auto rows = x.universal.transposed.byDim!0;
    assert(olsWorkspaceSize!double(rows, y[]) == olsWorkspaceSize!double(x, y[]));
    assert(ols(x, y[]).rank == 4);
    auto fit = rcOls(rows, y[], 0.001);
    auto copy = fit;
    fit = typeof(fit).init;
    assert(copy.rank == 3);
    auto points = copy.predict(x);
    auto intervals = copy.meanConfidenceIntervals(x, 0.95);
    foreach (i; 0 .. 6)
    {
        assert(isFinite(points[i]) && isFinite(intervals[0,i]));
        foreach (scale; [1.0, -0x1p-200, 0x1p200])
        {
            double[4] w = [scale, scale*x[0,i], scale*x[1,i], scale*x[2,i]];
            assert(!copy.linearCombination(w[]).estimable);
        }
    }
    double[3] outside = [0,0,1];
    assert(isNaN(copy.predict(outside[].sliced(3,1))[0]));

    // A failed dependency solve must preserve an earlier caller-owned fit.
    enum sizes = olsWorkspaceSize!(double, Intercept.exclude)(3, 3);
    double[sizes.result] result;
    double[sizes.work] scratch;
    size_t[sizes.order] order;
    double[9] raw = [1.5,0,0, 0,1.25,0, 0,1,0];
    auto design = raw[].sliced(3,3);
    auto first = olsWithWorkspace!(Intercept.exclude)(design, y[0 .. 3], result[], scratch[], order[]);
    const saved = result;
    const indices = order;
    raw[6] = double.min_normal*double.epsilon;
    auto failed = tryOlsWithWorkspace!(Intercept.exclude)(design, y[0 .. 3], result[], scratch[], order[]);
    assert(failed.status == RegressionStatus.numericalFailure);
    foreach (i,v; saved) assert(v is result[i]);
    assert(order[0 .. 3] == indices[0 .. 3]);
    double[3] valid = [0,1.25,1];
    assert(first.linearCombination(valid[]).estimable);

    // The initial quotient is normal, but the correction requires
    // dividing the smallest subnormal by 1.75.
    raw[0] = 1.75;
    raw[6] = double.min_normal*(1.75 + 6*double.epsilon);
    assert(tryOls!(Intercept.exclude, OlsStorage.comprehensive)(design, y[0 .. 3]).status ==
        RegressionStatus.numericalFailure);
}
