/++
Classical ordinary least squares inference.

Import `mir.stat.regression` to call these functions on any fitted model,
including a compact fit. All coefficient results follow the original
predictor order with the optional intercept first. Estimating the error
variance requires positive residual degrees of freedom. With none, the
fit remains valid and the corresponding statistics are NaN.

The ordinary functions return GC-owned results. The `rc` variants share
ownership through reference counting. Pass a custom allocator after the
fit to a `make` variant and dispose the entire result field once after
its last use. Allocators must supply disjoint, aligned blocks of the
requested sizes and support nonthrowing disposal. Allocator exceptions
propagate. The `try` variants return a checked result or status.

Workspace calls accept flat output and scratch arrays, in that order.
Matrices use row-major storage. Supply exactly the result length and at
least that many scratch elements plus the coefficient count. Both used
buffers must be disjoint from one another and the fit. On failure only
scratch may change. Ordinary array workspace calls allocate no memory.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.inference;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

import mir.stat.internal.linearAlgebra.allocation: Allocation, AllocatedSlice;
import mir.stat.regression.errors: RegressionResult, RegressionStatus;
import mir.stat.regression.coefficients: regressionBuffer;
import mir.stat.regression.fit: OlsFit;
import mir.stat.regression.internal.inference: Measure, coefficientsInto;
import mir.stat.regression.internal.ols: validateResult;
import std.traits: isInstanceOf, Unqual;

private enum isFit(M) = isInstanceOf!(OlsFit, Unqual!M);
private alias Scalar(M) = Unqual!(typeof(M.init.coefficients[0]));

private template CoefficientAPI(Measure what)
{
    enum matrix = what == Measure.covariance;

    auto get(M)(scope auto ref const M fit) if (isFit!M)
    {
        return checked(fit).orThrow();
    }

    auto checked(M)(scope auto ref const M fit) if (isFit!M)
    {
        int unused;
        return allocateResult!(Allocation.gc)(fit, unused);
    }

    auto rc(M)(scope auto ref const M fit) if (isFit!M)
    {
        return checkedRc(fit).orThrow();
    }

    auto checkedRc(M)(scope auto ref const M fit) if (isFit!M)
    {
        int unused;
        return allocateResult!(Allocation.rc)(fit, unused);
    }

    auto make(M, A)(scope auto ref const M fit, auto ref A allocator) if (isFit!M)
    {
        return checkedMake(fit, allocator).orThrow();
    }

    auto checkedMake(M, A)(scope auto ref const M fit, auto ref A allocator) if (isFit!M)
    {
        return allocateResult!(Allocation.custom)(fit, allocator);
    }

    private auto allocateResult(Allocation policy, M, A)(scope ref const M model, ref A allocator)
    {
        static if (policy == Allocation.custom) import std.experimental.allocator: dispose;
        alias T = Scalar!M;
        alias Result = RegressionResult!(AllocatedSlice!(policy, T, matrix ? 2 : 1));
        // Keep RC storage alive if an allocator replaces the original fit.
        scope auto fit = model;
        const k = fit.rank;
        if (!k) return Result(RegressionStatus.uninitialized);
        const count = matrix ? k*k : k;
        auto status = RegressionStatus.success;
        auto output = regressionBuffer!(policy, T)(allocator, count,
            RegressionStatus.insufficientStorage, status);
        if (status != RegressionStatus.success) return Result(status);
        static if (policy == Allocation.custom) bool transferred;
        scope(exit) static if (policy == Allocation.custom)
            if (!transferred) allocator.dispose(output.field);
        auto work = regressionBuffer!(policy, T)(allocator, k,
            RegressionStatus.insufficientWorkspace, status);
        if (status != RegressionStatus.success) return Result(status);
        scope(exit) static if (policy == Allocation.custom) allocator.dispose(work.field);
        static if (policy == Allocation.custom)
        {
            status = validateResult(fit.values.lightScope.field, fit.order.lightScope.field,
                output.field, work.field);
            if (status != RegressionStatus.success) return Result(status);
        }
        status = coefficientsInto!what(fit, output.lightScope.field, work.lightScope.field);
        if (status != RegressionStatus.success) return Result(status);
        static if (matrix)
        {
            import mir.ndslice.topology: reshape;
            int error;
            auto value = output.reshape([cast(ptrdiff_t) k, cast(ptrdiff_t) k], error);
            assert(!error);
        }
        else alias value = output;
        static if (policy == Allocation.custom) transferred = true;
        return Result(status, value);
    }

    void workspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work)
        if (isFit!M && is(T == Scalar!M))
    {
        checkedWorkspace(fit, output, work).orThrow();
    }

    RegressionStatus checkedWorkspace(M, T)(scope auto ref const M fit, scope T[] output, scope T[] work)
        if (isFit!M && is(T == Scalar!M))
    {
        const k = fit.rank;
        if (!k) return RegressionStatus.uninitialized;
        const count = matrix ? k*k : k;
        if (output.length != count) return RegressionStatus.invalidStorage;
        if (work.length < count + k) return RegressionStatus.insufficientWorkspace;
        auto status = validateResult(fit.values.lightScope.field, fit.order.lightScope.field,
            output, work[0 .. count+k]);
        if (status != RegressionStatus.success) return status;
        auto staged = work[0 .. count];
        status = coefficientsInto!what(fit, staged, work[count .. count+k]);
        if (status == RegressionStatus.success) output[] = staged[];
        return status;
    }
}

/// Classical coefficient covariance matrix of shape k by k for k coefficients.
alias covarianceMatrix = CoefficientAPI!(Measure.covariance).get;
/// ditto
alias tryCovarianceMatrix = CoefficientAPI!(Measure.covariance).checked;
/// ditto
alias rcCovarianceMatrix = CoefficientAPI!(Measure.covariance).rc;
/// ditto
alias tryRcCovarianceMatrix = CoefficientAPI!(Measure.covariance).checkedRc;
/// ditto
alias makeCovarianceMatrix = CoefficientAPI!(Measure.covariance).make;
/// ditto
alias tryMakeCovarianceMatrix = CoefficientAPI!(Measure.covariance).checkedMake;
/// ditto
alias covarianceMatrixWithWorkspace = CoefficientAPI!(Measure.covariance).workspace;
/// ditto
alias tryCovarianceMatrixWithWorkspace = CoefficientAPI!(Measure.covariance).checkedWorkspace;

/// Coefficient standard errors, computed without forming the covariance matrix.
alias standardErrors = CoefficientAPI!(Measure.errors).get;
/// ditto
alias tryStandardErrors = CoefficientAPI!(Measure.errors).checked;
/// ditto
alias rcStandardErrors = CoefficientAPI!(Measure.errors).rc;
/// ditto
alias tryRcStandardErrors = CoefficientAPI!(Measure.errors).checkedRc;
/// ditto
alias makeStandardErrors = CoefficientAPI!(Measure.errors).make;
/// ditto
alias tryMakeStandardErrors = CoefficientAPI!(Measure.errors).checkedMake;
/// ditto
alias standardErrorsWithWorkspace = CoefficientAPI!(Measure.errors).workspace;
/// ditto
alias tryStandardErrorsWithWorkspace = CoefficientAPI!(Measure.errors).checkedWorkspace;

/// Infer coefficients from a compact fit.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.math: fabs, sqrt;
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols!(OlsStorage.compact)(x[], y[]);
    auto se = fit.standardErrors;
    auto cov = fit.covarianceMatrix;
    assert(fabs(se[0] - sqrt(2.0)) < 1e-13 && fabs(se[1] - sqrt(3.0)) < 1e-13);
    assert(fabs(cov[0, 0] - 2) < 1e-13 && fabs(cov[1, 1] - 3) < 1e-13);
    assert(fabs(cov[0, 1]) < 1e-13 && cov[0, 1] == cov[1, 0]);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.ndslice.slice: sliced;
    import mir.stat.regression;
    import std.math: fabs, isNaN, ldexp;
    import std.meta: AliasSeq;
    static foreach (T; AliasSeq!(float, double, real))
    {{
        // The two baseline observations have mean 1 and variance 2.
        // The slopes are (y[1] - y[2])/2 and y[2] minus that mean.
        T[8] x = [10, 12, 10, 10, 0, 1, 1, 0];
        T[4] y = [0, 5, 3, 2];
        T[9] expected = [101, -10, 9, -10, 1, -1, 9, -1, 3];
        const fit = rcOls!(OlsStorage.comprehensive)(x[].sliced(2, 4), y[]);
        assert(fit.permutation[1] == 2);
        auto cov = fit.rcCovarianceMatrix;
        auto se = fit.tryRcStandardErrors.orThrow();
        assert(cov.length!0 == 3 && cov.length!1 == 3);
        foreach (i; 0 .. 3)
        {
            assert(fabs(se[i] * se[i] / cov[i, i] - 1) < 8 * T.epsilon);
            foreach (j; 0 .. 3)
                assert(fabs(cov[i, j] / expected[3*i+j] - 1) < 128 * T.epsilon);
        }
        auto saturated = ols(y[0 .. 2], y[0 .. 2]);
        assert(isNaN(saturated.standardErrors[0]) && isNaN(saturated.covarianceMatrix[1, 1]));

        // Variance and inverse predictor scale need not be representable
        // separately. The slope and its standard error are both one.
        foreach (e; [T.max_exp - 4, T.min_exp + 4])
        {
            const a = ldexp(T(1), e);
            T[2] axis = [a, 0], response = [a, a];
            auto scaled = ols!"~ . - 1"(axis[], response[]);
            assert(scaled.standardErrors[0] == 1 && scaled.covarianceMatrix[0, 0] == 1);
        }
    }}
}

/// Compute a covariance matrix using only stack buffers.
version(mir_stat_test_regression)
@safe pure nothrow @nogc unittest
{
    import mir.stat.regression;
    import std.math: fabs;
    enum size = olsWorkspaceSize!double(1, 3);
    double[3] x = [10, 11, 12], y = [2, 1, 6];
    double[size.result] data;
    double[size.work] work;
    size_t[size.order] order;
    auto model = tryOlsWithWorkspace(x[], y[], data[], work[], order[]);
    assert(model.status == RegressionStatus.success);
    double[4] covariance;
    double[6] scratch;
    auto status = model.value.tryCovarianceMatrixWithWorkspace(covariance[], scratch[]);
    assert(status == RegressionStatus.success);
    assert(fabs(covariance[0] - 365) < 1e-11 && fabs(covariance[1] + 33) < 1e-12);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import std.exception: assertThrown;
    alias S = RegressionStatus;
    OlsFit!double empty;
    assert(empty.tryStandardErrors.status == S.uninitialized);
    assertThrown!RegressionException(empty.covarianceMatrix);
    double[3] x = [0, 1, 2], y = [2, 1, 6];
    auto fit = ols(x[], y[]);
    double[2] outp = 42;
    double[4] work;
    assert(empty.tryStandardErrorsWithWorkspace(outp[], work[]) == S.uninitialized);
    assert(fit.tryCovarianceMatrixWithWorkspace(outp[], work[]) == S.invalidStorage);
    assert(fit.tryStandardErrorsWithWorkspace(outp[], work[1 .. $]) == S.insufficientWorkspace);
    assert(fit.tryStandardErrorsWithWorkspace(work[0 .. 2], work[]) == S.invalidStorage);
    assert(outp[0] == 42 && outp[1] == 42);
    fit.standardErrorsWithWorkspace(outp[], work[]);
    assert(outp[] == fit.standardErrors);

    import mir.ndslice.slice: sliced;
    import std.math: ldexp;
    const tiny = ldexp(1.0, -600);
    double[6] a = [1, 0, 0, 1, tiny, 0];
    double[3] b = [0, 0, tiny];
    auto ill = ols!"~ . - 1"(a[].sliced(2, 3), b[], 0);
    assert(ill.covarianceMatrix.field == [1.0, -1, -1, 1]);
    // A still smaller pivot makes even the first solve unrepresentable.
    a[4] = ldexp(1.0, -1070);
    auto singular = ols!"~ . - 1"(a[].sliced(2, 3), b[], 0);
    outp[] = 42;
    assert(singular.tryStandardErrorsWithWorkspace(outp[], work[]) == S.numericalFailure);
    assert(outp[0] == 42 && outp[1] == 42);
}

version(mir_stat_test_regression)
@system unittest
{
    import mir.stat.regression;
    import std.experimental.allocator: dispose;
    import std.experimental.allocator.mallocator: Mallocator;
    alias S = RegressionStatus;
    static struct Stack
    {
        void[][2] blocks;
        size_t live;
        size_t capacity;
        Exception failure;

        void[] allocate(size_t bytes)
        {
            if (live == capacity)
            {
                if (failure !is null) throw failure;
                return null;
            }
            return blocks[live++] = Mallocator.instance.allocate(bytes);
        }

        bool deallocate(void[] block) nothrow
        {
            assert(live && blocks[live-1] is block);
            --live;
            return Mallocator.instance.deallocate(block);
        }
    }
    double[3] x = [-1, 0, 1], y = [2, 1, 6];
    auto fit = ols(x[], y[]);
    Stack stack;
    assert(fit.tryMakeCovarianceMatrix(stack).status == S.insufficientStorage);
    stack.capacity = 1;
    assert(fit.tryMakeStandardErrors(stack).status == S.insufficientWorkspace && !stack.live);
    stack.failure = new Exception("inference allocation");
    try
    {
        cast(void) fit.tryMakeStandardErrors(stack);
        assert(0);
    }
    catch (Exception e) assert(e is stack.failure && !stack.live);
    stack.capacity = 2;
    auto cov = fit.makeCovarianceMatrix(stack);
    assert(stack.live == 1 && cov == fit.covarianceMatrix);
    stack.dispose(cov.field);
    assert(!stack.live);
}
