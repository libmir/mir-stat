/++
Status and exception types shared by regression routines.

License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.errors;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

// Older supported frontends may lack the compiler-recognized attribute.
static if (__traits(compiles, { import core.attribute: mustuse; }))
    import core.attribute: mustuse;
else
    private enum mustuse;

/// Compare a checked operation's status explicitly with `RegressionStatus.success`.
@mustuse struct RegressionStatus
{
    private enum Code : ubyte
    {
        uninitialized, success, invalidDimensions, insufficientObservations,
        invalidTolerance, nonfiniteInput, rankDeficient, numericalFailure,
        invalidStorage, insufficientWorkspace, insufficientStorage, invalidConfidenceLevel,
        invalidPredictorNames, invalidPrecision
    }

    private Code code;

    private this(Code code) @safe pure nothrow @nogc
    {
        this.code = code;
    }

    /// Default initialization does not signify success.
    enum uninitialized = RegressionStatus(Code.uninitialized);
    /// The operation succeeded.
    enum success = RegressionStatus(Code.success);
    /// Incompatible shapes, no coefficients, or unrepresentable storage size.
    enum invalidDimensions = RegressionStatus(Code.invalidDimensions);
    /// Fewer observations than coefficients.
    enum insufficientObservations = RegressionStatus(Code.insufficientObservations);
    /// Invalid relative rank tolerance.
    enum invalidTolerance = RegressionStatus(Code.invalidTolerance);
    /// Confidence level must be strictly between zero and one.
    enum invalidConfidenceLevel = RegressionStatus(Code.invalidConfidenceLevel);
    /// Supply one nonempty, single-line UTF-8 name per predictor or omit the names.
    enum invalidPredictorNames = RegressionStatus(Code.invalidPredictorNames);
    /// Summary precision must be between 1 and 36 significant digits.
    enum invalidPrecision = RegressionStatus(Code.invalidPrecision);
    /// A regression input, including a weight or null value, is NaN or infinite.
    enum nonfiniteInput = RegressionStatus(Code.nonfiniteInput);
    /// The numerical rank is smaller than the number of coefficients.
    enum rankDeficient = RegressionStatus(Code.rankDeficient);
    /// Factorization, solution or conversion to original units failed.
    enum numericalFailure = RegressionStatus(Code.numericalFailure);
    /// Incorrect length, misalignment or overlapping writable storage.
    enum invalidStorage = RegressionStatus(Code.invalidStorage);
    /// At least one scratch buffer is too short.
    enum insufficientWorkspace = RegressionStatus(Code.insufficientWorkspace);
    /// The allocator returned too little storage for the result.
    enum insufficientStorage = RegressionStatus(Code.insufficientStorage);

    /// Throw a RegressionException on failure, otherwise return normally.
    void orThrow()() const @safe pure
    {
        checkRegressionStatus(this);
    }
}

/// Checked result. Inspect `status` before using `value`, or call `orThrow`.
@mustuse struct RegressionResult(R)
{
    /// Outcome of the calculation.
    RegressionStatus status;
    /// The ordinary return value on success and R.init on failure.
    R value;

    /// Return the value or throw a RegressionException carrying the same status.
    R orThrow() return scope
    {
        status.orThrow();
        return value;
    }
}

/// Failure reported by the throwing regression functions.
final class RegressionException : Exception
{
    /// The corresponding checked operation's failure status.
    immutable RegressionStatus status;

    private this(RegressionStatus status, string message) @safe pure nothrow @nogc
    {
        super(message);
        this.status = status;
    }
}

// Unwrapping must preserve the value on success and the exact code on failure.
version(mir_stat_test_regression)
@safe pure unittest
{
    import std.traits: EnumMembers;
    alias Code = RegressionStatus.Code;
    foreach (code; [EnumMembers!Code])
    {
        auto result = RegressionResult!int(RegressionStatus(code), 42);
        try
        {
            auto value = result.orThrow();
            assert(code == Code.success && value == 42);
        }
        catch (RegressionException e)
        {
            assert(code != Code.success);
            assert(e.status.code == code && e.msg.length);
        }
    }
}

package void checkRegressionStatus()(RegressionStatus status) @safe pure
{
    final switch (status.code)
    {
        case RegressionStatus.Code.success: return;
        case RegressionStatus.Code.uninitialized:
            throw new RegressionException(status, "Uninitialized regression result");
        case RegressionStatus.Code.invalidDimensions:
            throw new RegressionException(status, "Invalid regression dimensions");
        case RegressionStatus.Code.insufficientObservations:
            throw new RegressionException(status, "Fewer observations than coefficients");
        case RegressionStatus.Code.invalidTolerance:
            throw new RegressionException(status, "Invalid relative rank tolerance");
        case RegressionStatus.Code.invalidConfidenceLevel:
            throw new RegressionException(status, "Confidence level must be strictly between zero and one");
        case RegressionStatus.Code.invalidPredictorNames:
            throw new RegressionException(status, "Expected one nonempty UTF-8 name without ASCII controls or line breaks per predictor");
        case RegressionStatus.Code.invalidPrecision:
            throw new RegressionException(status, "Expected 1 to 36 significant digits");
        case RegressionStatus.Code.nonfiniteInput:
            throw new RegressionException(status, "Nonfinite regression input");
        case RegressionStatus.Code.rankDeficient:
            throw new RegressionException(status, "Rank-deficient regression design");
        case RegressionStatus.Code.numericalFailure:
            throw new RegressionException(status, "Numerical failure in regression");
        case RegressionStatus.Code.invalidStorage:
            throw new RegressionException(status, "Invalid or overlapping regression storage");
        case RegressionStatus.Code.insufficientWorkspace:
            throw new RegressionException(status, "Insufficient regression workspace");
        case RegressionStatus.Code.insufficientStorage:
            throw new RegressionException(status, "Insufficient regression result storage");
    }
}
