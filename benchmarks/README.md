# Statistical benchmarks

Run from the repository root:

```sh
dub run mir-stat:benchmarks --build=release --compiler=ldc2 -- --function=correlation --transform=standardize --algorithms=all --iterations=10000 --rounds=10 --warmup=10 --size=1000 --seed=5489
```

Use `--function=all` (the default) to run skewness, kurtosis, covariance, and
correlation. Use `--help` to list options. DMD is also supported with
`--compiler=dmd`. Use a release build for performance measurements.

Each unweighted statistics comparison uses `double` and
`Summation.fast`. Iterations and size default to 10000 and 1000, respectively.
`--rounds` defaults to 10 measured rounds; `--warmup` defaults to 10 untimed
iterations once per function before its first measured round. `--iterations`
is per algorithm per measured round, so the defaults execute 100000 measured
calls and 10 warm-up calls per selected algorithm. Set `--rounds=1 --warmup=0`
for a single round without warm-up. Rounds and iterations must be positive;
zero warm-up is allowed.

Skewness requires at least three observations, kurtosis four, and covariance
and correlation two. Each result records the round's mean computed value and
total elapsed time, excluding input generation, preparation, reference checks,
and warm-up. Each algorithm accumulates native clock ticks across calls before
converting the round total to `Duration`, avoiding per-call rounding to 100 ns.
Warm-up still runs correctness checks.
Inputs are generated once per iteration and shared through read-only views
across all algorithms. `--seed` selects a local MT19937-64 engine's seed
(default 5489); it does not use or modify the thread-local random engine.
Running a function alone or as part of `all` uses the same seed. The generator
runs continuously through warm-up and all measured rounds; it is not reseeded
at round boundaries. Reproduction therefore requires the same seed, warm-up,
iteration count, compiler, build and dependency versions. Measured values
are reproducible under those conditions; elapsed times are not. Bitwise
agreement across platforms is not promised.

### Weighted statistics

Use `--function=weighted` to compare summation policies for all five weighted
functions, or select `weightedSum`, `weightedMean`, `weightedVariance`,
`weightedCovariance`, or `weightedCorrelation` individually.

```sh
dub run mir-stat:benchmarks --build=release --compiler=ldc2 -- --function=weighted --size=1024 --iterations=50 --rounds=6 --warmup=3 --format=csv
```

The weighted group requires at least two observations and `--transform=none`.
`--algorithms=all` runs `pairwise`, `kbn`, and `fast`. The mean uses the
selected policy for both the numerator and the total weight. Variance,
covariance, and correlation use the hybrid algorithm. Variance and covariance
use relative weights and sample normalization.

Inputs are contiguous `double` arrays. The weights repeat 1, 2, 3, 4 and
the paired observations share a normal component. Each timed result is
checked against the same operation with precise summation outside the timer.
Use the same benchmark sources with each library revision when comparing
performance.

### Unweighted statistics

Select the input transformation independently of the algorithms:

- `--transform=none` (default): leave generated inputs unchanged.
- `--transform=center`: subtract each input's mean, without scaling variance.
- `--transform=standardize`: calculate sample z-scores for each input.

Select `--algorithms=all` (default) or a comma-separated list, for example:

```sh
dub run mir-stat:benchmarks --build=release --compiler=ldc2 -- --function=correlation --transform=standardize --algorithms=twoPass,assumeStandardized
```

`all` runs every algorithm valid for the transformation. `assumeZeroMean`
requires `center` or `standardize`; `assumeStandardized` requires
`standardize` and is only a correlation algorithm. Explicitly requesting an
incompatible or unknown algorithm fails before any measurements start.
With `--function=all`, an explicit algorithm list must be valid for every
function. Duplicates, empty list items, and combining `all` with names are
rejected. The first round uses enumeration order, regardless of list order.
Each subsequent round cyclically shifts the first selected algorithm by one;
disabled algorithms take no positions. The order stays fixed within a round.
Every algorithm takes each position once per complete cycle of rounds, which
reduces position bias but does not eliminate all order or carryover effects.
Results list round and execution position alongside function and transformation.

The general inputs use `x = 2 + 2*z1` and `y = -1 + z1 + 3*z2`, where `z1`
and `z2` are independent standard normal draws. Preparation costs are excluded
when centering or standardizing: these comparisons model data already transformed,
not an end-to-end speedup from choosing a shortcut on arbitrary data.

Preparation and reference calculations run outside timing. Every result is
checked against the three-pass (skewness/kurtosis) or two-pass
(covariance/correlation) implementation using precise summation. Checks reject
nonfinite values and errors exceeding `1e-10 + 1e-10 * abs(reference)`. This
mixed tolerance accommodates rounding and near-zero statistics for these
normal inputs; it is not a general accuracy guarantee. A failed check stops
the run with a nonzero exit status.

This replaces the old `unittest-perf` configuration/build. The shared-input
loop, centering, and reference checks change cache state and the timing
baseline, so old timings are not directly comparable. Round timings are retained
individually; the runner does not perform significance tests or claim speedups.

## CSV output

Use `--format=csv` for one row per algorithm per measured round. For example:

```sh
dub run --quiet mir-stat:benchmarks --build=release --compiler=ldc2 -- --function=correlation --transform=standardize --algorithms=twoPass,assumeStandardized --rounds=10 --warmup=10 --iterations=10000 --format=csv > results.csv
```

`--quiet` suppresses DUB progress messages. Text is the default format. CSV
includes function, transform, algorithm, round, execution position, iterations,
input size, seed, warm-up count, mean value, and total elapsed nanoseconds.
Round and position are one-based. Nanoseconds are the output unit, not a promise
of clock resolution. Means use 17 significant digits for double round trips.
Rows are emitted in enumeration order within each round; use `position` to
recover execution order.

Pair algorithms within the same function, transform, seed, warm-up, input size,
iteration count, and round. Each such pair used identical inputs. Repeated
rounds from one process are not independent process-level replications; retain
that distinction in subsequent statistical analysis. Output occurs after a
function's measured rounds, keeping printing out of the round sequence.

## Layout

- `source/mir/stat/benchmark/cases.d` defines cases and returns results.
- `source/mir/stat/benchmark/runner.d` handles command-line options and output.
- `source/mir/stat/benchmark/report.d` formats per-round CSV rows.
- `mir.math.internal.benchmark` remains the shared helper module in the library.

Case interfaces use `package(mir.stat)` visibility. The executable depends on
the local parent package; benchmark code and `mir-random` are not added to the
normal library configuration.

## Tests

```sh
dub test mir-stat:benchmarks --compiler=dmd
dub test mir-stat:benchmarks --compiler=ldc2
dub test mir-stat:benchmark-helpers --compiler=dmd
dub test mir-stat:benchmark-helpers --compiler=ldc2
```

The subpackage tests run small cases and check results and input validation,
without asserting timing thresholds. The focused helper package compiles
`mir.math.internal.benchmark` with both ordinary and random-input helper tests
enabled, without rebuilding the full library test suite. The existing
`dub test --config=unittest-benchmark` command remains available to run helper
tests alongside the normal library tests.

CI runs these tests with stable DMD and LDC on Linux and Windows. Short release
runs exercise all functions and applicable algorithms with untransformed,
centered, and standardized inputs, including CSV output. These are correctness
checks; CI does not compare timings or enforce performance thresholds.

## Linear algebra

Run the separate group with smaller defaults (matrix order 32 and 20 iterations):

```sh
dub run mir-stat:benchmarks --config=native-d --build=release --compiler=ldc2 -- --function=linearAlgebra --size=64 --iterations=20 --rounds=8 --warmup=3 --format=csv
```

`--function=all` retains the existing statistics cases. Linear algebra requires
`--transform=none` except for the individual covariance and correlation matrix
benchmarks. Choose `--layout=rowMajor` or `--layout=transposed`;
the latter stores the same logical matrices through transposed descriptors,
including output and factor workspaces except for QR and OLS, which vary
only the input layout. CSV function names include the layout.
`--size` is the square matrix order or the predictor count for QR and OLS
(1 through 4096).
Buffers and precomputed factors are allocated only for the selected algorithms.
Large matrix cases require substantial memory and untimed reference work;
start with the small defaults. `--seed`, rotation, warm-up, algorithm selection,
and per-round CSV output follow the existing scheduler.

| Function | Algorithms |
| --- | --- |
| `qr` | `copy`, `unpivoted`, `pivoted`, `into`, `gc`, `fixedFirst` |
| `ols` | `copy`, `workspace`, `gc`, `rc`, `custom`, `compact`, `standard`, `comprehensive`, `fitWorkspace`, `predict`, `standardErrors`, `covarianceMatrix`, `predictionIntervals`, `summary`, `individual`, `formatSummary`, `aliasedFit`, `aliasedPredict`, `leverage`, `reflectorLeverage`, `diagnostics`, `diagnosticsGC`, `separateDiagnostics`, `press`, `influence`, `influenceGC`, `separateInfluence`, `influenceQR`, `recovery`, `recoveryQR`, `hc3Errors`, `hc3Covariance`, `hc3CovarianceGC`, `hc3CovarianceStored`, `hc3Summary`, `hc3Individual`, `hc3SummaryGC`, `hc3SummaryStored`, `linearCombination`, `linearCombinationGC`, `linearCombinationMatrix`, `hc0Combination`, `hc3Combination`, `hc3CombinationMatrix`, `hc3CombinationStored` |
| `triangularLeft` | `dense`, `triangular`, `packed` |
| `triangularRight` | `dense`, `triangular`, `packed` |
| `quadratic` | `composed`, `general`, `symmetric`, `singleTriangle`, `generalFast`, `symmetricFast`, `packedSymmetric`, `packedFast` |
| `mahalanobis` | `covarianceGC`, `factorGC`, `precisionGC`, `precisionFactorGC`, corresponding `Workspace` variants, `precisionFastGC`, `precisionFastWorkspace` |

Triangular comparisons multiply square matrices into preallocated output,
using explicit zeros in the dense baseline and NaNs in ignored triangular
entries. Every output element is checked outside timing against an independent
calculation with `real` accumulation. Only the first output element
is returned to the timing helper; it is not the sole correctness check.

Quadratic comparisons use a dense SPD matrix. `composed` computes a matrix-vector
product into reusable storage followed by a dot product. `general` and
`symmetric` use the library's default compensated row and outer reductions.
`singleTriangle` is an experimental benchmark-only flattened compensated
reduction, reading each upper-triangle entry once. It is **not** an alternative
library API: it can overflow individual terms where row-wise cancellation
keeps the existing implementation finite. A regression example records that
tradeoff. Comparisons therefore include differences in summation algorithms,
not just loop overhead; these are not general accuracy or speed guarantees.

Mahalanobis comparisons return squared distance. GC variants include their
per-call scratch allocations; workspace variants reuse buffers. `covariance`
includes factorization each call; `factor`, `precision`, and `precisionFactor`
start from precomputed matrices, whose preparation is excluded. No inversion
is timed. RC/custom allocator overhead and distance's final square root are
not measured by these cases. GC collection is neither disabled nor forced;
allocation timings can include collection and carryover effects.

The fixed metric is `S = I + u*u'`, with independently constructed precision
`P = I - u*u'/(1 + u'u)`. Seeded normal vector/right-hand-side inputs change
once per iteration. Reference calculations use these identities with `real`
accumulation; checks reject nonfinite results and errors above
`1e-10 * (1 + abs(reference))`. These are well-conditioned benchmark inputs,
not a substitute for the library's adversarial numerical tests. Setup,
precomputed factors, input generation, and correctness checks are untimed.

The `native-d` configuration selects the native D implementation and requires no BLAS library. To measure the optional
native backend, use `--config=openblas` with OpenBLAS installed. The parent
package selects mir-lapack/mir-blas through that configuration. Transposed
triangular matrix products and matrix solves require mir-blas 1.1.18 or later,
as enforced by the optional BLAS configurations. This release includes the fixes in
[mir-blas PR #12](https://github.com/libmir/mir-blas/pull/12).
Unsupported native layouts/types use the library's native D kernels.
Record backend/dependency versions, compiler flags, and BLAS thread count
alongside CSV files; the CSV schema does not identify the linked backend.

The benchmark unit tests cover both layouts, selections, invalid requests,
and the single-triangle numerical counterexample. CI smoke runs verify native D
CLI integration without asserting timing thresholds.

The `generalFast` and `symmetricFast` quadratic cases use caller workspace and
explicit `Summation.fast`. `packedSymmetric` uses compensated packed rows;
`packedFast` permits SPMV and DOT. The triangular `packed` case passes stairs
directly to `mtimesInto`. Packing happens before timing. All use the same seeded
inputs and independent reference checks as the corresponding dense cases.
The layout option changes dense matrix storage; packed rows remain in their
canonical upper-row order. Packed storage reduces memory use but does not
necessarily improve speed, especially versus dense TRMM with multiple columns.

`precisionFastGC` includes both temporary vector allocations in its timing;
`precisionFastWorkspace` reuses both vectors. Both explicitly select
`Summation.fast` and compare against the same independent precision identity
as the existing Mahalanobis cases.


### Symmetric products and batches

`symmetricVector`, `symmetricLeft`, and `symmetricRight` compare general dense,
symmetric-view, and packed symmetric multiplication with `general`, `symmetric`,
and `packed`. Matrix cases use 32 columns (or 32 rows on the left of a right-side
metric). Their `generalMixed`, `symmetricMixed`, and `packedMixed` variants use
an output storage orientation opposite to the ordinary input. `--layout` selects
the input orientation. Output is preallocated, so these isolate computation from
allocation. Packing and analytic reference generation are outside timing.

```sh
dub run mir-stat:benchmarks --config=openblas --build=release --compiler=ldc2 -- --function=symmetricLeft --size=256 --iterations=20 --rounds=8 --warmup=3 --format=csv
```

The `quadraticBatch` algorithms are `repeated`, `batch`, `repeatedFast`, and
`batchFast`. `mahalanobisBatch` provides `repeatedFactor`/`batchFactor`,
`repeatedPrecision`/`batchPrecision`, `repeatedPrecisionFast`/`batchPrecisionFast`,
and `repeatedPrecisionFactor`/`batchPrecisionFactor`. Each invocation evaluates
32 observation columns against a shared metric with reusable workspace. Times
are per batch, not per observation. Each pair uses the same summation policy.
Prepared-factor construction is untimed; these do not measure covariance
factorization or allocating batch APIs. Every result is checked against the
independent rank-one identity outside timing.


The symmetric matrix families also provide `workspaceInput` and `workspaceOutput`.
Both use opposite input/output orientations and include the selected layout copy
inside timing; caller workspace is allocated beforehand. Their workspace strides
select copying the input or copying the output respectively. On the native D
backend, workspace can be unused and these retain the normal fallback.
`symmetricColumn` and `symmetricRow` exercise rank-two one-column and one-row
operands with the same algorithm choices, including the real vector specialization.


`crossprod` and `tcrossprod` compare `general` matrix multiplication with
`specialized` one-triangle self-products, including output mirroring in timing.
`--size` is the square output order; contraction length is 32. Input and output
buffers are reused. Both storage layouts are supported, and every result entry
is checked against an extended-precision reference outside timing. These cases
measure caller-output operations, not result allocation costs.

```sh
dub run mir-stat:benchmarks --config=openblas --build=release --compiler=ldc2 -- --function=crossprod --size=256 --iterations=20 --rounds=8 --warmup=3 --format=csv
```

The cross-product benchmarks also include `triangleOnly`, which calls the
explicit-upper-triangle `Into` overload. `specialized` includes mirroring and
fully initializes caller storage; `triangleOnly` exposes the same logical
symmetric matrix without mirroring. All cases reuse square output storage,
exclude allocation, and validate every logical entry against an independent
extended-precision reference outside timing. This isolates the cost of
mirroring rather than a reduction in allocated storage.

The [histogram construction benchmark](histogram/README.md) measures short-lived
histograms with GC, reference-counted, and custom-allocator storage. It reports
construction and final GC collection separately and uses an independently
compiled observer library.

## Covariance and correlation matrices

Use `--function=covarianceMatrix` or `--function=correlationMatrix` for
the single-matrix overloads. The existing `covariance` and `correlation`
benchmarks take two ranges. Here `--size` counts variables (rows) and
`--columns` counts observations (at least two, default 32). For example:

```sh
dub run --quiet mir-stat:benchmarks --config=native-d --build=release --compiler=ldc2 -- --function=covarianceMatrix --size=32 --columns=1024 --iterations=10 --rounds=10 --warmup=2 --format=csv
OPENBLAS_NUM_THREADS=1 dub run --quiet mir-stat:benchmarks --config=openblas --build=release --compiler=ldc2 -- --function=correlationMatrix --size=32 --columns=1024 --iterations=10 --rounds=10 --warmup=2 --format=csv
```

By default both cases use the hybrid algorithm and seeded normal inputs.
Covariance uses sample normalization. Select forms with `--algorithms`.
The table describes the default `--transform=none` case.

| Form | Summation | Storage allocated per call | Computation |
| --- | --- | --- | --- |
| `defaultGC` | Default (pairwise) | Output | Scalar reductions |
| `defaultInto` | Default (pairwise) | None | Scalar reductions |
| `fastGC` | Fast | Output and scratch | Symmetric cross-product |
| `fastInto` | Fast | None | Scalar reductions |
| `workspace` | Fast | None | Symmetric cross-product |

With `--transform=none`, only `fastGC` and `workspace` can use BLAS.
Both Into forms use scalar reductions. Use `--layout=rowMajor` when comparing
`defaultGC,defaultInto` or `fastGC,workspace` to study allocation costs.
With `--layout=transposed`, caller-owned output and scratch are transposed,
while allocating forms use dense row-major storage. Those comparisons
include differences in memory access as well as allocation.
Compare `fastInto,workspace` to study the two allocation-free fast paths.

To measure inputs that are already prepared, use `--transform=center` with
either function to select `assumeZeroMean`. For `correlationMatrix`,
`--transform=standardize` produces sample z-scores and selects
`assumeStandardized`. All five forms use the selected algorithm. The runner
transforms each row outside the timed call and records the transformation in
the results. For these inputs `fastGC` allocates only the output and
`workspace` accepts its usual scratch buffer but leaves it untouched.
Both compute the cross-product directly from the input.

**For prepared inputs, `fastInto` can also use BLAS.** It needs no scratch.
When BLAS supports the input and output types and layouts, `fastInto` and
`workspace` use the same symmetric cross-product. Otherwise `fastInto` uses
scalar reductions and `workspace` uses the native D cross-product.
`defaultInto` always uses pairwise summation in these benchmarks.

To measure the effect of enabling BLAS on prepared `fastInto`, run the same
case with `--config=native-d` and `--config=openblas`. Keep the compiler,
layout and dimensions fixed. BLAS can change rounding and can be slower
for some shapes. The crossover depends on the hardware and BLAS library.

```sh
dub run --quiet mir-stat:benchmarks --config=native-d --build=release --compiler=ldc2 -- --function=correlationMatrix --transform=standardize --algorithms=fastInto,workspace --size=32 --columns=1024 --iterations=10 --rounds=10 --warmup=2 --format=csv
OPENBLAS_NUM_THREADS=1 dub run --quiet mir-stat:benchmarks --config=openblas --build=release --compiler=ldc2 -- --function=correlationMatrix --transform=standardize --algorithms=fastInto,workspace --size=32 --columns=1024 --iterations=10 --rounds=10 --warmup=2 --format=csv
```

Each iteration shares one fresh input across the selected forms. Caller-owned
buffers are reused. Outside timing, the runner checks every entry against a
separately centered calculation with `real` accumulation and resets the
caller-owned output to NaNs so missing writes fail validation. The reported
value is the mean of the top-right entry across iterations. Divide `elapsed_ns` by
`iterations` for time per matrix. The function label records the observation
count and layout. Keep the build configuration and BLAS thread count with
each CSV file when comparing revisions.

For a repeatable sweep, run both functions in both configurations with
the following `--size` × `--columns` pairs: 2 × 32, 8 × 256, 32 × 1024,
4 × 16384, 64 × 64, and 128 × 1024. Use the same seed, warm-up, iterations,
and layout for each before-and-after pair. Five rounds rotate each of the
five forms through every execution position once.

## Multivariate normal density

Use `--function=multivariateNormal` to compare PDF and LPDF with the same
prepared upper covariance factor and caller-owned workspace. For example:

```sh
dub run mir-stat:benchmarks --config=native-d --build=release --compiler=ldc2 -- --function=multivariateNormal --size=3 --columns=32 --iterations=1000 --rounds=8 --warmup=10 --format=csv
```

Here each timed call evaluates 32 observations with three measurements each.
`--size` is the dimension and `--columns` is the number of observations
(default 32, range 1 through 4096). Both layouts store observations in logical
columns. The CSV function label records the column count and physical layout.
Divide elapsed nanoseconds by iterations and columns for time per observation.

| Algorithm | Timed work |
| --- | --- |
| `scalarLPDF`, `scalarPDF` | Evaluate every column with a scalar workspace call, reusing the factor and recomputing its log determinant for each observation. |
| `preparedScalarLPDF`, `preparedScalarPDF` | Evaluate every column with the same scalar workspace using a distribution constructed once before timing. Its normalization is reused across observations and rounds. |
| `batchLPDF`, `batchPDF` | Evaluate the same columns with one public batch workspace call and one log determinant. |

The upper bidiagonal factor has diagonal entries 1, 1.125, and 1.25 in a repeating
pattern and superdiagonal entries 0.25. Each column is generated as
`mean + U' z` from seeded standard normal coordinates. Outside timing, the
runner checks every output against the density or log density calculated
from those coordinates and the factor diagonal. Factor preparation, input
generation, allocation, and reference checks are excluded from timings.

## Reusable quantile tables

[Compare repeated scalar calls, a batch, sorting once and partitioning](weighted-quantiles/README.md#reusable-quantile-tables) for ordinary, frequency and relative quantiles. Measure construction, first-pass queries, repeated lookups and retained table storage.

## Weighted quantiles

[Compare scalar calls, a batch, and reusable weighted tables](weighted-quantiles/README.md) for clustered, random, or evenly spaced queries with frequency or relative weights.

## Harrell–Davis quantiles

[Compare direct and corrected midpoint integration](harrell-davis/README.md) for ordinary, frequency and relative quantiles, with and without trimming, on presorted and shuffled observations.

## Ordinary least squares

```sh
dub run --quiet mir-stat:benchmarks --config=native-d --build=release --compiler=ldc2 -- --function=ols --size=8 --columns=1024 --iterations=20 --rounds=5 --warmup=3 --format=csv
```

`--size=p` counts predictors before adding the intercept. `--columns=n`
counts observations and must be at least `p + 1`. It defaults to the larger
of 32 and `p + 1`. The default input has one contiguous row per predictor.
Repeat with `--layout=transposed` to read observations stored in rows
through a transposed view. Use `--config=openblas` to exercise the optional
BLAS kernels with the same QR algorithm.

The `copy` baseline copies the predictor matrix and response into reusable
contiguous storage. All estimation cases include scaling, packing, pivoted QR,
rank estimation, solving and conversion to original units. `workspace`
reuses caller storage. `gc`, `rc` and `custom` include result and scratch
allocation, using the GC, reference counting and Phobos Mallocator,
respectively. Scratch cleanup happens inside the call. Result verification
and disposal are outside the timer.

The `compact`, `standard` and `comprehensive` cases fit GC-owned models.
Compare `standard` with `fitWorkspace` to measure the effect of reusing
caller buffers, or compare `fitWorkspace` with `workspace` to measure the
cost of retaining fitted values, residuals and model statistics.
The `predict` case fits one compact model outside the timer and reuses it
with preallocated output and scratch. It checks every prediction and
reports the mean first prediction.

Compare `fitWorkspace` and `predict` with `aliasedFit` and `aliasedPredict`
to measure fitting and checking estimability with one dependent column.
The latter cases replace the last predictor with a copy of the first
(or a constant for one predictor) and omit the last slope from the
response. Preparation, training the compact prediction model and checking
all fitted or predicted values happen outside the timer. Both cases
reuse caller storage.

The `standardErrors`, `covarianceMatrix` and `predictionIntervals` cases
reuse a compact model trained once with alternating response offsets of
±0.25 to give nonzero residuals. They time the caller-buffer APIs and
report the first standard error, first variance or first lower 95% bound.
Outside timing, they compare coefficient results with the allocating
APIs and check each interval against its point prediction.

Compare `summary` with `individual` to measure the cost of computing
standard errors, t-statistics and p-values together or separately.
Both reuse the same noisy fit and caller buffers, copy the coefficients
and report the overall F-statistic. Each column is checked against the
allocating summary outside timing. The `formatSummary` case writes a
precomputed summary to a reusable character buffer, reports the byte
count and checks every byte against `std.format.format`.

Use at least `p + 2` observations for these six inference and summary
cases. The default set skips them for a saturated fit (`n = p + 1`).

The HC3 cases reuse a noisy fitted model with at least one residual degree
of freedom. Compare `hc3Errors` (diagonal only) with `hc3Covariance` (full
matrix), both using the original design and caller buffers. The
`hc3CovarianceGC` case includes allocation. The `hc3CovarianceStored` case
uses caller buffers and a comprehensive fit's retained design. Results
are checked against a precomputed covariance outside timing.

Compare `hc3Summary` with `hc3Individual` to measure one combined HC3
calculation against separate standard error, t-statistic and p-value
calculations. Both use caller buffers and the original training design.
`hc3SummaryGC` includes allocation and `hc3SummaryStored` uses caller buffers
with the retained design. Each checks all four rows against separately
computed coefficient results outside the timer.

For one weighted sum of coefficients, compare `linearCombination` and
`hc3Combination` with `linearCombinationMatrix` and `hc3CombinationMatrix`.
The matrix cases compute the full covariance and evaluate the quadratic
form in the timed region. The direct cases return the variance from a
single direction. All four reuse caller scratch. `linearCombinationGC`
includes scratch allocation, `hc0Combination` omits leverage adjustments
and `hc3CombinationStored` reads the comprehensive fit's retained design.
Each variance is checked against the corresponding quadratic form
outside timing.

Training diagnostics keep the first noisy sample and its original layout
outside timing. Compare `leverage` on a standard fit with the original
predictors against `reflectorLeverage` on a comprehensive fit. Both reuse
caller buffers, report the first leverage and check the projection trace.

The `diagnostics` and `diagnosticsGC` cases compute leverage, standardized
residuals, deleted residuals and PRESS together with caller and GC storage,
respectively. The `separateDiagnostics` case makes four individual calls
using caller storage. The `press` case reduces directly into a score. All
four report PRESS and compare results outside timing. They require at least
`p + 2` observations and the default set skips them for saturated fits.

The influence cases require at least `p + 3` observations. Compare
`influence` and `influenceGC` with `separateInfluence` for seven vectors
and PRESS on a standard fit with the original predictors and response.
The first and third reuse caller storage. The `influenceQR` case uses a
comprehensive fit and caller storage. All four report PRESS and compare
the vectors outside timing.

The `recovery` and `recoveryQR` cases time complete caller-owned influence
reports on standard and comprehensive fits with one exceptional response
and alternating noise of magnitude 2⁻³⁰ elsewhere. Both report the first
deleted variance and check it against an explicit refit outside timing.

Each iteration generates a seeded normal design with intercept 0.5 and
slope `1 / j` for predictor `j` starting at 1. Estimation cases verify every
coefficient and report the mean estimated intercept. The copy baseline
reports the mean first predictor entry. Use `--function=qr` for separate
factorization measurements.

## Rectangular QR

```sh
dub run --quiet mir-stat:benchmarks --config=native-d --build=release --compiler=ldc2 -- --function=qr --size=8 --columns=256 --iterations=20 --rounds=10 --warmup=3 --format=csv
```

`--size=p` counts variables and `--columns=n` counts observations. The
default layout stores a p by n row-major input. Repeat with
`--layout=transposed` for the same logical data backed by n by p row-major
storage. The mathematical QR input is the transpose of this logical input.
Both runs use contiguous columns in the mutable n by p factor.

| Algorithm | Work inside the timer |
| --- | --- |
| `copy` | Copy into separate column-contiguous storage |
| `unpivoted` | Validate and factor prepared storage without pivoting |
| `pivoted` | Validate and factor prepared storage with column pivoting |
| `fixedFirst` | Keep the first column in place and pivot the remaining columns in prepared storage |
| `into` | Copy, validate and pivot into reusable caller storage |
| `gc` | Allocate the factor, copy, validate and pivot |

The scheduler generates shared observations and restores the destructive
workspace outside timing. It checks the copy, permutation and reconstruction
of every column after each applicable call. These are native factorization
benchmarks even when linked with BLAS. They do not include model fitting,
response transformation, rank estimation or solves.

To measure the pivot policy used by OLS with an intercept, compare
`--algorithms=unpivoted,fixedFirst,pivoted` on the same random input.
`fixedFirst` keeps the first random column unchanged in the permutation.
For `--size=2` only one candidate remains after that column, so QR can skip
the pivot search. For larger sizes the cost includes recomputing the
remaining column norms and any swaps. Use `--function=ols` with one fewer
predictor to measure the full solve with an actual column of ones.
