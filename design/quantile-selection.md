# Quantile selection

This document describes how ordinary, frequency-count, and relative-weight quantiles prepare storage, schedule queries, and select ranks or cumulative masses. Thresholds describe the implementation. The API documentation defines the statistical and ownership contracts.

All three families take `QuantileAlgo` and support types 1 through 9 and both Harrell-Davis estimators, including their midpoint integration options. The ordinary and frequency defaults are type 7, and the relative default is type 1. Prepared tables have narrower support as described below.

## Entry points and shared implementation

Ordinary types 1 and 3 compare the query with a represented probability boundary, `k/n` for type 1 and `(k+0.5)/n` for type 3. If the sample length exceeds the largest rank below which every half rank is representable (2^52 for double), the helper uses a 128-bit integer product to locate the ranks at the rounding midpoints on either side of the requested probability. Type 1 selects the first rank whose boundary reaches the query. For type 3, a single represented tie selects the even one-based rank. If several half ranks round to the same probability, the exact product of length and probability resolves the ambiguity by nearest-even rounding. The calculation takes constant time and reads no observations.

Ordinary type 2 uses the represented cumulative probability of an order statistic as its boundary. A request at or just below an interior boundary averages the two adjacent observations when multiplying the probability by `1 + 4 * epsilon` reaches the boundary. Rank comparisons use the probability type promoted to at least `double`. For exceptionally large sample sizes, where the tolerance can approach the spacing between ranks, the rank helper uses the same exact integer product as type 1 to find the first boundary that reaches the query. It averages with the next observation if that boundary lies within the tolerance. Both rank decisions take constant time, including when the length cannot be represented exactly in the query precision.

After a type 2 boundary selects a pair, ordinary, frequency, and relative queries pass the original numeric observations to `midpoint`. This preserves integer cancellation before conversion to the result type. The precision used to locate the boundary is independent of the arithmetic used to average the observations.

Both partition selection and sort-first evaluation copy flattened observations into scratch using whole-slice assignment. The selection path that also needs extrema collects them during its existing copy pass. Each caller owns its scratch through evaluation.

The named in-place selection functions (`quantileInPlace`, `rcquantileInPlace`, and `makeQuantileInPlace`) allow partitioning the observations. Their sort-first counterparts (`quantileSortFirstInPlace`, `rcquantileSortFirstInPlace`, and `makeQuantileSortFirstInPlace`) use writable observations as the sorting workspace. Both families share the paths used by the corresponding `allowModifySlice=true` calls. Their allocation policies still apply to batch output and any selection scratch.

`quantileCopyInto` and `quantileSortFirstCopyInto` write into caller-provided output. For a nonempty batch on ordinary input, both copy the flattened observations into the required prefix of caller-provided workspace. Selection can collect extrema during that copy when the batch has at least two probabilities, all equal to 0 or 1, all four views use pointer iterators, and the observations are integral, `float`, or `double`. If the probability check rules out an endpoint-only batch, the copied workspace goes directly to uncached selection without a second endpoint check. If the views are ineligible, the workspace uses the ordinary uncached path. The sort-first path uses `quantileSortFirstInto`. A supported ascending sorted range goes straight to sorted evaluation. An empty batch needs no observation storage.

One-shot ordinary Harrell–Davis queries sort once per batch unless the input is supplied as sorted. Each sorted observation contributes over its interval from `i/n` to `(i+1)/n` (zero-based index). The shared beta kernel reads those boundaries and their suffixes directly, without allocating unit weights or partition scratch. An empty `quantileInto` batch leaves observations untouched. The trimmed estimator uses the same kernel with a highest-density interval of width `1/sqrt(n)`. For one-sided windows the kernel derives each boundary and its reflected coordinate from the effective sample size. At or very close to the median, rounding a trimming edge can hide a small contribution from an adjacent row. The kernel locates the symmetric lower edge in mass units at `(total - sqrt(sumOfSquares)) / 2`. Ordinary and frequency samples use the expanded observation count for both terms, and relative samples reuse the sum of squares from preparation. Trimmed relative samples use the same power-of-two scale for prefix, suffix, and squared-weight sums so normalization preserves representable boundaries. The kernel measures the displacement from the symmetric edge and integrates narrow overlaps using the beta density at their midpoint. Binary searches bound both the scale and coefficient scans. Near the median they retain a rounding margin in mass units. Elsewhere they skip a row only when its prefix and suffix coordinates both place it strictly outside the window. This keeps boundary rows for the shared overlap calculation even when rounding hides a small contribution in one coordinate. A singleton returns its observation. Ordinary Harrell–Davis IQR sorts once (or borrows sorted observations) and evaluates both bounds in the same workspace. For tightly clustered, same-sign values it subtracts the minimum before averaging so rounding the absolute quartiles cannot erase the spread. For a trimmed spread, each window chooses its origin from its retained rows during the scale scan. The two origins stay in the observation type until subtraction, so an excluded outlier cannot erase a small spread.

The ordinary `QuantileTable` shares its rank bitmap across types 1 through 9, `trimmedHarrellDavis` and `trimmedHarrellDavisMidpoint`. Use `table.quantile!(QuantileAlgo.trimmedHarrellDavis)(0.5)` for a trimmed median. The ordinary `median` method and the type 7 defaults for quantiles and IQR are unchanged. Untrimmed estimators still require sorted evaluation.

A trimmed endpoint query selects only the requested extreme. For an interior query the table establishes both extrema so the beta kernel can detect a constant sample. The ordinary row view derives cumulative counts from indices, so the kernel can locate its usual conservative window before ordering any of its interior ranks. The cached view selects the first and last ranks in that interval, sorts only the gaps between established ranks and marks each ordered rank in the same bitmap. The scale and coefficient passes then see the same order as sorted evaluation. IQR prepares each window in turn and retains the first location through the second query. Copies share the mutable cache. There is no extra retained storage or query allocation.

Partitioning treats positive and negative zero as equal. If both occur, the sign at a tied rank can depend on the query order and can differ from the sign after a full sort. Window preparation preserves established ranks, including their zero signs. For a sample consisting entirely of zeros, an interior trimmed query returns the zero at the established minimum rank.

A window spans roughly `sqrt(n)` observations. A few or clustered probabilities can avoid much of a full sort on shuffled data. Widely dispersed queries may eventually order most of the sample, and even a repeated window needs fresh beta weights. For already sorted data use `quantileAssumeSorted` or `interquartileRangeAssumeSorted`.

Ordinary, frequency, and relative-weight queries share the sixth-order midpoint correction for `QuantileAlgo.harrellDavisMidpoint` and `QuantileAlgo.trimmedHarrellDavisMidpoint`. The correction computes both probability coordinates from the midpoint's displacement from the beta mode. Intervals that require direct evaluation share the same beta tail calculation and reuse a boundary only when both its prefix and suffix match.

Untrimmed direct queries and the direct intervals of untrimmed midpoint queries can skip a beta evaluation when its small tail must round to zero. For the large- and mixed-shape kernels, let `m = min(a, b)` and `d = (n + 1) |x - p|`, where `n` is the beta sample size. After reflection to the lower tail, the two terms in the beta deviance are at least `d²/(2a)` and `d²/(2(b + d))`, by integrating `t/(1 - t)` and `t/(1 + t)` from zero to the respective relative displacements. Thus the deviance is at least `d²/(2(m + d))`. For `d > 160(160 + sqrt(m))`, the Chernoff bound is below `exp(-12800)`, which rounds to zero even in binary128.

Each query converts this bound to a mass radius once. On the unit interval, a 256-ulp mixed-shape interpolation cell spans at most `256 * real.epsilon`. The evaluator widens the radius by four such widths (`1024 * real.epsilon`). One covers the distance to the farther grid endpoint. The other three provide a conservative margin for rounding when forming the coordinates and limits. Both the prefix and the independently computed suffix must place the boundary beyond the same end of the interval. Frequency queries using offsets center both limits at zero. The evaluator still visits every row and preserves scaling and compensated summation. A representable tail can matter when multiplied by a large observation.

For ordinary observations, both options use the direct estimator when a row width exceeds 0.15 beta standard deviations. Otherwise, two boundaries computed once per query delimit the region where the absolute log-density slope times the full row width is at most 0.25. Intervals wholly inside that region use the corrected midpoint. The remaining intervals use differences of direct beta probabilities in the appropriate tail. Both paths supply normalized interval probabilities to the same compensated accumulation. The trimmed variant uses the same highest-density window and edge-sliver handling as direct trimmed Harrell-Davis. These choices require no additional allocation.

For frequency counts, midpoint integration uses the width of each positive-count row after clipping to the trimming window. Where one expanded rank satisfies the slope bound, a wider row may be divided into two, four, or eight equal pieces to meet the same width and log-density slope bounds. Wider or steeper rows use direct beta tails, reusing a shared boundary across consecutive direct intervals. When the direct estimator uses offsets from the requested probability, midpoint nodes and trimming boundaries use those offsets too. Work per row is bounded regardless of its count. Presorted inputs with mostly small counts benefit most; direct trimmed HD can be faster when a single row contains much of the retained mass.

Direct ordinary, frequency, and relative-weight Harrell-Davis queries share a beta probability scan. Untrimmed queries start with zero lower-tail probability, carry each interior boundary forward, and finish with zero upper-tail probability. The scan switches to the upper tail once the lower probability exceeds one half, which also handles skewed distributions whose median is far from their mean. Trimmed queries reuse the previous probability when both clipped mass coordinates match. Frequency queries retain the same count-based offsets for large beta shapes.

When both beta shapes are at least 65,536, direct trimmed queries reuse the central beta expansion coefficients and normalization across boundaries. The shared beta evaluator prepares them on the first central boundary and recomputes them if reflection exchanges unequal shapes. Each boundary still evaluates its own transformed coordinate and Gaussian moments. This state lives on the stack for one query. It adds no retained table storage. The outer tails, mixed shapes and corrected midpoint intervals keep their existing calculations.

For relative weights, both midpoint options use the existing positive-weight rows, forward and reverse cumulative masses, and Kish effective sample size. They apply the variable-width integration rules above with a reference width of one over the effective sample size. Concentrated weights can therefore select direct evaluation for the whole query even with many observations. The trimmed option uses the same highest-density window, squared mass and boundary-overlap calculation as direct trimmed Harrell-Davis. Both options use the existing scratch layout and support automatic or Akinshin method selection.

The explicit sort-first entry points sort the flattened observations once and use the assume-sorted rank evaluator for every request. `quantileSortFirst`, `rcquantileSortFirst`, and `makeQuantileSortFirst` copy observations with the selected allocation policy unless `allowModifySlice` permits sorting in place. An ascending Phobos sorted range can go directly to evaluation. `quantileSortFirstInto` writes into separate output, sorting a writable workspace in place or reading an ascending sorted range directly. These paths need no partition bitmap. Estimator choice, interpolation, signed-zero ties, and caller probability order follow the existing sorted evaluator.

`quantileAssumeSorted` accepts ascending arrays, Mir slices, and Phobos `SortedRange` inputs with the default ascending predicate. It indexes the required ranks directly using the existing type 1-9 formulas and interpolation. `quantileRanks` determines the required indices and interpolation fraction. Unsorted selection establishes those indices before evaluation, while sorted lookup evaluates them directly. Scalar calls need no workspace. Batch calls allocate only the result. `rcquantileAssumeSorted` and `makeQuantileAssumeSorted` use the same rank lookup with reference-counted and caller-allocated batch results. `quantileAssumeSortedInto` writes directly into supplied output. All three owning policies share the output loop with the caller-storage path. The explicit assume-sorted entry points accept estimator names such as `"type7"` as well as `QuantileAlgo` values. The ordinary GC, RC, custom allocator, and three-argument `quantileInto` entry points forward a default ascending `SortedRange` at compile time.

`medianInPlace` and `interquartileRangeInPlace` reuse writable observations for selection. Both return a scalar without allocating scratch and read a supported ascending sorted range directly. For unordered IQR inputs, preserving calls copy the observations with their allocation policy and pass that workspace to `interquartileRangeInPlace`. It resolves the bounds and selects the ranks, including the existing central symmetric shortcut.

`medianAssumeSorted` and `interquartileRangeAssumeSorted` accept ascending arrays, Mir slices in ascending flattened order, and default ascending Phobos sorted ranges. For a default ascending Phobos `SortedRange`, `median`, `rcMedian`, and `makeMedian` index the middle observation or pair directly without scratch. For even lengths, sorted, selection-based, and table medians pass the two middle numeric observations to the same `midpoint` function as type 2 quantiles. The ordinary GC, RC, and custom allocator IQR functions likewise accept the sorted wrapper for default or caller-supplied probability bounds. They read the ranks directly and use the same spread arithmetic as partition-based IQR, retaining small differences between large observations. Sorted IQR performs indexed reads inside the shared `@safe pure nothrow @nogc` rank evaluator.

GC, RC, and custom-allocation quantile functions share the selection logic. Their allocation policy determines how temporary and result storage is owned and released. Boxes group work by function; a node naming another function represents a call to it.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280, "nodeSpacing": 30, "rankSpacing": 35}}}%%
flowchart TD
    GC["quantile: GC allocation"] --> ENTRY
    RC["rcquantile: reference counting"] --> ENTRY
    CUSTOM["makeQuantile: custom allocator"] --> ENTRY
    subgraph Dispatch[" "]
        ENTRY["dispatchQuantile"] --> D
        D{"Probability arguments"}
        D -- None --> DEFAULT["Use 0, 0.25, 0.5, 0.75, 1"]
        D -- "One scalar" --> SCALAR["Keep scalar probability"]
        D -- "One collection" --> COLLECTION["Adapt collection to a slice"]
        D -- "Multiple scalars" --> BATCH["Form a probability batch"]
    end
    DEFAULT --> ALLOCATE
    SCALAR --> ALLOCATE
    COLLECTION --> ALLOCATE
    BATCH --> ALLOCATE
    subgraph Allocation[" "]
        ALLOCATE["allocatedQuantile"] --> A
        A{"Scalar or batch?"}
        A -- Scalar --> S["Prepare observation workspace<br/>Call quantileImpl"]
        A -- Batch --> B["Apply the batch storage flow below"]
    end
    INTO["quantileInto<br/>Caller-owned workspace and output<br/>Optional caller-owned cache"] --> CORE
    B --> CORE["quantileIntoImpl<br/>For batches requiring general selection"]
    S --> SELECT["selectQuantileImpl<br/>Find required ranks and apply<br/>the quantile definition"]
    CORE --> SELECT
    SELECT --> RANK["partitionQuantileRank<br/>Select ranks with or without a cache"]
```

`quantileInto` bypasses allocation and copying. Its scratch-buffer overload explicitly requests caching independently of the automatic thresholds used by allocating functions. Its overload without scratch performs uncached selection.

## Batch storage and shortcuts

**N** is the observation count and **K** is the probability count. Results always appear in the caller's probability order, even when computation happens in a different order. This diagram shows the batch path inside `allocatedQuantile`.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280, "nodeSpacing": 30, "rankSpacing": 35}}}%%
flowchart TD
    subgraph Allocated["allocatedQuantile"]
        START["Batch request"] --> ENDPOINTS["tryScanQuantileEndpoints<br/>Recognize endpoint-only batch<br/>and scan extrema, when eligible"]
        ENDPOINTS --> SUCCESS{"Scan succeeded?"}
        SUCCESS -- Yes --> RETURN["Allocate and write endpoint results<br/>Return"]
        SUCCESS -- No --> MODIFY{"allowModifySlice?"}
        MODIFY -- No --> ELIGIBLE["When type and storage are eligible:<br/>mixedQuantileInterior<br/>Recognize mixed batch"]
        MODIFY -- Yes --> REUSE["Use observations as workspace"]
        ELIGIBLE --> INDEX{"Interior index returned?"}
        INDEX -- No --> COPY["Copy observations into workspace"]
        INDEX -- Yes --> EXTREMA["copyQuantileExtrema<br/>Complete copy and collect extrema"]
        EXTREMA --> USABLE{"Extrema usable?"}
        USABLE -- Yes --> ONE["Call selectQuantileImpl for interior<br/>Combine with recorded extrema<br/>Return"]
        USABLE -- No --> FALLBACK["Call quantileIntoImpl without caching<br/>Use completed copy and caller order<br/>Return"]
        COPY --> CACHE
        REUSE --> CACHE
        CACHE{"Automatic cache threshold?<br/>K = 3, N >= 256, and integer observations<br/>or K = 4 and N >= 32<br/>or K >= 5 and N >= 16"}
        CACHE -- Yes --> BITMAP["Allocate partition bitmap<br/>K = 3, integer observations: adaptive strategy<br/>Otherwise: midpoint strategy"]
        CACHE -- No --> UNCACHED["Use no cache"]
    end
    BITMAP --> NEXT["quantileIntoImpl<br/>See request scheduling below"]
    UNCACHED --> NEXT
```

When copying at least 64 directly stored observations, `allocatedQuantile` can collect the minimum and maximum during the copy and select only the interior rank or ranks. The batch must contain exactly three directly stored probabilities, both endpoints and one strictly interior probability. `mixedQuantileInterior` returns the interior index, or the batch length when ordinary selection should handle the request.

For `float` and `double` observations, both `[0, 0.5, 1]` and `[0.5, 0, 1]` qualify, as do the other four permutations. For integers, the first probability must be an endpoint. With 100 integer observations, `[0.5, 0, 1]` uses uncached caller-order selection. At 256 or more it uses adaptive caching and defers the endpoints. The shortcut does not apply to `real` observations or to `allowModifySlice=true`.

## Request scheduling

This diagram shows `quantileIntoImpl`. Allocating functions have already checked endpoint shortcuts; direct `quantileInto` calls perform that check here, after validating output and scratch requirements. All paths below preserve output order.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280, "nodeSpacing": 30, "rankSpacing": 35}}}%%
flowchart TD
    subgraph Batch["quantileIntoImpl"]
        START["Workspace, probabilities and output<br/>Output and scratch sizes checked"] --> ENDPOINTS{"Direct quantileInto call<br/>with successful endpoint scan?"}
        ENDPOINTS -- Yes --> DONE["Write endpoint results<br/>Return"]
        ENDPOINTS -- No --> CACHED{"Cache enabled?"}
        CACHED -- No --> CALLER["Process in caller order<br/>without caching"]
        CACHED -- Yes --> ORDERED{"Direct storage, N >= 1024, K >= 16<br/>Probabilities already ascending?"}
        ORDERED -- Yes --> MIDPOINT["orderedQuantileBatch<br/>Choose requests nearest the remaining<br/>probability midpoint first"]
        ORDERED -- No --> INTEGER{"Direct storage<br/>Integer observations, N >= 64, K >= 2?"}
        INTEGER -- Yes --> ENDLAST["Process interiors in caller order<br/>Then endpoints in caller order"]
        INTEGER -- No --> CACHEDORDER["Process in caller order with caching"]
    end
    MIDPOINT --> SELECT["selectQuantileImpl<br/>Select required observation ranks<br/>and calculate the quantile"]
    ENDLAST --> SELECT
    CACHEDORDER --> SELECT
    CALLER --> SELECT
```

The large ascending-batch schedule takes precedence over integer endpoint deferral. It chooses among requested probabilities without sorting the probability collection. Its probability midpoint is separate from the observation-slot pivot used by `partitionAtWithCache`.

`selectQuantileImpl` determines the ranks required by the chosen quantile definition. `partitionQuantileRank` delegates cached selection to `partitionAtWithCache` and uncached selection to ordinary `partitionAt`. The cache records established ranks, including intermediate pivots, for reuse within the batch.

## Rank-selection entry points and pivot strategies

The internal `partitionAt` and `partitionAtWithCache` functions both accept a
compile-time `PartitionPivotStrategy` parameter. `partitionAt` defaults to
`rankGuided` for selection without pivot reuse. `partitionAtWithCache` defaults to
`midpoint` and requires a nonempty caller-owned bitmap for reuse across requests.
Allocating quantile calls with integer observations, three probabilities, and
N >= 256 select `adaptive`; other cached calls retain `midpoint`. Existing endpoint
shortcuts run before this choice. Newly cached batches follow the existing
interior-first, endpoints-last schedule when storage is eligible. The strategy
is internal and is not a new argument on the quantile API.

| Strategy | Selection within the unresolved interval | When it can help |
|---|---|---|
| `midpoint` (cached default) | Partition around the middle-slot value and use the existing poor-pivot budget | Reusing partitions across several later requests |
| `rankGuided` (uncached default) | Use mir-algorithm's Phobos-derived rank-guided sampling | Selecting ranks near an interval's ends |
| `adaptive` | Choose once per requested rank: rank guidance in the outer 1/16 of an interval of at least 128 elements; otherwise midpoint selection | Balancing the two approaches for three-probability integer batches |

With a cache, all strategies retain intermediate full-interval pivots.
A middle-slot value is not necessarily the median. Rank-guided sampling uses the
target rank to choose a sample pivot. Recursive pivots within a sample are not
recorded: they are not fixed positions in the full interval until expansion.

```d
// These functions are internal to mir-stat, not public quantile API options.
alias P = PartitionPivotStrategy;
partitionAt(values, rank); // Rank-guided selection, no cache or allocation.
partitionAt!(P.midpoint)(values, rank);
partitionAt!("a > b", P.adaptive)(values, rank);
partitionAtWithCache(values, rank, cache); // Existing midpoint strategy.
partitionAtWithCache!(P.rankGuided)(values, rank, cache);
partitionAtWithCache!(P.adaptive, "a > b")(values, rank, cache);
```

Cached calls share cache lookup and storage across strategies. A zeroed
caller-owned bitmap records established positions without allocating. A shorter bitmap records only positions
it covers, but it must be nonempty. For selection without storage, use the internal
`partitionAt` entry point: each call starts with the full workspace and records no
pivots. Reuse requires the same workspace, flattened order and comparison;
independently modifying the workspace requires clearing the bitmap.

Both entry points share slice normalization and selection logic. Compile-time
branches exclude bitmap lookup, bit-mask calculations, and pivot recording from
uncached instantiations; this does not depend on inlining or constant propagation.
Uncached rank-guided selection delegates directly to mir-algorithm's `partitionAt`; its
import is explicitly aliased inside the helper to avoid name collisions.
`partitionQuantileRank` routes uncached quantile calls through the internal
`partitionAt` entry point, retaining its rank-guided default independently of
the cached strategy. This includes scalar quantiles, uncached batches, and
uncached quantile spreads such as IQR. No bitmap is allocated or maintained.
Standalone median selection continues to call mir-algorithm directly.

The adaptive decision uses the nearest cached boundaries when available, or the
full workspace for an uncached call. For example, a request for rank 5 in an unresolved interval `[0, 256)` uses rank
guidance, while rank 128 uses midpoint selection. Interpolating quantiles can
request two ranks, and each rank has its own search. No strategy eagerly
sorts the entire workspace or changes the quantile definition.

## Symmetric quantile spreads (IQR)

`interquartileRange`, `rcInterquartileRange`, and `makeInterquartileRange`
share `allocatedQuantileSpread`. After preparing the observation workspace,
this helper uses a four-entry stack buffer when N >= 1024, the workspace has
pointer-backed numeric storage, and the probabilities form a symmetric pair
within [0.25, 0.75]. Integral `robustScale` uses the same spread helper.
For floating-point Harrell-Davis scaling, `robustScale` sorts its workspace once
and computes both the median and the quantile spread from the sorted data.
Floating-point scaling keeps the rounding error of an even-sample midpoint in scaled units, so the lazy view can center observations on a median between representable values.

Eligibility compares the larger probability with `1 - smaller` in the common
argument precision. It uses no tolerance and does not change either probability.
For example, [0.25, 0.75], [0.4, 0.6], and [0.5, 0.5] can qualify, including
reversed pairs. Rounding of mixed-precision arguments may conservatively bypass
this optimization. Non-symmetric pairs, wider pairs, and smaller inputs use the
existing uncached path. Generic in-place views also retain that path; copying a
view can produce an eligible workspace.

The queries retain caller order. `preparedQuantileSpread` uses
`selectQuantileImpl` with sparse requested-rank state, and `partitionQuantileRank`
restricts each subsequent rank selection to its nearest established boundaries.
Each quantile needs at most two ranks, so four entries suffice. Unlike the bitmap,
this buffer records only requested ranks, not intermediate pivots. Selection uses rank-guided pivots.

The buffer lives on the stack. Quantile tables and repeated Hyndman-Fan histogram queries can reuse pivot bitmaps.
Freedman-Diaconis bin counts using either Harrell-Davis estimator sort the observation workspace once and reuse it when a zero spread requires wider probability bounds. If the width multiplier overflows, the rule divides by the cube root of the sample size first. If the spread or final width still overflows, it computes the bin count from the sorted observations and bin width at one quarter of their original scale.

## Type differences and fallbacks

| Behavior | Integers | float/double | real |
|---|---|---|---|
| Endpoint-only extrema scan | Comparisons | Ordered bit keys | Comparisons with signed-zero handling |
| Mixed-batch copy and extrema scan | Endpoint first | Any order, with fallback | Ordinary copy and selection |
| Cached interior-first, endpoints-last schedule | Supported | Caller order | Caller order |

- Endpoint-only scanning requires N >= 2, K >= 2, and every probability equal to 0 or 1. It requires directly stored observations and probabilities and a numeric result type. Direct quantileInto calls additionally require directly stored output.
- Ordinary quantiles require observations without NaNs and accept infinities. Floating endpoint scans decline to supply extrema when they encounter a NaN. Callers are responsible for the input precondition across all selection and sorting paths.
- The endpoint scan chooses negative zero for the minimum and positive zero for the maximum when both signs occur. Ordinary quantiles preserve the sign of a selected observation and permit either sign among tied zeros. The sorted path reads the stored rank directly; mixed batches need no extra scan to resolve ties.
- Mixed float/double scans finish the copy but require ordinary selection if any NaN or negative zero occurs. Integer scans cannot require this fallback.
- Floating endpoint scans and mixed-batch copy shortcuts are bypassed during compile-time evaluation.
- Scheduling changes require directly stored workspace, probabilities, and output. Generic views retain the applicable general path, preserving observable iterator behavior. Copying a view can produce a directly stored workspace for subsequent selection.
- Three-probability batches automatically allocate a cache only for integer observations with N >= 256, using adaptive pivot selection. This includes `allowModifySlice=true` and all allocation policies. Two-probability batches and smaller or floating-point three-probability batches remain uncached. Direct callers of the scratch overload of `quantileInto` continue to use midpoint selection.
- No shortcut sorts the entire observation workspace eagerly. Rank selection partitions observations as needed.

## Implementation and maintenance

The existing `mir.stat.descriptive.univariate.quantiles` import re-exports ordinary quantiles from [ordinary.d](../source/mir/stat/descriptive/univariate/quantiles/ordinary.d). Ordinary selection uses `dispatchQuantile`, `allocatedQuantile`, `tryScanQuantileEndpoints`, `mixedQuantileInterior`, `copyQuantileExtrema`, `quantileIntoImpl`, `orderedQuantileBatch`, `selectQuantileImpl`, and `partitionQuantileRank`. Ordinary and weighted calculations share rank and interpolation arithmetic in [common.d](../source/mir/stat/descriptive/univariate/quantiles/common.d) and the beta kernel in [harrell_davis.d](../source/mir/stat/descriptive/univariate/quantiles/harrell_davis.d).

[frequency.d](../source/mir/stat/descriptive/univariate/quantiles/frequency.d) exposes count-based quantiles, derived statistics, and table factories. [weighted.d](../source/mir/stat/descriptive/univariate/quantiles/weighted.d) exposes the corresponding relative-weight APIs. The quantiles package re-exports all three families and tests their agreement on equivalent inputs. Both weight interpretations use [paired.d](../source/mir/stat/descriptive/univariate/quantiles/paired.d) for paired inputs, preparation, and evaluation. [tables.d](../source/mir/stat/descriptive/univariate/quantiles/tables.d) keeps the public table handles with their private sorted and partitioned storage.

Cached rank selection and strategy dispatch are implemented in [internal/partition.d](../source/mir/stat/descriptive/univariate/internal/partition.d). The selector adapted from mir-algorithm's Phobos-derived rank-guided implementation lives in [internal/rank_partition.d](../source/mir/stat/descriptive/univariate/internal/rank_partition.d).

Update this page when changing eligibility rules, thresholds, scheduling, allocation behavior, or helper boundaries. Keep numerical definitions and public contracts in the API documentation. Mermaid diagrams render directly on GitHub; edit their source here rather than maintaining separate image copies.

## Choosing a weighted quantile query API

Choose the function family by what a row represents. With values `[0, 10]` and counts `[1, 1]`, `frequencyQuantile(values, counts, 0.5)` returns 5, the ordinary type 7 median of the represented sample. With the same inputs, `weightedQuantile(values, weights, 0.5)` returns 0, the first observation whose cumulative relative weight reaches one half. Integral weight storage works with either family. Public calls select the estimator with an optional algorithm argument. The function name determines how to interpret the weights.

The frequency family defaults to type 7. Types 1–3 calculate ordinary ranks in the query precision using the total count and resolve them against exact cumulative counts. Types 1 and 3 select an observation and preserve its type. Type 2 averages adjacent expanded-sample ranks at an ordinary type 2 boundary. Types 4, 5, 6, and 9 use the same rank helper for ordinary and frequency samples. It forms small ranks in the query precision (promoted to at least double). For supported totals above the precision-dependent threshold it recovers the low part of the product, then applies the ordinary offset before rounding the fraction. Interpolation retains the fraction in real precision. Types 7 and 8 retain their existing rank formulas. Counts accumulate exactly without expanding observations. Frequency Harrell–Davis and trimmed Harrell–Davis sort the positive-count rows as needed and use the total count as the beta sample size. Each row spans all its expanded ranks. The shared kernel computes suffix mass by subtracting integer cumulative counts before conversion. When both beta shapes qualify for the large-shape expansion, frequency HD evaluates each boundary as an offset from the target probability. It retains the low part of the count-times-probability product and supplies the resulting displacement directly to the beta tail. Trimmed HD solves the equal-density equation in offsets for both mixed- and large-shape beta tails when the trimming width is at most a quarter of the smaller probability tail. Mixed-shape tails retain the beta kernel's interpolation between grid points. Wider windows and the near-median overlap calculation retain their existing coordinates. Sorted frequency tables use stored cumulative counts to evaluate quantiles and IQR for all thirteen estimators. These include types 1–9 and the direct and corrected midpoint variants of both untrimmed and trimmed Harrell–Davis. Harrell–Davis IQR reuses the one-shot spread calculation without allocating query scratch or sorting again. Partitioned frequency tables support types 1–9 by default. Selecting either trimmed Harrell–Davis estimator at construction lets the same table answer quantile and IQR queries with either trimmed variant. One-shot frequency IQR and MAD accept the same estimators and midpoint options as sorted frequency tables. For Hyndman–Fan IQR, each quartile retains its selected observations and interpolation fraction until the ordinary spread calculation takes their difference. One-shot calls can select both quartiles in a single batch; sorted and partitioned tables query their prepared counts. For Harrell–Davis IQR, both quartiles use the same sorted positive-count workspace and centering rule as ordinary IQR. Frequency MAD uses the selected estimator at probability 0.5 for both the center and the absolute deviations. The counts remain paired with their observations in both stages. For Harrell–Davis MAD, both stages use the beta estimator on compressed counts. For untrimmed MAD, integral observations use unsigned offsets before conversion, and tightly clustered floating-point observations are centered before the first estimate. Trimmed frequency MAD retains the median window's origin and measures deviations from the center in those coordinates. For integral Hyndman–Fan observations the two selected center endpoints describe an integer or half-integer. The second query reads whole distances through a lazy view, and restores their common half-unit before the final conversion. Ordinary wide-integer MAD shares this centering arithmetic. For floating-point observations, ordinary and frequency MAD subtract an exactly representable median directly. When the midpoint rounds, they measure distances from the nearer middle observation and restore the common half-gap after selecting the median deviation. Ordinary floating-point MAD reuses its selection workspace for the deviations. The same naming extends to median, interquartile range, median absolute deviation, explicit ordering, caller storage, and GC, RC, and custom allocation. For example, `frequencyQuantileAssumeSortedInto` reads ordered observation/count pairs, while `frequencyQuantileSortFirstInto` sorts the supplied pairs in place. Both write the batch into caller storage.

## Ordering weighted observations

`weightedQuantileSortFirstInto` borrows writable observation and weight views. It validates the inputs, output length and scratch capacity before moving rows. It compacts positive rows in input order by swapping complete pairs, then uses the same ordering rules as owning preparation to retain, reverse, or sort that prefix. Zero-weight rows remain paired at the tail. Scratch contains only cumulative masses and any required upper-tail masses for the positive prefix. Both caller-storage APIs share the cumulative preparation and output loop; only assume-sorted input needs a mapping across skipped rows.

The owning `weightedQuantileSortFirst`, `rcWeightedQuantileSortFirst`, and `makeWeightedQuantileSortFirst` entry points prepare the positive-weight workspace without attempting batch partition selection. They use the same order detection, reversal, comparison sort, cumulative preparation and query evaluation as the ordinary sorted fallback. The allocator owns the copied rows and any batch output. A Phobos sorted range orders only the observations, so weights within ties still participate in order detection. An `assumeWeightedSorted` pair goes directly to the assume-sorted preparation. The choice of preparation is made at compile time.

Sorted table construction and one-shot calls share two preparation steps.
`copyWeightedRows` copies positive-weight rows and detects ascending or
descending order by value, breaking ties by raw weight.
`orderAndAccumulateWeightedRows` uses ascending rows directly, reverses
descending rows and sorts unordered rows before accumulating masses.

`prepareWeightedQuantileWorkspace` runs both steps for sorted tables and
calls that cannot use batch selection. Only `allocatedWeightedQuantile`
can try selection between the two steps. It does so for eligible one-shot
requests on unordered rows. Success supplies the answers directly. If
selection declines, ordering and accumulation reuse the same copy, even
when selection has already permuted some rows.

The explicit `weightedQuantileAssumeSorted`, `rcWeightedQuantileAssumeSorted`, and `makeWeightedQuantileAssumeSorted` entry points require positive-weight rows ordered by observation value and then raw weight. Each copies those rows in order and calls the shared cumulative-weight preparation directly. It never partitions, reverses, or sorts the workspace. A Phobos `SortedRange` describes only the observations; callers still supply ordered weights within ties. `assumeWeightedSorted(values, weights)` borrows both aligned inputs in a `SortedWeightedObservations`. The three owning assume-sorted functions also accept this pair and unpack it for their two-input overloads. Passing that pair to `weightedQuantile`, `rcWeightedQuantile`, or `makeWeightedQuantile` dispatches to the corresponding sorted path. The allocation policy owns the positive-row workspace and any batch output. Custom scratch is released on return or failure; the caller disposes a successful custom batch result with the same allocator. Selected zeros follow the ordinary weighted convention: opposite signs compare equal.

`weightedMedianAssumeSorted` uses the relative averaged inverse CDF at probability 0.5. `weightedInterquartileRangeAssumeSorted` prepares one sorted workspace for both quartiles and retains their existing spread arithmetic. Both use GC-managed scratch and accept the same observation and weight slice conversions as weighted quantiles. Observation conversions must preserve the element type unless the caller supplies the converted slice explicitly. The ordinary, RC, and custom allocator weighted median and IQR functions accept an `assumeWeightedSorted` pair and apply the same ordering contract with their respective scratch policies. The GC weighted median and IQR overloads forward ordered pairs to their respective assume-sorted functions. Each unpacks the pair and calls its two-input overload. All relative-weight IQR overloads accept the same estimator and relative method as weighted quantiles and use both for each quartile. Weighted MAD applies the same estimator and method to its center and to the median of the absolute deviations. Omitting the method selects automatic, with type 1 as the default estimator for relative IQR and type 2 for relative MAD. The scalar results own no storage. With assertions enabled, the custom allocator overloads check ordering during the existing input validation pass, before allocating scratch. The GC and RC overloads check ordering as they copy the positive-weight rows.

The direct `weightedQuantileAssumeSortedInto` batch API accepts separate observations and weights or their ordered pair. It borrows the observations and writes into caller output. Both the query and its sizing helper accept the algorithm first, defaulting to relative weights, as in the owning sorted API. The caller supplies numeric scratch: `ulong` for frequency counts or `real` for relative weights. `weightedQuantileScratchLength` computes an exact size from the row and positive-row counts, or a worst-case size from the row count alone. An unrepresentable element count raises `OutOfMemoryError` in all build modes. Positive rows use one cumulative mass each, plus an upper-tail mass for relative estimators requiring effective sample size. For one or two zero weights, the existing weight-copy pass records how many positive rows precede each skipped row. These two ranks suffice to recover source indices without any index scratch. With three or more zero weights, scratch stores a source index for each positive row. Accessing a cumulative mass or upper-tail mass reads only numeric scratch. The borrowed view resolves the source row when an estimator requests its observation value. Owning and borrowed paths share cumulative preparation and estimator evaluation. Output follows probability order and scratch can be reused without clearing.

Equal-weight entries with opposite signed zeros use the usual sort as well,
so queries preserve the zero sign selected by that sort. Recognizing order
uses constant extra storage and takes at most linear time.

### Small relative inverse-CDF batches

For `type1` and `type2` with integer-typed relative weights, batches of 2 through 8 directly stored probabilities can use selection at any sample size. Batches of 9 through 16 require at least 1,024 positive-weight rows. Larger batches use sorted preparation. The GC, RC, and custom allocator calls share the eligibility checks in `tryWeightedBatch`.

Frequency and relative-weight calls use the same cutoff for 9 through 16 probabilities. Partitioning can save a full sort on large shuffled samples, especially for clustered queries. Sorting can be faster on small samples with dispersed queries or on nearly sorted observations. The fixed stack buffers reserve space for the maximum batch even for shorter requests. The partition work budget remains eight times the positive row count.

A single `type1` or `type2` request can also use selection for
integer-typed relative weights when its probability is strictly between 0 and 1.
There is no minimum row count. For example, with values `[30, 10, 20]` and
weights `[1, 1, 2]`, the lowest value, 10, holds exactly 25% of the weight.
For a scalar `0.25` or a directly stored one-element batch `[0.25]`,
`type1` selects 10 and `type2` averages 10 and 20 to give 15.
The same rule for choosing selection covers
`weightedMedian` and its RC and custom-allocator variants at 0.5.
The scalar form reads the probability after copying the observations, so a lazy
input can update a probability passed by reference.
The same exact-sum check, signed-zero handling, and partition work limit apply.
Single requests at 0 or 1 use ordinary preparation.

For example, a batch requesting the 25th and 75th percentiles partitions the
unordered workspace around a pivot. The total weights below and equal to the
pivot identify which requests it answers and which still need a lower or higher
value. Selection visits only ranges with outstanding requests and writes answers
in caller order. It keeps at most sixteen requests and answers on the stack.

`tryWeightedBatch` checks that the maximum weight times the number of positive
weights fits an exact integer bound for the accumulator. This makes partition
sums independent of addition order. The total must also fit the exact integer range of the query precision (the probability type promoted to at least double). This keeps distinct group boundaries distinct after division. Larger totals use sorted lookup, which can check neighboring groups. A floating observation of negative zero
uses the ordinary sort to preserve tie behavior. Each pivot is the median of
three observations sampled near the quarter, halfway, and three-quarter
positions. If partitioning would visit more than eight times the original row
count, preparation sorts the partially partitioned workspace and evaluates the
entire batch from its cumulative weights.

With `type2`, a query at or within the one-sided tolerance below a group boundary averages that value with the next distinct value. For example, with
values `[10, 20, 20, 30]` and equal weights, probabilities 0.5 and 0.75
return 20 and 25 respectively. At a boundary, selection scans the upper
partition for its minimum, charging the scan to the same work budget. When
the upper partition is empty, the nearest higher ancestor pivot supplies the
successor. Repeated requests at that boundary share the midpoint. Plain
`type1` omits this logic at compile time.

### Small frequency-weighted batches

For supported frequency estimators, a scalar probability or a directly stored
one-element batch can use partition selection when the probability is strictly
between 0 and 1 and the unordered workspace contains at least 32 positive-weight rows. Batches of
2 through 8 directly stored probabilities require at least 64 positive-count
rows. Batches of 9 through 16 require at least 1,024. These cutoffs count
positive rows, regardless of the sum of their occurrence counts. GC, RC, and custom allocator calls share this path.

`frequencyQuantileRank` supplies the same zero-based rank and interpolation
fraction for sorted lookup and batch selection, including the compensated
calculation for large totals. Each probability requests its rank and, for a
nonzero fraction, the adjacent rank. The partition traversal compares these
as one-based positions against exact cumulative occurrence counts. It keeps
one request per probability for types 1 and 3 and writes the selected observations directly to the batch. Interpolating estimators keep up to 32 requests and selected observations on the stack. If the ranks
select different values, their interpolation uses the original observation
type before conversion to the result type. For example, with values
`[10, 20, 30]` and counts `[1, 2, 1]`, the type 7 median is 20 and the 75th
percentile is 22.5. No call expands the counts into repeated observations.

The same partition work limit and negative-zero fallback apply as for relative
weights. Sorted lookup casts when both ranks fall within a single row and
interpolates when they span two rows. For integer observations, selection records
whether a selected value occurs in multiple rows. Only when such a tie makes
the two operations round differently does it defer to sorted lookup. Smaller workspaces and larger batches use sorted cumulative counts.

## Related weighted workspace preparation

The internal `compareRelativeCdfBoundary` helper compares an interior type 1 or type 2 query with the cumulative mass at the end of a distinct observation value. It takes the cumulative masses at the neighboring distinct values so splitting a weight across tied rows does not introduce a boundary. For an isolated boundary, it uses the same comparison precision and type 2 tolerance as the ordinary estimator. If neighboring boundaries coincide in that precision, it compares against the stored `real` ratio with exact-boundary averaging. `relativeCdfBoundary` handles the rare case where first rounding a ratio to `real` and then to the comparison precision would select the wrong neighbor. Sorted lookup starts with a wide cumulative-mass search. When a boundary can affect the result, it checks the neighboring distinct values by row index. Borrowed sorted lookup uses the same comparison and reads only the selected observation when both neighboring row boundaries are outside the comparison window.

Sorted and assume-sorted calls reuse the weight fields for cumulative masses.
Frequency counts use `cumulativeSumInto` with `ulong` and `Summation.naive`,
preserving exact integer addition after validation. The usual relative type 1
and 2 path scales weights by a common power of two and uses Kahan summation.
Estimators that use an effective sample size also retain the final summation
state. Their usual scale is the largest positive weight, except that trimmed
Harrell–Davis uses a power of two.

For types 1 and 2, when `real` has the precision of `double`, rounding the total can move a
boundary onto the query. For example, the weights `[1, 1 + double.epsilon]`
sum to 2 in that precision, but the first weight's share rounds to the
`double` immediately below 0.5. Averaging at 0.5 would give the wrong median.

On these platforms, `accumulateRelativeCdf` stores exact scaled prefixes until
an addition loses precision. It then scans the remaining raw weights to
compute a two-term total. A second pass uses the division remainder to
correct each normalized boundary before storing it in the same workspace.
Tables and batches retain the complete boundary sequence.

The correction can itself round a ratio onto a midpoint. When the result
is close to a midpoint or the residual calculation could underflow,
`exactCdfBoundary` converts the two stored masses to integer multiples of
the smallest positive subnormal. The integers have a fixed capacity because
each scaled weight is below two and the row count fits in `size_t`.
The same division routine used for fractional ranks rounds the ratio to
nearest, with ties to even. This preserves the information in both terms
of each mass. It cannot recover bits lost earlier during weight scaling
or summation.

For a single query, the last corrected boundary of a 16-row block can rule
out that entire block if it falls strictly below the query. The search keeps
the prefix at the start of the first possible block and evaluates its rows
individually. It continues through the type 2 averaging tolerance so that
neighboring boundaries that round together remain visible. Skipped prefixes
become zero and the unused suffix becomes one. These markers are valid only
for that query. The block size affects the work repeated at the candidate
and does not enter the numerical comparison. No extra array is required.

## Relative types 4 through 9 query intervals

For at most four positive-weight observations, `weightedUniformQuantileAt` keeps
the full scan to avoid binary-search overhead. For larger inputs, it searches
the prepared cumulative weights for the first and last observations overlapping
its probability window.
Relative quantile queries accept a `RelativeQuantileMethod` after the algorithm. Types 1 and 2 use the empirical CDF for every method. For types 4–9, `automatic` selects `akinshin`. An explicit `fractionalRank` finds the positive-weight row containing the probability, interpolates its rank within that row's cumulative mass interval, and adds the ordinary Hyndman–Fan offset. This is the positive-weight definition in [collapse](https://cran.r-project.org/web/packages/collapse/refman/collapse.html#fquantile). Mir omits zero weights and orders tied values by ascending weight. Removing or splitting a positive weight can change the neighboring ranks. Equal positive weights use ordinary Mir ranks.

Relative IQR keeps the observation origin and offset of each type 4–9 quartile until subtraction. Fractional ranks use the adjacent observations, and Akinshin windows identify their contributing observation range during the existing overlap scan. Trimmed Harrell–Davis uses each retained window for IQR and retains the median window's origin when forming deviations for MAD. Untrimmed Harrell–Davis uses the endpoints of the sorted workspace to choose a shared origin for IQR. For untrimmed Harrell-Davis MAD, both direct and midpoint queries scan the positive-weight floating-point observations before sorting and subtract a common origin from tightly clustered values. They compute the center and deviations in those coordinates. Type 2 checks the positive-weight range before preparation because partition selection can finish without ordering the rows. These centering calculations need no additional scratch storage. Types 1 and 3 use the selected observations directly.

Relative type 3 uses fractional rank for both `automatic` and `fractionalRank`. Each transition lies halfway between the normalized cumulative weights of adjacent positive rows. An exact midpoint selects the even one-based rank; equal positive weights use the ordinary represented boundaries. Unequal weights retain both the raw masses and the two-term prefix index. Binary search compares the query directly with each transition in mass units. If the signed distance from the transition is within the error bound, the exact scan compares twice the residual mass with the width of the row. When an integral weight type is wider than the significand of `real`, owned rows keep the integer mass and caller-scratch queries read it from the original weight view. Two exact 32-bit pieces supply the prefix calculation, and the fallback compares integer masses directly. The result preserves the observation type. This nearest-even extension is specific to Mir.

For types 4 through 9, fractional-rank preparation checks the smallest positive weight before building two-term cumulative masses in the two workspace fields. With indexed masses, a query locates the interval by binary search. When the smallest-to-largest weight ratio is at most the positive row count times `real.epsilon`, preparation retains the raw masses. The spare field in each pair of rows stores one word of their two-term ending prefix. Binary search locates a candidate row, and a query reconstructs an intermediate prefix from one raw weight. The query accepts the indexed result when its error budget resolves the row, the neighboring observations, the interpolation direction and the rounded fraction. An ambiguous query scans the retained masses in exact binary integer units using bounded stack storage. This takes linear time only for that query. It rounds the interpolation fraction to `real` using the integer remainder, including nearest-even ties at subnormal spacing. Both paths interpolate at most two observations and use the same caller scratch capacity. Relative Harrell–Davis estimators require the Akinshin method.

For the indexed check, let `n` be the positive row count and `S` the high word of the scaled total. With round-to-nearest arithmetic and gradual underflow, preparation uses a mass-coordinate error unit of `256 * (n + 1) * (real.epsilon² * S + real.min_normal)`. Two-term prefix addition and recovery each stay within one unit. Propagating these errors through the largest Hyndman–Fan offset (type 9) bounds the width error by 25 units, the adjusted numerator by 81, and the choice of interpolation direction by 189. A margin of 256 units covers these decisions and the final residual test against both half-ULP boundaries of the candidate fraction. Equality at a margin selects the exact scan.

The Akinshin estimators use the uniform CDF window in the [Akinshin reference implementation](https://aakinshin.net/articles/weighted-quantile-estimators/#reference-implementation), with Kish effective sample size and the selected Hyndman-Fan rank. Mir returns the positive-weight extrema at the endpoints. Upper-half queries search the suffix weights in reverse index order. For type 4, reflecting the rank changes its offset from zero to one. Shifted
first-window type 7 and reflected type 4 queries compare boundaries after subtracting the same origin
used by their overlap calculation.

Both the value-scale scan and the coefficient/estimate scan visit only the
resulting observation interval. They retain ascending observation order, the
existing overlap expressions, Kahan accumulation, and final clamping. Boundary
searches add no storage. Query cost is O(log n + k), where k is the number of
observations in the selected interval; broad windows can still require O(n).
Equal positive masses use the ordinary rank and interpolation rules on the sorted observations. Otherwise, before overwriting the original masses, preparation checks for tiny relative weights and searches the sorted suffixes for boundaries near either limiting window edge. Type 7 approaches these edges from the interior. The boundary check uses a distance of at most `sqrt(real.epsilon) * totalMass` in mass units. Tiny individual masses retain the full compensated scan. For a close clamped boundary with ordinary-sized masses, the two existing mass fields hold the high and low parts of each cumulative mass. Queries binary-search those boundaries and scan only the overlapping rows. Power-of-two normalization preserves the represented ratios for the common-coordinate overlap calculation. Proximity only selects this calculation; the sign of the resulting overlap determines whether a row contributes.

## Reusable weighted quantile tables

Use a scalar call for one probability and a batch when the full set of probabilities is known. The default sorted table types are `WeightedQuantileTable` for relative masses and `FrequencyQuantileTable` for counts. The corresponding partition types are `PartitionedWeightedQuantileTable` and `PartitionedFrequencyQuantileTable`. Each public struct stores its shared implementation by value, so generic functions can infer the iterator and allocation parameters from the table type. For separately arriving queries over the same data, the weighted table prepares sorted rows and cumulative weights once. Without an explicit estimator, the `weightedQuantileTableSortFirst`, `rcWeightedQuantileTableSortFirst`, and `makeWeightedQuantileTableSortFirst` factories perform this same preparation and return the same table type as their unsuffixed counterparts. See the [runnable weighted quantile comparison](../benchmarks/weighted-quantiles/README.md) for preparation and query costs across workloads.

For sorted and partitioned relative-weight tables built with an explicit estimator, `table.median` is `table.quantile(0.5)` with the construction estimator. This includes nearest-even selection for type 3. The default type 1/2 table still uses type 2 for the median, as does `weightedMedian`. Use `table.interquartileRange` for the construction estimator or, on a table supporting several estimators, `table.interquartileRange!(QuantileAlgo.type8)` for a supported alternative such as type 8 on a continuous table.

The table IQR uses the same precision rules as one-shot relative IQR. For example, with equal weights on four consecutive integers ending at `ulong.max`, type 7 returns an IQR of 1.5 even though subtracting the two double-precision quantiles gives zero. Type 3 takes the difference of the selected observations before conversion. Types 4–9 retain each quartile’s origin and offset through subtraction. Harrell–Davis tables reuse the centered spread calculation with the stored effective sample size and, for trimming, the squared mass. These queries need no additional table fields or scratch storage.

Passing `QuantileAlgo.type3` to a relative-weight `SortFirst` factory constructs a `NearestEvenWeightedQuantileTable`. The default `automatic` and explicit `fractionalRank` methods select the same table. It answers type 3 only and preserves the observation type unless the caller requests a conversion. The table owns two mass fields per positive row. Unequal weights always retain the raw masses and paired prefix index described above, including exact integer masses when needed. Queries reuse the one-shot nearest-even search and exact fallback without allocating scratch.

Passing a type 4 through 9 to a relative-weight `SortFirst` factory constructs a `ContinuousWeightedQuantileTable`. Its scalar `quantile(p)` uses the selected estimator, and `quantile!(other)(p)` can use any of the six estimators with the same method. The factory resolves an omitted or `automatic` method to `akinshin`. For fractional ranks, pass the method after the estimator, as in `weightedQuantileTableSortFirst!(QuantileAlgo.type7, RelativeQuantileMethod.fractionalRank)(values, weights)`.

The method is a template parameter. Each table retains only its method's one-shot preparation metadata and two mass fields per positive row. Equal weights use ordinary ranks. Akinshin windows use cumulative or two-part prefixes for bounded scans and retain the compensated scan for tiny masses. Fractional ranks use two-term prefixes for ordinary unequal weights and retain raw masses with a paired prefix index for exact fallback with tiny weights.

Passing a Harrell–Davis estimator to a relative-weight `SortFirst` factory constructs a `HarrellDavisWeightedQuantileTable`. Choose trimming at construction. For example, `auto table = weightedQuantileTableSortFirst!(QuantileAlgo.trimmedHarrellDavis)(values, weights);` prepares a trimmed table. Use `table.quantile(p)` for direct integration or `table.quantile!(QuantileAlgo.trimmedHarrellDavisMidpoint)(p)` for corrected midpoint integration. The untrimmed pair works the same way. This saves repeated sorting and accumulation when probabilities arrive separately, especially when trimming limits evaluation to a small part of the sample.

Each positive row retains its observation and two independently accumulated masses, one from each end. The table also retains the effective sample size. Untrimmed preparation divides by the maximum weight. Trimmed preparation divides by a power of two and retains the sum of squared scaled weights to preserve exact trimming boundaries. Switching between trimmed and untrimmed queries therefore requires another table. Each query reuses the one-shot evaluator for beta shapes, midpoint eligibility and interval weights. Trimmed queries also locate and clip the probability-specific window.

Entries are read-only after construction. Queries allocate no scratch. GC and RC copies share the rows. Dispose of custom tables once through the original allocator. The default type 1/2 table retains one mass field per row.

Frequency and relative-weight partition tables allocate their rows and cache at construction. Copies share both. A single positive row needs no cache. For `n > 1` positive rows, the GC, RC and custom factories reserve `min(n, 255, max(64, n / 32))` nodes using integer division. The cache grows beyond 64 nodes at 2,080 rows to reuse more pivots across dispersed queries. At 8,160 rows it reaches the limit of 255 one-based byte indices. Zero denotes a missing link. Once the cache fills, further queries partition unresolved row intervals without saving additional nodes.

A pivot ordered by observation and mass can span several identical rows. Fractional ranks, Akinshin windows and trimmed Harrell-Davis windows use `pivotRowOffset` to find the individual row by binary search within that group. Each estimator supplies its own boundary comparison. For a reflected Akinshin window the offset counts from the last row of the group.

The explicit `frequencyQuantileTableByPartition` family copies positive-count rows. The default partitioned table selects ranks for types 1–9 from raw counts. When interpolation within a tied value would round differently from conversion, a second partition by count within that group identifies boundaries between rows in their sorted count order. When a zero pivot groups both signs of zero, a partition by raw count resolves their sorted rank order. Zero observations with the same positive count must have the same sign because sorted preparation can permute those rows. Zero-count rows are ignored.

Pass `QuantileAlgo.trimmedHarrellDavis` or `QuantileAlgo.trimmedHarrellDavisMidpoint` to a frequency `ByPartition` factory to prepare a trimmed table. The chosen estimator is the default for quantiles, the median and IQR. Quantiles and IQR can also request the other trimmed estimator. The table retains the extrema and orders pivots by observation and then by count. This preserves the sorted evaluator’s row widths within ties. Each row still stores only the observation and its raw count.

The sorted and partitioned frequency evaluators use the same comparisons in exact count units near the median and the same probability or offset coordinates elsewhere. A partition query isolates both ends of the window, protects the lower pivot while locating the upper one even after the cache fills, and sorts only the intervening rows including the boundary rows. A cursor accumulates exact counts, rewinding between the scale and coefficient passes without allocating query scratch. Copies share the rows and cache, so serialize queries across copies. Partitioning can save an initial full sort for a few or clustered requests on shuffled data. Preparing sorted counts can be faster for already ordered data or many dispersed queries.

For relative weights, `tryWeightedQuantileTableByPartition`, `tryRcWeightedQuantileTableByPartition`, and `tryMakeWeightedQuantileTableByPartition` return a nullable table. The validation traversal expresses the positive weights as integers on a common power-of-two grid. The integer total must fit in the smaller of the `real` significand and 64 bits. This makes every partial mass exact regardless of partition order. Positive-weight observations containing both signs of zero also decline. A single positive-weight row always qualifies. A decline allocates no storage; the caller can choose `SortFirst` for ordered accumulation. Eligibility can depend on the target precision of `real`.

For types 1 and 2, the copy uses the same power-of-two normalization as sorted inverse CDF. The table shares the bounded node cache and ownership policy used for frequencies. Each pivot stores normalized mass before and through the equal-value group. Queries compare probabilities with those cumulative masses divided by total mass. Queries near an interior boundary use the same comparison as sorted lookup. The table can locate an adjacent group by row index through the existing partition cache, including when two boundaries round to the same probability. Type 2 averages with the next distinct value when the comparison reaches the group boundary.

### Partitioned relative-weight trimmed Harrell-Davis

Pass `QuantileAlgo.trimmedHarrellDavis` or `QuantileAlgo.trimmedHarrellDavisMidpoint` to any relative-weight partition factory. The chosen estimator is the default for quantiles, the median and IQR. Quantile and IQR queries can select either trimmed variant. Both use the same window and partition cache. As with sorted Harrell-Davis, `automatic` and `akinshin` accept the selected estimator and `fractionalRank` is unavailable.

```d
alias A = QuantileAlgo;
auto candidate = tryWeightedQuantileTableByPartition!(A.trimmedHarrellDavis)(values, weights);
if (!candidate.isNull)
{
    auto table = candidate.get;
    auto center = table.median;
    auto tail = table.quantile!(A.trimmedHarrellDavisMidpoint)(0.95);
}
```

The table scales each positive weight by the same power of two as sorted trimmed preparation. In addition to the common mass check, construction bounds the sum of squares in grid units. If the largest integer weight on the grid needs `b` bits and there are `n` positive rows, the bound requires `n * 2^(2b) <= 2^d`, where `d` is the smaller of 64 and the significand width of `real`. This sufficient condition can decline some inputs whose actual sums would fit. A single positive row always qualifies. Weights such as `[1, 2, 3]` qualify because trimming does not divide by the largest weight. If construction declines, callers can use a sorted trimmed table.

Each row retains its observation and one scaled mass. The table also stores the extrema, total mass, sum of squared masses and Kish effective sample size. Exact partial sums allow the evaluator to recover each suffix by subtracting the prefix from the total. The shared frequency and relative partition code orders ties by mass, isolates the window and sorts its rows in place. Queries use no allocated scratch. A few nearby requests can avoid a full sort. Many dispersed requests or a wide window from concentrated weights can favor sorted preparation.

### Partitioned fractional ranks

Pass type 3 to a relative-weight partition factory for nearest-even selection. For types 4 through 9, request `RelativeQuantileMethod.fractionalRank` explicitly. This keeps the default Akinshin interpretation of those estimators separate. A successful construction returns a `PartitionedFractionalRankQuantileTable` in a `Nullable`. The same table can answer all seven fractional-rank estimators. Serialize queries through copies because they share mutable partitions.

```d
alias A = QuantileAlgo;
alias M = RelativeQuantileMethod;
auto candidate = tryWeightedQuantileTableByPartition!(A.type7, M.fractionalRank)(values, weights);
if (!candidate.isNull)
{
    auto median = candidate.get.median;
    auto nearest = candidate.get.quantile!(A.type3)(0.9);
}
```

Partitioning can save sorting work for a few queries on large unordered samples, especially when the probabilities are close together. Sorted preparation generally favors small or already ordered samples and long sequences of spread probabilities. If construction declines, pass the same estimator and method to the corresponding `SortFirst` factory. Omitting `fractionalRank` for type 7 would switch the median to Akinshin.

To answer both queries in the example after a decline, prepare two sorted tables. Use `weightedQuantileTableSortFirst!(A.type7, M.fractionalRank)(values, weights)` for the median and `weightedQuantileTableSortFirst!(A.type3)(values, weights)` for nearest-even selection. For unequal weights, sorted type 3 retains raw masses to resolve exact ties. Sorted fractional-rank types 4 through 9 normally store two-term prefixes for interpolation and retain raw masses only when tiny weights require them. Partitioned tables can share one representation across all seven types because construction certifies exact partial sums.

The exact-sum and signed-zero checks above apply before allocation. Each positive row retains its observation and one scaled mass. The pivot comparison orders equal observations by weight, matching sorted fractional ranks. A node can span several identical pairs. A binary search within that group resolves the individual row. Selection compares cumulative masses with a two-term product of probability and total mass. Type 3 compares that product with the halfway mass and uses the one-based rank to resolve ties. Equal positive weights use ordinary ranks.

For types 4 through 9 the partition lookup supplies the selected row’s mass and the exact mass before it to the indexed interpolation helper. When the sorted evaluator would retain raw masses for tiny weights, exact partial sums alone do not guarantee the same rounding of the interpolation fraction. The exact evaluator can instead work on at most three stack rows. Each exterior range contributes its full mass and the value of its nearest neighbor to the selected row. This preserves the displacement within the selected row and both possible interpolation endpoints. Queries allocate no heap scratch.

### Partitioned Akinshin quantiles

Pass type 4 through 9 to any relative-weight partition factory, optionally with `RelativeQuantileMethod.akinshin`. The estimator determines the default query, and one `PartitionedAkinshinQuantileTable` answers all six types. The caller chooses whether to try partitioning and how to handle a decline. No one-shot or sorted call switches to partitioning.

```d
alias A = QuantileAlgo;
auto candidate = tryWeightedQuantileTableByPartition!(A.type7)(values, weights);
if (!candidate.isNull)
{
    auto median = candidate.get.median;
    auto lower = candidate.get.quantile!(A.type4)(0.1);
}
```

The common exact-sum and signed-zero checks apply. Equal positive weights use ordinary ranks. For unequal weights, write the maximum in common grid units as an odd integer times a power of two. The odd integer must divide each weight in grid units so that normalization by the maximum is exact. For example, [3, 6, 12] qualifies while [1, 2, 3] declines. If the maximum occupies b bits and there are n positive rows, require n times 2^(2b) to fit within 2^p, where p is the smaller of 64 and the significand width of `real`. This conservative bound makes the squared masses and all their partial sums exact under both normalizations. It also excludes weights small enough to require the raw-mass scan. All eligibility checks finish before allocation.

The table owns one value and one normalized mass per positive row, plus the same bounded partition cache as fractional ranks. It retains the extrema and effective sample size. When either limiting window edge could be close to a grid point, construction probes the neighboring suffixes to apply the sorted evaluator's clamping test. If needed, the table records the scale and squared mass for the compensated evaluator. The indexed view reconstructs its exact power-of-two normalized prefixes with zero low parts. These probes cannot cause a decline.

Ordinary windows locate both edges using the same reflected and shifted CDF comparisons as sorted queries. A partition orders tied values by weight and resolves repeated identical pairs by rank. A six-row stack cache retains recent rows for narrow windows. When a window exceeds this capacity, the query orders its contributing rank interval and the adjacent rows read by the overlap calculations. The compensated evaluator finds the final rank by binary search in expanded mass coordinates only when the window exceeds the cache capacity.

The window searches identify ranks. To isolate those rows physically, the scan selects the lower rank first. If the partition cache is full, a second selection in the same unresolved range could move the lower pivot. The upper selection therefore skips that pivot group and starts with its exact ending mass. Sorting the isolated interval in place by value and then weight preserves cached pivot positions and cumulative masses. A query-local cursor accumulates or subtracts exact masses as the two passes move through the interval, including reflected windows. This avoids selecting each contributing row separately after the partition cache fills.

Both evaluators preserve sorted accumulation order and allocate no query scratch on the heap. Copies share mutable partitions and must be queried serially. Partitioning can save work for a few nearby queries on large unordered samples. Wide windows, scattered queries and cache exhaustion can favor sorted tables.
