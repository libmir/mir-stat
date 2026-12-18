# Weighted quantile benchmarks

| Workload | Starting point |
|---|---|
| One probability | Use `frequencyQuantile` for occurrence counts or `weightedQuantile` for relative weights. |
| Several probabilities known together | Pass them to one batch in the same family, including when they form an evenly spaced grid. |
| Probabilities arrive separately for the same observations and weights | Compare repeated scalar calls with `frequencyQuantileTableSortFirst` or `weightedQuantileTableSortFirst`. The table pays once to order rows and accumulate weights. Later queries search the cumulative weights. |

Use total time to decide whether reuse repays construction for your expected number of queries. If preparation can happen before queries arrive, use `prepared_sequence_ns` to estimate the cost of querying an already prepared table.

For ordinary observations and explicit partitioning, see [Reusable quantile tables](#reusable-quantile-tables).

## Run the comparison

From the repository root, with DUB and LDC installed:

```sh
cd benchmarks/weighted-quantiles
dub run --quiet --build=release --compiler=ldc2 -- --rows=65536 --queries=8 --pattern=ascending --rounds=7 --seed=379
```

Choose the weight case with `--weights`. Keep the seed and workload identical when comparing the two relative cases.

| `--weights` | Weights | Quantile definition |
|---|---|---|
| `frequency` (default) | Integer occurrence counts | Type 7 on the represented sample |
| `relative-integer` | The same integers interpreted as relative mass | Inverse CDF |
| `relative-fractional` | Each integer divided by eight and stored as a `double` | Inverse CDF |

The division by eight preserves the proportions exactly in binary. Both relative cases therefore use the same scalar reference answers. Integer-typed relative weights can qualify for partition selection on eligible queries; floating-point weights use sorted preparation. Compare the three methods within your weight case.

The runner prints CSV. Compare median `total_ns` across rounds for end-to-end cost. For a table, `build_ns` measures construction and `query_ns` covers all queries after construction. Scalar and batch calls report their full cost under `query_ns`. Each method uses the same inputs and probabilities, runs one warm-up, rotates position across measured rounds, and checks every answer against scalar quantiles for the selected interpretation using the original integer weights outside the timed region.

For table rows, `prepared_sequence_ns` reports the mean time to answer one full probability sequence on the same table after its first use. The runner repeats the sequence enough times to time at least 4096 scalar queries in one interval and checks all results afterward. This separate warm-table measurement is useful when a single query takes less than a clock tick. Divide by the number of probabilities for the average cost per query. The column is empty for scalar and batch rows.

Try 32, 2048, and 65536 rows and 1, 8, 16, and 64 queries. Choose `repeat` for the median, `cluster` for probabilities near the median, and `random` for probabilities across the distribution. `ascending` queries the evenly spaced interior probabilities in order. `shuffled` queries exactly that grid in a seeded permutation. To compare machines or revisions, record the compiler version, build flags, dependency versions, seed, and workload. The benchmark uses GC-backed APIs, unordered integer observations, and weights including zeros.

## Reusable quantile tables

Use the `tables` subcommand to compare four ways to answer the same sequence of probabilities. From `benchmarks/weighted-quantiles`, run:

```sh
dub run --quiet --build=release --compiler=ldc2 -- tables --family=ordinary --estimator=midpoint --rows=65536 --queries=8 --pattern=cluster
dub run --quiet --build=release --compiler=ldc2 -- tables --family=frequency --estimator=trimmed --rows=4096 --queries=8 --pattern=shuffled
dub run --quiet --build=release --compiler=ldc2 -- tables --family=relative --estimator=fractional --rows=4096 --queries=64 --pattern=random
```

| CSV method | Work included in `total_ns` |
|---|---|
| `scalar` | One independent call per probability |
| `batch` | One call with all probabilities, including result allocation |
| `sorted` | Build a sorted table and query it once per probability. For ordinary data, copy, sort and use `quantileAssumeSorted`. |
| `partitioned` | Build a partitioned table and query it once per probability, sharing established ranks or partitions |

Choose `--family=ordinary` (default), `frequency` or `relative`. All support `--estimator=type7` (default), `trimmed` for direct trimmed Harrell–Davis and `midpoint` for its corrected midpoint variant. Relative type 7 uses Akinshin. The relative family also accepts `type1` for the inverse CDF, `type3` for nearest-even selection and `fractional` for type 7 with fractional ranks. Compare methods within one family and estimator.

Use at least two rows. The default workload uses 4,096 distinct double observations starting at zero, shuffled with seed 379, and eight clustered queries. Use `--input=sorted` to keep the same sample in ascending order. The sorted method still pays for an owned copy. Frequency counts and relative masses cycle from eight down to one in observation order (`--weights=mixed`), or use `--weights=equal` for unit weights. Counts are unsigned integers and relative weights are doubles. For relative weights, `--weights=tiny` sets the mass of value zero to `0x1p-70`. If partitioning declines, its row reports `status=declined` and leaves the timings empty. No sorted fallback is timed in that row.

Try 32, 4,096 and 65,536 rows with 1, 8 and 64 queries. Use `--pattern=repeat` for the median or `cluster` for probabilities between 0.497 and 0.503. Compare with `random` across the distribution or use `ascending` and `shuffled` for the same evenly spaced interior grid in two orders. The observations use the supplied seed. The probability generator uses `seed ^ 0x9E3779B9` so the two shuffles use different draws and changing the input order leaves the probabilities fixed. Partitioning can save work for a few nearby queries on shuffled data. With many dispersed queries, compare the accumulated cost of new partitions against sorting once.

### Reading the table CSV

Compare median `total_ns` across the measured rounds (default seven). The runner rotates method order after one warm-up and checks every result against scalar calls outside the timed regions.

For short workloads the runner times several independent sequences together. The `trials` column gives the number of sequences per method in that round. Each table trial gets a separate allocation and an empty partition cache where applicable. The runner builds the group first, then queries each table once per probability. Scalar and batch calls use the same trial count. The CSV reports mean times per sequence in whole nanoseconds and storage per table. A declined row has zero completed trials.

The runner takes the largest group that fits `--max-trials` (default 128), 32,768 input rows and 256 lookups across the group. For trimmed estimators the lookup budget is eight. A single sequence always runs even if it exceeds a budget. Grouping reduces timer noise but changes the working set and allocation pattern. Use `--max-trials=1` to measure a single sequence per round.

- `build_ns` covers table allocation and preparation. It is zero for scalar and batch calls.
- `query_ns` covers the full first sequence, including any partition work triggered by new probabilities. Divide by `queries` for the mean first-pass cost. Very short timings can still round to zero, especially when a large sample limits grouping.
- `warm_query_ns` is the mean **per lookup** when replaying that same sequence on the last table in the group. Replays cover at least 4,096 lookups for rank estimators or 16 for trimmed estimators. This separate measurement is excluded from `total_ns`. New probabilities may require additional work.
- `retained_bytes` measures live table allocations through a counting wrapper around `Mallocator`, including partition storage. It excludes allocator overhead, table handles, inputs, output and temporary scratch. The one-shot methods retain no table.

This subcommand uses the custom allocator APIs throughout. Timing ends before releasing the table or batch result. Record the compiler, target, build flags and dependency versions alongside the CSV when comparing runs.

## Wide Akinshin windows

From `benchmarks/weighted-quantiles`, run the same first-percentile query twice on each RC table. A dominant weight on the largest observation makes the type 7 window cover roughly half the rows. This exercises the in-place interval sort and both passes over the contributing rows.

```sh
dub run --quiet --build=release --compiler=ldc2 -- wide-window --rows=4096 --rounds=3 --seed=504
dub run --quiet --build=release --compiler=ldc2 -- wide-window --rows=4095 --rounds=3 --seed=504
```

For a power of two m, use m rows for the ordinary window calculation or m - 1 for a compensated window with its limiting edge on a mass boundary. The largest observation has weight m and all others have unit weight. Try doubling m to check scaling. The runner reports construction, the first lookup and one immediate repeat separately in nanoseconds. It alternates table order after a warm-up and checks both results against the one-shot estimate outside the timed region.
