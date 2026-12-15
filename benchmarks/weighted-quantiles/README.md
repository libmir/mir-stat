# Weighted quantile benchmarks

| Workload | Starting point |
|---|---|
| One probability | Use `frequencyQuantile` for occurrence counts or `weightedQuantile` for relative weights. |
| Several probabilities known together | Pass them to one batch in the same family, including when they form an evenly spaced grid. |
| Probabilities arrive separately for the same observations and weights | Compare repeated scalar calls with `frequencyQuantileTableSortFirst` or `weightedQuantileTableSortFirst`. The table pays once to order rows and accumulate weights. Later queries search the cumulative weights. |

Use total time to decide whether reuse repays construction for your expected number of queries. If preparation can happen before queries arrive, use `prepared_sequence_ns` to estimate the cost of querying an already prepared table.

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

## Wide Akinshin windows

From `benchmarks/weighted-quantiles`, run the same first-percentile query twice on each RC table. A dominant weight on the largest observation makes the type 7 window cover roughly half the rows. This exercises the in-place interval sort and both passes over the contributing rows.

```sh
dub run --quiet --build=release --compiler=ldc2 -- wide-window --rows=4096 --rounds=3 --seed=504
dub run --quiet --build=release --compiler=ldc2 -- wide-window --rows=4095 --rounds=3 --seed=504
```

For a power of two m, use m rows for the ordinary window calculation or m - 1 for a compensated window with its limiting edge on a mass boundary. The largest observation has weight m and all others have unit weight. Try doubling m to check scaling. The runner reports construction, the first lookup and one immediate repeat separately in nanoseconds. It alternates table order after a warm-up and checks both results against the one-shot estimate outside the timed region.
