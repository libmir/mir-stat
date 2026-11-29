# Frequency-weighted quantile benchmarks

| Workload | Starting point |
|---|---|
| One probability | Call scalar `weightedQuantile`. |
| Several probabilities known together | Pass them to one `weightedQuantile` batch, including when they form an evenly spaced grid. |
| Probabilities arrive separately for the same observations and counts | Compare repeated scalar calls with `weightedQuantileTable`. The table pays once to order rows and accumulate counts. Later queries search the prepared counts. |

Use total time to decide whether reuse repays construction for your expected number of queries. If preparation can happen before queries arrive, use `prepared_sequence_ns` to estimate the cost of querying an already prepared table.

## Run the comparison

From the repository root, with DUB and LDC installed:

```sh
cd benchmarks/weighted-quantiles
dub run --quiet --build=release --compiler=ldc2 -- --rows=65536 --queries=8 --pattern=ascending --rounds=7 --seed=379
```

The runner prints CSV. Compare median `total_ns` across rounds for end-to-end cost. For a table, `build_ns` measures construction and `query_ns` covers all queries after construction. Scalar and batch calls report their full cost under `query_ns`. Each method uses the same inputs and probabilities, runs one warm-up, rotates position across measured rounds, and checks every answer against scalar type 7 frequency quantiles outside the timed region.

For table rows, `prepared_sequence_ns` reports the mean time to answer one full probability sequence on the same table after its first use. The runner repeats the sequence enough times to time at least 4096 scalar queries in one interval and checks all results afterward. This separate warm-table measurement is useful when a single query takes less than a clock tick. Divide by the number of probabilities for the average cost per query. The column is empty for scalar and batch rows.

Try 32, 2048, and 65536 rows and 1, 8, 16, and 64 queries. Choose `repeat` for the median, `cluster` for probabilities near the median, and `random` for probabilities across the distribution. `ascending` queries the evenly spaced interior probabilities in order. `shuffled` queries exactly that grid in a seeded permutation. To compare machines or revisions, record the compiler version, build flags, dependency versions, seed, and workload. The benchmark uses GC-backed APIs, unordered integer observations, and integer frequency counts including zeros.
