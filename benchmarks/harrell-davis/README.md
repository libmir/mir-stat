# Harrell–Davis quantile benchmarks

Use this benchmark to decide whether corrected midpoint integration is worthwhile for your data. Compare direct and midpoint calls **within the same row**. The trimmed and untrimmed estimators answer different statistical questions.

## Run a comparison

From the repository root, with DUB and LDC installed, run the following commands.

```sh
cd benchmarks/harrell-davis
dub run --quiet --build=release --compiler=ldc2 -- --rows=4093 --probability=0.5 --weights=mixed --rounds=7 --seed=379
```

Each invocation compares `harrellDavis` with `harrellDavisMidpoint` and `trimmedHarrellDavis` with `trimmedHarrellDavisMidpoint`. It runs both comparisons for ordinary, frequency and relative quantiles on presorted and shuffled observations. The example uses all the defaults.

| Option | Workload |
|---|---|
| `--rows` | Number of observation rows, at least two. Frequency counts can represent a larger sample. |
| `--probability` | One probability strictly between zero and one. Try 0.01, 0.1, 0.5 and 0.9. |
| `--weights=equal` | Every row has weight one. Use this to compare equivalent inputs across families. |
| `--weights=mixed` | Weights cycle from 1 through 17. |
| `--weights=concentrated` | The row at zero-based index `rows / 2` has weight `rows`. All other weights are one. |
| `--cut` | Zero selects an evenly spaced ramp from zero to one. A positive value below `rows` selects that many zeros followed by ones. |
| `--rounds` | Positive number of measured rounds after the warm-up. |
| `--seed` | Seed for shuffling observations and their corresponding weights together. |

The frequency and relative calls use the same unsigned integers. Frequency quantiles use the sum of counts as the beta sample size. Relative quantiles use Kish's effective sample size. With concentrated weights the effective size approaches four even as the number of rows grows. Ordinary calls ignore the weights.

## Read the CSV

Each round produces 12 rows. Group by family, trimming and input order for a fixed workload. Divide the median `direct_ns` by the median `midpoint_ns` across rounds to get the midpoint speedup. For example, 1200 ns divided by 800 ns gives a 1.5× speedup. Values below one favor direct evaluation.

- `sorted` calls the public `AssumeSorted` functions. Weighted calls still prepare their workspaces. Within ties, the runner orders weights before timing.
- `shuffled` calls the regular input-preserving functions on a seeded permutation. Timings include copying, sorting as needed and any GC-backed workspace allocation.
- `direct` and `midpoint` are the scalar estimates. `abs_diff` measures their absolute difference. Both calculations use floating-point arithmetic, so this difference alone cannot establish which is more accurate.

The runner checks that each estimate is in range and agrees with its shuffled counterpart before timing. It alternates which algorithm runs first across rounds. Each timing repeats a scalar call in growing blocks until at least two milliseconds have elapsed and reports mean nanoseconds per call. Input generation, warm-up, result checks and CSV output are outside the timed region. The loop accumulates the results to keep the calls observable.

## What to try

- **Compare presorted and end-to-end query costs.** Compare midpoint speedups at 256, 4093 and 65536 observations using the sorted and shuffled rows. The shuffled timing includes any copying, sorting and workspace allocation performed by the regular query.
- **Check the tails.** Run `--rows=1023 --weights=equal --probability=0.125 --cut=104`. The step estimate is the normalized beta mass assigned to the ones. Moving the cut by one row probes the transition between direct and midpoint evaluation for the ordinary untrimmed estimator.
- **Check concentrated weights.** Compare `--weights=mixed` and `--weights=concentrated` at the median. Wide intervals can require subdivision or direct evaluation. A small effective sample size can make the entire relative query use direct evaluation.

Start with direct evaluation when accuracy is the priority. Try midpoint integration when many narrow intervals contribute and check the observed differences at the probabilities you use. Record the compiler version, build flags, dependency versions, machine, revision and command when sharing measurements.
