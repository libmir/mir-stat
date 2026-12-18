[![codecov.io](https://codecov.io/github/libmir/mir-stat/coverage.svg?branch=master)](https://codecov.io/github/libmir/mir-stat?branch=master)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/libmir/mir-stat/d.yml?branch=master)](https://github.com/libmir/mir-stat/actions)

[![Dub downloads](https://img.shields.io/dub/dt/mir-stat.svg)](http://code.dlang.org/packages/mir-stat)
[![Dub downloads](https://img.shields.io/dub/dm/mir-stat.svg)](http://code.dlang.org/packages/mir-stat)
[![License](https://img.shields.io/dub/l/mir-stat.svg)](http://code.dlang.org/packages/mir-stat)
[![Latest version](https://img.shields.io/dub/v/mir-stat.svg)](http://code.dlang.org/packages/mir-stat)

# Mir Stat

### Statistical algorithms for the D programming language (Dlang).

This package includes statistical algorithms, including but not limited to:
- [Descriptive statistics](http://mir-stat.libmir.org/mir_stat_descriptive.html)
- [Probability distributions](http://mir-stat.libmir.org/mir_stat_distribution.html)
- [Statistical inference](http://mir-stat.libmir.org/mir_stat_inference.html)
- [Summation](http://mir-stat.libmir.org/mir_stat_summation.html)
- [Data Transformations](http://mir-stat.libmir.org/mir_stat_transform.html)

#### Full Documentation
[mir-stat.libmir.org](http://mir-stat.libmir.org/)

#### Example
```d
@safe pure nothrow
void main()
{
    import mir.algorithm.iteration: all;
    import mir.math.common: approxEqual, pow;
    import mir.test: shouldApprox;
    
    // mir.stat.descriptive
    import mir.stat.descriptive.univariate: mean, kurtosis;
    auto x = [1.0, 2, 3, 4];
    x.mean.shouldApprox == 2.5;
    x.kurtosis.shouldApprox == -1.2;
    
    // mir.stat.distribution
    import mir.stat.distribution.binomial: binomialPMF;
    4.binomialPMF(6, 2.0 / 3).shouldApprox == (15.0 * pow(2.0 / 3, 4) * pow(1.0 / 3, 2));

    // mir.stat.transform
    import mir.stat.transform: zscore;
    assert(x.zscore.all!approxEqual([-1.161895, -0.387298, 0.387298, 1.161895]));

    // mir.stat.inference
    import mir.stat.inference: dAgostinoPearsonTest;
    auto y = [0.0, 1.0, 1.5, 2.0, 3.5, 4.25,
              2.0, 7.5, 5.0, 1.0, 1.5, 0.0];
    double p;
    y.dAgostinoPearsonTest(p).shouldApprox == 4.151936053369771;
}
```

#### Benchmarks

See [the benchmark subpackage](benchmarks/README.md) for selectable statistical
benchmarks and their command-line runner.

#### Distribution tests

Run the ordinary distribution tests and their shared helpers from the
repository root with DMD or LDC.

```sh
dub test mir-stat:distribution-tests
```

Run `dub test` for the full library suite, including callers outside
distributions. For the slower numerical reference sweeps, run
`dub test mir-stat:slow-numerics --build=unittest-optimized`.

#### Extreme numerical tests

Gamma inverse-CDF tests with very large shapes run by default with a DMD
frontend version of 2.113 or newer, including corresponding LDC and GDC
versions. Phobos fixed the large-shape performance issue in DMD 2.112.1
([issue 10920](https://github.com/dlang/phobos/issues/10920)), but `__VERSION__`
does not distinguish 2.112.0 from 2.112.1. The automatic gate therefore starts
conservatively at 2.113. Phobos versions without the fix can take an
impractically long time on these inputs.

To run them on 2.112.1, or opt in regardless of frontend version, run:

```sh
dub test --build=unittest-extreme-numerics
```

This opt-in build is separate from `unittest-slow-numerics` and is not run
by the routine CI matrix.
