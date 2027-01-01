project('mir-stat', 'd', version : '0.3.1', license: 'Apache-2.0')

description = 'Dlang Statistical Package'

# The full library suite includes high-precision numerical tests. Allow
# 20 minutes instead of Meson's default 30 seconds in both CI systems.
add_test_setup('numerics', timeout_multiplier: 40, is_default: true)

# Match the default DUB library configuration. Optional BLAS and benchmark
# dependencies are exercised by their separate DUB configurations.
subprojects = ['mir-core', 'mir-algorithm']

has_cpp_headers = false

sources_list = [
    'mir/math/internal/benchmark',
    'mir/stat/internal/linearAlgebra/package',
    'mir/stat/internal/linearAlgebra/gc',
    'mir/stat/internal/linearAlgebra/rc',
    'mir/stat/internal/linearAlgebra/custom',
    'mir/stat/internal/linearAlgebra/types',
    'mir/stat/internal/linearAlgebra/backend',
    'mir/stat/internal/linearAlgebra/allocation',
    'mir/stat/internal/linearAlgebra/norms',
    'mir/stat/internal/linearAlgebra/householder',
    'mir/stat/internal/linearAlgebra/qr',
    'mir/stat/internal/linearAlgebra/products',
    'mir/stat/internal/linearAlgebra/crossproducts',
    'mir/stat/internal/linearAlgebra/views',
    'mir/stat/internal/linearAlgebra/packed',
    'mir/stat/internal/linearAlgebra/quadratic',
    'mir/stat/internal/linearAlgebra/triangular',
    'mir/stat/internal/linearAlgebra/cholesky',
    'mir/math/internal/log1p',
    'mir/math/internal/fp_powi',
    'mir/math/internal/powi',
    'mir/math/internal/log_beta',
    'mir/math/internal/log_binomial',
    'mir/math/internal/log_gamma',
    'mir/math/internal/xlogy',
    'mir/stat/descriptive/internal/weighted_product',
    'mir/stat/descriptive/multivariate',
    'mir/stat/descriptive/weighting',
    'mir/stat/descriptive/univariate/package',
    'mir/stat/descriptive/univariate/internal/partition',
    'mir/stat/descriptive/univariate/internal/types',
    'mir/stat/descriptive/univariate/means',
    'mir/stat/descriptive/univariate/sums',
    'mir/stat/descriptive/univariate/quantiles/package',
    'mir/stat/descriptive/univariate/quantiles/common',
    'mir/stat/descriptive/univariate/quantiles/frequency',
    'mir/stat/descriptive/univariate/quantiles/harrell_davis',
    'mir/stat/descriptive/univariate/quantiles/ordinary',
    'mir/stat/descriptive/univariate/quantiles/paired',
    'mir/stat/descriptive/univariate/quantiles/tables',
    'mir/stat/descriptive/univariate/quantiles/weighted',
    'mir/stat/descriptive/univariate/internal/summation',
    'mir/stat/descriptive/univariate/dispersions',
    'mir/stat/descriptive/univariate/moments',
    'mir/stat/descriptive/univariate/skewness_kurtosis',
    'mir/stat/descriptive/univariate/entropies',
    'mir/stat/descriptive/histogram/breaks',
    'mir/stat/descriptive/histogram/axis',
    'mir/stat/descriptive/histogram/traits',
    'mir/stat/descriptive/histogram/accumulator',
    'mir/stat/descriptive/histogram/relative_frequency',
    'mir/stat/descriptive/histogram/internal/view',
    'mir/stat/descriptive/histogram/internal/density',
    'mir/stat/descriptive/histogram/internal/projection',
    'mir/stat/descriptive/histogram/internal/cell',
    'mir/stat/descriptive/histogram/internal/shared_counts',
    'mir/stat/internal/borrow',
    'mir/stat/internal/uint_sqrt',
    'mir/stat/distribution/internal/fp_probability',
    'mir/stat/distribution/internal/fp_probability_log',
    'mir/stat/distribution/internal/fp_pi',
    'mir/stat/distribution/internal/fp_erf',
    'mir/stat/distribution/internal/fp_normal',
    'mir/stat/distribution/internal/fp_bivariate_normal',
    'mir/stat/distribution/internal/fp_multivariate_normal',
    'mir/stat/distribution/internal/fp_log_normal',
    'mir/stat/distribution/internal/fp_cauchy',
    'mir/stat/distribution/internal/fp_log_factorial',
    'mir/stat/distribution/internal/fp_log_gamma',
    'mir/stat/distribution/internal/fp_log_beta',
    'mir/stat/distribution/internal/fp_gamma',
    'mir/stat/distribution/internal/fp_noncentral_chi2',
    'mir/stat/distribution/internal/beta_large_shape',
    'mir/stat/distribution/internal/fp_beta',
    'mir/stat/distribution/internal/fp_f',
    'mir/stat/distribution/internal/fp_students_t',
    'mir/stat/distribution/internal/fp_beta_proportion',
    'mir/stat/distribution/internal/fp_categorical',
    'mir/stat/distribution/internal/fp_binomial_log',
    'mir/stat/distribution/internal/fp_binomial_tails',
    'mir/stat/distribution/internal/fp_count_deviance',
    'mir/stat/distribution/internal/fp_poisson_log',
    'mir/stat/distribution/internal/fp_geometric_inverse',
    'mir/stat/distribution/internal/fp_hypergeometric_tails',
    'mir/stat/distribution/internal/fp_poisson',
    'mir/stat/distribution/internal/fp_poisson_mode',
    'mir/stat/distribution/internal/fp_poisson_tails',
    'mir/stat/distribution/internal/fp_scaled_probability',
    'mir/stat/distribution/internal/fp_exponential',
    'mir/stat/distribution/internal/fp_location_scale',
    'mir/stat/distribution/internal/fp_laplace',
    'mir/stat/distribution/internal/fp_logistic',
    'mir/stat/distribution/internal/fp_pareto',
    'mir/stat/distribution/internal/fp_rayleigh',
    'mir/stat/distribution/internal/fp_shape_transform',
    'mir/stat/distribution/internal/fp_generalized_pareto',
    'mir/stat/distribution/internal/fp_gev',
    'mir/stat/distribution/internal/fp_weibull',
    'mir/stat/distribution/internal/fp_uniform',
    'mir/stat/distribution/internal/gamma',
    'mir/stat/distribution/internal/neg_log1m',
    'mir/stat/distribution/internal/one_minus_exp',
    'mir/stat/internal/shape_transform',
    'mir/stat/distribution/internal/bivariate_normal_rectangle',
    'mir/stat/distribution/internal/normal_rectangle_order',
    'mir/stat/distribution/internal/normal_finite_box',
    'mir/stat/distribution/internal/normal_rectangle_integral',
    'mir/stat/internal/standardize',
    'mir/stat/internal/summation',
    'mir/stat/descriptive/histogram/package',
    'mir/stat/descriptive/histogram/api/rc',
    'mir/stat/descriptive/histogram/api/gc',
    'mir/stat/descriptive/histogram/api/custom',
    'mir/stat/descriptive/histogram/api/factory',
    'mir/stat/descriptive/histogram/api/package',
    'mir/stat/descriptive/weighted',
    'mir/stat/descriptive/aliases',
    'mir/stat/descriptive/package',
    'mir/stat/constant',
    'mir/stat/covariance_views',
    'mir/stat/internal/mahalanobis',
    'mir/stat/distance',
    'mir/stat/inference',
    'mir/stat/regression/coefficients',
    'mir/stat/regression/diagnostics',
    'mir/stat/regression/errors',
    'mir/stat/regression/fit',
    'mir/stat/regression/inference',
    'mir/stat/regression/linear_combination',
    'mir/stat/regression/internal/diagnostics',
    'mir/stat/regression/internal/fit',
    'mir/stat/regression/internal/hc',
    'mir/stat/regression/internal/inference',
    'mir/stat/regression/internal/influence',
    'mir/stat/regression/internal/linear_combination',
    'mir/stat/regression/internal/dependencies',
    'mir/stat/regression/internal/formula',
    'mir/stat/regression/internal/ols',
    'mir/stat/regression/internal/ols_reference',
    'mir/stat/regression/internal/summary_format',
    'mir/stat/regression/package',
    'mir/stat/regression/summaries',
    'mir/stat/summation',
    'mir/stat/transform',
    'mir/stat/package',
    'mir/stat/distribution/bernoulli',
    'mir/stat/distribution/beta',
    'mir/stat/distribution/beta_proportion',
    'mir/stat/distribution/binomial',
    'mir/stat/distribution/categorical',
    'mir/stat/distribution/cauchy',
    'mir/stat/distribution/chi2',
    'mir/stat/distribution/noncentral_chi2',
    'mir/stat/distribution/cornish_fisher',
    'mir/stat/distribution/exponential',
    'mir/stat/distribution/f',
    'mir/stat/distribution/gamma',
    'mir/stat/distribution/generalized_pareto',
    'mir/stat/distribution/geometric',
    'mir/stat/distribution/gev',
    'mir/stat/distribution/hypergeometric',
    'mir/stat/distribution/laplace',
    'mir/stat/distribution/log_normal',
    'mir/stat/distribution/logistic',
    'mir/stat/distribution/negative_binomial',
    'mir/stat/distribution/bivariate_normal',
    'mir/stat/distribution/multivariate_normal',
    'mir/stat/distribution/normal',
    'mir/stat/distribution/pareto',
    'mir/stat/distribution/poisson',
    'mir/stat/distribution/rayleigh',
    'mir/stat/distribution/students_t',
    'mir/stat/distribution/uniform',
    'mir/stat/distribution/uniform_discrete',
    'mir/stat/distribution/weibull',
    'mir/stat/distribution/cdf',
    'mir/stat/distribution/invcdf',
    'mir/stat/distribution/pdf',
    'mir/stat/distribution/package',
]

sources = []
foreach s : sources_list
    sources += 'source/' + s + '.d'
endforeach

# Meson interprets -lowmem as a linker library (-l...). Use LDC's long
# spelling so its front-end garbage collector is actually enabled.
lowmem = meson.get_compiler('d').get_id() == 'llvm' ? '--lowmem' : '-lowmem'
add_project_arguments([
    '-preview=dip1008',
    lowmem,
], language: 'd')

required_deps = []

foreach p : subprojects 
    required_deps += dependency(p, fallback : [p, 'this_dep'])
endforeach

directories = ['source']

if has_cpp_headers
    directories += 'include'
endif

directories = include_directories(directories)

this_lib = library(meson.project_name(),
    sources,
    include_directories: directories,
    install: true,
    version: meson.project_version(),
    dependencies: required_deps,
)

this_dep = declare_dependency(
    link_with: [this_lib],
    include_directories: directories,
    dependencies: required_deps,
)

test_versions = ['mir_stat_test']

if has_cpp_headers
    install_subdir('include/',
        strip_directory :true,
        install_dir: 'include/',
    )
endif

install_subdir('source/',
    strip_directory : true,
    install_dir: 'include/d/' + meson.project_name(),
)

import('pkgconfig').generate(this_lib,
    description: description,
    subdirs: 'd/' + meson.project_name(),
)

test_subdirs = []
