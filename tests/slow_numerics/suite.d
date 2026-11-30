/++
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Authors: John Michael Hall
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.tests.slow_numerics;

// Import the modules with slow tests; the compiler follows implementation imports.
import mir.stat.distribution.beta;
import mir.stat.distribution.beta_proportion;
import mir.stat.distribution.binomial;
import mir.stat.distribution.bivariate_normal;
import mir.stat.distribution.chi2;
import mir.stat.distribution.exponential;
import mir.stat.distribution.f;
import mir.stat.distribution.hypergeometric;
import mir.stat.distribution.laplace;
import mir.stat.distribution.logistic;
import mir.stat.distribution.multivariate_normal;
import mir.stat.distribution.negative_binomial;
import mir.stat.distribution.noncentral_chi2;
import mir.stat.distribution.poisson;
import mir.stat.distribution.rayleigh;
import mir.stat.distribution.students_t;
import mir.stat.distribution.uniform;
import mir.stat.distribution.internal.fp_binomial_log;
import mir.stat.distribution.internal.fp_beta;
import mir.stat.distribution.internal.fp_log_factorial;
import mir.stat.distribution.internal.fp_log_gamma;
import mir.stat.distribution.internal.fp_gamma;
import mir.stat.distribution.internal.fp_poisson_log;
