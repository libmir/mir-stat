/++
Numerical reference tests for ordinary least squares.
License: $(HTTP www.apache.org/licenses/LICENSE-2.0, Apache-2.0)
Copyright: 2026 Mir Stat Authors.
+/
module mir.stat.regression.internal.ols_reference;

version(mir_stat_test) version = mir_stat_test_regression;
version(mir_stat_test_blas) version = mir_stat_test_regression;

// Certified coefficients and observations from the NIST StRD linear least
// squares collection, https://www.itl.nist.gov/div898/strd/lls/lls.shtml
// Construct all polynomial columns in the original units by repeated multiplication.
version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, sqrt;

    // Certified residual degrees of freedom, regression and residual
    // sums of squares, residual standard deviation and R-squared.
    struct Reference
    {
        size_t df;
        double explained, residual, error, r2;
    }

    // Use relative error per coefficient. The raw powers in Filip and the
    // cancellation in noisy Wampler data lose digits even with pivoted QR.
    void check(Intercept intercept = Intercept.include)(string name, const double[] predictors,
        const double[] y, const double[] certified, double tolerance, Reference reference,
        const double[] errors, double statistic)
    {
        const p = certified.length - (intercept == Intercept.include);
        const n = y.length;
        auto design = new double[p * n];
        if (predictors.length == design.length)
            design[] = predictors[];
        else
        {
            assert(predictors.length == n);
            design[0 .. n] = predictors[];
            foreach (j; 1 .. p)
            foreach (i; 0 .. n)
                design[j * n + i] = design[(j - 1) * n + i] * predictors[i];
        }
        auto result = tryOlsCoefficients!intercept(design.sliced(p, n), y);
        assert(result.status == RegressionStatus.success, name);
        assert(result.value.length == certified.length, name);
        auto fit = ols!intercept(design.sliced(p, n), y);
        assert(fit.coefficients == result.value, name);
        assert(fit.residualDegreesOfFreedom == reference.df, name);
        // Raw powers in Filip make the high-degree design ill-conditioned.
        const tol = name == "Filip" ? 5e-7 : 5e-11;
        assert(fabs(fit.explainedSumOfSquares / reference.explained - 1) < tol, name);
        assert(fabs(fit.rSquared / reference.r2 - 1) < tol, name);
        if (reference.residual)
        {
            assert(fabs(fit.residualSumOfSquares / reference.residual - 1) < tol, name);
            assert(fabs(fit.residualStandardError / reference.error - 1) < tol, name);
        }
        else
        {
            // Wampler1 and Wampler2 are exact fits in exact arithmetic.
            assert(sqrt(fit.residualSumOfSquares / reference.explained) < 64 * double.epsilon, name);
        }
        auto se = fit.standardErrors;
        auto covariance = fit.covarianceMatrix;
        auto test = fit.fTest;
        assert(test.numeratorDegreesOfFreedom == p && test.denominatorDegreesOfFreedom == reference.df, name);
        assert(test.pValue >= 0 && test.pValue <= 1, name);
        assert(errors.length == se.length, name);
        if (reference.residual)
            assert(fabs(test.statistic / statistic - 1) < 2 * tol, name);
        else
            assert(test.statistic > 1e26 && test.pValue < 1e-150, name);
        foreach (i, error; errors)
        {
            if (error)
                assert(fabs(se[i] / error - 1) < tol, name);
            else
                assert(se[i] < 64 * double.epsilon * sqrt(reference.explained), name);
            assert(fabs(covariance[i, i] - se[i] * se[i]) <= 4 * double.epsilon * covariance[i, i], name);
        }
        const norm = sqrt(reference.explained + reference.residual);
        foreach (i, value; y)
            assert(fabs(fit.fittedValues[i] + fit.residuals[i] - value) <=
                64 * double.epsilon * (norm + fabs(value)), name);
        foreach (i, b; certified)
        {
            const relative = fabs((result.value[i] - b) / b);
            assert(relative <= tolerance, name);
        }
    }

    check("Norris", [
            0.2, 337.4, 118.2, 884.6, 10.1, 226.5,
            666.3, 996.3, 448.6, 777, 558.2, 0.4,
            0.6, 775.5, 666.9, 338, 447.5, 11.6,
            556, 228.1, 995.8, 887.6, 120.2, 0.3,
            0.3, 556.8, 339.1, 887.2, 999, 779,
            11.1, 118.3, 229.2, 669.1, 448.9, 0.5],
        [
            0.1, 338.8, 118.1, 888, 9.2, 228.1, 668.5,
            998.5, 449.1, 778.9, 559.2, 0.3, 0.1, 778.1,
            668.8, 339.3, 448.9, 10.8, 557.7, 228.3, 998,
            888.8, 119.6, 0.3, 0.6, 557.6, 339.3, 888,
            998.5, 778.9, 10.2, 117.6, 228.9, 668.4, 449.2,
            0.2],
        [-0.262323073774029, 1.00211681802045], 5e-12,
        Reference(34, 4255954.13232369, 26.6173985294224,
            0.884796396144373, 0.999993745883712),
        [0.232818234301152, 0.429796848199937E-03], 5436385.54079785);

    check("Pontius", [
            150000, 300000, 450000, 600000, 750000, 900000,
            1050000, 1200000, 1350000, 1500000, 1650000, 1800000,
            1950000, 2100000, 2250000, 2400000, 2550000, 2700000,
            2850000, 3000000, 150000, 300000, 450000, 600000,
            750000, 900000, 1050000, 1200000, 1350000, 1500000,
            1650000, 1800000, 1950000, 2100000, 2250000, 2400000,
            2550000, 2700000, 2850000, 3000000],
        [
            0.11019, 0.21956, 0.32949, 0.43899, 0.54803, 0.65694, 0.76562,
            0.87487, 0.98292, 1.09146, 1.20001, 1.30822, 1.41599, 1.52399,
            1.63194, 1.73947, 1.84646, 1.95392, 2.06128, 2.16844, 0.11052,
            0.22018, 0.32939, 0.43886, 0.54798, 0.65739, 0.76596, 0.87474,
            0.983, 1.0915, 1.20004, 1.30818, 1.41613, 1.52408, 1.63159,
            1.73965, 1.84696, 1.95445, 2.06177, 2.16829],
        [0.000673565789473684, 7.32059160401003e-7, -3.16081871345029e-15], 2e-11,
        Reference(37, 15.6040343244198, 0.155761768796992E-05,
            0.205177424076185E-03, 0.999999900178537),
        [0.107938612033077E-03, 0.157817399981659E-09, 0.486652849992036E-16], 185330865.995752);

    check!(Intercept.exclude)("NoInt1", [
            60, 61, 62, 63, 64, 65,
            66, 67, 68, 69, 70],
        [
            130, 131, 132, 133, 134, 135, 136,
            137, 138, 139, 140],
        [2.07438016528926], 1e-14,
        Reference(10, 200457.727272727, 127.272727272727,
            3.56753034006338, 0.999365492298663),
        [0.165289256198347E-01], 15750.2500000000);

    check!(Intercept.exclude)("NoInt2", [4, 5, 6],
        [3, 4, 4],
        [0.727272727272727], 1e-14,
        Reference(2, 40.7272727272727, 0.272727272727273,
            0.369274472937998, 0.993348115299335),
        [0.420827318078432E-01], 298.6666666666667);

    check("Longley", [
            83, 88.5, 88.2, 89.5, 96.2, 98.1, 99, 100,
            101.2, 104.6, 108.4, 110.8, 112.6, 114.2, 115.7, 116.9,
            234289, 259426, 258054, 284599, 328975, 346999, 365385, 363112,
            397469, 419180, 442769, 444546, 482704, 502601, 518173, 554894,
            2356, 2325, 3682, 3351, 2099, 1932, 1870, 3578,
            2904, 2822, 2936, 4681, 3813, 3931, 4806, 4007,
            1590, 1456, 1616, 1650, 3099, 3594, 3547, 3350,
            3048, 2857, 2798, 2637, 2552, 2514, 2572, 2827,
            107608, 108632, 109773, 110929, 112075, 113270, 115094, 116219,
            117388, 118734, 120445, 121950, 123366, 125368, 127852, 130081,
            1947, 1948, 1949, 1950, 1951, 1952, 1953, 1954,
            1955, 1956, 1957, 1958, 1959, 1960, 1961, 1962],
        [
            60323, 61122, 60171, 61187, 63221, 63639, 64989, 63761,
            66019, 67857, 68169, 66513, 68655, 69564, 69331, 70551],
        [
            -3482258.63459582, 15.0618722713733, -0.035819179292591, -2.02022980381683,
            -1.03322686717359, -0.0511041056535807, 1829.15146461355], 1e-12,
        Reference(9, 184172401.944494, 836424.055505915,
            304.854073561965, 0.995479004577296),
        [890420.383607373, 84.9149257747669, 0.334910077722432E-01,
         0.488399681651699, 0.214274163161675, 0.226073200069370,
         455.478499142212], 330.285339234588);

    check("Filip", [
            -6.860120914, -4.324130045, -4.358625055, -4.358426747, -6.955852379, -6.661145254,
            -6.355462942, -6.118102026, -7.115148017, -6.815308569, -6.519993057, -6.204119983,
            -5.853871964, -6.109523091, -5.79832982, -5.482672118, -5.171791386, -4.851705903,
            -4.517126416, -4.143573228, -3.709075441, -3.499489089, -6.300769497, -5.953504836,
            -5.642065153, -5.031376979, -4.680685696, -4.329846955, -3.928486195, -8.56735134,
            -8.363211311, -8.107682739, -7.823908741, -7.522878745, -7.218819279, -6.920818754,
            -6.628932138, -6.323946875, -5.991399828, -8.781464495, -8.663140179, -8.473531488,
            -8.247337057, -7.971428747, -7.676129393, -7.352812702, -7.072065318, -6.774174009,
            -6.478861916, -6.159517513, -6.835647144, -6.53165267, -6.224098421, -5.910094889,
            -5.598599459, -5.290645224, -4.974284616, -4.64454848, -4.290560426, -3.885055584,
            -3.408378962, -3.13200249, -8.726767166, -8.66695597, -8.511026475, -8.165388579,
            -7.886056648, -7.588043762, -7.283412422, -6.995678626, -6.691862621, -6.392544977,
            -6.067374056, -6.684029655, -6.378719832, -6.065855188, -5.752272167, -5.132414673,
            -4.811352704, -4.098269308, -3.66174277, -3.2644011],
        [
            0.8116, 0.9072, 0.9052, 0.9039, 0.8053, 0.8377, 0.8667,
            0.8809, 0.7975, 0.8162, 0.8515, 0.8766, 0.8885, 0.8859,
            0.8959, 0.8913, 0.8959, 0.8971, 0.9021, 0.909, 0.9139,
            0.9199, 0.8692, 0.8872, 0.89, 0.891, 0.8977, 0.9035,
            0.9078, 0.7675, 0.7705, 0.7713, 0.7736, 0.7775, 0.7841,
            0.7971, 0.8329, 0.8641, 0.8804, 0.7668, 0.7633, 0.7678,
            0.7697, 0.77, 0.7749, 0.7796, 0.7897, 0.8131, 0.8498,
            0.8741, 0.8061, 0.846, 0.8751, 0.8856, 0.8919, 0.8934,
            0.894, 0.8957, 0.9047, 0.9129, 0.9209, 0.9219, 0.7739,
            0.7681, 0.7665, 0.7703, 0.7702, 0.7761, 0.7809, 0.7961,
            0.8253, 0.8602, 0.8809, 0.8301, 0.8664, 0.8834, 0.8898,
            0.8964, 0.8963, 0.9074, 0.9119, 0.9228],
        [
            -1467.4896142298, -2772.17959193342, -2316.37108160893, -1127.97394098372,
            -354.478233703349, -75.1242017393757, -10.8753180355343, -1.06221498588947,
            -0.0670191154593408, -0.00246781078275479, -0.0000402962525080404], 1e-7,
        Reference(71, 0.242391619837339, 0.795851382172941E-03,
            0.334801051324544E-02, 0.996727416185620),
        [298.084530995537, 559.779865474950, 466.477572127796,
         227.204274477751, 71.6478660875927, 15.2897178747400,
         2.23691159816033, 0.221624321934227, 0.142363763154724E-01,
         0.535617408889821E-03, 0.896632837373868E-05], 2162.43954511489);

    static immutable double[21] grid = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            11, 12, 13, 14, 15, 16, 17, 18, 19, 20];

    check("Wampler1", grid,
        [
            1, 6, 63, 364, 1365, 3906, 9331,
            19608, 37449, 66430, 111111, 177156, 271453, 402234,
            579195, 813616, 1118481, 1508598, 2000719, 2613660, 3368421],
        [
            1, 1, 1, 1,
            1, 1], 2e-9,
        Reference(15, 18814317208116.7, 0.000000000000000,
            0.000000000000000, 1.00000000000000),
        [0, 0, 0,
         0, 0, 0], double.infinity);

    check("Wampler2", grid,
        [
            1, 1.11111, 1.24992, 1.42753, 1.65984, 1.96875, 2.38336,
            2.94117, 3.68928, 4.68559, 6, 7.71561, 9.92992, 12.75603,
            16.32384, 20.78125, 26.29536, 33.05367, 41.26528, 51.16209, 63],
        [
            1, 0.1, 0.01, 0.001,
            0.0001, 0.00001], 5e-12,
        Reference(15, 6602.91858365167, 0.000000000000000,
            0.000000000000000, 1.00000000000000),
        [0, 0, 0,
         0, 0, 0], double.infinity);

    check("Wampler3", grid,
        [
            760, -2042, 2111, -1684, 3888, 1858, 11379,
            17560, 39287, 64382, 113159, 175108, 273291, 400186,
            581243, 811568, 1121004, 1506550, 2002767, 2611612, 3369180],
        [
            1, 1, 1, 1,
            1, 1], 2e-9,
        Reference(15, 18814317208116.7, 83554268.0000000,
            2360.14502379268, 0.999995559025820),
        [2152.32624678170, 2363.55173469681, 779.343524331583,
         101.475507550350, 5.64566512170752, 0.112324854679312], 675524.458240122);

    check("Wampler4", grid,
        [
            75901, -204794, 204863, -204436, 253665, -200894, 214131,
            -185192, 221249, -138370, 315911, -27644, 455253, 197434,
            783995, 608816, 1370781, 1303798, 2205519, 2408860, 3444321],
        [
            1, 1, 1, 1,
            1, 1], 2e-8,
        Reference(15, 18814317208116.7, 835542680000.000,
            236014.502379268, 0.957478440825662),
        [215232.624678170, 236355.173469681, 77934.3524331583,
         10147.5507550350, 564.566512170752, 11.2324854679312], 67.5524458240122);

    check("Wampler5", grid,
        [
            7590001, -20479994, 20480063, -20479636, 25231365, -20476094, 20489331,
            -20460392, 18417449, -20413570, 20591111, -20302844, 18651453, -20077766,
            21059195, -19666384, 26348481, -18971402, 22480719, -17866340, 10958421],
        [
            1, 1, 1, 1,
            1, 1], 2e-6,
        Reference(15, 18814317208116.7, 0.835542680000000E+16,
            23601450.2379268, 0.224668921574940E-02),
        [21523262.4678170, 23635517.3469681, 7793435.24331583,
         1014755.07550350, 56456.6512170752, 1123.24854679312], 6.7552445824012241E-03);
}

version(mir_stat_test_regression)
@safe pure unittest
{
    import mir.stat.regression;
    import mir.ndslice.slice: sliced;
    import std.math: fabs, sqrt;

    // Two orthogonal unit regressors, two residual degrees of freedom
    // and unit residual variance. The t(2) and F(2,2) tails and the
    // central t(2) quantile have elementary closed forms.
    double[8] x = [1, 0, 0, 0, 0, 1, 0, 0];
    double[4] y = [1, -2, 1, -1];
    auto fit = ols!"~ . - 1"(x[].sliced(2, 4), y[]);
    auto p = fit.pValues;
    assert(fabs(p[0] - (1 - 1/sqrt(3.0))) < 1e-14);
    assert(fabs(p[1] - (1 - 2/sqrt(6.0))) < 1e-14);
    assert(fabs(fit.fTest.pValue - 2.0/7) < 1e-14);
    foreach (level; [0.1, 0.95, 0.999999])
    {
        const q = level * sqrt(2 / ((1 - level) * (1 + level)));
        auto ci = fit.confidenceIntervals(level);
        assert(fabs((ci[1, 0] - 1) / q - 1) < 1e-13);
        assert(fabs((ci[0, 1] + 2) / q + 1) < 1e-13);
    }
}
