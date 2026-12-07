param([switch]$StableBuildPath)

# Match the Linux coverage groups while retaining package-mode template coverage.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$project = (Get-Location).Path
$temporaryRoot = if ($StableBuildPath) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
$temporaryRoot = [IO.Path]::GetFullPath($temporaryRoot)
$buildName = if ($StableBuildPath) { 'mir-stat-coverage' } else { 'mir-stat-coverage-' + [Guid]::NewGuid().ToString('N') }
$build = Join-Path $temporaryRoot $buildName
New-Item -ItemType Directory -Path $build | Out-Null

$sharedReport = 'source-mir-stat-distribution-internal-beta_large_shape.lst'
try {
    foreach ($group in @('descriptive', 'remaining')) {
        $directory = Join-Path $build $group
        New-Item -ItemType Directory -Path $directory | Out-Null
        # Copies avoid Windows symlink privileges and preserve relative source paths.
        foreach ($name in @('source', 'tests', 'benchmarks')) {
            Copy-Item -LiteralPath (Join-Path $project $name) -Destination $directory -Recurse
        }
        Copy-Item -LiteralPath (Join-Path $project 'dub.sdl') -Destination $directory
        $selections = Join-Path $project 'dub.selections.json'
        if (Test-Path -LiteralPath $selections) {
            Copy-Item -LiteralPath $selections -Destination $directory
        }

        # Set sourcePaths at package scope; configuration paths add to source/.
        $groupRecipe = if ($group -eq 'descriptive') {
            @'

sourcePaths "source/mir/stat/descriptive"
// robustScale exercises compiled quantile helpers in the descriptive group.
sourceFiles "source/mir/stat/transform.d" "source/mir/stat/internal/borrow.d" "source/mir/stat/distribution/internal/beta_large_shape.d"
importPaths "source"
'@
        } else {
            # Seed the shared kernel report so druntime adds hits from both groups.
            Move-Item -LiteralPath (Join-Path $project $sharedReport) -Destination $directory
            @'

excludedSourceFiles "source/mir/stat/descriptive/*" "source/mir/stat/transform.d" "source/mir/stat/internal/borrow.d"
'@
        }
        Add-Content -LiteralPath (Join-Path $directory 'dub.sdl') -Value $groupRecipe

        Set-Location -LiteralPath $directory
        Write-Host "Running Windows LDC general coverage ($group)"
        & (Join-Path $project '.github/scripts/windows-resources.ps1') Run dub test --build=unittest-cov '--' '--DRT-covopt=merge:1'
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        # Reuse the first group's dependency resolution for later builds.
        $resolved = Join-Path $directory 'dub.selections.json'
        if ((Test-Path -LiteralPath $resolved) -and !(Test-Path -LiteralPath $selections)) {
            Copy-Item -LiteralPath $resolved -Destination $selections
        }
        $reports = @(Get-ChildItem -LiteralPath $directory -Filter 'source-*.lst' -File)
        if ($reports.Count -eq 0) { throw "No coverage reports found for $group" }
        foreach ($report in $reports) {
            if ($report.Length -eq 0) { throw "Empty coverage report: $($report.Name)" }
            if (Test-Path -LiteralPath (Join-Path $project $report.Name)) {
                throw "Duplicate general coverage report: $($report.Name)"
            }
        }
        foreach ($report in $reports) {
            Move-Item -LiteralPath $report.FullName -Destination $project
        }
    }
} finally {
    Set-Location -LiteralPath $project
    # Only remove the scratch directory created by this invocation.
    $resolvedBuild = [IO.Path]::GetFullPath($build)
    $expectedParent = $temporaryRoot.TrimEnd([IO.Path]::DirectorySeparatorChar)
    if ([IO.Path]::GetDirectoryName($resolvedBuild) -ne $expectedParent -or
        [IO.Path]::GetFileName($resolvedBuild) -ne $buildName) {
        throw "Unexpected coverage scratch path: $resolvedBuild"
    }
    Remove-Item -LiteralPath $resolvedBuild -Recurse -Force
}
