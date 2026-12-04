# Build and run BFFT_FMCW_GPU (x64 Release by default), then make MATLAB plot.
param(
    [ValidateSet("Debug", "Release")]
    [string]$Config = "Release",
    [switch]$SkipPlot
)

$ErrorActionPreference = "Stop"
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" `
    -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$msbuild = Join-Path $vsPath "MSBuild\Current\Bin\MSBuild.exe"

& $msbuild "$PSScriptRoot\BFFT_FMCW_GPU.sln" /p:Configuration=$Config /p:Platform=x64 /m
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$exe = Join-Path $PSScriptRoot "x64\$Config\BFFT_FMCW_GPU.exe"

# MATLAB Engine DLLs (same PATH pattern as BFFT_Leason2_GPU)
$matlabRoot = $env:MATLABROOT
if (-not $matlabRoot) {
    if (Test-Path "C:\Program Files\MATLAB\R2026b\extern\bin\win64\libMatlabEngine.dll") {
        $matlabRoot = "C:\Program Files\MATLAB\R2026b"
    }
    elseif (Test-Path "C:\Program Files\MATLAB\R2026a\extern\bin\win64\libMatlabEngine.dll") {
        $matlabRoot = "C:\Program Files\MATLAB\R2026a"
    }
    elseif (Test-Path "C:\Program Files\MATLAB\R2025b\extern\bin\win64\libMatlabEngine.dll") {
        $matlabRoot = "C:\Program Files\MATLAB\R2025b"
    }
}
if ($matlabRoot) {
    $env:PATH = "$matlabRoot\extern\bin\win64;$matlabRoot\bin\win64;$env:PATH"
}

Push-Location $PSScriptRoot
try {
    # Auto-ENTER so non-interactive runs exit after the Engine plot + PNG export.
    "" | & $exe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $media = "C:\Users\Chen W\AppData\Local\Cursor\AgentStores\cursor_agent_stores\bc-c06059a0-c1ed-40e3-9c93-11fb25592759\files\media\bfft-vs-fft-comparison.png"
    $png = Join-Path $PSScriptRoot "bfft-vs-fft-comparison.png"
    if (Test-Path $png) {
        New-Item -ItemType Directory -Path (Split-Path $media -Parent) -Force | Out-Null
        Copy-Item $png $media -Force
        Write-Host "Copied Engine PNG to media: $media"
    }

    if (-not $SkipPlot -and -not (Test-Path $png)) {
        # Fallback offline batch plot if Engine did not export PNG
        & "$PSScriptRoot\make_plot.ps1"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
finally {
    Pop-Location
}
