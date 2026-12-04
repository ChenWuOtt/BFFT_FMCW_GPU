# Run MATLAB section-6 comparison plot and copy PNG to project + store media.
param(
    [string]$CsvPath = "$PSScriptRoot\bfft_compare_data.csv",
    [string]$OutPng  = "$PSScriptRoot\bfft-vs-fft-comparison.png",
    [string]$MediaPng = "C:\Users\Chen W\AppData\Local\Cursor\AgentStores\cursor_agent_stores\bc-c06059a0-c1ed-40e3-9c93-11fb25592759\files\media\bfft-vs-fft-comparison.png"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $CsvPath)) {
    throw "Missing CSV: $CsvPath — run BFFT_FMCW_GPU.exe first."
}

$matlab = "C:\Program Files\MATLAB\R2026b\bin\matlab.exe"
if (-not (Test-Path $matlab)) {
    throw "MATLAB not found at $matlab"
}

$csvEsc = $CsvPath.Replace('\', '/')
$pngEsc = $OutPng.Replace('\', '/')
$cmd = "cd('$($PSScriptRoot.Replace('\','/'))'); plot_bfft_compare('$csvEsc','$pngEsc');"

Write-Host "Generating plot with MATLAB..."
& $matlab -batch $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path $OutPng)) {
    throw "Plot PNG was not created: $OutPng"
}

$mediaDir = Split-Path $MediaPng -Parent
New-Item -ItemType Directory -Path $mediaDir -Force | Out-Null
Copy-Item -Path $OutPng -Destination $MediaPng -Force
Write-Host "Project PNG: $OutPng"
Write-Host "Media PNG:   $MediaPng"
