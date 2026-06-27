# Pyano / PyAnodons workflow runner
#
# Drives the companion yafc-ce export fork and the LP optimizer. Assumes the two
# repositories are checked out as siblings:
#
#   <parent>\calculator\   <- this repo (where this script lives)
#   <parent>\yafc-ce\      <- the data-export fork
#
# Usage:
#   .\run_tools.ps1                  - export + optimize (default variant)
#   .\run_tools.ps1 -Export          - single YAFC export (PyHardMode + PyBlock)
#   .\run_tools.ps1 -ExportAll       - export all four mod-combination variants
#   .\run_tools.ps1 -Optimize        - LP optimizer only
#   .\run_tools.ps1 -Export -Settings "py-enable-decay=false"
#
# Paths below default to the standard Windows locations and the sibling yafc-ce
# checkout. Override -FactorioData / -FactorioMods / -YafcDir if yours differ.

param(
    [switch]$Export,
    [switch]$ExportAll,
    [switch]$Optimize,
    [switch]$NoSpoilage,
    [string]$Settings = "",

    # --- Machine-specific paths (edit or pass on the command line) ---
    # Your Factorio install's data directory. The Steam default is shown; adjust
    # for your install (e.g. D:\SteamLibrary\steamapps\common\Factorio\data).
    [string]$FactorioData = "C:\Program Files (x86)\Steam\steamapps\common\Factorio\data",
    # The mods folder. %APPDATA%\Factorio\mods is the standard Windows location.
    [string]$FactorioMods = (Join-Path $env:APPDATA "Factorio\mods"),
    # The sibling yafc-ce export-fork checkout. Defaults to ..\yafc-ce.
    [string]$YafcDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "yafc-ce")
)

$OptimizerDir = $PSScriptRoot
$YafcProject  = Join-Path $YafcDir "CommandLineToolExample"

$RunBoth = (-not $Export) -and (-not $ExportAll) -and (-not $Optimize)

function Test-ModInstalled {
    param([string]$ModName)
    $zip = Get-ChildItem $FactorioMods -Filter "${ModName}_*.zip" -ErrorAction SilentlyContinue
    if ($zip) { return $true }
    return (Test-Path (Join-Path $FactorioMods $ModName))
}

function Invoke-YafcExport {
    param(
        [string]$OutputFile,
        [string[]]$DisableMods = @()
    )
    $outPath = Join-Path $YafcDir $OutputFile
    $dotnetArgs = @("run", "--project", $YafcProject, "-c", "Release", "--", $FactorioData, $FactorioMods, $outPath)
    foreach ($mod in $DisableMods) {
        $dotnetArgs += "--disable-mod"
        $dotnetArgs += $mod
    }
    if ($Settings) {
        foreach ($kv in $Settings -split ",") {
            $dotnetArgs += "--setting"
            $dotnetArgs += $kv.Trim()
        }
    }
    if ($NoSpoilage) {
        $dotnetArgs += "--no-spoilage"
    }
    dotnet @dotnetArgs
    if (-not $?) { Write-Host "Export failed for $OutputFile." -ForegroundColor Red; exit 1 }
    Write-Host "Written: $outPath" -ForegroundColor Green
}

if ($Export -or $RunBoth) {
    Write-Host "=== YAFC data export ===" -ForegroundColor Cyan
    Invoke-YafcExport "factorio_data_hardmode_pyblock.json"
}

if ($ExportAll) {
    Write-Host "=== YAFC data export (all variants) ===" -ForegroundColor Cyan

    $hasPyBlock  = Test-ModInstalled "PyBlock"
    $hasHardMode = Test-ModInstalled "pyhardmode"

    Write-Host "--- PyHardMode + PyBlock ---" -ForegroundColor DarkCyan
    Invoke-YafcExport "factorio_data_hardmode_pyblock.json"

    if ($hasHardMode -and $hasPyBlock) {
        Write-Host "--- PyHardMode only (PyBlock disabled) ---" -ForegroundColor DarkCyan
        Invoke-YafcExport "factorio_data_hardmode.json" @("PyBlock")

        Write-Host "--- PyBlock only (PyHardMode disabled) ---" -ForegroundColor DarkCyan
        Invoke-YafcExport "factorio_data_pyblock.json" @("pyhardmode")

        Write-Host "--- Base Pyanodon's (both disabled) ---" -ForegroundColor DarkCyan
        Invoke-YafcExport "factorio_data.json" @("PyBlock", "pyhardmode")
    }
    elseif ($hasHardMode) {
        Write-Host "[skip] PyBlock not installed - skipping pyblock and base variants" -ForegroundColor Yellow
    }
    elseif ($hasPyBlock) {
        Write-Host "[skip] pyhardmode not installed - skipping hardmode and base variants" -ForegroundColor Yellow
    }
    else {
        Write-Host "[skip] Neither PyBlock nor pyhardmode installed - only hardmode_pyblock variant exported" -ForegroundColor Yellow
    }

    Write-Host "Export complete." -ForegroundColor Green
}

if ($Optimize -or $RunBoth) {
    Write-Host "=== LP optimizer ===" -ForegroundColor Cyan
    Push-Location $OptimizerDir
    python pyano_optimizer.py
    $ok = $?
    Pop-Location
    if (-not $ok) { Write-Host "Optimizer failed." -ForegroundColor Red; exit 1 }
}
