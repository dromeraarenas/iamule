# Removes IAMule for the current user: the program, its PATH entry, the Start menu
# shortcuts and the "Installed apps" entry. The models and the configuration (identity,
# models-dir.txt) stay unless -PurgeModels is given, which deletes only the files IAMule
# downloaded into the models folder.
param(
    [switch]$PurgeModels,
    [string]$EnvKey = 'HKCU:\Environment',
    [string]$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\IAMule',
    [string]$StartMenuDir = [Environment]::GetFolderPath('Programs'),
    [string]$ConfigDir = (Join-Path $env:APPDATA 'iamule')
)
$ErrorActionPreference = 'Stop'
$installDir = $PSScriptRoot

# This script deletes its own folder: only run it from the folder the installer recorded
# (a copy of it in Downloads or in the unzipped release must never delete that folder).
$recorded = ''
if (Test-Path -LiteralPath $UninstallKey) {
    $recorded = [string](Get-ItemProperty -LiteralPath $UninstallKey).InstallLocation
}
if (-not $recorded -or $recorded.TrimEnd('\') -ine $installDir.TrimEnd('\')) {
    Write-Host "This uninstaller is not in the IAMule install folder ($installDir), so it will not delete anything."
    Write-Host 'Use Installed apps > IAMule, or run uninstall.ps1 from the install folder.'
    exit 1
}
# Never stay inside the folder that is about to be deleted.
Set-Location $env:TEMP

# A running IAMule keeps its .exe and its loaded DLLs open: it has to be stopped before
# deleting anything.
function Test-Locked([string]$dir) {
    $files = Get-ChildItem -LiteralPath $dir -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like 'iamule*.exe' -or $_.Extension -eq '.dll' }
    foreach ($file in @($files)) {
        try {
            $stream = [IO.File]::Open($file.FullName, 'Open', 'ReadWrite', 'None')
            $stream.Close()
        } catch {
            return $true
        }
    }
    return $false
}

# The app closes itself, and stops its node by PID, when asked with --quit. Nothing is
# stopped by name; if it does not answer in 10 s only the process asked is stopped.
# It answers before its children are gone, so wait (up to 10 s) for the files to free.
$app = Join-Path $installDir 'iamule-app.exe'
if (Test-Path -LiteralPath $app) {
    $quit = Start-Process -FilePath $app -ArgumentList '--quit' -WindowStyle Hidden -PassThru
    if (-not $quit.WaitForExit(10000)) { Stop-Process -Id $quit.Id -ErrorAction SilentlyContinue }
    $end = (Get-Date).AddSeconds(10)
    while ((Test-Locked $installDir) -and (Get-Date) -lt $end) { Start-Sleep -Milliseconds 300 }
}
if (Test-Locked $installDir) {
    Write-Host "IAMule is running from $installDir. Stop it (Exit in the tray menu, or Ctrl+C in its window) and run the uninstaller again."
    exit 1
}

$exe = Join-Path $installDir 'iamule.exe'
if ($PurgeModels) {
    if (Test-Path -LiteralPath $exe) {
        & $exe models --purge -y
        if ($LASTEXITCODE -ne 0) { throw "could not delete the models (iamule models --purge failed)" }
    } else {
        Write-Host 'iamule.exe is missing: the models cannot be purged.'
    }
}

# The program first. Remove-Item empties the folder before it fails on the folder itself
# (a terminal whose working directory is inside it): if iamule.exe is gone, finish the
# cleanup and report the empty folder; if it is still there, nothing else has changed.
$leftover = $false
try {
    Remove-Item -LiteralPath $installDir -Recurse -Force
} catch {
    if (Test-Path -LiteralPath $exe) {
        Write-Host "Could not delete $installDir ($($_.Exception.Message)). Close what is using it and run the uninstaller again."
        exit 1
    }
    $leftover = $true
}

# Our PATH entry only: same care as the installer (unexpanded, type kept).
if (Test-Path -LiteralPath $EnvKey) {
    $current = (Get-Item -LiteralPath $EnvKey).GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $wanted = $installDir.TrimEnd('\')
    $entries = @($current -split ';' | Where-Object { $_ -ne '' })
    $kept = @($entries | Where-Object { $_.TrimEnd('\') -ine $wanted })
    if ($kept.Count -ne $entries.Count) {
        $kind = (Get-Item -LiteralPath $EnvKey).GetValueKind('Path').ToString()
        Set-ItemProperty -LiteralPath $EnvKey -Name 'Path' -Value ($kept -join ';') -Type $kind
    }
}

foreach ($name in 'IAMule.lnk', 'IAMule (panel web).lnk') {
    Remove-Item -LiteralPath (Join-Path $StartMenuDir $name) -Force -ErrorAction SilentlyContinue
}
Remove-Item -LiteralPath $UninstallKey -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "IAMule removed from $installDir."
if ($leftover) {
    Write-Host "The empty folder $installDir is still in use by another program: delete it once that is closed."
}
Write-Host "Kept: your configuration in $ConfigDir"
if (-not $PurgeModels) {
    Write-Host 'Kept: the downloaded models (run uninstall.ps1 -PurgeModels to delete them).'
}
