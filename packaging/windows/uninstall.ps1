# Removes IAMule for the current user: the program (only what the installer and IAMule put
# in its folder, which goes if nothing else is in it), its PATH entry, the Start menu
# shortcuts and the "Installed apps" entry. The models and the configuration (identity,
# models-dir.txt) stay unless -PurgeModels is given, which deletes only the files IAMule
# downloaded into the models folder. The firewall rules setup.exe added are removed too
# (an administrator is asked for that alone); -FirewallLog is for the tests.
param(
    [switch]$PurgeModels,
    [string]$EnvKey = 'HKCU:\Environment',
    [string]$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\IAMule',
    [string]$StartMenuDir = [Environment]::GetFolderPath('Programs'),
    [string]$ConfigDir = (Join-Path $env:APPDATA 'iamule'),
    [string]$FirewallLog = ''
)
$ErrorActionPreference = 'Stop'
$installDir = $PSScriptRoot
# What IAMule puts there; iamule.exe first, so that one that cannot go stops all the rest.
$program = @('iamule.exe', 'iamule-app.exe', 'iamule-cuda12.exe', 'iamule-cuda12.exe.part',
    'iamule-cuda12.exe.verified', 'uninstall.ps1', 'firewall.ps1', 'firewall.txt', 'cuda', 'ggml')

# This script deletes files beside it: only run it from the folder the installer recorded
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
    $files = $program | ForEach-Object { Join-Path $dir $_ } | Where-Object { Test-Path -LiteralPath $_ } |
        ForEach-Object { Get-ChildItem -LiteralPath $_ -Recurse -File -ErrorAction SilentlyContinue } |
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

# The firewall rules first, while their script is still here; the marker says there are any.
$firewall = Join-Path $installDir 'firewall.ps1'
if (Test-Path -LiteralPath $firewall) {
    . $firewall
    $marker = Join-Path $installDir $FirewallMarker
    if (Test-Path -LiteralPath $marker) {
        if (Invoke-Firewall (Get-FirewallCommand $installDir -Remove) $FirewallLog) {
            Remove-Item -LiteralPath $marker -Force
        } else {
            Write-Host 'The firewall rules of IAMule could not be removed: delete them in Windows Defender Firewall, inbound rules.'
        }
    }
}

# Then the program. If iamule.exe cannot be deleted, nothing else is.
$failed = @()
foreach ($name in $program | ForEach-Object { $_; "$_.old" }) {
    $path = Join-Path $installDir $name
    if (-not (Test-Path -LiteralPath $path)) { continue }
    try {
        Remove-Item -LiteralPath $path -Recurse -Force
    } catch {
        if ($name -eq 'iamule.exe') {
            Write-Host "Could not delete $path ($($_.Exception.Message)). Close what is using it and run the uninstaller again."
            exit 1
        }
        $failed += $name
    }
}
# The folder only if nothing is left in it. It may be in use (a terminal whose working
# directory it is): the cleanup goes on and says so.
$leftover = ''
if (Get-ChildItem -LiteralPath $installDir -Force | Select-Object -First 1) {
    $leftover = "$installDir holds other files and is kept."
    if ($failed) { $leftover = "Could not delete $($failed -join ', ') in ${installDir}: delete them by hand." }
} else {
    try {
        Remove-Item -LiteralPath $installDir -Force
    } catch {
        $leftover = "The empty folder $installDir is still in use by another program: delete it once that is closed."
    }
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
if ($leftover) { Write-Host $leftover }
Write-Host "Kept: your configuration in $ConfigDir"
if (-not $PurgeModels) {
    Write-Host 'Kept: the downloaded models (run uninstall.ps1 -PurgeModels to delete them).'
}
