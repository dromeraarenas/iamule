# Installs IAMule for the current user (no administrator needed): the program with its GPU
# libraries (the `cuda` and `ggml` folders of the archive, so nothing is downloaded later),
# the `iamule` command on the user's PATH, a Start menu shortcut to the app (or to the web
# panel, if the app is not in the archive) and an entry in "Installed apps". Models
# are never moved or copied.
#
# The root parameters only change where it writes; the tests use them so the real PATH,
# Start menu and registry stay untouched. -NoLaunch keeps it from opening the app at the end.
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Programs\IAMule'),
    [string]$ModelsDir = '',
    [string]$EnvKey = 'HKCU:\Environment',
    [string]$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\IAMule',
    [string]$StartMenuDir = [Environment]::GetFolderPath('Programs'),
    [string]$ConfigDir = (Join-Path $env:APPDATA 'iamule'),
    [switch]$NoLaunch
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$source = Join-Path $here 'iamule.exe'

# 1. The binary next to this script must exist and run on this PC.
if (-not (Test-Path -LiteralPath $source)) {
    throw "iamule.exe next to this installer does not run on this PC (it is missing)"
}
$version = ''
try { $version = (& $source --version) -join ' ' } catch { }
if ($LASTEXITCODE -ne 0 -or -not $version) {
    throw "iamule.exe next to this installer does not run on this PC"
}
$version = ($version -replace '^\s*iamule\s*', '').Trim()

# 2. A running IAMule keeps its .exe and its loaded DLLs open: stop before touching anything.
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
# The app closes itself (and stops its node by PID) when asked with --quit; nothing is
# ever stopped by name. If it does not answer in 10 s, only the process asked is stopped.
$installedApp = Join-Path $InstallDir 'iamule-app.exe'
if (Test-Path -LiteralPath $installedApp) {
    $quit = Start-Process -FilePath $installedApp -ArgumentList '--quit' -WindowStyle Hidden -PassThru
    if (-not $quit.WaitForExit(10000)) { Stop-Process -Id $quit.Id -ErrorAction SilentlyContinue }
    $end = (Get-Date).AddSeconds(10)
    while ((Test-Locked $InstallDir) -and (Get-Date) -lt $end) { Start-Sleep -Milliseconds 300 }
}
if ((Test-Path -LiteralPath $InstallDir) -and (Test-Locked $InstallDir)) {
    throw "IAMule is running from $InstallDir. Stop it (Exit in the tray menu, or Ctrl+C in its window) and run the installer again."
}

# 3. Copy the program.
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($name in 'iamule.exe', 'iamule-app.exe', 'iamule-cuda12.exe', 'uninstall.ps1') {
    $from = Join-Path $here $name
    if (Test-Path -LiteralPath $from) {
        Copy-Item -LiteralPath $from -Destination (Join-Path $InstallDir $name) -Force
    }
}

# The GPU libraries: the installed folders are replaced, so no library of an older version stays.
foreach ($name in 'cuda', 'ggml') {
    $from = Join-Path $here $name
    $to = Join-Path $InstallDir $name
    Remove-Item -LiteralPath $to -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $from -PathType Container) {
        Copy-Item -LiteralPath $from -Destination $to -Recurse -Force
    }
}

# 4. PATH: read it without expanding %VARIABLES%, add the folder once, keep the type.
if (-not (Test-Path -LiteralPath $EnvKey)) { New-Item -Path $EnvKey -Force | Out-Null }
$current = (Get-Item -LiteralPath $EnvKey).GetValue('Path', '', 'DoNotExpandEnvironmentNames')
$wanted = $InstallDir.TrimEnd('\')
$entries = @($current -split ';' | Where-Object { $_ -ne '' })
if (-not ($entries | Where-Object { $_.TrimEnd('\') -ieq $wanted })) {
    # Keep the type the user's PATH has (REG_SZ stays REG_SZ); a new one is expandable.
    $kind = 'ExpandString'
    if ($null -ne (Get-Item -LiteralPath $EnvKey).GetValue('Path', $null)) {
        $kind = (Get-Item -LiteralPath $EnvKey).GetValueKind('Path').ToString()
    }
    $new = (@($entries) + $InstallDir) -join ';'
    Set-ItemProperty -LiteralPath $EnvKey -Name 'Path' -Value $new -Type $kind
}
if ($EnvKey -eq 'HKCU:\Environment') {
    # Tell running programs (Explorer, new terminals) the environment changed.
    Add-Type -Namespace IAMule -Name Native -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError = true, CharSet = System.Runtime.InteropServices.CharSet.Auto)]
public static extern System.IntPtr SendMessageTimeout(System.IntPtr hWnd, uint Msg, System.UIntPtr wParam, string lParam, uint flags, uint timeout, out System.UIntPtr result);
'@
    $result = [UIntPtr]::Zero
    [void][IAMule.Native]::SendMessageTimeout([IntPtr]0xffff, 0x1A, [UIntPtr]::Zero, 'Environment', 2, 5000, [ref]$result)
}

# 5. Start menu shortcuts: the app, and the web panel beside it. Without the app in
# the archive the main shortcut opens the panel, as before.
New-Item -ItemType Directory -Force -Path $StartMenuDir | Out-Null
$shell = New-Object -ComObject WScript.Shell
function Save-Shortcut([string]$name, [string]$target, [string]$arguments, [string]$description) {
    $link = $shell.CreateShortcut((Join-Path $StartMenuDir $name))
    $link.TargetPath = $target
    $link.Arguments = $arguments
    $link.WorkingDirectory = $env:USERPROFILE
    $link.Description = $description
    $link.IconLocation = "$target,0"
    $link.Save()
}
$panel = Join-Path $InstallDir 'iamule.exe'
if (Test-Path -LiteralPath $installedApp) {
    Save-Shortcut 'IAMule.lnk' $installedApp '' 'IAMule'
    Save-Shortcut 'IAMule (panel web).lnk' $panel 'ui --open' 'IAMule local web panel'
} else {
    Save-Shortcut 'IAMule.lnk' $panel 'ui --open' 'IAMule local panel'
    Remove-Item -LiteralPath (Join-Path $StartMenuDir 'IAMule (panel web).lnk') -Force -ErrorAction SilentlyContinue
}

# 6. "Installed apps" entry.
New-Item -Path $UninstallKey -Force | Out-Null
$entry = @{
    DisplayName     = 'IAMule'
    DisplayVersion  = $version
    Publisher       = 'IAMule'
    InstallLocation = $InstallDir
    DisplayIcon     = $(if (Test-Path -LiteralPath $installedApp) { $installedApp } else { $panel })
    UninstallString = "powershell -NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\uninstall.ps1`""
}
foreach ($name in $entry.Keys) {
    Set-ItemProperty -LiteralPath $UninstallKey -Name $name -Value $entry[$name]
}
# Size in KB, as "Installed apps" shows it.
$kilobytes = [int][Math]::Ceiling((Get-ChildItem -LiteralPath $InstallDir -Recurse -File | Measure-Object Length -Sum).Sum / 1KB)
Set-ItemProperty -LiteralPath $UninstallKey -Name 'EstimatedSize' -Value $kilobytes -Type DWord
Set-ItemProperty -LiteralPath $UninstallKey -Name 'NoModify' -Value 1 -Type DWord
Set-ItemProperty -LiteralPath $UninstallKey -Name 'NoRepair' -Value 1 -Type DWord

# 7. Models: point at the folder, never move or copy anything.
function Write-Pointer([string]$folder) {
    New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
    [IO.File]::WriteAllText((Join-Path $ConfigDir 'models-dir.txt'), $folder, (New-Object Text.UTF8Encoding($false)))
}
$beside = Join-Path $here 'models'
if ($ModelsDir) {
    # Relative to the session's folder, not to the .NET process's.
    Write-Pointer ($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ModelsDir))
} elseif (Test-Path -LiteralPath $beside -PathType Container) {
    # The binary decides: it adopts the folder only if it holds IAMule models.
    & (Join-Path $InstallDir 'iamule.exe') models --adopt $beside
    if ($LASTEXITCODE -ne 0) { throw "iamule models --adopt failed" }
}

# 8. What next.
$modelsFolder = (& (Join-Path $InstallDir 'iamule.exe') models --dir) -join ' '
if ($LASTEXITCODE -ne 0) { throw "iamule models --dir failed" }
Write-Host ''
Write-Host "IAMule $version installed in $InstallDir"
Write-Host "Models folder: $modelsFolder"
Write-Host ''
Write-Host 'Nothing else is downloaded except the models.'
Write-Host 'From a NEW terminal (so it sees the PATH) you can also use the command line:'
Write-Host '  iamule status'
Write-Host '  iamule download --model-id qwen3-4b'
if (-not $NoLaunch -and (Test-Path -LiteralPath $installedApp)) {
    Write-Host 'The app opens now; later, open Start menu > IAMule.'
    Start-Process -FilePath $installedApp
}
