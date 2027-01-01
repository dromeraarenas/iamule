# Installs IAMule for the current user (no administrator needed): the program with its GPU
# libraries (the `cuda` and `ggml` folders of the archive, so nothing is downloaded later),
# the `iamule` command on the user's PATH, a Start menu shortcut to the app (or to the web
# panel, if the app is not in the archive) and an entry in "Installed apps". Models
# are never moved or copied.
#
# A normal installation writes its outcome to -ResultFile too, which setup.exe shows.
#
# -Check installs nothing: it says whether -InstallDir and -ModelsDir can be used, `ok`,
# or why not as a short code (`taken cuda, ggml`, `inside-program`, `not-a-folder`) with
# status 1, also written to -ResultFile. The rules live only here; setup.exe asks this way
# and translates the code.
#
# With a person at the terminal and no option at all (install.cmd, double-clicked), it opens
# the program's wizard (`iamule setup`), which asks for the folders, the firewall and the
# start with Windows, and
# runs this script again with the answers. -Firewall adds the rules of firewall.ps1, which
# asks for an administrator; refused, IAMule stays installed without firewall.txt in the
# program folder. -FirewallLog (the tests) only writes the command down.
#
# The root parameters only change where it writes; the tests use them so the real PATH,
# Start menu and registry stay untouched. -NoLaunch keeps it from opening the app at the end.
#
# IAMule starts with Windows, in the background: a value in the user's Run key, written
# once per installation (a marker in the configuration says so), so that an update never
# puts back what the person removed. -NoAutostart leaves it off, and counts as that once.
# -RunKey is where; only the real installation (the
# default -UninstallKey) writes the real one.
#
# -Update is what the app (and `iamule update`) run once a release is downloaded and its
# signature checked: it writes `running` to -ResultFile at once (the app waits for that
# word before it quits, so an installer that a policy keeps from running leaves the app
# open), waits for -WaitPid to end, stops IAMule, replaces only the program in -InstallDir
# (never the models, the configuration, the PATH or the shortcuts), keeps the current
# version if anything fails, writes `ok <version>` or `failed: <why>` to -ResultFile and
# opens the app again. -Pause waits for Enter at the end (its own window).
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Programs\IAMule'),
    [string]$ModelsDir = '',
    [string]$EnvKey = 'HKCU:\Environment',
    [string]$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\IAMule',
    [string]$StartMenuDir = [Environment]::GetFolderPath('Programs'),
    [string]$ConfigDir = (Join-Path $env:APPDATA 'iamule'),
    [switch]$NoLaunch,
    [switch]$Check,
    [switch]$Update,
    [int]$WaitPid = 0,
    [string]$ResultFile = '',
    [switch]$Pause,
    # setup.exe: say which operation is next, for its list of steps.
    [switch]$Steps,
    [string]$RunKey = '',
    [switch]$NoAutostart,
    [switch]$Firewall,
    [string]$FirewallLog = ''
)
$ErrorActionPreference = 'Stop'
if (-not $RunKey -and $UninstallKey -eq 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\IAMule') {
    $RunKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
}

function Step([string]$name) { if ($Steps) { Write-Host "##step $name" } }

function Write-Result([string]$text) {
    if (-not $ResultFile) { return }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ResultFile) | Out-Null
    # With a BOM for setup.exe, so that Inno Setup never takes a path for ANSI; without
    # it for -Update, whose result the app reads.
    [IO.File]::WriteAllText($ResultFile, $text, (New-Object Text.UTF8Encoding(-not $Update)))
}
if ($Update) {
    # The program that started the update waits for `running` before it ends, so it is
    # still alive here: a handle taken now is to it, never to a later process that gets
    # the same id.
    $waited = $null
    if ($WaitPid -gt 0) {
        $waited = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
        if ($waited) { $null = $waited.Handle }
    }
    Write-Result 'running'
}
# What stops a normal installation is told to whoever asked for the result.
trap {
    if (-not $Update) { Write-Result "failed: $($_.Exception.Message)" }
    break
}

# What an installation puts in the program folder; cuda and ggml are replaced whole.
$folders = @('cuda', 'ggml')
$program = @('iamule.exe', 'iamule-app.exe', 'iamule-cuda12.exe', 'uninstall.ps1', 'firewall.ps1') + $folders

$here = $PSScriptRoot
$source = Join-Path $here 'iamule.exe'
$installedApp = Join-Path $InstallDir 'iamule-app.exe'

# 1. The binary next to this script must exist and run on this PC.
function Get-NewVersion {
    if (-not (Test-Path -LiteralPath $source)) {
        throw "iamule.exe next to this installer does not run on this PC (it is missing)"
    }
    $text = ''
    try { $text = (& $source --version) -join ' ' } catch { }
    if ($LASTEXITCODE -ne 0 -or -not $text) {
        throw "iamule.exe next to this installer does not run on this PC"
    }
    ($text -replace '^\s*iamule\s*', '' -replace '\s*\(.*\)\s*$', '').Trim()
}

# A person at the terminal and nothing said: the wizard asks, then runs this script again
# with the answers. It offers the folder IAMule is installed in, if any.
function Test-AsksPerson([int]$options, [bool]$inputRedirected, [bool]$outputRedirected) {
    $options -eq 0 -and -not $inputRedirected -and -not $outputRedirected -and [Environment]::UserInteractive
}
if (Test-AsksPerson $PSBoundParameters.Count ([Console]::IsInputRedirected) ([Console]::IsOutputRedirected)) {
    $null = Get-NewVersion
    $offered = $InstallDir
    if (Test-Path -LiteralPath $UninstallKey) {
        $there = (Get-ItemProperty -LiteralPath $UninstallKey).InstallLocation
        if ($there -and (Test-Path -LiteralPath (Join-Path $there 'iamule.exe'))) { $offered = $there }
    }
    # A final backslash would escape the closing quote of the argument.
    & $source setup --installer $PSCommandPath --program-dir $offered.TrimEnd('\')
    exit $LASTEXITCODE
}

# The program's files under $dir, those in cuda and ggml included. Only what is
# IAMule's: the folder may hold other things.
function Get-ProgramFiles([string]$dir) {
    $program | ForEach-Object { Join-Path $dir $_ } | Where-Object { Test-Path -LiteralPath $_ } |
        ForEach-Object { Get-ChildItem -LiteralPath $_ -Recurse -File -ErrorAction SilentlyContinue }
}

# 2. A running IAMule keeps its .exe and its loaded DLLs open: stop before touching anything.
function Test-Locked([string]$dir) {
    $files = Get-ProgramFiles $dir | Where-Object { $_.Name -like 'iamule*.exe' -or $_.Extension -eq '.dll' }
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
# ever stopped by name. If it does not answer in time, only the process asked is stopped.
function Stop-IAMule([int]$seconds) {
    if (Test-Path -LiteralPath $installedApp) {
        $quit = Start-Process -FilePath $installedApp -ArgumentList '--quit' -WindowStyle Hidden -PassThru
        if (-not $quit.WaitForExit($seconds * 1000)) { Stop-Process -Id $quit.Id -ErrorAction SilentlyContinue }
        $end = (Get-Date).AddSeconds($seconds)
        while ((Test-Locked $InstallDir) -and (Get-Date) -lt $end) { Start-Sleep -Milliseconds 300 }
    }
    if ((Test-Path -LiteralPath $InstallDir) -and (Test-Locked $InstallDir)) {
        throw "IAMule is running from $InstallDir. Stop it (Exit in the tray menu, or Ctrl+C in its window) and run the installer again."
    }
}

# 3. Copy the program. What it replaces is moved aside first and put back if anything
# fails, so the installed version stays whole. The GPU libraries are replaced as whole
# folders, so no library of an older version stays.
function Copy-Program {
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $moved = @()
    $added = @()
    try {
        foreach ($name in $program) {
            $from = Join-Path $here $name
            $to = Join-Path $InstallDir $name
            $has = Test-Path -LiteralPath $from
            if (-not $has -and $folders -notcontains $name) { continue }
            if (Test-Path -LiteralPath $to) {
                $old = "$to.old"
                Remove-Item -LiteralPath $old -Recurse -Force -ErrorAction SilentlyContinue
                # A folder moved onto one that is still there would land inside it.
                if (Test-Path -LiteralPath $old) { throw "$old could not be removed" }
                Move-Item -LiteralPath $to -Destination $old
                $moved += $name
            }
            if ($has) {
                $added += $name
                Copy-Item -LiteralPath $from -Destination $to -Recurse -Force
            }
        }
    } catch {
        # Put back all that can be, each on its own: one that fails does not keep the
        # others from their place, and is named.
        $why = $_.Exception.Message
        foreach ($name in $added) {
            try { Remove-Item -LiteralPath (Join-Path $InstallDir $name) -Recurse -Force } catch { }
        }
        $unrestored = @()
        foreach ($name in $moved) {
            $to = Join-Path $InstallDir $name
            try {
                # Never moved onto what is left of the new one (it would land inside it).
                if (Test-Path -LiteralPath $to) { Remove-Item -LiteralPath $to -Recurse -Force }
                Move-Item -LiteralPath "$to.old" -Destination $to
            } catch {
                $unrestored += $name
            }
        }
        if ($unrestored.Count -gt 0) {
            throw "$why; these could not be put back and are beside it as .old: $($unrestored -join ', ')"
        }
        throw $why
    }
    foreach ($name in $moved) {
        Remove-Item -LiteralPath (Join-Path $InstallDir "$name.old") -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# The size in KB of the program, as "Installed apps" shows it.
function Get-Kilobytes {
    $files = Get-ProgramFiles $InstallDir
    [int][Math]::Ceiling(($files | Measure-Object Length -Sum).Sum / 1KB)
}

# Turns on starting with Windows the first time; later only moves what is still there to
# the program's folder. A failure here never fails the installation.
function Set-Autostart {
    $app = Join-Path $InstallDir 'iamule-app.exe'
    if (-not $RunKey -or -not (Test-Path -LiteralPath $app)) { return }
    try {
        $command = "`"$app`" --background"
        $marker = Join-Path $ConfigDir 'autostart-set'
        if (-not (Test-Path -LiteralPath $RunKey)) { New-Item -Path $RunKey -Force | Out-Null }
        $current = (Get-Item -LiteralPath $RunKey).GetValue('IAMule', $null)
        if ((Test-Path -LiteralPath $marker) -and $null -eq $current) { return }
        if (-not $NoAutostart) {
            Set-ItemProperty -LiteralPath $RunKey -Name 'IAMule' -Value $command -Type String
        } elseif ($null -ne $current) {
            Remove-ItemProperty -LiteralPath $RunKey -Name 'IAMule'
        }
        New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
        [IO.File]::WriteAllText($marker, '')
    } catch {
        Write-Host "IAMule will not start with Windows: $($_.Exception.Message)"
    }
}

if ($Update) {
    $failure = $null
    try {
        if ($waited -and -not $waited.WaitForExit(120000)) {
            throw "the program that started the update (PID $WaitPid) did not end"
        }
        $version = Get-NewVersion
        Stop-IAMule 60
        Copy-Program
        # The "Installed apps" entry, only if it is this installation's.
        if ((Test-Path -LiteralPath $UninstallKey) -and
            ((Get-ItemProperty -LiteralPath $UninstallKey).InstallLocation -ieq $InstallDir)) {
            Set-ItemProperty -LiteralPath $UninstallKey -Name 'DisplayVersion' -Value $version
            Set-ItemProperty -LiteralPath $UninstallKey -Name 'EstimatedSize' -Value (Get-Kilobytes) -Type DWord
            Set-Autostart
        }
        $outcome = "ok $version"
        Write-Host "IAMule $version installed in $InstallDir"
    } catch {
        $failure = $_.Exception.Message
        $outcome = "failed: $failure"
        Write-Host "The update failed, the installed version is kept: $failure"
    }
    Write-Result $outcome
    if (-not $NoLaunch -and (Test-Path -LiteralPath $installedApp)) {
        Start-Process -FilePath $installedApp
    }
    if ($Pause) { Read-Host 'Press Enter to close' | Out-Null }
    if ($failure) { exit 1 }
    exit 0
}

# A folder without IAMule is not taken if something in it has a name the installation
# would replace (somebody else's cuda or ggml), nor may the models go inside the program's.
function Test-Within([string]$path, [string]$folder) {
    ($path.TrimEnd('\') + '\').StartsWith($folder.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)
}
$InstallDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)
if ($ModelsDir) {
    # Relative to the session's folder, not to the .NET process's.
    $ModelsDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ModelsDir)
}
# The code of why the chosen folders cannot be used; nothing if they can.
function Get-FolderProblem {
    if (Test-Path -LiteralPath $InstallDir -PathType Leaf) { return 'not-a-folder' }
    if ($ModelsDir) {
        if (Test-Within $ModelsDir $InstallDir) { return 'inside-program' }
        if (Test-Path -LiteralPath $ModelsDir -PathType Leaf) { return 'not-a-folder' }
    }
    $usual = Join-Path $env:LOCALAPPDATA 'Programs\IAMule'
    if ($InstallDir.TrimEnd('\') -ine $usual -and -not (Test-Path -LiteralPath (Join-Path $InstallDir 'iamule.exe'))) {
        $taken = @($program | ForEach-Object { $_; "$_.old" } |
                Where-Object { Test-Path -LiteralPath (Join-Path $InstallDir $_) })
        if ($taken.Count -gt 0) { return "taken $($taken -join ', ')" }
    }
}
$problem = Get-FolderProblem
if ($Check) {
    $code = if ($problem) { $problem } else { 'ok' }
    Write-Result $code
    Write-Host $code
    if ($problem) { exit 1 }
    exit 0
}
if ($problem -eq 'inside-program') {
    throw "the models folder cannot be inside the program folder ($InstallDir)"
}
if ($problem -like 'taken *') {
    throw "$InstallDir already holds $($problem.Substring(6)), which installing would replace: choose another folder for the program"
}
if ($problem) { throw "the program and models folders cannot be files ($problem)" }

$version = Get-NewVersion
Step 'stop'
Stop-IAMule 10
Step 'copy'
Copy-Program

Step 'shortcuts'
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
Set-ItemProperty -LiteralPath $UninstallKey -Name 'EstimatedSize' -Value (Get-Kilobytes) -Type DWord
Set-ItemProperty -LiteralPath $UninstallKey -Name 'NoModify' -Value 1 -Type DWord
Set-ItemProperty -LiteralPath $UninstallKey -Name 'NoRepair' -Value 1 -Type DWord
Set-Autostart

# 7. Models: point at the folder, never move or copy anything.
function Write-Pointer([string]$folder) {
    New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
    [IO.File]::WriteAllText((Join-Path $ConfigDir 'models-dir.txt'), $folder, (New-Object Text.UTF8Encoding($false)))
}
$beside = Join-Path $here 'models'
if ($ModelsDir) {
    Write-Pointer $ModelsDir
} elseif (Test-Path -LiteralPath $beside -PathType Container) {
    # The binary decides: it adopts the folder only if it holds IAMule models.
    & (Join-Path $InstallDir 'iamule.exe') models --adopt $beside
    if ($LASTEXITCODE -ne 0) { throw "iamule models --adopt failed" }
}

# The firewall rules, only on a yes to the wizard (setup.exe adds its own). Refused, or
# with a folder that gets no rule, IAMule stays installed.
if ($Firewall) {
    Step 'firewall'
    . (Join-Path $here 'firewall.ps1')
    if (Invoke-Firewall (Get-FirewallCommand $InstallDir) $FirewallLog) {
        [IO.File]::WriteAllText((Join-Path $InstallDir $FirewallMarker), 'IAMule')
    } else {
        Write-Host 'The firewall rule was not added: other computers may not be able to connect to this one.'
    }
}

# 8. What next.
$modelsFolder = (& (Join-Path $InstallDir 'iamule.exe') models --dir) -join ' '
if ($LASTEXITCODE -ne 0) { throw "iamule models --dir failed" }
Write-Result "ok $version"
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
