# Tests install.ps1 and uninstall.ps1 with test roots: a temp folder with spaces and
# non-ASCII characters, test registry keys and redirected LOCALAPPDATA/APPDATA. The
# real PATH, Start menu and "Installed apps" are never touched.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-install.ps1 -Binary <iamule.exe>
param([Parameter(Mandatory)][string]$Binary)

$Binary = (Resolve-Path -LiteralPath $Binary).Path
$scripts = $PSScriptRoot
$root = Join-Path $env:TEMP "IAMule tést ñ $PID"
$zip = Join-Path $root 'zip'
$home_ = Join-Path $root 'home'
$keyRoot = "HKCU:\Software\IAMuleTest-$PID"
$envKey = "$keyRoot\Environment"
$uninstallKey = "$keyRoot\Uninstall"
$runKey = "$keyRoot\Run"
$realRun = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
$realAutostart = (Get-Item -LiteralPath $realRun).GetValue('IAMule', $null)
$startMenu = Join-Path $home_ 'StartMenu'
$installDir = Join-Path $home_ 'Local\Programs\IAMule'
$configDir = Join-Path $home_ 'Roaming\iamule'
$defaultModels = Join-Path $home_ 'Local\IAMule\models'
$saved = @{ L = $env:LOCALAPPDATA; A = $env:APPDATA; U = $env:USERPROFILE; P = $env:Path }
$checks = 0
# The binary prints UTF-8; read it as such whatever the console code page is.
[Console]::OutputEncoding = [Text.Encoding]::UTF8

function Fail([string]$name, [string]$why = '') {
    Write-Host "FAIL: $name"
    if ($why) { Write-Host "  $why" }
    $script:failed = $true
    throw 'check failed'
}
function Check([string]$name, [scriptblock]$body) {
    $result = $null
    try { $result = & $body } catch { Fail $name $_.Exception.Message }
    if ($result -ne $true) { Fail $name "got: $result" }
    $script:checks++
}
function Roots { @('-EnvKey', $envKey, '-UninstallKey', $uninstallKey, '-StartMenuDir', $startMenu, '-RunKey', $runKey) }
# Runs a script in a child PowerShell; returns exit code and text.
function Run-Script([string]$file, [string[]]$more = @()) {
    $text = & powershell -NoProfile -ExecutionPolicy Bypass -File $file @(Roots) @more 2>&1 | Out-String
    [pscustomobject]@{ Code = $LASTEXITCODE; Text = $text }
}
# -NoLaunch: the installer must not open the app (here, a stand-in) after installing.
function Install([string[]]$more = @()) { Run-Script (Join-Path $zip 'install.ps1') (@('-NoLaunch') + $more) }
function Uninstall([string[]]$more = @()) { Run-Script (Join-Path $installDir 'uninstall.ps1') $more }
function Raw-Path { (Get-Item -LiteralPath $envKey).GetValue('Path', '', 'DoNotExpandEnvironmentNames') }
function Set-Raw-Path([string]$value) { Set-ItemProperty -LiteralPath $envKey -Name Path -Value $value -Type ExpandString }
function Hold-Open([string]$file) { [IO.File]::Open($file, 'Open', 'Read', 'None') }
function Wait-For([scriptblock]$condition, [int]$seconds) {
    $end = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $end) {
        if (& $condition) { return $true }
        Start-Sleep -Milliseconds 100
    }
    return [bool](& $condition)
}

# The firewall rules, checked as text (nothing is elevated or changed). What setup.exe
# runs as administrator is built in its own code, never read from a file that another
# program of the user could rewrite, and it is the command of firewall.ps1.
$iss = [IO.File]::ReadAllText((Join-Path $scripts 'iamule.iss'))
. (Join-Path $scripts 'firewall.ps1')
$sample = "C:\Users\Jos$([char]0xE9) (test)\IAMule"
Check 'setup_elevates_no_text_read_from_a_file' {
    $iss -notmatch 'CommandFile' -and $iss -match 'Command := FirewallCommand\(\);' -and
    $iss -match "ShellExec\('runas', ExpandConstant\('\{sys\}\\cmd\.exe'\), '/d /c ' \+ Command,"
}
Check 'setup_builds_the_command_of_firewall_ps1' {
    $netsh = Join-Path ([Environment]::GetFolderPath('System')) 'netsh.exe'
    $templates = @{}
    foreach ($name in 'FirewallDelete', 'FirewallAdd') {
        if ($iss -notmatch "  $name = '([^']*)';") { return "no $name in iamule.iss" }
        $templates[$name] = $Matches[1]
    }
    function Line([string]$name, [string]$program) {
        $templates[$name].Replace('%1', $netsh).Replace('%2', (Join-Path $sample $program))
    }
    $built = (Line FirewallDelete 'iamule.exe') + ' & ' + (Line FirewallDelete 'iamule-cuda12.exe') + ' & ' +
        (Line FirewallAdd 'iamule.exe') + ' && ' + (Line FirewallAdd 'iamule-cuda12.exe')
    $built -ceq (Get-FirewallCommand $sample)
}
# The order in which iamule.iss joins them, and what it puts in them.
foreach ($line in @(
    "Netsh := ExpandConstant('{sys}\netsh.exe');",
    "Folder := RemoveBackslash(WizardDirValue());",
    "Node := Folder + '\iamule.exe';",
    "Gpu := Folder + '\iamule-cuda12.exe';",
    "Removing := FmtMessage(FirewallDelete, [Netsh, Node]) + ' & ' + FmtMessage(FirewallDelete, [Netsh, Gpu]);",
    "Adding := FmtMessage(FirewallAdd, [Netsh, Node]) + ' && ' + FmtMessage(FirewallAdd, [Netsh, Gpu]);",
    "Result := Removing + ' & ' + Adding;",
    "if Pos('%', Folder) > 0 then")) {
    Check "setup_has: $line" { $iss.Contains($line) }
}
Check 'the_firewall_rules_cover_the_programs_that_listen' {
    $text = Get-FirewallCommand $sample
    $text.Contains("add rule name=`"IAMule`" dir=in action=allow program=`"$sample\iamule.exe`" enable=yes profile=domain,private,public") -and
    $text.Contains("add rule name=`"IAMule`" dir=in action=allow program=`"$sample\iamule-cuda12.exe`"") -and
    $text.Contains("delete rule name=all program=`"$sample\iamule.exe`"")
}
# cmd would expand %NAME% even inside quotes: no rule for such a folder.
Check 'a_folder_with_a_percent_sign_gets_no_firewall_rule' { (Get-FirewallCommand 'C:\100% IAMule') -eq '' }

# The wizard of install.ps1 needs a real console, which a test has not: only the rule that
# opens it is checked, taken from the script.
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $scripts 'install.ps1'), [ref]$null, [ref]$null)
$asks = $ast.Find({ param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Test-AsksPerson'
    }, $true)
Invoke-Expression $asks.Extent.Text
Check 'only_a_person_at_the_terminal_with_no_option_gets_the_wizard' {
    (Test-AsksPerson 0 $false $false) -and -not (Test-AsksPerson 1 $false $false) -and
    -not (Test-AsksPerson 0 $true $false) -and -not (Test-AsksPerson 0 $false $true)
}

try {
    New-Item -ItemType Directory -Force $zip, "$home_\Local", "$home_\Roaming" | Out-Null
    New-Item -Path $envKey -Force | Out-Null
    Copy-Item $Binary (Join-Path $zip 'iamule.exe')
    foreach ($f in 'install.ps1', 'uninstall.ps1', 'firewall.ps1') { Copy-Item (Join-Path $scripts $f) $zip }
    $env:LOCALAPPDATA = "$home_\Local"; $env:APPDATA = "$home_\Roaming"; $env:USERPROFILE = $home_
    Set-Location $root

    Set-Raw-Path '%USERPROFILE%\bin;C:\x'
    $first = Install
    Check 'installs_the_binary_the_uninstaller_and_the_shortcut' {
        $first.Code -eq 0 -and (Test-Path "$installDir\iamule.exe") -and
        (Test-Path "$installDir\uninstall.ps1") -and (Test-Path "$startMenu\IAMule.lnk")
    }
    # -Steps (setup.exe) says which operation it is on, for its list of steps.
    Check 'steps_are_said_in_order_only_when_asked' {
        $said = [regex]::Matches((Install @('-Steps')).Text, '##step (\w+)') | ForEach-Object { $_.Groups[1].Value }
        (($said -join ' ') -eq 'stop copy shortcuts') -and ($first.Text -notmatch '##step')
    }
    # A step install.ps1 says and setup.exe does not know would freeze its list.
    Check 'setup_exe_follows_every_step' {
        $iss = Get-Content -Raw (Join-Path $scripts 'iamule.iss')
        $names = [regex]::Matches((Get-Content -Raw (Join-Path $scripts 'install.ps1')), "(?m)^Step '(\w+)'")
        $names.Count -gt 0 -and -not ($names | Where-Object { -not $iss.Contains("'##step $($_.Groups[1].Value)'") })
    }
    Check 'the_path_keeps_its_unexpanded_variables_and_type' {
        (Raw-Path) -eq "%USERPROFILE%\bin;C:\x;$installDir" -and
        (Get-Item -LiteralPath $envKey).GetValueKind('Path') -eq 'ExpandString'
    }
    Remove-ItemProperty -LiteralPath $envKey -Name Path
    $null = Install
    Check 'a_missing_user_path_is_created' { (Raw-Path) -eq $installDir }
    Set-ItemProperty -LiteralPath $envKey -Name Path -Value 'C:\x' -Type String
    $null = Install
    Check 'a_plain_string_path_keeps_its_type' {
        (Raw-Path) -eq "C:\x;$installDir" -and
        (Get-Item -LiteralPath $envKey).GetValueKind('Path') -eq 'String'
    }
    $null = Install
    Check 'installing_twice_adds_the_path_once' {
        @((Raw-Path) -split ';' | Where-Object { $_ -ieq $installDir }).Count -eq 1
    }
    Check 'the_installed_command_is_found_on_that_path' {
        $env:Path = [Environment]::ExpandEnvironmentVariables((Raw-Path))
        $found = (Get-Command iamule -ErrorAction Stop).Source
        $env:Path = $saved.P
        $found -ieq "$installDir\iamule.exe"
    }
    Check 'the_uninstall_entry_points_at_the_uninstaller' {
        $entry = Get-ItemProperty -LiteralPath $uninstallKey
        $entry.DisplayName -eq 'IAMule' -and $entry.UninstallString -like '*uninstall.ps1*' -and
        $entry.InstallLocation -eq $installDir -and $entry.NoModify -eq 1
    }
    Check 'the_shortcut_opens_the_panel' {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut("$startMenu\IAMule.lnk")
        $link.TargetPath -ieq "$installDir\iamule.exe" -and $link.Arguments -eq 'ui --open'
    }

    # With the app in the archive it is copied and the shortcut opens it. A stand-in that
    # ends at once plays the app (so does it when the installer asks it to --quit).
    $standIn = Join-Path $env:WINDIR 'System32\hostname.exe'
    Copy-Item $standIn "$zip\iamule-app.exe"
    $withApp = Install
    Check 'copies_iamule_app_exe' { $withApp.Code -eq 0 -and (Test-Path "$installDir\iamule-app.exe") }
    Check 'the_start_menu_shortcut_opens_the_app' {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut("$startMenu\IAMule.lnk")
        $link.TargetPath -ieq "$installDir\iamule-app.exe" -and $link.Arguments -eq ''
    }
    Check 'the_web_panel_keeps_its_own_shortcut' {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut("$startMenu\IAMule (panel web).lnk")
        $link.TargetPath -ieq "$installDir\iamule.exe" -and $link.Arguments -eq 'ui --open'
    }
    Check 'the_shortcuts_show_the_icon_of_their_program' {
        $shell = New-Object -ComObject WScript.Shell
        $app = $shell.CreateShortcut("$startMenu\IAMule.lnk")
        $web = $shell.CreateShortcut("$startMenu\IAMule (panel web).lnk")
        $app.IconLocation -ieq "$installDir\iamule-app.exe,0" -and $web.IconLocation -ieq "$installDir\iamule.exe,0"
    }
    Check 'the_uninstall_entry_has_an_icon_and_a_size' {
        $entry = Get-ItemProperty -LiteralPath $uninstallKey
        $kind = (Get-Item -LiteralPath $uninstallKey).GetValueKind('EstimatedSize')
        $entry.DisplayIcon -ieq "$installDir\iamule-app.exe" -and $kind -eq 'DWord' -and $entry.EstimatedSize -gt 0
    }
    Remove-Item "$zip\iamule-app.exe", "$installDir\iamule-app.exe"
    $null = Install
    Check 'without_iamule_app_exe_the_shortcut_still_opens_the_panel' {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut("$startMenu\IAMule.lnk")
        $link.TargetPath -ieq "$installDir\iamule.exe" -and $link.Arguments -eq 'ui --open' -and
        -not (Test-Path "$startMenu\IAMule (panel web).lnk")
    }
    Check 'without_iamule_app_exe_the_shortcut_shows_the_icon_of_iamule_exe' {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut("$startMenu\IAMule.lnk")
        $link.IconLocation -ieq "$installDir\iamule.exe,0"
    }

    # The GPU libraries travel in two folders; a reinstall leaves nothing of the old ones.
    New-Item -ItemType Directory -Force "$zip\cuda", "$zip\ggml", "$installDir\ggml" | Out-Null
    Set-Content "$zip\cuda\a.dll" 'a'
    Set-Content "$zip\ggml\b.dll" 'b'
    Set-Content "$installDir\ggml\old.dll" 'old'
    $gpu = Install
    Check 'copies_the_gpu_folders' {
        $gpu.Code -eq 0 -and (Test-Path "$installDir\cuda\a.dll") -and (Test-Path "$installDir\ggml\b.dll")
    }
    Check 'a_reinstall_leaves_no_stale_gpu_library' { -not (Test-Path "$installDir\ggml\old.dll") }

    # Models next to the installer are adopted by pointer, never moved.
    $piece = "$zip\models\Qwen3-4B-Q4_K_M\pieces\x"
    New-Item -ItemType Directory -Force (Split-Path $piece) | Out-Null
    Set-Content -LiteralPath $piece -Value 'data'
    Remove-Item "$configDir\models-dir.txt" -ErrorAction SilentlyContinue
    $null = Install
    Check 'models_next_to_the_installer_are_adopted_by_pointer' {
        $bytes = [IO.File]::ReadAllBytes("$configDir\models-dir.txt")
        $noBom = -not ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB)
        $text = [Text.Encoding]::UTF8.GetString($bytes)
        $reported = (& "$installDir\iamule.exe" models --dir) -join ''
        $noBom -and ($text -ieq "$zip\models") -and ($reported -ieq "$zip\models") -and (Test-Path $piece)
    }
    $mine = Join-Path $root 'my modelos ñ'
    $null = Install @('-ModelsDir', $mine)
    Check 'an_explicit_models_dir_is_written_to_the_pointer' {
        [IO.File]::ReadAllText("$configDir\models-dir.txt") -ieq $mine
    }
    $null = Install @('-ModelsDir', '.\relative models')
    Check 'a_relative_models_dir_is_made_absolute_from_the_current_folder' {
        [IO.File]::ReadAllText("$configDir\models-dir.txt") -ieq (Join-Path $root 'relative models')
    }

    # Update mode (what the app runs once a release is verified): it replaces the program
    # only. Models, configuration, PATH and shortcuts stay as they are.
    $resultFile = Join-Path $root 'update result.txt'
    function Update([string[]]$more = @()) { Install (@('-Update', '-ResultFile', $resultFile) + $more) }
    Set-Raw-Path 'C:\only-this'
    Remove-Item "$startMenu\*.lnk" -Force
    [IO.File]::WriteAllText("$configDir\models-dir.txt", 'D:\my models')
    Set-Content "$configDir\identity.key" 'key'
    Set-Content "$installDir\ggml\old.dll" 'old'
    Set-ItemProperty -LiteralPath $uninstallKey -Name DisplayVersion -Value '0.0.1'
    $updated = Update
    Check 'update_mode_replaces_the_program_and_says_ok' {
        $version = ((& "$zip\iamule.exe" --version) -join ' ') -replace '^\s*iamule\s*', '' -replace '\s*\(.*\)\s*$', ''
        $updated.Code -eq 0 -and [IO.File]::ReadAllText($resultFile) -eq "ok $($version.Trim())" -and
        (Test-Path "$installDir\ggml\b.dll") -and -not (Test-Path "$installDir\ggml\old.dll") -and
        -not (Test-Path "$installDir\ggml.old") -and
        (Get-ItemProperty -LiteralPath $uninstallKey).DisplayVersion -eq $version.Trim()
    }
    Check 'update_mode_touches_no_models_config_path_or_shortcut' {
        [IO.File]::ReadAllText("$configDir\models-dir.txt") -eq 'D:\my models' -and
        (Get-Content "$configDir\identity.key") -eq 'key' -and (Test-Path $piece) -and
        (Raw-Path) -eq 'C:\only-this' -and -not (Test-Path "$startMenu\IAMule.lnk")
    }
    # A copy that fails half way puts the installed version back as it was.
    Copy-Item (Join-Path $env:WINDIR 'System32\hostname.exe') "$installDir\iamule-app.exe"
    Copy-Item (Join-Path $env:WINDIR 'System32\whoami.exe') "$zip\iamule-app.exe"
    $before = (Get-FileHash "$installDir\iamule-app.exe").Hash
    $lock = Hold-Open "$zip\ggml\b.dll"
    try { $broken = Update } finally { $lock.Close() }
    Check 'a_failed_update_keeps_the_installed_version' {
        $broken.Code -ne 0 -and [IO.File]::ReadAllText($resultFile) -like 'failed: *' -and
        (Get-FileHash "$installDir\iamule-app.exe").Hash -eq $before -and
        (Test-Path "$installDir\ggml\b.dll") -and (Test-Path "$installDir\iamule.exe") -and
        @(Get-ChildItem -LiteralPath $installDir -Filter '*.old').Count -eq 0
    }
    # An old copy that cannot be removed stops the update before anything moves (a folder
    # moved onto it would land inside it).
    New-Item -ItemType Directory -Force "$installDir\ggml.old" | Out-Null
    Set-Content "$installDir\ggml.old\held.txt" 'held'
    $lock = Hold-Open "$installDir\ggml.old\held.txt"
    try { $stuck = Update } finally { $lock.Close() }
    Check 'an_old_copy_in_the_way_stops_the_update_unchanged' {
        $stuck.Code -ne 0 -and [IO.File]::ReadAllText($resultFile) -like 'failed: *ggml.old*' -and
        (Get-FileHash "$installDir\iamule-app.exe").Hash -eq $before -and
        (Test-Path "$installDir\ggml\b.dll") -and -not (Test-Path "$installDir\ggml\ggml.old") -and
        -not (Test-Path "$installDir\ggml.old\ggml")
    }
    Remove-Item -LiteralPath "$installDir\ggml.old" -Recurse -Force
    # It says `running` at once, then waits for the program that started it (the app) to end.
    Remove-Item -LiteralPath $resultFile -Force
    $starter = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', 'Start-Sleep 6'
    $quoted = @(Roots) | ForEach-Object { "`"$_`"" }
    $installer = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList (@(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$zip\install.ps1`"", '-NoLaunch', '-Update',
        '-ResultFile', "`"$resultFile`"", '-WaitPid', "$($starter.Id)") + $quoted)
    $saidRunning = Wait-For { (Test-Path -LiteralPath $resultFile) -and [IO.File]::ReadAllText($resultFile) -eq 'running' } 5
    $runningWhileWaiting = $saidRunning -and -not $starter.HasExited
    $installer.WaitForExit()
    Check 'update_mode_says_running_at_once_and_waits_for_the_program_that_started_it' {
        $runningWhileWaiting -and $installer.ExitCode -eq 0 -and $starter.HasExited -and
        [IO.File]::ReadAllText($resultFile) -like 'ok *' -and
        (Get-FileHash "$installDir\iamule-app.exe").Hash -eq (Get-FileHash "$zip\iamule-app.exe").Hash
    }
    Remove-Item "$zip\iamule-app.exe", "$installDir\iamule-app.exe"
    # Back to a normal installation (PATH and shortcuts) for the checks below.
    $null = Install

    # A running IAMule stops both scripts before anything changes.
    $hash = (Get-FileHash "$installDir\iamule.exe").Hash
    $lock = Hold-Open "$installDir\iamule.exe"
    try {
        $blocked = Install
        Check 'a_running_iamule_stops_the_installer_cleanly' {
            $blocked.Code -ne 0 -and $blocked.Text -like '*IAMule is running*'
        }
        $pathBefore = Raw-Path
        $blockedUninstall = Uninstall
        Check 'a_running_iamule_stops_the_uninstaller_cleanly' {
            $blockedUninstall.Code -ne 0 -and $blockedUninstall.Text -like '*IAMule is running*' -and
            (Test-Path "$installDir\uninstall.ps1") -and (Test-Path "$startMenu\IAMule.lnk") -and
            (Raw-Path) -eq $pathBefore
        }
    } finally { $lock.Close() }
    if ((Get-FileHash "$installDir\iamule.exe").Hash -ne $hash) { Fail 'a_running_iamule_stops_the_installer_cleanly' 'binary changed' }

    # A loaded GPU library counts like a running executable: nothing changes.
    $lock = Hold-Open "$installDir\cuda\a.dll"
    try {
        $blocked = Install
        Check 'a_loaded_gpu_library_stops_the_installer_cleanly' {
            $blocked.Code -ne 0 -and $blocked.Text -like '*IAMule is running*' -and
            (Get-FileHash "$installDir\iamule.exe").Hash -eq $hash
        }
    } finally { $lock.Close() }

    # Explorer extracts only the file that was double-clicked: say so, and touch nothing.
    $alone = Join-Path $env:TEMP "IAMule alone $PID"
    New-Item -ItemType Directory -Force $alone | Out-Null
    Copy-Item (Join-Path $scripts 'install.cmd') $alone
    $aloneRun = & cmd /c "`"$alone\install.cmd`" < NUL" 2>&1 | Out-String
    $aloneCode = $LASTEXITCODE
    Remove-Item -LiteralPath $alone -Recurse -Force
    Check 'install_cmd_alone_says_to_extract_the_zip' { $aloneCode -ne 0 -and $aloneRun -like '*Extract*' }

    # A copy of the uninstaller outside the install folder must delete nothing.
    $pathBefore = Raw-Path
    $outside = Run-Script "$zip\uninstall.ps1"
    Check 'the_uninstaller_refuses_to_run_outside_the_install_folder' {
        $outside.Code -ne 0 -and (Test-Path $piece) -and (Test-Path "$zip\iamule.exe") -and
        (Test-Path "$installDir\iamule.exe") -and (Test-Path $uninstallKey) -and
        (Raw-Path) -eq $pathBefore -and (Get-ItemProperty -LiteralPath $uninstallKey).InstallLocation -eq $installDir
    }

    # A terminal inside the install folder keeps the folder: the rest is still cleaned up.
    $holder = Start-Process powershell -PassThru -WindowStyle Hidden -WorkingDirectory $installDir `
        -ArgumentList '-NoProfile', '-Command', 'Start-Sleep 120'
    try {
        Start-Sleep -Seconds 2
        Set-Raw-Path "C:\x;$installDir"
        $busy = Uninstall
    } finally { $holder.Kill(); $holder.WaitForExit() }
    Check 'a_folder_in_use_does_not_leave_the_path_and_the_entry_behind' {
        $busy.Code -eq 0 -and -not (Test-Path "$installDir\iamule.exe") -and
        -not (Test-Path $uninstallKey) -and -not (Test-Path "$startMenu\IAMule.lnk") -and
        (Raw-Path) -eq 'C:\x'
    }
    Remove-Item -LiteralPath $installDir -Recurse -Force -ErrorAction SilentlyContinue
    $null = Install

    # The uninstaller takes the app and both shortcuts with it.
    Copy-Item $standIn "$zip\iamule-app.exe"
    $null = Install
    $gone = Uninstall
    Check 'uninstall_removes_iamule_app_exe_and_both_shortcuts' {
        $gone.Code -eq 0 -and -not (Test-Path "$installDir\iamule-app.exe") -and
        -not (Test-Path "$startMenu\IAMule.lnk") -and -not (Test-Path "$startMenu\IAMule (panel web).lnk")
    }

    # The app answers --quit before its children are gone: the uninstaller waits for the
    # executable to be free instead of failing. A process holds it for 4 s to play that.
    $null = Install
    $holder = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', `
        "`$s = [IO.File]::Open('$installDir\iamule.exe', 'Open', 'ReadWrite', 'None'); Start-Sleep 4; `$s.Close()"
    try {
        Start-Sleep -Seconds 1
        $late = Uninstall
    } finally { if (-not $holder.HasExited) { $holder.Kill() }; $holder.WaitForExit() }
    Check 'the_uninstaller_waits_for_the_app_to_free_the_executables' {
        $late.Code -eq 0 -and -not (Test-Path "$installDir\iamule.exe")
    }
    Remove-Item "$zip\iamule-app.exe"
    $null = Install

    # Uninstall keeps models and configuration.
    Remove-Item "$configDir\models-dir.txt"
    Set-Content "$configDir\identity.key" 'key'
    New-Item -ItemType Directory -Force $defaultModels | Out-Null
    Set-Content "$defaultModels\Qwen3-0.6B-Q8_0.gguf" 'model'
    Set-Raw-Path "%USERPROFILE%\bin;C:\x;$installDir"
    $removed = Uninstall
    Check 'uninstall_keeps_the_models_and_the_config' {
        $removed.Code -eq 0 -and -not (Test-Path $installDir) -and
        -not (Test-Path "$startMenu\IAMule.lnk") -and -not (Test-Path $uninstallKey) -and
        (Raw-Path) -eq '%USERPROFILE%\bin;C:\x' -and
        (Get-Item -LiteralPath $envKey).GetValueKind('Path') -eq 'ExpandString' -and
        (Test-Path "$defaultModels\Qwen3-0.6B-Q8_0.gguf") -and (Test-Path "$configDir\identity.key")
    }
    # No models next to the installer now: it must not adopt them again.
    Remove-Item -LiteralPath "$zip\models" -Recurse -Force
    $null = Install
    $purged = Uninstall @('-PurgeModels')
    Check 'uninstall_with_purge_removes_the_models' {
        $purged.Code -eq 0 -and -not (Test-Path "$defaultModels\Qwen3-0.6B-Q8_0.gguf") -and
        -not (Test-Path $installDir)
    }
    # The firewall rules are added by setup.exe itself (checked above) and taken out with
    # the program. -FirewallLog makes the uninstaller record its commands, so the real
    # firewall is never touched.
    $fwLog = Join-Path $root 'firewall.log'
    $fwResult = Join-Path $root 'setup result.txt'
    $marker = "$installDir\firewall.txt"
    function Fw-Lines { @(if (Test-Path -LiteralPath $fwLog) { [IO.File]::ReadAllLines($fwLog) }) }
    $plain = Install @('-ResultFile', $fwResult)
    Check 'the_installer_leaves_no_record_of_rules_it_did_not_add' { $plain.Code -eq 0 -and -not (Test-Path $marker) }
    Check 'an_installation_writes_its_outcome_to_the_result_file' { [IO.File]::ReadAllText($fwResult) -like 'ok *' }
    # What setup.exe leaves once the rules are in.
    Set-Content -LiteralPath $marker -Value 'IAMule'
    $null = Install
    Check 'a_reinstall_keeps_the_record_of_the_rules' { Test-Path $marker }
    $unruled = Uninstall @('-FirewallLog', $fwLog)
    Check 'uninstall_removes_the_firewall_rules' {
        $text = (Fw-Lines) -join "`n"
        $unruled.Code -eq 0 -and -not (Test-Path $installDir) -and
        $text.Contains("delete rule name=all program=`"$installDir\iamule.exe`"") -and -not $text.Contains('add rule')
    }
    Remove-Item -LiteralPath $fwLog
    $null = Install
    $null = Uninstall @('-FirewallLog', $fwLog)
    Check 'uninstall_without_rules_asks_for_nothing' { -not (Test-Path $fwLog) -and -not (Test-Path $installDir) }

    # -Firewall (the wizard, on a yes): the command of firewall.ps1 and the record of it.
    $ruled = Install @('-Firewall', '-FirewallLog', $fwLog, '-Steps')
    Check 'a_yes_to_the_firewall_adds_the_rules_of_firewall_ps1' {
        $ruled.Code -eq 0 -and (Test-Path $marker) -and $ruled.Text -match '##step firewall' -and
        ((Fw-Lines) -join "`n") -ceq (Get-FirewallCommand $installDir)
    }
    $null = Uninstall @('-FirewallLog', $fwLog)
    Remove-Item -LiteralPath $fwLog
    # Also a folder with spaces, an accent, a quote and `&`, which the command quotes.
    $odd = Join-Path $root "Jos$([char]0xE9)'s & co"
    $oddRun = Install @('-InstallDir', $odd, '-Firewall', '-FirewallLog', $fwLog)
    Check 'an_odd_folder_name_is_installed_and_quoted_in_its_rules' {
        $oddRun.Code -eq 0 -and (Test-Path -LiteralPath "$odd\iamule.exe") -and
        ((Fw-Lines) -join "`n").Contains("program=`"$odd\iamule.exe`"")
    }
    $null = Run-Script "$odd\uninstall.ps1" @('-FirewallLog', $fwLog)
    Remove-Item -LiteralPath $fwLog
    $percent = Join-Path $root '100% IAMule'
    $unasked = Install @('-InstallDir', $percent, '-Firewall', '-FirewallLog', $fwLog)
    Check 'a_folder_that_gets_no_rule_is_installed_all_the_same' {
        $unasked.Code -eq 0 -and (Test-Path -LiteralPath "$percent\iamule.exe") -and
        -not (Test-Path -LiteralPath "$percent\firewall.txt") -and -not (Test-Path $fwLog)
    }
    $null = Run-Script "$percent\uninstall.ps1"

    # What is not IAMule's stays, in any program folder.
    $null = Install
    New-Item -ItemType Directory -Force "$installDir\models" | Out-Null
    Set-Content "$installDir\models\mine.gguf" 'model'
    Set-Content "$installDir\notes.txt" 'mine'
    Set-Content "$installDir\iamule-cuda12.exe.part" 'half'
    $careful = Uninstall
    Check 'uninstall_removes_only_what_iamule_put_in_the_program_folder' {
        $careful.Code -eq 0 -and (Test-Path "$installDir\notes.txt") -and (Test-Path "$installDir\models\mine.gguf") -and
        @(Get-ChildItem -LiteralPath $installDir).Count -eq 2 -and -not (Test-Path $uninstallKey)
    }
    Remove-Item -LiteralPath $installDir -Recurse -Force

    $shared = Join-Path $root 'my tools'
    New-Item -ItemType Directory -Force $shared | Out-Null
    Set-Content "$shared\thesis.txt" 'mine'
    $beside_ = Install @('-InstallDir', $shared)
    $left = Run-Script "$shared\uninstall.ps1"
    Check 'a_folder_with_unrelated_files_is_taken_and_given_back' {
        $beside_.Code -eq 0 -and $left.Code -eq 0 -and (Test-Path "$shared\thesis.txt") -and
        @(Get-ChildItem -LiteralPath $shared).Count -eq 1
    }

    # Installing replaces cuda and ggml whole: never somebody else's.
    $foreign = Join-Path $root 'my documents'
    New-Item -ItemType Directory -Force "$foreign\ggml" | Out-Null
    Set-Content "$foreign\ggml\thesis.txt" 'mine'
    $refused = Install @('-InstallDir', $foreign, '-ResultFile', $fwResult)
    Check 'a_folder_with_another_ggml_is_refused_as_program_folder' {
        $refused.Code -ne 0 -and [IO.File]::ReadAllText($fwResult) -like 'failed: *ggml*' -and
        -not (Test-Path "$foreign\iamule.exe") -and (Test-Path "$foreign\ggml\thesis.txt")
    }
    $inside = Install @('-ModelsDir', "$installDir\models")
    Check 'a_models_folder_inside_the_program_folder_is_refused' {
        $inside.Code -ne 0 -and -not (Test-Path "$installDir\iamule.exe")
    }

    # What setup.exe asks: a code, and nothing installed.
    function Checked([string]$code, [string[]]$more) {
        $result = Join-Path $root 'check result.txt'
        $run = Install (@('-Check', '-ResultFile', $result) + $more)
        $status = if ($code -eq 'ok') { 0 } else { 1 }
        $run.Code -eq $status -and [IO.File]::ReadAllText($result) -eq $code -and $run.Text.Trim() -eq $code
    }
    $new = Join-Path $root 'checked'
    Check 'check_says_ok_and_installs_nothing' {
        (Checked 'ok' @('-InstallDir', $new, '-ModelsDir', "$new models")) -and -not (Test-Path -LiteralPath $new)
    }
    Check 'check_says_taken' { Checked 'taken ggml' @('-InstallDir', $foreign) }
    Check 'check_says_inside_program' {
        Checked 'inside-program' @('-InstallDir', $new, '-ModelsDir', "$new\models")
    }
    Check 'check_says_not_a_folder' { Checked 'not-a-folder' @('-InstallDir', "$foreign\ggml\thesis.txt") }

    # Start with Windows: turned on once, never put back after the person removes it.
    function Autostart { if (Test-Path -LiteralPath $runKey) { (Get-Item -LiteralPath $runKey).GetValue('IAMule', $null) } }
    $autoMarker = "$configDir\autostart-set"
    function Forget-Autostart {
        Remove-ItemProperty -LiteralPath $runKey -Name IAMule -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $autoMarker -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $installDir -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item "$zip\iamule-app.exe" -ErrorAction SilentlyContinue
    Forget-Autostart
    $null = Install
    Check 'without_the_app_nothing_starts_with_windows' { $null -eq (Autostart) -and -not (Test-Path $autoMarker) }
    Copy-Item $standIn "$zip\iamule-app.exe"
    $null = Install
    $expected = "`"$installDir\iamule-app.exe`" --background"
    Check 'the_first_installation_starts_the_app_with_windows_in_the_background' {
        (Autostart) -eq $expected -and (Test-Path $autoMarker)
    }
    Remove-ItemProperty -LiteralPath $runKey -Name IAMule
    $null = Install
    $null = Update
    Check 'what_the_person_removed_is_not_put_back' { $null -eq (Autostart) }
    $gone = Uninstall
    Check 'uninstall_forgets_that_it_was_turned_on' { $gone.Code -eq 0 -and -not (Test-Path $autoMarker) }
    $null = Install
    Check 'a_new_installation_turns_it_on_again' { (Autostart) -eq $expected }
    $gone = Uninstall
    Check 'uninstall_removes_the_autostart' { $gone.Code -eq 0 -and $null -eq (Autostart) }
    $null = Install @('-NoAutostart')
    Check 'told_not_to_it_does_not_start_with_windows' { $null -eq (Autostart) -and (Test-Path $autoMarker) }
    $null = Update
    Check 'an_update_keeps_that_no' { $null -eq (Autostart) }
    # An installation from before this existed: its first update turns it on.
    $null = Install
    Forget-Autostart
    $null = Update
    Check 'the_first_update_of_an_earlier_installation_turns_it_on' { (Autostart) -eq $expected }
    Forget-Autostart
    Set-ItemProperty -LiteralPath $uninstallKey -Name InstallLocation -Value 'C:\elsewhere'
    $null = Update
    Check 'updating_a_copy_that_is_not_the_installation_leaves_the_start_alone' {
        $null -eq (Autostart) -and -not (Test-Path $autoMarker)
    }
    Set-ItemProperty -LiteralPath $uninstallKey -Name InstallLocation -Value $installDir
    $null = Install
    $moved = Join-Path $root 'moved IAMule'
    $null = Install @('-InstallDir', $moved)
    Check 'the_start_follows_the_program_to_another_folder' { (Autostart) -eq "`"$moved\iamule-app.exe`" --background" }
    Remove-ItemProperty -LiteralPath $runKey -Name IAMule
    $gone = Uninstall
    Check 'the_uninstaller_of_a_folder_no_longer_in_use_does_not_forget_what_was_turned_off' {
        $gone.Code -ne 0 -and (Test-Path $autoMarker)
    }
    Check 'the_real_start_of_this_user_is_untouched' {
        (Get-Item -LiteralPath $realRun).GetValue('IAMule', $null) -eq $realAutostart
    }

    Write-Host "PASS: $checks checks"
} catch {
    if (-not $failed) { Write-Host "FAIL: unexpected error: $($_.Exception.Message)"; $failed = $true }
} finally {
    $env:LOCALAPPDATA = $saved.L; $env:APPDATA = $saved.A; $env:USERPROFILE = $saved.U; $env:Path = $saved.P
    Set-Location $env:TEMP
    Remove-Item -LiteralPath $keyRoot -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
}
if ($failed) { exit 1 }
