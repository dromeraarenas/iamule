# End-to-end test of the update (#175) on Windows, with a signed test release served from a
# local server. It builds an app that trusts a throwaway key and that server (both fixed
# when compiling, in target-e2e-update), installs it in a temp folder and checks that:
#   - with "Check for updates" off the app makes no request at all;
#   - a release whose SHA256SUMS.sig is not valid is refused, says why and changes nothing;
#   - a signed release is downloaded and verified, the app and its node stop, the installer
#     replaces the program in update mode and opens the app again, which says so.
# The real installation and configuration are never touched: APPDATA, LOCALAPPDATA, TEMP and
# the registry roots point at the temp folder, and what is installed there is compared before
# and after.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\test-update.ps1 [-OutDir <folder>]
#
# Needs minisign 2 (winget install jedisct1.minisign), Python 3 for the server, and
# target\release\iamule.exe and iamule-app.exe (cargo build --release): they are the
# "new" release. Exit code 0 only if every check says ok.
param(
    [string]$OutDir = $PWD.Path,
    [string]$Minisign = '',
    # Installations of the person's own, compared before and after (never written).
    [string[]]$RealInstall = @(Join-Path $env:LOCALAPPDATA 'Programs\IAMule')
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$release = Join-Path $repo 'target\release'
# What the real installation and configuration look like now, before APPDATA is redirected.
$realDirs = @($RealInstall) + @(Join-Path $env:APPDATA 'iamule') | Where-Object { Test-Path -LiteralPath $_ }
function Snapshot([string[]]$dirs) {
    @($dirs | ForEach-Object { Get-ChildItem -LiteralPath $_ -Recurse -File -ErrorAction SilentlyContinue } |
        # What a node of the person's own, if one runs, keeps writing.
        Where-Object { $_.Extension -notin '.log', '.json', '.status', '.nodes', '.peers' } |
        ForEach-Object { "$($_.FullName)|$($_.Length)|$($_.LastWriteTimeUtc.Ticks)" } | Sort-Object)
}
$realBefore = Snapshot $realDirs

$App = Join-Path $release 'iamule-app.exe'
$Tag = 'update-e2e'
$Models = Join-Path $env:TEMP "iamule-update-e2e-models-$PID"
New-Item -ItemType Directory -Force $Models | Out-Null
. "$PSScriptRoot\e2e-common.ps1"
$othersBefore = Iamule-Pids
$env:TEMP = "$tmp\temp"; $env:TMP = "$tmp\temp"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null

# Settings is taller than the window and UI Automation only sees what is on screen.
$uiFindOnScreen = ${function:Ui-Find}
function Ui-Find([string]$name) {
    $element = & $uiFindOnScreen $name
    if ($element) { return $element }
    foreach ($clicks in @(-5, -5, -5, -5, 20)) {
        Ui-Wheel $clicks
        $element = & $uiFindOnScreen $name
        if ($element) { return $element }
    }
    $null
}

if (-not $Minisign) {
    $found = Get-Command minisign -ErrorAction SilentlyContinue
    if ($found) { $Minisign = $found.Source } else {
        $Minisign = Get-ChildItem -LiteralPath (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages') -Directory -Filter 'jedisct1.minisign*' -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName 'minisign-win64\x86_64\minisign.exe' } | Where-Object { Test-Path $_ } | Select-Object -First 1
    }
}
# LOCALAPPDATA is the temp one by now: look in the real one too.
if (-not $Minisign) {
    $Minisign = Get-ChildItem -Path "$env:USERPROFILE\AppData\Local\Microsoft\WinGet\Packages\jedisct1.minisign*\minisign-win64\x86_64\minisign.exe" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Minisign) { Write-Host 'FAIL: minisign 2 not found'; exit 1 }

$server = $null
$appNow = $null
$keyRoot = "HKCU:\Software\IAMuleTest-update-$PID"
try {
    # 1. Two throwaway key pairs: the one the test app trusts, and another one.
    $keys = Join-Path $tmp 'keys'
    New-Item -ItemType Directory -Force $keys | Out-Null
    foreach ($name in 'good', 'other') {
        & $Minisign -G -W -p "$keys\$name.pub" -s "$keys\$name.key" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "minisign -G failed" }
    }
    $publicKey = (Get-Content "$keys\good.pub")[1].Trim()

    # 2. The test app: the server and the key fixed when compiling, in its own target folder.
    $port = Get-FreePort
    $origin = "http://127.0.0.1:$port"
    $env:IAMULE_UPDATE_TEST_ORIGIN = $origin
    $env:IAMULE_UPDATE_TEST_KEY = $publicKey
    Push-Location $repo
    & cargo build --release -p iamule-desktop --features update-test --target-dir (Join-Path $repo 'target-e2e-update') 2>&1 | Select-Object -Last 2 | Write-Host
    $built = $LASTEXITCODE
    Pop-Location
    Remove-Item Env:IAMULE_UPDATE_TEST_ORIGIN, Env:IAMULE_UPDATE_TEST_KEY
    if ($built -ne 0) { throw 'the test app did not build' }
    $testApp = Join-Path $repo 'target-e2e-update\release\iamule-app.exe'

    # 3. "Installed" version: the test app and the node, by install.ps1 with test roots.
    $installDir = Join-Path $tmp 'Programs\IAMule'
    $first = Join-Path $tmp 'first'
    New-Item -ItemType Directory -Force $first | Out-Null
    Copy-Item (Join-Path $release 'iamule.exe') $first
    Copy-Item $testApp (Join-Path $first 'iamule-app.exe')
    foreach ($f in 'install.ps1', 'uninstall.ps1') { Copy-Item (Join-Path $PSScriptRoot $f) $first }
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$first\install.ps1" -InstallDir $installDir `
        -EnvKey "$keyRoot\Environment" -UninstallKey "$keyRoot\Uninstall" -StartMenuDir "$tmp\StartMenu" -NoLaunch | Out-Null
    $App = Join-Path $installDir 'iamule-app.exe'
    Check 'the_test_app_is_installed_in_the_temp_folder' { Test-Path $App }
    $installedHash = (Get-FileHash $App).Hash

    # 4. The release v0.12.1 on the local server: what GitHub's API and downloads would give.
    $srv = Join-Path $tmp 'server'
    $download = Join-Path $srv 'dromeraarenas\iamule\releases\download\v0.12.1'
    $api = Join-Path $srv 'repos\dromeraarenas\iamule\releases'
    New-Item -ItemType Directory -Force $download, $api | Out-Null
    [IO.File]::WriteAllText("$api\latest", '{"tag_name":"v0.12.1","draft":false,"prerelease":false}')
    $content = Join-Path $tmp 'release'
    New-Item -ItemType Directory -Force $content | Out-Null
    Copy-Item (Join-Path $release 'iamule.exe'), (Join-Path $release 'iamule-app.exe') $content
    foreach ($f in 'install.cmd', 'install.ps1', 'uninstall.ps1') { Copy-Item (Join-Path $PSScriptRoot $f) $content }
    $zipName = 'iamule-0.12.1-windows-x64.zip'
    $newHash = (Get-FileHash (Join-Path $release 'iamule-app.exe')).Hash
    $sums = "$download\SHA256SUMS"
    # The release archive, and its line in SHA256SUMS.
    function Publish {
        Remove-Item -LiteralPath "$download\$zipName" -Force -ErrorAction SilentlyContinue
        & tar.exe -a -c -f "$download\$zipName" -C $content iamule.exe iamule-app.exe install.cmd install.ps1 uninstall.ps1
        [IO.File]::WriteAllText($sums, ('{0}  {1}' -f (Get-FileHash "$download\$zipName").Hash.ToLower(), $zipName) + "`n")
    }
    Publish
    # As sign-release.ps1 signs: the trusted comment names the tag.
    function Sign([string]$key, [string]$comment = 'IAMule v0.12.1 SHA256SUMS') {
        & $Minisign -S -s "$keys\$key.key" -m $sums -x "$download\SHA256SUMS.sig" -t $comment | Out-Null
    }
    function Zip-Requests { @(Requests | Where-Object { $_ -match [regex]::Escape($zipName) }).Count }

    # The server logs every request: that is how "no request" is checked.
    $serverLog = Join-Path $tmp 'server.log'
    $server = Start-Process -FilePath python -ArgumentList '-I', '-m', 'http.server', "$port", '--bind', '127.0.0.1', '--directory', "`"$srv`"" `
        -RedirectStandardError $serverLog -RedirectStandardOutput "$tmp\server.out" -WindowStyle Hidden -PassThru
    if (-not (Wait-Until { try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "$origin/repos/dromeraarenas/iamule/releases/latest").StatusCode -eq 200 } catch { $false } } 20)) {
        throw 'the local server did not start'
    }
    function Requests { @(Get-Content $serverLog -ErrorAction SilentlyContinue | Where-Object { $_ -match '"GET ' }) }
    $config = Join-Path $env:APPDATA 'iamule'
    New-Item -ItemType Directory -Force $config | Out-Null
    # The node joins without serving: no model is loaded or downloaded.
    Set-Content "$config\iamule-ui-share.txt" 'off'
    function Open-App([string[]]$more = @()) { Start-Process -FilePath $App -ArgumentList $more -PassThru }
    function Close-App { & $App --quit; Wait-Until { -not (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) } 30 | Out-Null }

    # 5. Switch off: no request at all.
    Set-Content "$config\iamule-app-updates.txt" 'off'
    $before = (Requests).Count
    $proc = Open-App @('--page', 'settings')
    Start-Sleep -Seconds 15
    Check 'with_the_switch_off_the_app_makes_no_request' { (Requests).Count -eq $before }
    Check 'with_the_switch_off_no_update_is_offered' { -not (Ui-Has 'Actualizar a 0.12.1') }
    Close-App

    # 6. Switch on, bad signature: refused, nothing changes.
    Set-Content "$config\iamule-app-updates.txt" 'on'
    Sign 'other'
    $proc = Open-App @('--page', 'settings')
    Check 'the_app_asks_github_and_offers_the_release' { Wait-Until { Ui-Has 'Actualizar a 0.12.1' } 30 }
    Check 'only_the_urls_the_app_builds_are_asked' {
        $paths = @(Requests | ForEach-Object { if ($_ -match '"GET (\S+) ') { $Matches[1] } })
        $paths.Count -ge 1 -and @($paths | Where-Object { $_ -ne '/repos/dromeraarenas/iamule/releases/latest' }).Count -eq 0
    }
    Ui-Invoke 'Actualizar a 0.12.1' | Out-Null
    Check 'the_update_asks_for_confirmation' { Wait-Until { Ui-Has 'Actualizar' } 10 }
    Ui-Invoke 'Actualizar' | Out-Null
    $refusal = 'No se ha actualizado: la firma de la versión no es válida'
    Check 'a_bad_signature_is_refused_and_said' { Wait-Until { Ui-Has $refusal } 60 }
    Screenshot $proc.Id '175-bad-signature.png'
    Check 'a_bad_signature_downloads_no_archive' { @(Requests | Where-Object { $_ -match [regex]::Escape($zipName) }).Count -eq 0 }
    Check 'a_bad_signature_changes_nothing' {
        (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) -and (Get-FileHash $App).Hash -eq $installedHash
    }
    Close-App

    # 6b. The right key, but signed for another release (a release candidate has the same
    # archive names): refused the same way.
    Sign 'good' 'IAMule v0.12.1-rc1 SHA256SUMS'
    $proc = Open-App @('--page', 'settings')
    Wait-Until { Ui-Has 'Actualizar a 0.12.1' } 30 | Out-Null
    Ui-Invoke 'Actualizar a 0.12.1' | Out-Null
    Wait-Until { Ui-Has 'Actualizar' } 10 | Out-Null
    Ui-Invoke 'Actualizar' | Out-Null
    Check 'a_signature_of_another_release_is_refused' { Wait-Until { Ui-Has $refusal } 60 }
    Check 'it_downloads_no_archive_either' { (Zip-Requests) -eq 0 }
    Close-App

    # 6c. A signed release whose installer cannot run (here a script that does not parse,
    # as a policy that forbids scripts would leave it): the app does not quit, says so,
    # and nothing changes.
    $goodScript = Get-Content -Raw (Join-Path $content 'install.ps1')
    Set-Content (Join-Path $content 'install.ps1') 'function {'
    Publish
    Sign 'good'
    $proc = Open-App @('--page', 'settings')
    Wait-Until { Ui-Has 'Actualizar a 0.12.1' } 30 | Out-Null
    Ui-Invoke 'Actualizar a 0.12.1' | Out-Null
    Wait-Until { Ui-Has 'Actualizar' } 10 | Out-Null
    Ui-Invoke 'Actualizar' | Out-Null
    Check 'an_installer_that_cannot_run_leaves_the_app_open_and_says_so' {
        Wait-Until { Ui-Has 'No se ha actualizado: no se ha podido iniciar el instalador' } 90
    }
    Screenshot $proc.Id '175-installer-blocked.png'
    Check 'a_blocked_installer_changes_nothing' {
        (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) -and (Get-FileHash $App).Hash -eq $installedHash
    }
    Close-App
    [IO.File]::WriteAllText((Join-Path $content 'install.ps1'), $goodScript)
    Publish
    $zipBefore = Zip-Requests

    # 7. Signed release: download, verify, stop, install, reopen.
    Sign 'good'
    $proc = Open-App @('--page', 'settings')
    Check 'the_release_is_offered_again' { Wait-Until { Ui-Has 'Actualizar a 0.12.1' } 30 }
    $childrenFile = Join-Path $config 'iamule-children.json'
    Wait-Until { Test-Path $childrenFile } 60 | Out-Null
    $node = $null
    if (Test-Path $childrenFile) { $node = [int](Get-Content $childrenFile -Raw | ConvertFrom-Json).children.node.pid }
    Check 'the_node_runs_before_the_update' { $node -and (Alive $node) }
    $oldApp = $proc.Id
    Ui-Invoke 'Actualizar a 0.12.1' | Out-Null
    Wait-Until { Ui-Has 'Actualizar' } 10 | Out-Null
    Ui-Invoke 'Actualizar' | Out-Null
    Check 'the_app_quits_to_install' { Wait-Until { -not (Alive $oldApp) } 120 }
    Check 'its_node_stops_with_it' { -not $node -or (Wait-Until { -not (Alive $node) } 30) }
    Check 'the_installer_replaces_the_program' { Wait-Until { (Test-Path $App) -and ((Get-FileHash $App -ErrorAction SilentlyContinue).Hash -eq $newHash) } 120 }
    $appNow = $null
    Check 'the_installer_opens_the_app_again' {
        Wait-Until {
            $script:appNow = Get-Process -Name 'iamule-app' -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $App } | Select-Object -First 1
            $null -ne $script:appNow
        } 60
    }
    if ($appNow) {
        $proc = $appNow
        Start-Sleep -Seconds 3
        # Settings shows how the last update went (this test's "new" build reports this version).
        Ui-Invoke 'Ajustes' | Out-Null
        $said = 'IAMule se ha actualizado a ' + (((& (Join-Path $installDir 'iamule.exe') --version) -join ' ') -replace '^\s*iamule\s*', '' -replace '\s*\(.*\)\s*$', '').Trim() + '.'
        Check 'the_reopened_app_says_it_was_updated' { Wait-Until { Ui-Has $said } 20 }
        Screenshot $proc.Id '175-updated.png'
        Check 'the_signed_archive_was_downloaded' { (Zip-Requests) -eq $zipBefore + 1 }
        Check 'the_update_leaves_no_old_files_behind' { @(Get-ChildItem -LiteralPath $installDir -Filter '*.old').Count -eq 0 }
        Close-App
    }
    $realChanged = @(Compare-Object $realBefore (Snapshot $realDirs) | ForEach-Object { $_.InputObject })
    Check 'the_real_installation_and_configuration_are_untouched' { $realChanged.Count -eq 0 }
    $realChanged | ForEach-Object { Write-Host "  changed: $_" }
    Check 'no_other_iamule_process_was_touched' {
        $now = Iamule-Pids
        @($othersBefore | Where-Object { $now -notcontains $_ }).Count -eq 0
    }
} catch {
    Fail 'unexpected error' $_.Exception.Message
} finally {
    if ($appNow -and (Get-Process -Id $appNow.Id -ErrorAction SilentlyContinue)) { & $App --quit }
    if ($server) { Stop-Process -Id $server.Id -ErrorAction SilentlyContinue }
    Set-Location $env:SystemRoot
    Remove-Item -LiteralPath $keyRoot -Recurse -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $Models -Recurse -Force -ErrorAction SilentlyContinue
}
if ($failed) { Write-Host 'FAIL'; exit 1 }
Write-Host 'PASS'
