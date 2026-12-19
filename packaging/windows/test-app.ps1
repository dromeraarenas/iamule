# End-to-end test of the desktop app on Windows, with a real node and a real model.
# It works in a temp folder with its own identity and redirected APPDATA/LOCALAPPDATA:
# nothing of the user's is touched, and no process is ever stopped by name, only the
# PIDs this script saw the app start (or the one it started itself).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-app.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs
#
# `iamule.exe` must be beside `iamule-app.exe`. Writes `iamule-app-e2e.json` (the
# status of the API) and the screenshots in -OutDir. Exit code 0 only if every
# check says ok.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12,
    [double]$Scale = 1.0
)

$Tag = 'app-e2e'
. "$PSScriptRoot\e2e-common.ps1"

$ScaleSuffix = if ($Scale -eq 1.0) { '' } else { '-' + [int]([math]::Round($Scale * 100)) }

$before = Iamule-Pids

# 1. Opens without a console and starts the node and the API.
$proc = Start-App @('--start', '--page', 'network')
Start-Sleep -Seconds 5
Check 'the app is alive after 5 s' { Alive $proc.Id }
$windowTitleReady = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
Check 'the window is called IAMule' { $windowTitleReady }
$pair = $null
Check 'the registry has the two children, both alive' {
    $script:pair = (Read-Children).children
    $null -ne $script:pair -and (Alive $script:pair.node.pid) -and (Alive $script:pair.api.pid)
}
Check 'no console window for the children nor their own children' {
    $ids = @($pair.node.pid, $pair.api.pid)
    $ids += @($pair.node.pid, $pair.api.pid | ForEach-Object { Descendants $_ })
    $bad = @($ids | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue } | Where-Object { $_.MainWindowHandle -ne 0 })
    if ($bad.Count -gt 0) { "windows: " + ($bad | ForEach-Object { $_.ProcessName }) -join ',' } else { $true }
}
Check 'the executable is a window app (PE subsystem 2), not a console one' {
    $bytes = [IO.File]::ReadAllBytes($App)
    $pe = [BitConverter]::ToInt32($bytes, 0x3C)
    $subsystem = [BitConverter]::ToUInt16($bytes, $pe + 0x5C)
    if ($subsystem -eq 2) { $true } else { "subsystem $subsystem" }
}

# 2. Real data.
function Qwen-Model($s) {
    @($s.network) | Where-Object { $_.name -like 'Qwen3-4B-Q4_K_M*' } | Select-Object -First 1
}
$status = $null
Check 'the API answers with a status' {
    Wait-Until { $script:status = Api-Status; $null -ne $script:status } ($StartTimeoutMinutes * 60)
}
if ($status) {
    # The node needs a while to import the model and announce it.
    Wait-Until {
        $script:status = Api-Status
        # Ready by a node of someone else on the LAN is not enough: wait for this node's own
        # layers and its vote.
        $m = @($script:status.network) | Where-Object { $_.state -eq 'ready' }
        ($null -ne $m) -and @($script:status.nodes.local.layers).Count -gt 0 -and
            @($script:status.votes | Where-Object { $_.local }).Count -ge 1
    } 600 | Out-Null
    ($status | ConvertTo-Json -Depth 20) | Set-Content -Encoding UTF8 (Join-Path $OutDir 'iamule-app-e2e.json')
    Check 'the local node has a peer id' { $status.nodes.local.peer.Length -gt 0 }
    Check 'the network lists Qwen3-4B as ready with every layer' {
        $m = Qwen-Model $status
        $m -and $m.state -eq 'ready' -and $m.covered -eq 36 -and $m.layers -eq 36
    }
    Check 'the votes include this node' { @($status.votes | Where-Object { $_.local }).Count -ge 1 }
    $m = @($status.network) | Select-Object -First 1
    Write-Host ("tokens_per_second: {0}; layer_micros of the local node: {1}" -f $m.tokens_per_second, $status.nodes.local.layer_micros)
}

# 3. It really answers.
$body = '{"model":"iamule/auto","messages":[{"role":"user","content":"What is the capital of Spain? Answer with one word."}],"max_tokens":24}'
function Chat {
    Invoke-RestMethod -TimeoutSec 600 -Method Post -ContentType 'application/json' -Body $body "$API/v1/chat/completions"
}
# The body of a failed answer, to diagnose it.
function Error-Body($e) {
    if ($e.ErrorDetails.Message) { return $e.ErrorDetails.Message }
    try { (New-Object IO.StreamReader($e.Exception.Response.GetResponseStream())).ReadToEnd() } catch { '' }
}
$sw = [Diagnostics.Stopwatch]::StartNew()
$reply = $null
# Right after "ready" the node may still be rebalancing its layers (a 503 for a moment): retry.
for ($try = 1; $try -le 6 -and -not $reply; $try++) {
    try { $reply = Chat } catch {
        Write-Host "chat failed (try $try): $($_.Exception.Message) $(Error-Body $_)"
        Start-Sleep -Seconds 30
    }
}
$sw.Stop()
Check 'the chat answers Madrid' { $reply -and $reply.choices[0].message.content -match 'Madrid' }
if ($reply) {
    Write-Host ("chat: {0:N1} s, usage: {1}, answer: {2}" -f $sw.Elapsed.TotalSeconds, ($reply.usage | ConvertTo-Json -Compress), $reply.choices[0].message.content)
}

# 3b. After a few chats the node has measured its layers: the speed estimate must be a real
# number (> 0), never an empty one or "0 tok/s".
if ($reply) {
    $extraFailed = 0
    for ($i = 0; $i -lt 3; $i++) {
        try { Chat | Out-Null } catch { $extraFailed++; Write-Host "extra chat failed: $($_.Exception.Message) $(Error-Body $_)" }
    }
    Check 'every extra chat answered' { if ($extraFailed -eq 0) { $true } else { "$extraFailed of 3 failed" } }
    Wait-Until {
        $script:status = Api-Status
        $null -ne (Qwen-Model $script:status).tokens_per_second
    } 300 | Out-Null
    ($status | ConvertTo-Json -Depth 20) | Set-Content -Encoding UTF8 (Join-Path $OutDir 'iamule-app-e2e.json')
    $m = Qwen-Model $status
    Write-Host ("after the chats: tokens_per_second: {0}; layer_micros of the local node: {1}" -f $m.tokens_per_second, $status.nodes.local.layer_micros)
    Check 'after several chats the model shows a measured speed (tokens_per_second > 0)' {
        $m -and $null -ne $m.tokens_per_second -and [double]$m.tokens_per_second -gt 0
    }
}

# 4. Screenshots of both screens: the first app was told to open on Red; a second opens on Modelos.
Screenshot $proc.Id ("iamule-app-red$ScaleSuffix.png")

# 5. Closing leaves it in the tray; a second instance asks the first to show and ends.
$null = (Get-Process -Id $proc.Id).CloseMainWindow()
Start-Sleep -Seconds 3
Check 'closing the window leaves the app and the children alive' {
    (Alive $proc.Id) -and (Alive $pair.node.pid) -and (Alive $pair.api.pid)
}
$second = Start-App
Check 'a second instance ends by itself in less than 5 s' { Wait-Until { -not (Alive $second.Id) } 5 }
Check 'the first one and the children are still alive' {
    (Alive $proc.Id) -and (Alive $pair.node.pid) -and (Alive $pair.api.pid)
}
$family = @($pair.node.pid, $pair.api.pid) + @($pair.node.pid, $pair.api.pid | ForEach-Object { Descendants $_ })
Quit-App
Check 'quit stops the app and the children in less than 15 s' {
    Wait-Until { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 15
}
Check 'the registry keeps no children after a quit' { $null -eq (Read-Children).children }
Check 'no iamule process that was there before is gone (nodes of others are not touched)' {
    $now = Iamule-Pids
    $gone = @($before | Where-Object { $now -notcontains $_ })
    if ($gone.Count -eq 0) { $true } else { "gone: $gone" }
}

# 5b. The Models screen, with a fresh start of the node (the layers are known again after a while).
$modelsApp = Start-App @('--start', '--page', 'models')
$pair2 = $null
$null = Wait-Until { $script:pair2 = (Read-Children).children; $null -ne $script:pair2 } 30
$ready = Wait-Until {
    $s = Api-Status
    $s -and (@($s.network) | Where-Object { $_.state -eq 'ready' })
} 480
Check 'the second start of the node shows the model ready again' { $ready }
Screenshot $modelsApp.Id ("iamule-app-modelos$ScaleSuffix.png")
$family2 = @($pair2.node.pid, $pair2.api.pid) + @($pair2.node.pid, $pair2.api.pid | ForEach-Object { Descendants $_ })
Quit-App
Check 'the second quit stops everything too' {
    Wait-Until { -not (Alive $modelsApp.Id) -and -not ($family2 | Where-Object { Alive $_ }) } 15
}

# 6. Read-only: a node started by hand is only watched, and survives the app.
$manual = Start-Process -FilePath $Node -ArgumentList @('serve', '--no-internet', '--identity', $identity) -PassThru -WindowStyle Hidden
$null = Wait-Until { Test-Path ($identity -replace '\.key$', '.status.json') } 60
Start-Sleep -Seconds 12
$readOnly = Start-App @('--no-start')
Start-Sleep -Seconds 6
Check 'a node of someone else leaves the registry without children' { $null -eq (Read-Children).children }
Screenshot $readOnly.Id 'iamule-app-lectura.png'
Quit-App
Check 'the app quit' { Wait-Until { -not (Alive $readOnly.Id) } 15 }
Check 'the node started by hand is still alive' { Alive $manual.Id }
Stop-Process -Id $manual.Id -ErrorAction SilentlyContinue
$null = Wait-Until { -not (Alive $manual.Id) } 15

# 7. Themes.
foreach ($theme in 'light', 'system') {
    Set-Content -Path (Join-Path $tmp 'iamule-app-theme.txt') -Value $theme
    $themed = Start-App @('--no-start')
    Start-Sleep -Seconds 4
    Screenshot $themed.Id "iamule-app-$theme.png"
    Quit-App
    Check "the $theme theme opens and closes" { Wait-Until { -not (Alive $themed.Id) } 15 }
}

Set-Location $env:TEMP
if ($failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
