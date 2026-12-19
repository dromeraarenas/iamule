# End-to-end test of the Home screen of the desktop app on Windows, with a real node and a
# real model: the chat, the agents with their state and the internet switch. Same rules as
# test-app.ps1: a temp folder with its own identity and redirected APPDATA/LOCALAPPDATA,
# nothing of the user's touched, processes stopped only by PIDs this script saw start.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-home.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs
#
# `iamule.exe` must be beside `iamule-app.exe`. Exit code 0 only if every check says ok;
# 2 if there is not enough free RAM. The UI Automation steps are a probe: if the first one fails the
# script says what stays pending instead of passing the rest.
#
# Keep the UTF-8 BOM of this file: without it Windows PowerShell 5.1 reads the script as
# ANSI and non-ASCII needle strings (e.g. 'Conexión') turn into mojibake that UIA never finds.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'home-e2e'
. "$PSScriptRoot\e2e-common.ps1"

$question = 'What is the capital of Spain? Answer with one word.'
$title = $question.Substring(0, 40)
$chats = Join-Path $tmp 'iamule-chats'
$modeFile = Join-Path $tmp 'iamule-ui-mode.txt'

function Call([string]$method, [string]$path, [string]$json = '', [hashtable]$headers = @{}) {
    $request = @{ UseBasicParsing = $true; Uri = "$API$path"; Method = $method; TimeoutSec = 1800; Headers = $headers }
    if ($json) { $request.Body = $json; $request.ContentType = 'application/json' }
    try { $r = Invoke-WebRequest @request; $code = [int]$r.StatusCode; $text = $r.Content }
    catch {
        $response = $_.Exception.Response
        if (-not $response) { return @{ code = 0; body = $null } }
        $code = [int]$response.StatusCode; $text = $_.ErrorDetails.Message
    }
    $body = $null
    try { $body = $text | ConvertFrom-Json } catch { }
    @{ code = $code; body = $body }
}
function Command-Line([int]$id) { (Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue).CommandLine }
function Child-Pids { $c = (Read-Children).children; if ($c) { @([int]$c.node.pid, [int]$c.api.pid) } else { @() } }
function Same-Pids($a, $b) { (@($a) -join ',') -eq (@($b) -join ',') }

$before = Iamule-Pids
# Wait up to 30 minutes for enough free RAM to hold Qwen3-4B in memory.
$deadline = (Get-Date).AddMinutes(30)
while ($true) {
    $freeGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
    if ($freeGb -ge 6) { break }
    if ((Get-Date) -ge $deadline) {
        Write-Host "Only $freeGb GB of RAM is free (need at least 6 GB for the model)."
        Write-Host 'PENDING: run again with at least 6 GB of RAM free.'
        exit 2
    }
    Start-Sleep -Seconds 30
}

# 1. Opens on Home (the probe of UI Automation).
$proc = Start-App @('--start')
Start-Sleep -Seconds 5
$windowTitleReady = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
Check 'the window is called IAMule' { $windowTitleReady }
$probe = Wait-Until { (Ui-Has '+ Nuevo chat') -and (Ui-Has '+ Agente') } 60
Check 'the app opens on Home: "+ Nuevo chat" and "+ Agente" are there' { $probe }

# 2. The model is ready with every layer.
$pair = $null
$null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
Check 'Qwen3-4B is ready with 36/36 layers' {
    Wait-Until {
        $s = Api-Status
        $m = if ($s) { @($s.network) | Where-Object { $_.name -like 'Qwen3-4B-Q4_K_M*' -and $_.state -eq 'ready' } }
        ($null -ne $m) -and ($m.covered -eq 36) -and @($s.nodes.local.layers).Count -gt 0
    } ($StartTimeoutMinutes * 60)
}

# 3. The node started in Local.
Check 'the node runs with --no-internet' { (Command-Line $pair.node.pid) -match '--no-internet' }

# 4. The chat through the code of the app.
$cargo = (Get-Command cargo.exe -CommandType Application | Select-Object -First 1).Source
$target = Split-Path (Split-Path $App)
Push-Location $repo
$realOut = & $cargo test --release -p iamule-desktop --test chat_real --target-dir $target -- --ignored --test-threads=1 --nocapture 2>&1 | ForEach-Object { "$_" }
$realExit = $LASTEXITCODE
Pop-Location
Set-Location $tmp
$realOut | ForEach-Object { Write-Host $_ }
Check 'chat_real streams Madrid and Paris, keeps the cache and the history (exit 0)' { $realExit -eq 0 }

# 5. The chat through the window.
Check 'the question is typed and sent from the window' {
    (Ui-SetValue 'Mensaje' $question) -and (Ui-Invoke 'Enviar')
}
$swWindow = [Diagnostics.Stopwatch]::StartNew()
$chatFile = $null
$null = Wait-Until {
    $files = @(Get-ChildItem $chats -Filter '*.json' -ErrorAction SilentlyContinue)
    foreach ($f in $files) {
        $c = Get-Content $f.FullName -Raw | ConvertFrom-Json
        if (@($c.messages | Where-Object { $_.role -eq 'assistant' -and $_.content -match 'Madrid' }).Count -gt 0) { $script:chatFile = $f.FullName; return $true }
    }
    $false
} 600
Check 'the answer reaches the chat file with Madrid' { $null -ne $chatFile }
Write-Host ("window chat: {0:N1} s from sending to the saved answer" -f $swWindow.Elapsed.TotalSeconds)
if ($chatFile) {
    $saved = Get-Content $chatFile -Raw | ConvertFrom-Json
    Check 'the file has 2 messages, the answer names its model and nothing of <think>' {
        @($saved.messages).Count -eq 2 -and $saved.messages[1].model.Length -gt 0 -and ((Get-Content $chatFile -Raw) -notmatch '<think>')
    }
}

# 6. The chat of the app is not an agent.
Check 'the chat of the app is not an agent: no unknown, no activity, nothing on disk' {
    $list = (Call 'GET' '/api/agents').body
    $log = (Call 'GET' '/api/agents/activity').body
    $file = $identity -replace '\.key$', '.activity'
    $leak = if (Test-Path $file) { @(Select-String -Path $file -Pattern 'capital of Spain' -SimpleMatch).Count } else { 0 }
    @($list.unknown).Count -eq 0 -and @($log.entries).Count -eq 0 -and $leak -eq 0
}

# 7. Screenshot of Home.
Screenshot $proc.Id 'iamule-app-inicio.png'

# 8. An agent with its state.
$created = Call 'POST' '/api/agents' '{"name":"e2e"}'
$key = if ($created.body) { $created.body.key } else { '' }
Check 'the agent "e2e" gets a key' { $key -match '^iam-e2e-[0-9a-f]{32}$' }
$job = Start-Job -ArgumentList $key, $tmp, $env:IAMULE_API_ADDR -ScriptBlock {
    param($key, $tmp, $apiAddr)
    $body = '{"model":"iamule/auto","max_tokens":400,"messages":[{"role":"user","content":"Write a long story about a mule that crosses Spain."}]}'
    try { Invoke-RestMethod -TimeoutSec 900 -Method Post -ContentType 'application/json' -Headers @{ Authorization = "Bearer $key" } -Body $body "http://$apiAddr/v1/chat/completions" | Out-Null }
    catch { "$_" | Out-File (Join-Path $tmp 'e2e-agent-job-error.txt') }
}
$seenBusy = $false; $seenAnswering = $false; $shot = $false
$end = (Get-Date).AddSeconds(600)
while ($job.State -eq 'Running' -and (Get-Date) -lt $end) {
    $agent = @((Call 'GET' '/api/agents').body.agents) | Where-Object { $_.id -eq 'e2e' }
    if ($agent -and $agent.busy) {
        $seenBusy = $true
        if ($agent.busy.answering) { $seenAnswering = $true }
        if (-not $shot) {
            $shot = $true
            $null = Wait-Until { Ui-Invoke 'e2e' } 30
            Check 'selecting the agent shows its detail' { Wait-Until { Ui-Has 'Conexión' } 30 }
            Screenshot $proc.Id 'iamule-app-inicio-agente.png'
        }
    }
    Start-Sleep -Milliseconds 500
}
Check 'the API said busy for the agent e2e while the request ran' { $seenBusy }
Write-Host "busy seen: $seenBusy, answering seen: $seenAnswering; job state after the poll: $($job.State)"
$jobError = Join-Path $tmp 'e2e-agent-job-error.txt'
if (Test-Path $jobError) { Write-Host ("agent job error: " + (Get-Content $jobError -Raw).Trim()) }
$null = Wait-Job $job -Timeout 900
# The request must be over before the check: finished, or the client gone with the
# job (the server drops what was in flight either way).
Remove-Job $job -Force -ErrorAction SilentlyContinue
Check 'when the request ends busy is null again' {
    Wait-Until { $a = @((Call 'GET' '/api/agents').body.agents) | Where-Object { $_.id -eq 'e2e' }; $null -eq $a.busy } 120
}

# 9. The switch asks before connecting, and cancelling changes nothing.
$pids0 = Child-Pids
Write-Host ('switch found: {0}, enabled: {1}' -f (Ui-Has 'Conectar a internet'), ((Ui-Find 'Conectar a internet').Current.IsEnabled))
Check 'the switch opens a dialog with Conectar and Cancelar, and no "Solo local"' {
    (Wait-Until { Ui-Invoke 'Conectar a internet' } 30) -and (Wait-Until { Ui-Has 'Conectar' } 30) -and -not (Ui-Has 'Solo local')
}
Check 'nothing changed before the yes: same PIDs and the mode file does not say internet' {
    $mode = if (Test-Path $modeFile) { (Get-Content $modeFile -Raw).Trim() } else { 'local' }
    (Same-Pids $pids0 (Child-Pids)) -and $mode -ne 'internet'
}
Ui-Invoke 'Cancelar' | Out-Null
Start-Sleep -Seconds 2
Check 'after cancelling it is still Local with the same PIDs' {
    $mode = if (Test-Path $modeFile) { (Get-Content $modeFile -Raw).Trim() } else { 'local' }
    (Same-Pids $pids0 (Child-Pids)) -and $mode -ne 'internet' -and -not (Ui-Has 'Conectar')
}

# 10. Yes: Internet, the children restart.
$swRestart = [Diagnostics.Stopwatch]::StartNew()
$null = Wait-Until { Ui-Invoke 'Conectar a internet' } 30
$null = Wait-Until { Ui-Has 'Conectar' } 30
Ui-Invoke 'Conectar' | Out-Null
$restarted = Wait-Until { $now = Child-Pids; $now.Count -eq 2 -and -not (Same-Pids $pids0 $now) -and ($now | ForEach-Object { Alive $_ }) -notcontains $false } 600
Write-Host ("restart to Internet: {0:N1} s" -f $swRestart.Elapsed.TotalSeconds)
Check 'the children restarted with new PIDs' { $restarted }
$pids1 = Child-Pids
Check 'the new node runs without --no-internet' { (Command-Line $pids1[0]) -notmatch '--no-internet' }
Check 'the mode file says internet' { (Get-Content $modeFile -Raw).Trim() -eq 'internet' }
Check 'the old PIDs are gone' { Wait-Until { -not ($pids0 | Where-Object { Alive $_ }) } 30 }
Screenshot $proc.Id 'iamule-app-inicio-internet.png'

# 11. Back to Local at once, without asking.
$swBack = [Diagnostics.Stopwatch]::StartNew()
$null = Wait-Until { Ui-Invoke 'Conectar a internet' } 30
Start-Sleep -Seconds 1
Check 'turning it off shows no dialog' { -not (Ui-Has 'Conectar') }
$back = Wait-Until { $now = Child-Pids; $now.Count -eq 2 -and -not (Same-Pids $pids1 $now) } 600
Write-Host ("restart to Local: {0:N1} s" -f $swBack.Elapsed.TotalSeconds)
Check 'the children restarted again' { $back }
Check 'the node runs with --no-internet again' { (Command-Line (Child-Pids)[0]) -match '--no-internet' }
Check 'the mode file says local' { (Get-Content $modeFile -Raw).Trim() -eq 'local' }

# 12. The history survives a restart of the app.
$family = @($pair.node.pid, $pair.api.pid) + (Child-Pids) + @(Child-Pids | ForEach-Object { Descendants $_ })
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) } 30
$null = Wait-Until { -not ((Child-Pids) | Where-Object { Alive $_ }) } 30
$proc = Start-App @('--start')
Check 'the chat of before is still in the list' { Wait-Until { Ui-Has $title } 60 }

# 13. Quit.
$family = @(Child-Pids) + @(Child-Pids | ForEach-Object { Descendants $_ })
Quit-App
Check 'quit stops the app and the children in less than 30 s' {
    Wait-Until { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 30
}
Check 'the registry keeps no children' { $null -eq (Read-Children).children }
Check 'no iamule process that was there before is gone' {
    $now = Iamule-Pids
    $gone = @($before | Where-Object { $now -notcontains $_ })
    if ($gone.Count -eq 0) { $true } else { "gone: $gone" }
}

Set-Location $env:TEMP
if ($failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
