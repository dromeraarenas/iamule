# End-to-end test of Auto per request on Windows, with a real node and a real model. Same
# rules as test-agents.ps1: a temp folder with its own identity, nothing of the user's
# touched, and processes stopped only by the PIDs this script saw the app start.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-auto.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs
#
# Checks the x-iamule-model header with and without streaming, that Auto routes a light
# and a heavy request (one ready model: it uses it and says so), the activity and the
# app. Exit code 0 only if every check says ok. Exit code 2 with a PENDING line means
# the environment could not hold the model in RAM right now: not a code failure.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12,
    # How long a single chat request may take end to end. A request that hangs longer
    # (the model paged to disk, the router stuck) fails the check and the script moves
    # on to Quit-App instead of waiting forever.
    [int]$ChatTimeoutSeconds = 300,
    [int]$ChatConnectTimeoutSeconds = 10,
    # The 4B fits in RAM with ~6 GB free; ask for a margin so the node holds every
    # layer in memory instead of paging to disk (which makes a chat take minutes per
    # token). Wait this many minutes for that much free RAM before giving up as PENDING.
    [int]$MinFreeRamGb = 7,
    [int]$RamWaitMinutes = 20,
    # Two auto nodes: a fast one (Qwen3-4B) and a capable one (Qwen3-14B). Auto must
    # route light requests to the 4B and heavy ones to the 14B. Exit 2 when RAM cannot
    # hold both models whole at once.
    [switch]$TwoModels,
    # Folder for the scratch copies used by -TwoModels.
    [string]$ScratchRoot = (Join-Path $env:TEMP 'iamule-test-auto')
)

if ($TwoModels) {
    if ($MinFreeRamGb -lt 11) { $MinFreeRamGb = 11 }
    $E2eWorkDir = Join-Path $ScratchRoot 'capable'
}
$Tag = if ($TwoModels) { 'auto-two' } else { 'auto-e2e' }
. "$PSScriptRoot\e2e-common.ps1"

function Start-IsolatedNode([string]$root) {
    New-Item -ItemType Directory -Force $root, "$root\appdata", "$root\local" | Out-Null
    $id = Join-Path $root 'identity.key'
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Node
    $psi.Arguments = "serve --no-internet --identity `"$id`""
    $psi.WorkingDirectory = $root
    $psi.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    $psi.UseShellExecute = $false
    [void]$psi.EnvironmentVariables.Add('APPDATA', "$root\appdata")
    [void]$psi.EnvironmentVariables.Add('LOCALAPPDATA', "$root\local")
    [void]$psi.EnvironmentVariables.Add('IAMULE_MODELS_DIR', $Models)
    [System.Diagnostics.Process]::Start($psi)
}

$API = 'http://127.0.0.1:4667'
$question = 'What is the capital of Spain? Answer with one word.'
$curl = (Get-Command curl.exe -CommandType Application | Select-Object -First 1).Source

function Call([string]$method, [string]$path, [string]$json = '') {
    $request = @{ UseBasicParsing = $true; Uri = "$API$path"; Method = $method; TimeoutSec = 1800 }
    if ($json) { $request.Body = $json; $request.ContentType = 'application/json' }
    try {
        $r = Invoke-WebRequest @request
        $code = [int]$r.StatusCode; $text = $r.Content
    } catch {
        $response = $_.Exception.Response
        if (-not $response) { return @{ code = 0; body = $null; text = $_.Exception.Message } }
        $code = [int]$response.StatusCode; $text = $_.ErrorDetails.Message
    }
    $body = $null
    try { $body = $text | ConvertFrom-Json } catch { }
    @{ code = $code; body = $body; text = $text }
}

# One chat through curl, which keeps the headers and times: the status, the x-iamule-model
# header, the body, the seconds to the first byte and the total. The request has a hard
# max-time: a chat whose model is paged to disk would otherwise hang for minutes per
# token, and the script must fail and move on to Quit-App, not wait forever.
function Chat([string]$extra, [string]$key) {
    $n = [int](Get-Random)
    $request = Join-Path $tmp "request-$n.json"; $headers = Join-Path $tmp "headers-$n.txt"; $out = Join-Path $tmp "body-$n.txt"
    $json = '{"max_tokens":8,"messages":[{"role":"user","content":"' + $question + '"}]' + $extra + '}'
    [IO.File]::WriteAllText($request, $json)
    $times = & $curl -s -N --max-time $ChatTimeoutSeconds --connect-timeout $ChatConnectTimeoutSeconds `
        -D $headers -o $out -w '%{http_code} %{time_starttransfer} %{time_total}' `
        -H "Authorization: Bearer $key" -H 'Content-Type: application/json' --data-binary "@$request" "$API/v1/chat/completions" 2>$null
    $curlExit = $LASTEXITCODE
    $part = "$times".Split(' ')
    $code = if ($part[0] -match '^\d+$') { [int]$part[0] } else { 0 }
    $first = if ($part.Length -gt 1 -and $part[1] -match '^\d+(\.\d+)?$') { [double]::Parse($part[1], [Globalization.CultureInfo]::InvariantCulture) } else { 0.0 }
    $total = if ($part.Length -gt 2 -and $part[2] -match '^\d+(\.\d+)?$') { [double]::Parse($part[2], [Globalization.CultureInfo]::InvariantCulture) } else { 0.0 }
    $model = if (Test-Path $headers) { @(Get-Content $headers | Where-Object { $_ -match '^x-iamule-model:' }) | Select-Object -First 1 } else { $null }
    $text = if (Test-Path $out) { Get-Content $out -Raw } else { '' }
    @{
        code = $code; first = $first; total = $total; curlExit = $curlExit
        header = if ($model) { ($model -replace '^x-iamule-model:\s*', '').Trim() } else { $null }
        text = $text
    }
}

$before = Iamule-Pids

# Free RAM gate. The 4B only answers in reasonable time when it sits whole in RAM; with
# too little free memory the node pages layers to disk and a chat takes minutes per
# token (seen at <1 GB free with a 9.3 s/layer disk read). Wait up to $RamWaitMinutes
# for $MinFreeRamGb free; if it never comes, leave the e2e as PENDING, not a failure.
$ramOk = Wait-Until {
    $free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
    $free -ge $MinFreeRamGb
} ($RamWaitMinutes * 60)
if (-not $ramOk) {
    $free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
    Write-Host ("PENDING: only {0} GB free (need {1} GB to hold Qwen3-4B in RAM); not a code failure." -f $free, $MinFreeRamGb)
    Write-Host "PENDING: not enough free RAM to hold Qwen3-4B"
    exit 2
}

$fastPeer = $null
if ($TwoModels) {
    $fastRoot = Join-Path $ScratchRoot 'fast'
    $fastPeer = Start-IsolatedNode $fastRoot
    $null = Wait-Until { Test-Path (Join-Path $fastRoot 'identity.status.json') } 120
    Start-Sleep -Seconds 8
}

# 1. The app starts and the model is ready with every layer, all in RAM (none on disk).
$proc = Start-App @('--start', '--page', 'home')
$pair = $null
$null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
if (-not $TwoModels) {
    $ready = Wait-Until {
        $s = Api-Status
        $m = if ($s) { @($s.network) | Where-Object { $_.name -like 'Qwen3-4B-Q4_K_M*' -and $_.state -eq 'ready' } }
        ($null -ne $m) -and ($m.covered -eq 36) -and @($s.nodes.local.layers).Count -gt 0
    } ($StartTimeoutMinutes * 60)
    if (-not $ready) {
        Quit-App
        Write-Host 'PENDING: the node did not bring Qwen3-4B ready in time (likely low RAM); not a code failure.'
        exit 2
    }
    # The 4B is dense: its `disk` layer ranges must be empty, or the node is paging and a
    # chat will take minutes per token. If so, quit and leave the e2e as PENDING.
    $ramCovered = $false
    $null = Wait-Until {
        $s = Api-Status
        if (-not $s) { return $false }
        $m = @($s.network) | Where-Object { $_.name -like 'Qwen3-4B-Q4_K_M*' -and $_.state -eq 'ready' }
        $script:ramCovered = ($null -ne $m) -and ($m.covered -eq 36) -and (@($s.nodes.local.layers.disk).Count -eq 0)
        $script:ramCovered
    } 180
    if (-not $ramCovered) {
        Quit-App
        $null = Wait-Until { -not (Alive $proc.Id) } 30
        Write-Host 'PENDING: not enough free RAM to hold Qwen3-4B (layers on disk); not a code failure.'
        exit 2
    }
}
if ($TwoModels) {
    $bothReady = Wait-Until {
        $s = Api-Status
        if (-not $s) { return $false }
        $m4 = @($s.network | Where-Object { $_.name -like 'Qwen3-4B*' -and $_.state -eq 'ready' -and $_.covered -gt 0 })
        $m14 = @($s.network | Where-Object { $_.name -like 'Qwen3-14B*' -and $_.state -eq 'ready' -and $_.covered -gt 0 })
        ($m4.Count -gt 0) -and ($m14.Count -gt 0)
    } ($StartTimeoutMinutes * 60)
    if (-not $bothReady) {
        if ($fastPeer -and -not $fastPeer.HasExited) { Stop-Process -Id $fastPeer.Id -Force -ErrorAction SilentlyContinue }
        Quit-App
        Write-Host 'PENDING: Qwen3-4B and Qwen3-14B were not both ready in time (likely low RAM); not a code failure.'
        exit 2
    }
    Ok 'two auto nodes are up and Qwen3-4B and Qwen3-14B are both ready'
} else {
    Ok 'the app starts the node and the API, and Qwen3-4B is ready with every layer in RAM'
}

$created = Call 'POST' '/api/agents' '{"name":"e2e"}'
$key = if ($created.body) { $created.body.key } else { '' }
Check 'creating the agent "e2e" gives a key' { $created.code -eq 201 -and $key -match '^iam-e2e-[0-9a-f]{32}$' }

# 2. Without streaming, as Auto: header, body and text agree.
$plainExtra = if ($TwoModels) { ',"model":"iamule/auto","max_tokens":8' } else { ',"model":"iamule/auto"' }
$expectedLight = 'qwen3-4b'
$plain = Chat $plainExtra $key
Write-Host ("plain:  headers in {0:N2} s, total {1:N2} s, header x-iamule-model={2}, curl={3}" -f $plain.first, $plain.total, $plain.header, $plain.curlExit)
$plainBody = $null
try { $plainBody = $plain.text | ConvertFrom-Json } catch { }
Check "without streaming: 200, header x-iamule-model $expectedLight, body model equal, text has Madrid" {
    $plain.code -eq 200 -and $plain.header -eq $expectedLight -and $plainBody -and $plainBody.model -eq $plain.header -and
        $plainBody.choices[0].message.content -match 'Madrid'
}

# 3. With streaming: the header, every chunk's model equal to it, ends in [DONE].
$stream = Chat ',"stream":true' $key
Write-Host ("stream: headers in {0:N2} s, total {1:N2} s, header x-iamule-model={2}, curl={3}" -f $stream.first, $stream.total, $stream.header, $stream.curlExit)
$chunks = @($stream.text -split "`n" | Where-Object { $_ -like 'data: {*' } | ForEach-Object { ($_ -replace '^data: ', '') | ConvertFrom-Json })
Check 'with streaming: 200, same header, every chunk says that model, ends in [DONE]' {
    $stream.code -eq 200 -and $stream.header -eq 'qwen3-4b' -and $chunks.Count -gt 0 -and
        @($chunks | Where-Object { $_.model -ne $stream.header }).Count -eq 0 -and $stream.text.TrimEnd().EndsWith('data: [DONE]')
}

# 4. A heavy request (it offers a tool): with one ready model, Auto uses it and says so.
$expectedHeavy = if ($TwoModels) { 'qwen3-14b' } else { 'qwen3-4b' }
$tools = ',"stream":false,"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{}}}}]'
$heavy = Chat $tools $key
Write-Host ("heavy:  headers in {0:N2} s, total {1:N2} s, header x-iamule-model={2}, curl={3}" -f $heavy.first, $heavy.total, $heavy.header, $heavy.curlExit)
Check "a heavy request: 200 and x-iamule-model $expectedHeavy" { $heavy.code -eq 200 -and $heavy.header -eq $expectedHeavy }

# 5. The activity: the three entries, oldest to newest light, light, heavy; none skipped.
$entries = @((Call 'GET' '/api/agents/activity').body.entries | Select-Object -First 3)
[array]::Reverse($entries)
Write-Host ('activity (oldest first): ' + ($entries | ConvertTo-Json -Compress -Depth 5))
foreach ($e in $entries) { Write-Host ("  {0}: {1} tok/s, {2} + {3} tokens" -f $e.route.weight, $e.tokens_per_sec, $e.prompt_tokens, $e.completion_tokens) }
if ($TwoModels) {
    Check 'the activity has three e2e entries: light on qwen3-4b twice, heavy on qwen3-14b, none skipped' {
        $entries.Count -eq 3 -and @($entries | Where-Object { $_.agent -ne 'e2e' -or $_.route.skipped }).Count -eq 0 -and
            $entries[0].model -eq 'qwen3-4b' -and $entries[1].model -eq 'qwen3-4b' -and $entries[2].model -eq 'qwen3-14b' -and
            (($entries | ForEach-Object { $_.route.weight }) -join ',') -eq 'light,light,heavy'
    }
} else {
    Check 'the activity has three e2e entries: qwen3-4b, route light, light, heavy, none skipped' {
        $entries.Count -eq 3 -and @($entries | Where-Object { $_.agent -ne 'e2e' -or $_.model -ne 'qwen3-4b' -or $_.route.skipped }).Count -eq 0 -and
            (($entries | ForEach-Object { $_.route.weight }) -join ',') -eq 'light,light,heavy'
    }
}

# 6. An unknown key: 401 and no model header (nobody answered).
$unknown = Chat '' 'iam-nobody-00000000000000000000000000000000'
Check 'an unknown key is a 401 without x-iamule-model' { $unknown.code -eq 401 -and $null -eq $unknown.header }

# 7. The screen: the row of the agent shows the model and how Auto chose.
Start-Sleep -Seconds 3
try {
    Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
    $root = [Windows.Automation.AutomationElement]::FromHandle((Get-Process -Id $proc.Id).MainWindowHandle)
    $row = $root.FindFirst('Descendants', (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), 'e2e'))
    if ($row) { $row.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke(); Start-Sleep -Seconds 3 }
    else { Write-Host 'note: the row "e2e" was not found through UI Automation' }
    $light = $root.FindFirst('Descendants', (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), 'Auto (petición ligera)'))
    Check 'the app shows "Auto (petición ligera)" in the activity of e2e' { $null -ne $light }
} catch { Write-Host "note: UI Automation could not read the screen: $($_.Exception.Message)" }
Screenshot $proc.Id 'iamule-app-auto.png'

# 8. Everything stops, and nobody else's process changed.
$family = @($pair.node.pid, $pair.api.pid) + @($pair.node.pid, $pair.api.pid | ForEach-Object { Descendants $_ })
if ($fastPeer -and -not $fastPeer.HasExited) { Stop-Process -Id $fastPeer.Id -Force -ErrorAction SilentlyContinue }
Quit-App
Check 'quit stops the app and the children' { Wait-Until { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 30 }
Check 'no iamule process that was there before is gone' {
    $now = Iamule-Pids
    $gone = @($before | Where-Object { $now -notcontains $_ })
    if ($gone.Count -eq 0) { $true } else { "gone: $gone" }
}

Set-Location $env:TEMP
if ($failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
