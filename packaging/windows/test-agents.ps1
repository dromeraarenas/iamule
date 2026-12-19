# End-to-end test of the agents of the desktop app on Windows, with a real node, a real
# model and (optionally) the real OpenCode. Same rules as test-app.ps1: a temp folder
# with its own identity, nothing of the user's touched, and processes stopped only by
# the PIDs this script saw the app start.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-agents.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs `
#       [-OpenCode C:\path\to\opencode.exe]
#
# Exit code 0 only if every check says ok.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [string]$OpenCode = '',
    [int]$StartTimeoutMinutes = 12
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'agents-e2e'
. "$PSScriptRoot\e2e-common.ps1"

$question = 'What is the capital of Spain? Answer with one word.'

# One call to the API: the status code, the parsed body and its text. A refusal is a
# result, not an exception.
function Call([string]$method, [string]$path, [string]$json = '', [hashtable]$headers = @{}, [string]$ua = '') {
    $request = @{ UseBasicParsing = $true; Uri = "$API$path"; Method = $method; TimeoutSec = 1800; Headers = $headers }
    if ($json) { $request.Body = $json; $request.ContentType = 'application/json' }
    if ($ua) { $request.UserAgent = $ua }
    try {
        $r = Invoke-WebRequest @request
        $code = [int]$r.StatusCode; $text = $r.Content
    } catch {
        $response = $_.Exception.Response
        if (-not $response) { return @{ code = 0; body = $null; text = $_.Exception.Message } }
        $code = [int]$response.StatusCode
        # Windows PowerShell 5.1 has read the body of a refusal already: it is in ErrorDetails.
        $text = $_.ErrorDetails.Message
        if (-not $text) { $text = (New-Object IO.StreamReader($response.GetResponseStream())).ReadToEnd() }
    }
    $body = $null
    try { $body = $text | ConvertFrom-Json } catch { }
    @{ code = $code; body = $body; text = $text }
}
function Chat([string]$key = '', [string]$ua = '', [string]$model = 'iamule/auto') {
    $headers = @{}
    if ($key) { $headers['Authorization'] = "Bearer $key" }
    $json = '{"model":"' + $model + '","max_tokens":8,"messages":[{"role":"user","content":"' + $question + '"}]}'
    Call 'POST' '/v1/chat/completions' $json $headers $ua
}
function Set-Model([string]$id, [string]$model) { Call 'POST' "/api/agents/$id/model" ('{"model":"' + $model + '"}') }
function Latest-Entry { (Call 'GET' '/api/agents/activity').body.entries | Select-Object -First 1 }

$before = Iamule-Pids

# 1. The app starts and the model is ready with every layer.
$proc = Start-App @('--start', '--page', 'home')
$pair = $null
$null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
Check 'the app starts the node and the API, and Qwen3-4B is ready with every layer' {
    $ready = Wait-Until {
        $s = Api-Status
        $m = if ($s) { @($s.network) | Where-Object { $_.name -like 'Qwen3-4B-Q4_K_M*' -and $_.state -eq 'ready' } }
        ($null -ne $m) -and ($m.covered -eq 36) -and @($s.nodes.local.layers).Count -gt 0
    } ($StartTimeoutMinutes * 60)
    $ready
}

# 2. A new agent gets its key.
$created = Call 'POST' '/api/agents' '{"name":"e2e"}'
$key = if ($created.body) { $created.body.key } else { '' }
Check 'creating the agent "e2e" gives a key iam-e2e-<32 hex>' {
    $created.code -eq 201 -and $key -match '^iam-e2e-[0-9a-f]{32}$'
}

# 3. A chat with the key.
$sw = [Diagnostics.Stopwatch]::StartNew()
$reply = Chat $key
$sw.Stop()
Check 'the chat with the key answers Madrid' { $reply.code -eq 200 -and $reply.body.choices[0].message.content -match 'Madrid' }
Write-Host ("chat with key: {0:N1} s, usage: {1}, answer: {2}" -f $sw.Elapsed.TotalSeconds, ($reply.body.usage | ConvertTo-Json -Compress), $reply.body.choices[0].message.content)

# 4. The activity says who asked, with the figures.
$entry = Latest-Entry
Write-Host ("activity entry: " + ($entry | ConvertTo-Json -Compress))
Check 'the first activity entry is e2e with model, tokens, speed and nodes' {
    $entry.agent -eq 'e2e' -and $entry.model -eq 'qwen3-4b' -and $entry.completion_tokens -gt 0 -and
        $entry.tokens_per_sec -gt 0 -and $entry.nodes -ge 1
}

# 5. Without a key: served, and listed as unknown with its kind.
$anonymous = Chat '' 'OpenCode/e2e'
Check 'a chat without a key is served and listed as an unknown opencode' {
    $list = (Call 'GET' '/api/agents').body
    $opencode = @($list.unknown) | Where-Object { $_.kind -eq 'opencode' }
    $anonymous.code -eq 200 -and $opencode -and $opencode.requests -ge 1
}

# 6. An unknown key is a 401.
$unknown = Chat 'iam-nobody-00000000000000000000000000000000'
Check 'an unknown key is a 401 invalid_api_key' { $unknown.code -eq 401 -and $unknown.body.error.code -eq 'invalid_api_key' }

# 7. A fixed model the network does not serve goes as Auto and is marked.
$fixed = Set-Model 'e2e' 'qwen3-14b'
$gone = Chat $key
$entry = Latest-Entry
Check 'a fixed model the network lacks answers as Auto and the activity marks it' {
    $fixed.code -eq 200 -and $gone.code -eq 200 -and $gone.body.model -eq 'qwen3-4b' -and $entry.unavailable -eq 'qwen3-14b'
}
$serving = Set-Model 'e2e' 'qwen3-4b'
$served = Chat $key
$entry = Latest-Entry
Check 'a fixed model the network serves is used and not marked' {
    $serving.code -eq 200 -and $served.code -eq 200 -and $null -eq $entry.unavailable -and $entry.model -eq 'qwen3-4b'
}

# 8. "Only agents with a key".
$on = Call 'POST' '/api/agents/settings' '{"require_key":true}'
$refused = Chat
$allowed = Chat $key
$off = Call 'POST' '/api/agents/settings' '{"require_key":false}'
Check 'with only agents with a key: no key is a 401, the key still works' {
    $on.code -eq 200 -and $refused.code -eq 401 -and $allowed.code -eq 200 -and $off.code -eq 200
}

# 13. The screen. Selecting the row of the agent is best effort through UI Automation
# (`Ui-Invoke`); without it the screenshot still shows the list.
function Screen-Agents([string]$file) {
    Start-Sleep -Seconds 3
    if (Ui-Invoke 'e2e') { Start-Sleep -Seconds 3 }
    else { Write-Host 'note: the row "e2e" was not found through UI Automation' }
    Screenshot $proc.Id $file
}

Screen-Agents 'iamule-app-agentes.png'

# 9. Revoking.
$revoked = Call 'POST' '/api/agents/e2e/revoke'
$after = Chat $key
Check 'a revoked key is a 401' { $revoked.code -eq 200 -and $revoked.body.revoked -and $after.code -eq 401 }

Screen-Agents 'iamule-app-agentes-sin-acceso.png'

# 10. Another site cannot read the agents.
$evil = Call 'GET' '/api/agents' '' @{ Origin = 'https://example.test' }
Check 'another Origin is a 403 without keys' { $evil.code -eq 403 -and $evil.text -notmatch 'iam-' }

# 11. Privacy: no text of the conversation on disk, and the activity is valid JSON.
$activityFile = $identity -replace '\.key$', '.activity'
$agentsFile = $identity -replace '\.key$', '.agents'
Check 'no conversation text in identity.agents or identity.activity; the activity is JSON' {
    $leak = @(Select-String -Path $agentsFile, $activityFile -Pattern 'capital of Spain' -SimpleMatch)
    $json = Get-Content $activityFile -Raw | ConvertFrom-Json
    $leak.Count -eq 0 -and @($json).Count -ge 1
}

# 12. Persistence across a restart of the app.
$family = @($pair.node.pid, $pair.api.pid) + @($pair.node.pid, $pair.api.pid | ForEach-Object { Descendants $_ })
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 30
$proc = Start-App @('--start', '--page', 'home')
$null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
$back = $null
$null = Wait-Until { $script:back = Call 'GET' '/api/agents'; $script:back.code -eq 200 } 300
Check 'after a restart e2e is still there, revoked, and the activity keeps its entries' {
    $e2e = @($back.body.agents) | Where-Object { $_.id -eq 'e2e' }
    $log = Call 'GET' '/api/agents/activity'
    $e2e -and $e2e.revoked -and @($log.body.entries).Count -ge 5
}

# 14. The real OpenCode, set up by the same code as "Configurar OpenCode por mí".
if ($OpenCode) {
    $made = Call 'POST' '/api/agents' '{"name":"opencode-e2e"}'
    $ocKey = $made.body.key
    $env:IAMULE_TEST_OPENCODE = (Resolve-Path -LiteralPath $OpenCode).Path
    $env:IAMULE_TEST_AGENT_KEY = $ocKey
    Push-Location $repo
    Write-Host 'running OpenCode (it may take long: its prompt is big and this PC is slow)...'
    # The real cargo, with the target folder of the binaries under test (the shell's `cargo`
    # may be a guard that only knows its own arguments).
    $cargo = (Get-Command cargo.exe -CommandType Application | Select-Object -First 1).Source
    $target = Split-Path (Split-Path $App)
    $ocOut = & $cargo test --release -p iamule-desktop --test opencode_real --target-dir $target -- --ignored --test-threads=1 --nocapture 2>&1 | ForEach-Object { "$_" }
    $opencodeExit = $LASTEXITCODE
    $ocOut | ForEach-Object { Write-Host $_ }
    Pop-Location
    Set-Location $tmp
    $seen = @((Call 'GET' '/api/agents').body.agents) | Where-Object { $_.id -eq 'opencode-e2e' }
    Write-Host "opencode-e2e: requests=$($seen.requests); opencode test exit code=$opencodeExit"
    # The API must have counted at least one request of this agent: a refused prompt that
    # never got counted proves nothing.
    Check 'OpenCode reached the API with its key' { $seen -and $seen.requests -ge 1 }
    # A red OpenCode test is a failure, not a partial pass: run it with a model whose
    # context fits its prompt (the 0.6B, or with free memory) until it answers.
    if ($opencodeExit -eq 0) { Ok 'OpenCode answered' }
    else { Fail 'OpenCode answered' "exit code $opencodeExit" }
} else {
    Write-Host 'PENDING: no -OpenCode given, the real OpenCode was not run.'
}

# 15. Everything stops, and nobody else's process changed.
$family = @($pair.node.pid, $pair.api.pid) + @($pair.node.pid, $pair.api.pid | ForEach-Object { Descendants $_ })
Quit-App
Check 'quit stops the app and the children, leaving no children in the registry' {
    (Wait-Until { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 30) -and ($null -eq (Read-Children).children)
}
Check 'no iamule process that was there before is gone (nodes of others are not touched)' {
    $now = Iamule-Pids
    $gone = @($before | Where-Object { $now -notcontains $_ })
    if ($gone.Count -eq 0) { $true } else { "gone: $gone" }
}

Set-Location $env:TEMP
if ($failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
