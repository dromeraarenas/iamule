# End-to-end test of the gemma4 models in the desktop app: the catalogue lists them, one
# is chosen by hand, it answers through /v1/chat/completions, and the Models screen shows
# it (screenshot). Same mechanics as test-app.ps1: a temp folder with its own identity and
# redirected APPDATA/LOCALAPPDATA, and only the PIDs this script saw are ever stopped.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-gemma4.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs\issue-106
#
# `iamule.exe` must be beside `iamule-app.exe`, and the GGUF and tokenizer of -ModelId in
# -Models. Writes `iamule-app-modelos-gemma4.png` in -OutDir. Exit code 0 only if every
# check says ok.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [string]$ModelId = 'nemotron-bolt-e4b',
    [int]$StartTimeoutMinutes = 12,
    [double]$Scale = 1.0
)

$Tag = 'gemma4-e2e'
. "$PSScriptRoot\e2e-common.ps1"

# The panel's own origin: the calls that change something only accept it.
$PanelOrigin = 'http://127.0.0.1:4666'
$layersOf = @{ 'gemma-4-26b-a4b' = 30; 'nemotron-bolt-e4b' = 42; 'nemotron-bolt-e2b' = 35 }
$wanted = @($layersOf.Keys)

function Call([string]$method, [string]$path, [string]$body = '') {
    $req = @{ Uri = "$API$path"; Method = $method; UseBasicParsing = $true; TimeoutSec = 900; Headers = @{ Origin = $PanelOrigin; 'x-iamule-local' = (Get-LocalToken) } }
    if ($body) { $req.Body = $body; $req.ContentType = 'application/json' }
    try {
        $r = Invoke-WebRequest @req
        [pscustomobject]@{ code = [int]$r.StatusCode; text = $r.Content; headers = $r.Headers }
    } catch {
        $code = 0; $text = ''
        if ($_.Exception.Response) {
            $code = [int]$_.Exception.Response.StatusCode
            try { $text = (New-Object IO.StreamReader($_.Exception.Response.GetResponseStream())).ReadToEnd() } catch {}
        }
        [pscustomobject]@{ code = $code; text = $text; headers = @{} }
    }
}
function Library { $r = Call 'GET' '/api/models'; if ($r.code -eq 200) { $j = $r.text | ConvertFrom-Json; if ($j.models) { @($j.models) } else { @($j) } } else { @() } }

$before = Iamule-Pids
$proc = Start-App @('--start', '--page', 'models')
Start-Sleep -Seconds 5
Check 'the app is alive after 5 s' { Alive $proc.Id }
$pair = $null
Check 'the registry has the two children, both alive' {
    $null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
    $null -ne $script:pair -and (Alive $script:pair.node.pid) -and (Alive $script:pair.api.pid)
}
Check 'the API answers with a status' {
    Wait-Until { $null -ne (Api-Status) } ($StartTimeoutMinutes * 60)
}

# 1. The catalogue lists the three models.
Check 'GET /api/models lists the three gemma4 models' {
    $ids = @(Library | ForEach-Object { $_.id })
    $missing = @($wanted | Where-Object { $ids -notcontains $_ })
    if ($missing.Count -eq 0) { $true } else { "missing: $missing" }
}

# 2. Chosen by hand.
$chosen = Call 'POST' '/api/model' ('{"id":"' + $ModelId + '"}')
Check "POST /api/model chooses $ModelId" { if ($chosen.code -eq 200) { $true } else { "$($chosen.code) $($chosen.text)" } }

# 3. The node serves it with every layer.
$expected = $layersOf[$ModelId]
$served = Wait-Until {
    $s = Api-Status
    $m = @($s.network) | Where-Object { $_.state -eq 'ready' -and $_.layers -eq $expected -and $_.covered -eq $expected }
    $null -ne $m
} ($StartTimeoutMinutes * 60)
Check "the network shows $ModelId ready with $expected/$expected layers" { $served }

# 4. It answers through the API.
$body = '{"model":"' + $ModelId + '","messages":[{"role":"user","content":"What is the capital of Spain? Answer with one word."}],"max_tokens":32}'
$sw = [Diagnostics.Stopwatch]::StartNew()
$reply = Call 'POST' '/v1/chat/completions' $body
$sw.Stop()
Check 'the chat answers 200' { if ($reply.code -eq 200) { $true } else { "$($reply.code) $($reply.text)" } }
if ($reply.code -eq 200) {
    $answer = ($reply.text | ConvertFrom-Json).choices[0].message.content
    Write-Host ("chat: {0:N1} s, answer: {1}" -f $sw.Elapsed.TotalSeconds, $answer)
    Check 'the answer contains Madrid' { $answer -match 'Madrid' }
    Check "the x-iamule-model header says $ModelId" { "$($reply.headers['x-iamule-model'])" -eq $ModelId }
}

# 5. The catalogue shows it with its files, and the download is recognised.
Check 'GET /api/models shows the model with files and a status' {
    $m = Library | Where-Object { $_.id -eq $ModelId }
    $m -and @($m.files).Count -ge 1 -and $m.status -eq 'listo'
}
$download = Call 'POST' '/api/download' '{"id":"nemotron-bolt-e2b","confirm":false}'
Check 'POST /api/download knows the model (it is not a 404)' { if ($download.code -ne 404) { $true } else { "404 $($download.text)" } }

# 6. The Models screen, with the model in the list.
Screenshot $proc.Id 'iamule-app-modelos-gemma4.png'

$family = @($pair.node.pid, $pair.api.pid) + @($pair.node.pid, $pair.api.pid | ForEach-Object { Descendants $_ })
Quit-App
Check 'quit stops the app and the children in less than 15 s' {
    Wait-Until { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 15
}
Check 'no iamule process that was there before is gone (nodes of others are not touched)' {
    $now = Iamule-Pids
    $gone = @($before | Where-Object { $now -notcontains $_ })
    if ($gone.Count -eq 0) { $true } else { "gone: $gone" }
}

Set-Location $env:TEMP
if ($failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
