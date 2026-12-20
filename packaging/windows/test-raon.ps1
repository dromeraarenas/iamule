# End-to-end test of Raon-1-mini in the desktop app (issue #112): the catalogue lists it
# with its card (size, SHA-256 and URL of its manifest), the Models screen shows it with its
# download button (captured), it is marked "needs the network" when this PC cannot hold it
# (19.7 GB), and choosing it by hand is either accepted (and the chat answers) or refused with
# the coverage it lacks. Same mechanics as test-hy3.ps1: a temp folder with its own identity and
# redirected APPDATA/LOCALAPPDATA, and only the PIDs this script saw are ever stopped.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-raon.ps1 `
#       -App target\release\iamule-app.exe -Models <dir> -OutDir docs\issue-112
#
# `iamule.exe` must be beside `iamule-app.exe`. -Models must hold Qwen3-4B (the node serves it)
# and `Raon-1-mini-tokenizer.json`; the 19.7 GB GGUF is never downloaded through the interface by
# this test (the download of #118's test-models.ps1 already covers the mechanism with another
# model). Writes `112-modelos-raon.png` and the API answers (`api-*.json`) in -OutDir. Exit code 0
# only if every check says ok.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12,
    [double]$Scale = 1.0
)

$Tag = 'raon-e2e'
. "$PSScriptRoot\e2e-common.ps1"
$ModelId = 'raon-1-mini'
$manifest = Get-Content (Join-Path $PSScriptRoot '..\..\crates\iamule\manifests\raon-1-mini-q4_k_m.json') -Raw | ConvertFrom-Json
$card = $manifest.files[0]
$cardName = [IO.Path]::GetFileName(([Uri]$card.url).AbsolutePath)

# The panel's own origin: the calls that change something only accept it.
$PanelOrigin = 'http://127.0.0.1:4666'

function Call([string]$method, [string]$path, [string]$body = '') {
    $req = @{ Uri = "$API$path"; Method = $method; UseBasicParsing = $true; TimeoutSec = 900; Headers = @{ Origin = $PanelOrigin; 'x-iamule-local' = (Get-LocalToken) } }
    if ($body) { $req.Body = $body; $req.ContentType = 'application/json' }
    try {
        $r = Invoke-WebRequest @req
        [pscustomobject]@{ code = [int]$r.StatusCode; text = $r.Content }
    } catch {
        $code = 0; $text = ''
        if ($_.Exception.Response) {
            $code = [int]$_.Exception.Response.StatusCode
            # Windows PowerShell 5.1 has already read the body of an error response.
            $text = "$($_.ErrorDetails.Message)"
        }
        [pscustomobject]@{ code = $code; text = $text }
    }
}
function Keep([string]$file, $reply) { Set-Content -LiteralPath (Join-Path $OutDir $file) -Value $reply.text -Encoding utf8 }

# The window only exposes what is on screen: scroll until `name` shows.
function Ui-Reach([string]$name) {
    if (Ui-Has $name) { return $true }
    Ui-Wheel 300
    for ($i = 0; $i -lt 40; $i++) {
        if (Ui-Has $name) { return $true }
        Ui-Wheel -3
    }
    $false
}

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
Keep 'api-status.json' (Call 'GET' '/api/status')

# 1. The catalogue lists Raon-1-mini with the card of its manifest.
$catalogue = Call 'GET' '/api/models'
Keep 'api-models.json' $catalogue
$j = if ($catalogue.code -eq 200) { $catalogue.text | ConvertFrom-Json } else { $null }
$all = if ($j.models) { @($j.models) } else { @($j) }
$row = $all | Where-Object { $_.id -eq $ModelId } | Select-Object -First 1
Check 'GET /api/models lists raon-1-mini, selectable, with its size' {
    if ($row -and $row.selectable -and $row.total.bytes -gt 19000000000) { $true } else { "row: $($row | ConvertTo-Json -Compress -Depth 4)" }
}
Check 'the manifest card is the official GGUF of KRAFTON (19 686 485 760 bytes)' {
    if ($card.size -eq 19686485760 -and $card.url -like 'https://huggingface.co/KRAFTON/Raon-1-mini-gguf/*' -and $card.sha256 -eq '38e9910ce20dc2a48b88f017b2348d76a093775550f267ef60f12a8e56e704c8') { $true } else { "card: $($card | ConvertTo-Json -Compress)" }
}
$label = $row.label
Write-Host "label: $label; needs_network: $($row.needs_network); note: $($row.note)"
Check 'the row offers the download of the GGUF with the card name, size and SHA-256' {
    $file = @($row.files) | Where-Object { $_.name -eq $cardName -and $_.sha256 -eq $card.sha256 -and $_.bytes.bytes -eq $card.size } | Select-Object -First 1
    if ($file) { $true } else { "files: $($row.files | ConvertTo-Json -Compress -Depth 4)" }
}
$download = Call 'POST' '/api/download' ('{"id":"' + $ModelId + '","confirm":false}')
Keep 'api-download-raon.json' $download
Check 'POST /api/download knows raon-1-mini (it is not a 404)' { if ($download.code -ne 404) { $true } else { "404 $($download.text)" } }

# 2. The Models screen shows it with its download button.
Check "the screen lists $label" { Wait-Until { Ui-Reach $label } 120 }
Check "the screen offers to download $label" { Ui-Reach "Descargar $label" }
if ($row.needs_network) {
    Check 'the screen says it needs the network' { Ui-Has 'Necesita la red' }
}
Screenshot $proc.Id '112-modelos-raon.png'

# 3. Chosen by hand. Needing the network, a PC alone cannot serve it: the choice is refused with
# the coverage it lacks and the API stays in Auto. Otherwise it is accepted and the chat answers.
$chosen = Call 'POST' '/api/model' ('{"id":"' + $ModelId + '"}')
Keep 'api-model-raon.json' $chosen
if ($row.needs_network) {
    Check 'POST /api/model refuses raon-1-mini with the coverage it lacks (409)' {
        if ($chosen.code -eq 409 -and $chosen.text -like "*no coverage for $ModelId*") { $true } else { "$($chosen.code) $($chosen.text)" }
    }
} else {
    Check 'POST /api/model accepts raon-1-mini' { if ($chosen.code -eq 200) { $true } else { "$($chosen.code) $($chosen.text)" } }
}
$body = '{"model":"' + $ModelId + '","messages":[{"role":"user","content":"What is the capital of Spain? Answer with one word."}],"max_tokens":8}'
$reply = Call 'POST' '/v1/chat/completions' $body
Keep 'api-chat-raon.json' $reply
Write-Host "chat: $($reply.code) $($reply.text)"
Check 'the chat answers 200, or refuses plainly (the model needs the network)' {
    if ($reply.code -eq 200 -or ($row.needs_network -and $reply.code -ge 400 -and $reply.text -match 'network|coverage|cannot load raon-1-mini')) { $true } else { "$($reply.code) $($reply.text)" }
}

# 4. Back to how it was: Auto.
$auto = Call 'POST' '/api/model' '{"id":"auto"}'
Check 'POST /api/model goes back to auto' { if ($auto.code -eq 200) { $true } else { "$($auto.code) $($auto.text)" } }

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
