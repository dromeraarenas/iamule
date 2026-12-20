# End-to-end test of the model catalogue in the desktop app (issue #118): the Models screen
# lists every model with a card, one is downloaded from the interface (size, SHA-256 and GGUF
# header checked against its card), chosen by hand, answers through the API, and is deleted
# from the interface without touching the files other models use.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-models.ps1 `
#       -App target\release\iamule-app.exe -Models scratch\models `
#       -OutDir scratch\e2e
#
# -Models is a folder of its own that this script downloads into and deletes from: it must
# hold Qwen3-4B-Q4_K_M.gguf, tokenizer.json and Qwen3-0.6B-Q8_0.gguf (never the shared
# models folder). `iamule.exe` must be beside `iamule-app.exe`. Writes 118-*.png in -OutDir.
# Exit code 0 only if every check says ok.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [string]$DownloadId = 'qwen3.5-0.8b',
    [int]$StartTimeoutMinutes = 12,
    [int]$DownloadTimeoutMinutes = 30,
    [double]$Scale = 1.0
)

$Tag = 'models-e2e'
Start-Transcript -Path (Join-Path (Split-Path $OutDir) 'e2e-transcript.txt') -Force | Out-Null
. "$PSScriptRoot\e2e-common.ps1"

# The panel's own origin: the calls that change something only accept it.
$PanelOrigin = 'http://127.0.0.1:4666'
$manifestFile = Join-Path $PSScriptRoot '..\..\crates\iamule\manifests\qwen3.5-0.8b-q4_k_m.json'
$card = (Get-Content $manifestFile -Raw | ConvertFrom-Json).files[0]
$gguf = Join-Path $Models ([IO.Path]::GetFileName(([Uri]$card.url).AbsolutePath))
$keep = @('Qwen3-4B-Q4_K_M.gguf', 'tokenizer.json', 'Qwen3-0.6B-Q8_0.gguf')
$keepSizes = @{}
foreach ($name in $keep) { $keepSizes[$name] = (Get-Item (Join-Path $Models $name)).Length }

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
function Library { $r = Call 'GET' '/api/models'; if ($r.code -eq 200) { $r.text | ConvertFrom-Json } else { $null } }
function Row([string]$id) { $l = Library; if ($l) { @($l.models) | Where-Object { $_.id -eq $id } } }
function Stop-App {
    Quit-App | Out-Null
    $family = @($script:pair.node.pid, $script:pair.api.pid) + @($script:pair.node.pid, $script:pair.api.pid | ForEach-Object { Descendants $_ })
    $null = Wait-Until { -not (Alive $script:proc.Id) -and -not ($family | Where-Object { Alive $_ }) } 60
    $family
}

# The window only exposes what is on screen: scroll until `name` shows (from where the list is,
# then from the top). Invoke right after, before anything scrolls again.
function Ui-Reach([string]$name) {
    if (Ui-Has $name) { return $true }
    Ui-Wheel 300
    for ($i = 0; $i -lt 40; $i++) {
        if (Ui-Has $name) { return $true }
        Ui-Wheel -3
    }
    $false
}
function Ui-Press([string]$name) { (Ui-Reach $name) -and (Ui-Invoke $name) }

Remove-Item (Join-Path $OutDir '118-*.png') -ErrorAction SilentlyContinue
$before = Iamule-Pids

# 0. A first run in the light theme: the catalogue, before anything is downloaded.
Set-Content -Path (Join-Path $tmp 'iamule-app-theme.txt') -Value 'light'
$proc = Start-App @('--start', '--page', 'models')
Check 'the app is alive after 5 s' { Start-Sleep -Seconds 5; Alive $proc.Id }
$pair = $null
Check 'the registry has the two children, both alive' {
    $null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
    $null -ne $script:pair -and (Alive $script:pair.node.pid) -and (Alive $script:pair.api.pid)
}
Check 'the API answers with a status' { Wait-Until { $null -ne (Api-Status) } ($StartTimeoutMinutes * 60) }
$null = Wait-Until { $null -ne (Library) } 60
$lib = Library
$label = (Row $DownloadId).label
Check 'the screen shows the catalogue' { Wait-Until { Ui-Reach 'Catálogo' } 120 }
Screenshot $proc.Id '118-modelos-claro.png'
$null = Stop-App
Set-Content -Path (Join-Path $tmp 'iamule-app-theme.txt') -Value 'dark'
$proc = Start-App @('--start', '--page', 'models')
$pair = $null
Check 'the app starts again in the dark theme' {
    $null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair -and (Alive $script:pair.node.pid) } 60
    Wait-Until { $null -ne (Api-Status) } ($StartTimeoutMinutes * 60)
}

# 1. The catalogue of the API, and the same list in the terminal.
$lib = $null
$null = Wait-Until { $script:lib = Library; $null -ne $script:lib } 60
$rows = @($lib.models)
Write-Host "catalogue: $($rows.Count) rows"
Check 'GET /api/models has a card row per model, with name, size and memory' {
    $bad = @($rows | Where-Object { -not $_.label -or $_.total.bytes -le 0 -or $_.memory.bytes -le 0 -or $_.needs_network -isnot [bool] -or -not $_.status })
    if ($rows.Count -ge 27 -and $bad.Count -eq 0) { $true } else { "rows $($rows.Count), bad: $(@($bad | ForEach-Object { $_.id }))" }
}
$terminal = @(& $Node models | Where-Object { $_ -match '^  \S' -and $_ -notmatch '^  ID ' } | ForEach-Object { ($_.Trim() -split '\s+')[0] })
Write-Host ("iamule models:`n" + ((& $Node models) -join "`n"))
Check 'iamule models lists the same ids in the same order' {
    $api = @($rows | ForEach-Object { $_.id })
    if (($api -join ',') -eq ($terminal -join ',')) { $true } else { "api: $($api -join ',')`nterminal: $($terminal -join ',')" }
}

# 2. Every row is on the screen (seen page by page while scrolling); the models that do not fit
# say so.
$seen = @{}
$needsText = $false
Ui-Wheel 300
for ($i = 0; $i -lt 40 -and $seen.Count -lt $rows.Count; $i++) {
    foreach ($row in $rows) { if (-not $seen[$row.label] -and (Ui-Has $row.label)) { $seen[$row.label] = $true } }
    if (Ui-Has 'Necesita la red') { $needsText = $true }
    Ui-Wheel -3
}
Check 'the window has the label of every row' {
    $missing = @($rows | Where-Object { -not $seen[$_.label] } | ForEach-Object { $_.label })
    if ($missing.Count -eq 0) { $true } else { "missing: $missing" }
}
$big = @($rows | Where-Object { $_.needs_network } | ForEach-Object { $_.id })
Check 'hy3 and qwen3.5-397b-a17b need the network, and the screen says so' {
    ($big -contains 'hy3') -and ($big -contains 'qwen3.5-397b-a17b') -and $needsText
}
Ui-Wheel 300

# 3. Screenshots of the whole list: scroll with the wheel until the picture stops changing.
$last = ''
for ($i = 1; $i -le 14; $i++) {
    Screenshot $proc.Id "118-modelos-$i.png"
    $hash = (Get-FileHash (Join-Path $OutDir "118-modelos-$i.png") -Algorithm SHA256).Hash
    if ($hash -eq $last) { Remove-Item (Join-Path $OutDir "118-modelos-$i.png"); break }
    $last = $hash
    Ui-Wheel -5
}
Ui-Wheel 200

# 4. Download from the interface; the file is checked against its card.
if (Test-Path $gguf) { Remove-Item $gguf -Force }
Check "the screen offers to download $label" { Ui-Press "Descargar $label" }
Check 'the download asks to confirm, and confirming starts it' { Ui-Press 'Confirmar' }
$started = Wait-Until { (Row $DownloadId).downloading -eq $true -or (Row $DownloadId).status -eq 'listo' } 60
Screenshot $proc.Id '118-descargando.png'
# A download that never started is not waited for 30 minutes.
$done = Wait-Until { (Row $DownloadId).status -eq 'listo' } $(if ($started) { $DownloadTimeoutMinutes * 60 } else { 30 })
Check "$DownloadId is listo after the download" { $done }
Check 'the download ended without an error' { $null -eq (Library).download.error }
Check 'the GGUF has the size of its card' {
    $size = (Get-Item $gguf).Length
    if ($size -eq $card.size) { $true } else { "size $size, card $($card.size)" }
}
$sha = (Get-FileHash $gguf -Algorithm SHA256).Hash.ToLower()
Write-Host "sha256: $sha (card $($card.sha256))"
Check 'the GGUF SHA-256 is the one of its card' { $sha -eq $card.sha256 }
Check 'the first bytes of the GGUF are its header: GGUF magic and the card header SHA-256' {
    $stream = [IO.File]::OpenRead($gguf)
    try {
        $head = New-Object byte[] $card.header_len
        $null = $stream.Read($head, 0, $head.Length)
    } finally { $stream.Dispose() }
    $headSha = ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($head)) -replace '-', '').ToLower()
    Write-Host "header sha256: $headSha (card $($card.header_sha256))"
    ([Text.Encoding]::ASCII.GetString($head[0..3]) -eq 'GGUF') -and ($headSha -eq $card.header_sha256)
}

# 5. Chosen by hand from the interface: the node loads the GGUF and serves it.
Check "the screen offers to choose $label" { Ui-Press "Elegir $label" }
$serving = Wait-Until {
    $s = Api-Status
    $m = @($s.network) | Where-Object { $_.id -eq $DownloadId -and $_.state -eq 'ready' -and $_.covered -eq $_.layers }
    ($s.model.chosen -eq $DownloadId) -and $null -ne $m -and @($s.nodes.local.layers | Where-Object { $_.tramos.Count -gt 0 -and $_.model -like 'Qwen3.5-0.8B*' }).Count -gt 0
} 600
Check "the network shows $DownloadId ready and this PC serves it" { $serving }
Screenshot $proc.Id '118-elegido.png'

# 6. It answers through the API: as auto (the choice outranks it) and by its name.
foreach ($name in @('iamule/auto', $DownloadId)) {
    $body = '{"model":"' + $name + '","messages":[{"role":"user","content":"What is the capital of Spain? Answer with one word."}],"max_tokens":48}'
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $reply = Call 'POST' '/v1/chat/completions' $body
    $sw.Stop()
    Check "the chat as $name answers 200" { if ($reply.code -eq 200) { $true } else { "$($reply.code) $($reply.text)" } }
    if ($reply.code -eq 200) {
        $json = $reply.text | ConvertFrom-Json
        $answer = $json.choices[0].message.content
        Write-Host ("chat as {0}: {1:N1} s, usage {2}, answer: {3}" -f $name, $sw.Elapsed.TotalSeconds, ($json.usage | ConvertTo-Json -Compress), $answer)
        Check "the answer as $name is not empty" { -not [string]::IsNullOrWhiteSpace($answer) }
        Check "the x-iamule-model header says $DownloadId (as $name)" { "$($reply.headers['x-iamule-model'])" -eq $DownloadId }
    }
}
Check '/v1/models lists the model chosen by hand' {
    $ids = @(((Call 'GET' '/v1/models').text | ConvertFrom-Json).data | ForEach-Object { $_.id })
    $ids -contains $DownloadId
}

# 7. Deleting the chosen model is refused, and nothing is removed.
Check 'POST /api/delete of the chosen model is a 409' {
    $r = Call 'POST' '/api/delete' ('{"id":"' + $DownloadId + '","confirm":true}')
    if ($r.code -eq 409) { $true } else { "$($r.code) $($r.text)" }
}
Check 'the file is still there after the refusal' { (Get-Item $gguf).Length -eq $card.size }

# 8. Back to Auto; once the node lets it go, delete it from the interface.
Check 'the screen offers Auto' { Ui-Press 'Auto' }
$free = Wait-Until {
    $s = Api-Status
    @($s.nodes.local.layers | Where-Object { $_.tramos.Count -gt 0 -and $_.model -like 'Qwen3.5-0.8B*' }).Count -eq 0
} 900
# After Auto the app's node follows its default model again, so `selected` is not empty: what
# matters is that this PC stopped serving the model chosen by hand.
Check "this PC no longer serves $DownloadId after Auto" { $free }
if (-not $free) { Write-Host ('diagnosis: selected=[{0}] layers={1}' -f (Library).selected, (Api-Status).nodes.local.layers.Count); Write-Host ((Api-Status).nodes.local.layers | ConvertTo-Json -Depth 4 -Compress) }
Check "the screen offers to delete $label" { Ui-Press "Borrar $label" }
Check 'the deletion asks to confirm, and confirming deletes' { Ui-Press 'Confirmar' }
$gone = Wait-Until { -not (Test-Path $gguf) } 60
Check 'the GGUF is gone' { $gone }
# The Qwen3.5 tokenizer stays (other models of the family use it), so the row may read parcial.
Check "$DownloadId is no longer listo" { Wait-Until { (Row $DownloadId).status -ne 'listo' } 60 }
Check "$DownloadId has nothing left to delete" { Wait-Until { -not (Row $DownloadId).deletable } 60 }
Check 'the files of the other models are untouched' {
    $changed = @($keep | Where-Object { -not (Test-Path (Join-Path $Models $_)) -or (Get-Item (Join-Path $Models $_)).Length -ne $keepSizes[$_] })
    if ($changed.Count -eq 0) { $true } else { "changed: $changed" }
}
Screenshot $proc.Id '118-borrado.png'

# 9. Quit: the app and its children stop, and nobody else's node is touched.
$family = Stop-App
Check 'quit stops the app and the children in less than 60 s' { -not (Alive $proc.Id) -and -not ($family | Where-Object { Alive $_ }) }
Check 'no iamule process that was there before is gone (nodes of others are not touched)' {
    $now = Iamule-Pids
    $lost = @($before | Where-Object { $now -notcontains $_ })
    if ($lost.Count -eq 0) { $true } else { "gone: $lost" }
}

Set-Location $env:TEMP
if ($failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
