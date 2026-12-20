# End-to-end test of Hy3 in the desktop app: the catalogue lists it marked "needs the
# network" (182 GB: no PC holds it), what the panel would download is under 2 GB, choosing
# it on a PC alone is refused with the coverage it lacks, and the Models screen is captured
# as it is today (it does not list Hy3 until #118). Same mechanics as test-gemma4.ps1:
# a temp folder with its own identity and redirected APPDATA/LOCALAPPDATA, and only the
# PIDs this script saw are ever stopped.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-hy3.ps1 `
#       -App target\release\iamule-app.exe -Models <dir> -OutDir docs
#
# `iamule.exe` must be beside `iamule-app.exe`. -Models must hold Qwen3-4B (the node
# serves it) and `Hy3-tokenizer.json`, and NOT the Hy3 parts: this test never loads Hy3.
# Writes `iamule-app-modelos-hy3.png` and the API answers (`api-*.json`) in -OutDir. Exit
# code 0 only if every check says ok.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12,
    [double]$Scale = 1.0
)

$Tag = 'hy3-e2e'
. "$PSScriptRoot\e2e-common.ps1"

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
$status = Call 'GET' '/api/status'
Keep 'api-status.json' $status

# 1. The catalogue lists Hy3, marked as needing the network, with a small download.
$catalogue = Call 'GET' '/api/models'
Keep 'api-models.json' $catalogue
$j = if ($catalogue.code -eq 200) { $catalogue.text | ConvertFrom-Json } else { $null }
$all = if ($j.models) { @($j.models) } else { @($j) }
$row = $all | Where-Object { $_.id -eq 'hy3' } | Select-Object -First 1
Check 'GET /api/models lists hy3 as Hy3, selectable' {
    if ($row -and $row.label -eq 'Hy3' -and $row.selectable) { $true } else { "row: $($row | ConvertTo-Json -Compress)" }
}
Check 'hy3 says it needs the network' {
    if ($row.needs_network -and $row.note -like 'needs the network:*') { $true } else { "note: $($row.note)" }
}
Check 'what the panel downloads for hy3 is under 2 GB and no whole part' {
    $bytes = ($row.files | ForEach-Object { [int64]$_.bytes.bytes } | Measure-Object -Sum).Sum
    $parts = @($row.files | Where-Object { $_.name -like '*-of-00005.gguf' })
    if ($bytes -lt 2000000000 -and $parts.Count -eq 0) { $true } else { "$bytes bytes, $($parts.Count) parts" }
}
$download = Call 'POST' '/api/download' '{"id":"hy3","confirm":false}'
Keep 'api-download-hy3.json' $download
Check 'POST /api/download knows hy3 (it is not a 404)' { if ($download.code -ne 404) { $true } else { "404 $($download.text)" } }

# 2. Chosen by hand on a PC alone: the network does not cover it (182 GB), so the choice
# is refused with the reason, as for any model the network cannot serve. The question to a
# node that serves Hy3 with nobody else is refused in `api::tests::hy3_alone_is_refused_before_loading_anything`.
# The E2E cannot go through the chat endpoint for this: the choice above is refused, so the
# API stays in Auto and answers with its own model, not Hy3.
$chosen = Call 'POST' '/api/model' '{"id":"hy3"}'
Keep 'api-model-hy3.json' $chosen
Check 'POST /api/model refuses hy3 with the coverage it lacks (409)' {
    if ($chosen.code -eq 409 -and $chosen.text -like '*no coverage for hy3*') { $true } else { "$($chosen.code) $($chosen.text)" }
}

# 3. The Models screen as it is (Hy3 is not in its list until #118).
Screenshot $proc.Id 'iamule-app-modelos-hy3.png'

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
