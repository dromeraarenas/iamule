# End-to-end test of the web search of the chat of the desktop app on Windows, with a real
# node and a real model: the switch is off by default and nothing is searched; with it on, a
# question about current events is searched and answered with links, and the chat shows a
# foldable "Buscado: ..." row with the sources. Same rules as test-161.ps1: a temp folder with
# its own identity and redirected APPDATA/LOCALAPPDATA, nothing of the user's touched, the app
# stopped only through its own --quit.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-160.ps1 `
#       -App dist\iamule-app.exe -Models <models dir> -OutDir <out dir>
#
# `iamule.exe` must be beside `iamule-app.exe`. Writes iamule-160-e2e.json with each check and
# 160-search-real.log with the real-search tests run against the API of this node.
# Exit code 0 only if every check says ok; 2 if the ports or the RAM stay taken (PENDING).
#
# Keep the UTF-8 BOM of this file (see test-home.ps1).
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = '160-e2e'
. "$PSScriptRoot\e2e-common.ps1"

$results = [ordered]@{}
function Record([string]$name, $value) { $script:results[$name] = $value }
function Latest-Chat { Get-ChildItem (Join-Path $tmp 'iamule-chats') -Filter '*.json' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1 }
function Chat-Json { $file = Latest-Chat; if ($file) { Get-Content $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json } }
# A UIA call can fail while the app is busy answering the click: that is not an exception of the test.
function Try-Invoke([string]$name) { try { Ui-Invoke $name } catch { $false } }
# The names of the elements that start with `$prefix`.
function Ui-NamesStarting([string]$prefix) {
    $proc.Refresh(); $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $root.FindAll('Descendants', [Windows.Automation.Condition]::TrueCondition) | ForEach-Object { $_.Current.Name } | Where-Object { $_ -and $_.StartsWith($prefix) }
}
# The message box shares its name with a placeholder: take the one that holds a value.
function Ui-Editable([string]$name) {
    $proc.Refresh(); $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $all = $root.FindAll('Descendants', (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), $name))
    foreach ($element in $all) { $pattern = $null; if ($element.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$pattern) -and -not $pattern.Current.IsReadOnly) { return $element } }
}
function Ui-SetValue([string]$name, [string]$text) {
    $element = Ui-Editable $name; if (-not $element) { return $false }
    $element.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern).SetValue($text); $true
}
# Opens a page of the sidebar by its button, trying again while the window settles.
function Go-Page([string]$button, [string]$expect) {
    Wait-Until { $null = Try-Invoke $button; Start-Sleep -Milliseconds 700; Ui-Has $expect } 30
}
# The settings page, scrolled down to the row `$row` (the window only exposes what is on screen).
function Go-Settings([string]$row) {
    $null = Go-Page 'Ajustes' 'Sección Avanzado'
    Wait-Until { Ui-Wheel -5; Ui-Has $row } 30
}
# Asks `$text` and waits until the answer is there and the app is not answering any more.
function Ask([string]$text, [int]$seconds, [switch]$NewChat) {
    $known = @(Get-ChildItem (Join-Path $tmp 'iamule-chats') -Filter '*.json' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    $sent = (Ui-SetValue 'Mensaje' $text) -and (Try-Invoke 'Enviar')
    if (-not $sent) { return $false }
    Wait-Until {
        # The chat being answered: the newest file, which for a new chat is one not seen before.
        $file = Latest-Chat
        if (-not $file -or ($NewChat -and $known -contains $file.Name)) { return $false }
        $c = Get-Content $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
        (@($c.messages | Where-Object { $_.role -eq 'assistant' }).Count -gt 0) -and -not (Ui-Has 'Detener')
    } $seconds
}

# The fixed ports 4667/4668 are shared by every issue: wait up to 30 minutes for them.
$deadline = (Get-Date).AddMinutes(30)
while (-not ((Test-P2pPortFree 4667) -and (Test-P2pPortFree 4668))) {
    if ((Get-Date) -ge $deadline) { Write-Host 'PENDING: ports 4667/4668 stay taken.'; exit 2 }
    Start-Sleep -Seconds 30
}
# And enough free RAM for Qwen3-4B (no more than 10 minutes).
$deadline = (Get-Date).AddMinutes(10)
while ([math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) -lt 6) {
    if ((Get-Date) -ge $deadline) { Write-Host 'PENDING: less than 6 GB of RAM free.'; exit 2 }
    Start-Sleep -Seconds 30
}

$proc = $null
$switch = 'Buscar en internet desde el chat'
$cu = [char]0xE1; $ue = [char]0xFA; $oe = [char]0xF3
$question = [string][char]0xBF + "Cu${cu}l es la ${ue}ltima versi${oe}n estable de Rust y cu${cu}ndo sali${oe}? B${ue}scalo en internet."
try {
    $proc = Start-App @('--start')
    $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
    $null = Wait-Until { Ui-Has 'Mensaje' } 60

    # 1. The switch exists and is off by default: nothing saved.
    Check 'Settings has the web search switch' { Go-Settings $switch }
    if (-not (Ui-Has $switch)) { Write-Host ('window names: ' + ((@(Ui-NamesStarting '') | Select-Object -First 40) -join ' | ')) }
    Check 'the web search is off by default (no file saved)' { -not (Test-Path (Join-Path $tmp 'iamule-app-search.txt')) }
    $null = Go-Page 'Inicio' 'Mensaje'

    # 2. Switch off: an answer, no search, no "Buscado:".
    Check 'with the switch off a current question is answered' { Ask $question ($StartTimeoutMinutes * 60) }
    Check 'with the switch off no search is saved or shown' {
        $c = Chat-Json
        (@($c.messages | Where-Object { $_.role -eq 'search' }).Count -eq 0) -and (@(Ui-NamesStarting 'Buscado:').Count -eq 0)
    }

    # 3. Switch on, a new chat, the same question.
    $null = Go-Settings $switch
    $null = Try-Invoke $switch
    Check 'turning the switch on saves "on"' {
        Wait-Until { (Test-Path (Join-Path $tmp 'iamule-app-search.txt')) -and ((Get-Content (Join-Path $tmp 'iamule-app-search.txt') -Raw).Trim() -eq 'on') } 15
    }
    $null = Go-Page 'Inicio' '+ Nuevo chat'
    $null = Try-Invoke '+ Nuevo chat'
    Start-Sleep -Seconds 1
    $answered = Ask $question 600 -NewChat
    Check 'with the switch on the question is answered' { $answered }
    $c = Chat-Json
    $searches = @($c.messages | Where-Object { $_.role -eq 'search' })
    $last = @($c.messages | Where-Object { $_.role -eq 'assistant' }) | Select-Object -Last 1
    Record 'search' @{ searches = $searches.Count; query = $searches[0].search.query; sources = @($searches[0].search.sources).Count; answer = $last.content; model = $last.model }
    Check 'the chat saved a search with sources' { ($searches.Count -ge 1) -and (@($searches[0].search.sources).Count -gt 0) }
    Check 'the answer cites the sources as links' { $last.content -match '\]\(http' }
    $row = @(Ui-NamesStarting 'Buscado: ') | Select-Object -First 1
    Check 'the window shows a "Buscado: ..." row' { [bool]$row }
    if ($row) { $null = Try-Invoke $row; Start-Sleep -Seconds 1 }
    Screenshot $proc.Id '160-e2e-buscado.png'

    # 4. The real-search tests, against the API of this node.
    Set-Location $repo
    $chosen = (Api-Status).model.chosen
    if ($chosen) { $env:IAMULE_TEST_MODEL_NAME = $chosen }
    # cmd redirects as plain text (PowerShell 5.1 would write UTF-16 and wrap stderr in errors).
    $log = Join-Path $OutDir '160-search-real.log'
    cmd.exe /c "cargo test --release -p iamule-desktop --test search_real -- --ignored --test-threads=1 --nocapture > ""$log"" 2>&1"
    Check 'the real-search tests passed' { $LASTEXITCODE -eq 0 }
    Record 'searchRealLines' @(Get-Content $log -Encoding UTF8 | Where-Object { $_ -like 'RESULT |*' } | ForEach-Object { [string]$_ })
}
catch { Fail 'the script itself' "$_ at line $($_.InvocationInfo.ScriptLineNumber)" }
finally {
    Quit-App
    if ($proc) { $null = Wait-Until { -not (Alive $proc.Id) } 60 }
    Check 'the ports are free again' { Wait-Until { (Test-P2pPortFree 4667) -and (Test-P2pPortFree 4668) } 60 }
    $results | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $OutDir 'iamule-160-e2e.json') -Encoding UTF8
}

Set-Location $repo
if ($script:failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
