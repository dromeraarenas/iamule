# Screenshot of the Models screen with the catalogue rows, the node runs on an empty
# models folder, so the catalogue lists every card and nothing loads:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-models.ps1 `
#       -App target\release\iamule-app.exe -Models C:\empty\folder -OutDir docs `
#       -Row Inkling-2-Mini
#
# Writes iamule-app-modelos-<Row>.png. Exit code 1 if the row never shows up.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [string]$Row = 'Inkling-2-Mini'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'models-shot'
. "$PSScriptRoot\e2e-common.ps1"

$proc = Start-App @('--page', 'models')
$null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
# The window only exposes what is on screen: wait for a catalogue row, then scroll down to the row.
$null = Wait-Until { Ui-Has 'Qwen3-4B' } 60
Check "the Models screen lists $Row" {
    $found = Ui-Has $Row
    for ($i = 0; -not $found -and $i -lt 40; $i++) { Ui-Wheel -3; $found = Ui-Has $Row }
    $found
}
Start-Sleep -Seconds 2
Screenshot $proc.Id "iamule-app-modelos-$Row.png"
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) } 30
Set-Location $repo
if ($script:failed) { exit 1 }
