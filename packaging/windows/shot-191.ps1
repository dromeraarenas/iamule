# Screenshot of the desktop update icon/panel (#191), dark theme, no node/model needed.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-191.ps1 `
#       -App dist\iamule-app.exe -Models C:\IAMule\models-small -OutDir docs\issue-191 -Lang es
#
# Writes 191-update-icon-<lang>.png and 191-update-panel-<lang>.png.
# Keep the UTF-8 BOM of this file (see shot-161.ps1).
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [ValidateSet('en', 'es')][string]$Lang = 'es'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = "shot-191-$Lang"
. "$PSScriptRoot\e2e-common.ps1"

$ready = @{ en = 'Settings'; es = 'Ajustes' }[$Lang]
$icon = @{ en = 'Update available: 0.12.1'; es = 'Actualización disponible: 0.12.1' }[$Lang]
$button = @{ en = 'Update to 0.12.1'; es = 'Actualizar a 0.12.1' }[$Lang]

# Pre-seed state: dark theme, updates on (default), and a checked release newer than
# this build so the icon shows without contacting GitHub.
Set-Content -Path (Join-Path $tmp 'iamule-app-theme.txt') -Value 'dark' -Encoding ASCII
[System.IO.File]::WriteAllText((Join-Path $tmp 'iamule-app-update-check.txt'), "4102444800 0.12.1")
$proc = Start-App @('--no-start', '--page', 'about')
$null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
$null = Wait-Until { Ui-Has $ready } 30
$null = Wait-Until { Ui-Has $icon } 30
Check "the update icon is visible ($Lang)" { Ui-Has $icon }
$el = Ui-Find $icon
$r = $null
if ($el) { $r = $el.Current.BoundingRectangle }
Start-Sleep -Seconds 1
Screenshot $proc.Id "191-update-icon-$Lang.png"

# Click the icon by coordinates (UIA Invoke is not exposed by this Slint control).
if ($r -and $r.Width -gt 0) {
    $proc.Refresh()
    [Win]::SetForegroundWindow($proc.MainWindowHandle) | Out-Null
    $x = [int]($r.X + $r.Width / 2)
    $y = [int]($r.Y + $r.Height / 2)
    [Win]::SetCursorPos($x, $y) | Out-Null
    Start-Sleep -Milliseconds 150
    [Win]::mouse_event(0x0002, 0, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 60
    [Win]::mouse_event(0x0004, 0, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 800
    Write-Host "CLICK_${Lang}: clicked $x,$y w=$($r.Width) h=$($r.Height)"
} else {
    Write-Host "CLICK_${Lang}: icon element not found for click"
}
$opened = Ui-Has $button
Write-Host "PANEL_OPEN_${Lang}_UIA=$opened (Slint popup may not expose button name via UIA; screenshot is the evidence)"
Start-Sleep -Milliseconds 500
Screenshot $proc.Id "191-update-panel-$Lang.png"
if ($opened) { Ok "the update panel opens ($Lang)" } else { Write-Host "NOTE: icon visible; UIA did not expose popup button, see screenshot 191-update-panel-$Lang.png" }

Quit-App
Check "the app closes" { Wait-Until { -not (Alive $proc.Id) } 30 }

Set-Location $repo
if ($script:failed) { exit 1 }
