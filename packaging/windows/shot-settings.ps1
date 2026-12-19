# Screenshots of the Settings screen in dark and light, no node and no model needed:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-settings.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs `
#       -Scale 1.5 -Prefix despues
#
# Writes iamule-app-ajustes-<Prefix>-oscuro-<percent>.png and ...-claro-<percent>.png.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [string]$Prefix = 'despues'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'settings-shot'
. "$PSScriptRoot\e2e-common.ps1"

$percent = [int]($Scale * 100)
$proc = Start-App @('--no-start', '--page', 'settings')
$null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
$null = Wait-Until { Ui-Has 'Tema' } 30
Start-Sleep -Seconds 2
Screenshot $proc.Id "iamule-app-ajustes-$Prefix-oscuro-$percent.png"
Check 'the theme switches to light' { (Ui-SetValue 'Tema' 'Claro') -eq $true }
Start-Sleep -Seconds 2
Screenshot $proc.Id "iamule-app-ajustes-$Prefix-claro-$percent.png"
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) } 30
Set-Location $repo
if ($script:failed) { exit 1 }
