# Screenshots of the issue #116 screens (menu hints, node hint, About, Downloads, Home) in
# dark and light:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-116.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir shots `
#       -Scale 1.5 -Prefix despues
#
# Writes 116-<shot>-<Prefix>-oscuro|claro-<percent>.png.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [string]$Prefix = 'despues'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'shot-116'
. "$PSScriptRoot\e2e-common.ps1"

$percent = [int]($Scale * 100)
foreach ($theme in @(@('dark', 'oscuro'), @('light', 'claro'))) {
    $t = $theme[1]
    Set-Content -Path (Join-Path $tmp 'iamule-app-theme.txt') -Value $theme[0]
    # --start suits the old binary and the new one (where it does nothing).
    $proc = Start-App @('--start', '--page', 'home')
    $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
    $up = Wait-Until { $s = Api-Status; $s -and $s.models -and @($s.models).Count -gt 0 } 480
    if (-not $up) { Fail "the node answers with models ($t)"; Quit-App; continue }
    Start-Sleep -Seconds 2
    Check "network page ($t)" { Ui-Invoke 'Red' }
    Check "hover Descargas ($t)" { Ui-Hover 'Descargas' }
    Screenshot $proc.Id "116-menu-$Prefix-$t-$percent.png"
    Check "hover Acerca de ($t)" { Ui-Hover 'Acerca de' }
    Screenshot $proc.Id "116-menu-abajo-$Prefix-$t-$percent.png"
    Check "hover node button ($t)" { Ui-Hover 'Parar nodo' }
    Screenshot $proc.Id "116-nodo-$Prefix-$t-$percent.png"
    Check "about page ($t)" { Ui-Invoke 'Acerca de' }
    Start-Sleep -Seconds 1
    Screenshot $proc.Id "116-acerca-$Prefix-$t-$percent.png"
    Check "downloads page ($t)" { Ui-Invoke 'Descargas' }
    Start-Sleep -Seconds 1
    Screenshot $proc.Id "116-descargas-$Prefix-$t-$percent.png"
    Check "home page ($t)" { Ui-Invoke 'Inicio' }
    Start-Sleep -Seconds 1
    Screenshot $proc.Id "116-inicio-$Prefix-$t-$percent.png"
    Quit-App
    $null = Wait-Until { -not (Alive $proc.Id) -and (Descendants $proc.Id).Count -eq 0 } 60
}
Set-Location $repo
if ($script:failed) { exit 1 }
