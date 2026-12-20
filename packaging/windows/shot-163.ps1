# Screenshots of every page of the desktop app in one language (no node, no model needed),
# dark theme:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-163.ps1 `
#       -App dist\iamule-app.exe -Models C:\IAMule\models-small -OutDir docs\issue-163 -Lang en
#
# Writes 163-<page>-<en|es>.png.
#
# Keep the UTF-8 BOM of this file (see shot-161.ps1).
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [ValidateSet('en', 'es')][string]$Lang = 'es'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'shot-163'
. "$PSScriptRoot\e2e-common.ps1"

# The name of the Settings button of the sidebar, in each language: the window is ready when it shows.
$ready = @{ en = 'Settings'; es = 'Ajustes' }[$Lang]
$pages = @('home', 'network', 'models', 'downloads', 'credits', 'settings', 'about')
Set-Content -Path (Join-Path $tmp 'iamule-app-theme.txt') -Value 'dark'
foreach ($page in $pages) {
    $proc = Start-App @('--no-start', '--page', $page)
    $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
    $null = Wait-Until { Ui-Has $ready } 30
    Check "the window speaks $Lang ($page)" { Ui-Has $ready }
    Start-Sleep -Seconds 2
    Screenshot $proc.Id "163-$page-$Lang.png"
    Quit-App
    Check "the app closes ($page)" { Wait-Until { -not (Alive $proc.Id) } 30 }
}

Set-Location $repo
if ($script:failed) { exit 1 }