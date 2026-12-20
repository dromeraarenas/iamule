# Screenshots of every page of the desktop app in dark and light (no node, no model needed):
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-pages.ps1 `
#       -App target\release\iamule-app.exe -Models <models folder> -OutDir docs\issue-150 -Prefix despues
#
# Writes <Prefix>-<page>-<oscuro|claro>.png.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [string]$Prefix = 'despues'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'shot-pages'
. "$PSScriptRoot\e2e-common.ps1"

$themeFile = Join-Path $tmp 'iamule-app-theme.txt'
$pages = @('home', 'network', 'models', 'downloads', 'credits', 'settings', 'about')
foreach ($theme in @(@('dark', 'oscuro'), @('light', 'claro'))) {
    Set-Content -Path $themeFile -Value $theme[0]
    foreach ($page in $pages) {
        $proc = Start-App @('--no-start', '--page', $page)
        $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
        $null = Wait-Until { Ui-Has 'Ajustes' } 30
        Start-Sleep -Seconds 2
        Screenshot $proc.Id "$Prefix-$page-$($theme[1]).png"
        Quit-App
        Check "the app closes ($page, $($theme[0]))" { Wait-Until { -not (Alive $proc.Id) } 30 }
    }
}

Set-Location $repo
if ($script:failed) { exit 1 }
