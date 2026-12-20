# Screenshots of Home and Settings in dark and light (no node, no model needed), plus,
# with -Prefix despues, a check of the sidebar theme switch and its persistence:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-149.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs\issue-149 `
#       -Prefix antes
#
# Writes 149-<Prefix>-inicio-<oscuro|claro>.png and 149-<Prefix>-ajustes-<oscuro|claro>.png.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [ValidateSet('antes', 'despues', 'prueba')][string]$Prefix = 'despues'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'shot-149'
. "$PSScriptRoot\e2e-common.ps1"

$themeFile = Join-Path $tmp 'iamule-app-theme.txt'
foreach ($theme in @(@('dark', 'oscuro'), @('light', 'claro'))) {
    Set-Content -Path $themeFile -Value $theme[0]
    foreach ($page in @(@('home', 'inicio'), @('settings', 'ajustes'))) {
        $proc = Start-App @('--no-start', '--page', $page[0])
        $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
        $null = Wait-Until { Ui-Has 'Ajustes' } 30
        Start-Sleep -Seconds 2
        Screenshot $proc.Id "149-$Prefix-$($page[1])-$($theme[1]).png"
        Quit-App
        Check "the app closes ($($page[0]), $($theme[0]))" { Wait-Until { -not (Alive $proc.Id) } 30 }
    }
}

if ($Prefix -eq 'despues') {
    # The switch turns dark into light at once and saves it.
    Set-Content -Path $themeFile -Value 'dark'
    $proc = Start-App @('--no-start')
    $null = Wait-Until { Ui-Has 'Tema oscuro' } 30
    Check 'the theme switch is outside Settings' { Ui-Has 'Tema oscuro' }
    Check 'the switch is toggled' { Ui-Invoke 'Tema oscuro' }
    Check 'the theme file says light' { Wait-Until { (Get-Content $themeFile -Raw).Trim() -eq 'light' } 10 }
    Start-Sleep -Seconds 2
    Screenshot $proc.Id '149-despues-interruptor-claro.png'
    Quit-App
    $null = Wait-Until { -not (Alive $proc.Id) } 30

    # The choice survives a restart, and the gear opens the grouped Settings page.
    $proc = Start-App @('--no-start')
    $null = Wait-Until { Ui-Has 'Tema oscuro' } 30
    Check 'the theme is still light after a restart' {
        $toggle = $null
        (Ui-Find 'Tema oscuro').TryGetCurrentPattern([Windows.Automation.TogglePattern]::Pattern, [ref]$toggle) -and
            $toggle.Current.ToggleState -eq 'Off' -and (Get-Content $themeFile -Raw).Trim() -eq 'light'
    }
    Screenshot $proc.Id '149-despues-reinicio-claro.png'
    Check 'the gear button opens Settings' { Ui-Invoke 'Ajustes' }
    Check 'Settings shows its first four sections' {
        Wait-Until {
            (Ui-Has 'Sección Apariencia') -and (Ui-Has 'Sección Red') -and (Ui-Has 'Sección Modelos y carpetas') -and
            (Ui-Has 'Sección Rendimiento y GPU')
        } 15
    }
    # The fifth card sits below the fold of the default window: scroll down to it.
    Check 'Settings reaches its fifth section by scrolling' {
        Wait-Until { Ui-Wheel -5; Ui-Has 'Sección Avanzado' } 15
    }
    Quit-App
    $null = Wait-Until { -not (Alive $proc.Id) } 30

    # From "system" the switch goes to an explicit theme.
    Set-Content -Path $themeFile -Value 'system'
    $proc = Start-App @('--no-start')
    $null = Wait-Until { Ui-Has 'Tema oscuro' } 30
    Check 'the switch is toggled from system' { Ui-Invoke 'Tema oscuro' }
    Check 'system becomes an explicit theme' { Wait-Until { (Get-Content $themeFile -Raw).Trim() -in 'light', 'dark' } 10 }
    Quit-App
    $null = Wait-Until { -not (Alive $proc.Id) } 30
}

Set-Location $repo
if ($script:failed) { exit 1 }
