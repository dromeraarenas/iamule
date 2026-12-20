# End-to-end test of the language selector of the desktop app on Windows: Settings ->
# Appearance -> Language -> English changes the window at once, the choice is saved, and a
# new start of the app is still in English. No node and no model: the app starts with
# --no-start in a temp folder with its own identity, nothing of the user's touched.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-163.ps1 `
#       -App dist\iamule-app.exe -Models C:\IAMule\models-small -OutDir C:\IAMule\auto\scratch163
#
# Exit code 0 only if every check says ok.
#
# Keep the UTF-8 BOM of this file (see shot-161.ps1).
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'test-163'
# The app decides the language itself here: IAMULE_LANG stays unset.
$Lang = 'saved'
. "$PSScriptRoot\e2e-common.ps1"

$languageFile = Join-Path $tmp 'iamule-app-language.txt'
function Saved-Language { if (Test-Path $languageFile) { (Get-Content $languageFile -Raw).Trim() } }
function Start-Settings {
    $script:proc = Start-App @('--no-start', '--page', 'settings')
    $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
    $null = Wait-Until { (Ui-Has 'Ajustes') -or (Ui-Has 'Settings') } 30
}

try {
    # 1. Starts in Spanish because the saved choice says so.
    Set-Content -Path $languageFile -Value 'es' -NoNewline
    Start-Settings
    Check 'it starts in Spanish with the saved choice' { (Ui-Has 'Ajustes') -and (Ui-Has 'Idioma') -and -not (Ui-Has 'Settings') }
    Screenshot $proc.Id '163-e2e-es.png'

    # 2. Choosing English changes the window at once, with no restart.
    Check 'choosing English through the selector' { Ui-SetValue 'Idioma' 'English' }
    Check 'the window is in English at once' { Wait-Until { (Ui-Has 'Settings') -and (Ui-Has 'Language') -and -not (Ui-Has 'Ajustes') } 10 }
    Check 'the choice is saved' { (Saved-Language) -eq 'en' }
    Screenshot $proc.Id '163-e2e-en.png'
    Quit-App
    Check 'the app closes (first run)' { Wait-Until { -not (Alive $proc.Id) } 30 }

    # 3. A new start is still in English.
    Start-Settings
    Check 'a new start is still in English' { (Ui-Has 'Settings') -and -not (Ui-Has 'Ajustes') }

    # 4. And back to Spanish.
    Check 'choosing Spanish again' { Ui-SetValue 'Language' ('Espa' + [char]0xF1 + 'ol') }
    Check 'the window is in Spanish again' { Wait-Until { (Ui-Has 'Ajustes') -and -not (Ui-Has 'Settings') } 10 }
    Check 'the choice is saved again' { (Saved-Language) -eq 'es' }
    Quit-App
    Check 'the app closes (second run)' { Wait-Until { -not (Alive $proc.Id) } 30 }
} finally {
    if ($proc -and (Alive $proc.Id)) { Quit-App }
}

Set-Location $repo
if ($script:failed) { exit 1 }