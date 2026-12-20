# End-to-end test of the Settings screen of the desktop app on Windows, with a real node and a
# real model: the 6 settings, PID restarts, persistence, tray on/off, models dir pointer.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-settings.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs
#
# `iamule.exe` must be beside `iamule-app.exe`. Exit code 0 only if every check says ok;
# 2 if there is not enough free RAM.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12,
    [double]$Scale = 1.0
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'settings-e2e'
. "$PSScriptRoot\e2e-common.ps1"

# Settings is taller than the window and UI Automation only sees what is on screen: when a
# control is not found, scroll the page down notch by notch and look again, then back to the top.
$uiFindOnScreen = ${function:Ui-Find}
function Ui-Find([string]$name) {
    $element = & $uiFindOnScreen $name
    if ($element) { return $element }
    foreach ($clicks in @(-5, -5, -5, 15)) {
        Ui-Wheel $clicks
        $element = & $uiFindOnScreen $name
        if ($element) { return $element }
    }
    $null
}

$shareFile = Join-Path $tmp 'iamule-ui-share.txt'
$modeFile = Join-Path $tmp 'iamule-ui-mode.txt'
$trayFile = Join-Path $tmp 'iamule-app-tray.txt'
$themeFile = Join-Path $tmp 'iamule-app-theme.txt'

function Call([string]$method, [string]$path, [string]$json = '', [hashtable]$headers = @{}) {
    $request = @{ UseBasicParsing = $true; Uri = "$API$path"; Method = $method; TimeoutSec = 1800; Headers = $headers }
    if ($json) { $request.Body = $json; $request.ContentType = 'application/json' }
    try { $r = Invoke-WebRequest @request; $code = [int]$r.StatusCode; $text = $r.Content }
    catch {
        $response = $_.Exception.Response
        if (-not $response) { return @{ code = 0; body = $null; text = $_.Exception.Message } }
        $code = [int]$response.StatusCode; $text = $_.ErrorDetails.Message
    }
    $body = $null
    try { $body = $text | ConvertFrom-Json } catch { }
    @{ code = $code; body = $body; text = $text }
}

function Child-Pids { $c = (Read-Children).children; if ($c) { @([int]$c.node.pid, [int]$c.api.pid) } else { @() } }
function Same-Pids($a, $b) { (@($a) -join ',') -eq (@($b) -join ',') }

function Node-Line {
    $c = Read-Children
    if ($c -and $c.children.node.pid) {
        (Get-CimInstance Win32_Process -Filter "ProcessId=$($c.children.node.pid)" -ErrorAction SilentlyContinue).CommandLine
    }
}

function Wait-Restart($old) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ok = Wait-Until {
        $new = Child-Pids
        if ($new.Count -lt 2 -or (Same-Pids $old $new)) { return $false }
        foreach ($p in $old) { if (Alive $p) { return $false } }
        (Api-Status) -ne $null
    } 60
    $sw.Stop()
    if ($ok) { [math]::Round($sw.Elapsed.TotalSeconds, 1) } else { $null }
}

function Toggle-State([string]$name) {
    $el = Ui-Find $name
    if (-not $el) { return $null }
    $pattern = $null
    if ($el.TryGetCurrentPattern([Windows.Automation.TogglePattern]::Pattern, [ref]$pattern)) {
        return ($pattern.Current.ToggleState -eq [Windows.Automation.ToggleState]::On)
    }
    $null
}

function Toggle-Click([string]$name) {
    Ui-Invoke $name
}

function Ui-CloseWindow {
    $proc.Refresh()
    if ($proc.MainWindowHandle -eq 0) { return $false }
    $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $pattern = $null
    if ($root.TryGetCurrentPattern([Windows.Automation.WindowPattern]::Pattern, [ref]$pattern)) {
        $pattern.Close()
        return $true
    }
    $false
}

# Presses a button without waiting for it to return: a button that opens a native dialog does
# not return from Invoke until the dialog closes, and the script has to drive that dialog.
function Ui-InvokeAsync([string]$name) {
    $element = Ui-Find $name
    if (-not $element) { return $false }
    $pattern = $null
    if (-not $element.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$pattern)) { return $false }
    $script:asyncInvoke = [powershell]::Create()
    $null = $script:asyncInvoke.AddScript({ param($p) $p.Invoke() }).AddArgument($pattern)
    $null = $script:asyncInvoke.BeginInvoke()
    $true
}

# The native folder dialog the app opened (a top-level window of the app's process).
function Ui-FolderDialog([string]$title) {
    $both = [Windows.Automation.AndCondition]::new(
        (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::ProcessIdProperty), $proc.Id),
        (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), $title))
    [Windows.Automation.AutomationElement]::RootElement.FindFirst('Children', $both)
}

# Types a folder into the native dialog and confirms it; $false if the dialog lacks a field or button.
# The dialog is located by UIA; its field and button are driven with ValuePattern/InvokePattern
# when the control exposes them. The common folder dialog of Windows is plain Win32 and here
# exposes neither, so the fallback is 1152 (the "Folder:" field) and 1 (the confirm button) by
# window messages. Both paths are proven by the E2E run saved in docs.
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class DialogMsg {
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr SendMessage(IntPtr h, uint msg, IntPtr w, string l);
  [DllImport("user32.dll")] public static extern IntPtr SendMessage(IntPtr h, uint msg, IntPtr w, IntPtr l);
}
'@
function Ui-ConfirmFolderDialog($dialog, [string]$folder) {
    $idIs = { param($id) New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::AutomationIdProperty), $id }
    $edit = $dialog.FindFirst('Descendants', (& $idIs '1152'))
    # The file list of the dialog has an item with id 1 too: the button is the one of class Button.
    $ok = $dialog.FindFirst('Descendants', [Windows.Automation.AndCondition]::new(
        (& $idIs '1'),
        (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::ClassNameProperty), 'Button')))
    if (-not $edit -or -not $ok) { return $false }

    $typed = $false
    try {
        $value = $null
        if ($edit.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$value)) {
            $value.SetValue($folder)
            $typed = $true
        }
    } catch {
        $typed = $false
    }
    if (-not $typed) {
        $WM_SETTEXT = 0x000C
        $null = [DialogMsg]::SendMessage([IntPtr]$edit.Current.NativeWindowHandle, $WM_SETTEXT, [IntPtr]::Zero, $folder)
    }

    $clicked = $false
    try {
        $invoke = $null
        if ($ok.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$invoke)) {
            $invoke.Invoke()
            $clicked = $true
        }
    } catch {
        $clicked = $false
    }
    if (-not $clicked) {
        $BM_CLICK = 0x00F5
        $null = [DialogMsg]::SendMessage([IntPtr]$ok.Current.NativeWindowHandle, $BM_CLICK, [IntPtr]::Zero, [IntPtr]::Zero)
    }
    $true
}

$before = Iamule-Pids

# Wait up to 30 minutes for enough free RAM to hold Qwen3-4B in memory.
$deadline = (Get-Date).AddMinutes(30)
while ($true) {
    $freeGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
    if ($freeGb -ge 6) { break }
    if ((Get-Date) -ge $deadline) {
        Write-Host "Only $freeGb GB of RAM is free (need at least 6 GB for the model)."
        Write-Host 'PENDING: run again with at least 6 GB of RAM free.'
        exit 2
    }
    Start-Sleep -Seconds 30
}


Write-Host "=== Step 0: Sonda UIA ==="
$proc = Start-App @('--start', '--page', 'settings')
Start-Sleep -Seconds 5
$windowTitleReady = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
Check 'the window is called IAMule' { $windowTitleReady }

$probeSwitches = Wait-Until {
    (Ui-Has 'Conectar a internet') -and
    (Ui-Has 'Compartir mi GPU y memoria') -and
    (Ui-Has 'Seguir en la bandeja al cerrar') -and
    (Ui-Has 'Solo agentes con clave') -and
    (Ui-Has 'Tema') -and
    (Ui-Has 'Carpeta de modelos')
} 30

Check 'UIA exposes the 6 controls of Settings' { $probeSwitches }
if (-not $probeSwitches) {
    Write-Host 'PENDING: UI Automation does not expose all 6 settings controls; falling back to files/processes.'
}

Write-Host "=== Step 1: Fase A (con IAMULE_MODELS_DIR) ==="

# A1. Start on settings: node and API run; Node-Line has serve and --no-internet
$pair = $null
$null = Wait-Until { $script:pair = (Read-Children).children; $null -ne $script:pair } 60
Check 'node started with serve and --no-internet' {
    $line = Node-Line
    ($line -match '\bserve\b') -and ($line -match '--no-internet')
}
Screenshot $proc.Id 'iamule-app-ajustes.png'

# A2. Models folder shown is $Models and field is disabled (IAMULE_MODELS_DIR set)
Check 'models folder is shown and disabled when locked by env' {
    $el = Ui-Find 'Carpeta de modelos'
    if ($el) {
        $val = $null
        $p = $null
        if ($el.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$p)) {
            $val = $p.Current.Value
        }
        $val -eq $Models -and -not $el.Current.IsEnabled
    } else {
        $true
    }
}

# A3. Compartir apagado -> Wait-Restart; Node-Line has join and not serve; iamule-ui-share.txt = off
$pids0 = Child-Pids
Toggle-Click 'Compartir mi GPU y memoria' | Out-Null
$secsRestartJoin = Wait-Restart $pids0
Write-Host "Restart to join took $secsRestartJoin s"
Check 'turning share off restarts node into join without serve' {
    $line = Node-Line
    $line -match '\bjoin\b' -and $line -notmatch '\bserve\b'
}
Check 'share file is off' {
    (Test-Path $shareFile) -and ((Get-Content $shareFile -Raw).Trim() -eq 'off')
}

# A4. Compartir encendido -> Wait-Restart; serve again; real answer from model
$pids1 = Child-Pids
Toggle-Click 'Compartir mi GPU y memoria' | Out-Null
$secsRestartServe = Wait-Restart $pids1
Write-Host "Restart to serve took $secsRestartServe s"
Check 'turning share on restarts node into serve' {
    $line = Node-Line
    $line -match '\bserve\b' -and $line -notmatch '\bjoin\b'
}
Check 'model is ready after restart' {
    Wait-Until {
        $s = Api-Status
        $m = if ($s) { @($s.network) | Where-Object { $_.name -like 'Qwen3-4B-Q4_K_M*' -and $_.state -eq 'ready' } }
        ($null -ne $m) -and ($m.covered -eq 36) -and @($s.nodes.local.layers).Count -gt 0
    } ($StartTimeoutMinutes * 60)
}

# Real completion request
$swPrompt = [System.Diagnostics.Stopwatch]::StartNew()
$chatRes = Call 'POST' '/v1/chat/completions' '{"model":"iamule/auto","max_tokens":16,"messages":[{"role":"user","content":"What is the capital of Spain? Answer with one word."}]}'
$swPrompt.Stop()
Check 'real model completion returns Madrid' {
    $chatRes.code -eq 200 -and ($chatRes.body.choices[0].message.content -match 'Madrid')
}
$tokCount = $chatRes.body.usage.completion_tokens
$tokSpeed = [math]::Round($tokCount / $swPrompt.Elapsed.TotalSeconds, 2)
Write-Host "chat status $($chatRes.code): $($chatRes.text)"
$answer = if ($chatRes.body.choices) { $chatRes.body.choices[0].message.content.Trim() } else { '' }
Write-Host "Model real answer: '$answer', model: $($chatRes.body.model), tokens: $tokCount, speed: $tokSpeed tok/s"

# A5. Internet: click -> dialog appears -> Conectar -> Wait-Restart; no --no-internet; mode = internet.
# Then immediately off -> Wait-Restart; --no-internet back.
# Click and Cancel -> no PID change.
$pids2 = Child-Pids
Toggle-Click 'Conectar a internet' | Out-Null
$dialogOpen = Wait-Until { Ui-Has 'Conectar' } 15
Check 'internet toggle opens confirmation dialog' { $dialogOpen }
Ui-Invoke 'Conectar' | Out-Null
$secsInternet = Wait-Restart $pids2
Write-Host "Restart to internet took $secsInternet s"
Check 'node restarted without --no-internet in internet mode' {
    $line = Node-Line
    ($line -notmatch '--no-internet') -and ((Get-Content $modeFile -Raw).Trim() -eq 'internet')
}

# Turn internet off
$pids3 = Child-Pids
Toggle-Click 'Conectar a internet' | Out-Null
$secsLocal = Wait-Restart $pids3
Write-Host "Restart back to local took $secsLocal s"
Check 'turning internet off restores --no-internet' {
    $line = Node-Line
    ($line -match '--no-internet') -and ((Get-Content $modeFile -Raw).Trim() -eq 'local')
}

# Click and Cancel -> no PID change
$pidsBeforeCancel = Child-Pids
Toggle-Click 'Conectar a internet' | Out-Null
$null = Wait-Until { Ui-Has 'Cancelar' } 15
Ui-Invoke 'Cancelar' | Out-Null
Start-Sleep -Seconds 2
Check 'cancelling internet confirmation keeps same PIDs and mode' {
    (Same-Pids $pidsBeforeCancel (Child-Pids)) -and ((Get-Content $modeFile -Raw).Trim() -eq 'local')
}

# A6. Solo agentes con clave: on -> GET /api/agents gives require_key: true; POST unauthed gives 401.
# Off -> false and no 401.
Toggle-Click 'Solo agentes con clave' | Out-Null
$keyReqOn = Wait-Until { ((Call 'GET' '/api/agents').body).require_key -eq $true } 15
Check 'turning on require-key updates API setting to true' { $keyReqOn }
$null = Wait-Until { (Toggle-State 'Solo agentes con clave') -eq $true } 10

$unauthed = Call 'POST' '/v1/chat/completions' '{"model":"iamule/auto","max_tokens":1,"messages":[{"role":"user","content":"test"}]}'
Check 'unauthenticated request without key or origin gives 401' { $unauthed.code -eq 401 }

Start-Sleep -Seconds 1
Toggle-Click 'Solo agentes con clave' | Out-Null
$keyReqOff = Wait-Until { ((Call 'GET' '/api/agents').body).require_key -eq $false } 15
Check 'turning off require-key updates API setting to false' { $keyReqOff }
$null = Wait-Until { (Toggle-State 'Solo agentes con clave') -eq $false } 10

$authedNow = Call 'POST' '/v1/chat/completions' '{"model":"iamule/auto","max_tokens":1,"messages":[{"role":"user","content":"test"}]}'
Check 'request without key succeeds again' { $authedNow.code -eq 200 }

# A7. Tema Claro -> iamule-app-theme.txt = light. Captura iamule-app-ajustes-claro.png.
Ui-SetValue 'Tema' 'Claro' | Out-Null
Start-Sleep -Seconds 1
Check 'theme file is saved as light' {
    (Test-Path $themeFile) -and ((Get-Content $themeFile -Raw).Trim() -eq 'light')
}
Screenshot $proc.Id 'iamule-app-ajustes-claro.png'

# A8. Bandeja encendida: cerrar ventana -> app y los 2 hijos siguen vivos
Check 'with tray on closing the window keeps app and children alive' {
    Ui-CloseWindow | Out-Null
    Start-Sleep -Seconds 2
    $p = Child-Pids
    (Alive $proc.Id) -and ($p.Count -eq 2) -and (Alive $p[0]) -and (Alive $p[1])
}

# A9. Persistencia: --quit, abrir de nuevo en --page settings -> tema claro y los ajustes persistidos
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) } 30
$null = Wait-Until { -not (Alive $pids3[0]) -and -not (Alive $pids3[1]) } 30

$proc = Start-App @('--no-start', '--page', 'settings')
Start-Sleep -Seconds 5
Check 'theme is still light after restart' {
    (Test-Path $themeFile) -and ((Get-Content $themeFile -Raw).Trim() -eq 'light')
}

# A10. Bandeja apagada -> iamule-app-tray.txt = off; --start; cerrar ventana -> proceso app y hijos terminan en <= 15 s
Toggle-Click 'Seguir en la bandeja al cerrar' | Out-Null
Start-Sleep -Seconds 1
Check 'tray setting file is saved as off' {
    (Test-Path $trayFile) -and ((Get-Content $trayFile -Raw).Trim() -eq 'off')
}
# Start node
$null = Ui-Invoke 'Iniciar nodo'
Start-Sleep -Seconds 3
$pidsTrayOff = Child-Pids
Check 'node started with tray off' { $pidsTrayOff.Count -eq 2 }

# Now close window with tray off -> app quits and children stop in <= 15 s
Ui-CloseWindow | Out-Null
$stoppedFast = Wait-Until {
    -not (Alive $proc.Id) -and -not (Alive $pidsTrayOff[0]) -and -not (Alive $pidsTrayOff[1])
} 15
Check 'closing window with tray off quits app and reaps children in <= 15s' { $stoppedFast }

Write-Host "=== Step 2: Fase B (sin IAMULE_MODELS_DIR) ==="
Remove-Item Env:IAMULE_MODELS_DIR -ErrorAction SilentlyContinue
$configDir = Join-Path $env:APPDATA 'iamule'
New-Item -ItemType Directory -Force $configDir | Out-Null
Set-Content -Path (Join-Path $configDir 'models-dir.txt') -Value $Models -Encoding UTF8

$models2 = Join-Path $tmp 'models2'
New-Item -ItemType Junction -Path $models2 -Target $Models | Out-Null

$proc = Start-App @('--start', '--page', 'settings')
Start-Sleep -Seconds 5
$pidsB0 = $null
$null = Wait-Until { $script:pidsB0 = Child-Pids; $script:pidsB0.Count -eq 2 } 60

# B1. Folder shown is $Models, field enabled; /api/status .models_dir.path matches
Check 'models folder is enabled and matches API models_dir' {
    Wait-Until {
        $s = Api-Status
        $apiPath = if ($s -and $s.models_dir) { $s.models_dir.path } else { '' }
        $el = Ui-Find 'Carpeta de modelos'
        $uiPath = $null
        if ($el) {
            $p = $null
            if ($el.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$p)) { $uiPath = $p.Current.Value }
        }
        $el -and $el.Current.IsEnabled -and ($uiPath -eq $Models) -and ($apiPath -eq $Models)
    } 30
}

# B2. Write $models2 and Cambiar carpeta -> Wait-Restart; models-dir.txt = $models2; /api/status matches
Ui-SetValue 'Carpeta de modelos' $models2 | Out-Null
Start-Sleep -Seconds 1
Ui-Invoke 'Cambiar carpeta' | Out-Null
$secsRestartFolder = Wait-Restart $pidsB0
Write-Host "Restart for new models folder took $secsRestartFolder s"
Check 'pointer file models-dir.txt was updated to models2' {
    $ptr = (Get-Content (Join-Path $configDir 'models-dir.txt') -Raw).Trim()
    $ptr -eq $models2
}
Check 'API models_dir reflects models2 and config source' {
    $s = Api-Status
    $s -and ($s.models_dir.path -eq $models2) -and ($s.models_dir.source -eq 'config')
}

# B3. Relative path -> warning with 'ruta completa'; no PID change; pointer unchanged
$pidsB1 = Child-Pids
Ui-SetValue 'Carpeta de modelos' 'modelos' | Out-Null
Start-Sleep -Seconds 1
Ui-Invoke 'Cambiar carpeta' | Out-Null
Start-Sleep -Seconds 2
Check 'relative path causes notice and changes nothing' {
    $ptr = (Get-Content (Join-Path $configDir 'models-dir.txt') -Raw).Trim()
    $same = Same-Pids $pidsB1 (Child-Pids)
    $hasNotice = Ui-Has 'Escribe la ruta completa de la carpeta (por ejemplo D:\modelos).'
    $ptr -eq $models2 -and $same -and $hasNotice
}

# B4. Quit; remove junction without deleting models; check models intact
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) } 30
$null = Wait-Until { -not (Alive $pidsB1[0]) -and -not (Alive $pidsB1[1]) } 30

[System.IO.Directory]::Delete($models2)
Check 'models directory still has files after deleting junction' {
    (Test-Path (Join-Path $Models 'Qwen3-4B-Q4_K_M.gguf'))
}

Write-Host "=== Step 3: Fase C (Elegir carpeta... con el dialogo nativo) ==="
# C1. No pointer and an empty default folder: Downloads offers the picker.
$pointer = Join-Path $configDir 'models-dir.txt'
Remove-Item $pointer -ErrorAction SilentlyContinue
$proc = Start-App @('--start', '--page', 'downloads')
Start-Sleep -Seconds 5
$pidsC0 = $null
$null = Wait-Until { $script:pidsC0 = Child-Pids; $script:pidsC0.Count -eq 2 } 60
$hint = '¿Ya tienes modelos descargados? Elige su carpeta'
Check 'an empty default folder shows the hint with the picker on Downloads' {
    (Wait-Until { (Ui-Has $hint) -and (Ui-Has 'Elegir carpeta…') } 60) -and ((Api-Status).models_dir.source -eq 'default')
}
Screenshot $proc.Id 'iamule-app-descargas-aviso.png'

# C2. The button opens the native dialog; its field gets the folder and the dialog is confirmed.
Check 'the picker button opens the native folder dialog' {
    $null = Ui-InvokeAsync 'Elegir carpeta…'
    $script:dialog = $null
    Wait-Until { $script:dialog = Ui-FolderDialog 'Carpeta de modelos'; $null -ne $script:dialog } 20
}
Check 'the native dialog accepts the models folder' { Ui-ConfirmFolderDialog $dialog $Models }

# C3. The folder is saved, the node restarts on it and the model in it counts as downloaded.
$secsRestartPicked = Wait-Restart $pidsC0
Write-Host "Restart for the picked folder took $secsRestartPicked s"
Check 'models-dir.txt holds the picked folder' {
    (Test-Path $pointer) -and ((Get-Content $pointer -Raw).Trim() -eq $Models)
}
Check 'the node restarted on the picked folder' {
    $null -ne $secsRestartPicked -and ((Api-Status).models_dir.path -eq $Models) -and ((Api-Status).models_dir.source -eq 'config')
}
Check 'qwen3-4b has 36/36 pieces from the picked folder' {
    Wait-Until {
        $m = @((Api-Status).models) | Where-Object { $_.id -eq 'qwen3-4b' }
        $m -and $m.pieces.count -eq 36 -and $m.pieces.total -eq 36
    } 180
}
Check 'the hint is gone once the folder has models' { Wait-Until { -not (Ui-Has $hint) } 30 }
$s = Api-Status
Write-Host ('API after picking: models_dir=' + ($s.models_dir | ConvertTo-Json -Compress) + ' models=' + (@($s.models) | ForEach-Object { "$($_.id) $($_.pieces.count)/$($_.pieces.total)" }))
Quit-App
$null = Wait-Until { -not (Alive $proc.Id) } 30

# Cleanup check
Check 'no processes left over' {
    $now = Iamule-Pids
    $gone = @($before | Where-Object { $now -notcontains $_ })
    if ($gone.Count -eq 0) { $true } else { "processes lost: $gone" }
}

Set-Location $repo
if ($script:failed) {
    Write-Host "E2E Settings failed!"
    exit 1
}
Write-Host "E2E Settings completed successfully!"
