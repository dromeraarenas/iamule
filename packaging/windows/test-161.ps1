# End-to-end test of the chat of the desktop app on Windows, with a real node and a real
# model: a question asked right at startup, Markdown, copying, a visible failure with its
# retry, and dead keys (accents) typed with real key presses. Same rules as test-home.ps1: a
# temp folder with its own identity and redirected APPDATA/LOCALAPPDATA, nothing of the
# user's touched, the app stopped only through its own --quit.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-161.ps1 `
#       -App dist\iamule-app.exe -Models C:\IAMule\models-small -OutDir C:\IAMule\auto\scratch161
#
# `iamule.exe` must be beside `iamule-app.exe`. Writes iamule-161-e2e.json with each check.
# Exit code 0 only if every check says ok; 2 if the ports or the RAM stay taken (PENDING).
#
# Keep the UTF-8 BOM of this file (see test-home.ps1).
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [int]$StartTimeoutMinutes = 12,
    # Only checks 4 (up to the failure) and 5: no question at startup, no model needed.
    [switch]$Quick
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = '161-e2e'
. "$PSScriptRoot\e2e-common.ps1"

$results = [ordered]@{}
function Record([string]$name, $value) { $script:results[$name] = $value }
function Latest-Chat { Get-ChildItem (Join-Path $tmp 'iamule-chats') -Filter '*.json' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1 }
function Bubbles { $proc.Refresh(); $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $root.FindAll('Descendants', [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::ControlTypeProperty, [Windows.Automation.ControlType]::Text)) | ForEach-Object { $_.Current.Name } }
# A UIA call can fail while the app is busy answering the click: that is not an exception of the test.
function Try-Invoke([string]$name) { try { Ui-Invoke $name } catch { $false } }
# Slint names the placeholder of the message box "Mensaje" too, and once a chat has messages that Text can come
# before the box in the tree: take the element of that name that holds a value.
function Ui-Editable([string]$name) {
    $proc.Refresh(); $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $all = $root.FindAll('Descendants', (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), $name))
    foreach ($element in $all) { $pattern = $null; if ($element.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$pattern) -and -not $pattern.Current.IsReadOnly) { return $element } }
}
function Ui-SetValue([string]$name, [string]$text) {
    $element = Ui-Editable $name; if (-not $element) { return $false }
    $element.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern).SetValue($text); $true
}
function Ui-Value([string]$name) {
    $element = Ui-Editable $name; if (-not $element) { return $null }
    $element.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern).Current.Value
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
$o = [char]0xF3; $i = [char]0xED
$copyCode = "Copiar c${o}digo"
$mdQuestion = "Responde solo con: un encabezado, una lista de dos puntos con una palabra en negrita y un bloque de c${o}digo de una l${i}nea entre l${i}neas de tres comillas invertidas (``````)"
$you = 'T' + [char]0xFA
try {
    # 1. A question right at startup: no waiting for the node to be ready.
    $proc = Start-App @('--start')
    $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
    $null = Wait-Until { Ui-Has 'Mensaje' } 60
    if (-not $Quick) {
    $sent = (Ui-SetValue 'Mensaje' 'Di hola en una frase') -and (Try-Invoke 'Enviar')
    Check 'the question is sent as soon as the box exists' { $sent }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $sawLoading = $false; $sawFailure = $false; $answered = $false; $seen = @()
    while ($watch.Elapsed.TotalMinutes -lt $StartTimeoutMinutes -and -not $answered) {
        foreach ($name in @('El modelo est' + [char]0xE1 + ' cargando' + [char]0x2026 + ' se reintenta solo')) {
            if (Ui-Has $name) { if (-not $sawLoading) { $seen += ('{0:N0}s: {1}' -f $watch.Elapsed.TotalSeconds, $name) }; $sawLoading = $true }
        }
        if (@(Bubbles) -match '^No se pudo responder') { $sawFailure = $true }
        $file = Latest-Chat
        if ($file) {
            $c = Get-Content $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            if (@($c.messages | Where-Object { $_.role -eq 'assistant' }).Count -gt 0 -and -not (Ui-Has 'Detener')) { $answered = $true }
        }
        Start-Sleep -Seconds 1
    }
    Record 'startup' @{ answered = $answered; sawLoadingNotice = $sawLoading; secondsToAnswer = [math]::Round($watch.Elapsed.TotalSeconds, 1); notices = $seen }
    Check 'the answer arrives and no "No se pudo responder" showed up' { $answered -and -not $sawFailure }
    Write-Host ("startup: loading notice seen = $sawLoading, {0:N1} s to the answer" -f $watch.Elapsed.TotalSeconds)

    # 2. Markdown: no markers on screen, a copy button on the code.
    $null = Ui-SetValue 'Mensaje' $mdQuestion
    $null = Try-Invoke 'Enviar'
    $null = Wait-Until { (Ui-Has $copyCode) -and -not (Ui-Has 'Detener') } 300
    Check 'the answer has a code block with its copy button' { Ui-Has $copyCode }
    # The bubble's accessible name is the Markdown as written (what "Copiar mensaje" copies), so
    # what is drawn is judged on the screenshot below.
    Record 'markdownShot' '161-e2e-markdown.png'
    Screenshot $proc.Id '161-e2e-markdown.png'

    # 3. Copying.
    Check 'Copiar mensaje puts the original text of a message on the clipboard' {
        $null = Try-Invoke 'Copiar mensaje'
        Start-Sleep -Milliseconds 500
        $clip = Get-Clipboard -Raw
        $clip -and $clip.Length -gt 0
    }
    Check 'Copiar chat copies the whole chat, starting with who wrote it' {
        $null = Try-Invoke 'Copiar chat'
        Start-Sleep -Milliseconds 500
        ((Get-Clipboard -Raw) -match "^${you}:") -and ((Get-Clipboard -Raw) -match 'Di hola')
    }
    }

    # 4. A failure shows why and can be retried: stop the node with the switch of the app.
    $null = Try-Invoke 'Parar nodo'
    $null = Wait-Until { Ui-Has 'Iniciar nodo' } 120
    $typed = Ui-SetValue 'Mensaje' 'Una pregunta con el nodo parado'
    Start-Sleep -Milliseconds 500
    $invoked = Try-Invoke 'Enviar'
    Write-Host "failure check: typed=$typed invoked=$invoked"
    $failure = Wait-Until { @(Bubbles) -match '^No se pudo responder' } $(if ($Quick) { 60 } else { 300 })
    if (-not $failure) { Write-Host ('no failure after 300 s; the window says: ' + ((@(Bubbles) | Select-Object -Last 8) -join ' | ')) }
    Check 'the failed question says why' { $failure }
    Check 'Reintentar is offered' { Ui-Has 'Reintentar' }
    if ($Quick) { Screenshot $proc.Id '161-e2e-fallo.png' }
    $null = Try-Invoke 'Iniciar nodo'
    if (-not $Quick) {
    $null = Wait-Until { (Api-Status) -ne $null } ($StartTimeoutMinutes * 60)
    Check 'after starting the node, Reintentar gets an answer' {
        $null = Try-Invoke 'Reintentar'
        Wait-Until { -not (Ui-Has 'Reintentar') -and -not (Ui-Has 'Detener') } 600
    }
    }

    # 5. Dead keys with the Spanish layout, typed as physical keys (scan codes).
    Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class Keys {
  [StructLayout(LayoutKind.Sequential)] public struct KEYBDINPUT { public ushort vk, scan; public uint flags, time; public IntPtr extra; }
  [StructLayout(LayoutKind.Explicit, Size = 40)] public struct INPUT  /* 40 bytes on x64: the union also holds MOUSEINPUT */ { [FieldOffset(0)] public uint type; [FieldOffset(8)] public KEYBDINPUT ki; }
  [DllImport("user32.dll", SetLastError = true)] public static extern uint SendInput(uint n, INPUT[] inputs, int size);
  [DllImport("user32.dll")] public static extern IntPtr LoadKeyboardLayout(string id, uint flags);
  [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint msg, IntPtr w, IntPtr l);
  public static void Tap(ushort scan) { Send(scan, 0); Send(scan, 2); }
  public static void Send(ushort scan, uint up) {
    var i = new INPUT[1]; i[0].type = 1; i[0].ki.scan = scan; i[0].ki.flags = 8 | up;
    SendInput(1, i, Marshal.SizeOf(typeof(INPUT)));
  }
}
'@
    $layout = [Keys]::LoadKeyboardLayout('0000040A', 1)
    [void][Keys]::PostMessage($proc.MainWindowHandle, 0x50, [IntPtr]::Zero, $layout)   # WM_INPUTLANGCHANGEREQUEST
    Start-Sleep -Seconds 1
    $SC = @{ q = 0x10; u = 0x16; e = 0x12; a = 0x1E; n = 0x31; tilde = 0x28; grave = 0x1A; enye = 0x27; shift = 0x2A; space = 0x39 }
    # A key is a name of $SC, or 'shift+name' to hold shift while tapping it.
    function Type-Keys([string[]]$keys) { foreach ($k in $keys) { $p = $k -split '\+'; if ($p.Count -eq 2) { [Keys]::Send([uint16]$SC[$p[0]], 0); [Keys]::Tap([uint16]$SC[$p[1]]); [Keys]::Send([uint16]$SC[$p[0]], 2) } else { [Keys]::Tap([uint16]$SC[$k]) }; Start-Sleep -Milliseconds 80 } }
    function Try-Dead([string]$field, [string[]]$keys, [string]$expected) {
        $null = Ui-SetValue $field ''
        $element = Ui-Editable $field
        # Slint's text fields take no UIA focus: click in the middle of the field instead.
        $r = $element.Current.BoundingRectangle
        [Win]::SetCursorPos([int]($r.X + $r.Width / 2), [int]($r.Y + $r.Height / 2)) | Out-Null
        [Win]::mouse_event(0x0002, 0, 0, 0, [UIntPtr]::Zero); [Win]::mouse_event(0x0004, 0, 0, 0, [UIntPtr]::Zero)
        Start-Sleep -Milliseconds 300
        Type-Keys $keys; Start-Sleep -Milliseconds 400
        $got = Ui-Value $field
        if ($got -ne $expected) { Screenshot $proc.Id '161-e2e-teclas-fallo.png' }
        Write-Host ("dead keys in '{0}': expected '{1}', got '{2}'" -f $field, $expected, $got)
        $got -eq $expected
    }
    $active = [Keys]::LoadKeyboardLayout('0000040A', 0)
    if (-not $active) { Write-Host 'PENDING (entorno): the Spanish layout 0000040A cannot be loaded on this desktop.'; Record 'deadKeys' 'PENDING' }
    else {
        $e = [char]0xE9; $ntilde = [char]0xF1; $uuml = [char]0xFC; $ecirc = [char]0xEA; $egrave = [char]0xE8; $acute = [char]0xB4
        Check 'q, acute, e gives que with its accent' { Try-Dead 'Mensaje' @('q', 'tilde', 'e') ('q' + $e) }
        Check 'the n-tilde key types n-tilde' { Try-Dead 'Mensaje' @('enye') "$ntilde" }
        Check 'shift + acute, u gives u-umlaut' { Try-Dead 'Mensaje' @('shift+tilde', 'u') "$uuml" }
        Check 'shift + grave, e gives e-circumflex' { Try-Dead 'Mensaje' @('shift+grave', 'e') "$ecirc" }
        Check 'grave, e gives e-grave' { Try-Dead 'Mensaje' @('grave', 'e') "$egrave" }
        Check 'acute then space gives the acute alone' { Try-Dead 'Mensaje' @('tilde', 'space') "$acute" }
        # The models folder of Settings is locked here (IAMULE_MODELS_DIR); the fix lives in the winit layer under
        # every text field, so the chat box stands for all of them.
    }
}
catch { Fail 'the script itself' "$_ at line $($_.InvocationInfo.ScriptLineNumber)" }
finally {
    Quit-App
    if ($proc) { $null = Wait-Until { -not (Alive $proc.Id) } 60 }
    $results | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $OutDir 'iamule-161-e2e.json') -Encoding UTF8
}

Set-Location $repo
if ($script:failed) { Write-Host 'Some checks failed.'; exit 1 }
Write-Host 'All checks passed.'
