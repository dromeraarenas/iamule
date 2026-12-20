# Helpers shared by the end-to-end scripts (dot-sourced): the temp folder with its own
# identity, the process and screenshot helpers. The caller sets $App, $Models, $OutDir
# and $Tag (the name of its temp folder) first. $Lang is the language of the window:
# Spanish unless the caller says another (the scripts look for the Spanish names), or 'saved' to
# leave $env:IAMULE_LANG unset and use what the app saved.

if (-not $Scale) { $Scale = 1.0 }

$App = (Resolve-Path -LiteralPath $App).Path
$Node = Join-Path (Split-Path $App) 'iamule.exe'
$Models = (Resolve-Path -LiteralPath $Models).Path
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path
if ($E2eWorkDir) {
    New-Item -ItemType Directory -Force -Path $E2eWorkDir | Out-Null
    $tmp = (Resolve-Path -LiteralPath $E2eWorkDir).Path
} else {
    $tmp = Join-Path $env:TEMP "iamule-$Tag-$PID"
}
$identity = Join-Path $tmp 'identity.key'
$children = Join-Path $tmp 'iamule-children.json'
New-Item -ItemType Directory -Force $tmp, "$tmp\appdata", "$tmp\local" | Out-Null
$env:APPDATA = "$tmp\appdata"; $env:LOCALAPPDATA = "$tmp\local"; $env:IAMULE_MODELS_DIR = $Models; $env:SLINT_SCALE_FACTOR = "$Scale"
if ($Lang -eq 'saved') { Remove-Item Env:IAMULE_LANG -ErrorAction SilentlyContinue } elseif ($Lang) { $env:IAMULE_LANG = $Lang } else { $env:IAMULE_LANG = 'es' }
Set-Location $tmp
$failed = $false

# The local token the app, the panel and the API share (created in this run's APPDATA):
# the calls only the panel may make need it beside the panel's Origin.
function Get-LocalToken {
    $file = Join-Path $env:APPDATA 'iamule\local.token'
    if (Test-Path -LiteralPath $file) { (Get-Content -Raw -LiteralPath $file).Trim() } else { '' }
}

function Get-FreePort {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try {
        $port = ($listener.LocalEndpoint).Port
    } finally {
        $listener.Stop()
    }
    return $port
}

function Test-P2pPortFree([int]$port) {
    try {
        $t = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Any, $port)
        $t.Start()
        $t.Stop()
        ([System.Net.Sockets.UdpClient]::new($port)).Close()
        $true
    } catch {
        $false
    }
}

function Get-FreeP2pPort {
    while ($true) {
        $port = Get-FreePort
        if (Test-P2pPortFree $port) { return $port }
    }
}

$apiPort = Get-FreePort
$instancePort = Get-FreePort
while ($instancePort -eq $apiPort) { $instancePort = Get-FreePort }
$p2pPort = Get-FreeP2pPort
while ($p2pPort -in @($apiPort, $instancePort)) { $p2pPort = Get-FreeP2pPort }
$env:IAMULE_API_ADDR = "127.0.0.1:$apiPort"
$env:IAMULE_INSTANCE_ADDR = "127.0.0.1:$instancePort"
$env:IAMULE_P2P_PORT = "$p2pPort"
$env:IAMULE_ISOLATED = '1'
$env:IAMULE_TEST_API = $env:IAMULE_API_ADDR
$API = "http://$env:IAMULE_API_ADDR"

function Ok([string]$name) { Write-Host "ok: $name" }
function Fail([string]$name, [string]$why = '') {
    Write-Host "FAIL: $name"
    if ($why) { Write-Host "  $why" }
    $script:failed = $true
}
function Check([string]$name, [scriptblock]$body) {
    $result = $null
    try { $result = & $body } catch { Fail $name $_.Exception.Message; return }
    if ($result -eq $true) { Ok $name } else { Fail $name "got: $result" }
}
function Alive([int]$id) { [bool](Get-Process -Id $id -ErrorAction SilentlyContinue) }
function Wait-Until([scriptblock]$cond, [int]$seconds) {
    $end = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $end) {
        if (& $cond) { return $true }
        Start-Sleep -Milliseconds 300
    }
    return $false
}
function Read-Children { if (Test-Path $children) { Get-Content $children -Raw | ConvertFrom-Json } }
# The PIDs of every node and app of the system (to prove none of the others changed). What
# the other agents of the build loop run from their own auto-slash-target folders at the same
# time is not the user's, and comes and goes: it is left out.
function Iamule-Pids { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -in 'iamule', 'iamule-app' -and $_.Path -notlike '*\auto\target-*' } | ForEach-Object { $_.Id } | Sort-Object) }
# Every descendant of a process, from one snapshot of the process table. The visited set
# matters: a reused PID can make the parent links form a cycle, and a plain recursion over
# them overflowed the call depth (seen in a real run).
function Descendants([int]$id) {
    $processes = @(Get-CimInstance Win32_Process)
    $seen = @{ $id = $true }
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($id)
    $found = @()
    while ($queue.Count -gt 0) {
        $parent = $queue.Dequeue()
        foreach ($child in @($processes | Where-Object { $_.ParentProcessId -eq $parent })) {
            if ($seen.ContainsKey([int]$child.ProcessId)) { continue }
            $seen[[int]$child.ProcessId] = $true
            $found += [int]$child.ProcessId
            $queue.Enqueue([int]$child.ProcessId)
        }
    }
    $found
}
function Api-Status {
    try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 "$API/api/status").Content | ConvertFrom-Json } catch { $null }
}

Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(uint flags, uint dx, uint dy, int data, UIntPtr extra);
}
'@
function Screenshot([int]$id, [string]$file) {
    $p = Get-Process -Id $id
    $handle = $p.MainWindowHandle
    if ($handle -eq 0) {
        Fail "screenshot ${file}" "the app has no window"
        return
    }
    [Win]::SetForegroundWindow($handle) | Out-Null
    Start-Sleep -Milliseconds 800
    $r = New-Object Win+RECT
    [Win]::GetWindowRect($handle, [ref]$r) | Out-Null
    $bmp = New-Object System.Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
    # The window itself (PW_RENDERFULLCONTENT), not the screen: other windows may cover it.
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $hdc = $g.GetHdc()
    [Win]::PrintWindow($handle, $hdc, 2) | Out-Null
    $g.ReleaseHdc($hdc)
    $bmp.Save((Join-Path $OutDir $file), [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
    Ok "screenshot $file"
}
function Start-App([string[]]$more = @()) {
    Start-Process -FilePath $App -ArgumentList (@('--identity', $identity) + $more) -PassThru
}
function Quit-App { & $App --identity $identity --quit }

# UI Automation helpers: drive the window of $proc by the accessible names of its elements.
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
function Ui-Find([string]$name) {
    $proc.Refresh()
    if ($proc.MainWindowHandle -eq 0) { return $null }
    $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $root.FindFirst('Descendants', (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), $name))
}
function Ui-Has([string]$name) { $null -ne (Ui-Find $name) }
# Invokes a button (or toggles a switch) by its name; $false if there is none.
function Ui-Invoke([string]$name) {
    $element = Ui-Find $name
    if (-not $element) { return $false }
    $pattern = $null
    if ($element.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$pattern)) { $pattern.Invoke(); return $true }
    if ($element.TryGetCurrentPattern([Windows.Automation.TogglePattern]::Pattern, [ref]$pattern)) { $pattern.Toggle(); return $true }
    $false
}
# Types into a text field by its name; $false if there is none.
function Ui-SetValue([string]$name, [string]$text) {
    $element = Ui-Find $name
    if (-not $element) { return $false }
    $pattern = $null
    if (-not $element.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$pattern)) { return $false }
    $pattern.SetValue($text)
    $true
}
# Moves the mouse to the centre of an element by its name, so its hover hint shows; $false if
# there is none.
function Ui-Hover([string]$name) {
    $element = Ui-Find $name
    if (-not $element) { return $false }
    [Win]::SetForegroundWindow($proc.MainWindowHandle) | Out-Null
    $r = $element.Current.BoundingRectangle
    [Win]::SetCursorPos([int]($r.X + $r.Width / 2), [int]($r.Y + $r.Height / 2)) | Out-Null
    Start-Sleep -Milliseconds 600
    $true
}
# How many elements carry this name (a hover hint adds a second one to a label that the
# page already shows).
function Ui-Count([string]$name) {
    $proc.Refresh()
    if ($proc.MainWindowHandle -eq 0) { return 0 }
    $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $root.FindAll('Descendants', (New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), $name)).Count
}
# Scrolls the window with the mouse wheel over its centre: positive $clicks go up, negative
# ones down (one click is one notch of the wheel).
function Ui-Wheel([int]$clicks) {
    $proc.Refresh()
    if ($proc.MainWindowHandle -eq 0) { return }
    [Win]::SetForegroundWindow($proc.MainWindowHandle) | Out-Null
    $r = New-Object Win+RECT
    [Win]::GetWindowRect($proc.MainWindowHandle, [ref]$r) | Out-Null
    [Win]::SetCursorPos([int](($r.L + $r.R) / 2), [int](($r.T + $r.B) / 2)) | Out-Null
    for ($i = 0; $i -lt [math]::Abs($clicks); $i++) {
        [Win]::mouse_event(0x0800, 0, 0, [math]::Sign($clicks) * 120, [UIntPtr]::Zero)
        Start-Sleep -Milliseconds 40
    }
    Start-Sleep -Milliseconds 500
}
