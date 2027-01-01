# End-to-end test of dropping files on the desktop app, with a real OLE drag from another
# process (no node, no model needed). It moves the mouse: run it on an unlocked desktop.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-drop.ps1 `
#       -App dist\iamule-app.exe -Models <models folder> -OutDir <folder for the screenshot>
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'drop-e2e'
. "$PSScriptRoot\e2e-common.ps1"

Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class DropWin {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
}
'@
[DropWin]::SetProcessDPIAware() | Out-Null

# The source of the drag, in a process of its own: a small form that starts a drag of the
# files when pressed, and a thread that moves the real mouse to the app and lets go.
$dragger = Join-Path $tmp 'drag.ps1'
Set-Content -Encoding UTF8 -Path $dragger -Value @'
param([long]$Target, [int]$HoldMs, [string]$List)
Add-Type -ReferencedAssemblies System.Windows.Forms, System.Drawing -TypeDefinition @"
using System; using System.Drawing; using System.Runtime.InteropServices;
using System.Threading; using System.Windows.Forms;
public static class Dragger {
  [StructLayout(LayoutKind.Sequential)] struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] static extern void mouse_event(uint flags, int dx, int dy, int data, UIntPtr extra);
  [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
  static void Move(int x, int y) { SetCursorPos(x, y); mouse_event(1, 0, 0, 0, UIntPtr.Zero); }
  public static string Run(long target, int holdMs, string[] paths) {
    SetProcessDPIAware();
    RECT r; GetWindowRect(new IntPtr(target), out r);
    int toX = (r.L + r.R) / 2, toY = (r.T + r.B) / 2;
    string effect = "no drag started";
    var form = new Form { TopMost = true, StartPosition = FormStartPosition.Manual,
      Location = new Point(0, 0), Size = new Size(200, 150), Text = "drag source" };
    form.MouseDown += delegate {
      effect = form.DoDragDrop(new DataObject(DataFormats.FileDrop, paths), DragDropEffects.Copy).ToString();
      form.Close();
    };
    form.Shown += delegate {
      var from = form.PointToScreen(new Point(form.ClientSize.Width / 2, form.ClientSize.Height / 2));
      new Thread(delegate() {
        Thread.Sleep(700); Move(from.X, from.Y); Thread.Sleep(200);
        mouse_event(2, 0, 0, 0, UIntPtr.Zero); Thread.Sleep(500);
        for (int i = 1; i <= 20; i++) {
          Move(from.X + (toX - from.X) * i / 20, from.Y + (toY - from.Y) * i / 20);
          Thread.Sleep(30);
        }
        Thread.Sleep(holdMs); Move(toX + 2, toY + 2); Thread.Sleep(100);
        mouse_event(4, 0, 0, 0, UIntPtr.Zero);
      }) { IsBackground = true }.Start();
    };
    Application.Run(form);
    return effect;
  }
}
"@
Write-Output ([Dragger]::Run($Target, $HoldMs, [IO.File]::ReadAllLines($List)))
'@

$files = Join-Path $tmp 'drop'
New-Item -ItemType Directory -Force $files, "$files\fotos" | Out-Null
Set-Content -Path "$files\uno.txt" -Value 'hola uno'
Set-Content -Path "$files\dos.md" -Value 'hola dos'
Set-Content -Path "$files\tres.txt" -Value 'hola tres'
[IO.File]::WriteAllBytes("$files\herramienta.exe", [byte[]](77, 90))
# The first run is already answered: the welcome screen would cover the chat.
Set-Content -NoNewline -Path (Join-Path $tmp 'iamule-ui-mode.txt') -Value 'local'

function Ui-HasLike([string]$part) {
    $proc.Refresh()
    if ($proc.MainWindowHandle -eq 0) { return $false }
    $root = [Windows.Automation.AutomationElement]::FromHandle($proc.MainWindowHandle)
    $all = $root.FindAll('Descendants', [Windows.Automation.Condition]::TrueCondition)
    foreach ($element in $all) { if ($element.Current.Name.Contains($part)) { return $true } }
    $false
}

# Starts the drag of $names in the background; the window stays on top of the others.
function Start-Drag([string[]]$names, [int]$holdMs) {
    $proc.Refresh()
    [DropWin]::SetWindowPos($proc.MainWindowHandle, [IntPtr](-1), 0, 0, 0, 0, 3) | Out-Null
    [Win]::SetForegroundWindow($proc.MainWindowHandle) | Out-Null
    $list = Join-Path $tmp 'drag-list.txt'
    Set-Content -Encoding UTF8 -Path $list -Value ($names | ForEach-Object { Join-Path $files $_ })
    # Not `-WindowStyle Hidden`: it would hide the form of the drag source too.
    $drag = Start-Process powershell -PassThru -NoNewWindow -RedirectStandardOutput (Join-Path $tmp 'drag.out') `
        -RedirectStandardError (Join-Path $tmp 'drag.err') `
        -ArgumentList "-NoProfile -STA -ExecutionPolicy Bypass -File `"$dragger`" -Target $($proc.MainWindowHandle) -HoldMs $holdMs -List `"$list`""
    $null = $drag.Handle
    $drag
}
function Wait-Drag($drag) {
    $ended = $drag.WaitForExit(60000)
    if (-not $ended) { $drag.Kill() }
    $drag.WaitForExit()
    Write-Host "drag: ended=$ended effect=$(Get-Content (Join-Path $tmp 'drag.out') -ErrorAction SilentlyContinue)"
    Get-Content (Join-Path $tmp 'drag.err') -ErrorAction SilentlyContinue | Select-Object -First 10 | Write-Host
}

function Open-App([string]$page) {
    $script:proc = Start-App @('--no-start', '--page', $page)
    $null = Wait-Until { $script:proc.Refresh(); $script:proc.MainWindowTitle -eq 'IAMule' } 60
    $null = Wait-Until { Ui-Has 'Inicio' } 30
    Start-Sleep -Seconds 2
}

$highlight = 'Suelta para adjuntar'
$proc = $null
try {
    Open-App 'home'
    $drag = Start-Drag @('uno.txt', 'dos.md', 'fotos', 'herramienta.exe') 8000
    Check 'the highlight shows while files are over the chat' { Wait-Until { Ui-Has $highlight } 8 }
    Screenshot $proc.Id 'issue-280-resaltado-real.png'
    Wait-Drag $drag
    Check 'several files of one drop are attached' { Wait-Until { (Ui-HasLike 'uno.txt') -and (Ui-HasLike 'dos.md') } 30 }
    Check 'the folder and the unsupported file are refused with a notice' {
        (Ui-HasLike 'fotos no se ha adjuntado: es una carpeta.') -and
            (Ui-HasLike 'No se ha adjuntado herramienta.exe: solo se pueden adjuntar')
    }
    Check 'the highlight is gone after the drop' { -not (Ui-Has $highlight) }
    Screenshot $proc.Id 'issue-280-adjuntados.png'
    Quit-App
    $null = Wait-Until { -not (Alive $proc.Id) } 30

    Open-App 'settings'
    $drag = Start-Drag @('tres.txt') 5000
    Start-Sleep -Seconds 4
    $lit = Ui-Has $highlight
    Wait-Drag $drag
    Check 'a drop off the chat attaches nothing' {
        $invoked = Ui-Invoke 'Inicio'
        Start-Sleep -Seconds 2
        $invoked -and -not $lit -and -not (Ui-HasLike 'tres.txt')
    }
    Quit-App
    Check 'the app closes' { Wait-Until { -not (Alive $proc.Id) } 30 }
} finally {
    # Only the process this script started.
    if ($proc -and (Alive $proc.Id)) { Quit-App; if (-not (Wait-Until { -not (Alive $proc.Id) } 10)) { Stop-Process -Id $proc.Id -Force } }
    Set-Location $repo
}
if ($script:failed) { exit 1 }
