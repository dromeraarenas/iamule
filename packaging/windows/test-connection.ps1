# End-to-end test of the start-up and the connection steps of the desktop app on Windows:
# opening it with no argument starts the node and the API with no click, and the node button
# and the "Conexión" line of Home walk through the connection steps. Same rules as test-app.ps1:
# a temp folder with its own identity and redirected APPDATA/LOCALAPPDATA, nothing of the user's
# touched, processes stopped only by PIDs this script saw start.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-connection.ps1 `
#       -App target\release\iamule-app.exe -Models D:\apps\iamule\models -OutDir docs [-RealNetwork | -WithPeer]
#
# By default the node is isolated (IAMULE_ISOLATED=1, local mode). With -RealNetwork the saved
# mode is Internet and the node really joins the public DHT: it uses a temporary identity and
# shares nothing (iamule-ui-share.txt = off). Exit code 0 only if every check says ok.
#
# Keep the UTF-8 BOM of this file: without it Windows PowerShell 5.1 reads the script as ANSI
# and the non-ASCII texts below turn into mojibake that UIA never finds.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [switch]$RealNetwork,
    # A second, isolated node of this PC serves a small model and dials the app's node: the
    # connection must read "Conectado a 1 nodo" and the status file must tell it (node: true)
    # from the app's own api child (node: false).
    [switch]$WithPeer,
    [string]$PeerModel = '',
    # Optional launcher that queues heavy processes; without it the peer is started directly.
    [string]$Heavy = '',
    [int]$TimeoutSeconds = 0
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'connection-e2e'
. "$PSScriptRoot\e2e-common.ps1"

$steps = @(
    'Arrancando el nodo…', 'Buscando nodos en la red local…', 'Buscando en internet (DHT)…',
    'Solo este PC', 'Nodo parado'
)
function Step {
    foreach ($text in $steps) { if (Ui-Has $text) { return $text } }
    foreach ($n in 1..9) {
        $text = if ($n -eq 1) { 'Conectado a 1 nodo' } else { "Conectado a $n nodos" }
        if (Ui-Has $text) { return $text }
    }
    $null
}
function Command-Line([int]$id) { (Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue).CommandLine }
function Wait-Gone {
    $null = Wait-Until { -not (Alive $proc.Id) -and (Descendants $proc.Id).Count -eq 0 } 60
}

if ($RealNetwork) {
    Remove-Item Env:\IAMULE_ISOLATED -ErrorAction SilentlyContinue
    Set-Content -Path (Join-Path $tmp 'iamule-ui-mode.txt') -Value 'internet'
    Set-Content -Path (Join-Path $tmp 'iamule-ui-share.txt') -Value 'off'
    if (-not $TimeoutSeconds) { $TimeoutSeconds = 300 }
    $shot = '116-conexion-internet.png'
} else {
    if (-not $TimeoutSeconds) { $TimeoutSeconds = 600 }
    $shot = '116-conexion-local.png'
}
if ($WithPeer) {
    if ($RealNetwork) { throw '-WithPeer runs isolated: it cannot go with -RealNetwork' }
    if (-not $PeerModel) { $PeerModel = Join-Path $Models 'Qwen3-0.6B-Q8_0.gguf' }
    $shot = '116-conexion-par.png'
    $midShot = '116-conexion-par-paso.png'
}

$before = Iamule-Pids
# No --start: opening the app must start the node by itself.
$proc = Start-App @('--page', 'home')
$peerProc = $null
if ($WithPeer) {
    $null = Wait-Until { $null -ne (Read-Children) -and $null -ne (Read-Children).children } 60
    $peerPort = Get-FreeP2pPort
    while ($peerPort -in @($apiPort, $instancePort, $p2pPort)) { $peerPort = Get-FreeP2pPort }
    $peerArgs = @(
        'serve', '--no-internet', '--no-mdns', '--identity', (Join-Path $tmp 'peer.key'), '--port', "$peerPort",
        '--peer', "/ip4/127.0.0.1/udp/$p2pPort/quic-v1", '--model', $PeerModel, '--layers', '0..4'
    )
    $peerProc = if ($Heavy -and (Test-Path $Heavy)) {
        Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Heavy, $Node) + $peerArgs)
    } else {
        Start-Process $Node -PassThru -WindowStyle Hidden -ArgumentList $peerArgs
    }
}
# Only the processes this script started: the peer node, wrapper included.
function Stop-Peer {
    if (-not $peerProc) { return }
    foreach ($id in @((Descendants $peerProc.Id) + $peerProc.Id)) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
}
$clock = [Diagnostics.Stopwatch]::StartNew()
$seen = @()
$last = $null
$stable = $null
$done = $false
if ($RealNetwork) {
    Start-Sleep -Seconds 3
    Check 'no dialog asks before connecting' { -not (Ui-Has '¿Conectar a internet?') }
}
while ($clock.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
    $now = Step
    if ($now -and $now -ne $last) {
        Write-Host ("step @ {0:N1} s: {1}" -f $clock.Elapsed.TotalSeconds, $now)
        $seen += $now
        $last = $now
        $stable = [Diagnostics.Stopwatch]::StartNew()
    }
    # With a peer the node may read "Solo este PC" until the peer arrives: wait for "Conectado a".
    $final = if ($WithPeer) { $last -like 'Conectado a*' } else { $last -eq 'Solo este PC' -or $last -like 'Conectado a*' }
    if ($last -and $stable.Elapsed.TotalSeconds -ge 5 -and $final) { $done = $true; break }
    Start-Sleep -Milliseconds 300
}
Check 'the connection reached its final step' { $done }
Check 'the node and the API started with no click' { $null -ne (Read-Children).children }
$node = (Read-Children).children.node.pid
$line = Command-Line ([int]$node)
$rank = @{ 'Arrancando el nodo…' = 0; 'Buscando nodos en la red local…' = 1; 'Buscando en internet (DHT)…' = 2; 'Solo este PC' = 3 }
Check 'the steps came in order' {
    $ranks = @($seen | ForEach-Object { if ($rank.ContainsKey($_)) { $rank[$_] } else { 3 } })
    $ok = $true
    for ($i = 1; $i -lt $ranks.Count; $i++) { if ($ranks[$i] -lt $ranks[$i - 1]) { $ok = $false } }
    $ok
}
if ($RealNetwork) {
    Check 'the node runs without --no-internet' { $line -notmatch '--no-internet' }
    Check 'the DHT step was shown (or a LAN peer came first)' {
        ($seen -contains 'Buscando en internet (DHT)…') -or ($last -like 'Conectado a*')
    }
} elseif ($WithPeer) {
    Check 'the node runs with --no-internet' { $line -match '--no-internet' }
    Check 'the connection reads "Conectado a 1 nodo": the api child does not count' { $last -eq 'Conectado a 1 nodo' }
    $status = Get-Content (Join-Path $tmp 'identity.status.json') -Raw | ConvertFrom-Json
    Write-Host ('status peers: ' + (($status.peers | ForEach-Object { "node=$($_.node) holdings=[$($_.holdings)]" }) -join ' | '))
    Check 'the status file marks the serving peer as a node' {
        @($status.peers | Where-Object { $_.node -eq $true -and $_.holdings -like '*Qwen3-0.6B*' }).Count -eq 1
    }
    Check 'the status file marks the app''s own api as not a node' {
        @($status.peers | Where-Object { $_.node -eq $false }).Count -ge 1
    }
} else {
    Check 'the node runs with --no-internet' { $line -match '--no-internet' }
    # The node's own `api` child dials it but is not a node: an isolated node (no mDNS, no DHT,
    # no peers.txt) ends alone and never reads "Conectado a".
    Check 'the LAN search was shown' { $seen -contains 'Buscando nodos en la red local…' }
    Check 'the isolated node ends alone, never connected' {
        $last -eq 'Solo este PC' -and -not ($seen | Where-Object { $_ -like 'Conectado a*' })
    }
    Check 'the isolated node never shows the DHT step' { $seen -notcontains 'Buscando en internet (DHT)…' }
    # The first step lasts less than the 300 ms probe: not seeing it is no failure.
    if ($seen -notcontains 'Arrancando el nodo…') { Write-Host 'note: Arrancando el nodo… was too short for the probe' }
}
Check 'the dot describes the same step' { (Ui-Hover 'Parar nodo') -and ((Ui-Count $last) -ge 2) }
Check 'Home has the connection line' { Ui-Has 'Conexión del nodo' }
$log = Join-Path $tmp 'iamule-node.log'
if (Test-Path $log) {
    Write-Host '--- node log (steps) ---'
    Select-String -Path $log -Pattern 'Amino: search done|UPnP|peer connected' | ForEach-Object { Write-Host $_.Line }
    if ($RealNetwork) {
        Check 'the node log has the same steps' {
            $text = Get-Content $log -Raw
            if ($last -like 'Conectado a*') { $text -match 'peer connected' } else { $text -match 'Amino: search done' }
        }
    }
} else { Write-Host "note: no node log at $log" }
Write-Host ("steps seen: " + ($seen -join ' -> '))
Screenshot $proc.Id $shot
Stop-Peer
Quit-App
Wait-Gone
Set-Location $repo
if ($script:failed) { exit 1 }
