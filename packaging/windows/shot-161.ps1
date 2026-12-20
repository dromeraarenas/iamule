# Screenshots of the chat and of the pages with a scroll list (Settings, Models, Downloads,
# Credits) in dark and light, with no node and no model: the chat is seeded on disk, with a
# list long enough to scroll, a long message of the person, a Markdown answer and a failed
# question. With -Prefix despues it also checks that the window exposes what the chat needs.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File shot-161.ps1 `
#       -App target\release\iamule-app.exe -Models C:\IAMule\models-small -OutDir docs\issue-161 `
#       -Prefix antes
#
# Writes 161-chat-<Prefix>-<oscuro|claro>.png and 161-<pagina>-<Prefix>-<oscuro|claro>.png.
#
# Keep the UTF-8 BOM of this file: without it Windows PowerShell 5.1 reads the script as
# ANSI and the non-ASCII names UIA looks for turn into mojibake.
param(
    [Parameter(Mandatory)][string]$App,
    [Parameter(Mandatory)][string]$Models,
    [string]$OutDir = $PWD.Path,
    [double]$Scale = 1.0,
    [ValidateSet('antes', 'despues', 'prueba')][string]$Prefix = 'despues'
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Tag = 'shot-161'
. "$PSScriptRoot\e2e-common.ps1"

# A chat in the format of `ChatStore` (src/chats.rs): 15 messages, so the list overflows.
function New-Message([string]$role, [string]$content, [string]$failed = '') {
    $m = [ordered]@{ role = $role; content = $content; model = $(if ($role -eq 'assistant') { 'qwen3-4b' } else { '' }) }
    if ($failed) { $m.failed = $failed }
    $m
}
$o = [char]0xF3
$markdown = @(
    ('# T' + [char]0xED + 'tulo'), ('Texto con **negrita**, *cursiva* y `c' + $o + 'digo`.'), '- uno', '- dos', '1. primero', '2. segundo',
    '```rust', 'fn main() { println!("hola"); }', '```'
) -join "`n"
$messages = @()
foreach ($n in 1..6) { $messages += New-Message 'user' $(if ($n -eq 1) { 'Chat de prueba 161' } else { "Pregunta $n" }); $messages += New-Message 'assistant' "Respuesta $n" }
$messages += New-Message 'user' 'Dame un ejemplo'
$messages += New-Message 'assistant' $markdown
$messages += New-Message 'user' (('Este es un mensaje largo de la persona que ocupa varias l' + [char]0xED + 'neas para ver si la barra lo tapa. ') * 2) ('La respuesta se cort' + [char]0xF3)
$chat = [ordered]@{ id = 1765000000000; title = 'Chat de prueba 161'; updated = 1765000100; model = $null; messages = $messages }
$chatsDir = Join-Path $tmp 'iamule-chats'
New-Item -ItemType Directory -Force $chatsDir | Out-Null
[IO.File]::WriteAllText((Join-Path $chatsDir '1765000000000.json'), ($chat | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding $false))

$themeFile = Join-Path $tmp 'iamule-app-theme.txt'
$pages = @(@('settings', 'ajustes', 'Ajustes'), @('models', 'modelos', 'Modelos'), @('downloads', 'descargas', 'Descargas'), @('credits', 'creditos', 'Cr' + [char]0xE9 + 'ditos'))
foreach ($theme in @(@('dark', 'oscuro'), @('light', 'claro'))) {
    Set-Content -Path $themeFile -Value $theme[0]

    $proc = Start-App @('--no-start')
    $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
    $null = Wait-Until { Ui-Has 'Chat de prueba 161' } 30
    Check "the seeded chat is listed ($($theme[0]))" { Ui-Invoke 'Chat de prueba 161' }
    Start-Sleep -Seconds 2
    if ($Prefix -eq 'despues') {
        Check 'the window exposes Mensaje, Enviar and Copiar chat' { (Ui-Has 'Mensaje') -and (Ui-Has 'Enviar') -and (Ui-Has 'Copiar chat') }
        Check 'a failed question offers Reintentar' { Ui-Has 'Reintentar' }
    }
    Screenshot $proc.Id "161-chat-$Prefix-$($theme[1]).png"
    Quit-App
    Check "the app closes (chat, $($theme[0]))" { Wait-Until { -not (Alive $proc.Id) } 30 }

    foreach ($page in $pages) {
        $proc = Start-App @('--no-start', '--page', $page[0])
        $null = Wait-Until { $proc.Refresh(); $proc.MainWindowTitle -eq 'IAMule' } 60
        $null = Wait-Until { Ui-Has 'Ajustes' } 30
        Start-Sleep -Seconds 2
        Screenshot $proc.Id "161-$($page[1])-$Prefix-$($theme[1]).png"
        Quit-App
        Check "the app closes ($($page[0]), $($theme[0]))" { Wait-Until { -not (Alive $proc.Id) } 30 }
    }
}

Set-Location $repo
if ($script:failed) { exit 1 }
