# Builds dist\iamule-<version>-windows-<arch>-setup.exe from the release files in -Payload
# (what release.bat leaves in dist). Needs Inno Setup 6.7 or later:
#   winget install JRSoftware.InnoSetup
# Without it, it says so and builds nothing, unless -Require.
param(
    [Parameter(Mandatory)][string]$Version,
    [ValidateSet('x64', 'arm64')][string]$Arch = 'x64',
    [string]$Payload = 'dist',
    [string]$OutDir = 'dist',
    [switch]$Require
)
$ErrorActionPreference = 'Stop'

# ISCC: the one in $env:ISCC, on the PATH, or where Inno Setup installs itself.
$iscc = $env:ISCC
if (-not $iscc) { $iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source }
if (-not $iscc) {
    $iscc = ${env:ProgramFiles(x86)}, $env:ProgramFiles, (Join-Path $env:LOCALAPPDATA 'Programs') |
        Where-Object { $_ } | ForEach-Object { Join-Path $_ 'Inno Setup 6\ISCC.exe' } |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $iscc) {
    $why = 'Inno Setup 6 was not found (winget install JRSoftware.InnoSetup): setup.exe was not built.'
    if ($Require) { throw $why }
    Write-Host $why
    exit 0
}

# iamule.iss needs 6.7: an older one is as good as none. ISCC has no option that says its
# version, so its preprocessor is asked.
'#if Ver < EncodeVer(6,7,0)', '#error older than 6.7', '#endif', '[Setup]', 'AppName=x', 'AppVersion=1',
    'DefaultDirName=x', 'Output=no' | & $iscc /Q -
if ($LASTEXITCODE -ne 0) {
    $why = "$iscc is older than Inno Setup 6.7 (winget upgrade JRSoftware.InnoSetup): setup.exe was not built."
    if ($Require) { throw $why }
    Write-Host $why
    exit 0
}

$payloadPath = (Resolve-Path -LiteralPath $Payload).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$outPath = (Resolve-Path -LiteralPath $OutDir).Path
& $iscc /Qp "/DAppVersion=$Version" "/DArch=$Arch" "/DPayload=$payloadPath" "/O$outPath" (Join-Path $PSScriptRoot 'iamule.iss')
if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
