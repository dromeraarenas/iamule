# Signs a published release: checks every file its SHA256SUMS lists against the hash it
# lists (and the Windows zip against the one built here), shows the list, signs it with
# the IAMule release key (minisign 2, SLH-DSA) once you type "yes", and uploads
# SHA256SUMS.sig beside it. The app refuses an update whose SHA256SUMS.sig does not
# validate, so run this after the last archive's line was added to SHA256SUMS (the
# Windows zip is the last one).
#
# The signature also names the tag ("IAMule <tag> SHA256SUMS" is its trusted comment): the
# app accepts it only for that release, so a release candidate (same archive names) is
# never taken for the final one. Release candidates are not signed unless -AllowRc.
#
# The secret key stays on the maintainer's PC: never in the repository, Gitea or GitHub
# secrets. minisign asks for its password in this console; this script never sees it.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File sign-release.ps1 -Tag vX.Y.Z -SecretKey <file.key>
#
# Needs minisign 2 (winget install jedisct1.minisign) and an authenticated gh. It
# downloads every archive of the release (a few GB) to check it. -LocalDir is where
# release.bat left the Windows zip (dist). -NoUpload signs and verifies only, leaving the
# files in a temp folder.
param(
    [Parameter(Mandatory)][string]$Tag,
    [Parameter(Mandatory)][string]$SecretKey,
    [string]$LocalDir = '',
    [string]$Minisign = '',
    [string]$Repo = 'dromeraarenas/iamule',
    [switch]$AllowRc,
    [switch]$NoUpload
)
$ErrorActionPreference = 'Stop'
if (-not $LocalDir) { $LocalDir = Join-Path $PSScriptRoot 'dist' }

if ($Tag -notmatch '^v(\d+\.\d+\.\d+)(-rc\d+)?$') { throw "the tag must be vX.Y.Z (or vX.Y.Z-rcN): $Tag" }
$version = $Matches[1]
if ($Matches[2] -and -not $AllowRc) {
    throw "$Tag is a release candidate: the app never installs one. Pass -AllowRc to sign it anyway."
}
if (-not (Test-Path -LiteralPath $SecretKey -PathType Leaf)) { throw "no secret key at $SecretKey" }

# The public key the app trusts, read from the code that compiles it in (never a parameter,
# so the check below cannot be pointed at another key).
$keySource = Join-Path $PSScriptRoot 'crates\iamule-update\src\lib.rs'
$keyLine = Select-String -LiteralPath $keySource -Pattern 'PUBLIC_KEY_REAL: &str = "([A-Za-z0-9+/=]+)"' | Select-Object -First 1
if (-not $keyLine) { throw "PUBLIC_KEY_REAL was not found in $keySource" }
$publicKey = $keyLine.Matches[0].Groups[1].Value

# minisign: the one given, the one on the PATH, or the one winget installed.
if (-not $Minisign) {
    $found = Get-Command minisign -ErrorAction SilentlyContinue
    if ($found) {
        $Minisign = $found.Source
    } else {
        $packages = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
        $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
        $Minisign = Get-ChildItem -LiteralPath $packages -Directory -Filter 'jedisct1.minisign*' -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName "minisign-win64\$arch\minisign.exe" } |
            Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    }
}
if (-not $Minisign) { throw 'minisign was not found: winget install jedisct1.minisign, or pass -Minisign' }
$minisignVersion = (& $Minisign -v) -join ' '
if ($minisignVersion -notmatch 'minisign 2\.') { throw "minisign 2 is needed (SLH-DSA keys): $minisignVersion" }

# gh: the one on the PATH, or where its installer puts it (not always on the PATH).
$gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
if (-not $gh) { $gh = Join-Path $env:ProgramFiles 'GitHub CLI\gh.exe' }
if (-not (Test-Path -LiteralPath $gh)) { throw 'gh was not found: winget install GitHub.cli, then gh auth login' }

# The Windows zip built here by release.bat: its line must be its hash.
$localName = "iamule-$version-windows-x64.zip"
$localZip = Join-Path $LocalDir $localName
if (-not (Test-Path -LiteralPath $localZip -PathType Leaf)) { throw "no $localName in $LocalDir (built by release.bat)" }
$localHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $localZip).Hash.ToLower()

$work = Join-Path $env:TEMP "iamule-sign-$Tag-$PID"
$downloads = Join-Path $work 'assets'
New-Item -ItemType Directory -Force -Path $downloads | Out-Null
Set-Location -LiteralPath $work

# 1. The release's SHA256SUMS as published, and the names of its files.
& $gh release download $Tag -R $Repo -p SHA256SUMS -D $work --clobber
if ($LASTEXITCODE -ne 0) { throw "could not download SHA256SUMS of $Tag" }
$assets = @((& $gh release view $Tag -R $Repo --json assets --jq '.assets[].name') | Where-Object { $_ })
if ($LASTEXITCODE -ne 0) { throw "could not list the files of $Tag" }

# 2. Every line is "<sha256>  <file of this release>", and every archive is listed.
$sums = Join-Path $work 'SHA256SUMS'
$listed = [ordered]@{}
foreach ($line in [IO.File]::ReadAllLines($sums)) {
    if ($line -notmatch '^([0-9a-f]{64}) [ *]([A-Za-z0-9._-]+)$') { throw "SHA256SUMS has a line that is not '<sha256>  <file>': $line" }
    $hash, $name = $Matches[1], $Matches[2]
    if ($assets -notcontains $name) { throw "SHA256SUMS lists $name, which is not a file of $Tag" }
    if ($listed.Contains($name)) { throw "SHA256SUMS lists $name twice" }
    $listed[$name] = $hash
}
$unlisted = @($assets | Where-Object { ($_ -like 'iamule-*' -or $_ -like 'IAMule-*') -and -not $listed.Contains($_) })
if ($unlisted.Count -gt 0) { throw "SHA256SUMS does not list: $($unlisted -join ', '). Add their lines first." }
if (-not $listed.Contains($localName)) { throw "SHA256SUMS does not list $localName" }
if ($listed[$localName] -ne $localHash) {
    throw "the $localName of $Tag is not the one in $LocalDir (SHA-256 $($listed[$localName]) there, $localHash here)"
}

# 3. Every listed file, as GitHub serves it, has the hash listed.
foreach ($name in $listed.Keys) {
    Write-Host "Checking $name..."
    & $gh release download $Tag -R $Repo -p $name -D $downloads --clobber
    if ($LASTEXITCODE -ne 0) { throw "could not download $name of $Tag" }
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $downloads $name)).Hash.ToLower()
    if ($actual -ne $listed[$name]) { throw "$name of $Tag does not match SHA256SUMS (it is $actual)" }
    Remove-Item -LiteralPath (Join-Path $downloads $name) -Force
}

# 4. What is about to be signed, and a typed yes.
Write-Host ''
Write-Host "SHA256SUMS of $Tag (every file checked; $localName is the one in $LocalDir):"
foreach ($name in $listed.Keys) { Write-Host "  $($listed[$name])  $name" }
Write-Host ''
$answer = Read-Host "Sign this list as the IAMule release $Tag? Type yes"
if ($answer -cne 'yes') { throw 'not signed' }

# 5. Sign (minisign asks for the password here) and check the signature with the public key.
$sig = Join-Path $work 'SHA256SUMS.sig'
& $Minisign -S -s $SecretKey -m $sums -x $sig -t "IAMule $Tag SHA256SUMS"
if ($LASTEXITCODE -ne 0) { throw 'minisign could not sign' }
& $Minisign -V -P $publicKey -m $sums -x $sig
if ($LASTEXITCODE -ne 0) { throw 'the signature does not verify with the IAMule public key: wrong secret key?' }

# 6. Upload it beside SHA256SUMS.
if ($NoUpload) {
    Write-Host "Signed, not uploaded: $sig"
    exit 0
}
& $gh release upload $Tag $sig -R $Repo --clobber
if ($LASTEXITCODE -ne 0) { throw 'could not upload SHA256SUMS.sig' }
Write-Host "SHA256SUMS.sig uploaded to $Tag."
