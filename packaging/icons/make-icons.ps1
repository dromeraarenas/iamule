<#
.SYNOPSIS
    Generates multi-platform icons (.ico, .icns, and PNGs) from the source SVG.
.DESCRIPTION
    Requires ImageMagick (`magick`) on PATH.
    Renders assets/icon/iamule.svg into:
      - assets/icon/iamule.ico (16, 24, 32, 48, 64, 256)
      - assets/icon/iamule.icns (Apple ICNS container holding 16..1024 PNGs)
      - assets/icon/png/iamule-<size>.png (16, 24, 32, 48, 64, 128, 256, 512)
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging/icons/make-icons.ps1
#>

$ErrorActionPreference = "Stop"

# 1. Check for ImageMagick
$magick = Get-Command "magick" -ErrorAction SilentlyContinue
if (-not $magick) {
    Write-Error "ImageMagick (magick) was not found on the PATH"
    exit 1
}

$repoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$iconDir = Join-Path $repoRoot "assets\icon"
$svgPath = Join-Path $iconDir "iamule.svg"
$pngDir = Join-Path $iconDir "png"
$icoPath = Join-Path $iconDir "iamule.ico"
$icnsPath = Join-Path $iconDir "iamule.icns"

if (-not (Test-Path $svgPath)) {
    Write-Error "Source SVG not found: $svgPath"
    exit 1
}

if (-not (Test-Path $pngDir)) {
    New-Item -ItemType Directory -Force -Path $pngDir | Out-Null
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("iamule-icons-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    # 2. Render each size from the SVG
    $sizes = @(16, 24, 32, 48, 64, 128, 256, 512, 1024)
    foreach ($sz in $sizes) {
        $density = [math]::Round(1.5 * $sz, 3)
        $tmpPng = Join-Path $tmpDir "$sz.png"
        & magick -background none -density $density "$svgPath" -resize "${sz}x${sz}" -strip -define "png:compression-level=9" "PNG32:$tmpPng"
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $tmpPng)) {
            Write-Error "Failed to render ${sz}px PNG from $svgPath"
            exit 1
        }
        $dims = (& magick identify -format "%w %h" "$tmpPng").Trim()
        if ($dims -ne "$sz $sz") {
            Write-Error "Rendered PNG dimensions expected '${sz} ${sz}' but got '$dims'"
            exit 1
        }
    }

    # 3. Copy 16..512 to png/
    foreach ($sz in @(16, 24, 32, 48, 64, 128, 256, 512)) {
        $src = Join-Path $tmpDir "$sz.png"
        $dst = Join-Path $pngDir "iamule-$sz.png"
        Copy-Item -Path $src -Destination $dst -Force
    }

    # 4. Generate .ico with 16, 24, 32, 48, 64, 256 (PNG compression for 256px)
    $p16 = (Join-Path $tmpDir "16.png").Replace('\', '/')
    $p24 = (Join-Path $tmpDir "24.png").Replace('\', '/')
    $p32 = (Join-Path $tmpDir "32.png").Replace('\', '/')
    $p48 = (Join-Path $tmpDir "48.png").Replace('\', '/')
    $p64 = (Join-Path $tmpDir "64.png").Replace('\', '/')
    $p256 = (Join-Path $tmpDir "256.png").Replace('\', '/')
    & magick "$p16" "$p24" "$p32" "$p48" "$p64" "$p256" -define icon:png-compression-size=256 "$icoPath"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $icoPath)) {
        Write-Error "Failed to generate $icoPath"
        exit 1
    }

    # 5. Generate .icns manually (Big-Endian container of PNG chunks)
    # Order: icp4=16, icp5=32, ic07=128, ic08=256, ic09=512, ic10=1024, ic11=32, ic12=64, ic13=512, ic14=1024
    $icnsMap = @(
        @{ Tag = "icp4"; Size = 16 },
        @{ Tag = "icp5"; Size = 32 },
        @{ Tag = "ic07"; Size = 128 },
        @{ Tag = "ic08"; Size = 256 },
        @{ Tag = "ic09"; Size = 512 },
        @{ Tag = "ic10"; Size = 1024 },
        @{ Tag = "ic11"; Size = 32 },
        @{ Tag = "ic12"; Size = 64 },
        @{ Tag = "ic13"; Size = 512 },
        @{ Tag = "ic14"; Size = 1024 }
    )

    $entries = @()
    $totalLen = 8 # 'icns' (4) + length (4)
    foreach ($item in $icnsMap) {
        $tag = $item.Tag
        $pngBytes = [System.IO.File]::ReadAllBytes((Join-Path $tmpDir "$($item.Size).png"))
        $chunkLen = 8 + $pngBytes.Length
        $totalLen += $chunkLen
        $entries += @{
            Tag = $tag
            Bytes = $pngBytes
            ChunkLen = $chunkLen
        }
    }

    $ms = New-Object System.IO.MemoryStream
    $writer = New-Object System.IO.BinaryWriter($ms)

    # Magic 'icns'
    $writer.Write([System.Text.Encoding]::ASCII.GetBytes("icns"))
    # Total length Big-Endian
    $lenBytes = [System.BitConverter]::GetBytes([uint32]$totalLen)
    if ([System.BitConverter]::IsLittleEndian) { [System.Array]::Reverse($lenBytes) }
    $writer.Write($lenBytes)

    # Write each chunk
    foreach ($e in $entries) {
        $writer.Write([System.Text.Encoding]::ASCII.GetBytes($e.Tag))
        $chunkLenBytes = [System.BitConverter]::GetBytes([uint32]$e.ChunkLen)
        if ([System.BitConverter]::IsLittleEndian) { [System.Array]::Reverse($chunkLenBytes) }
        $writer.Write($chunkLenBytes)
        $writer.Write($e.Bytes)
    }

    $writer.Flush()
    [System.IO.File]::WriteAllBytes($icnsPath, $ms.ToArray())
    $writer.Close()
    $ms.Close()

    # 6. List generated files and sizes
    Write-Host "Generated icon assets:"
    Get-ChildItem -Path $iconDir -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize
}
finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
