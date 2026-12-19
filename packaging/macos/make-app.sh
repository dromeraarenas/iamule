#!/bin/sh
# Builds IAMule.app from the binaries in <dist> (iamule and iamule-app) and, unless
# --no-dmg is given, IAMule-<version>-macos-<arch>.dmg with it. The app finds `iamule` next
# to itself, so the bundle needs nothing else. The bundle is signed ad hoc (not notarized).
#
#   sh packaging/macos/make-app.sh <dist> <version> [--no-dmg]
#
# NOT RUN YET on a Mac (see docs/plataformas.md).
set -eu

[ $# -ge 2 ] || { echo "usage: sh make-app.sh <dist> <version> [--no-dmg]" >&2; exit 2; }
dist=$1
version=$2
dmg=yes
[ "${3:-}" = "--no-dmg" ] && dmg=no
here=$(cd "$(dirname "$0")" && pwd)

app="$dist/IAMule.app/Contents"
rm -rf "$dist/IAMule.app"
mkdir -p "$app/MacOS" "$app/Resources"
cp "$dist/iamule" "$dist/iamule-app" "$app/MacOS/"
chmod +x "$app/MacOS/iamule" "$app/MacOS/iamule-app"
sed "s/@VERSION@/$version/g" "$here/Info.plist" > "$app/Info.plist"
cp "$here/uninstall.command" "$app/Resources/uninstall.command"
chmod +x "$app/Resources/uninstall.command"
cp "$here/../../assets/icon/iamule.icns" "$app/Resources/iamule.icns"

if [ "$dmg" = yes ]; then
    codesign -s - --deep --force "$dist/IAMule.app"
    arch=$(uname -m)
    [ "$arch" = aarch64 ] && arch=arm64
    out="$dist/IAMule-$version-macos-$arch.dmg"
    rm -f "$out"
    hdiutil create -volname IAMule -srcfolder "$dist/IAMule.app" -format UDZO "$out"
    echo "Ready: $out"
fi
