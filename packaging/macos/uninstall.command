#!/bin/sh
# Removes IAMule.app (the one this script lives in). The downloaded models and the
# configuration stay unless --purge-models is given, which deletes only the files IAMule
# downloaded into the models folder.
#
#   sh uninstall.command [--purge-models]
set -eu

here=$(cd "$(dirname "$0")" && pwd)
case "$here" in
    *IAMule.app/Contents/Resources) ;;
    *)
        echo "This uninstaller is not inside IAMule.app ($here), so it will not delete anything." >&2
        exit 1
        ;;
esac
app=${here%/Contents/Resources}
macos="$app/Contents/MacOS"

# The app closes itself, and stops its node by PID, when asked with --quit.
"$macos/iamule-app" --quit >/dev/null 2>&1 || true
sleep 2

if [ "${1:-}" = "--purge-models" ]; then
    "$macos/iamule" models --purge -y
fi

rm -rf "$app"
echo "IAMule removed from $app."
echo "Kept: your configuration in ~/.config/iamule"
[ "${1:-}" = "--purge-models" ] || echo "Kept: the downloaded models (run this again with --purge-models to delete them)."
