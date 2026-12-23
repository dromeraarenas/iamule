#!/bin/sh
# Removes IAMule.app (the one this script lives in). The downloaded models and the
# configuration stay unless --purge-models is given, which deletes only the files IAMule
# downloaded into the models folder.
#
#   sh uninstall.command [--purge-models]
set -eu

# Messages in Spanish when the locale in force is Spanish, else in English (the same rule
# as `iamule setup`).
case "${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}" in
    es*) spanish=yes ;;
    *) spanish=no ;;
esac
say() { # Spanish, English
    if [ "$spanish" = yes ]; then printf '%s\n' "$1"; else printf '%s\n' "$2"; fi
}

here=$(cd "$(dirname "$0")" && pwd)
case "$here" in
    *IAMule.app/Contents/Resources) ;;
    *)
        say "Este desinstalador no está dentro de IAMule.app ($here), así que no borra nada." \
            "This uninstaller is not inside IAMule.app ($here), so it will not delete anything." >&2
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
say "IAMule se ha quitado de $app." "IAMule removed from $app."
say "Se conserva: tu configuración en ~/.config/iamule" "Kept: your configuration in ~/.config/iamule"
[ "${1:-}" = "--purge-models" ] ||
    say "Se conservan: los modelos descargados (para borrarlos, repite con --purge-models)." \
        "Kept: the downloaded models (run this again with --purge-models to delete them)."
