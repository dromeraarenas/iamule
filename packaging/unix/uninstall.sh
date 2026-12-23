#!/bin/sh
# Removes IAMule for the current user: the program (only what the installer and IAMule put
# in its folder, which goes if nothing else is in it), the command link, the panel launcher
# and the PATH block of the shell profiles. The models and the configuration stay unless
# --purge-models is given, which deletes only the files IAMule downloaded into the
# models folder.
#
#   sh uninstall.sh [--purge-models]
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

purge=0
for arg in "$@"; do
    case "$arg" in
        --purge-models) purge=1 ;;
        *)
            say "uso: sh uninstall.sh [--purge-models]" "usage: sh uninstall.sh [--purge-models]" >&2
            exit 1
            ;;
    esac
done

case "${XDG_DATA_HOME:-}" in
    /*) data_home="$XDG_DATA_HOME" ;;
    *) data_home="$HOME/.local/share" ;;
esac

system=$(uname -s)
case "$system" in
    Linux) bin_dir="$data_home/iamule/bin" ;;
    Darwin) bin_dir="$HOME/Library/Application Support/IAMule/bin" ;;
    *)
        say "sistema no compatible: $system" "unsupported system: $system" >&2
        exit 1
        ;;
esac

# A program folder chosen by hand carries a mark: this script's own folder, or else the
# one the command links to when the usual one is not there.
here=$(cd "$(dirname "$0")" && pwd)
link="$HOME/.local/bin/iamule"
if [ -f "$here/.iamule-custom" ]; then
    bin_dir="$here"
elif [ ! -e "$bin_dir" ] && [ -L "$link" ]; then
    linked=$(dirname "$(readlink "$link")")
    if [ -f "$linked/.iamule-custom" ]; then
        bin_dir="$linked"
    fi
fi

# The app closes itself, and stops its node by PID, when asked with --quit.
if [ -x "$bin_dir/iamule-app" ]; then
    "$bin_dir/iamule-app" --quit >/dev/null 2>&1 || true
    sleep 1
fi

if [ "$purge" = 1 ]; then
    if [ -x "$bin_dir/iamule" ]; then
        "$bin_dir/iamule" models --purge -y
    else
        say "falta iamule: no se pueden borrar los modelos." "iamule is missing: the models cannot be purged."
    fi
fi

# The link, only if it is ours.
if [ -L "$link" ] && [ "$(readlink "$link")" = "$bin_dir/iamule" ]; then
    rm -f "$link"
fi
rm -f "$data_home/applications/iamule.desktop" \
    "$HOME/Applications/IAMule.command"
for sz in 16 24 32 48 64 128 256 512; do
    rm -f "$data_home/icons/hicolor/${sz}x${sz}/apps/iamule.png"
done
rm -f "$data_home/icons/hicolor/scalable/apps/iamule.svg"

# The marked block of each profile: awk to a temporary, then write it back into the
# original (not a move: a profile that is a symlink stays one). A profile whose block is
# not closed (edited by hand) is left alone.
for profile in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc" "$HOME/.zprofile"; do
    [ -f "$profile" ] || continue
    grep -q '>>> IAMule >>>' "$profile" || continue
    opened=$(grep -c '^# >>> IAMule >>>$' "$profile" || true)
    closed=$(grep -c '^# <<< IAMule <<<$' "$profile" || true)
    if [ "$opened" != "$closed" ]; then
        say "No se ha tocado $profile: su bloque de IAMule no está cerrado; quítalo a mano." \
            "Left $profile alone: its IAMule block is not closed; remove it by hand." >&2
        continue
    fi
    tmp="$profile.iamule-tmp"
    awk '
        /^# >>> IAMule >>>$/ { skip = 1; next }
        /^# <<< IAMule <<<$/ { skip = 0; next }
        !skip { print }
    ' "$profile" > "$tmp"
    cat "$tmp" > "$profile"
    rm -f "$tmp"
done

# The folder may hold other things: only what IAMule put in it goes.
for name in iamule iamule-app iamule-cuda12 iamule-cuda12.part iamule-cuda12.verified uninstall.sh cuda ggml; do
    rm -rf "${bin_dir:?}/$name" "${bin_dir:?}/$name.old"
done
rm -f "$bin_dir/.iamule-custom"
if [ -d "$bin_dir" ]; then
    rmdir "$bin_dir" 2>/dev/null ||
        say "$bin_dir tiene otros archivos y se conserva." "$bin_dir holds other files and is kept."
fi

config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/iamule"
say "IAMule se ha quitado de $bin_dir." "IAMule removed from $bin_dir."
say "Se conserva: tu configuración en $config_dir" "Kept: your configuration in $config_dir"
if [ "$purge" = 0 ]; then
    say "Se conservan: los modelos descargados (para borrarlos, sh uninstall.sh --purge-models)." \
        "Kept: the downloaded models (run sh uninstall.sh --purge-models to delete them)."
fi
