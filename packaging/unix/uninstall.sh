#!/bin/sh
# Removes IAMule for the current user: the program, the command link, the panel launcher
# and the PATH block of the shell profiles. The models and the configuration stay unless
# --purge-models is given, which deletes only the files IAMule downloaded into the
# models folder.
#
#   sh uninstall.sh [--purge-models]
set -eu

purge=0
for arg in "$@"; do
    case "$arg" in
        --purge-models) purge=1 ;;
        *)
            echo "usage: sh uninstall.sh [--purge-models]" >&2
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
        echo "unsupported system: $system" >&2
        exit 1
        ;;
esac

# The app closes itself, and stops its node by PID, when asked with --quit.
if [ -x "$bin_dir/iamule-app" ]; then
    "$bin_dir/iamule-app" --quit >/dev/null 2>&1 || true
    sleep 1
fi

if [ "$purge" = 1 ]; then
    if [ -x "$bin_dir/iamule" ]; then
        "$bin_dir/iamule" models --purge -y
    else
        echo "iamule is missing: the models cannot be purged."
    fi
fi

# The link, only if it is ours.
link="$HOME/.local/bin/iamule"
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
        echo "Left $profile alone: its IAMule block is not closed; remove it by hand." >&2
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

rm -rf "$bin_dir"

echo "IAMule removed from $bin_dir."
echo "Kept: your configuration in ${XDG_CONFIG_HOME:-$HOME/.config}/iamule"
if [ "$purge" = 0 ]; then
    echo "Kept: the downloaded models (run sh uninstall.sh --purge-models to delete them)."
fi
