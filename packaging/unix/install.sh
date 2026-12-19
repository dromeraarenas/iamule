#!/bin/sh
# Installs IAMule for the current user on Linux or macOS (no root needed): the program with
# the GPU libraries of the archive (`cuda` and `ggml` folders), the `iamule` command in ~/.local/bin and a way to open the app (or the local panel,
# if the archive has no app). Models are never moved or copied.
#
#   sh install.sh [--models-dir DIR]
set -eu

models_dir=""
while [ $# -gt 0 ]; do
    case "$1" in
        --models-dir)
            [ $# -ge 2 ] || { echo "--models-dir needs a folder" >&2; exit 1; }
            models_dir="$2"
            shift 2
            ;;
        *)
            echo "usage: sh install.sh [--models-dir DIR]" >&2
            exit 1
            ;;
    esac
done

here=$(cd "$(dirname "$0")" && pwd)

# XDG_DATA_HOME counts only if absolute, as in the binary.
case "${XDG_DATA_HOME:-}" in
    /*) data_home="$XDG_DATA_HOME" ;;
    *) data_home="$HOME/.local/share" ;;
esac

system=$(uname -s)
case "$system" in
    Linux)
        bin_dir="$data_home/iamule/bin"
        ;;
    Darwin)
        bin_dir="$HOME/Library/Application Support/IAMule/bin"
        ;;
    *)
        echo "unsupported system: $system" >&2
        exit 1
        ;;
esac

if [ ! -x "$here/iamule" ] || ! "$here/iamule" --version >/dev/null 2>&1; then
    echo "the iamule next to this installer does not run on this machine" >&2
    exit 1
fi
version=$("$here/iamule" --version)

# Program and uninstaller.
mkdir -p "$bin_dir"
for name in iamule iamule-app iamule-cuda12 uninstall.sh; do
    if [ -f "$here/$name" ]; then
        # Copy beside and rename: works while IAMule runs ("Text file busy" otherwise).
        cp "$here/$name" "$bin_dir/$name.new"
        chmod +x "$bin_dir/$name.new"
        mv -f "$bin_dir/$name.new" "$bin_dir/$name"
        if [ "$system" = Darwin ]; then
            xattr -d com.apple.quarantine "$bin_dir/$name" 2>/dev/null || true
        fi
    fi
done

# The GPU libraries the archive carries (cuda, ggml): replaced as a whole, so that none of an
# older version stays behind.
for name in cuda ggml; do
    if [ -d "$here/$name" ]; then
        rm -rf "${bin_dir:?}/$name"
        cp -R "$here/$name" "$bin_dir/$name"
    fi
done

# The command.
mkdir -p "$HOME/.local/bin"
ln -sf "$bin_dir/iamule" "$HOME/.local/bin/iamule"

# ~/.local/bin on the PATH of future shells, once.
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *)
        add_block() {
            profile="$1"
            if ! grep -q '>>> IAMule >>>' "$profile" 2>/dev/null; then
                {
                    # A blank line first: the profile may not end with a newline.
                    echo ''
                    echo '# >>> IAMule >>>'
                    echo 'export PATH="$HOME/.local/bin:$PATH"'
                    echo '# <<< IAMule <<<'
                } >> "$profile"
            fi
        }
        add_block "$HOME/.profile"
        [ -f "$HOME/.bashrc" ] && add_block "$HOME/.bashrc"
        if [ -f "$HOME/.zshrc" ] || [ -f "$HOME/.zprofile" ]; then
            [ -f "$HOME/.zshrc" ] && add_block "$HOME/.zshrc"
            [ -f "$HOME/.zprofile" ] && add_block "$HOME/.zprofile"
        elif [ "$system" = Darwin ]; then
            add_block "$HOME/.zprofile"
        fi
        ;;
esac

# Access to the app; without it in the archive, to the panel in the browser.
if [ -x "$bin_dir/iamule-app" ]; then
    command_line="\"$bin_dir/iamule-app\""
    comment="IAMule"
    terminal=false
else
    command_line="\"$bin_dir/iamule\" ui --open"
    comment="IAMule local panel"
    terminal=true
fi
if [ "$system" = Linux ]; then
    apps="$data_home/applications"
    mkdir -p "$apps"
    cat > "$apps/iamule.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=IAMule
Comment=$comment
Exec=$command_line
Terminal=$terminal
Categories=Network;
EOF
    if [ -d "$here/icons" ]; then
        for sz in 16 24 32 48 64 128 256 512; do
            if [ -f "$here/icons/iamule-$sz.png" ]; then
                mkdir -p "$data_home/icons/hicolor/${sz}x${sz}/apps"
                cp "$here/icons/iamule-$sz.png" "$data_home/icons/hicolor/${sz}x${sz}/apps/iamule.png"
            fi
        done
        if [ -f "$here/icons/iamule.svg" ]; then
            mkdir -p "$data_home/icons/hicolor/scalable/apps"
            cp "$here/icons/iamule.svg" "$data_home/icons/hicolor/scalable/apps/iamule.svg"
        fi
        echo "Icon=iamule" >> "$apps/iamule.desktop"
    fi
else
    mkdir -p "$HOME/Applications"
    {
        echo '#!/bin/sh'
        echo "exec $command_line"
    } > "$HOME/Applications/IAMule.command"
    chmod +x "$HOME/Applications/IAMule.command"
fi

# Models: point at the folder, never move or copy anything.
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/iamule"
pointer="$config_dir/models-dir.txt"
write_pointer() {
    mkdir -p "$config_dir"
    printf '%s' "$1" > "$pointer"
}
if [ -n "$models_dir" ]; then
    case "$models_dir" in
        /*) write_pointer "$models_dir" ;;
        *) write_pointer "$(pwd)/$models_dir" ;;
    esac
elif [ -d "$here/models" ]; then
    # The binary decides: it adopts the folder only if it holds IAMule models.
    "$bin_dir/iamule" models --adopt "$here/models"
fi

echo ""
echo "IAMule $version installed in $bin_dir"
echo "Models folder: $("$bin_dir/iamule" models --dir)"
echo ""
echo "Open a NEW terminal (so it sees the PATH) and try:"
echo "  iamule status"
echo "  iamule download --model-id qwen3-4b"
echo "or open IAMule from your applications menu, or run: iamule ui --open"
