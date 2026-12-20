#!/bin/sh
# Installs IAMule for the current user on Linux or macOS (no root needed): the program with
# the GPU libraries of the archive (`cuda` and `ggml` folders), the `iamule` command in ~/.local/bin and a way to open the app (or the local panel,
# if the archive has no app). Models are never moved or copied.
#
#   sh install.sh [--models-dir DIR]
#
# --update is what the app (and `iamule update`) run once a release is downloaded and its
# signature checked: it writes `running` to --result-file at once (the app waits for that
# word before it quits), waits for --wait-pid to end, replaces only the program in
# --install-dir (by default the usual folder; never the models, the configuration, the
# PATH or the menu entries), keeps the current version if anything fails, writes
# `ok <version>` or `failed: <why>` to --result-file and opens the app again unless
# --no-launch.
#
#   sh install.sh --update [--install-dir DIR] [--wait-pid PID] [--result-file FILE] [--no-launch]
set -eu

usage() {
    echo "usage: sh install.sh [--models-dir DIR]" >&2
    echo "       sh install.sh --update [--install-dir DIR] [--wait-pid PID] [--result-file FILE] [--no-launch]" >&2
    exit 1
}
models_dir=""
install_dir=""
update=no
wait_pid=""
result_file=""
launch=yes
while [ $# -gt 0 ]; do
    case "$1" in
        --models-dir | --install-dir | --wait-pid | --result-file)
            [ $# -ge 2 ] || usage
            case "$1" in
                --models-dir) models_dir="$2" ;;
                --install-dir) install_dir="$2" ;;
                --wait-pid) wait_pid="$2" ;;
                --result-file) result_file="$2" ;;
            esac
            shift 2
            ;;
        --update) update=yes; shift ;;
        --no-launch) launch=no; shift ;;
        *) usage ;;
    esac
done

write_result() {
    [ -n "$result_file" ] || return 0
    mkdir -p "$(dirname "$result_file")" && printf '%s' "$1" > "$result_file"
}
# The start time of a process, to tell it from a later one with the same id (empty where
# ps cannot say it).
started_at() {
    ps -o lstart= -p "$1" 2>/dev/null || true
}
if [ "$update" = yes ]; then
    # The program that started the update waits for `running` before it ends, so it is
    # still alive here: its start time now is its own.
    waited_start=""
    if [ -n "$wait_pid" ]; then
        waited_start=$(started_at "$wait_pid")
    fi
    write_result running || true
fi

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
# The folder of the program that runs the update, the one to replace.
if [ -n "$install_dir" ]; then
    bin_dir="$install_dir"
fi

version=""
if [ -x "$here/iamule" ] && "$here/iamule" --version >/dev/null 2>&1; then
    version=$("$here/iamule" --version)
fi

# The program, the uninstaller and the GPU libraries (cuda, ggml, each replaced as a whole
# so that none of an older version stays behind, and removed if the archive has none).
# What is replaced is moved aside first (renaming works while IAMule runs) and put back if
# anything fails.
replaced=""
unrestored=""
install_program() {
    mkdir -p "$bin_dir" || return 1
    for name in iamule iamule-app iamule-cuda12 uninstall.sh cuda ggml; do
        if [ ! -e "$here/$name" ]; then
            case "$name" in
                cuda | ggml) ;;
                *) continue ;;
            esac
        fi
        if [ -e "$bin_dir/$name" ] || [ -L "$bin_dir/$name" ]; then
            rm -rf "${bin_dir:?}/$name.old"
            # A folder moved onto one that is still there would land inside it.
            if [ -e "$bin_dir/$name.old" ]; then
                return 1
            fi
            mv -f "$bin_dir/$name" "$bin_dir/$name.old" || return 1
            replaced="$replaced $name"
        fi
        [ -e "$here/$name" ] || continue
        cp -R "$here/$name" "$bin_dir/$name" || return 1
        if [ -f "$bin_dir/$name" ]; then
            chmod +x "$bin_dir/$name" || return 1
        fi
        if [ "$system" = Darwin ]; then
            xattr -dr com.apple.quarantine "$bin_dir/$name" 2>/dev/null || true
        fi
    done
}
# Puts back all that can be, each on its own (never onto what is left of the new one), and
# names in $unrestored what could not be; it never stops the script (set -e).
restore_program() {
    for name in $replaced; do
        rm -rf "${bin_dir:?}/$name" 2>/dev/null || true
        if [ -e "$bin_dir/$name" ] || ! mv -f "$bin_dir/$name.old" "$bin_dir/$name"; then
            unrestored="$unrestored $name"
        fi
    done
}
forget_old() {
    for name in $replaced; do
        rm -rf "${bin_dir:?}/$name.old"
    done
}

if [ "$update" = yes ]; then
    if [ -n "$wait_pid" ]; then
        waited=0
        while kill -0 "$wait_pid" 2>/dev/null && [ "$(started_at "$wait_pid")" = "$waited_start" ] &&
            [ $waited -lt 120 ]; do
            sleep 1
            waited=$((waited + 1))
        done
    fi
    if [ -z "$version" ]; then
        outcome="failed: the iamule next to this installer does not run on this machine"
    elif install_program; then
        forget_old
        outcome="ok $(echo "$version" | sed 's/^iamule //; s/ (.*//')"
    else
        restore_program
        outcome="failed: the program could not be copied to $bin_dir"
        if [ -n "$unrestored" ]; then
            outcome="$outcome; these could not be put back and are beside it as .old:$unrestored"
        fi
    fi
    echo "$outcome"
    write_result "$outcome" || true
    if [ "$launch" = yes ] && [ -x "$bin_dir/iamule-app" ]; then
        nohup "$bin_dir/iamule-app" >/dev/null 2>&1 &
    fi
    case "$outcome" in
        ok*) exit 0 ;;
        *) exit 1 ;;
    esac
fi

if [ -z "$version" ]; then
    echo "the iamule next to this installer does not run on this machine" >&2
    exit 1
fi
if ! install_program; then
    restore_program
    echo "the program could not be copied to $bin_dir${unrestored:+; not put back:$unrestored}" >&2
    exit 1
fi
forget_old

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
