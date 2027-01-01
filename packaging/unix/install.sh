#!/bin/sh
# Installs IAMule for the current user on Linux or macOS (no root needed): the program with
# the GPU libraries of the archive (`cuda` and `ggml` folders), the `iamule` command in ~/.local/bin and a way to open the app (or the local panel,
# if the archive has no app). Models are never moved or copied.
#
#   sh install.sh [--models-dir DIR] [--install-dir DIR] [--no-autostart]
#
# --check installs nothing: it says whether those folders can be used, `ok`, or why not as
# a short code (`command-folder`, `character $`, `taken ggml`, `inside-program`,
# `not-a-folder`) with status 1. The rules live only here; `iamule setup` asks this way and
# translates the code.
#
#   sh install.sh --check [--models-dir DIR] [--install-dir DIR]
#
# With a person at the terminal and no options, it opens the program's wizard
# (`iamule setup`), which asks for the folders (not when IAMule is already installed) and
# about starting on login, and runs this script again with the answers.
#
# With the app, the first installation that knows how makes it start on login, in the
# background (XDG autostart; a LaunchAgent on macOS). A marker in the configuration says it
# was done once, so that an update never puts back what the person removed. --no-autostart
# leaves it off, and counts as that once.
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

# Messages in Spanish when the locale in force is Spanish, else in English (the same rule
# as `iamule setup`).
case "${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}" in
    es*) spanish=yes ;;
    *) spanish=no ;;
esac
say() { # Spanish, English
    if [ "$spanish" = yes ]; then printf '%s\n' "$1"; else printf '%s\n' "$2"; fi
}

usage() {
    say "uso: sh install.sh [--check] [--models-dir DIR] [--install-dir DIR] [--no-autostart]" \
        "usage: sh install.sh [--check] [--models-dir DIR] [--install-dir DIR] [--no-autostart]" >&2
    say "     sh install.sh --update [--install-dir DIR] [--wait-pid PID] [--result-file FILE] [--no-launch]" \
        "       sh install.sh --update [--install-dir DIR] [--wait-pid PID] [--result-file FILE] [--no-launch]" >&2
    exit 1
}
models_dir=""
install_dir=""
update=no
check=no
wait_pid=""
result_file=""
launch=yes
autostart=yes
options=$#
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
        --check) check=yes; shift ;;
        --no-launch) launch=no; shift ;;
        --no-autostart) autostart=no; shift ;;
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
        say "sistema no compatible: $system" "unsupported system: $system" >&2
        exit 1
        ;;
esac
usual_bin_dir="$bin_dir"
# The folder of the program that runs the update, the one to replace; or the one chosen.
if [ -n "$install_dir" ]; then
    case "$install_dir" in
        /*) bin_dir="${install_dir%/}" ;;
        *) bin_dir="$(pwd)/${install_dir%/}" ;;
    esac
fi

# A relative models folder is relative to where the installer runs.
if [ -n "$models_dir" ]; then
    case "$models_dir" in
        /*) ;;
        *) models_dir="$(pwd)/$models_dir" ;;
    esac
fi

# The code of why the chosen folders cannot be used; nothing if they can.
folder_problem() {
    if [ -e "$bin_dir" ] && [ ! -d "$bin_dir" ]; then
        echo not-a-folder
        return
    fi
    # The command is a link in ~/.local/bin to the program: the program cannot live there,
    # nor anywhere iamule is a link (copying would write through it).
    if [ "$bin_dir" = "$HOME/.local/bin" ] || [ "$bin_dir" -ef "$HOME/.local/bin" ] || [ -L "$bin_dir/iamule" ]; then
        echo command-folder
        return
    fi
    if [ "$bin_dir" != "$usual_bin_dir" ]; then
        # The menu entry cannot hold these unescaped.
        for bad in '"' '`' '$' '%' '\'; do
            case "$bin_dir" in
                *"$bad"*)
                    printf 'character %s\n' "$bad"
                    return
                    ;;
            esac
        done
        # Installing replaces cuda and ggml whole: never somebody else's.
        if [ ! -f "$bin_dir/iamule" ]; then
            for name in iamule iamule-app iamule-cuda12 uninstall.sh cuda ggml; do
                for taken in "$name" "$name.old"; do
                    if [ -e "$bin_dir/$taken" ]; then
                        echo "taken $taken"
                        return
                    fi
                done
            done
        fi
    fi
    if [ -n "$models_dir" ]; then
        case "${models_dir%/}/" in
            "$bin_dir"/*)
                echo inside-program
                return
                ;;
        esac
        if [ -e "$models_dir" ] && [ ! -d "$models_dir" ]; then
            echo not-a-folder
        fi
    fi
}
if [ "$check" = yes ]; then
    problem=$(folder_problem)
    echo "${problem:-ok}"
    [ -z "$problem" ]
    exit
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

config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/iamule"

# The entry that starts the app, written whole.
write_login_entry() { # file
    mkdir -p "$(dirname "$1")" || return 1
    if [ "$system" = Darwin ]; then
        program=$(printf '%s' "$bin_dir/iamule-app" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g')
        cat > "$1" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>org.iamule.app</string>
    <key>ProgramArguments</key>
    <array>
        <string>$program</string>
        <string>--background</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
EOF
    else
        cat > "$1" <<EOF
[Desktop Entry]
Type=Application
Name=IAMule
Exec="$bin_dir/iamule-app" --background
Terminal=false
EOF
    fi
}
# Turns it on the first time; later only rewrites what is still there, which follows the
# program to its folder. A failure here never fails the installation.
start_on_login() {
    [ -x "$bin_dir/iamule-app" ] || return 0
    # As the uninstaller names it: no "./" or "..".
    bin_dir=$(cd "$bin_dir" && pwd) || return 0
    if [ "$system" = Darwin ]; then
        entry="$HOME/Library/LaunchAgents/org.iamule.app.plist"
    else
        case "${XDG_CONFIG_HOME:-}" in
            /*) entry="$XDG_CONFIG_HOME/autostart/iamule.desktop" ;;
            *) entry="$HOME/.config/autostart/iamule.desktop" ;;
        esac
    fi
    marker="$config_dir/autostart-set"
    if [ "$autostart" = no ]; then
        rm -f "$entry" && mkdir -p "$config_dir" &&
            printf '%s\n' "$bin_dir/iamule-app" > "$marker"
    elif [ -e "$marker" ]; then
        # Whose it is: uninstalling another copy leaves it.
        printf '%s\n' "$bin_dir/iamule-app" > "$marker"
        [ -f "$entry" ] || return 0
        # Only the program changes: whatever else the desktop added to the entry stays.
        if [ "$system" = Darwin ]; then
            write_login_entry "$entry"
        else
            line="Exec=\"$bin_dir/iamule-app\" --background" awk '
                /^Exec=/ { print ENVIRON["line"]; next }
                { print }
            ' "$entry" > "$entry.iamule-tmp" && cat "$entry.iamule-tmp" > "$entry" && rm -f "$entry.iamule-tmp"
        fi
    else
        write_login_entry "$entry" && mkdir -p "$config_dir" &&
            printf '%s\n' "$bin_dir/iamule-app" > "$marker"
    fi || say "IAMule no arrancará al iniciar sesión" "IAMule will not start on login" >&2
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
        # Only for an installation (its uninstaller undoes it), not an unpacked copy.
        if [ "$bin_dir" = "$usual_bin_dir" ] || [ -f "$bin_dir/.iamule-custom" ]; then
            start_on_login
        fi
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
    say "el iamule que acompaña a este instalador no funciona en este equipo" \
        "the iamule next to this installer does not run on this machine" >&2
    exit 1
fi

# A person at the terminal and nothing said: the wizard asks, then runs this script again
# with the answers. It offers the folder IAMule is in now, if any.
if [ "$options" -eq 0 ] && [ -t 0 ] && [ -t 1 ]; then
    offered="$bin_dir"
    if [ -L "$HOME/.local/bin/iamule" ]; then
        target=$(readlink "$HOME/.local/bin/iamule")
        # Only an installation, which has its uninstaller: not a build the link points to.
        if [ -x "$target" ] && [ -f "$(dirname "$target")/uninstall.sh" ]; then
            offered=$(dirname "$target")
        fi
    fi
    exec "$here/iamule" setup --installer "$here/install.sh" --program-dir "$offered"
fi
refuse() {
    echo "$1" >&2
    exit 1
}
problem=$(folder_problem)
case "$problem" in
    "") ;;
    command-folder) refuse "$(say "en $bin_dir va el enlace de la orden iamule: elige otra carpeta para el programa" \
        "$bin_dir is where the iamule command is linked: choose another folder for the program")" ;;
    "character "*) refuse "$(say "la carpeta del programa no puede llevar \" \` \$ % ni una barra invertida: $bin_dir" \
        "the program folder cannot hold \" \` \$ % or a backslash: $bin_dir")" ;;
    "taken "*) refuse "$(say "$bin_dir/${problem#taken } ya existe y la instalación lo sustituiría: elige otra carpeta para el programa" \
        "$bin_dir/${problem#taken } is already there and installing would replace it: choose another folder for the program")" ;;
    inside-program) refuse "$(say "la carpeta de los modelos no puede estar dentro de la del programa ($bin_dir)" \
        "the models folder cannot be inside the program folder ($bin_dir)")" ;;
    *) refuse "$(say "las carpetas del programa y de los modelos no pueden ser archivos ($problem)" \
        "the program and models folders cannot be files ($problem)")" ;;
esac
if ! install_program; then
    restore_program
    say "no se ha podido copiar el programa a $bin_dir${unrestored:+; sin restaurar:$unrestored}" \
        "the program could not be copied to $bin_dir${unrestored:+; not put back:$unrestored}" >&2
    exit 1
fi
forget_old
# Marks a folder chosen by hand, so that the uninstaller finds it and takes only what
# IAMule put in it.
if [ "$bin_dir" != "$usual_bin_dir" ]; then
    : > "$bin_dir/.iamule-custom"
fi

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

start_on_login

# Models: point at the folder, never move or copy anything.
pointer="$config_dir/models-dir.txt"
write_pointer() {
    mkdir -p "$config_dir"
    printf '%s' "$1" > "$pointer"
}
if [ -n "$models_dir" ]; then
    write_pointer "$models_dir"
elif [ -d "$here/models" ]; then
    # The binary decides: it adopts the folder only if it holds IAMule models.
    "$bin_dir/iamule" models --adopt "$here/models"
fi

echo ""
models_folder=$("$bin_dir/iamule" models --dir)
say "$version instalado en $bin_dir" "$version installed in $bin_dir"
say "Carpeta de los modelos: $models_folder" "Models folder: $models_folder"
echo ""
say "Abre una terminal NUEVA (para que vea el PATH) y prueba:" \
    "Open a NEW terminal (so it sees the PATH) and try:"
echo "  iamule status"
echo "  iamule download --model-id qwen3-4b"
say "o abre IAMule desde el menú de aplicaciones, o ejecuta: iamule ui --open" \
    "or open IAMule from your applications menu, or run: iamule ui --open"
