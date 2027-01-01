#!/bin/sh
# Tests install.sh and uninstall.sh with a throwaway HOME whose name has spaces and
# non-ASCII characters.
#
#   sh packaging/unix/test-install.sh /path/to/iamule
set -u
# The messages checked are the English ones, whatever the language of who runs this.
LC_ALL=C
export LC_ALL

[ $# -eq 1 ] || { echo "usage: sh test-install.sh /path/to/iamule" >&2; exit 2; }
binary=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
scripts=$(cd "$(dirname "$0")" && pwd)
icons="$scripts/../../assets/icon"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
checks=0

fail() {
    echo "FAIL: $1"
    [ $# -gt 1 ] && echo "  $2"
    exit 1
}
check() { # name, command...
    name="$1"
    shift
    "$@" || fail "$name"
    checks=$((checks + 1))
}

HOME="$work/a b ñ"
export HOME
unset XDG_DATA_HOME XDG_CONFIG_HOME
mkdir -p "$HOME"
base_path="$PATH"

# The "archive": binary and scripts side by side.
archive="$work/archive"
mkdir -p "$archive"
cp "$binary" "$archive/iamule"
cp "$scripts/install.sh" "$scripts/uninstall.sh" "$archive/"
chmod +x "$archive/iamule"
pack_icons() {
    mkdir -p "$archive/icons"
    cp "$icons/png"/iamule-*.png "$icons/iamule.svg" "$archive/icons/" || fail packs_the_icons
}
pack_icons

case "$(uname -s)" in
    Darwin) bin_dir="$HOME/Library/Application Support/IAMule/bin" ;;
    *) bin_dir="$HOME/.local/share/iamule/bin" ;;
esac
config="$HOME/.config/iamule"
case "$(uname -s)" in
    Darwin) models_default="$HOME/Library/Application Support/IAMule/models" ;;
    *) models_default="$HOME/.local/share/iamule/models" ;;
esac

installed() { [ -x "$bin_dir/iamule" ] && [ -f "$bin_dir/uninstall.sh" ] && [ -L "$HOME/.local/bin/iamule" ]; }
runs_link() { "$HOME/.local/bin/iamule" --version >/dev/null; }
marks() { grep -c '>>> IAMule >>>' "$HOME/.profile"; }
one_mark() { [ "$(marks)" = 1 ]; }
no_profile_touched() { [ ! -e "$HOME/.profile" ] && [ ! -e "$HOME/.bashrc" ]; }
desktop_opens_panel() {
    if [ "$(uname -s)" = Linux ]; then
        grep -q 'ui --open' "$HOME/.local/share/applications/iamule.desktop"
    else
        grep -q 'ui --open' "$HOME/Applications/IAMule.command"
    fi
}
pointer_is() { [ "$(cat "$config/models-dir.txt")" = "$1" ]; }
the_icons_installed() {
    [ "$(uname -s)" != Linux ] && return 0
    [ -f "$HOME/.local/share/icons/hicolor/16x16/apps/iamule.png" ] &&
    [ -f "$HOME/.local/share/icons/hicolor/512x512/apps/iamule.png" ] &&
    [ -f "$HOME/.local/share/icons/hicolor/scalable/apps/iamule.svg" ] &&
    grep -q '^Icon=iamule$' "$HOME/.local/share/applications/iamule.desktop"
}
the_entry_has_no_icon() {
    [ "$(uname -s)" != Linux ] && return 0
    ! grep -q 'Icon=' "$HOME/.local/share/applications/iamule.desktop"
}
the_icons_uninstalled() {
    [ "$(uname -s)" != Linux ] && return 0
    [ -z "$(find "$HOME/.local/share/icons/hicolor" -name 'iamule.*' 2>/dev/null)" ]
}
adopted() {
    pointer_is "$archive/models" &&
        [ "$("$bin_dir/iamule" models --dir)" = "$archive/models" ] &&
        [ -f "$archive/models/Qwen3-4B-Q4_K_M/pieces/x" ]
}
kept_after_uninstall() {
    [ ! -e "$bin_dir" ] && [ ! -e "$HOME/.local/bin/iamule" ] &&
        [ -f "$models_default/Qwen3-0.6B-Q8_0.gguf" ] && [ -f "$config/identity.key" ] &&
        ! grep -q 'IAMule' "$HOME/.profile" &&
        grep -q 'export EDITOR=vi' "$HOME/.profile" && grep -q 'alias ll=' "$HOME/.profile"
}

printf '%s\n' 'export EDITOR=vi' > "$HOME/.profile"
printf '%s\n' "alias ll='ls -l'" >> "$HOME/.profile"
sh "$archive/install.sh" >"$work/out1" 2>&1 || { cat "$work/out1"; fail installs_the_binary_the_uninstaller_and_the_link; }
check installs_the_binary_the_uninstaller_and_the_link installed
check the_link_runs_the_installed_binary runs_link
sh "$archive/install.sh" >/dev/null 2>&1
check the_profile_gets_the_path_block_once one_mark

# A PATH that already has ~/.local/bin leaves the profiles alone.
saved_home="$HOME"
HOME="$work/second home"
mkdir -p "$HOME/.local/bin"
PATH="$HOME/.local/bin:$base_path" sh "$archive/install.sh" >/dev/null 2>&1
check a_path_that_already_has_local_bin_is_left_alone no_profile_touched
HOME="$saved_home"

check the_desktop_entry_opens_the_panel desktop_opens_panel
check the_icons_are_installed the_icons_installed

# Without icons in the archive: install succeeds and entry has no Icon=.
rm -rf "$archive/icons"
sh "$archive/install.sh" >/dev/null 2>&1
check without_icons_in_the_archive_the_entry_has_no_icon the_entry_has_no_icon
pack_icons

# With the app in the archive: it is copied and the entry runs it. A script that ends at
# once plays the app (the uninstaller also asks it to --quit).
printf '#!/bin/sh\nexit 0\n' > "$archive/iamule-app"
chmod +x "$archive/iamule-app"
sh "$archive/install.sh" >/dev/null 2>&1
desktop_runs_app() {
    if [ "$(uname -s)" = Linux ]; then
        grep -q "iamule-app\"\$" "$HOME/.local/share/applications/iamule.desktop" &&
            ! grep -q 'ui --open' "$HOME/.local/share/applications/iamule.desktop"
    else
        grep -q 'iamule-app"$' "$HOME/Applications/IAMule.command"
    fi
}
check copies_iamule_app_when_it_is_in_the_archive test -x "$bin_dir/iamule-app"
check the_desktop_entry_runs_the_app desktop_runs_app
rm -f "$archive/iamule-app" "$bin_dir/iamule-app"
sh "$archive/install.sh" >/dev/null 2>&1
check without_the_app_the_desktop_entry_runs_the_panel desktop_opens_panel

# The GPU libraries travel in two folders; a reinstall leaves nothing of the old ones.
mkdir -p "$archive/cuda" "$archive/ggml" "$bin_dir/ggml"
echo a > "$archive/cuda/a.so"
echo b > "$archive/ggml/b.so"
echo old > "$bin_dir/ggml/old.so"
sh "$archive/install.sh" >/dev/null 2>&1
check copies_the_gpu_folders sh -c '[ -f "$1/cuda/a.so" ] && [ -f "$1/ggml/b.so" ]' _ "$bin_dir"
check a_reinstall_leaves_no_stale_gpu_library test ! -e "$bin_dir/ggml/old.so"

# Models next to the installer are adopted by pointer, never moved.
mkdir -p "$archive/models/Qwen3-4B-Q4_K_M/pieces"
echo data > "$archive/models/Qwen3-4B-Q4_K_M/pieces/x"
rm -f "$config/models-dir.txt"
sh "$archive/install.sh" >/dev/null 2>&1
check models_next_to_the_installer_are_adopted_by_pointer adopted

sh "$archive/install.sh" --models-dir "$work/my models" >/dev/null 2>&1
check an_explicit_models_dir_is_written_to_the_pointer pointer_is "$work/my models"

# Update mode (what the app runs once a release is verified): the program only. Models,
# configuration, profiles and menu entries stay as they are.
printf '%s' "$work/kept models" > "$config/models-dir.txt"
cp "$HOME/.profile" "$work/profile before"
rm -f "$HOME/.local/share/applications/iamule.desktop" "$HOME/Applications/IAMule.command"
echo old > "$bin_dir/ggml/old.so"
sh "$archive/install.sh" --update --result-file "$work/result" --no-launch >/dev/null 2>&1
updated=$?
check update_mode_replaces_the_program_and_says_ok sh -c '[ "$1" -eq 0 ] && grep -q "^ok [0-9]" "$2" && [ -f "$3/ggml/b.so" ] && [ ! -e "$3/ggml/old.so" ] && [ ! -e "$3/ggml.old" ]' _ "$updated" "$work/result" "$bin_dir"
untouched_by_update() {
    pointer_is "$work/kept models" && cmp -s "$HOME/.profile" "$work/profile before" &&
        [ ! -e "$HOME/.local/share/applications/iamule.desktop" ] && [ ! -e "$HOME/Applications/IAMule.command" ] &&
        [ -f "$archive/models/Qwen3-4B-Q4_K_M/pieces/x" ]
}
check update_mode_touches_no_models_config_profile_or_entry untouched_by_update

# A copy that fails half way (here the ggml folder, after the app) puts the installed version back.
printf '#!/bin/sh\n# v1\nexit 0\n' > "$bin_dir/iamule-app"
printf '#!/bin/sh\n# v2\nexit 0\n' > "$archive/iamule-app"
mkdir -p "$work/failing cp"
printf '#!/bin/sh\nfor last; do :; done\ncase "$last" in */ggml) exit 1 ;; esac\nexec /bin/cp "$@"\n' > "$work/failing cp/cp"
chmod +x "$work/failing cp/cp"
PATH="$work/failing cp:$PATH" sh "$archive/install.sh" --update --result-file "$work/result" --no-launch >/dev/null 2>&1
broken_update=$?
kept_after_failed_update() {
    [ "$broken_update" -ne 0 ] && grep -q '^failed: ' "$work/result" && grep -q 'v1' "$bin_dir/iamule-app" &&
        [ -f "$bin_dir/ggml/b.so" ] && [ -z "$(find "$bin_dir" -name '*.old')" ]
}
check a_failed_update_keeps_the_installed_version kept_after_failed_update

# It says `running` at once, then waits for the program that started it (the app) to end.
# Not a child of this shell: a child that ended stays a zombie, which kill -0 still finds.
rm -f "$work/result"
starter=$(sh -c 'sleep 4 >/dev/null 2>&1 & echo $!')
sh "$archive/install.sh" --update --wait-pid "$starter" --result-file "$work/result" --no-launch >/dev/null 2>&1 &
installer=$!
said_running=no
for _ in $(seq 1 30); do
    if [ "$(cat "$work/result" 2>/dev/null)" = running ] && kill -0 "$starter" 2>/dev/null; then
        said_running=yes
        break
    fi
    sleep 0.1
done
wait "$installer"
check update_mode_says_running_at_once_and_waits_for_the_program_that_started_it sh -c '[ "$1" = yes ] && ! kill -0 "$2" 2>/dev/null && grep -q v2 "$3/iamule-app" && grep -q "^ok " "$4"' _ "$said_running" "$starter" "$bin_dir" "$work/result"
rm -f "$archive/iamule-app" "$bin_dir/iamule-app"

# --install-dir: the folder of the program that runs the update, wherever it is.
elsewhere="$work/elsewhere/bin"
mkdir -p "$elsewhere"
sh "$archive/install.sh" --update --install-dir "$elsewhere" --no-launch >/dev/null 2>&1
check update_mode_replaces_the_program_in_its_install_dir sh -c '[ -x "$1/iamule" ] && [ -f "$1/ggml/b.so" ]' _ "$elsewhere"

# GPU libraries the new archive does not carry are removed, as on Windows.
mv "$archive/ggml" "$work/ggml aside"
sh "$archive/install.sh" --update --install-dir "$elsewhere" --no-launch >/dev/null 2>&1
check update_mode_removes_gpu_folders_the_archive_has_not sh -c '[ ! -e "$1/ggml" ] && [ ! -e "$1/ggml.old" ] && [ -x "$1/iamule" ]' _ "$elsewhere"
mv "$work/ggml aside" "$archive/ggml"

# Uninstall keeps models and configuration, and the rest of the profile.
rm -f "$config/models-dir.txt"
echo key > "$config/identity.key"
mkdir -p "$models_default"
echo model > "$models_default/Qwen3-0.6B-Q8_0.gguf"
sh "$bin_dir/uninstall.sh" >/dev/null 2>&1 || fail uninstall_keeps_the_models_and_the_config "uninstall.sh failed"
check uninstall_keeps_the_models_and_the_config kept_after_uninstall
check uninstall_removes_the_icons the_icons_uninstalled

# --purge-models: no models next to the installer now, so none is adopted again.
rm -rf "$archive/models"
sh "$archive/install.sh" >/dev/null 2>&1
sh "$bin_dir/uninstall.sh" --purge-models >/dev/null 2>&1 || fail uninstall_with_purge_removes_the_models "uninstall.sh failed"
check uninstall_with_purge_removes_the_models test ! -e "$models_default/Qwen3-0.6B-Q8_0.gguf"

# Profiles of the user: no final newline, a symlinked one, and a block that is not closed.
HOME="$work/profiles"
mkdir -p "$HOME/dots"
printf '%s' 'export X=1' > "$HOME/.profile"
printf '%s\n' 'export Z=1' > "$HOME/dots/zshrc"
ln -s "$HOME/dots/zshrc" "$HOME/.zshrc"
sh "$archive/install.sh" >/dev/null 2>&1
check_block_on_its_own_line() {
    grep -q '^export X=1$' "$HOME/.profile" && grep -q '^# >>> IAMule >>>$' "$HOME/.profile"
}
check a_profile_without_final_newline_keeps_its_last_line check_block_on_its_own_line
sh "$archive/uninstall.sh" >/dev/null 2>&1
clean_profiles() {
    ! grep -q 'IAMule' "$HOME/.profile" "$HOME/dots/zshrc" && grep -q '^export X=1$' "$HOME/.profile" &&
        [ -L "$HOME/.zshrc" ] && grep -q '^export Z=1$' "$HOME/dots/zshrc"
}
check uninstall_cleans_profiles_and_keeps_symlinks clean_profiles

printf '%s\n' 'export A=1' '# >>> IAMule >>>' 'export B=2' > "$HOME/.profile"
cp "$HOME/.profile" "$work/unclosed"
sh "$archive/uninstall.sh" >/dev/null 2>&1
check a_profile_with_an_unclosed_block_is_left_untouched cmp -s "$HOME/.profile" "$work/unclosed"
HOME="$saved_home"

# A program folder chosen by hand (what the wizard passes): the command links to it, a
# folder with other files is refused, and uninstalling takes only what IAMule put there.
HOME="$work/custom"
mkdir -p "$HOME/documents"
echo mine > "$HOME/documents/thesis.txt"
sh "$archive/install.sh" --install-dir "$HOME/documents" >/dev/null 2>&1
status=$?
check a_folder_with_unrelated_files_is_taken sh -c '[ "$1" -eq 0 ] && [ -x "$2/iamule" ]' _ "$status" "$HOME/documents"
sh "$HOME/documents/uninstall.sh" >/dev/null 2>&1
check and_given_back_with_them sh -c '[ ! -e "$1/iamule" ] && [ -f "$1/thesis.txt" ]' _ "$HOME/documents"

refused() { # folder, a file of the user's that must survive
    sh "$archive/install.sh" --install-dir "$1" >/dev/null 2>&1 && return 1
    [ -f "$2" ] && { [ ! -e "$1/iamule" ] || [ -L "$1/iamule" ]; }
}
mkdir -p "$HOME/other/ggml"
echo mine > "$HOME/other/ggml/thesis"
check a_folder_with_another_ggml_is_refused refused "$HOME/other" "$HOME/other/ggml/thesis"
# The command's own folder, with and without an installation already linked there.
mkdir -p "$HOME/.local/bin/cuda"
echo mine > "$HOME/.local/bin/cuda/thesis"
rm -f "$HOME/.local/bin/iamule"
check the_command_folder_is_refused_as_program_folder refused "$HOME/.local/bin" "$HOME/.local/bin/cuda/thesis"
ln -s "$archive/iamule" "$HOME/.local/bin/iamule"
check the_command_folder_stays_refused_with_the_link_there refused "$HOME/.local/bin" "$HOME/.local/bin/cuda/thesis"
mkdir -p "$HOME/linked/cuda"
echo mine > "$HOME/linked/cuda/thesis"
ln -s "$archive/iamule" "$HOME/linked/iamule"
check a_folder_where_iamule_is_a_link_is_refused refused "$HOME/linked" "$HOME/linked/cuda/thesis"
quoted_refused() {
    for bad in 'a"b' 'a`b' 'a$b' 'a%b' 'a\b'; do
        sh "$archive/install.sh" --install-dir "$HOME/$bad" >/dev/null 2>&1 && return 1
        [ ! -e "$HOME/$bad" ] || return 1
    done
}
check characters_the_menu_entry_cannot_hold_are_refused quoted_refused
models_inside_refused() {
    for models in "$HOME/inside" "$HOME/inside/models"; do
        sh "$archive/install.sh" --install-dir "$HOME/inside" --models-dir "$models" >/dev/null 2>&1 && return 1
    done
    [ ! -e "$HOME/inside" ]
}
check models_inside_the_program_folder_are_refused models_inside_refused
# What `iamule setup` asks: a code, and nothing installed.
checked() { # expected code, install.sh options...
    expected="$1"
    shift
    said=$(sh "$archive/install.sh" --check "$@" 2>/dev/null)
    status=$?
    [ "$said" = "$expected" ] || { echo "  --check said '$said', not '$expected'"; return 1; }
    if [ "$expected" = ok ]; then [ $status -eq 0 ]; else [ $status -eq 1 ]; fi
}
check check_says_ok checked ok --install-dir "$HOME/checked" --models-dir "$HOME/checked models"
check check_installs_nothing test ! -e "$HOME/checked"
check check_says_taken checked "taken ggml" --install-dir "$HOME/other"
check check_says_command_folder checked command-folder --install-dir "$HOME/.local/bin"
check check_says_character checked 'character $' --install-dir "$HOME/a\$b"
check check_says_inside_program checked inside-program --install-dir "$HOME/checked" --models-dir "$HOME/checked/models"
check check_says_not_a_folder checked not-a-folder --install-dir "$HOME/documents/thesis.txt"
rm -rf "$HOME/.local/bin/cuda" "$HOME/.local/bin/iamule"
custom="$HOME/my programs/iamule"
sh "$archive/install.sh" --install-dir "$custom" >/dev/null 2>&1
check a_chosen_program_folder_gets_the_program_and_the_link sh -c '[ -x "$1/iamule" ] && [ "$(readlink "$2")" = "$1/iamule" ]' _ "$custom" "$HOME/.local/bin/iamule"
echo mine > "$custom/notes.txt"
sh "$custom/uninstall.sh" >/dev/null 2>&1
check uninstalling_a_chosen_folder_keeps_the_files_of_others sh -c '[ ! -e "$1/iamule" ] && [ ! -e "$1/uninstall.sh" ] && [ -f "$1/notes.txt" ] && [ ! -L "$2" ]' _ "$custom" "$HOME/.local/bin/iamule"
rm -f "$custom/notes.txt"
sh "$archive/install.sh" --install-dir "$custom" >/dev/null 2>&1
sh "$archive/uninstall.sh" >/dev/null 2>&1
check the_uninstaller_of_the_archive_finds_a_chosen_folder test ! -e "$custom"
HOME="$saved_home"

# With a person at the terminal and no options, the wizard of the program takes over; a
# stand-in records what it is asked. `script` provides the terminal, in its own words on
# each system.
at_terminal() { # command line
    if [ "$(uname -s)" = Darwin ]; then
        script -q /dev/null sh -c "$1" </dev/null >/dev/null 2>&1
    else
        script -qc "$1" /dev/null >/dev/null 2>&1
    fi
}
if command -v script >/dev/null 2>&1; then
    asked="$work/asked"
    wizard="$work/wizard"
    mkdir -p "$wizard"
    cp "$scripts/install.sh" "$wizard/"
    printf '#!/bin/sh\n[ "$1" = --version ] && { echo "iamule 9.9.9"; exit 0; }\nif [ "$1" = setup ]; then echo "$*" > "%s"; exit 0; fi\nexit 1\n' "$asked" > "$wizard/iamule"
    chmod +x "$wizard/iamule"
    HOME="$work/terminal"
    mkdir -p "$HOME"
    case "$(uname -s)" in
        Darwin) bin_in_home="$HOME/Library/Application Support/IAMule/bin" ;;
        *) bin_in_home="$HOME/.local/share/iamule/bin" ;;
    esac
    at_terminal "sh '$wizard/install.sh'"
    check a_person_at_the_terminal_gets_the_wizard sh -c 'grep -qx "setup --installer $2/install.sh --program-dir $3" "$1"' _ "$asked" "$wizard" "$bin_in_home"
    rm -f "$asked"
    # Already installed elsewhere: that folder is the one offered, to be updated there.
    mkdir -p "$HOME/my iamule ñ" "$HOME/.local/bin"
    cp "$wizard/iamule" "$HOME/my iamule ñ/iamule"
    ln -s "$HOME/my iamule ñ/iamule" "$HOME/.local/bin/iamule"
    # A build of one's own, without the uninstaller, is not an installation.
    at_terminal "sh '$wizard/install.sh'"
    check the_wizard_leaves_a_build_alone sh -c 'grep -qx "setup --installer $2/install.sh --program-dir $3" "$1"' _ "$asked" "$wizard" "$bin_in_home"
    rm -f "$asked"
    : > "$HOME/my iamule ñ/uninstall.sh"
    at_terminal "sh '$wizard/install.sh'"
    check the_wizard_is_offered_the_folder_iamule_is_in sh -c 'grep -qx "setup --installer $2/install.sh --program-dir $3" "$1"' _ "$asked" "$wizard" "$HOME/my iamule ñ"
    rm -f "$asked" "$HOME/.local/bin/iamule"
    at_terminal "sh '$wizard/install.sh' --models-dir '$work/m'"
    check with_options_there_is_no_wizard test ! -e "$asked"
    sh "$wizard/install.sh" </dev/null >/dev/null 2>&1
    check without_a_terminal_there_is_no_wizard test ! -e "$asked"
    HOME="$saved_home"
fi

# In the usual folder too, only IAMule's files go.
sh "$archive/install.sh" >/dev/null 2>&1
echo mine > "$bin_dir/notes.txt"
sh "$bin_dir/uninstall.sh" >/dev/null 2>&1
check uninstalling_the_usual_folder_keeps_the_files_of_others sh -c '[ ! -e "$1/iamule" ] && [ -f "$1/notes.txt" ]' _ "$bin_dir"
rm -rf "$bin_dir"

# Start on login: turned on once, never put back after the person removes it.
HOME="$work/auto start ñ"
mkdir -p "$HOME"
case "$(uname -s)" in
    Darwin)
        auto="$HOME/Library/LaunchAgents/org.iamule.app.plist"
        auto_bin="$HOME/Library/Application Support/IAMule/bin"
        ;;
    *)
        auto="$HOME/.config/autostart/iamule.desktop"
        auto_bin="$HOME/.local/share/iamule/bin"
        ;;
esac
marker="$HOME/.config/iamule/autostart-set"
starts() { # the folder of the app
    if [ "$(uname -s)" = Darwin ]; then
        grep -qF "<string>$1/iamule-app</string>" "$auto" && grep -qF '<string>--background</string>' "$auto" &&
            grep -qF '<key>RunAtLoad</key>' "$auto"
    else
        grep -qxF "Exec=\"$1/iamule-app\" --background" "$auto"
    fi
}
not_started() { [ ! -e "$auto" ]; }
update_it() { sh "$archive/install.sh" --update --no-launch >/dev/null 2>&1; }
rm -f "$archive/iamule-app"
sh "$archive/install.sh" >/dev/null 2>&1
check without_the_app_nothing_starts_on_login sh -c '[ ! -e "$1" ] && [ ! -e "$2" ]' _ "$auto" "$marker"
printf '#!/bin/sh\nexit 0\n' > "$archive/iamule-app"
chmod +x "$archive/iamule-app"
sh "$archive/install.sh" >/dev/null 2>&1
check the_first_installation_starts_the_app_on_login_in_the_background starts "$auto_bin"
rm -f "$auto"
sh "$archive/install.sh" >/dev/null 2>&1
update_it
check what_the_person_removed_is_not_put_back not_started
sh "$auto_bin/uninstall.sh" >/dev/null 2>&1
check uninstall_forgets_that_it_was_turned_on test ! -e "$marker"
sh "$archive/install.sh" >/dev/null 2>&1
check a_new_installation_turns_it_on_again starts "$auto_bin"
sh "$auto_bin/uninstall.sh" >/dev/null 2>&1
check uninstall_removes_the_autostart not_started
sh "$archive/install.sh" --no-autostart >/dev/null 2>&1
check told_not_to_it_does_not_start_on_login sh -c '[ ! -e "$1" ] && [ -e "$2" ]' _ "$auto" "$marker"
update_it
check an_update_keeps_that_no not_started
# An installation from before this existed: its first update turns it on.
sh "$archive/install.sh" >/dev/null 2>&1
rm -f "$auto" "$marker"
update_it
check the_first_update_of_an_earlier_installation_turns_it_on starts "$auto_bin"
rm -f "$auto" "$marker"
sh "$archive/install.sh" --update --install-dir "$work/unpacked copy" --no-launch >/dev/null 2>&1
check updating_a_copy_that_is_not_an_installation_leaves_the_start_alone sh -c '[ ! -e "$1" ] && [ ! -e "$2" ]' _ "$auto" "$marker"
sh "$archive/install.sh" >/dev/null 2>&1
sh "$archive/install.sh" --install-dir "$HOME/moved" >/dev/null 2>&1
check the_start_follows_the_program_to_another_folder starts "$HOME/moved"
sh "$auto_bin/uninstall.sh" >/dev/null 2>&1
check uninstalling_another_folder_keeps_the_start_of_the_one_in_use starts "$HOME/moved"
check uninstalling_another_folder_does_not_forget_that_it_was_turned_on test -e "$marker"
rm -f "$archive/iamule-app"
HOME="$saved_home"

# Refusals.
mkdir -p "$work/fake"
printf '#!/bin/sh\necho MINGW64_NT-10.0\n' > "$work/fake/uname"
chmod +x "$work/fake/uname"
refused=$(PATH="$work/fake:$base_path" sh "$archive/install.sh" 2>&1)
status=$?
check an_unsupported_system_is_refused sh -c '[ "$1" -eq 1 ] && printf "%s" "$2" | grep -q "unsupported system"' _ "$status" "$refused"

# In Spanish on a Spanish system, in English on any other.
speaks() { # locale, words expected from install.sh
    HOME="$work/speaks" LC_ALL="$1" sh "$archive/install.sh" 2>&1 | grep -q "$2"
}
check a_spanish_system_is_spoken_to_in_spanish speaks es_ES.UTF-8 'instalado en'
check any_other_system_is_spoken_to_in_english speaks fr_FR.UTF-8 'installed in'

broken="$work/broken"
mkdir -p "$broken"
printf '#!/bin/sh\nexit 1\n' > "$broken/iamule"
chmod +x "$broken/iamule"
cp "$scripts/install.sh" "$broken/"
sh "$broken/install.sh" >/dev/null 2>&1
status=$?
check a_binary_that_does_not_run_is_refused test "$status" -eq 1

echo "PASS: $checks checks"
