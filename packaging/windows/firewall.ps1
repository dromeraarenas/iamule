# The Windows firewall rules that let other nodes connect to IAMule, dot-sourced by
# install.ps1 (-FirewallCommandFile) and uninstall.ps1. They are the only thing that needs an
# administrator: one prompt, for netsh alone.

# Kept in the program folder once the rules exist, so that only then is the prompt asked
# for again, to remove them.
$FirewallMarker = 'firewall.txt'

# The netsh commands for the programs that listen (the node and its GPU build), as one
# cmd line. Every rule of a program is deleted first: a refused Windows firewall prompt
# leaves a blocking rule, which would win over the one added.
# It is empty for a folder with a `%`: cmd would expand %NAME% even inside quotes.
function Get-FirewallCommand([string]$installDir, [switch]$Remove) {
    if ($installDir.Contains('%')) { return '' }
    # Asked of Windows, not of %SystemRoot%: what runs elevated is not the user's to redirect.
    $netsh = Join-Path ([Environment]::GetFolderPath('System')) 'netsh.exe'
    $programs = 'iamule.exe', 'iamule-cuda12.exe' | ForEach-Object { Join-Path $installDir $_ }
    $delete = @($programs | ForEach-Object { "$netsh advfirewall firewall delete rule name=all program=`"$_`"" }) -join ' & '
    if ($Remove) { return $delete }
    $add = @($programs | ForEach-Object {
        "$netsh advfirewall firewall add rule name=`"IAMule`" dir=in action=allow program=`"$_`" enable=yes profile=domain,private,public"
    }) -join ' && '
    "$delete & $add"
}

# Runs it as administrator. False if the prompt was refused or a rule could not be added.
# With -Log (the tests) the command is only written down: nothing is elevated or changed.
function Invoke-Firewall([string]$command, [string]$log) {
    if (-not $command) { return $false }
    try {
        if ($log) {
            Add-Content -LiteralPath $log -Value $command -Encoding UTF8
            return $true
        }
        $cmd = Join-Path ([Environment]::GetFolderPath('System')) 'cmd.exe'
        $process = Start-Process -FilePath $cmd -ArgumentList "/d /c $command" -Verb RunAs -WindowStyle Hidden -Wait -PassThru
        return $process.ExitCode -eq 0
    } catch {
        return $false
    }
}
