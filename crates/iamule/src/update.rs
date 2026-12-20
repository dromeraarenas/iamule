//! `iamule update`: the console's way to the update the app offers. It asks GitHub for
//! the latest release, downloads it, checks its signature and runs its installer in
//! update mode (see `iamule-update`).

use std::io::{BufRead, Write};

use anyhow::{Context, Result};
use clap::Args;
use iamule_update::{InstallerOptions, Step, Version};

#[derive(Args, Debug)]
pub struct UpdateArgs {
    /// Only say whether a newer release exists; download nothing.
    #[arg(long)]
    check: bool,
}

pub fn run(args: UpdateArgs, yes: bool) -> Result<()> {
    let agent = iamule_update::agent();
    let current = Version::current();
    eprintln!("Asking GitHub for the latest release (GitHub sees this computer's IP address)…");
    let Some(latest) = iamule_update::available(&agent)
        .with_context(|| format!("could not ask {}", iamule_update::latest_url()))?
    else {
        println!("IAMule {current} is up to date.");
        return Ok(());
    };
    if args.check {
        println!(
            "IAMule {latest} is available (this is {current}). Run `iamule update` to install it."
        );
        return Ok(());
    }
    if !yes && !confirm(latest)? {
        println!("Nothing was changed.");
        return Ok(());
    }

    let mut last = 0;
    let prepared = iamule_update::prepare(&agent, latest, &mut |step| match step {
        Step::Downloading(done, total) => {
            let percent = total.map_or(0, |t| done * 100 / t.max(1));
            if percent != last {
                last = percent;
                eprint!("\rDownloading IAMule {latest}: {percent} %");
            }
        }
        Step::Verifying => eprintln!("\nChecking the signature and the SHA-256…"),
        Step::Extracting => eprintln!("Extracting…"),
    })?;

    let exe = std::env::current_exe().context("where this program is")?;
    let options = InstallerOptions {
        install_dir: exe.parent().context("the program's folder")?.to_path_buf(),
        // On Windows this program keeps its own .exe open: the installer waits for it.
        wait_pid: cfg!(windows).then_some(std::process::id()),
        reopen: false,
        visible: true,
    };
    let mut installer = iamule_update::start_installer(&prepared, &options)?;
    if cfg!(windows) {
        println!(
            "Signature checked. The installer of IAMule {latest} continues in its own window once this one ends; it stops IAMule first."
        );
        return Ok(());
    }
    // Elsewhere the files can be replaced while this program runs: wait for the installer.
    let status = installer.wait().context("the installer")?;
    match iamule_update::take_outcome(&prepared) {
        Some(Ok(version)) => println!("IAMule {version} is installed. Restart IAMule to use it."),
        Some(Err(why)) => anyhow::bail!("the update failed, IAMule {current} is kept: {why}"),
        None => anyhow::ensure!(status.success(), "the installer failed ({status})"),
    }
    Ok(())
}

fn confirm(latest: Version) -> Result<bool> {
    print!(
        "Update to IAMule {latest}? IAMule (the app and the node it runs) stops while it installs. [y/N] "
    );
    std::io::stdout().flush()?;
    let mut answer = String::new();
    std::io::stdin().lock().read_line(&mut answer)?;
    Ok(matches!(
        answer.trim(),
        "y" | "Y" | "yes" | "s" | "si" | "sí"
    ))
}
