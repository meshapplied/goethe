// First start of a new goethed: an older goethe's updater compared the engine against its own pin, so the installed goethe-engine can lag this build's pin; bring it there once, in the background, with clear log lines. A shim for nodes updated by goethe 0.4.0 or older: remove in 0.6.0.

use std::path::Path;
use std::process::{Command, Stdio};

pub fn behind(installed: Option<&str>, pinned_present: bool) -> bool {
    // An installed goethe-engine that is not this build's pinned layer; no engine at all installs with the first kernel pack instead.
    installed.is_some() && !pinned_present
}

pub fn spawn(home: &Path) {
    // goethe update engine --yes (the engine layer and the kernel packs by this build's pins) in its own thread, output to goethed.log; never on macOS, where no engine layer exists.
    if cfg!(target_os = "macos") {
        return;
    }
    let installed = crate::pyenv::engine_installed(home);
    if !behind(installed.as_deref(), crate::pyenv::has(home, crate::pyenv::Layer::Engine)) {
        return;
    }
    let home = home.to_path_buf();
    let want = crate::pyenv::ENGINE_VERSION;
    let have = installed.unwrap_or_default();
    std::thread::spawn(move || {
        let log = |line: &str| crate::supervisor::append_goethed_log(&home, &format!("{line}\n"));
        log(&format!("engine update: goethe-engine {have} is installed and this goethe needs {want}; running goethe update engine --yes"));
        let out = std::fs::OpenOptions::new().create(true).append(true).open(home.join("logs/goethed.log"));
        let mut cmd = Command::new(crate::client::remote_cli::goethe_bin(&home));
        cmd.args(["update", "engine", "--yes"]).env("GOETHE_HOME", &home).stdin(Stdio::null());
        if let Ok(f) = out {
            if let Ok(g) = f.try_clone() {
                cmd.stdout(Stdio::from(f)).stderr(Stdio::from(g));
            }
        }
        match cmd.status() {
            Ok(s) if s.success() && crate::pyenv::has(&home, crate::pyenv::Layer::Engine) => log(&format!("engine update: goethe-engine {want} installed; loaded models keep their engine until reloaded")),
            Ok(s) => log(&format!("engine update: did not finish ({s}); run goethe update engine")),
            Err(e) => log(&format!("engine update: could not run goethe update engine: {e}")),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_installed_engine_off_the_pin_is_brought_to_it() {
        assert!(behind(Some("0.3.14"), false), "an older engine left by an older updater");
        assert!(!behind(Some("0.3.28"), true), "already at the pin");
        assert!(!behind(None, false), "no engine yet: the first kernel pack installs it");
    }

    #[test]
    fn a_home_without_a_python_environment_starts_nothing() {
        let h = tempfile::tempdir().unwrap();
        spawn(h.path());
        assert!(!h.path().join("logs/goethed.log").exists());
    }
}
