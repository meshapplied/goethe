// Remote actions that run as the goethe command a person would type: the goethe binary beside goethed, in its own process group, its output read line by line; a running install stops like ^C.

use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const TAIL_LINES: usize = 12;
const CANCEL_WAIT: Duration = Duration::from_secs(30);

static INSTALLS: Mutex<Vec<(PathBuf, i32)>> = Mutex::new(Vec::new());

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Out {
    pub ok: bool,
    pub stdout: String,
    pub tail: String,
}

pub type Runner = fn(&Path, &[String], &mut dyn FnMut(&str)) -> Result<Out, String>;

pub fn goethe_bin(home: &Path) -> PathBuf {
    // The goethe beside this goethed (the same build), else the one in GOETHE_HOME/bin.
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join("goethe")))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| home.join("bin/goethe"))
}

pub fn plain_word(v: &str) -> bool {
    // An argument value that cannot be read as a flag or smuggle a control character into the command line.
    !v.is_empty() && !v.starts_with('-') && !v.chars().any(char::is_control)
}

pub fn run(home: &Path, args: &[String], on_line: &mut dyn FnMut(&str)) -> Result<Out, String> {
    // goethe ARGS for this home, stdin closed, in a new session; every stderr line goes to `on_line` as it arrives, stdout is kept whole, and the last lines of both make the failure text.
    let mut cmd = Command::new(goethe_bin(home));
    cmd.args(args)
        .env("GOETHE_HOME", home)
        .env(crate::progress::PCT_ENV, "1")
        .env("GOETHE_NO_AUTOSTART", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd.spawn().map_err(|e| format!("cannot run goethe {}: {e}", args.first().map_or("", String::as_str)))?;
    let pid = child.id() as i32;
    let install = args.first().is_some_and(|a| a == "install");
    if install {
        INSTALLS.lock().unwrap_or_else(|e| e.into_inner()).push((home.to_path_buf(), pid));
    }
    let mut stdout = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(o) = stdout.as_mut() {
            let _ = o.take(crate::client::remote_cli::STDOUT_CAP).read_to_string(&mut s);
        }
        s
    });
    let mut tail: Vec<String> = Vec::new();
    if let Some(err) = child.stderr.take() {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            on_line(&line);
            if crate::progress::parse_pct(&line).is_none() && !line.trim().is_empty() {
                tail.push(line);
                let over = tail.len().saturating_sub(TAIL_LINES);
                tail.drain(..over);
            }
        }
    }
    let status = child.wait();
    if install {
        INSTALLS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(h, p)| !(h == home && *p == pid));
    }
    let stdout = reader.join().unwrap_or_default();
    let status = status.map_err(|e| e.to_string())?;
    if tail.is_empty() {
        tail = stdout.lines().rev().take(TAIL_LINES).map(str::to_string).collect::<Vec<_>>().into_iter().rev().collect();
    }
    Ok(Out { ok: status.success(), stdout, tail: crate::client::link::clean_text(&tail.join("; "), 1000) })
}

pub const STDOUT_CAP: u64 = 8 * 1024 * 1024;

pub fn installing(home: &Path) -> Option<i32> {
    INSTALLS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(h, _)| h == home).map(|(_, p)| *p)
}

pub fn cancel_install(home: &Path) -> bool {
    // ^C for the remote install of this home: SIGINT to its process group (goethe stops its downloader, the partial download stays), then wait for it to go; false when none runs.
    let Some(pid) = installing(home) else { return false };
    unsafe { libc::kill(-pid, libc::SIGINT) };
    let end = Instant::now() + CANCEL_WAIT;
    while installing(home) == Some(pid) && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(100));
    }
    if installing(home) == Some(pid) {
        unsafe { libc::kill(-pid, libc::SIGKILL) };
    }
    true
}

#[cfg(test)]
pub(crate) fn track_for_test(home: &Path, pid: i32) {
    INSTALLS.lock().unwrap_or_else(|e| e.into_inner()).push((home.to_path_buf(), pid));
}

#[cfg(test)]
pub(crate) fn untrack_for_test(home: &Path) {
    INSTALLS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(h, _)| h != home);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_that_reads_as_a_flag_or_holds_a_control_character_is_refused() {
        assert!(plain_word("Qwen/Qwen3-8B") && plain_word("203.0.113.7/32") && plain_word("q4_k_m"));
        for bad in ["", "--load", "-x", "a\nb", "a\u{1b}[2J"] {
            assert!(!plain_word(bad), "{bad:?}");
        }
    }

    #[test]
    fn cancel_signals_the_tracked_install_group_and_reports_when_none_runs() {
        let h = tempfile::tempdir().unwrap();
        assert!(!cancel_install(h.path()), "nothing runs");
        let mut child = Command::new("sleep").arg("30").process_group(0).spawn().unwrap();
        track_for_test(h.path(), child.id() as i32);
        let waiter = std::thread::spawn(move || child.wait().unwrap());
        let home = h.path().to_path_buf();
        let untrack = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            untrack_for_test(&home);
        });
        assert!(cancel_install(h.path()));
        let status = waiter.join().unwrap();
        untrack.join().unwrap();
        assert_eq!(std::os::unix::process::ExitStatusExt::signal(&status), Some(libc::SIGINT), "stopped like ^C");
    }
}
