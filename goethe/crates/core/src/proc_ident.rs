// Engine process identity (boot id, start ticks, instance env tag) and the one gate every signal passes.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const INSTANCE_ENV: &str = "GOETHE_INSTANCE_ID";
// The engine's drain on SIGTERM is at most 30 s (goethe-engine serve.py DRAIN_S); KILL must come after it.
const TERM_GRACE: Duration = Duration::from_secs(35);
const KILL_WAIT: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(20);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    pub instance_id: String,
    pub pid: i32,
    pub boot_id: String,
    pub start_ticks: u64,
}

impl Identity {
    pub fn from_row(
        instance_id: &str,
        pid: i64,
        boot_id: Option<String>,
        start_ticks: Option<i64>,
    ) -> Option<Identity> {
        // Identity stored with an instance row; None for tombstones and rows without identity columns.
        let pid = i32::try_from(pid).ok().filter(|p| *p > 1)?;
        Some(Identity {
            instance_id: instance_id.to_string(),
            pid,
            boot_id: boot_id.filter(|b| !b.is_empty())?,
            start_ticks: u64::try_from(start_ticks?).ok()?,
        })
    }
}

pub fn boot_id() -> &'static str {
    static BOOT: OnceLock<String> = OnceLock::new();
    BOOT.get_or_init(crate::sys::boot_id)
}

pub fn start_ticks(pid: i32) -> Option<u64> {
    crate::sys::stat(pid).map(|s| s.start_ticks)
}

pub fn ppid(pid: i32) -> Option<i32> {
    crate::sys::stat(pid).map(|s| s.ppid)
}

pub fn capture(instance_id: &str, pid: i32) -> Option<Identity> {
    // Record the identity of a just-spawned leader; None when the process table cannot vouch for it.
    let start_ticks = start_ticks(pid)?;
    if boot_id().is_empty() {
        return None;
    }
    Some(Identity {
        instance_id: instance_id.to_string(),
        pid,
        boot_id: boot_id().to_string(),
        start_ticks,
    })
}

pub fn leader_matches(id: &Identity) -> bool {
    // The pid still belongs to the process we spawned: same boot and same start time.
    id.pid > 1
        && !id.boot_id.is_empty()
        && id.boot_id == boot_id()
        && start_ticks(id.pid) == Some(id.start_ticks)
}

pub fn instance_tag(pid: i32) -> Option<String> {
    // Value of GOETHE_INSTANCE_ID in the process environment, when the process carries one and runs as this user: under root another user's process could carry a copied tag.
    let ours = crate::sys::uid(pid) == Some(unsafe { libc::geteuid() });
    ours.then(|| crate::sys::environ_var(pid, INSTANCE_ENV)).flatten()
}

fn safe_target(pid: i32) -> bool {
    pid > 1 && pid != std::process::id() as i32 && pid != unsafe { libc::getpgrp() }
}

enum Pin {
    #[cfg(target_os = "linux")]
    Fd(OwnedFd),
    Unsupported,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Refused,
}

#[cfg(not(target_os = "linux"))]
fn pin(_pid: i32) -> Pin {
    // No pidfd here: the leader identity check (boot session and start time) guards every signal instead.
    Pin::Unsupported
}

#[cfg(target_os = "linux")]
fn pin(pid: i32) -> Pin {
    // Pin the process with a pidfd so a recycled pid is never hit; plain pids only where pidfd_open does not exist.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd >= 0 {
        return Pin::Fd(unsafe { OwnedFd::from_raw_fd(fd as i32) });
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ENOSYS) | Some(libc::EPERM) => Pin::Unsupported,
        _ => Pin::Refused,
    }
}

pub fn signal(id: &Identity, pid: i32, sig: i32) -> bool {
    // The only path that signals engines: pid must be the verified leader or carry this instance tag.
    if !safe_target(pid) {
        return false;
    }
    let pinned = pin(pid);
    if matches!(pinned, Pin::Refused) {
        return false;
    }
    let ours = (pid == id.pid && leader_matches(id))
        || instance_tag(pid).as_deref() == Some(id.instance_id.as_str());
    if !ours {
        return false;
    }
    match pinned {
        #[cfg(target_os = "linux")]
        Pin::Fd(fd) => {
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    fd.as_raw_fd(),
                    sig,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
            rc == 0
        }
        _ => unsafe { libc::kill(pid, sig) == 0 },
    }
}

fn running(pid: i32, ticks: u64) -> bool {
    crate::sys::stat(pid).is_some_and(|s| s.start_ticks == ticks && s.state != 'Z' && s.state != 'X')
}

fn reap_leader(id: &Identity) {
    // Collect our own zombie leader through its pidfd, so a recycled pid is never waited on.
    if !crate::sys::stat(id.pid).is_some_and(|s| s.state == 'Z') {
        return;
    }
    let pinned = pin(id.pid);
    if matches!(pinned, Pin::Refused) || !leader_matches(id) {
        return;
    }
    let mut status = 0;
    let how = match pinned {
        #[cfg(target_os = "linux")]
        Pin::Fd(fd) => unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let reaped = libc::waitid(libc::P_PIDFD, fd.as_raw_fd() as libc::id_t, &mut info, libc::WEXITED | libc::WNOHANG) == 0 && info.si_pid() == id.pid;
            match info.si_code {
                libc::CLD_EXITED if reaped => Some(format!("exit status {}", info.si_status())),
                libc::CLD_KILLED | libc::CLD_DUMPED if reaped => Some(format!("signal {}", info.si_status())),
                _ => None,
            }
        },
        _ => unsafe {
            match libc::waitpid(id.pid, &mut status, libc::WNOHANG) {
                p if p == id.pid && libc::WIFEXITED(status) => Some(format!("exit status {}", libc::WEXITSTATUS(status))),
                p if p == id.pid && libc::WIFSIGNALED(status) => Some(format!("signal {}", libc::WTERMSIG(status))),
                _ => None,
            }
        },
    };
    if let Some(how) = how {
        exits().insert(id.pid, how);
    }
}

fn exits() -> std::sync::MutexGuard<'static, HashMap<i32, String>> {
    static EXITS: OnceLock<Mutex<HashMap<i32, String>>> = OnceLock::new();
    EXITS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

pub fn take_exit(pid: i32) -> Option<String> {
    // How a leader this process reaped ended (exit status or signal), once; None when it was not ours to reap.
    exits().remove(&pid)
}

pub fn leader_alive(id: &Identity) -> bool {
    reap_leader(id);
    running(id.pid, id.start_ticks) && leader_matches(id)
}

pub fn leader_unreadable(id: &Identity) -> bool {
    // The process table could not be read for this pid (EMFILE, hidepid) while the pid still exists: liveness is unknown, not dead.
    let probe = if unsafe { libc::kill(id.pid, 0) } == 0 { Ok(()) } else { Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0)) };
    unknown_when(id.pid > 1 && crate::sys::stat(id.pid).is_some(), probe)
}

fn unknown_when(stat_read: bool, signal0: Result<(), i32>) -> bool {
    // Only ESRCH from kill(pid, 0) proves the pid is gone; any other failure to read its stat leaves the answer open.
    !stat_read && signal0 != Err(libc::ESRCH)
}

fn tagged(instance_ids: &HashSet<String>) -> HashMap<String, Vec<(i32, u64)>> {
    // One pass over the process list collecting every process tagged with one of these instance ids.
    let mut out: HashMap<String, Vec<(i32, u64)>> = HashMap::new();
    for pid in crate::sys::pids() {
        let Some(tag) = instance_tag(pid).filter(|t| instance_ids.contains(t)) else {
            continue;
        };
        if let Some(ticks) = start_ticks(pid) {
            out.entry(tag).or_default().push((pid, ticks));
        }
    }
    out
}

fn members(ids: &[Identity]) -> Vec<(usize, i32, u64)> {
    // Verified leaders plus tagged processes of each instance, keyed by index into ids.
    let wanted: HashSet<String> = ids.iter().map(|i| i.instance_id.clone()).collect();
    let mut found = tagged(&wanted);
    let mut out = Vec::new();
    for (n, id) in ids.iter().enumerate() {
        let mut list = found.remove(&id.instance_id).unwrap_or_default();
        if leader_matches(id) && !list.iter().any(|(p, _)| *p == id.pid) {
            list.push((id.pid, id.start_ticks));
        }
        out.extend(list.into_iter().map(|(p, t)| (n, p, t)));
    }
    out
}

pub fn instance_pids(id: &Identity) -> Vec<i32> {
    members(std::slice::from_ref(id)).into_iter().map(|(_, p, _)| p).collect()
}

fn wait_gone(ids: &[Identity], procs: &[(usize, i32, u64)], until: Instant) -> bool {
    // Gone means no member runs and every leader was reaped: a multi-threaded leader shows Z before it is reapable.
    loop {
        for id in ids {
            reap_leader(id);
        }
        let pending = procs.iter().any(|&(_, p, t)| running(p, t)) || ids.iter().any(leader_present);
        if !pending {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(POLL);
    }
}

fn leader_present(id: &Identity) -> bool {
    crate::sys::stat(id.pid).is_some_and(|s| s.start_ticks == id.start_ticks)
}

fn deferred() -> &'static Mutex<Vec<Identity>> {
    static DEFERRED: OnceLock<Mutex<Vec<Identity>>> = OnceLock::new();
    DEFERRED.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn reap_deferred() {
    // Watchdog backstop: keep reaping leaders whose threads were still exiting when terminate returned.
    if let Ok(mut list) = deferred().lock() {
        list.retain(|id| {
            reap_leader(id);
            leader_present(id)
        });
    }
}

pub struct Stopped {
    pub pids: Vec<i32>,
    pub survivors: HashSet<String>,
}

pub fn terminate(ids: &[Identity]) -> Stopped {
    terminate_within(ids, TERM_GRACE)
}

fn terminate_within(ids: &[Identity], grace: Duration) -> Stopped {
    // TERM verified leaders, wait the grace, then KILL verified leftovers; reports our pids and who survived.
    let first = members(ids);
    for (n, id) in ids.iter().enumerate() {
        if leader_alive(id) {
            signal(id, id.pid, libc::SIGTERM);
        } else {
            for &(_, p, _) in first.iter().filter(|m| m.0 == n) {
                signal(id, p, libc::SIGKILL);
            }
        }
    }
    wait_gone(ids, &first, Instant::now() + grace);
    let left: Vec<(usize, i32, u64)> = members(ids)
        .into_iter()
        .filter(|&(_, p, t)| running(p, t))
        .collect();
    for &(n, p, _) in &left {
        signal(&ids[n], p, libc::SIGKILL);
    }
    wait_gone(ids, &left, Instant::now() + KILL_WAIT);
    if let Ok(mut list) = deferred().lock() {
        list.extend(ids.iter().filter(|id| leader_present(id)).cloned());
    }
    let mut seen: HashSet<i32> = first.iter().map(|m| m.1).collect();
    seen.extend(left.iter().map(|m| m.1));
    Stopped {
        pids: seen.into_iter().collect(),
        survivors: left
            .iter()
            .filter(|&&(_, p, t)| running(p, t))
            .map(|&(n, _, _)| ids[n].instance_id.clone())
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unreadable_stat_is_unknown_unless_the_pid_is_gone() {
        assert!(unknown_when(false, Ok(())), "the pid exists but /proc could not be read");
        assert!(unknown_when(false, Err(libc::EPERM)));
        assert!(!unknown_when(false, Err(libc::ESRCH)), "ESRCH: really gone");
        assert!(!unknown_when(true, Ok(())), "a readable stat decides by itself");
        let gone = Identity { instance_id: "x".into(), pid: i32::MAX - 7, boot_id: boot_id().to_string(), start_ticks: 1 };
        assert!(!leader_unreadable(&gone));
    }
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    fn setsid_sleep(tag: Option<&str>) -> Child {
        let mut cmd = Command::new("sleep");
        cmd.arg("30").env_remove(INSTANCE_ENV);
        if let Some(t) = tag {
            cmd.env(INSTANCE_ENV, t);
        }
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        cmd.spawn().expect("spawn sleep")
    }

    fn exited(child: &mut Child) -> bool {
        for _ in 0..100 {
            if child.try_wait().expect("try_wait").is_some() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    #[test]
    fn gate_refuses_wrong_start_ticks_and_boot_id_then_accepts_exact_identity() {
        let mut child = setsid_sleep(None);
        let pid = child.id() as i32;
        let good = capture("inst-test-gate", pid).expect("identity");
        let wrong_ticks = Identity {
            start_ticks: good.start_ticks + 1,
            ..good.clone()
        };
        let wrong_boot = Identity {
            boot_id: "00000000-0000-0000-0000-000000000000".to_string(),
            ..good.clone()
        };
        assert!(!leader_matches(&wrong_ticks));
        assert!(!signal(&wrong_ticks, pid, libc::SIGKILL));
        assert!(!leader_matches(&wrong_boot));
        assert!(!signal(&wrong_boot, pid, libc::SIGKILL));
        assert!(child.try_wait().expect("try_wait").is_none(), "mismatched identity must not signal");
        assert!(leader_matches(&good));
        assert!(signal(&good, pid, libc::SIGKILL));
        assert!(exited(&mut child));
    }

    #[test]
    fn gate_accepts_tagged_member_and_refuses_untagged_stranger() {
        let mut member = setsid_sleep(Some("inst-test-tag"));
        let mut stranger = setsid_sleep(None);
        let leader = Identity {
            instance_id: "inst-test-tag".to_string(),
            pid: i32::MAX,
            boot_id: boot_id().to_string(),
            start_ticks: 0,
        };
        let spid = stranger.id() as i32;
        assert!(!signal(&leader, spid, libc::SIGKILL));
        assert!(stranger.try_wait().expect("try_wait").is_none());
        assert!(signal(&leader, member.id() as i32, libc::SIGKILL));
        assert!(exited(&mut member));
        stranger.kill().expect("kill own stranger");
        stranger.wait().expect("wait stranger");
    }

    fn setsid_sleep_ignoring_term() -> Child {
        let mut cmd = Command::new("sleep");
        cmd.arg("30").env_remove(INSTANCE_ENV);
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                libc::signal(libc::SIGTERM, libc::SIG_IGN);
                Ok(())
            });
        }
        cmd.spawn().expect("spawn sleep")
    }

    #[test]
    fn terminate_reaps_killed_leaders() {
        let children: Vec<Child> = (0..16).map(|_| setsid_sleep_ignoring_term()).collect();
        let ids: Vec<Identity> = children
            .iter()
            .enumerate()
            .map(|(n, c)| capture(&format!("inst-test-reap-{n}"), c.id() as i32).expect("identity"))
            .collect();
        let stopped = terminate_within(&ids, Duration::from_millis(300));
        assert!(stopped.survivors.is_empty());
        for id in &ids {
            let left = crate::sys::stat(id.pid).is_some_and(|s| s.start_ticks == id.start_ticks);
            assert!(!left, "leader {} was left behind (alive or zombie)", id.pid);
        }
    }

    #[test]
    fn the_term_grace_outlasts_the_engine_drain() {
        assert!(TERM_GRACE > Duration::from_secs(30), "goethe-engine drains for up to 30 s after SIGTERM");
    }

    #[test]
    fn unsafe_targets_are_refused() {
        let own = std::process::id() as i32;
        let pgrp = unsafe { libc::getpgrp() };
        for pid in [-1, 0, 1, own, pgrp] {
            assert!(!safe_target(pid), "pid {pid} must be refused");
            let id = Identity {
                instance_id: "x".to_string(),
                pid,
                boot_id: boot_id().to_string(),
                start_ticks: start_ticks(pid.max(1)).unwrap_or(0),
            };
            assert!(!signal(&id, pid, 0));
        }
    }

    #[test]
    fn terminate_kills_only_the_instance() {
        let mut leader = setsid_sleep(Some("inst-test-term"));
        let mut stranger = setsid_sleep(None);
        let id = capture("inst-test-term", leader.id() as i32).expect("identity");
        let stopped = terminate(std::slice::from_ref(&id));
        assert!(stopped.pids.contains(&id.pid) && stopped.survivors.is_empty());
        assert!(!running(id.pid, id.start_ticks), "leader must be gone and reaped");
        let _ = leader.wait();
        assert!(stranger.try_wait().expect("try_wait").is_none());
        stranger.kill().expect("kill own stranger");
        stranger.wait().expect("wait stranger");
    }
}
