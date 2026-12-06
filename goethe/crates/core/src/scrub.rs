// Error text as linked nodes send it (SPEC 6 section 15): readable by Goethe, so the machine's names, addresses, paths, URLs, emails and secrets are taken out on the node first.

use std::net::{IpAddr, SocketAddr};
use std::sync::OnceLock;

pub const MAX_CHARS: usize = 500;
const SECRET_PREFIXES: [&str; 8] = ["goethe_sk_", "goethe_ck_", "mesh_", "msh_", "hf_", "sk-", "ghp_", "gik_"];

pub struct Who {
    pub host: String,
    pub user: String,
    pub home: String,
}

impl Who {
    pub fn current() -> &'static Who {
        // This machine's hostname, user name (the environment, else the password database) and home directory, read once.
        static WHO: OnceLock<Who> = OnceLock::new();
        WHO.get_or_init(|| {
            let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
            Who {
                host: crate::client::link::hostname(),
                user: env("USER").or_else(|| env("LOGNAME")).unwrap_or_else(|| Some(crate::foreign::user_name(unsafe { libc::geteuid() })).filter(|u| !u.bytes().all(|b| b.is_ascii_digit())).unwrap_or_default()),
                home: env("HOME").unwrap_or_default(),
            }
        })
    }
}

pub fn scrub(text: &str) -> String {
    scrub_as(text, Who::current())
}

pub fn scrub_as(text: &str, who: &Who) -> String {
    // Lines joined with " | "; home to ~, then hostname and user name as whole words; then each word on its own; at most MAX_CHARS characters.
    let mut s = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" | ");
    if who.home.len() > 1 {
        s = s.replace(who.home.trim_end_matches('/'), "~");
    }
    for (name, with) in [(&who.host, "<host>"), (&who.user, "<user>")] {
        if name.len() >= 2 {
            s = replace_word(&s, name, with);
        }
    }
    let mut out: Vec<String> = Vec::new();
    for w in s.split_whitespace() {
        let after_bearer = out.last().is_some_and(|p| p.eq_ignore_ascii_case("bearer") || p.eq_ignore_ascii_case("bearer:"));
        out.push(if after_bearer { "<secret>".into() } else { redact(w) });
    }
    out.join(" ").chars().filter(|c| !c.is_control()).take(MAX_CHARS).collect()
}

fn replace_word(text: &str, name: &str, with: &str) -> String {
    // Case-insensitive, only where the name is not part of a longer word (letters, digits, - and _ continue a word).
    let word = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    let (lower, want) = (text.to_ascii_lowercase(), name.to_ascii_lowercase());
    let mut out = String::new();
    let mut i = 0;
    while let Some(at) = lower[i..].find(&want).map(|p| p + i) {
        let end = at + want.len();
        let free = !text[..at].chars().next_back().is_some_and(word) && !text[end..].chars().next().is_some_and(word);
        out.push_str(&text[i..at]);
        out.push_str(if free { with } else { &text[at..end] });
        i = end;
    }
    out.push_str(&text[i..]);
    out
}

fn redact(word: &str) -> String {
    let core = word.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | ',' | ';' | '<' | '>' | '`') || c == ':' || c == '.');
    let tail = core.rsplit('=').next().unwrap_or(core);
    if SECRET_PREFIXES.iter().any(|p| core.starts_with(p) || tail.starts_with(p)) || token_shaped(tail) {
        "<secret>".into()
    } else if let Some((scheme, _)) = word.split_once("://") {
        let scheme: String = scheme.chars().rev().take_while(|c| c.is_ascii_alphanumeric() || *c == '+').collect::<Vec<_>>().into_iter().rev().collect();
        format!("{scheme}://<host>")
    } else if word.contains('@') {
        "<email>".into()
    } else if is_mac(tail) {
        "<mac>".into()
    } else if is_ip(word) || is_ip(core) || is_ip(tail) {
        "<ip>".into()
    } else if tail.starts_with('/') || tail.starts_with("~/") || tail.starts_with("./") || tail.starts_with("../") || tail.matches('/').count() > 1 {
        path(tail)
    } else {
        word.into()
    }
}

fn path(p: &str) -> String {
    // <path>, or ~/<path> under the home directory, keeping the last component only when it is one of goethe's files.
    let last = p.rsplit('/').next().unwrap_or("");
    let name = last.split(':').next().unwrap_or("");
    let base = if p.starts_with("~/") { "~/<path>" } else { "<path>" };
    if name.ends_with(".rs") || name.starts_with("goethe") { format!("{base}/{last}") } else { base.into() }
}

fn is_mac(w: &str) -> bool {
    let parts: Vec<&str> = w.split([':', '-']).collect();
    parts.len() == 6 && parts.iter().all(|p| p.len() == 2 && p.chars().all(|c| c.is_ascii_hexdigit()))
}

fn is_ip(w: &str) -> bool {
    // An address, with a port, in brackets, or with a prefix length.
    let w = w.split('/').next().unwrap_or(w);
    w.parse::<IpAddr>().is_ok() || w.parse::<SocketAddr>().is_ok() || w.trim_matches(['[', ']']).parse::<IpAddr>().is_ok()
}

fn token_shaped(w: &str) -> bool {
    // Hex of 20 or more characters, or base64 of 20 or more with a digit and an unbroken run of 16 (a model id such as Qwen3-Coder-30B-A3B-Instruct has only short runs).
    if w.len() < 20 {
        return false;
    }
    if w.chars().all(|c| c.is_ascii_hexdigit()) {
        return true;
    }
    let b64 = w.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '_' | '-'));
    let run = w.split(['+', '/', '=', '_', '-']).map(str::len).max().unwrap_or(0);
    b64 && w.chars().any(|c| c.is_ascii_digit()) && run >= 16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn who() -> Who {
        Who { host: "hostbox".into(), user: "user".into(), home: "/home/user".into() }
    }

    #[test]
    fn every_listed_kind_of_personal_data_is_taken_out() {
        let s = |t: &str| scrub_as(t, &who());
        assert_eq!(s("on 10.1.2.3 and fe80::1 and 10.0.0.1:8443 and [::1]:80 and 10.0.0.0/8"), "on <ip> and <ip> and <ip> and <ip> and <ip>");
        assert_eq!(s("nic aa:bb:cc:dd:ee:ff"), "nic <mac>");
        assert_eq!(s("hostbox.local said user cannot write /home/user/models/x"), "<host>.local said <user> cannot write ~/<path>");
        assert_eq!(s("username and hostboxes stay"), "username and hostboxes stay", "only whole words");
        assert_eq!(s("in /srv/cache/data and /build/goethe/crates/core/src/snapshot.rs:12:5 and /opt/x/goethed"), "in <path> and <path>/snapshot.rs:12:5 and <path>/goethed");
        assert_eq!(s("fetch https://huggingface.co/org/m?token=1 failed"), "fetch https://<host> failed");
        assert_eq!(s("mail a@b.co"), "mail <email>");
        assert_eq!(
            s("goethe_sk_abc goethe_ck_x hf_x sk-x token=hf_y Bearer abc.def 0123456789abcdef0123 dGhpcyBpcyBhIHNlY3JldDEyMzQ1Ng"),
            "<secret> <secret> <secret> <secret> <secret> Bearer <secret> <secret> <secret>"
        );
        assert_eq!(s("org/name Qwen3-Coder-30B-A3B-Instruct-FP8 8b0c7e3e-0000-4000-8000-00000000c001 ok"), "org/name Qwen3-Coder-30B-A3B-Instruct-FP8 8b0c7e3e-0000-4000-8000-00000000c001 ok", "ids stay");
        assert_eq!(s("first\nsecond\n\n"), "first | second");
        assert_eq!(s(&"x".repeat(900)).chars().count(), MAX_CHARS);
        assert_eq!(s("~ is home"), "~ is home");
    }
}
