// Release order: semver comparison and the downgrade rule for goethe setup, goethe update and its components; no I/O.

use std::cmp::Ordering;

fn parse(v: &str) -> Option<([u64; 3], Vec<&str>)> {
    // major.minor.patch, an optional -pre-release and +build (ignored), a leading v allowed; anything else is None.
    let v = v.trim();
    let v = v.strip_prefix('v').unwrap_or(v);
    let (v, build) = v.split_once('+').map_or((v, None), |(a, b)| (a, Some(b)));
    let ident = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
    if build.is_some_and(|b| !b.split('.').all(ident)) {
        return None;
    }
    let (core, pre) = v.split_once('-').map_or((v, None), |(a, b)| (a, Some(b)));
    let nums: Vec<u64> = core.split('.').map(|n| if !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) { n.parse().ok() } else { None }).collect::<Option<_>>()?;
    let pre: Vec<&str> = pre.map_or(Vec::new(), |p| p.split('.').collect());
    if nums.len() != 3 || !pre.iter().all(|p| ident(p)) {
        return None;
    }
    Some(([nums[0], nums[1], nums[2]], pre))
}

fn pre_cmp(a: &[&str], b: &[&str]) -> Ordering {
    // Semver pre-release precedence: none sorts after any; numeric identifiers by value and before words; a longer list after its prefix.
    match (a.is_empty(), b.is_empty()) {
        (true, true) => return Ordering::Equal,
        (true, false) => return Ordering::Greater,
        (false, true) => return Ordering::Less,
        _ => {}
    }
    let num = |s: &str| s.chars().all(|c| c.is_ascii_digit()).then(|| s.parse::<u64>().ok()).flatten();
    for (x, y) in a.iter().zip(b) {
        let o = match (num(x), num(y)) {
            (Some(m), Some(n)) => m.cmp(&n),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => x.cmp(y),
        };
        if o != Ordering::Equal {
            return o;
        }
    }
    a.len().cmp(&b.len())
}

pub fn compare(a: &str, b: &str) -> Option<Ordering> {
    // Semver order of a against b; None when either is not a version.
    let (ca, pa) = parse(a)?;
    let (cb, pb) = parse(b)?;
    Some(ca.cmp(&cb).then_with(|| pre_cmp(&pa, &pb)))
}

pub fn downgrade_refusal(what: &str, installed: &str, offered: &str, allowed: bool) -> Option<String> {
    // Why `offered` may not replace `installed`: it is older, or either is not a version (fail closed); None when it is the same or newer, or the user allowed it.
    match compare(offered, installed) {
        _ if allowed => None,
        Some(Ordering::Less) => Some(format!("{what} {offered} is older than the installed {installed}")),
        Some(_) => None,
        None => Some(format!("{what}: cannot order {offered:?} against the installed {installed:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_order_by_semver() {
        assert_eq!(compare("0.10.0", "0.9.9"), Some(Ordering::Greater));
        assert_eq!(compare("0.0.9", "0.1.0"), Some(Ordering::Less));
        assert_eq!(compare("v0.1.1+abc", "0.1.1"), Some(Ordering::Equal));
        assert_eq!(compare("9.9.9-test", "0.1.0"), Some(Ordering::Greater));
        assert_eq!(compare("0.2.0-rc1", "0.2.0"), Some(Ordering::Less));
        assert_eq!(compare("0.2.0-rc.2", "0.2.0-rc.10"), Some(Ordering::Less), "numeric identifiers by value");
        assert_eq!(compare("0.2.0-1", "0.2.0-alpha"), Some(Ordering::Less));
        assert_eq!(compare("0.2.0-alpha", "0.2.0-alpha.1"), Some(Ordering::Less));
        for bad in ["", "1.2", "1.2.3.4", "1.x.0", "garbage", "1.2.3-", "1.2.3-a..b", "1.2.3+", " -1.2.3", "1.2.3 4"] {
            assert_eq!(compare(bad, "1.2.3"), None, "{bad:?}");
            assert_eq!(compare("1.2.3", bad), None, "{bad:?}");
        }
    }

    #[test]
    fn install_sh_orders_versions_the_same_way() {
        let sh = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../cdn/install.sh")).unwrap();
        let body = &sh[sh.find("semver_cmp() {").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap() + 2];
        let vs = ["0.3.9", "0.3.10", "v0.3.9+b.1", "0.3.9-rc1", "0.3.9-rc.2", "0.3.9-rc.10", "0.3.9-rc.01", "0.3.9-1", "0.3.9-alpha", "0.3.9-alpha.1", "1.0.0", "1.2", "1.x.0", "1.2.3-", "next", ""];
        for a in vs {
            for b in vs {
                let out = std::process::Command::new("bash").args(["-c", &format!("{body}\nsemver_cmp \"$1\" \"$2\""), "sh", a, b]).output().unwrap();
                let want = compare(a, b).map_or("", |o| match o {
                    Ordering::Less => "-1",
                    Ordering::Equal => "0",
                    Ordering::Greater => "1",
                });
                assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), want, "{a:?} against {b:?}");
            }
        }
    }

    #[test]
    fn an_older_or_unreadable_release_is_refused_unless_allowed() {
        assert_eq!(downgrade_refusal("goethe", "0.3.9", "0.3.8", false).as_deref(), Some("goethe 0.3.8 is older than the installed 0.3.9"));
        assert_eq!(downgrade_refusal("goethe", "0.3.9", "0.3.9-rc1", false).as_deref(), Some("goethe 0.3.9-rc1 is older than the installed 0.3.9"));
        assert_eq!(downgrade_refusal("goethe", "0.3.9", "0.3.9", false), None, "the same release reinstalls");
        assert_eq!(downgrade_refusal("goethe", "0.3.9", "0.3.10", false), None);
        assert_eq!(downgrade_refusal("goethe", "0.3.9-rc1", "0.3.9", false), None);
        assert!(downgrade_refusal("goethe", "0.3.9", "next", false).is_some(), "an unreadable offer fails closed");
        assert!(downgrade_refusal("goethe", "junk", "0.3.9", false).is_some(), "an unreadable install fails closed");
        assert_eq!(downgrade_refusal("goethe", "0.3.9", "0.3.8", true), None);
        assert_eq!(downgrade_refusal("goethe", "0.3.9", "next", true), None);
    }
}
