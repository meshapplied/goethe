// Model alias storage in SQLite.

use crate::db;
use crate::paths::goethe_home;
use rusqlite::Connection;

fn name_check(alias: &str) -> Result<(), String> {
    // An alias clients can type in a request: 1 to 64 characters, no spaces or control characters; matched exactly, case included.
    if alias.is_empty() || alias.chars().count() > 64 || alias.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!("{alias:?} is not an alias: use 1 to 64 letters, digits or punctuation, no spaces"));
    }
    Ok(())
}

pub fn is_pattern(alias: &str) -> bool {
    // A glob alias carries a literal prefix and at least one `*`; patterns are matched, not looked up exactly.
    alias.contains('*')
}

pub(crate) fn literal_prefix(pattern: &str) -> &str {
    // The text before the first `*`, used to rank patterns by specificity.
    pattern.split('*').next().unwrap_or("")
}

pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    // Classic two-pointer wildcard match: `*` stands for any run of characters, including none.
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti, mut star, mut resume) = (0usize, 0usize, None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            resume = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            resume += 1;
            ti = resume;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn pattern_shape_ok(pattern: &str) -> Result<(), String> {
    // A pattern needs at least one literal character so it cannot swallow every name.
    if literal_prefix(pattern).is_empty() {
        return Err(format!("{pattern:?} has no literal prefix before the first *; add one, such as claude-*"));
    }
    Ok(())
}

fn check_pattern_ambiguity(con: &Connection, alias: &str) -> Result<(), String> {
    // Two patterns with the same literal prefix can both claim the same name with no clear winner.
    let prefix = literal_prefix(alias);
    let mut stmt = con.prepare("SELECT alias FROM model_aliases WHERE alias LIKE '%*%'").map_err(|e| e.to_string())?;
    let others: Vec<String> = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .filter(|a| a != alias)
        .collect();
    for other in others {
        if literal_prefix(&other) == prefix {
            return Err(format!("{alias} and {other} share the prefix {prefix:?}; a name could match both with no clear winner"));
        }
    }
    Ok(())
}

pub fn set(alias: &str, model_id: &str) -> Result<(), String> {
    // Refuse a malformed alias, an ambiguous pattern, or one that would shadow an installed model id, then store it.
    name_check(alias)?;
    let home = goethe_home();
    let con = db::open(&home).map_err(|e| e.to_string())?;
    if is_pattern(alias) {
        pattern_shape_ok(alias)?;
        check_pattern_ambiguity(&con, alias)?;
    } else {
        let shadows: i64 = con
            .query_row("SELECT COUNT(*) FROM installed_models WHERE model_id = ?1", [alias], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if shadows > 0 {
            return Err(format!("{alias} is an installed model id; pick another alias name"));
        }
        if alias.contains('/') && crate::paths::validate_model_id(alias).is_ok() {
            eprintln!(
                "warning: {alias} looks like a model id; if a model with that id is installed later, it takes the name and this alias is removed"
            );
        }
    }
    let n: i64 = con
        .query_row(
            "SELECT COUNT(*) FROM installed_models WHERE model_id = ?1",
            [model_id],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;
    if n == 0 {
        return Err(format!("model {model_id} is not installed"));
    }
    con.execute(
        "INSERT OR REPLACE INTO model_aliases (alias, model_id) VALUES (?1, ?2)",
        rusqlite::params![alias, model_id],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn remove(alias: &str) -> Result<(), String> {
    let home = goethe_home();
    let con = db::open(&home).map_err(|e| e.to_string())?;
    let n = con
        .execute("DELETE FROM model_aliases WHERE alias = ?1", [alias])
        .map_err(|e| e.to_string())?;
    if n == 0 {
        return Err(format!("alias {alias} not found"));
    }
    Ok(())
}

pub fn list() -> Result<Vec<(String, String)>, String> {
    let home = goethe_home();
    let con = db::open(&home).map_err(|e| e.to_string())?;
    let mut stmt = con
        .prepare("SELECT alias, model_id FROM model_aliases ORDER BY alias")
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(|e| e.to_string())?;
    Ok(rows.filter_map(|r| r.ok()).collect())
}

pub fn resolve(con: &Connection, name: &str) -> Option<String> {
    if let Some(id) = con
        .query_row("SELECT model_id FROM model_aliases WHERE alias = ?1", [name], |r| r.get::<_, String>(0))
        .ok()
    {
        return Some(id);
    }
    resolve_pattern(con, name)
}

fn resolve_pattern(con: &Connection, name: &str) -> Option<String> {
    // The matching pattern with the longest literal prefix; ties cannot happen because `set` rejects them.
    let mut stmt = con.prepare("SELECT alias, model_id FROM model_aliases WHERE alias LIKE '%*%'").ok()?;
    let rows: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .ok()?
        .filter_map(|r| r.ok())
        .collect();
    rows.into_iter()
        .filter(|(pattern, _)| glob_match(pattern, name))
        .max_by_key(|(pattern, _)| literal_prefix(pattern).len())
        .map(|(_, model_id)| model_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_are_one_word_without_control_characters() {
        assert!(name_check("fast").is_ok() && name_check("org/small-v2").is_ok() && name_check("Fast.1").is_ok());
        for bad in ["", "two words", "tab\there", "esc\x1b[2J", " lead", &"x".repeat(65)] {
            assert!(name_check(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn glob_match_handles_prefix_suffix_and_middle_stars() {
        assert!(glob_match("claude-haiku-*", "claude-haiku-4.5"));
        assert!(!glob_match("claude-haiku-*", "claude-opus-4.5"));
        assert!(glob_match("org/*-small", "org/fast-small"));
        assert!(!glob_match("org/*-small", "org/fast-large"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("a*b*c", "aXbYc"));
        assert!(!glob_match("a*b*c", "aXbYd"));
    }

    #[test]
    fn literal_prefix_stops_at_first_star() {
        assert_eq!(literal_prefix("claude-haiku-*"), "claude-haiku-");
        assert_eq!(literal_prefix("org/*-small"), "org/");
        assert_eq!(literal_prefix("*"), "");
    }

    #[test]
    fn pattern_shape_requires_a_literal_prefix() {
        assert!(pattern_shape_ok("claude-*").is_ok());
        assert!(pattern_shape_ok("*").is_err());
    }

    #[test]
    fn resolve_pattern_prefers_the_longest_literal_prefix() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(
            "CREATE TABLE model_aliases (alias TEXT PRIMARY KEY, model_id TEXT NOT NULL);
             INSERT INTO model_aliases (alias, model_id) VALUES ('claude-*', 'org/general');
             INSERT INTO model_aliases (alias, model_id) VALUES ('claude-haiku-*', 'org/haiku');",
        )
        .unwrap();
        assert_eq!(resolve(&con, "claude-haiku-4.5"), Some("org/haiku".to_string()));
        assert_eq!(resolve(&con, "claude-opus-4.5"), Some("org/general".to_string()));
        assert_eq!(resolve(&con, "gpt-4"), None);
    }

    #[test]
    fn exact_alias_wins_over_a_matching_pattern() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(
            "CREATE TABLE model_aliases (alias TEXT PRIMARY KEY, model_id TEXT NOT NULL);
             INSERT INTO model_aliases (alias, model_id) VALUES ('claude-*', 'org/general');
             INSERT INTO model_aliases (alias, model_id) VALUES ('claude-haiku-4.5', 'org/pinned');",
        )
        .unwrap();
        assert_eq!(resolve(&con, "claude-haiku-4.5"), Some("org/pinned".to_string()));
    }

    #[test]
    fn ambiguous_pattern_prefixes_are_rejected_at_check_time() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(
            "CREATE TABLE model_aliases (alias TEXT PRIMARY KEY, model_id TEXT NOT NULL);
             INSERT INTO model_aliases (alias, model_id) VALUES ('claude-haiku-*', 'org/haiku');",
        )
        .unwrap();
        assert!(check_pattern_ambiguity(&con, "claude-haiku-*-beta").is_err());
        assert!(check_pattern_ambiguity(&con, "claude-opus-*").is_ok());
    }
}
