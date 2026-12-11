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
    // A pattern alias ends in `*` and matches every name that starts with the text before it.
    alias.ends_with('*')
}

fn pattern_shape_ok(pattern: &str) -> Result<(), String> {
    // One trailing `*` after a literal prefix, so matching is a prefix test and the longest prefix always wins.
    let prefix = pattern.strip_suffix('*').unwrap_or("");
    if prefix.is_empty() || prefix.contains('*') {
        return Err(format!("{pattern:?} is not a pattern: use a prefix followed by one trailing *, such as claude-haiku-*"));
    }
    Ok(())
}

pub fn best_pattern<'a>(patterns: impl IntoIterator<Item = (&'a str, &'a str)>, name: &str) -> Option<&'a str> {
    // The target of the matching pattern with the longest prefix; two patterns never share a prefix, since the alias is the key.
    patterns
        .into_iter()
        .filter(|(p, _)| is_pattern(p) && name.starts_with(&p[..p.len() - 1]))
        .max_by_key(|(p, _)| p.len())
        .map(|(_, target)| target)
}

pub fn set(alias: &str, model_id: &str) -> Result<(), String> {
    // Refuse a malformed alias or pattern, or one that would shadow an installed or attached model id, then store it.
    name_check(alias)?;
    set_in(&db::open(&goethe_home()).map_err(|e| e.to_string())?, alias, model_id)
}

fn set_in(con: &Connection, alias: &str, model_id: &str) -> Result<(), String> {
    if alias.contains('*') {
        pattern_shape_ok(alias)?;
    } else {
        let shadows: i64 = con
            .query_row("SELECT COUNT(*) FROM installed_models WHERE model_id = ?1", [alias], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if shadows > 0 || crate::attach::is_attached(con, alias) {
            return Err(format!("{alias} is a model id; pick another alias name"));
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
    if n == 0 && !crate::attach::is_attached(con, model_id) {
        return Err(format!("model {model_id} is not installed or attached"));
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
    if let Ok(id) = con.query_row("SELECT model_id FROM model_aliases WHERE alias = ?1", [name], |r| r.get::<_, String>(0)) {
        return Some(id);
    }
    resolve_pattern(con, name)
}

fn resolve_pattern(con: &Connection, name: &str) -> Option<String> {
    let mut stmt = con.prepare("SELECT alias, model_id FROM model_aliases WHERE alias LIKE '%*'").ok()?;
    let rows: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .ok()?
        .filter_map(|r| r.ok())
        .collect();
    best_pattern(rows.iter().map(|(p, m)| (p.as_str(), m.as_str())), name).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_attached_model_takes_an_alias_and_its_id_is_no_alias_name() {
        let dir = tempfile::tempdir().unwrap();
        let con = db::open(dir.path()).unwrap();
        con.execute("INSERT INTO attached (model_id, name, url, upstream, routes) VALUES ('ol/q', 'ol', 'http://127.0.0.1:1', 'q', '/chat/completions')", []).unwrap();
        for (name, target, ok) in [("fast", "ol/q", true), ("ol/q", "ol/q", false), ("slow", "ol/missing", false)] {
            assert_eq!(set_in(&con, name, target).is_ok(), ok, "{name} -> {target}");
        }
        assert_eq!(resolve(&con, "fast").as_deref(), Some("ol/q"));
    }

    #[test]
    fn aliases_are_one_word_without_control_characters() {
        assert!(name_check("fast").is_ok() && name_check("org/small-v2").is_ok() && name_check("Fast.1").is_ok());
        for bad in ["", "two words", "tab\there", "esc\x1b[2J", " lead", &"x".repeat(65)] {
            assert!(name_check(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_pattern_is_a_prefix_and_one_trailing_star() {
        assert!(pattern_shape_ok("claude-haiku-*").is_ok());
        assert!(pattern_shape_ok("*").is_err());
        assert!(pattern_shape_ok("claude-*-beta*").is_err());
        assert!(pattern_shape_ok("a*é").is_err());
        assert!(!is_pattern("claude-*-beta"));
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
}
