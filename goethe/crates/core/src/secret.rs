// Shared "does this word look like a credential" check behind scrub (error logs) and learn (session notes).

pub const PREFIXES: &[&str] = &["goethe_sk_", "goethe_ck_", "mesh_", "msh_", "hf_", "sk-", "ghp_", "gho_", "github_pat_", "xoxb-", "xoxp-", "AKIA", "AIza", "glpat-", "gik_"];

pub fn prefixed(word: &str, min_len: usize) -> bool {
    word.len() >= min_len && PREFIXES.iter().any(|p| word.starts_with(p))
}

pub fn token_shaped(w: &str, min_len: usize, hex_counts: bool) -> bool {
    // A run of random-looking characters: hex (when the caller treats it as a secret) or base64-like with a digit and an unbroken run of 16 (a model id such as Qwen3-Coder-30B-A3B-Instruct has only short runs).
    if w.len() < min_len {
        return false;
    }
    let hex = w.chars().all(|c| c.is_ascii_hexdigit());
    if hex {
        return hex_counts;
    }
    let b64 = w.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '_' | '-'));
    let run = w.split(['+', '/', '=', '_', '-']).map(str::len).max().unwrap_or(0);
    b64 && w.chars().any(|c| c.is_ascii_digit()) && w.chars().any(|c| c.is_ascii_alphabetic()) && run >= 16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes_need_the_minimum_length() {
        assert!(prefixed("sk-abcdefghijklmnopqrstuv", 20));
        assert!(!prefixed("sk-short", 20));
    }

    #[test]
    fn hex_is_secret_only_when_the_caller_wants_it() {
        let hex40 = "4974de4e66023d4493958397169b3a2b3bb54dd";
        assert!(token_shaped(hex40, 20, true));
        assert!(!token_shaped(hex40, 20, false));
    }

    #[test]
    fn base64_shaped_needs_a_digit_letter_mix_and_a_long_run() {
        assert!(token_shaped("aB3dE6gH9jK2mN5pQ8sT1vW4yZ7bC0eF3hJ6kL9n", 20, false));
        assert!(!token_shaped("Qwen3-Coder-30B-A3B-Instruct-and-more-text", 20, false));
    }
}
