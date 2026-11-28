// Which header carries the goethe key: X-Goethe-Key always, other auth headers only when they hold a goethe secret.

use hyper::header::{HeaderMap, AUTHORIZATION};

const GOETHE_PREFIX: &str = "goethe_sk_";

pub fn extract(headers: &HeaderMap) -> Option<&str> {
    // X-Goethe-Key wins outright; a vendor credential in another header never substitutes for it.
    let get = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    if let Some(v) = get("x-goethe-key").map(str::trim).filter(|t| !t.is_empty()) {
        return Some(v);
    }
    let candidate = get(AUTHORIZATION.as_str())
        .and_then(parse_bearer)
        .or_else(|| get("x-litellm-api-key").map(|v| parse_bearer(v).unwrap_or(v.trim())))
        .or_else(|| get("x-api-key").or_else(|| get("api-key")).map(str::trim))
        .filter(|t| !t.is_empty() && !t.contains(|c: char| c.is_ascii_whitespace()));
    candidate.filter(|t| t.starts_with(GOETHE_PREFIX))
}

fn parse_bearer(raw: &str) -> Option<&str> {
    // "Bearer <token>": case-insensitive scheme, any surrounding or separating whitespace, one token.
    let (scheme, rest) = raw.trim().split_once(|c: char| c.is_ascii_whitespace())?;
    let token = rest.trim();
    (scheme.eq_ignore_ascii_case("bearer") && !token.is_empty() && !token.contains(|c: char| c.is_ascii_whitespace()))
        .then_some(token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::header::HeaderValue;

    fn with(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(hyper::header::HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn x_goethe_key_wins_over_any_other_header() {
        let h = with(&[("x-goethe-key", "goethe_sk_a"), ("authorization", "Bearer sk-vendor-b")]);
        assert_eq!(extract(&h), Some("goethe_sk_a"));
    }

    #[test]
    fn a_vendor_bearer_is_never_mistaken_for_a_goethe_key() {
        let h = with(&[("authorization", "Bearer sk-vendor-b")]);
        assert_eq!(extract(&h), None);
    }

    #[test]
    fn a_goethe_key_in_bearer_falls_back_when_no_x_goethe_key_header() {
        let h = with(&[("authorization", "Bearer goethe_sk_c")]);
        assert_eq!(extract(&h), Some("goethe_sk_c"));
    }

    #[test]
    fn fallback_headers_also_require_the_goethe_prefix() {
        assert_eq!(extract(&with(&[("x-litellm-api-key", "vendor-key")])), None);
        assert_eq!(extract(&with(&[("x-api-key", "vendor-key")])), None);
        assert_eq!(extract(&with(&[("api-key", "vendor-key")])), None);
        assert_eq!(extract(&with(&[("x-litellm-api-key", "goethe_sk_d")])), Some("goethe_sk_d"));
        assert_eq!(extract(&with(&[("x-api-key", "goethe_sk_e")])), Some("goethe_sk_e"));
        assert_eq!(extract(&with(&[("api-key", "goethe_sk_f")])), Some("goethe_sk_f"));
    }

    #[test]
    fn a_vendor_credential_alongside_x_goethe_key_is_ignored() {
        let h = with(&[("x-goethe-key", "goethe_sk_a"), ("x-api-key", "sk-vendor-anthropic")]);
        assert_eq!(extract(&h), Some("goethe_sk_a"));
    }
}
