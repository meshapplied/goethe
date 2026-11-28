// Vendor credential and cookie stripping before a request reaches a local engine.

use hyper::header::{HeaderMap, HeaderName};

const DENYLIST: &[&str] = &[
    "authorization",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "x-goethe-key",
    "x-litellm-api-key",
    "cookie",
    "set-cookie",
];

pub fn strip_vendor_headers(headers: &HeaderMap) -> HeaderMap {
    // Engines never see a client's vendor credentials or session cookies, only what goethe adds itself.
    let mut out = HeaderMap::with_capacity(headers.len());
    for (name, value) in headers.iter() {
        if is_vendor_auth(name) {
            continue;
        }
        out.append(name.clone(), value.clone());
    }
    out
}

fn is_vendor_auth(name: &HeaderName) -> bool {
    let lower = name.as_str();
    DENYLIST.contains(&lower) || lower.starts_with("anthropic-")
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::header::{HeaderValue, CONTENT_TYPE};

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn strips_every_vendor_credential_and_cookie_header() {
        let input = headers(&[
            ("authorization", "Bearer secret"),
            ("x-api-key", "sk-ant-secret"),
            ("api-key", "azure-secret"),
            ("x-goog-api-key", "goog-secret"),
            ("x-goethe-key", "goethe-secret"),
            ("x-litellm-api-key", "lite-secret"),
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "tools-2024-04-04"),
            ("cookie", "session=abc"),
            ("set-cookie", "session=abc"),
        ]);
        let out = strip_vendor_headers(&input);
        assert!(out.is_empty(), "{out:?}");
    }

    #[test]
    fn keeps_ordinary_headers() {
        let input = headers(&[("content-type", "application/json"), ("x-request-id", "r-1")]);
        let out = strip_vendor_headers(&input);
        assert_eq!(out.get(CONTENT_TYPE).unwrap(), "application/json");
        assert_eq!(out.get("x-request-id").unwrap(), "r-1");
    }

    #[test]
    fn is_case_insensitive() {
        let input = headers(&[("Authorization", "Bearer x"), ("X-Goog-Api-Key", "y")]);
        assert!(strip_vendor_headers(&input).is_empty());
    }
}
