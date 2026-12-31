// Offline check of a goethe-engine response receipt (x_goethe_receipt) against the signed pack index.
use serde_json::Value;
use std::path::Path;

const TIERS: [&str; 3] = ["reference", "invariant", "tolerance"];

fn field<'a>(r: &'a Value, k: &str) -> Option<&'a str> {
    r[k].as_str()
}

fn expected_id(r: &Value) -> Option<String> {
    // The engine's id: sha256 of Python's json.dumps of the other fields (sorted keys, ", " and ": " separators), first 24 hex.
    let mut keys: Vec<&String> = r.as_object()?.keys().filter(|k| *k != "id").collect();
    keys.sort();
    let mut parts = Vec::new();
    for k in keys {
        let v = match &r[k.as_str()] {
            Value::Null => "null".to_string(),
            Value::String(s) if s.is_ascii() => serde_json::to_string(s).ok()?,
            _ => return None,
        };
        parts.push(format!("\"{k}\": {v}"));
    }
    Some(crate::sha::digest_hex(format!("{{{}}}", parts.join(", ")).as_bytes())[..24].to_string())
}

pub fn extract(doc: &Value) -> Option<&Value> {
    // The receipt itself, or the one inside a response body or a stream's final chunk.
    if doc["id"].as_str().is_some_and(|i| i.starts_with("rcpt_")) {
        return Some(doc);
    }
    doc.get("x_goethe_receipt").filter(|r| r.is_object())
}

pub fn check(receipt: &Value, index: &Value) -> Result<Vec<String>, Vec<String>> {
    // What the receipt proves against a signed index: Ok with the facts, Err with every reason it does not. The receipt itself is unsigned, so this shows it is consistent with a published pack, not that this engine wrote it.
    let mut bad = Vec::new();
    let mut facts = Vec::new();
    if expected_id(receipt).map(|e| format!("rcpt_{e}")).as_deref() != field(receipt, "id") {
        bad.push("the id does not match the fields: the receipt was edited, or is not an engine receipt".to_string());
    }
    let tier = field(receipt, "tier").unwrap_or("");
    if !TIERS.contains(&tier) {
        bad.push(format!("tier {tier:?} is not one of {}", TIERS.join(", ")));
    }
    let Some(pack) = field(receipt, "pack") else {
        bad.push("no pack: the answer came from a model without a signed kernel pack, so there is nothing to verify".to_string());
        return Err(bad);
    };
    let entries: Vec<&Value> = index["entries"].as_array().into_iter().flatten().filter(|e| e["manifest_sha256"].as_str() == Some(pack)).collect();
    if entries.is_empty() {
        bad.push(format!("pack {pack} is not in the signed index"));
        return Err(bad);
    }
    let arch = field(receipt, "arch");
    let Some(e) = entries.iter().find(|e| arch.is_some() && e["arch"].as_str() == arch) else {
        let listed = entries.iter().filter_map(|e| e["arch"].as_str()).collect::<Vec<_>>().join(", ");
        bad.push(format!("arch {arch:?} is not one the index lists this pack for ({listed})"));
        return Err(bad);
    };
    facts.push(format!("pack {pack} ({}) is in the signed index for {}", e["file"].as_str().unwrap_or("?"), arch.unwrap_or("?")));
    match (field(receipt, "signer"), e["sig"]["keyid"].as_str()) {
        (Some(s), Some(k)) if s == k => facts.push(format!("signer {s} is the key of the index entry")),
        (s, k) => bad.push(format!("signer {s:?} is not the key of the index entry {k:?}")),
    }
    if e["tier"] != "base" {
        bad.push(format!("the index lists this pack on {} as {}: no pack check passed on that arch", arch.unwrap_or("?"), e["tier"].as_str().unwrap_or("untested")));
    }
    let engine = field(receipt, "engine");
    let min = e["min_engine"].as_str();
    match (engine.and_then(crate::packs::version), min.and_then(crate::packs::version)) {
        (Some(h), Some(n)) if h >= n => facts.push(format!("engine {} is at least the pack's minimum {}", engine.unwrap_or("?"), min.unwrap_or("?"))),
        _ => bad.push(format!("engine {engine:?} is older than the pack's minimum {min:?}, or not a version")),
    }
    match field(receipt, "check") {
        Some(c) => facts.push(format!("check record sha256 {c} (the index does not hold it: compare with the pack's .check.json)")),
        None => bad.push("no passing check record: the engine opened this pack without one".to_string()),
    }
    facts.push(format!("tier {tier}"));
    if bad.is_empty() { Ok(facts) } else { Err(bad) }
}

pub fn verify_file(home: &Path, file: &Path, index: Option<(&Path, &Path)>) -> Result<Vec<String>, Vec<String>> {
    // Read FILE, have goethe-engine verify the index signature offline (the one goethe last fetched unless given), then check the receipt against it.
    let text = std::fs::read_to_string(file).map_err(|e| vec![format!("{}: {e}", file.display())])?;
    let doc: Value = serde_json::from_str(&text).map_err(|e| vec![format!("{}: not JSON: {e}", file.display())])?;
    let receipt = extract(&doc).ok_or_else(|| vec!["no receipt: expected the receipt, or a response with x_goethe_receipt".to_string()])?;
    let dir = home.join("packs");
    let (default_ix, default_sg) = (dir.join("index.json"), dir.join("index.sig"));
    let (ix, sg) = index.unwrap_or((&default_ix, &default_sg));
    let arg = |p: &Path| p.to_string_lossy().into_owned();
    let run = crate::packs::python_runner(home);
    let verify = ["index".into(), "verify".into(), "--index".into(), arg(ix), "--sig".into(), arg(sg), "--last-serial".into(), "0".into()];
    let (code, out) = run(&verify).map_err(|e| vec![format!("the pack index did not verify: {e}")])?;
    let verified: Value = serde_json::from_str(&out).unwrap_or_default();
    if code != 0 || verified["serial"].as_u64().is_none() {
        return Err(vec![format!("the pack index {} did not verify against the pinned keys", ix.display())]);
    }
    let raw = std::fs::read(ix).map_err(|e| vec![e.to_string()])?;
    let index: Value = serde_json::from_slice(&raw).map_err(|e| vec![format!("index: {e}")])?;
    check(receipt, &index).map(|mut f| {
        f.insert(0, format!("index serial {} verified against the pinned keys", verified["serial"]));
        f
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn receipt() -> Value {
        let mut r = json!({"pack": "a".repeat(64), "engine": "0.3.28", "platform": "linux/x86_64", "arch": "sm_120a", "tier": "invariant", "det": "invariant", "check": "c".repeat(64), "signer": "k1"});
        r["id"] = json!(format!("rcpt_{}", expected_id(&r).unwrap()));
        r
    }

    fn index() -> Value {
        json!({"entries": [{"manifest_sha256": "a".repeat(64), "arch": "sm_120a", "file": "m.gcpack", "tier": "base", "min_engine": "0.3.0", "sig": {"keyid": "k1"}}]})
    }

    #[test]
    fn the_engine_id_is_reproduced() {
        // From Python: hashlib.sha256(json.dumps({"a": None, "b": "x"}, sort_keys=True).encode()).hexdigest()[:24]
        assert_eq!(expected_id(&json!({"b": "x", "a": null})).unwrap(), "0df9d48207408c4c1edfd438");
    }

    #[test]
    fn a_consistent_receipt_passes_and_each_broken_rule_fails() {
        assert!(check(&receipt(), &index()).is_ok());
        let mut edited = receipt();
        edited["tier"] = json!("tolerance");
        assert!(check(&edited, &index()).is_err(), "an edited field breaks the id");
        let resealed = |k: &str, v: Value| {
            let mut r = receipt();
            r[k] = v;
            r["id"] = json!(format!("rcpt_{}", expected_id(&r).unwrap()));
            r
        };
        assert!(check(&resealed("tier", json!("fast")), &index()).is_err(), "an unknown tier");
        assert!(check(&resealed("signer", json!("k2")), &index()).is_err(), "another signer");
        assert!(check(&resealed("arch", json!("sm_90a")), &index()).is_err(), "an arch the index does not list");
        assert!(check(&resealed("engine", json!("0.2.9")), &index()).is_err(), "an engine below min_engine");
        assert!(check(&resealed("pack", json!("b".repeat(64))), &index()).is_err(), "a pack not in the index");
        assert!(check(&resealed("pack", Value::Null), &index()).is_err(), "no pack");
        assert!(check(&resealed("check", Value::Null), &index()).is_err(), "no check record");
        let mut untested = index();
        untested["entries"][0]["tier"] = json!("untested");
        assert!(check(&receipt(), &untested).is_err(), "an untested pack");
    }

    #[test]
    fn a_response_body_holds_the_receipt() {
        let doc = json!({"id": "chatcmpl-1", "x_goethe_receipt": receipt()});
        assert_eq!(extract(&doc), Some(&receipt()));
        assert_eq!(extract(&receipt()), Some(&receipt()));
        assert_eq!(extract(&json!({"id": "chatcmpl-1"})), None);
    }
}
