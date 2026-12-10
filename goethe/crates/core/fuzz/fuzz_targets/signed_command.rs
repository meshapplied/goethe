// Fuzz the signed-command wire parser: the channel's authentication is not a parsing guarantee, so verify_sealed must never panic.
#![no_main]
use libfuzzer_sys::fuzz_target;
use goethe_proto::{verify_sealed, Expect, Policy, SignedCommand};

fuzz_target!(|data: &[u8]| {
    let Ok(signed) = serde_json::from_slice::<SignedCommand>(data) else { return };
    let trust: Vec<goethe_proto::TrustEntry> = Vec::new();
    let expect = Expect {
        org_id: "org",
        node_id: "node",
        rp_id: "example.test",
        origin: "https://example.test",
        now_ms: 1_700_000_000_000,
        policy: Policy::default(),
        trust: &trust,
    };
    let _ = verify_sealed(&signed, &expect, None);
});
