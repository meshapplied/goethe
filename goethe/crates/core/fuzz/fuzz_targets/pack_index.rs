// Fuzz the pack index parser (packs::entries): must never panic on attacker-controlled index bytes served from the pack host.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let archs = vec!["cuda12".to_string(), "metal".to_string(), "cpu".to_string()];
    let _ = goethe_core::packs::entries(data, &archs, |_repo| true);
    let _ = goethe_core::packs::offers_any(data, &archs);
    let _ = goethe_core::packs::may_match(data, &archs, Some("llama"), &["llama".to_string()], &|_arch, _kind| vec!["llama".to_string()]);
});
