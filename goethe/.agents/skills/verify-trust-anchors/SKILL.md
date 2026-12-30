---
name: verify-trust-anchors
description: Run and maintain the Kani formal proofs of release-key verification and pack-index serial monotonicity in crates/core/src/trust_proofs.rs.
---

# Verify trust anchors (Kani)

## Property and harm
- Property: a release signature is accepted only when a compiled trusted key signed it; a pack index is accepted only on engine exit 0 with a serial not below the last installed serial.
- Harm prevented: accepting tampered/unsigned packages or rolled-back pack indexes.

## Covered code
- `goethe/crates/core/src/release_key.rs`: `first_match`
- `goethe/crates/core/src/packs.rs`: `accepted_serial`, `answered`
- `goethe/crates/core/src/trust_proofs.rs`: 4 `#[kani::proof]` harnesses

## Bounds and assumptions
- Up to 3 compiled keys (`#[kani::unwind(4)]`); cryptographic verification is stubbed as a free boolean oracle.

## Command
```bash
cd goethe && cargo kani -p goethe-core
```
Pinned `kani-verifier` 0.68.0 (matches `.github/workflows/ci.yml`).

## Sync commit
- `f844650`
