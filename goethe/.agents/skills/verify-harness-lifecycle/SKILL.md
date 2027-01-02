---
name: verify-harness-lifecycle
description: Run and maintain the TLA+ formal model of persistent harness credential connect, crash recovery, and disconnect in crates/core/src/harness/{connection.rs,state.rs}.
---

# Verify harness credential lifecycle

## Property and harm
- Property: across any interleaving of connect, replacement, crash, recovery, and disconnect, no orphan API key remains active once the journal is absent or active, disconnect removes all keys before clearing the journal, and activation requires matching managed files. External edits during interrupted recovery must be preserved.
- Harm prevented: leaked/orphaned scoped API keys after failed or interrupted harness connections, or active config pointing at a revoked key.

## Covered code
- `goethe/crates/core/src/harness/state.rs`: `begin`, `cancel`, `activate`, `revoke`
- `goethe/crates/core/src/harness/connection.rs`: `connect_with_env`, `recover_pending`, `disconnect_locked`

## Bounds and assumptions
- `MaxKeys = 3` (covers initial connect, replacement, interrupted replacement, and reconnect after disconnect).
- Single harness instance under `files::lock(goethe_home)` (process serialization assumed by `files::lock`).
- SQLite `IMMEDIATE` transactions with `synchronous = FULL` and `files::Snapshot::replace` atomic renames are modeled as single atomic steps.

## Code-to-model mapping

| Model action | Implementation | Atomic step |
| --- | --- | --- |
| `BeginConnect` | `harness/state.rs::begin` -> `security.rs::insert_key_row` | Transaction inserting the harness key, journal state and its `credential_audit` creation event |
| `CancelPending` | `harness/state.rs::cancel` -> `delete_key` | Transaction deleting the pending key, its overlap and recording the revocation |
| `Activate` | `harness/state.rs::activate` -> `delete_key` | Transaction deleting the previous key and its overlap when activating the replacement |
| `BeginDisconnect` | `harness/state.rs::revoke` -> `revoke_record` -> `delete_key` | Each owned key and its overlap are deleted together with the revocation event |

Harness connections do not request a rotation overlap. The model stores logical harness keys, not individual secrets. It does not model manual `key_lifecycle::rotate`, overlap deadlines, clock changes, audit retention or workspace keys. Those manual behaviors are covered by `key_lifecycle_tests.rs` and the `goethed` gateway tests. The model assumes successful commits; a failed audit insert rolls back the corresponding key insertion or deletion.

## Command
```bash
bash goethe/verify/harness_lifecycle/run.sh
```
The asset ID and SHA-256 are pinned together in the runner. An offline copy supplied via `TLA2TOOLS_JAR` is verified identically.

## Replaying a counterexample
Map each TLC step name directly to its Rust function (`BeginConnect` -> `state::begin`, `CancelPending` -> `state::cancel`, `WriteCred`/`WriteConfig` -> `Snapshot::replace`, `Activate` -> `state::activate`, `Activate`/`CancelPending` -> `connection::recover_pending`, `BeginDisconnect` -> `state::revoke`, `FinishDisconnect` -> `connection::disconnect_locked`). If every step is reachable in current Rust code, it is a real bug; if a step no longer matches the code, update the model.
