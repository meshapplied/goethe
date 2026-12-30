---
name: verify-harness-lifecycle
description: Run and maintain the TLA+ formal model of persistent harness credential connect, crash recovery, and disconnect in crates/core/src/harness/{connection.rs,state.rs}.
---

# Verify harness credential lifecycle

## Property and harm
- Property: across any interleaving of connect, replacement, crash, recovery, and disconnect, no orphan API key remains active once the journal is absent or active, disconnect removes all keys before clearing the journal, and an active journal always matches both credential and config files.
- Harm prevented: leaked/orphaned scoped API keys after failed or interrupted harness connections, or active config pointing at a revoked key.

## Covered code
- `goethe/crates/core/src/harness/state.rs`: `begin`, `cancel`, `activate`, `revoke`
- `goethe/crates/core/src/harness/connection.rs`: `connect_with_env`, `recover_pending`, `disconnect_locked`

## Bounds and assumptions
- `MaxKeys = 3` (covers initial connect, replacement, interrupted replacement, and reconnect after disconnect).
- Single harness instance under `files::lock(goethe_home)` (process serialization assumed by `files::lock`).
- SQLite `IMMEDIATE` transactions with `synchronous = FULL` and `files::Snapshot::replace` atomic renames are modeled as single atomic steps.

## Command
```bash
bash goethe/verify/harness_lifecycle/run.sh
```
Uses pinned `tla2tools.jar` v1.8.0 (sha256 `660e7b331afbf57249801377f8352d12d953c838bf94e1dedd6b4c42bc6766c8`).

## Replaying a counterexample
Map each TLC step name directly to its Rust function (`BeginConnect` -> `state::begin`, `CancelPending` -> `state::cancel`, `WriteCred`/`WriteConfig` -> `Snapshot::replace`, `Activate` -> `state::activate`, `RecoverPending*` -> `connection::recover_pending`, `BeginDisconnect` -> `state::revoke`, `FinishDisconnect` -> `connection::disconnect_locked`). If every step is reachable in current Rust code, it is a real bug; if a step no longer matches the code, update the model.

## Sync commit
- `f844650`
