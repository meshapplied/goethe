---
name: verify-supervisor-lifecycle
description: Rerun the TLA+ model of the daemon supervisor's model-instance lifecycle (load, crash, restart, unload) and its GPU slot accounting. Use when a diff touches the instance state machine or GPU slot bookkeeping in the daemon supervisor module.
---

# Verify: supervisor lifecycle and GPU slot accounting

## Covered code
`crates/core/src/supervisor.rs`:
- `handle_load` / `plan_and_start` (an instance loads only from no-row or a
  terminal FAILED row, never while a STARTING/RUNNING/RESTARTING row for the
  same slot exists; see the status-set guard around the instance lookup).
- `watchdog_tick` / `fail_running` (a crash moves RUNNING to RESTARTING
  without releasing the GPU reservation).
- `retire` (a STOPPING or terminally FAILED/CANCELLED instance releases its
  GPU reservation exactly once).

Sync commit: 97085e7 (goethe, branch bot-2026-12-10--sec-fuzz).

## Model
`verify/supervisor_lifecycle/Supervisor.tla` + `Supervisor.cfg`. Two slots
share one GPU capacity unit. States: EMPTY, STARTING, RUNNING, RESTARTING,
STOPPING, FAILED, matching the real `status` column values.

Properties: `NoDoubleLoad` (a slot already holding an active instance can
never be loaded again), `NoGpuLeak` (the GPU counter always equals the
number of slots currently holding a reservation), `GpuWithinCap` (the
counter never exceeds capacity).

Bounds and assumptions: two slots, GPU capacity 1, no retries beyond the
single RESTARTING step, no modeling of the actual process or DB rows, only
the status transitions and the GPU counter. Concurrent daemon threads are
not modeled explicitly; TLC's interleaving of the two slots' actions stands
in for that concurrency.

## Run
```
cd goethe/verify/supervisor_lifecycle
java -cp <tla2tools.jar> tlc2.TLC -workers auto Supervisor.tla
```
Needs a JRE and `tla2tools.jar` (pin the version used at the sync commit:
v1.8.0, sha-addressed by the GitHub release URL). Expect "Model checking
completed. No error has been found." in under a few seconds.

## Telling a real bug from a modeling error
TLC prints a state trace ending at the violated invariant. Replay each
numbered state against `supervisor.rs`: find the SQL/Rust statement that
corresponds to the action name (e.g. `Crash(s)` is the watchdog marking a
RUNNING row RESTARTING). If every step is a real transition the code allows,
it is a bug: report the trace in code terms. If a step could never happen in
the code (a transition the model allows but the SQL guards forbid), the
model is stale: fix `Supervisor.tla`, not the code.

## Updating after a change
If `supervisor.rs`'s status machine or GPU slot logic changes, update the
actions in `Supervisor.tla` to match (one action per code-level transition,
citing the new line numbers in its comment), rerun, and move the sync commit
forward only once the model matches the new code and passes. Reduce bounds
only if stated here as a new assumption.
