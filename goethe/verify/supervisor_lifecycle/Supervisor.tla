---- MODULE Supervisor ----
\* Small explicit-state model of the model-instance lifecycle in the daemon
\* supervisor (crates/core/src/supervisor.rs). Two model slots share one GPU
\* slot of capacity GpuCapacity. States mirror the real status column values
\* used by loaded_instances: STARTING, RUNNING, RESTARTING, STOPPING, FAILED,
\* and an implicit EMPTY (no row, or a terminal row already cleaned up).
\*
\* Covered code: handle_load/plan_and_start (an instance may load only from
\* EMPTY or FAILED, never while another instance of the same slot is
\* STARTING/RUNNING/RESTARTING, see the WHERE ... IN ('STARTING','RUNNING',
\* 'RESTARTING') guard at supervisor.rs:418), watchdog_tick/fail_running
\* (crash moves RUNNING to RESTARTING without freeing the GPU slot, matching
\* that a restarting instance keeps its reservation), retire (STOPPING to a
\* terminal state frees the GPU slot exactly once, supervisor.rs:972).
\*
\* Properties checked:
\* NoDoubleLoad   - a slot is never loaded (enters STARTING) while it already
\*                  holds an active instance (STARTING/RUNNING/RESTARTING).
\* NoGpuLeak      - the GPU accounting always equals the number of slots
\*                  currently holding a reservation (STARTING/RUNNING/
\*                  RESTARTING/STOPPING); it is never freed twice and never
\*                  left held forever after a slot goes EMPTY or FAILED.
\* GpuWithinCap   - gpu_used never exceeds GpuCapacity (a load that would
\*                  exceed capacity must be refused, not merely attempted).

EXTENDS Integers, FiniteSets

CONSTANT Slots, GpuCapacity

VARIABLES status, gpu_used

Active == {"STARTING", "RUNNING", "RESTARTING"}
Holding == Active \union {"STOPPING"}
States == {"EMPTY", "STARTING", "RUNNING", "RESTARTING", "STOPPING", "FAILED"}

TypeOK ==
    /\ status \in [Slots -> States]
    /\ gpu_used \in 0..GpuCapacity

Init ==
    /\ status = [s \in Slots |-> "EMPTY"]
    /\ gpu_used = 0

\* Load: only from EMPTY or FAILED, and only if a GPU slot is free. Mirrors
\* plan_and_start refusing to start a second instance of the same slot and
\* the fit/placement check refusing to overcommit the GPU.
Load(s) ==
    /\ status[s] \in {"EMPTY", "FAILED"}
    /\ gpu_used < GpuCapacity
    /\ status' = [status EXCEPT ![s] = "STARTING"]
    /\ gpu_used' = gpu_used + 1

StartOk(s) ==
    /\ status[s] = "STARTING"
    /\ status' = [status EXCEPT ![s] = "RUNNING"]
    /\ UNCHANGED gpu_used

StartFail(s) ==
    \* The engine process exits before serving; the slot is freed, matching
    \* retire() tearing down a STARTING instance that never reached RUNNING.
    /\ status[s] = "STARTING"
    /\ status' = [status EXCEPT ![s] = "FAILED"]
    /\ gpu_used' = gpu_used - 1

Crash(s) ==
    \* watchdog_tick finds the process gone and marks RESTARTING; the GPU
    \* reservation is kept (fail_running does not touch gpu_used) so a
    \* concurrent Load for the same slot must still be refused.
    /\ status[s] = "RUNNING"
    /\ status' = [status EXCEPT ![s] = "RESTARTING"]
    /\ UNCHANGED gpu_used

RestartOk(s) ==
    /\ status[s] = "RESTARTING"
    /\ status' = [status EXCEPT ![s] = "RUNNING"]
    /\ UNCHANGED gpu_used

RestartFail(s) ==
    \* Repeated restart failure gives up: status -> FAILED, slot freed.
    /\ status[s] = "RESTARTING"
    /\ status' = [status EXCEPT ![s] = "FAILED"]
    /\ gpu_used' = gpu_used - 1

Unload(s) ==
    /\ status[s] = "RUNNING"
    /\ status' = [status EXCEPT ![s] = "STOPPING"]
    /\ UNCHANGED gpu_used

StopDone(s) ==
    /\ status[s] = "STOPPING"
    /\ status' = [status EXCEPT ![s] = "EMPTY"]
    /\ gpu_used' = gpu_used - 1

Next ==
    \E s \in Slots:
        \/ Load(s) \/ StartOk(s) \/ StartFail(s) \/ Crash(s)
        \/ RestartOk(s) \/ RestartFail(s) \/ Unload(s) \/ StopDone(s)

Spec == Init /\ [][Next]_<<status, gpu_used>>

NoDoubleLoad ==
    \A s \in Slots: status[s] \in Active =>
        \lnot ENABLED Load(s)

NoGpuLeak ==
    gpu_used = Cardinality({s \in Slots : status[s] \in Holding})

GpuWithinCap == gpu_used <= GpuCapacity

====
