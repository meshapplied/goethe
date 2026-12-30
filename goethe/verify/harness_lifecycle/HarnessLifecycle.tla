---- MODULE HarnessLifecycle ----
EXTENDS Naturals, FiniteSets

(*
  Formal model of persistent harness credential connect, replace, crash-recovery,
  and disconnect in goethe/crates/core/src/harness/{connection.rs,state.rs}.
  Each action corresponds to one atomic SQLite transaction or atomic file replace.
*)

CONSTANTS MaxKeys

VARIABLES
  nextKey,        \* Next key id to mint (1..MaxKeys)
  apiKeys,        \* Set of active key ids in SQLite api_keys
  journalStatus,  \* "none" | "pending" | "active" | "disconnecting"
  journalKey,     \* 0 or key id in current ConnectionRecord.key_id
  journalPrev,    \* 0 or key id in ConnectionRecord.previous.key_id
  credKey,        \* 0 or key id written to cred_path (files::Snapshot::replace)
  configKey,      \* 0 or key id referenced by config_path (files::Snapshot::replace)
  pc              \* Process step: "idle" | "after_begin" | "after_cred" | "after_cfg" | "after_revoke"

vars == <<nextKey, apiKeys, journalStatus, journalKey, journalPrev, credKey, configKey, pc>>

Keys == 1..MaxKeys
OptKey == 0..MaxKeys

TypeOK ==
  /\ nextKey \in 1..(MaxKeys + 1)
  /\ apiKeys \subseteq Keys
  /\ journalStatus \in {"none", "pending", "active", "disconnecting"}
  /\ journalKey \in OptKey
  /\ journalPrev \in OptKey
  /\ credKey \in OptKey
  /\ configKey \in OptKey
  /\ pc \in {"idle", "after_begin", "after_cred", "after_cfg", "after_revoke"}

Init ==
  /\ nextKey = 1
  /\ apiKeys = {}
  /\ journalStatus = "none"
  /\ journalKey = 0
  /\ journalPrev = 0
  /\ credKey = 0
  /\ configKey = 0
  /\ pc = "idle"

\* state::begin (crates/core/src/harness/state.rs:begin):
\* Single SQLite IMMEDIATE transaction: insert new key into api_keys and write pending journal.
BeginConnect ==
  /\ pc = "idle"
  /\ journalStatus \in {"none", "active"}
  /\ nextKey <= MaxKeys
  /\ apiKeys' = apiKeys \cup {nextKey}
  /\ journalPrev' = IF journalStatus = "active" THEN journalKey ELSE 0
  /\ journalKey' = nextKey
  /\ journalStatus' = "pending"
  /\ nextKey' = nextKey + 1
  /\ pc' = "after_begin"
  /\ UNCHANGED <<credKey, configKey>>

\* state::cancel (crates/core/src/harness/state.rs:cancel):
\* Discovery or pre-write failure: delete pending key and restore prior record (or remove journal).
CancelPending ==
  /\ pc = "after_begin"
  /\ journalStatus = "pending"
  /\ apiKeys' = apiKeys \ {journalKey}
  /\ journalStatus' = IF journalPrev /= 0 THEN "active" ELSE "none"
  /\ journalKey' = journalPrev
  /\ journalPrev' = 0
  /\ pc' = "idle"
  /\ UNCHANGED <<nextKey, credKey, configKey>>

\* files::Snapshot::replace on cred_path (crates/core/src/harness/connection.rs:connect_with_env):
WriteCred ==
  /\ pc = "after_begin"
  /\ journalStatus = "pending"
  /\ credKey' = journalKey
  /\ pc' = "after_cred"
  /\ UNCHANGED <<nextKey, apiKeys, journalStatus, journalKey, journalPrev, configKey>>

\* files::Snapshot::replace on config_path (crates/core/src/harness/connection.rs:connect_with_env):
WriteConfig ==
  /\ pc = "after_cred"
  /\ journalStatus = "pending"
  /\ configKey' = journalKey
  /\ pc' = "after_cfg"
  /\ UNCHANGED <<nextKey, apiKeys, journalStatus, journalKey, journalPrev, credKey>>

\* state::activate (crates/core/src/harness/state.rs:activate):
\* Single SQLite IMMEDIATE transaction: verify new key, delete previous key, set status = active.
Activate ==
  /\ pc = "after_cfg"
  /\ journalStatus = "pending"
  /\ journalKey \in apiKeys
  /\ apiKeys' = IF journalPrev /= 0 THEN apiKeys \ {journalPrev} ELSE apiKeys
  /\ journalStatus' = "active"
  /\ journalPrev' = 0
  /\ pc' = "idle"
  /\ UNCHANGED <<nextKey, journalKey, credKey, configKey>>

\* Crash at any intermediate point returns process to idle with durable SQLite + file state intact.
Crash ==
  /\ pc /= "idle"
  /\ pc' = "idle"
  /\ UNCHANGED <<nextKey, apiKeys, journalStatus, journalKey, journalPrev, credKey, configKey>>

\* connection::recover_pending (crates/core/src/harness/connection.rs:recover_pending):
\* Case 1: both files already match pending key -> activate in place without minting a new key.
RecoverPendingActivate ==
  /\ pc = "idle"
  /\ journalStatus = "pending"
  /\ credKey = journalKey
  /\ configKey = journalKey
  /\ journalKey \in apiKeys
  /\ apiKeys' = IF journalPrev /= 0 THEN apiKeys \ {journalPrev} ELSE apiKeys
  /\ journalStatus' = "active"
  /\ journalPrev' = 0
  /\ UNCHANGED <<nextKey, journalKey, credKey, configKey, pc>>

\* Case 2: files do not both match pending key -> rollback files to previous (or remove) and state::cancel.
RecoverPendingRollback ==
  /\ pc = "idle"
  /\ journalStatus = "pending"
  /\ ~(credKey = journalKey /\ configKey = journalKey)
  /\ credKey' = journalPrev
  /\ configKey' = journalPrev
  /\ apiKeys' = apiKeys \ {journalKey}
  /\ journalStatus' = IF journalPrev /= 0 THEN "active" ELSE "none"
  /\ journalKey' = journalPrev
  /\ journalPrev' = 0
  /\ UNCHANGED <<nextKey, pc>>

\* state::revoke (crates/core/src/harness/state.rs:revoke):
\* Single SQLite IMMEDIATE transaction: delete current and previous keys, set status = disconnecting.
BeginDisconnect ==
  /\ pc = "idle"
  /\ journalStatus \in {"active", "pending", "disconnecting"}
  /\ apiKeys' = apiKeys \ ({journalKey} \cup (IF journalPrev /= 0 THEN {journalPrev} ELSE {}))
  /\ journalStatus' = "disconnecting"
  /\ pc' = "after_revoke"
  /\ UNCHANGED <<nextKey, journalKey, journalPrev, credKey, configKey>>

\* connection::disconnect_locked file cleanup + journal removal (connection.rs:disconnect_locked):
FinishDisconnect ==
  /\ pc \in {"after_revoke", "idle"}
  /\ journalStatus = "disconnecting"
  /\ credKey' = 0
  /\ configKey' = 0
  /\ journalStatus' = "none"
  /\ journalKey' = 0
  /\ journalPrev' = 0
  /\ pc' = "idle"
  /\ UNCHANGED <<nextKey, apiKeys>>

Next ==
  \/ BeginConnect
  \/ CancelPending
  \/ WriteCred
  \/ WriteConfig
  \/ Activate
  \/ Crash
  \/ RecoverPendingActivate
  \/ RecoverPendingRollback
  \/ BeginDisconnect
  \/ FinishDisconnect

Spec == Init /\ [][Next]_vars

\* --- Safety Invariants ---

\* 1. When no pending/disconnecting journal exists, zero keys remain if none, or exactly journalKey if active.
NoOrphanActiveKey ==
  /\ (journalStatus = "none") => (apiKeys = {})
  /\ (journalStatus = "active") => (apiKeys = {journalKey} /\ journalPrev = 0)

\* 2. Once disconnect has committed state::revoke, zero keys for this harness remain in api_keys.
RevocationClearsAllKeys ==
  (journalStatus = "disconnecting") => (apiKeys = {})

\* 3. An active journal always matches both persisted files (never an uncommitted key).
ActiveMatchesFiles ==
  (journalStatus = "active") => (credKey = journalKey /\ configKey = journalKey)

\* 4. At most two keys ever exist simultaneously (during replacement: previous + pending).
BoundedKeyCount ==
  Cardinality(apiKeys) <= 2

====
