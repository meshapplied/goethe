---- MODULE HarnessLifecycle ----
EXTENDS Naturals, FiniteSets

(* One serialized harness. A managed config fingerprint may be reused across
   key rotations. One representative entry is modeled. External edits are
   considered during interrupted operations, not concurrent with a file write.
   Journaled keys are assumed usable until cancelled or revoked. *)
CONSTANT MaxKeys
VARIABLES nextKey, apiKeys, status, current, previous, cred, cfg, pc, edited

journal == <<status, current, previous>>
files == <<cred, cfg>>
vars == <<nextKey, apiKeys, journal, files, pc, edited>>
Keys == 1..MaxKeys
Empty == <<0, 0>>
External == MaxKeys + 1
Owned == {current[1], previous[1]} \ {0}

TypeOK ==
  /\ nextKey \in 1..(MaxKeys + 1)
  /\ apiKeys \subseteq Keys
  /\ status \in {"none", "pending", "active", "disconnecting"}
  /\ {current, previous} \subseteq ((Keys \X Keys) \cup {Empty})
  /\ {cred, cfg} \subseteq 0..External
  /\ edited \subseteq {1, 2}
  /\ pc \in {"idle", "begin", "credential", "config", "revoked", "cleanCred", "cleanCfg"}

Init ==
  /\ nextKey = 1 /\ apiKeys = {}
  /\ status = "none" /\ current = Empty /\ previous = Empty
  /\ cred = 0 /\ cfg = 0 /\ edited = {} /\ pc = "idle"

BeginConnect ==
  /\ pc = "idle" /\ status \in {"none", "active"} /\ nextKey <= MaxKeys
  /\ edited = {}
  /\ \E fingerprint \in {nextKey, current[2]} \ {0} :
       status' = "pending" /\ current' = <<nextKey, fingerprint>> /\ previous' = current
  /\ apiKeys' = apiKeys \cup {nextKey}
  /\ nextKey' = nextKey + 1 /\ pc' = "begin"
  /\ UNCHANGED <<files, edited>>

WriteCred ==
  /\ pc = "begin" /\ cred' = current[1] /\ pc' = "credential"
  /\ UNCHANGED <<nextKey, apiKeys, journal, cfg, edited>>

WriteConfig ==
  /\ pc = "credential" /\ cfg' = current[2] /\ pc' = "config"
  /\ UNCHANGED <<nextKey, apiKeys, journal, cred, edited>>

Interrupted == pc = "idle" /\ status = "pending"

Activate ==
  /\ pc = "config" \/ (Interrupted /\ files = current)
  /\ apiKeys' = apiKeys \ {previous[1]}
  /\ status' = "active" /\ current' = current /\ previous' = Empty /\ pc' = "idle"
  /\ UNCHANGED <<nextKey, files, edited>>

CancelPending ==
  /\ pc = "begin" \/ (Interrupted /\ previous /= Empty /\ files = previous)
  /\ apiKeys' = apiKeys \ {current[1]}
  /\ status' = (IF previous = Empty THEN "none" ELSE "active")
  /\ current' = previous /\ previous' = Empty
  /\ pc' = "idle" /\ UNCHANGED <<nextKey, files, edited>>

Crash ==
  /\ pc /= "idle" /\ pc' = "idle"
  /\ UNCHANGED <<nextKey, apiKeys, journal, files, edited>>

ExternalEdit ==
  /\ pc = "idle" /\ status \in {"pending", "disconnecting"}
  /\ \E i \in {1, 2} \ edited :
       /\ cred' = (IF i = 1 THEN External ELSE cred)
       /\ cfg' = (IF i = 2 THEN External ELSE cfg)
       /\ edited' = edited \cup {i}
  /\ UNCHANGED <<nextKey, apiKeys, journal, pc>>

\* Mixed files are handled by the same revocation as an explicit disconnect.
BeginDisconnect ==
  /\ status /= "none" /\ pc \in {"idle", "begin", "credential", "config"}
  /\ apiKeys' = apiKeys \ Owned
  /\ status' = "disconnecting" /\ pc' = "revoked"
  /\ UNCHANGED <<nextKey, current, previous, files, edited>>

CleanCredential ==
  /\ pc = "revoked" /\ pc' = "cleanCred"
  /\ cred' = IF cred \in Owned THEN 0 ELSE cred
  /\ UNCHANGED <<nextKey, apiKeys, journal, cfg, edited>>

CleanConfig ==
  /\ pc = "cleanCred" /\ pc' = "cleanCfg"
  /\ cfg' = IF cfg \in {current[2], previous[2]} THEN 0 ELSE cfg
  /\ UNCHANGED <<nextKey, apiKeys, journal, cred, edited>>

FinishDisconnect ==
  /\ pc = "cleanCfg" /\ pc' = "idle"
  /\ status' = "none" /\ current' = Empty /\ previous' = Empty
  /\ UNCHANGED <<nextKey, apiKeys, files, edited>>

Done ==
  /\ status = "none" /\ (nextKey > MaxKeys \/ edited /= {})
  /\ UNCHANGED vars

Next ==
  \/ BeginConnect \/ WriteCred \/ WriteConfig \/ Activate \/ CancelPending
  \/ Crash \/ ExternalEdit \/ BeginDisconnect \/ CleanCredential
  \/ CleanConfig \/ FinishDisconnect \/ Done

Spec == Init /\ [][Next]_vars

NoOrphanActiveKey ==
  /\ apiKeys = (IF status = "disconnecting" THEN {} ELSE Owned)
  /\ status = "active" => previous = Empty
  /\ status = "none" => (current = Empty /\ previous = Empty)

RevocationClearsAllKeys == status = "disconnecting" => apiKeys = {}
ActiveMatchesFiles == status = "active" => files = current
BoundedKeyCount == Cardinality(apiKeys) <= 2
PreservedEdits == \A i \in edited : files[i] = External
CleanupComplete == status = "none" => {cred, cfg} \subseteq {0, External}
====
