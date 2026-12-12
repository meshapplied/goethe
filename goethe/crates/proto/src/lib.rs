// Wire contract between goethed, the platform and the console: node state, signed commands (v1, v2 and sessions), sealing, install-key proof.

mod action;
mod command;
mod install;
mod private;
mod route;
mod seal;
mod state;
mod v2;
mod webauthn;
mod wskey;

#[cfg(any(test, feature = "testkit"))]
pub mod testkit;

pub use action::{
    Action, Allow, Empty, Expose, ExposeMode, Gpus, Kind, KeyCreate, KeyRef, KeyRotate, MemFraction, ModelInstall, ModelLoad, ModelRef,
    ModelUnload, Numerics, Share, TrustAdd, Update,
};
pub use command::{prepare, verify, verify_sealed, Batch, BATCH_SCHEMA, COMMAND_SCHEMA, Command, CommandEvent, Expect, Policy, Prepared, Refusal, SignedCommand, TrustEntry, Verified, RESULT_DROPPED, RESULT_MAX_BYTES};
pub use install::{install_hash, verify_connect, verify_entry, DirectoryEntry, InstallKey, SignedEntry, TlsPin, CONNECT_UPGRADE, NODE_SCHEMA, PROOF_HEADER};
pub use private::{
    grant_info, open_private, seal_private, wdk_challenge, Envelope, KeyRefusal, NamePrivate, NodePrivate, PrivateAddress, PrivateApi, PrivateGateway, PrivateGpu,
    WorkspaceKey, ENVELOPE_V, NAME_MAX_CHARS, FEATURES, KINDS, PRIVATE_MAX_BYTES, SCOPE_WORKSPACE,
};
pub use route::{Usage, DISPATCH_HEADER, INSTANCE_HEADER, KEY_ID_HEADER, REFUSALS, REFUSAL_HEADER, REQUEST_ID_HEADER, USAGE_TRAILER, WORKSPACE_MODELS_HEADER};
pub use seal::{open_args, seal_args, Header as SealHeader, Opener, Purpose, SealKey, Sealed, Sealer, SEALED_SCHEMA};
pub use v2::{prepare_v2, relay_passkey, relay_session, verify_session, Auth, CommandV2, Session, SessionCommand, COMMAND_V2_SCHEMA, SESSION_MAX_MS, SESSION_SCHEMA};
pub use state::{Instance, Remote, StateEvent, STATE_PROTO_CHECKS_ROUTED_KEYS, STATE_SCHEMA};
pub use wskey::{wskey_challenge, WorkspaceApiKey, WSKEY_PREFIX};
pub use webauthn::{install_key_challenge, key_fingerprint, link_challenge, pair_challenge, verify as verify_assertion, Assertion, KeyKind, Pairing};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;

pub const RP_ID: &str = "console.goethe.sh";
pub const CONSOLE_ORIGIN: &str = "https://console.goethe.sh";

pub(crate) fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

pub(crate) fn unb64(text: &str) -> Option<Vec<u8>> {
    URL_SAFE_NO_PAD.decode(text).ok()
}

pub(crate) fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(ring::digest::digest(&ring::digest::SHA256, bytes).as_ref());
    out
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
