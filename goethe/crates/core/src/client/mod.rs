// The client: everything a node says to the outside. Linking, credentials and the console heartbeat (state, usage and errors straight to StateDB, every node), and the platform connection on every plan (live load, routed requests, signed commands under the node's own policy and pinned passkeys).

pub mod api;
pub mod connect;
pub mod exec;
pub mod heartbeat;
pub mod link;
pub mod login;
pub mod private;
pub mod remote;
pub mod seal_key;
mod serve;
mod state;
pub mod wskeys;

pub use serve::{serve, Body, Gateway};
pub use state::{kv_cache_pct, Node};
