//! kestrel library root — every module is exported here; the binary is a thin dispatch layer.

pub mod cli;
pub mod config;
pub mod error;
pub mod hw;
pub mod model;
pub mod ops;
pub mod parsers;
pub mod providers;
pub mod reconcile;
pub mod ui;

#[cfg(feature = "daemon")]
pub mod daemon;

#[cfg(feature = "proxy")]
pub mod proxy;
