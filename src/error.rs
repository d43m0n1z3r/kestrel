//! Typed errors mapped to deterministic exit codes — `SPEC.md` §6.H.
//!
//! 0 = OK · 1 = runtime error · 2 = invalid CLI arguments
//! 3 = warnings/degraded · 4 = provider unreachable · 5 = insufficient memory

use thiserror::Error;

#[derive(Debug, Error)]
pub enum KestrelError {
    #[error("runtime error: {0}")]
    Runtime(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("degraded: {0}")]
    Degraded(String),

    #[error("provider unreachable: {0}")]
    ProviderUnreachable(String),

    #[error("insufficient memory: {0}")]
    InsufficientMemory(String),

    #[error("unsupported by provider: {0}")]
    UnsupportedByProvider(String),

    #[error("parse error: {0}")]
    Parse(String),

    #[error("config error: {0}")]
    Config(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl KestrelError {
    /// Deterministic process exit code for this error.
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Runtime(_) => 1,
            Self::InvalidArgument(_) => 2,
            Self::Degraded(_) => 3,
            Self::ProviderUnreachable(_) => 4,
            Self::InsufficientMemory(_) => 5,
            // Unsupported verbs and parse/config problems are runtime errors (1),
            // matching "clear message instead of failing silently" (SPEC §5).
            Self::UnsupportedByProvider(_) | Self::Parse(_) | Self::Config(_) => 1,
            Self::Io(_) | Self::Http(_) | Self::Json(_) => 1,
        }
    }
}

pub type KestrelResult<T> = Result<T, KestrelError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_match_spec() {
        assert_eq!(KestrelError::Runtime("x".into()).exit_code(), 1);
        assert_eq!(KestrelError::InvalidArgument("x".into()).exit_code(), 2);
        assert_eq!(KestrelError::Degraded("x".into()).exit_code(), 3);
        assert_eq!(KestrelError::ProviderUnreachable("x".into()).exit_code(), 4);
        assert_eq!(KestrelError::InsufficientMemory("x".into()).exit_code(), 5);
    }
}
