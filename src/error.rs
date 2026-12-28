use std::fmt;
use std::io;

/// Unified error type across the Nyrak inference framework.
#[derive(Debug)]
pub enum NyrakError {
    ShapeMismatch {
        context: &'static str,
        expected: String,
        got: String,
    },
    InvalidData {
        context: &'static str,
        message: String,
    },
    OutOfBounds {
        context: &'static str,
        index: usize,
        len: usize,
    },
    Unsupported(&'static str),
    Io(io::Error),
}

impl fmt::Display for NyrakError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NyrakError::ShapeMismatch {
                context,
                expected,
                got,
            } => write!(f, "{context}: shape mismatch (expected {expected}, got {got})"),
            NyrakError::InvalidData { context, message } => {
                write!(f, "{context}: invalid data ({message})")
            }
            NyrakError::OutOfBounds {
                context,
                index,
                len,
            } => write!(f, "{context}: index {index} out of bounds (len {len})"),
            NyrakError::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            NyrakError::Io(err) => write!(f, "io error: {err}"),
        }
    }
}

impl std::error::Error for NyrakError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NyrakError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for NyrakError {
    fn from(err: io::Error) -> Self {
        NyrakError::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, NyrakError>;
