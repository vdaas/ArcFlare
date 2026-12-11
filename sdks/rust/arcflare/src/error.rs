use std::ffi::CStr;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ArcFlare C error: {0}")]
    C(String),
    #[error("null pointer returned")]
    NullPointer,
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn last_error() -> Error {
    let msg = unsafe {
        let ptr = arcflare_sys::arcflare_last_error();
        if ptr.is_null() {
            "unknown error".to_owned()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    Error::C(msg)
}
