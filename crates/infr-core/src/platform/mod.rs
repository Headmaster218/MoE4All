//! APP-independent platform services. Callers supply their own private directories.
//! No process-wide environment, working directory, signal handler or upload is changed here.
pub mod runtime_paths;

#[cfg(any(target_os = "android", test))]
pub mod android;
