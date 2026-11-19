//! Read-only model handles. Android SAF grants a descriptor, not permission to reopen its path.
use std::{fs::File, io, path::Path};

#[cfg(any(target_os = "android", test))]
fn descriptor(path: &Path) -> io::Result<Option<i32>> {
    let Some(text) = path.to_str() else {
        return Ok(None);
    };
    let Some(number) = text.strip_prefix("/proc/self/fd/") else {
        return Ok(None);
    };
    if number.is_empty() || !number.bytes().all(|c| c.is_ascii_digit()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid model descriptor path",
        ));
    }
    number.parse().map(Some).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "model descriptor is out of range",
        )
    })
}

/// Preserve Android's SAF access grant by duplicating the retained descriptor. Never resolve
/// its symlink to shared storage, or reopen it through procfs: both can lose the grant. The
/// returned File owns only the duplicate. All other platforms and ordinary paths use File::open.
pub fn open(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "android")]
    if let Some(fd) = descriptor(path)? {
        use std::os::fd::FromRawFd;
        // A syscall, rather than BorrowedFd::borrow_raw, also safely rejects a closed descriptor.
        let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if copy < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fcntl returned a new owned descriptor; the original remains caller-owned.
        return Ok(unsafe { File::from_raw_fd(copy) });
    }
    #[cfg(target_os = "android")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Keep malformed FIFO/device inputs from blocking a model or storage-probe worker.
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(path)
    }
    #[cfg(not(target_os = "android"))]
    File::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_exact_descriptor_paths_are_accepted() {
        assert_eq!(descriptor(Path::new("/proc/self/fd/42")).unwrap(), Some(42));
        assert_eq!(descriptor(Path::new("model.gguf")).unwrap(), None);
        for path in [
            "/proc/self/fd/",
            "/proc/self/fd/-1",
            "/proc/self/fd/3/file",
            "/proc/self/fd/3/../4",
            "/proc/self/fd/2147483648",
        ] {
            assert!(descriptor(Path::new(path)).is_err(), "{path}");
        }
    }
    #[cfg(target_os = "android")]
    #[test]
    fn retained_descriptor_survives_source_close() {
        use std::{io::Write, os::fd::AsRawFd};
        let mut original = tempfile::tempfile().unwrap();
        original.write_all(b"GGUF").unwrap();
        let path = format!("/proc/self/fd/{}", original.as_raw_fd());
        let duplicate = open(Path::new(&path)).unwrap();
        drop(original);
        use std::os::unix::fs::FileExt;
        let mut header = [0; 4];
        duplicate.read_exact_at(&mut header, 0).unwrap();
        assert_eq!(&header, b"GGUF");
        drop(duplicate);
        assert!(open(Path::new(&path)).is_err());
    }
}
