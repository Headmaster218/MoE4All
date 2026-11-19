use std::path::{Component, Path, PathBuf};

/// Durable user data and reclaimable caches are deliberately separate.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RuntimePaths {
    pub models: PathBuf,
    pub configuration: PathBuf,
    pub logs: PathBuf,
    pub reports: PathBuf,
    pub kv_cache: PathBuf,
    pub kernel_cache: PathBuf,
    pub temporary: PathBuf,
}

impl RuntimePaths {
    pub fn new(data_root: &Path, cache_root: &Path) -> std::io::Result<Self> {
        for root in [data_root, cache_root] {
            if !root.is_absolute()
                || root.parent().is_none()
                || root.components().any(|c| matches!(c, Component::ParentDir))
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "private data/cache roots must be absolute, non-root paths without traversal",
                ));
            }
        }
        Ok(Self {
            models: data_root.join("models"),
            configuration: data_root.join("config"),
            logs: data_root.join("logs"),
            reports: data_root.join("reports"),
            kv_cache: cache_root.join("kv"),
            kernel_cache: cache_root.join("kernels"),
            temporary: cache_root.join("tmp"),
        })
    }

    pub fn prepare(&self) -> std::io::Result<()> {
        for path in [
            &self.models,
            &self.configuration,
            &self.logs,
            &self.reports,
            &self.kv_cache,
            &self.kernel_cache,
            &self.temporary,
        ] {
            std::fs::create_dir_all(path)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_directories_are_explicit_and_keep_reports_out_of_caches() {
        let base = tempfile::tempdir().unwrap();
        let data = base.path().join("data with spaces");
        let cache = base.path().join("cache");
        let paths = RuntimePaths::new(&data, &cache).unwrap();
        assert!(!data.exists());
        paths.prepare().unwrap();
        paths.prepare().unwrap();
        assert!(paths.reports.starts_with(&data));
        assert!(paths.logs.starts_with(&data));
        assert!(paths.kv_cache.starts_with(&cache));
        assert!(paths.kernel_cache.starts_with(&cache));
        let sentinel = paths.reports.join("keep.m4b");
        std::fs::write(&sentinel, b"retained").unwrap();
        paths.prepare().unwrap();
        assert_eq!(std::fs::read(sentinel).unwrap(), b"retained");
    }

    #[test]
    fn relative_roots_and_parent_traversal_are_rejected() {
        let base = tempfile::tempdir().unwrap();
        assert!(RuntimePaths::new(Path::new("relative"), base.path()).is_err());
        assert!(RuntimePaths::new(&base.path().join("../escape"), base.path()).is_err());
        assert!(RuntimePaths::new(base.path().ancestors().last().unwrap(), base.path()).is_err());
    }
}
