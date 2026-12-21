//! Memory-mapped model files, read only, with hints to the operating system about what will be needed and what can go.

use anyhow::{Result, bail};
#[cfg(feature = "native")]
use memmap2::{Mmap, MmapOptions};
#[cfg(feature = "native")]
use std::fs::File;
use std::path::{Path, PathBuf};

/// Without the operating system layer (the browser build) the file's bytes are held in memory instead of mapped.
#[cfg(not(feature = "native"))]
type Mmap = Vec<u8>;

pub struct MappedModel {
    pub path: PathBuf,
    pub map: Mmap,
    pub bytes: u64,
}

impl MappedModel {
    /// A model already in memory, such as one the browser read from its own storage.
    #[cfg(not(feature = "native"))]
    pub fn from_bytes(path: PathBuf, bytes: Vec<u8>) -> Self {
        let length = bytes.len() as u64;
        Self { path, map: bytes, bytes: length }
    }
}

#[cfg(not(feature = "native"))]
pub fn map_read_only(path: &Path) -> Result<MappedModel> {
    let bytes = std::fs::read(path)?;
    if bytes.is_empty() {
        bail!("model file is empty");
    }
    Ok(MappedModel::from_bytes(path.to_path_buf(), bytes))
}

#[cfg(feature = "native")]
pub fn map_read_only(path: &Path) -> Result<MappedModel> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if meta.len() == 0 {
        bail!("model file is empty");
    }
    let map = unsafe { MmapOptions::new().map(&file)? };
    Ok(MappedModel { path: path.to_path_buf(), map, bytes: meta.len() })
}

impl MappedModel {
    pub fn will_need(&self, offset: usize, len: usize) -> std::io::Result<()> {
        if offset >= self.map.len() || len == 0 {
            return Ok(());
        }
        #[cfg(all(unix, feature = "native"))]
        {
            // The map is read-only and file-backed, so dropped pages are read back from the file on the next touch.
            let length = len.min(self.map.len() - offset);
            self.map.advise_range(memmap2::Advice::WillNeed, offset, length)?;
        }
        Ok(())
    }

    pub fn release(&self, offset: usize, len: usize) {
        if offset >= self.map.len() || len == 0 {}
        #[cfg(all(unix, feature = "native"))]
        {
            let length = len.min(self.map.len() - offset);
            let _ = unsafe { self.map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, length) };
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.map
    }
}

pub fn is_page_aligned(offset: u64) -> bool {
    let page = 4096_u64;
    offset.is_multiple_of(page)
}
