//! Zero-dependency read-only memory-mapped file wrapper (Windows + Unix + portable fallback).
//!
//! Keeps GGUF loading zero-copy so large models do not spike RAM by reading the whole file into
//! a `Vec<u8>` before copying tensors out.

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::sync::Arc;

/// Immutable, `Clone` + `Send` + `Sync` read-only memory-mapped byte slice.
#[derive(Debug, Clone)]
pub struct MmapBytes {
    inner: Arc<MmapInner>,
}

impl MmapBytes {
    /// Maps an open `File` read-only into the process address space.
    ///
    /// Returns `Ok(None)` for empty files or unsupported targets so callers can fall back cleanly.
    pub fn try_map(file: &File) -> io::Result<Option<Self>> {
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file size exceeds usize"))?;
        if len == 0 {
            return Ok(None);
        }
        platform::map_readonly(file, len).map(|opt| opt.map(|inner| Self { inner: Arc::new(inner) }))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.inner.as_slice()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }
}

impl Deref for MmapBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

struct MmapInner {
    ptr: *const u8,
    len: usize,
    #[cfg(target_os = "windows")]
    mapping_handle: *mut core::ffi::c_void,
}

// SAFETY: The mapping is read-only (`PAGE_READONLY` / `PROT_READ`) and owned by `Arc<MmapInner>`,
// so the backing pages stay valid and immutable until the last clone is dropped.
unsafe impl Send for MmapInner {}
unsafe impl Sync for MmapInner {}

impl MmapInner {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is non-null, page-aligned, read-only, and valid for `len` bytes until Drop.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::fmt::Debug for MmapInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapInner").field("len", &self.len).finish()
    }
}

impl Drop for MmapInner {
    fn drop(&mut self) {
        platform::unmap(self);
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::MmapInner;
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(super) fn map_readonly(file: &File, len: usize) -> io::Result<Option<MmapInner>> {
        let handle = file.as_raw_handle();
        let len_u64 = len as u64;
        let max_hi = (len_u64 >> 32) as u32;
        let max_lo = (len_u64 & 0xFFFF_FFFF) as u32;

        // SAFETY: `handle` is an open read file handle from `std::fs::File`.
        let mapping = unsafe {
            CreateFileMappingW(
                handle,
                core::ptr::null_mut(),
                PAGE_READONLY,
                max_hi,
                max_lo,
                core::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }

        // SAFETY: `mapping` is a valid read-only file mapping of size `len`.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        if view.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(mapping);
            }
            return Err(err);
        }

        Ok(Some(MmapInner {
            ptr: view as *const u8,
            len,
            mapping_handle: mapping,
        }))
    }

    pub(super) fn unmap(inner: &mut MmapInner) {
        // SAFETY: `ptr` came from `MapViewOfFile` and `mapping_handle` from `CreateFileMappingW`.
        unsafe {
            UnmapViewOfFile(inner.ptr as *const c_void);
            if !inner.mapping_handle.is_null() {
                CloseHandle(inner.mapping_handle);
                inner.mapping_handle = core::ptr::null_mut();
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::MmapInner;
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 0x1;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    pub(super) fn map_readonly(file: &File, len: usize) -> io::Result<Option<MmapInner>> {
        let fd = file.as_raw_fd();
        // SAFETY: Valid open fd, `PROT_READ | MAP_PRIVATE`, offset 0, exact file length.
        let ptr = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Some(MmapInner {
            ptr: ptr as *const u8,
            len,
        }))
    }

    pub(super) fn unmap(inner: &mut MmapInner) {
        // SAFETY: `ptr` and `len` match the successful `mmap` call above.
        unsafe {
            munmap(inner.ptr as *mut c_void, inner.len);
        }
    }
}

#[cfg(all(not(target_os = "windows"), not(unix)))]
mod platform {
    use super::MmapInner;
    use std::fs::File;
    use std::io;

    pub(super) fn map_readonly(_file: &File, _len: usize) -> io::Result<Option<MmapInner>> {
        Ok(None)
    }

    pub(super) fn unmap(_inner: &mut MmapInner) {}
}
