//! A session retains its library until after the C context is destroyed.
//! Only symbols required by the chosen product are resolved.
use crate::{Error, Result};
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod os {
    use super::*;
    #[cfg_attr(all(target_os = "linux", not(target_env = "musl")), link(name = "dl"))]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> i32;
    }

    #[cfg(target_os = "macos")]
    pub fn open(name: &CStr) -> *mut c_void {
        // Darwin RTLD_NOW | RTLD_LOCAL.
        unsafe { dlopen(name.as_ptr(), 2 | 4) }
    }

    #[cfg(target_os = "linux")]
    pub fn open(name: &CStr) -> *mut c_void {
        const NOW: i32 = 2;
        const NOLOAD: i32 = 4;
        const NODELETE: i32 = 0x1000;
        // The path is absolute and NUL-terminated. The legacy GCC engine
        // can be the only owner of libgomp. Its idle threads outlive the
        // final parallel region and would run in unmapped memory on close.
        // Keep just that already-loaded runtime resident. The engine itself
        // still unloads, and built-in OCR never calls dlopen.
        unsafe {
            let handle = dlopen(name.as_ptr(), NOW);
            if !handle.is_null() && !dlsym(handle, c"GOMP_parallel".as_ptr()).is_null() {
                let omp = dlopen(c"libgomp.so.1".as_ptr(), NOW | NOLOAD | NODELETE);
                if !omp.is_null() {
                    dlclose(omp);
                }
            }
            handle
        }
    }
}

#[cfg(windows)]
mod os {
    use super::*;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(path: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        #[link_name = "GetProcAddress"]
        pub fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        #[link_name = "FreeLibrary"]
        pub fn dlclose(handle: *mut c_void) -> i32;
    }

    pub fn open(name: &CStr) -> *mut c_void {
        let wide: Vec<_> = name.to_str().unwrap().encode_utf16().chain([0]).collect();
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0x1100) }
    }
}

pub struct Library(*mut c_void);

impl Library {
    pub fn open(name: &CStr) -> Result<Self> {
        if !Path::new(name.to_str().map_err(|_| Error::Argument)?).is_absolute() {
            return Err(Error::Argument);
        }
        let handle = os::open(name);
        if handle.is_null() {
            return Err(Error::Library);
        }
        Ok(Self(handle))
    }

    /// The caller must use the exact C prototype and retain the library.
    pub unsafe fn symbol<T: Copy>(&self, name: &CStr) -> Result<T> {
        let address = unsafe { os::dlsym(self.0, name.as_ptr()) };
        if address.is_null() {
            return Err(Error::Library);
        }
        // Both targets use pointer-sized function addresses.
        assert_eq!(std::mem::size_of::<T>(), std::mem::size_of_val(&address));
        Ok(unsafe { std::mem::transmute_copy(&address) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            os::dlclose(self.0);
        }
    }
}
