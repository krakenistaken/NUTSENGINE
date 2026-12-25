//! Native "open file" dialog used by the Assets tab.
//!
//! Windows gets a real Explorer dialog through `comdlg32`; other platforms
//! report that no native dialog is available and the Assets tab falls back to
//! its typed-path import bar.

use std::path::PathBuf;

/// True when [`pick_import_file`] can show a native dialog on this platform.
pub(crate) const NATIVE_DIALOG_AVAILABLE: bool = cfg!(windows);

/// File globs offered by the native **Supported assets** filter.
///
/// Keep this list in sync with the formats the Assets browser can import.
pub(crate) const SUPPORTED_IMPORT_GLOBS: &str =
    "*.obj;*.fbx;*.nutchar;*.nutmat;*.nutfx;*.nutprefab;*.nutscene;*.lua;*.png;*.jpg;*.jpeg;*.bmp";

/// Ask the OS for a file to import, starting in `initial_dir`.
#[cfg(windows)]
pub(crate) fn pick_import_file(initial_dir: &std::path::Path) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStrExt;

    use windows_sys::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_EXPLORER, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST,
        OPENFILENAMEW,
    };

    fn wide(value: &str) -> Vec<u16> {
        value.encode_utf16().chain(std::iter::once(0)).collect()
    }

    let mut file_buffer = [0u16; 2048];
    let filter_text = format!("Supported assets\0{SUPPORTED_IMPORT_GLOBS}\0All files\0*.*\0");
    let filter = wide(&filter_text);
    let initial = initial_dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<u16>>();
    let title = wide("Import Asset");

    let mut dialog = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFile: file_buffer.as_mut_ptr(),
        nMaxFile: file_buffer.len() as u32,
        lpstrFilter: filter.as_ptr(),
        lpstrInitialDir: initial.as_ptr(),
        lpstrTitle: title.as_ptr(),
        Flags: OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        ..Default::default()
    };

    // SAFETY: `dialog` points at valid, double-null-terminated UTF-16 buffers
    // that outlive the call, and `GetOpenFileNameW` only writes into the
    // provided file buffer.
    let accepted = unsafe { GetOpenFileNameW(&mut dialog) };
    if accepted == 0 {
        return None;
    }

    let length = file_buffer.iter().position(|value| *value == 0)?;
    if length == 0 {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(
        &file_buffer[..length],
    )))
}

/// Non-Windows fallback: no native dialog, use the typed-path bar instead.
#[cfg(not(windows))]
pub(crate) fn pick_import_file(_initial_dir: &std::path::Path) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dialog_availability_matches_the_platform() {
        assert_eq!(NATIVE_DIALOG_AVAILABLE, cfg!(windows));
    }

    #[test]
    fn native_filter_includes_fbx_and_character_assets() {
        assert!(SUPPORTED_IMPORT_GLOBS.contains("*.fbx"));
        assert!(SUPPORTED_IMPORT_GLOBS.contains("*.nutchar"));
        assert!(SUPPORTED_IMPORT_GLOBS.contains("*.obj"));
    }
}
