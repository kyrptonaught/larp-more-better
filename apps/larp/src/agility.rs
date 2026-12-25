//! Microsoft's Agility SDK runtime for the host device.
//!
//! The D3D12 loader reads two data exports of the program,
//! `D3D12SDKVersion` and `D3D12SDKPath`, and loads that version's
//! `D3D12Core.dll` (and `d3d12SDKLayers.dll`, the debug layer of the same
//! version) from the path, relative to the program, in place of the
//! system's. `build.rs` exports them. The layer needs it for buffer views
//! by byte offset (`larp_gpu` `byteviews`): the system's runtime of
//! Windows 11 24H2 has no `ID3D12Device15`.
//!
//! With the exports and no such folder the loader makes no device, so the
//! two files (the package `Microsoft.Direct3D.D3D12` on nuget.org, its
//! `build/native/bin/x64`; both redistributable) go into `D3D12\` beside
//! `larp.exe`. vkd3d-proton reads neither export; under Wine/Proton,
//! `choose()` still defaults to the system runtime unless `LARP_AGILITY`
//! explicitly opts in (`1`/`on`/`true`/`agility`).

use std::sync::atomic::{AtomicU32, Ordering};

const DEFAULT_SDK_VERSION: u32 = 620;

/// The version of the runtime in `D3D12\` (`D3D12_SDK_VERSION` of package
/// 1.620.2), or what [`choose`] puts in its place before Direct3D 12 is
/// loaded. (An atomic: the same bytes as a `u32`, in memory that can be
/// written.)
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(DEFAULT_SDK_VERSION);

/// Windows reads [`D3D12SDKVersion`] when `d3d12.dll` is loaded; `build.rs`
/// has that load wait for its first use, so this, first thing in `main`,
/// sets the version Windows reads:
///
/// - `LARP_AGILITY=0`: Windows' own runtime (System32's `D3D12Core.dll`,
///   by the version it exports), so a device removal that goes with the
///   Agility SDK's runtime can be told from one that does not. Buffer views
///   are then made by element (that runtime has no `ID3D12Device15`).
/// - under Wine / Proton, unless `LARP_AGILITY` explicitly opts in (`1`,
///   `on`, `true`, `agility`): the system runtime (`os_runtime`), avoiding
///   Agility SDK mismatches when `D3D12\D3D12Core.dll` is present.
/// - no `D3D12\D3D12Core.dll` beside the program: Windows' own, in place
///   of a loader that makes no device.
/// - a `D3D12Core.dll` there of another version than 620: that version
///   (asking for 620 of a 1.618 or 1.614 file makes Windows refuse
///   Direct3D 12 altogether, 0x887E0003).
pub fn choose() {
    let raw = std::env::var("LARP_AGILITY").ok();
    let Some((version, why)) = pick_sdk_version(on_wine(), raw.as_deref(), bundled_core, os_runtime) else {
        return;
    };
    D3D12SDKVersion.store(version, Ordering::Relaxed);
    eprintln!("D3D12 runtime: asking Windows for SDK version {version} ({why})");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BundledCore {
    Missing,
    NotAgility,
    Agility(u32),
}

fn is_forced_on(value: &str) -> bool {
    let v = value.trim();
    v == "1"
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("agility")
}

fn is_forced_off(value: &str) -> bool {
    let v = value.trim();
    v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("system")
}

/// Decides whether to override the default Agility SDK version (`620`) before
/// `d3d12.dll` is loaded.
///
/// Returns `None` when the default `620` should be kept unchanged, or
/// `Some((version, reason))` when [`D3D12SDKVersion`] should be updated.
fn pick_sdk_version(
    wine: bool,
    env_raw: Option<&str>,
    core_version: impl FnOnce() -> BundledCore,
    os_ver: impl FnOnce() -> u32,
) -> Option<(u32, &'static str)> {
    if env_raw.is_some_and(is_forced_off) {
        return Some((os_ver(), "LARP_AGILITY=0"));
    }
    let forced_on = env_raw.is_some_and(is_forced_on);
    if wine && !forced_on {
        return Some((os_ver(), "Wine / Proton"));
    }
    match core_version() {
        BundledCore::Missing => Some((os_ver(), "no D3D12\\D3D12Core.dll beside larp.exe")),
        BundledCore::NotAgility => Some((os_ver(), "D3D12\\D3D12Core.dll is no Agility SDK runtime")),
        BundledCore::Agility(DEFAULT_SDK_VERSION) => None,
        BundledCore::Agility(v) => Some((v, "the version of D3D12\\D3D12Core.dll")),
    }
}

fn bundled_core() -> BundledCore {
    let core = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("D3D12").join("D3D12Core.dll")));
    let Some(bytes) = core.and_then(|c| std::fs::read(c).ok()) else {
        return BundledCore::Missing;
    };
    agility_version(&bytes).map_or(BundledCore::NotAgility, BundledCore::Agility)
}

/// Returns `true` when running inside Wine / Proton (detected once via
/// `ntdll.dll!wine_get_version`).
#[cfg(windows)]
fn on_wine() -> bool {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

#[cfg(not(windows))]
fn on_wine() -> bool {
    false
}

/// The Agility SDK version of a `D3D12Core.dll` (its file version is
/// `1.<sdk>.<patch>.0`, e.g. 1.620.2.0): from its `VS_FIXEDFILEINFO`.
fn agility_version(dll: &[u8]) -> Option<u32> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let most = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let (major, minor) = (most >> 16, most & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

/// The version Windows' own runtime exports (System32's `D3D12Core.dll`);
/// asking for it, or less, keeps that runtime. 4 (the first Agility SDK's)
/// where the file is missing or unreadable.
fn os_runtime() -> u32 {
    let system = std::env::var_os("SystemRoot").map(std::path::PathBuf::from).unwrap_or_else(|| r"C:\Windows".into());
    std::fs::read(system.join("System32").join("D3D12Core.dll"))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        // Wine's own exports the name as code, not as the version.
        .filter(|v| (4..10_000).contains(v))
        .unwrap_or(4)
}

/// The `D3D12SDKVersion` a `D3D12Core.dll` exports (a PE32+ data export).
fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(dll.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(dll.get(at..at + 4)?.try_into().ok()?));
    let pe = u32_at(0x3c)? as usize;
    (dll.get(pe..pe + 4)? == b"PE\0\0").then_some(())?;
    let sections = usize::from(u16_at(pe + 6)?);
    let optional = pe + 24;
    let table = optional + usize::from(u16_at(pe + 20)?);
    // PE32+ only: the export directory is the first data directory, at 112.
    (u16_at(optional)? == 0x20b).then_some(())?;
    let offset = |rva: u32| -> Option<usize> {
        (0..sections).find_map(|i| {
            let s = table + i * 40;
            let (size, va, raw_size, raw) = (u32_at(s + 8)?, u32_at(s + 12)?, u32_at(s + 16)?, u32_at(s + 20)?);
            (va <= rva && rva < va + size.max(raw_size)).then(|| (rva - va + raw) as usize)
        })
    };
    let exports = offset(u32_at(optional + 112)?)?;
    // NumberOfNames, AddressOfFunctions, AddressOfNames, AddressOfNameOrdinals.
    let count = u32_at(exports + 24)? as usize;
    let functions_at = offset(u32_at(exports + 28)?)?;
    let names_at = offset(u32_at(exports + 32)?)?;
    let ordinals_at = offset(u32_at(exports + 36)?)?;
    (0..count).find_map(|i| {
        let name = offset(u32_at(names_at + 4 * i)?)?;
        if dll.get(name..name + 16)? != b"D3D12SDKVersion\0" {
            return None;
        }
        let ordinal = usize::from(u16_at(ordinals_at + 2 * i)?);
        u32_at(offset(u32_at(functions_at + 4 * ordinal)?)?)
    })
}

/// A pointer to a constant string, as the export is declared in C
/// (`const char*`).
#[repr(transparent)]
pub struct Path(*const u8);
// SAFETY: it points to a constant.
unsafe impl Sync for Path {}

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: Path = Path(c".\\D3D12\\".as_ptr().cast());

#[cfg(test)]
mod tests {
    use super::*;

    /// A file version `1.<sdk>.2.0` as `VS_FIXEDFILEINFO` holds it.
    fn fixed(major: u32, minor: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; 32];
        bytes.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&((major << 16) | minor).to_le_bytes());
        bytes.extend_from_slice(&0x0002_0000_u32.to_le_bytes());
        bytes
    }

    #[test]
    fn agility_runtimes_are_read_by_their_file_version() {
        assert_eq!(agility_version(&fixed(1, 620)), Some(620));
        assert_eq!(agility_version(&fixed(1, 614)), Some(614));
    }

    #[test]
    fn a_system_file_version_is_no_agility_runtime() {
        assert_eq!(agility_version(&fixed(10, 0)), None);
        assert_eq!(agility_version(b"no version here"), None);
    }

    #[test]
    fn a_file_that_is_no_pe_exports_no_version() {
        assert_eq!(exported_sdk_version(&[0u8; 256]), None);
        assert_eq!(exported_sdk_version(b"MZ"), None);
    }

    fn no_core_probe() -> BundledCore {
        panic!("should not probe D3D12\\D3D12Core.dll")
    }

    fn no_os_probe() -> u32 {
        panic!("should not probe System32\\D3D12Core.dll")
    }

    #[test]
    fn wine_defaults_to_os_runtime_even_when_agility_dll_is_present() {
        assert_eq!(
            pick_sdk_version(true, None, || BundledCore::Agility(620), || 4),
            Some((4, "Wine / Proton"))
        );
        assert_eq!(
            pick_sdk_version(true, None, || BundledCore::Agility(614), || 4),
            Some((4, "Wine / Proton"))
        );
        for env_raw in [None, Some(""), Some("   "), Some("auto")] {
            assert_eq!(
                pick_sdk_version(true, env_raw, no_core_probe, || 4),
                Some((4, "Wine / Proton")),
                "{env_raw:?}"
            );
        }
    }

    #[test]
    fn wine_honors_explicit_agility_opt_in() {
        for opt_in in ["1", "on", "true", "agility", " 1 ", " ON ", "True", "AGILITY"] {
            assert_eq!(
                pick_sdk_version(true, Some(opt_in), || BundledCore::Agility(620), no_os_probe),
                None,
                "{opt_in:?}"
            );
            assert_eq!(
                pick_sdk_version(true, Some(opt_in), || BundledCore::Agility(614), no_os_probe),
                Some((614, "the version of D3D12\\D3D12Core.dll")),
                "{opt_in:?}"
            );
        }
        assert_eq!(
            pick_sdk_version(true, Some("1"), || BundledCore::Missing, || 4),
            Some((4, "no D3D12\\D3D12Core.dll beside larp.exe"))
        );
        assert_eq!(
            pick_sdk_version(true, Some("1"), || BundledCore::NotAgility, || 4),
            Some((4, "D3D12\\D3D12Core.dll is no Agility SDK runtime"))
        );
    }

    #[test]
    fn wine_explicit_opt_out_picks_os_runtime() {
        for opt_out in ["0", "off", "system", " 0 ", " OFF ", "System"] {
            assert_eq!(
                pick_sdk_version(true, Some(opt_out), no_core_probe, || 4),
                Some((4, "LARP_AGILITY=0")),
                "{opt_out:?}"
            );
        }
    }

    #[test]
    fn native_windows_defaults_to_bundled_agility_sdk() {
        assert_eq!(
            pick_sdk_version(false, None, || BundledCore::Agility(620), no_os_probe),
            None
        );
        assert_eq!(
            pick_sdk_version(false, None, || BundledCore::Agility(614), no_os_probe),
            Some((614, "the version of D3D12\\D3D12Core.dll"))
        );
        assert_eq!(
            pick_sdk_version(false, None, || BundledCore::Missing, || 610),
            Some((610, "no D3D12\\D3D12Core.dll beside larp.exe"))
        );
        assert_eq!(
            pick_sdk_version(false, None, || BundledCore::NotAgility, || 610),
            Some((610, "D3D12\\D3D12Core.dll is no Agility SDK runtime"))
        );
    }

    #[test]
    fn native_windows_explicit_opt_out_picks_os_runtime() {
        for opt_out in ["0", "off", "system", " 0 ", " OFF ", "System"] {
            assert_eq!(
                pick_sdk_version(false, Some(opt_out), no_core_probe, || 610),
                Some((610, "LARP_AGILITY=0")),
                "{opt_out:?}"
            );
        }
    }
}
