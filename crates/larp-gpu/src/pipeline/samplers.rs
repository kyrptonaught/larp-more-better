//! Static samplers given to NVIDIA's driver in one order in every run.
//!
//! The driver gives each distinct static sampler a place in a table of the
//! device's when a root signature with it is made, first come first served,
//! and a compiled pipeline holds its samplers' places. So does its cached
//! blob (`super::blobs`), and the driver takes the blob in a later run
//! whatever the places are then: the pipeline samples through other samplers,
//! with no error. The pipeline workers' order differs from run to run, so a
//! first start was right and the next ones showed blocky shadows and dark
//! skin.
//!
//! Measured on an RTX 5080, driver 617.42: a compute pipeline loaded from its
//! blob read 0.800 for 0.500 with one to thirty other samplers made before
//! its own, and 0.500 with its samplers made first in a fixed order.
//!
//! Under Wine (vkd3d-proton) a sampler takes its place when the first
//! pipeline that samples through it is compiled, and the driver compiles a
//! blob made with other places again: no wrong sampler, but the whole compile
//! at every start, since a blob the host took is not written again. Measured
//! on an RTX 5070 Ti, driver 620.85, GE-Proton11-16: twelve compute pipelines
//! came from their blobs in 35 ms with the places they were made with, and in
//! 2472 ms (2467 ms with no blob) with four samplers made before them.
//!
//! So the title's samplers ([`TITLE`]) are made right after the device, in
//! the table's order, and kept ([`prime`]): each in a root signature on
//! Windows, in a compute pipeline of its own under Wine ([`Method`]). The
//! places are part of a blob's name ([`places`]): blobs written before this
//! are not read.
//!
//! Deterministic static sampler order across native D3D12 and Wine (GPL-3.0-or-later).

use std::sync::{Mutex, OnceLock};

use larp_shader::emit::{SamplerWords as Words, StaticSampler, TITLE_SAMPLERS as TITLE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};

/// Distinct 16x-promoted forms of the anisotropic entries in [`TITLE`]
/// (`TITLE[10]`, `TITLE[14]`, `TITLE[16]`/`TITLE[17]`, `TITLE[18]`), primed
/// immediately after [`TITLE`] at places `27..31` only when
/// `LARP_ANISO_16` is latched for this run. Assigning separate places isolates
/// promoted blobs (affected pipelines recompile once on
/// first run, then hit cache with zero per-run fallback). Append only.
const TITLE_ANISO16: [Words; 4] = [
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x10, 0x1, 0x0, 0x0, 0x41400000],
];

fn seeded_at(place: usize, seeded_len: usize) -> Option<&'static Words> {
    if place >= seeded_len {
        return None;
    }
    TITLE.get(place).or_else(|| place.checked_sub(TITLE.len()).and_then(|i| TITLE_ANISO16.get(i)))
}

/// How the driver is given a sampler for it to take its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Method {
    /// In a root signature (native Windows).
    RootSignature,
    /// In a compute pipeline that samples through it (Wine).
    Pipeline,
}

/// What the samplers were made in: kept, so that the driver keeps the places.
#[derive(Default)]
struct Kept {
    roots: Vec<ID3D12RootSignature>,
    pipelines: Vec<ID3D12PipelineState>,
}

impl Kept {
    /// Gives the driver `w` by `method`.
    fn make(&mut self, device: &ID3D12Device, w: &Words, method: Method) -> windows::core::Result<()> {
        match method {
            Method::RootSignature => self.roots.push(root_with(device, w)?),
            Method::Pipeline => {
                let (root, pipeline) = pipeline_with(device, w)?;
                self.roots.push(root);
                self.pipelines.push(pipeline);
            }
        }
        Ok(())
    }
}

/// The samplers made, by place.
struct Made {
    method: Method,
    samplers: Vec<Words>,
    seeded_len: usize,
    kept: Kept,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

/// Set by [`prime`] where the order matters (NVIDIA).
static MADE: OnceLock<Mutex<Made>> = OnceLock::new();

pub(crate) fn parse_aniso16(value: Option<&str>) -> bool {
    value.is_none_or(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

pub(crate) fn aniso16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_aniso16(std::env::var("LARP_ANISO_16").ok().as_deref()))
}

pub(super) fn seed_samplers(prime_aniso16: bool) -> Vec<Words> {
    if prime_aniso16 {
        TITLE.iter().chain(&TITLE_ANISO16).copied().collect()
    } else {
        TITLE.to_vec()
    }
}

/// Makes the title's samplers in their order. Called right after the device
/// is made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    if !nvidia(device) {
        return;
    }
    let method = if crate::host::on_wine() { Method::Pipeline } else { Method::RootSignature };
    let began = std::time::Instant::now();
    let seeded = seed_samplers(aniso16_enabled());
    let seeded_len = seeded.len();
    let mut kept = Kept::default();
    for w in &seeded {
        if let Err(e) = kept.make(device, w, method) {
            if method == Method::Pipeline {
                // Places of another order only cost compiles there: blobs
                // are named without them.
                tracing::warn!(error = %e, sampler = ?w, "static samplers: one was refused, their order is not kept this run");
                return;
            }
            // The places after it would be off: [`places`] then names
            // every blob for this run alone.
            tracing::warn!(error = %e, sampler = ?w, "static samplers: one was refused, pipelines with any are not kept");
            let _ = MADE.set(Mutex::new(Made { method, samplers: Vec::new(), seeded_len: 0, kept }));
            return;
        }
    }
    tracing::info!(
        samplers = seeded_len,
        ?method,
        ms = began.elapsed().as_millis() as u64,
        "static samplers: made first, in a fixed order (NVIDIA)"
    );
    let _ = MADE.set(Mutex::new(Made { method, samplers: seeded, seeded_len, kept }));
}

/// The name's bytes for `samplers` ([`places`]) and whether they hold this
/// run's own number.
pub(super) fn places_in(
    method: Method,
    made: &mut Vec<Words>,
    seeded_len: usize,
    samplers: &[StaticSampler],
    mut on_new: impl FnMut(&Words),
) -> (Vec<u8>, bool) {
    let mut name = b"sampler places".to_vec();
    let mut run_own = false;
    for s in samplers {
        let w = words(s);
        let place = made.iter().position(|m| *m == w).unwrap_or_else(|| {
            on_new(&w);
            made.push(w);
            made.len() - 1
        });
        name.extend((place as u32).to_le_bytes());
        if seeded_at(place, seeded_len) != Some(&w) {
            match method {
                Method::RootSignature => {
                    name.extend(run().to_le_bytes());
                    run_own = true;
                }
                // At worst another run gave the place to another sampler and
                // the driver compiles the blob again.
                Method::Pipeline => name.extend(w.iter().flat_map(|v| v.to_le_bytes())),
            }
        }
    }
    (name, run_own)
}

/// What the name of a blob takes besides its root signature: the places of
/// its samplers. Empty without samplers and where the order does not matter.
/// For a sampler not in the primed seed table the place is this run's own, and
/// so is the name: a later run never reads the blob. (Under Wine, where a wrong
/// place only costs a compile, the name takes the sampler itself instead: a
/// later run reads the blob, and the driver takes it as it is if it gave the
/// sampler the same place.) Call before the root signature is made.
pub(crate) fn places(device: &ID3D12Device, samplers: &[StaticSampler]) -> Vec<u8> {
    let Some(made) = MADE.get().filter(|_| !samplers.is_empty()) else {
        return Vec::new();
    };
    let mut made = made.lock().unwrap_or_else(|e| e.into_inner());
    let Made { method, samplers: made_samplers, seeded_len, kept } = &mut *made;
    let (method, seeded_len) = (*method, *seeded_len);
    let (name, run_own) = places_in(method, made_samplers, seeded_len, samplers, |w| {
        match method {
            Method::RootSignature => {
                tracing::warn!(sampler = ?w, "static samplers: one not in the list, its pipelines are compiled at every start");
            }
            Method::Pipeline => tracing::info!(sampler = ?w, "static samplers: one not in the list, made after it"),
        }
        if let Err(e) = kept.make(device, w, method) {
            tracing::warn!(error = %e, "static samplers: refused");
        }
    });
    if run_own {
        RUN_OWN.set(true);
    }
    name
}

thread_local! {
    /// A name [`places`] made on this thread since [`take_run_own`] holds
    /// this run's own number.
    static RUN_OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a name [`places`] made on this thread since the last call holds
/// this run's own number: its blob is never read in a later run, which must
/// not pass the pipeline over for it (`super::manifest`).
pub(crate) fn take_run_own() -> bool {
    RUN_OWN.replace(false)
}

/// What [`places`] puts in this run's names, for the identity of the
/// pipelines' warm manifest (`super::manifest`): nothing where the order does
/// not matter, the places of [`TITLE`] when [`prime`] made it whole, or this
/// run's own places when it refused one.
pub(crate) fn identity() -> &'static [u8] {
    let Some(made) = MADE.get() else {
        return b"unordered";
    };
    let made = made.lock().unwrap_or_else(|e| e.into_inner());
    if made.seeded_len < TITLE.len() || !made.samplers.starts_with(&TITLE) {
        b"this run's places"
    } else if made.seeded_len > TITLE.len() {
        b"title places aniso16"
    } else {
        b"title places"
    }
}

/// [`identity`] where the order is kept under Wine: pipelines made there
/// before it was have blobs of other names.
pub(crate) fn identity_under_wine() -> Option<&'static [u8]> {
    let made = MADE.get()?.lock().unwrap_or_else(|e| e.into_inner());
    let under_wine = made.method == Method::Pipeline;
    drop(made);
    under_wine.then(identity)
}

/// A number of this run's own.
fn run() -> u128 {
    static RUN: OnceLock<u128> = OnceLock::new();
    *RUN.get_or_init(|| std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos()) ^ u128::from(std::process::id()) << 96)
}

fn nvidia(device: &ID3D12Device) -> bool {
    // SAFETY: plain calls on live objects.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| d.VendorId == 0x10de)
    }
}

fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// `w` as the host is given it, at `s0`, seen by every stage.
fn sampler_desc(w: &Words) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A root signature with the one static sampler `w` and `params`.
fn root_of(device: &ID3D12Device, w: &Words, params: &[D3D12_ROOT_PARAMETER]) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = sampler_desc(w);
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        ..Default::default()
    };
    // SAFETY: the description points at `sampler` and `params`, which live
    // through the call; the blob is read before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// A root signature with the one static sampler `w`.
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    root_of(device, w, &[])
}

/// [`pipeline_with`]'s shaders: one samples through `s0`, the other compares
/// through it (a sampler with a comparison filter). Each writes what it read,
/// so that the compiler keeps the sampler.
const SAMPLE: &str = "Texture2D<float4> t : register(t0); RWByteAddressBuffer o : register(u0); SamplerState s : register(s0);
[numthreads(1, 1, 1)] void main() { o.Store(0, asuint(t.SampleLevel(s, 0.5, 0).x)); }";
const COMPARE: &str = "Texture2D<float> t : register(t0); RWByteAddressBuffer o : register(u0); SamplerComparisonState s : register(s0);
[numthreads(1, 1, 1)] void main() { o.Store(0, asuint(t.SampleCmpLevelZero(s, 0.5, 0.5))); }";

/// [`SAMPLE`] or [`COMPARE`], compiled once.
fn sampling_code(compare: bool) -> windows::core::Result<&'static [u8]> {
    static CODE: [OnceLock<windows::core::Result<Vec<u8>>>; 2] = [const { OnceLock::new() }; 2];
    CODE[usize::from(compare)]
        .get_or_init(|| {
            let source = if compare { COMPARE } else { SAMPLE };
            crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        })
        .as_deref()
        .map_err(Clone::clone)
}

/// A compute pipeline that samples through the one static sampler `w`, and
/// its root signature. Never run.
fn pipeline_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    // The filter's reduction type (bits 7 and 8): 1 is a comparison.
    compute(device, w, sampling_code((w[0] >> 7) & 3 == 1)?, &[])
}

/// A compute pipeline of `code`, which reads `t0` through the static sampler
/// `w` and writes `u0`, from its cached `blob` if there is one.
fn compute(
    device: &ID3D12Device,
    w: &Words,
    code: &[u8],
    blob: &[u8],
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root = root_of(device, w, &params)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: borrowed without a reference of its own; `root` outlives the call.
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        CachedPSO: match blob {
            [] => D3D12_CACHED_PIPELINE_STATE::default(),
            _ => D3D12_CACHED_PIPELINE_STATE { pCachedBlob: blob.as_ptr().cast(), CachedBlobSizeInBytes: blob.len() },
        },
        ..Default::default()
    };
    // SAFETY: the description points at locals, `code` and `blob`, which live through the call.
    let pipeline = unsafe { device.CreateComputePipelineState(&desc) }?;
    Ok((root, pipeline))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(w: &Words) -> StaticSampler {
        StaticSampler {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            mip_lod_bias: f32::from_bits(w[4]),
            max_anisotropy: w[5],
            comparison: w[6],
            border: w[7],
            min_lod: f32::from_bits(w[8]),
            max_lod: f32::from_bits(w[9]),
        }
    }

    const SAMPLERS_RS_TITLE: [Words; 27] = [
        [0x15, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x0, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x14, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x95, 0x4, 0x4, 0x3, 0x0, 0x1, 0x4, 0x2, 0x0, 0x41400000],
        [0x15, 0x4, 0x4, 0x3, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
        [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x0, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x95, 0x3, 0x3, 0x3, 0x0, 0x1, 0x4, 0x0, 0x0, 0x41400000],
        [0x14, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x55, 0x1, 0x1, 0x1, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
        [0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x55, 0x4, 0x4, 0x4, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
        [0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x55, 0x3, 0x3, 0x3, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
        [0x55, 0x3, 0x3, 0x3, 0x0, 0x8, 0x1, 0x0, 0x0, 0x41400000],
        [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x2, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
        [0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x15, 0x2, 0x2, 0x2, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        [0x00, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    ];

    #[test]
    fn the_shared_title_is_the_one_samplers_rs_primed() {
        assert_eq!(TITLE.len(), 27);
        assert_eq!(TITLE, SAMPLERS_RS_TITLE);
        for (i, title) in TITLE.iter().enumerate() {
            let sampler = StaticSampler::from_d3d12_words(title);
            assert_eq!(words(&sampler), *title, "TITLE[{i}]");
            assert_eq!(sampler.d3d12_words(), *title, "TITLE[{i}]");
            assert_eq!(sampler.title_index(), Some(i as u32), "TITLE[{i}]");
        }
    }

    #[test]
    fn the_titles_samplers_are_distinct() {
        let all: Vec<_> = TITLE.iter().chain(&TITLE_ANISO16).collect();
        let distinct: std::collections::HashSet<_> = all.iter().copied().collect();
        assert_eq!(distinct.len(), all.len());
    }

    #[test]
    fn new_title_samplers_have_stable_places_before_aniso16() {
        let new_samplers = [
            [0x15, 0x2, 0x2, 0x2, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
            [0x00, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
        ];
        for (aniso16, expected_len) in [(false, 27), (true, 31)] {
            let mut made = seed_samplers(aniso16);
            assert_eq!(made.len(), expected_len);
            let samplers = new_samplers.each_ref().map(sampler);
            let (suffix, run_own) =
                places_in(Method::RootSignature, &mut made, expected_len, &samplers, |_| panic!("unexpected new sampler"));
            assert_eq!(suffix, [b"sampler places".as_slice(), &25u32.to_le_bytes(), &26u32.to_le_bytes()].concat());
            assert!(!run_own);
            assert_eq!(seeded_at(25, expected_len), Some(&new_samplers[0]));
            assert_eq!(seeded_at(26, expected_len), Some(&new_samplers[1]));
            for (place, sampler) in (27..31).zip(&TITLE_ANISO16) {
                assert_eq!(seeded_at(place, expected_len), aniso16.then_some(sampler));
            }
        }
    }

    #[test]
    fn unprimed_title_aniso16_keeps_title_slots_and_marks_16x_run_own() {
        let mut made = seed_samplers(false);
        let seeded_len = made.len();
        assert_eq!(seeded_len, TITLE.len());
        assert_eq!(made.len(), 27);
        assert_eq!(seed_samplers(true).len(), TITLE.len() + TITLE_ANISO16.len());

        for (i, w) in TITLE.iter().enumerate() {
            for method in [Method::RootSignature, Method::Pipeline] {
                let (name, run_own) =
                    places_in(method, &mut made, seeded_len, &[sampler(w)], |_| panic!("unexpected new sampler"));
                assert_eq!(name, [b"sampler places".as_slice(), &(i as u32).to_le_bytes()].concat());
                assert!(!run_own);
            }
        }

        let mut added = 0usize;
        let (prom_places, prom_run_own) =
            places_in(Method::RootSignature, &mut made, seeded_len, &[sampler(&TITLE_ANISO16[0])], |_| added += 1);
        assert_eq!(added, 1);
        assert!(prom_run_own, "unprimed 16x sampler at slot 27 must carry run() suffix");
        assert_eq!(prom_places.len(), 14 + 4 + 16);
        assert_eq!(made.len(), TITLE.len() + 1);
    }

    #[test]
    fn under_wine_an_unlisted_sampler_is_named_by_its_place_and_itself() {
        let unlisted = |bias: f32| {
            let mut w = TITLE[0];
            w[4] = bias.to_bits();
            sampler(&w)
        };
        let (a, b) = (unlisted(0.25), unlisted(0.5));
        let run = |order: &[StaticSampler]| {
            let mut made = seed_samplers(true);
            let seeded_len = made.len();
            order
                .iter()
                .map(|s| {
                    let (name, run_own) = places_in(Method::Pipeline, &mut made, seeded_len, std::slice::from_ref(s), |_| {});
                    assert!(!run_own, "a later run may read its blob");
                    name
                })
                .collect::<Vec<_>>()
        };
        let one = run(&[a, b]);
        // The same places in another run: the same names. Other places, or
        // another sampler at the place: others.
        assert_eq!(run(&[a, b]), one);
        assert_ne!(one[0], one[1]);
        let other = run(&[b, a]);
        assert_ne!(other[0], one[0]);
        assert_ne!(other[1], one[0]);
        assert_ne!(other[0], one[1]);
    }

    /// Needs an NVIDIA card under Wine: pipelines come from the blobs of an
    /// earlier run although this one's workers met the samplers in another
    /// order.
    #[test]
    #[ignore = "needs an NVIDIA card"]
    fn blobs_are_taken_whatever_order_the_workers_met_the_samplers_in() {
        const DIR: &str = "LARP_TEST_SAMPLER_BLOBS";
        const SALT: &str = "LARP_TEST_SAMPLER_SALT";
        // A shader the driver takes long to compile, through `TITLE[i]`. The
        // salt makes it new to the driver's own disk cache, which would answer
        // for the blobs.
        let source = |i: usize, salt: &str| {
            format!(
                "Texture2D<float4> t : register(t0); RWByteAddressBuffer o : register(u0); SamplerState s : register(s0);
                [numthreads(8, 8, 1)] void main(uint3 d : SV_DispatchThreadID) {{
                    float4 a = float4(d.xyz, {i}.5) + {salt}.0;
                    [unroll] for (int k = 0; k < 160; k++) {{
                        a = t.SampleLevel(s, a.xy * 0.01 + k, 0) * sin(a.yzwx + k * {i}.25) + cos(a.zwxy * k);
                        if (a.x > k * 0.5) a += exp2(a.w) * sqrt(abs(a.y));
                    }}
                    o.Store4(d.x * 16, asuint(a));
                }}"
            )
        };
        if let Some(dir) = std::env::var_os(DIR).map(std::path::PathBuf::from) {
            let salt = std::env::var(SALT).unwrap();
            let device = &crate::host::host().expect("a device").device;
            let later = dir.join("0.blob").exists();
            // Kept to the end: the driver gives a released sampler's place away.
            let mut kept = Vec::new();
            if later {
                for w in TITLE[20..].iter().rev() {
                    kept.push(pipeline_with(device, w).expect("a worker's pipeline"));
                }
            }
            let mut spent = std::time::Duration::ZERO;
            for i in 0..4 {
                let code = crate::host::compile(&source(i, &salt), windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
                let file = dir.join(format!("{i}.blob"));
                let blob = std::fs::read(&file).unwrap_or_default();
                let began = std::time::Instant::now();
                let (root, pipeline) = compute(device, &TITLE[i], &code, &blob).unwrap();
                spent += began.elapsed();
                if !later {
                    // SAFETY: a live pipeline; the blob's bytes are read before it is released.
                    unsafe {
                        let blob = pipeline.GetCachedBlob().unwrap();
                        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                        std::fs::write(&file, bytes).unwrap();
                    }
                }
                kept.push((root, pipeline));
            }
            std::fs::write(dir.join(if later { "later" } else { "first" }), spent.as_micros().to_string()).unwrap();
            return;
        }
        if !crate::host::on_wine() || !nvidia(&crate::host::host().expect("a device").device) {
            eprintln!("not NVIDIA under Wine; skipped");
            return;
        }
        // Small enough for a shader's float to hold it whole.
        let salt = (std::time::UNIX_EPOCH.elapsed().unwrap().as_micros() & 0xff_ffff).to_string();
        let dir = std::env::temp_dir().join(format!("larp-sampler-blobs-{salt}"));
        std::fs::create_dir_all(&dir).unwrap();
        let [first, later] = ["first", "later"].map(|run| {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "--ignored", "--nocapture"])
                .arg("pipeline::samplers::tests::blobs_are_taken_whatever_order_the_workers_met_the_samplers_in")
                .env(DIR, &dir)
                .env(SALT, &salt)
                // As in play: a blob holds what the driver compiled.
                .env("VKD3D_CONFIG", "pipeline_library_app_cache")
                .status()
                .unwrap();
            assert!(status.success(), "{run}");
            std::fs::read_to_string(dir.join(run)).unwrap().parse::<u64>().unwrap()
        });
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("four pipelines: compiled in {first} us, from their blobs in {later} us");
        assert!(later * 4 < first, "the driver compiled the blobs again: {later} us, {first} us at first");
    }

    /// Needs an NVIDIA card: every listed sampler is accepted and has its
    /// index as its place; one not listed gets a name of this run's own, or
    /// under Wine one that holds the sampler.
    #[test]
    #[ignore = "needs an NVIDIA card"]
    fn places_are_the_lists() {
        let device = &crate::host::host().expect("a device").device;
        if !nvidia(device) {
            assert_eq!(identity(), b"unordered");
            eprintln!("not NVIDIA, static samplers are not primed; skipped");
            return;
        }
        let wine = crate::host::on_wine();
        let primed: &[u8] = if aniso16_enabled() { b"title places aniso16" } else { b"title places" };
        assert_eq!(identity(), primed);
        assert_eq!(identity_under_wine(), wine.then_some(primed));
        let _ = take_run_own();
        for (i, w) in TITLE.iter().enumerate() {
            let name = places(device, &[sampler(w)]);
            assert_eq!(name, [b"sampler places".as_slice(), &(i as u32).to_le_bytes()].concat());
            assert!(!take_run_own(), "a listed sampler's place is every run's");
        }
        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let name = places(device, &[sampler(&other)]);
        assert_eq!(name.len(), 14 + 4 + if wine { 40 } else { 16 });
        assert_eq!(take_run_own(), !wine, "one not listed has this run's own, but under Wine");
        assert!(!take_run_own(), "taken");
        assert_eq!(name, places(device, &[sampler(&other)]));
        assert_eq!(take_run_own(), !wine);
        assert!(places(device, &[]).is_empty());
        assert!(!take_run_own());
        // Samplers made past the list leave the identity as it was.
        assert_eq!(identity(), primed);
    }
}
