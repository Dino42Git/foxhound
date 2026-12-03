//! `VICTORY_WAVE_WIDE_REFUSED=all`: a console wave64 compute program that no other form
//! translates for a host of 32-lane waves takes the wave-wide branches as a last resort,
//! instead of being refused (its dispatches dropped every frame). Lowering only, on any
//! platform; the run on a host GPU, compared with the console, is in `wave64_tests`.

use super::{HostShader, WideRefused, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

/// One console wave of 64 threads (the thread index in v0), 4 root constants in s0..s3 and a
/// raw UAV's descriptor in s[8:11], 512 bytes of LDS.
///
/// Lane t goes round a per-lane loop (t >> 4) + 1 times: it writes its sum to LDS and adds that
/// of lane t ^ 63 (in the other host wave of its console wave). Then, in `if (t < s0)`, it does
/// so once more: LDS read and written in one lane-branch region, which is what every program
/// still refused on NVIDIA has (the census of one title: 17 of 233 wave64 compute programs).
/// The branch also sets a scalar the code after it reads, so its skip is not left out
/// ([`ir::without_skips`]) and no other form keeps the LDS accesses in code every lane runs.
/// Last, each lane adds that scalar and lane 63's sum and stores its own at dword t.
pub(super) fn lds_branch_program() -> NativeProgram {
    one_wave_program(&[
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half, same wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xBE86_0380, // s_mov_b32 s6, 0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xBF88_0007, // s_cbranch_execz restore
        0xBE86_0381, // s_mov_b32 s6, 1: a scalar the code after the branch sees
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0xBEFE_040E, // restore: s_mov_b64 exec, s[14:15]
        0x4A04_0406, // v_add_nc_u32 v2, s6, v2: 1 in every lane if some lane took the branch
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ])
}

/// `words` as a console wave64 compute program of one wave (64 threads, the thread index in
/// v0), 4 root constants in s0..s3, a raw UAV's table in s4 (its descriptor loaded into
/// s[8:11] by the program), 512 bytes of LDS.
pub(super) fn one_wave_program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 15, // 5 user SGPRs (s0..s4), 512 bytes of LDS
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// What the console stores for [`lds_branch_program`]: one wave of 64 lanes in step, each
/// step's LDS writes before its reads. (For the run on a host GPU, in `wave64_tests`.)
#[cfg(windows)]
pub(super) fn lds_branch_console(s0: u32) -> Vec<u32> {
    let mut sum: Vec<u32> = (0..64u32).map(|t| s0.wrapping_add(t)).collect();
    let mut lds = [0u32; 64];
    let mut step = |on: &[u32], sum: &mut [u32]| {
        for &t in on {
            lds[t as usize] = sum[t as usize];
        }
        for &t in on {
            sum[t as usize] = sum[t as usize].wrapping_add(lds[(t ^ 63) as usize]);
        }
    };
    for round in 0..4 {
        let on: Vec<u32> = (0..64).filter(|t| round < (t >> 4) + 1).collect();
        step(&on, &mut sum);
    }
    let on: Vec<u32> = (0..64).filter(|&t| t < s0).collect();
    step(&on, &mut sum);
    // s6: 1 once some lane took the branch (the console skips it, and its scalar code, only
    // when none does)
    let s6 = u32::from(!on.is_empty());
    for x in &mut sum {
        *x = x.wrapping_add(s6);
    }
    let last = sum[63];
    sum.iter().map(|x| x.wrapping_add(last)).collect()
}

/// [`emit`](super::emit) of `native` for a host of 32-lane waves, with
/// `VICTORY_WAVE_WIDE_REFUSED` as `mode`.
pub(super) fn emitted_with(
    native: &NativeProgram,
    mode: WideRefused,
) -> Result<HostShader, ShaderError> {
    // (switches read from the environment that change this translation: with one set, the test
    // would check another form than its own, as `VICTORY_WAVE_WIDE=1` left in a shell does)
    let set: Vec<String> = std::env::vars()
        .map(|(k, _)| k)
        .filter(|k| {
            [
                "VICTORY_WAVE_",
                "VICTORY_GROUP_SYNC",
                "VICTORY_LDS_",
                "VICTORY_MEET_",
                "VICTORY_LOOPS_",
            ]
            .iter()
            .any(|p| k.starts_with(p))
                // (it only tells why)
                && k != "VICTORY_WAVE_WHY"
        })
        .collect();
    assert!(
        set.is_empty(),
        "unset {set:?} (they change the translation this test checks)"
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("empty container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = super::TEST_WIDE_REFUSED.replace(Some(mode));
    let r = super::emit(&c, native, &p, &st, &io, &res);
    super::TEST_WIDE_REFUSED.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    r
}

#[test]
fn the_switch_reads_off_named_and_all() {
    let of = |v: Option<&str>| WideRefused::of(v.map(std::ffi::OsStr::new));
    assert_eq!(of(None), WideRefused::Named);
    assert_eq!(of(Some("1")), WideRefused::Named);
    assert_eq!(of(Some("0")), WideRefused::Off);
    assert_eq!(of(Some("all")), WideRefused::All);
    assert_eq!(of(Some(" ALL ")), WideRefused::All);
}

/// Refused as before unless the switch says `all`; then translated for waves of 32.
#[test]
fn a_program_no_other_form_translates_takes_the_wave_wide_branches_with_all() {
    let native = lds_branch_program();
    for mode in [WideRefused::Off, WideRefused::Named] {
        match emitted_with(&native, mode) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(
                    what, "no wave32 lowering for this wave64 program",
                    "{mode:?}"
                );
            }
            other => panic!("{mode:?}: refused as before, not {:?}", other.map(|_| ())),
        }
    }
    let shader = emitted_with(&native, WideRefused::All).expect("the wave-wide form");
    assert_eq!(shader.stage, HwStage::Cs);
    assert!(!shader.dxil.is_empty());
}

/// A program another form already translates is not changed by `all`.
#[test]
fn a_program_that_translates_keeps_its_form_with_all() {
    // the same program without the branch: the loop's exchange needs no group barrier in a
    // lane branch, and the host-loop form translates it
    let mut native = lds_branch_program();
    let mut words: Vec<u32> = native
        .code
        .chunks(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let start = words
        .iter()
        .position(|&w| w == 0xBE86_0380)
        .expect("the branch");
    words.drain(start..start + 13);
    native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let named = emitted_with(&native, WideRefused::Named).expect("translates as it is");
    let all = emitted_with(&native, WideRefused::All).expect("translates with all");
    assert_eq!(named.dxil, all.dxil, "the same translation");
}

/// A loop of one block whose closing branch each host wave takes for itself: with
/// [`lower::with_loop_regions`] (the `all` path) its block is in that branch's own lane region,
/// so the branch is one to take wave-wide around LDS there, and both host waves go round as
/// often as the console wave and meet in step. Before, the block counted as run by every lane
/// and its LDS accesses got barriers each host wave reached a different number of times (on an
/// RTX the first host wave then read 0 for a lane of the other).
#[test]
fn a_loop_each_host_wave_takes_for_itself_is_widened_with_loop_regions() {
    let native = lds_branch_program();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let host = lower::loop_branches(&p, &st);
    assert_eq!(host.len(), 1, "the loop's closing branch");
    let latch = *host.iter().next().expect("latch");
    let st = structure::structure_wide_host(&p, &std::collections::HashSet::new(), &host)
        .expect("structure");
    assert_eq!(
        lower::branches_around(&st, &[latch]),
        Some(vec![]),
        "as before"
    );
    assert_eq!(
        lower::with_loop_regions(|| lower::branches_around(&st, &[latch])),
        Some(vec![latch])
    );
}
