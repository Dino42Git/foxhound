//! Probes (debugging only, not for merging): which part of the `VICTORY_WAVE_WIDE_REFUSED=all`
//! test program runs differently on a host GPU than the console. Each probe is a one-wave
//! (64-thread) program translated for 32-lane waves, run for several s0 and compared with the
//! console lane for lane; every case is printed, then the probe fails if one differed.
//!
//! `cargo test -p victory-shader --lib --locked wide_probe -- --nocapture --test-threads=1`

use super::host::{Dispatch, Host, Root, View};
use super::wide_refused_tests::{emitted_with, one_wave_program};
use super::{HostShader, WideRefused, validator};
use crate::native::{NativeProgram, RootType};

const HEAD: [u32; 6] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
    125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0x3A06_00BF, // v_xor_b32 v3, 63, v0
    0x3406_0682, // v_lshlrev_b32 v3, 2, v3
];
const START: u32 = 0x4A04_0000; // v_add_nc_u32 v2, s0, v0
const LOOP: [u32; 14] = [
    0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
    0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7
    0x7E0A_0280, // v_mov_b32 v5, 0
    0xBE8E_047E, // s_mov_b64 s[14:15], exec
    0xD834_0000,
    0x0000_0201, // loop: ds_write_b32 v1, v2
    0xD8D8_0000,
    0x0400_0003, // ds_read_b32 v4, v3
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x4A04_0902, // v_add_nc_u32 v2, v2, v4
    0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
    0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5
    0xBF89_FFF7, // s_cbranch_execnz loop
    0xBEFE_040E, // s_mov_b64 exec, s[14:15]
];
/// `if (t < s0) { s6 = 1; v2 += 1 }`, no LDS
const BRANCH_PLAIN: [u32; 7] = [
    0xBE86_0380, // s_mov_b32 s6, 0
    0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
    0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
    0xBF88_0002, // s_cbranch_execz restore
    0xBE86_0381, // s_mov_b32 s6, 1
    0x4A04_0481, // v_add_nc_u32 v2, 1, v2
    0xBEFE_040E, // restore: s_mov_b64 exec, s[14:15]
];
/// `if (t < s0) { s6 = 1; lds[t] = v2; v2 += lds[t ^ 63] }`
const BRANCH_LDS: [u32; 13] = [
    0xBE86_0380, // s_mov_b32 s6, 0
    0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
    0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
    0xBF88_0007, // s_cbranch_execz restore
    0xBE86_0381, // s_mov_b32 s6, 1
    0xD834_0000,
    0x0000_0201, // ds_write_b32 v1, v2
    0xD8D8_0000,
    0x0400_0003, // ds_read_b32 v4, v3
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x4A04_0902, // v_add_nc_u32 v2, v2, v4
    0xBEFE_040E, // restore: s_mov_b64 exec, s[14:15]
    0x4A04_0406, // v_add_nc_u32 v2, s6, v2
];
const ADD_S6: u32 = 0x4A04_0406; // v_add_nc_u32 v2, s6, v2
const TAIL: [u32; 6] = [
    0xD760_0007,
    0x0001_7F02, // v_readlane_b32 s7, v2, 63
    0x4A04_0407, // v_add_nc_u32 v2, s7, v2
    0xE070_1000,
    0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    0xBF81_0000, // s_endpgm
];

fn program(parts: &[&[u32]]) -> NativeProgram {
    let words: Vec<u32> = parts.iter().flat_map(|p| p.iter().copied()).collect();
    one_wave_program(&words)
}

/// The console, in step: `parts` named as above.
fn console(s0: u32, looped: bool, branch: Option<bool>) -> Vec<u32> {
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
    if looped {
        for round in 0..4 {
            let on: Vec<u32> = (0..64).filter(|t| round < (t >> 4) + 1).collect();
            step(&on, &mut sum);
        }
    }
    if let Some(with_lds) = branch {
        let on: Vec<u32> = (0..64).filter(|&t| t < s0).collect();
        if with_lds {
            step(&on, &mut sum);
        } else {
            for &t in &on {
                sum[t as usize] = sum[t as usize].wrapping_add(1);
            }
        }
        let s6 = u32::from(!on.is_empty());
        for x in &mut sum {
            *x = x.wrapping_add(s6);
        }
    }
    let last = sum[63];
    sum.iter().map(|x| x.wrapping_add(last)).collect()
}

fn run(name: &str, native: &NativeProgram, expect: impl Fn(u32) -> Vec<u32>) {
    let shader: HostShader = match emitted_with(native, WideRefused::All) {
        Ok(s) => s,
        Err(e) => panic!("{name}: not translated: {e:?}"),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("PROBE {name}: no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("{name}: pipeline: {e}"));
    let mut wrong = 0;
    for s0 in [0u32, 1, 31, 32, 40, 64, 0xFFFF_FF00] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        // three runs of each: a race shows as runs that differ
        for run in 0..3 {
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud.clone()))],
                        views: &[View::RawUav(64)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{name}: dispatch: {e}"));
            let want = expect(s0);
            let got = &out[0][..64];
            if got == &want[..] {
                eprintln!("PROBE {name} s0={s0:#x} run {run}: ok");
            } else {
                wrong += 1;
                let diff: Vec<String> = (0..64)
                    .filter(|&t| got[t] != want[t])
                    .map(|t| format!("{t}:{}/{}", got[t], want[t]))
                    .collect();
                eprintln!(
                    "PROBE {name} s0={s0:#x} run {run}: WRONG in {} lanes (lane:got/want) {}",
                    diff.len(),
                    diff.iter().take(12).cloned().collect::<Vec<_>>().join(" ")
                );
            }
        }
    }
    assert_eq!(wrong, 0, "{name}: {wrong} runs differ from the console");
}

#[test]
fn wide_probe_a_lane_read_only() {
    run("A lane read", &program(&[&HEAD, &[START], &TAIL]), |s0| {
        console(s0, false, None)
    });
}

#[test]
fn wide_probe_b_branch_without_lds() {
    run(
        "B branch without LDS",
        &program(&[&HEAD, &[START], &BRANCH_PLAIN, &[ADD_S6], &TAIL]),
        |s0| console(s0, false, Some(false)),
    );
}

#[test]
fn wide_probe_c_loop_without_branch() {
    run("C loop", &program(&[&HEAD, &[START], &LOOP, &TAIL]), |s0| {
        console(s0, true, None)
    });
}

#[test]
fn wide_probe_d_branch_with_lds() {
    run(
        "D branch with LDS",
        &program(&[&HEAD, &[START], &BRANCH_LDS, &TAIL]),
        |s0| console(s0, false, Some(true)),
    );
}

#[test]
fn wide_probe_e_loop_then_branch_with_lds() {
    run(
        "E loop then branch with LDS (the test program)",
        &program(&[&HEAD, &[START], &LOOP, &BRANCH_LDS, &TAIL]),
        |s0| console(s0, true, Some(true)),
    );
}
