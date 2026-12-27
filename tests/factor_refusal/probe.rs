// SPDX-License-Identifier: Apache-2.0
use std::ffi::{c_char, CStr};

type SpkStatus = i32;

#[repr(C)]
pub struct SpkRt {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaunchRecord {
    pub launches: u32,
    pub tpr: u32,
    pub r_spec: u32,
    pub entries: u32,
    pub threads: u32,
    pub factor_bytes: u32,
    pub smem_bytes: u32,
}

mod ffi {
    use super::*;
    extern "C" {
        pub fn reset_guard(mutant: bool) -> *mut SpkRt;
        pub fn guard_calls() -> u32;
        pub fn guard_record(out: *mut LaunchRecord);
        pub fn spk_rt_last_error(rt: *mut SpkRt) -> *const c_char;
        pub fn spk_k_gdp_decode(rt: *mut SpkRt, a: *const SpkGdpDecodeArgs) -> SpkStatus;
    }
}

#[allow(dead_code)]
mod pinned {
    use super::{ffi, CStr, SpkRt, SpkStatus};
    include!("consumer.rs");
}
use pinned::*;

#[repr(align(128))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Line([u8; 128]);

fn observe(mutant: bool, a: &SpkGdpDecodeArgs) -> (u32, Result<(), BackendError>, LaunchRecord) {
    let mut dev = Device {
        rt: unsafe { ffi::reset_guard(mutant) },
    };
    let res = dev.launch_gdp_decode(a);
    let calls = unsafe { ffi::guard_calls() };
    let mut rec = LaunchRecord::default();
    unsafe { ffi::guard_record(&mut rec) };
    (calls, res, rec)
}

fn main() {
    assert_eq!(std::mem::size_of::<SpkGdpDecodeArgs>(), 128);
    assert_eq!(
        (
            G_GEOM.state_bytes(),
            G_GEOM.factor_floats(),
            D_MODEL,
            MAX_WINDOW_ROWS
        ),
        (887_808, 577, 3072, 8)
    );
    assert_eq!(
        GdpGeom {
            heads: 1,
            key_dim: 8,
            value_dim: 8,
            householder: 4
        }
        .factor_floats(),
        65
    );
    assert_eq!(
        GdpGeom {
            heads: 1,
            key_dim: 8,
            value_dim: 8,
            householder: 3
        }
        .factor_floats(),
        49
    );
    assert_eq!(
        GdpGeom {
            heads: 1,
            key_dim: 8,
            value_dim: 14,
            householder: 5
        }
        .factor_floats(),
        111
    );
    assert_eq!(
        GdpGeom {
            heads: 1,
            key_dim: 8,
            value_dim: 8,
            householder: 5
        }
        .factor_floats(),
        81
    );

    let mut guards = [Line([0xA5; 128]); 10];
    let before = guards;
    let ptrs = std::array::from_fn(|i| guards[i].0.as_mut_ptr() as Dev);
    let a = base_args(ptrs);
    let small = SpkGdpDecodeArgs {
        heads: 1,
        key_dim: 8,
        value_dim: 8,
        householder: 4,
        ..a
    };
    let no_launch = LaunchRecord::default();
    let small_mutant_launch = LaunchRecord {
        launches: 1,
        tpr: 0,
        r_spec: 0,
        entries: 1,
        threads: 32,
        factor_bytes: 260,
        smem_bytes: 45_344,
    };

    let consumer_expected: [(&str, bool, Result<(), BackendError>); 4] = [
        (
            "small_65_vs_64",
            false,
            Err(BackendError::Unsupported(
                "K09: K09: a factor record (65 floats) does not fit a head's state (64 floats)"
                    .into(),
            )),
        ),
        (
            "rows_9",
            false,
            Err(BackendError::Unsupported(
                "K09: K09: 9 rows per entry; a window has at most 8".into(),
            )),
        ),
        (
            "rows_0",
            true,
            Err(BackendError::Invalid("K09: K09: empty geometry".into())),
        ),
        (
            "null_ctl",
            true,
            Err(BackendError::Invalid("K09: K09: null buffer".into())),
        ),
    ];

    for mutant in [false, true] {
        let mut idx = 0;
        consumer_refusals(a, |call, invalid| {
            let (name, want_invalid, ref want_res) = consumer_expected[idx];
            idx += 1;
            assert_eq!(invalid, want_invalid, "{name} invalid flag");
            let got = observe(mutant, &call);
            assert!(guards == before, "{name} modified guard memory");
            println!("loop1 mutant={mutant} {name} observed={got:?}");
            if mutant && name == "small_65_vs_64" {
                assert_eq!(got, (1, Ok(()), small_mutant_launch), "{name} mutant");
            } else {
                assert_eq!(got, (1, want_res.clone(), no_launch), "{name}");
            }
        });
        assert_eq!(idx, consumer_expected.len());
    }

    let matrix: [(&str, SpkGdpDecodeArgs, u32, Result<(), BackendError>, LaunchRecord); 11] = [
        (
            "nano_1",
            a,
            1,
            Ok(()),
            LaunchRecord {
                launches: 1,
                tpr: 16,
                r_spec: 1,
                entries: 1,
                threads: 1024,
                factor_bytes: 2320,
                smem_bytes: 65_424,
            },
        ),
        (
            "rows_8",
            SpkGdpDecodeArgs { rows: MAX_WINDOW_ROWS, ..a },
            1,
            Ok(()),
            LaunchRecord {
                launches: 1,
                tpr: 0,
                r_spec: 0,
                entries: 1,
                threads: 1024,
                factor_bytes: 2320,
                smem_bytes: 96_000,
            },
        ),
        (
            "small_nh3_49_vs_64",
            SpkGdpDecodeArgs { householder: 3, ..small },
            1,
            Ok(()),
            LaunchRecord {
                launches: 1,
                tpr: 0,
                r_spec: 0,
                entries: 1,
                threads: 32,
                factor_bytes: 208,
                smem_bytes: 37_456,
            },
        ),
        (
            "small_no_factor",
            SpkGdpDecodeArgs { flags: 0, ..small },
            1,
            Ok(()),
            LaunchRecord {
                launches: 1,
                tpr: 0,
                r_spec: 0,
                entries: 1,
                threads: 32,
                factor_bytes: 260,
                smem_bytes: 43_520,
            },
        ),
        (
            "tight_111_vs_112",
            SpkGdpDecodeArgs {
                heads: 1,
                key_dim: 8,
                value_dim: 14,
                householder: 5,
                ..a
            },
            1,
            Ok(()),
            LaunchRecord {
                launches: 1,
                tpr: 0,
                r_spec: 0,
                entries: 1,
                threads: 32,
                factor_bytes: 448,
                smem_bytes: 54_800,
            },
        ),
        (
            "small_nh5_81_vs_64",
            SpkGdpDecodeArgs { householder: 5, ..small },
            1,
            Err(BackendError::Unsupported(
                "K09: K09: a factor record (81 floats) does not fit a head's state (64 floats)".into(),
            )),
            no_launch,
        ),
        (
            "null_records",
            SpkGdpDecodeArgs { records: 0, ..a },
            1,
            Err(BackendError::Invalid(
                "K09: K09: the CUDA mixer needs the records scratch (heads × rows × record floats)".into(),
            )),
            no_launch,
        ),
        (
            "bad_dim",
            SpkGdpDecodeArgs { key_dim: 24, ..a },
            1,
            Err(BackendError::Unsupported(
                "K09: K09: key dimension 24, value dimension 64 or d_model 3072 is outside what the kernel handles".into(),
            )),
            no_launch,
        ),
        (
            "unaligned_ring",
            SpkGdpDecodeArgs { ring_offset: a.ring_offset + 2, ..a },
            1,
            Err(BackendError::Unsupported(
                "K09: K09: a buffer or the ring offset is not aligned for word loads".into(),
            )),
            no_launch,
        ),
        (
            "over_smem",
            SpkGdpDecodeArgs { rows: 8, d_model: 8192, ..a },
            1,
            Err(BackendError::Unsupported(
                "K09: K09: a head's inputs for 8 rows (218880 bytes) do not fit the shared memory of a block".into(),
            )),
            no_launch,
        ),
        (
            "rust_partial_entries",
            SpkGdpDecodeArgs { rows: 3, entry_rows: 2, ..a },
            0,
            Err(BackendError::Invalid("3 rows are not whole entries of 2".into())),
            no_launch,
        ),
    ];

    for mutant in [false, true] {
        for &(name, ref call, want_calls, ref want_res, want_rec) in &matrix {
            let got = observe(mutant, call);
            assert!(guards == before, "{name} modified guard memory");
            println!("matrix mutant={mutant} {name} observed={got:?}");
            assert_eq!(
                got,
                (want_calls, want_res.clone(), want_rec),
                "{name} mutant={mutant}"
            );
        }

        // Direct C entry-point checks reachable when entry_count is bypassed.
        unsafe {
            let _ = ffi::reset_guard(mutant);
            let s_rt = ffi::spk_k_gdp_decode(std::ptr::null_mut(), &a);
            let mut rec = LaunchRecord::default();
            ffi::guard_record(&mut rec);
            assert_eq!(
                (ffi::guard_calls(), s_rt, rec),
                (1, SPK_E_INVALID, no_launch)
            );

            assert!(guards == before, "null runtime modified guard memory");
            let rt = ffi::reset_guard(mutant);
            let s_args = ffi::spk_k_gdp_decode(rt, std::ptr::null());
            let err_args = CStr::from_ptr(ffi::spk_rt_last_error(rt)).to_str().unwrap();
            ffi::guard_record(&mut rec);
            assert_eq!(
                (ffi::guard_calls(), s_args, err_args, rec),
                (1, SPK_E_INVALID, "K09: null arguments", no_launch)
            );

            assert!(guards == before, "null arguments modified guard memory");
            let rt = ffi::reset_guard(mutant);
            let partial = SpkGdpDecodeArgs {
                rows: 3,
                entry_rows: 2,
                ..a
            };
            let s_part = ffi::spk_k_gdp_decode(rt, &partial);
            let err_part = CStr::from_ptr(ffi::spk_rt_last_error(rt)).to_str().unwrap();
            ffi::guard_record(&mut rec);
            assert_eq!(
                (ffi::guard_calls(), s_part, err_part, rec),
                (
                    1,
                    SPK_E_INVALID,
                    "K09: 3 rows are not whole entries of 2",
                    no_launch
                )
            );
            println!("ffi mutant={mutant} null_rt={s_rt} null_args={s_args} partial_entries={s_part} launches=0");
        }
        assert!(guards == before, "direct FFI checks modified guard memory");
    }

    println!("PASS: 4 consumer refusals, 5 valid boundaries, 9 host-prefix controls matched; only small_65_vs_64 flipped on weak_guard");
}
