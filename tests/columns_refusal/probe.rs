// SPDX-License-Identifier: Apache-2.0
use std::ffi::{c_char, c_void, CStr};

include!("consumer.rs");

mod ffi {
    use super::*;
    extern "C" {
        pub fn reset_guard(mutant: bool) -> *mut c_void;
        pub fn guard_calls() -> u32;
        pub fn guard_error() -> *const c_char;
        pub fn spk_rt_w2_columns(
            rt: *mut c_void,
            weight: *const SpkWeight,
            image: *mut c_void,
            room: u64,
            out: *mut SpkColumnsStats,
        ) -> i32;
    }
}

type BackendError = i32;
struct Backend {
    rt: *mut c_void,
}

impl Backend {
    fn check(&self, status: i32, _: &str) -> Result<(), BackendError> {
        match status {
            0 => Ok(()),
            code => Err(code),
        }
    }
}

#[repr(align(128))]
struct Line([u8; 128]);

fn main() {
    // Only the addresses enter the guards. No tensor, scratch or kernel access.
    let mut dev = Line([0; 128]);
    let mut image = Line([0; 128]);
    let columns = SpkWeight {
        dev: dev.0.as_mut_ptr() as Dev,
        bytes: (EXPERTS * 2 * W2) as u64,
        format: TensorFormat::Mxfp4 as u32,
        n: N_MID as u32,
        k: K_LAT as u32,
        stride_bytes: (2 * W2) as u64,
        aux: SPK_AUX_W2_COLUMNS,
        ..Default::default()
    };
    assert_eq!(W2, 1_671_168);
    assert_eq!(columns.bytes, 40_108_032);

    let skip = (0, Ok(None), "");
    let admit = (1, Ok(Some(SpkColumnsStats::default())), "");
    let short = (
        1,
        Err(4),
        "spk_rt_w2_columns: the image has room for no expert",
    );
    let expected = [
        ("W25Q2", skip),
        ("Mxfp4S2", skip),
        ("64x64", skip),
        (
            "reordered",
            (
                1,
                Err(4),
                "spk_rt_w2_columns: not MXFP4 experts [4096, 768] by row",
            ),
        ),
        (
            "dev+64",
            (
                1,
                Err(4),
                "spk_rt_w2_columns: experts and image must be line-aligned",
            ),
        ),
        ("W2-1", short),
        ("W2", admit),
        ("W2-2", short),
    ];

    for mutant in [false, true] {
        let mut index = 0;
        cases(columns, |weight, room| {
            let (name, want) = expected[index];
            index += 1;
            // Single-threaded. Read the static diagnostic before the next reset.
            let mut backend = Backend {
                rt: unsafe { ffi::reset_guard(mutant) },
            };
            let result = backend.w2_columns(&weight, image.0.as_mut_ptr() as Dev, room as u64);
            let calls = unsafe { ffi::guard_calls() };
            let error = unsafe { CStr::from_ptr(ffi::guard_error()) }
                .to_str()
                .unwrap();
            let got = (calls, result, error);
            println!("mutant={mutant} {name} room={room} observed={got:?}");
            if mutant && name == "W2-1" {
                assert_ne!(got, want);
                assert_eq!(got, admit);
            } else {
                assert_eq!(got, want, "{name}");
            }
        });
        assert_eq!(index, expected.len());
    }
    println!("PASS: eight controls matched, only W2-1 detected the weakened bound");
}
