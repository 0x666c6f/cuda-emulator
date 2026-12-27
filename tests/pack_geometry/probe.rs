// SPDX-License-Identifier: Apache-2.0
// check.py fills the three source slots from verified Sparkplug bytes.
use std::cell::RefCell;
use std::ffi::c_void;

// CONSTANTS
type Dev = u64;
type BackendError = &'static str;

// Distinct local tags, no dependency on the numeric device ABI.
enum TensorFormat {
    Mxfp4,
    W25Q2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SpkWeight {
    dev: Dev,
    format: u32,
    n: u32,
    k: u32,
}

#[derive(Debug, Default, PartialEq)]
struct SpkS2Stats(bool);

type Call = (SpkWeight, Dev, u32);

mod ffi {
    use super::*;

    // Matches the unsafe call site. Never dereference a device address.
    pub unsafe fn spk_rt_s2_pack(
        calls: &RefCell<Vec<Call>>,
        experts: &SpkWeight,
        image: *mut c_void,
        install: u32,
        stats: &mut SpkS2Stats,
    ) -> i32 {
        calls.borrow_mut().push((*experts, image as Dev, install));
        stats.0 = true;
        0
    }
}

struct Device<'a> {
    rt: &'a RefCell<Vec<Call>>,
}

impl Device<'_> {
    fn check(&self, status: i32, name: &'static str) -> Result<(), BackendError> {
        assert_eq!((status, name), (0, "spk_rt_s2_pack"));
        Ok(())
    }

    // METHODS
}

type Pack<'a> =
    fn(&mut Device<'a>, &SpkWeight, Dev, bool) -> Result<Option<SpkS2Stats>, BackendError>;

fn main() {
    let mut plane = vec![0xa5u8; PLANE + 128];
    let image = plane[64..].as_mut_ptr() as Dev;
    let before = plane.clone();
    let w = SpkWeight {
        dev: image,
        format: TensorFormat::Mxfp4 as u32,
        n: N_MID as u32,
        k: K_LAT as u32,
    };
    let [format, small] = original_cases!(w);
    let cases = [
        ("W25Q2", format),
        ("64x64", small),
        ("wrong_n", SpkWeight { n: 64, ..w }),
        ("wrong_k", SpkWeight { k: 64, ..w }),
        ("valid", w),
    ];
    // Each bit predicts one call and Some(true), in the order above, low bit first.
    let variants: [(&str, Pack<'_>, u8); 5] = [
        ("s2_pack", Device::s2_pack, 0b10000),
        ("skip_format", Device::skip_format, 0b10001),
        ("skip_n", Device::skip_n, 0b10100),
        ("skip_k", Device::skip_k, 0b11000),
        ("either_dimension", Device::either_dimension, 0b11100),
    ];
    let log = RefCell::new(Vec::new());
    let mut device = Device { rt: &log };
    for (name, pack, prediction) in variants {
        for (i, (case, weight)) in cases.iter().enumerate() {
            log.borrow_mut().clear();
            let original = *weight;
            let result = pack(&mut device, weight, image, true).unwrap();
            let calls = log.borrow();
            let called = prediction & (1 << i) != 0;
            assert_eq!(result, called.then_some(SpkS2Stats(true)), "{name}/{case}");
            assert_eq!(calls.len(), usize::from(called), "{name}/{case}");
            if called {
                assert_eq!(calls[0], (original, image, 1), "{name}/{case}");
            }
            assert_eq!(*weight, original);
            assert!(plane == before, "{name}/{case} changed scratch or guards");
            println!("{name}/{case} {result:?} calls={} unchanged", calls.len());
        }
    }
}
