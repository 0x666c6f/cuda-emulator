// SPDX-License-Identifier: Apache-2.0
// check.py supplies the pinned Rust definitions and input builders in a temporary directory.
use std::io::{BufWriter, Write};

type Dev = u64;
type TokenId = u32;
type Position = u64;
include!("inputs.rs");

struct Tape {
    input: BufWriter<std::fs::File>,
    answer: BufWriter<std::fs::File>,
}

impl Tape {
    fn header(&mut self, words: [u32; 4]) {
        for word in words {
            self.input.write_all(&word.to_le_bytes()).unwrap();
        }
    }

    fn weights(&mut self, logits: &[f32], t: f32, best: f32) {
        self.header([0, logits.len() as u32, t.to_bits(), best.to_bits()]);
        self.input.write_all(&f32_bytes(logits)).unwrap();
        let m = best / t;
        if logits.len() != 6 {
            assert_eq!(weight(logits[0], t, m), 1.0);
        }
        for &x in logits {
            let w = if logits.len() == 6 { exp64(x as f64) } else { weight(x, t, m) };
            self.answer.write_all(&w.to_le_bytes()).unwrap();
        }
    }

    // Only the full-logit, non-coupled chain in reference/k14.rs.
    // The Rust backend returns an error for invalid parameters. For those six
    // cases use the explicit test contract (token 1 and NUMERIC_FAULT).
    fn sample(&mut self, c: Case, fault: bool) -> (Vec<u32>, SpkStepCtl) {
        assert!(c.cands.is_none() && c.records.is_none());
        assert_eq!(c.logits.len(), c.rows * c.vocab);
        let mut ctl = c.ctl;
        assert_eq!(ctl.rows as usize, c.rows);
        self.header([c.ops, ctl.rows, c.vocab as u32, c.cap]);
        self.input.write_all(&ctl.to_bytes()).unwrap();
        self.input.write_all(&f32_bytes(&c.logits)).unwrap();
        let limit = if c.cap == 0 { SPK_SV_KEEP_MAX } else { c.cap.min(SPK_SV_KEEP_MAX) };
        ctl.flags_out &= !CTL_SCREEN_OVERFLOW;
        let mut tokens = Vec::new();
        for (r, row) in c.logits.chunks_exact(c.vocab).enumerate() {
            let (id, fits) = if fault {
                assert_eq!(row, [0.0, 2.0, 1.0, 2.0]);
                ctl.flags_out |= CTL_NUMERIC_FAULT;
                let id = (1..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b });
                (id as u32, true)
            } else {
                let candidates = row.iter().enumerate().map(|(i, &v)| (i as u32, v));
                sample_bounded(candidates, &ctl, ctl.position + r as u64 + 1, limit)
            };
            if !fits {
                ctl.flags_out |= CTL_SCREEN_OVERFLOW;
            }
            tokens.push(id);
            self.answer.write_all(&id.to_le_bytes()).unwrap();
        }
        if c.ops & SPK_SV_VERIFY != 0 {
            verify_commit(&mut ctl, &tokens, 9);
        }
        self.answer.write_all(&ctl.to_bytes()).unwrap();
        (tokens, ctl)
    }
}

fn main() {
    let file = |name| BufWriter::new(std::fs::File::create(name).unwrap());
    let mut tape = Tape { input: file("input"), answer: file("answer") };
    make_weights(&mut tape);
    make_faults(&mut tape);
    make_overflow(&mut tape);
    make_greedy(&mut tape);
    tape.input.flush().unwrap();
    tape.answer.flush().unwrap();
}
