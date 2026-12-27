// SPDX-License-Identifier: Apache-2.0
// Generate ordered (input, scalar result) records. No emulator code linked here.
use std::io::{BufWriter, Write};
type Dev = u64;
type TokenId = u32;
type Position = u64;
type BackendError = ();
include!("inputs.rs");

struct Tape(BufWriter<std::fs::File>);

impl Tape {
    // Chain-only memory plumbing for reference/k14.rs:31-90, ring_entries = 9.
    fn sample(&mut self, c: &Case) -> (Vec<u32>, SpkStepCtl) {
        let mut ctl = c.ctl;
        assert_eq!(ctl.rows as usize, c.rows);
        assert_eq!(ctl.draft_records, 0);
        let mut input = Vec::new();
        for word in [c.ops, ctl.rows, c.vocab as u32, c.cap] {
            input.extend(word.to_le_bytes());
        }
        if let Some((_, _, counts)) = &c.cands {
            ctl.cand_count[..c.rows].copy_from_slice(counts);
        } else {
            ctl.flags_out &= !CTL_SCREEN_OVERFLOW;
        }
        input.extend(ctl.to_bytes());
        input.extend(f32_bytes(&c.logits));
        if let Some((ids, logits, _)) = &c.cands {
            for id in ids { input.extend(id.to_le_bytes()); }
            input.extend(f32_bytes(logits));
        }
        let records = c.records.as_ref().map(|bytes| {
            assert_ne!(c.ops & SPK_SV_COUPLED, 0);
            input.extend(bytes);
            ctl.draft_records = 1; // logical slot base
            let at = Records::current(&ctl).unwrap();
            let rec = Records::read(at, ctl.k_drafts as usize, |p, out| {
                let start = (p - 1) as usize;
                out.copy_from_slice(&bytes[start..start + out.len()]);
                Ok(())
            }).unwrap();
            ctl.draft_records = 0;
            rec
        });
        let mut tokens = Vec::new();
        let mut weights = Vec::new();
        for r in 0..c.rows {
            let row: Vec<(u32, f32)> = if let Some((ids, scores, counts)) = &c.cands {
                let start = r * c.cap as usize;
                (start..start + counts[r] as usize).map(|i| (ids[i], scores[i])).collect()
            } else {
                (0..c.vocab).map(|i| (i as u32, c.logits[r * c.vocab + i])).collect()
            };
            let at = ctl.position + r as u64 + 1;
            let (id, fits) = match records.as_ref().and_then(|rec| rec.vouched(&ctl, r)) {
                Some(d) => coupled_bounded(row.iter().copied(), &ctl, at, SPK_SV_KEEP_MAX, d),
                None => sample_bounded(row.iter().copied(), &ctl, at, SPK_SV_KEEP_MAX),
            };
            if !fits { ctl.flags_out |= CTL_SCREEN_OVERFLOW; }
            tokens.push(id);
            if ctl.temperature > 0.0 {
                let m = best_of(row.iter().copied()).unwrap().1 / ctl.temperature;
                for (_, l) in row { weights.extend(weight(l, ctl.temperature, m).to_le_bytes()); }
            }
        }
        if c.ops & SPK_SV_VERIFY != 0 { verify_commit(&mut ctl, &tokens, 9); }
        let mut answer = Vec::new();
        for id in &tokens { answer.extend(id.to_le_bytes()); }
        answer.extend(ctl.to_bytes());
        answer.extend(weights);
        for b in [&input, &answer] { self.0.write_all(&(b.len() as u32).to_le_bytes()).unwrap(); }
        self.0.write_all(&input).unwrap();
        self.0.write_all(&answer).unwrap();
        (tokens, ctl)
    }
}

fn main() {
    for (name, make) in [("candidates", candidates as fn(&mut Tape)), ("full", full), ("drafts", drafts)] {
        let mut tape = Tape(BufWriter::new(std::fs::File::create(name).unwrap()));
        make(&mut tape);
        tape.0.flush().unwrap();
    }
}
