# Aligned shared CTA b128 replay

GB10 job 3561 captured three identical repetitions of five cases. All launches and synchronizations returned CUDA success. The packed records are little-endian `<10Q6I` and preserve both halves of each guard, initial slot, acquired value and final slot, with payload, completion, shared provenance and alignment residue.

The relocated package replays the solo acquire, solo release, two-warp handoff and generic CTA handoff with ascending, descending and seeded warp orders. Truncating the translated explicit store operand reproduces the captured fault record exactly. Only the acquired and final high halves change. The fixture covers the aligned `ld.acquire.cta.shared::cta.b128` and `st.release.cta.shared::cta.b128` pair.
