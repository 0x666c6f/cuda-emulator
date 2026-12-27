# K08 prefill dispatch and failed queue cleanup

From the emulator root, run `python3 -IB tests/k08_prefill_dispatch/check.py /path/to/sparkplug`.
Use Sparkplug daa208b9142bcdd594e85aae89a371ba24d63e94, Python 3 and g++ with C++17 on
little-endian Linux. The compiler sees only host slices, headers and the recorder.
To keep the traces, set K08_RECORDS to a new directory. The optional
`--predictions` argument prints the Python predictions without compiling.

The consumer test at experts.rs:414 compares the actual h, y and out bytes.
This fixture checks just the host decisions preceding them. Both activation
distributions have identical launch metadata. Use each distinct combination
of six row counts, two clamps and two record offsets once. Plain MXFP4,
12 experts, top 10, 4096 x 768, flags zero and chunk_rows equal to rows.
At +0 expect two prefill stages. At +8 expect two general stages with NB=4.
Both finish with reduction. The synthetic runtime has 48 SMs.
The consumer's launchers.rs also checks selected kernel names.

For eight additional calls inject a launch error after W1 or W2 at 49 rows,
clamp 11 and offset 0. Cross both lanes with both capture states.
Both paths stop immediately. Outside capture expect SPK_E_CUDA (1)
and clear exactly two 128-byte queues on the chosen stream. In capture
expect SPK_E_CAPTURE (5) with no clear. The queue image starts at byte 128
in a 1024-byte buffer filled with 0xa5. It includes a 256-byte ring and
128-byte guards on both ends. This tests cleanup decisions on dirty
queues, not device execution or successful handover between passes.

The checker pins upstream files, takes the host functions from
k06_experts.cu and k08_prefill.cu, and uses the real expert_stages
and ClampP. The production spk_launched and spk_fail from shim/rt.cpp
read a simulated one-shot error. Kernel tags replace bodies. Only
pointer alignment and metadata matter for the tiny input placeholders. The adapter elides
setting the CUDA attribute. The S2 selector is stubbed for plain MXFP4.
The memset recorder updates host bytes synchronously. The stream tag
describes cleanup only. Launch stream and input pointers are unchecked.
Only the weight pointer moves. No errors are injected on the general
path, at reduction or at attribute setup.

Each record is 48 little-endian words then the whole buffer. Six words
give status, launch count, clear count, destination offset, length and
stream tag. Three slots of 14 words carry launch tags, grid, threads,
shared bytes and stage parameters. Unused words are zero. The Python
oracle uses fixed geometry and a table of stage sizes. Frozen digests
also cover the three changed launchers. Weakening alignment to eight
misroutes 12 calls. A short clear leaves 128 bytes dirty on four calls.
Clearing during capture wrongly erases 256 bytes on four other calls.

No Rust backend, device, arithmetic, asynchronous ordering, CI or
full-row coverage is established here.
