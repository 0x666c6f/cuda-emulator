# Installed Runtime invalid device selection

The GB10 Runtime parity sample already records the result of selecting
ordinal 0, refusing ordinal 1 on a one-device system, and reading the
selected device. This fixture projects those four fields directly from
the retained JSON and replays the calls against a relocated install.
An additional CPU check reads the selected device before the refusal.

The wrong-state control changes only the reported post-refusal ordinal
to 1, leaving all three statuses as observed. The comparison must reject
that change. No Runtime production code is changed.

Run device_selection_invalid_installed with CUDA_EMULATOR_FIXTURES=ON,
or run installed.sh BUILD CONFIG NEW_EVIDENCE_DIRECTORY. The fixture
requires no CUDA SDK or GPU at replay time.
