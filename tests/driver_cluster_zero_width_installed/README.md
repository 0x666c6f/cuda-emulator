# Installed Driver cluster occupancy with zero width

Spark A gate 1586 recorded status 912 from both queries for an explicit `0×1×1` cluster. Both outputs retain their sentinel and adjacent guards. The relocated consumer replays the complete three-row trace for `-99` and `1234567`, including two gate 1195 controls. It rejects the former success outputs and zeroing either output on refusal.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^driver_cluster_zero_width_installed$' -V`.
