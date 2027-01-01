# Installed Driver stream attribute copy with different priorities

The unchanged Spark A gate 1800 caller copies attributes between two live streams in the same context. The destination starts at SPIN and priority -2 and takes the source's YIELD policy and priority -1. The source and all policy and priority guards stay intact. The relocated consumer compares all eight rows in both default-stream modes.
