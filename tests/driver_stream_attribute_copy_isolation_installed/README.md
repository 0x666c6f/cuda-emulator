# Installed Driver stream attribute copy isolation

The unchanged Spark A gate 1769 caller copies a synchronization policy between two live streams in one context. The destination changes from SPIN to YIELD. Resetting the destination to SPIN leaves the source at YIELD. The relocated consumer compares all ten rows, including both guard words on every read, in both default-stream modes.
