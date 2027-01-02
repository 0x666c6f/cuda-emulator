# Installed Driver stream attribute with another context current

The unchanged Spark A gate 1749 caller queries a live stream with a different context current. Both sentinel runs must return success and the owner stream's YIELD policy, with both guards intact. The current context's own stream returns SPIN. A relocated consumer compares all rows in legacy and per-thread default-stream modes.
