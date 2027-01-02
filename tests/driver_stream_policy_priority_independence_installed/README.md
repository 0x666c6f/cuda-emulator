# Installed Driver stream policy and priority independence

The unchanged Spark A gate 1784 caller switches the synchronization policy of each of two live streams in turn. Each switch affects only the intended stream, and the two priorities remain -1 and -2. The relocated consumer compares all eleven rows, including both policy guards and both priority guards on every paired read, in both default-stream modes.
