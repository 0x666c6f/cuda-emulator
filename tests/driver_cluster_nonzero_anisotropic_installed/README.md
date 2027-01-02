# Installed Driver occupancy for nonzero Y and Z cluster dimensions

The unchanged gate 1644 caller verifies both queries for 1×2×1 and 1×1×2. Both should return success, with potential size 8 and maximum active count 48. The replay covers both default-stream modes, two sentinels, surrounding guards and the two infeasible shared-memory controls. It rejects a wrong active count on either axis and a fault in any guard.

A second matrix from gate 1654 checks nonzero shapes with 1 to 12 cluster blocks, one- and two-block residency per SM, and feasible and infeasible dynamic shared-memory requests.
