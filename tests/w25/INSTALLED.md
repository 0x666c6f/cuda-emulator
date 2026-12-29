# Installed W25 contraction replay

The standalone consumer exercises the merged `emu::w25::group` helper
and the two W25 projections using the retained two-seed GB10 capture.
It includes 6,133 retained EX2 and RCP lookup records for the activation.
The complete normalization path is outside this fixture.

Each installed replay checks 27,648 routed FP16 hidden words and 6,912
FP32 output words against the captured default, explicit fused, and
explicit separate modes. The independent integer reference separately
checks 10,752 group and partition outputs for finite FP16 inputs. It
also verifies inputs whose scales make the two rounding modes agree.

The control substitutes separate rounding for the fused default path.
This changes 9 hidden words and 1,340 final words while the explicitly
separate output still matches its captured frame. The runner also sends
the substituted result through the nominal verifier and requires it to
fail with the fused/default mismatch diagnostic.

Run with a little-endian Linux CPU, GCC, CMake, Make, Python 3 and ripgrep.
Use a package containing the W25 helper merged in #195 and fresh build
directories for the consumers.

```sh
bash replay-installed.sh /path/to/debug-install Debug ./consumer-debug
bash replay-installed.sh /path/to/release-install Release ./consumer-release
```

The runner checks that the compiler resolves `w25.h` from the requested
package and links the simulator from that package. No source checkout,
CUDA toolkit, or GPU is required.
