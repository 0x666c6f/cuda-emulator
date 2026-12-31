# Basic host launch ABI replay

The standalone consumer builds against the relocated emulator package and
compares its const-kernel-pointer ABI with CUDA 13.5. The default-stream build
selects cudaLaunchKernel. Defining CUDA_API_PER_THREAD_DEFAULT_STREAM selects
cudaLaunchKernel_ptsz. The ABI checks link against libcudart without running
CUDA or requiring a GPU.

The SDK ABI erases kernel parameter types. This candidate obtains them from
the typed overload in launch_ex.h or from a scoped typed binding at the
calling thread. An unbound function pointer returns cudaErrorInvalidDeviceFunction.
The scheduler invokes whole warps along X synchronously and delivers arguments
by value. Nondefault stream scheduling, cluster launches, and the public
dynamic shared-memory opt-in API are outside this candidate.

The golden file contains the 26 retained basic and attribute records from
Spark A GB10 job 156. The replay compares 18 launch rows verbatim and checks
that four other CUDA-valid shapes return cudaErrorNotSupported on the CPU
scheduler with no writes. Those are single and partial warps and two
multidimensional blocks. The two setter records and the two launch records
after opt-in are outside the replay. The status, peek, consuming read, cleared
slot, and device synchronization are compared as separate fields. Last-error
operations use the existing internal runtime slot functions.

The ordered dispatch checks all 32 lanes and both output guards. The controls
swap two same-type arguments, replace one status in the replay, or compile
with the wrong mutable kernel-pointer signature.

Run the fixture with bash tests/basic_launch_public/installed.sh BUILD CONFIG SDK. Omit SDK to run the emulator checks only, as CTest does.
