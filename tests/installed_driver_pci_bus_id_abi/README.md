# PCI bus ID functions of the installed package

The CTest test `installed_driver_pci_bus_id_abi` holds `cuDeviceGetByPCIBusId` and `cuDeviceGetPCIBusId` of the installed package to CUDA 13.5. It installs the package of the build, moves it, and compiles `probe.c` against it as C11 and as C++17, with `cuda.h` and `cuda_runtime_api.h` in both orders. Nothing is linked or run, and no Driver function is called.

- **Signatures:** the ones written in the probe compile, and the same with swapped arguments are refused with one message for each function.
- **Comparison:** the types as the compiler names them, the names that the linker looks for, and the sizes of `CUresult` and `CUdevice` are equal to `cuda-13.5.txt`, line for line. The installed libraries define both names.
- **CUDA headers:** where a CUDA 13.5 toolkit is installed, both parts also run against its headers, so a wrong record is seen there. The last line of the output says whether they ran.

`cuda-13.5.txt` is what the CUDA 13.5 headers give with GCC 13. When it differs, the test prints the difference.

`len` and `dev` of `cuDeviceGetPCIBusId` are both `int`: exchanged in the header, they are not seen here. `tests/runtime_api` calls both functions.

By hand, with the headers in another folder:

```sh
python3 -IB tests/installed_driver_pci_bus_id_abi/check.py g++ nm cmake BUILD Release CUDA_INCLUDE
```
