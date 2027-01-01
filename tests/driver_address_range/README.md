# Address range of pinned host allocations

On GB10, `cuMemGetAddressRange` accepts an interior device alias obtained from
`cuMemHostGetDevicePointer` for `cuMemHostAlloc` memory. The range identifies
the original allocation and gives its full size. The old CPU implementation
returned 500 and cleared both outputs for that alias. Device allocation
endpoints, optional outputs, ordinary host pointers, null and freed addresses
are controls. The probe records neither physical nor virtual addresses.

Spark A gpuq job 1328 compiled the probe with CUDA 13.5 for sm_121a, then
compared two captures byte for byte. `gb10.txt` contains the 401 raw output
bytes. The installed CTest links the unchanged probe against a relocated CPU
package and compares it to the full trace.
