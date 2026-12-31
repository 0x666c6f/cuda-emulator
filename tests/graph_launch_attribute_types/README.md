# CUDA 13.5 graph kernel launch-attribute types

The runtime and Runtime graph kernel nodes share one
cudaLaunchAttributeID and one cudaLaunchAttributeValue.
driver_types.h owns these and the cudaKernelNodeAttrID and
cudaKernelNodeAttrValue aliases. The existing typed launch header
uses the same cudaLaunchAttribute record. This change stages the
type dependency. Runtime graph accessors are outside the candidate.

The probe compares the installed package with a local CUDA 13.5
SDK in both include orders for cuda_runtime_api.h and cuda_runtime.h.
It checks the named types and graph aliases, enum values, record
alignment and size, field sizes and offsets, and nested payload
types. A separate SDK-only probe verifies the two graph accessor
function types.

On the tested 64-bit platform the union is 64 bytes with 8-byte
alignment. The record is 72 bytes, with id at offset 0 and val at
offset 8. The control keeps the union at 64 bytes but drops its
pointer-aligned members, reducing alignment to 4. Both comparisons
detect the alignment difference in the union and the record.

The two existing unsupported-attribute tests use the named CUDA
launch-completion event ID now that id is an enum. The emulator
still rejects that attribute. Stream attribute types are outside
this dependency.

## In CTest

sdk.txt has what layout.cpp writes with the headers of CUDA 13.5. CTest compares
the installed package with it in both orders, and needs no SDK. The SDK-only probe
of the two accessors stays with the script below.

## Reproduce

Build the package archives with a local Release configuration and
a CUDA 13.5 SDK available for the host comparison.

    bash tests/graph_launch_attribute_types/installed.sh build-release /usr/local/cuda-13.5
