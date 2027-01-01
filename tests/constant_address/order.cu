// SPDX-License-Identifier: Apache-2.0
// Where nvcc 13.5 puts __constant__ variables of nested namespaces: check.py has the order that is in its PTX.
namespace a { __constant__ int a1=1; namespace b { __constant__ int b1=1; namespace c { __constant__ int c1=1; } __constant__ int b2=1; } __constant__ int a2=1; namespace d { __constant__ int d1=1; } }
__constant__ int g1=1;
namespace { __constant__ int u1=1; namespace e { __constant__ int e1=1; } __constant__ int u2=1; }
namespace a { __constant__ int a3=1; namespace f { __constant__ int f1=1; } namespace b { __constant__ int b3=1; } }
namespace z::y { __constant__ int y1=1; } namespace z { __constant__ int z1=1; }
extern "C" { __constant__ int x1=1; }
inline namespace v { __constant__ int v1=1; }
__constant__ int g2=1;
#ifndef CUDA_EMU_NVCC  // or nvcc leaves out what no kernel uses
__global__ void k(const int*i, long* o){ const void*p[]={&a::a1,&a::b::b1,&a::b::c::c1,&a::b::b2,&a::a2,&a::d::d1,&g1,&u1,&e::e1,&u2,&a::a3,&a::f::f1,&a::b::b3,&z::y::y1,&z::z1,&x1,&v1,&g2}; o[0]=(long)p[*i]; }
#endif
