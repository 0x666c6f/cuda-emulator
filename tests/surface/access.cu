// Compiled unchanged by nvcc and included by the CPU launcher.
#include <cuda_runtime.h>

struct Point { int x, y, z; };

template<class T, cudaSurfaceBoundaryMode mode>
__global__ void store(int kind, cudaSurfaceObject_t s, Point p, T v) {
  switch (kind) {
    case cudaSurfaceType1D: surf1Dwrite(v, s, p.x, mode); break;
    case cudaSurfaceType2D: surf2Dwrite(v, s, p.x, p.y, mode); break;
    case cudaSurfaceType3D: surf3Dwrite(v, s, p.x, p.y, p.z, mode); break;
    case cudaSurfaceType1DLayered: surf1DLayeredwrite(v, s, p.x, p.z, mode); break;
    case cudaSurfaceType2DLayered: surf2DLayeredwrite(v, s, p.x, p.y, p.z, mode); break;
    case cudaSurfaceTypeCubemap: surfCubemapwrite(v, s, p.x, p.y, p.z, mode); break;
    case cudaSurfaceTypeCubemapLayered: surfCubemapLayeredwrite(v, s, p.x, p.y, p.z, mode); break;
  }
}

template<class T, cudaSurfaceBoundaryMode mode>
__global__ void load(int kind, cudaSurfaceObject_t s, Point p, T *out) {
  switch (kind) {
    case cudaSurfaceType1D:
      surf1Dread(out, s, p.x, mode);
      out[1] = surf1Dread<T>(s, p.x, mode);
      break;
    case cudaSurfaceType2D:
      surf2Dread(out, s, p.x, p.y, mode);
      out[1] = surf2Dread<T>(s, p.x, p.y, mode);
      break;
    case cudaSurfaceType3D:
      surf3Dread(out, s, p.x, p.y, p.z, mode);
      out[1] = surf3Dread<T>(s, p.x, p.y, p.z, mode);
      break;
    case cudaSurfaceType1DLayered:
      surf1DLayeredread(out, s, p.x, p.z, mode);
      out[1] = surf1DLayeredread<T>(s, p.x, p.z, mode);
      break;
    case cudaSurfaceType2DLayered:
      surf2DLayeredread(out, s, p.x, p.y, p.z, mode);
      out[1] = surf2DLayeredread<T>(s, p.x, p.y, p.z, mode);
      break;
    case cudaSurfaceTypeCubemap:
      surfCubemapread(out, s, p.x, p.y, p.z, mode);
      out[1] = surfCubemapread<T>(s, p.x, p.y, p.z, mode);
      break;
    case cudaSurfaceTypeCubemapLayered:
      surfCubemapLayeredread(out, s, p.x, p.y, p.z, mode);
      out[1] = surfCubemapLayeredread<T>(s, p.x, p.y, p.z, mode);
      break;
  }
}
