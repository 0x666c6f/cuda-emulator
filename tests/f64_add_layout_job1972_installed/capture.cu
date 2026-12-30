#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HOST_DEVICE __host__ __device__
#define NO_INLINE __noinline__
#else
#define HOST_DEVICE
#define NO_INLINE __attribute__((noinline))
#endif

template<class T>
using Word = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template<class To, class From>
HOST_DEVICE To bit_copy(From from) {
  static_assert(sizeof(To) == sizeof(From));
  To result;
  memcpy(&result, &from, sizeof(result));
  return result;
}

template<bool Divide, class T>
HOST_DEVICE NO_INLINE Word<T> operate(Word<T> a, Word<T> b) {
  const T x = bit_copy<T>(a);
  const T y = bit_copy<T>(b);
  if constexpr (Divide) return bit_copy<Word<T>>(x / y);
  else return bit_copy<Word<T>>(x + y);
}

template<class T>
struct Pair {
  Word<T> a, b;
};

#ifdef __CUDACC__
void check(cudaError_t result) {
  if (result == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
  std::exit(1);
}

template<bool Divide, class T>
__global__ void kernel(const Pair<T>* inputs, Word<T>* output, unsigned count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if constexpr (!Divide && sizeof(T) == 8) {
#ifdef VOLATILE_LAYOUT
    const volatile Pair<T>* input = inputs + i;
    const T a = bit_copy<T>(input->a);
    const T b = bit_copy<T>(input->b);
#else
    const T a = bit_copy<T>(inputs[i].a);
    const T b = bit_copy<T>(inputs[i].b);
#endif
    T result;
    asm volatile("add.rn.f64 %0, %1, %2;" : "=d"(result) : "d"(a), "d"(b));
    output[i] = bit_copy<Word<T>>(result);
  } else {
    output[i] = operate<Divide, T>(inputs[i].a, inputs[i].b);
  }
}
#endif

template<class T>
std::vector<Word<T>> edges() {
  using W = Word<T>;
  constexpr unsigned mantissa = sizeof(T) == 4 ? 23 : 52;
  constexpr W unit = W(1) << mantissa;
  constexpr W quiet = unit / 2;
  constexpr W inf = (sizeof(T) == 4 ? 255 : 2047) * unit;
  constexpr W sign = W(1) << (sizeof(T) * 8 - 1);
  return {inf, inf | sign, inf | quiet, inf | quiet | sign, inf | quiet | 0x123,
          inf | 0x45, inf | 0x67 | sign, inf | (unit - 1),
          0, sign, 1, sign | 1, bit_copy<W>(T(1)), bit_copy<W>(T(-1)),
          inf - 1, (inf - 1) | sign, bit_copy<W>(T(1.25)), bit_copy<W>(T(-1.25)),
          bit_copy<W>(T(3)), bit_copy<W>(T(-3)), unit, unit | sign, unit - 1, (unit - 1) | sign};
}

template<bool Divide, class T>
void run(FILE* output) {
  const auto values = edges<T>();
  std::vector<Pair<T>> inputs;
  for (const auto a : values)
    for (const auto b : values) inputs.push_back({a, b});
  std::vector<Word<T>> results(inputs.size());
#ifdef __CUDACC__
  Pair<T>* device_inputs = nullptr;
  Word<T>* device_results = nullptr;
  const auto input_bytes = sizeof(Pair<T>) * inputs.size();
  const auto result_bytes = sizeof(Word<T>) * results.size();
  check(cudaMalloc(&device_inputs, input_bytes));
  check(cudaMalloc(&device_results, result_bytes));
  check(cudaMemcpy(device_inputs, inputs.data(), input_bytes, cudaMemcpyHostToDevice));
  kernel<Divide, T><<<(inputs.size() + 127) / 128, 128>>>(device_inputs, device_results, inputs.size());
  check(cudaGetLastError());
  check(cudaMemcpy(results.data(), device_results, result_bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device_results));
  check(cudaFree(device_inputs));
#else
  for (std::size_t i = 0; i < inputs.size(); ++i)
    results[i] = operate<Divide, T>(inputs[i].a, inputs[i].b);
#endif
  const int width = 2 * sizeof(Word<T>);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    std::fprintf(output, "%s %zu %0*llx %0*llx %0*llx\n",
                 Divide ? "div" : "add", sizeof(T) * 8, width,
                 static_cast<unsigned long long>(inputs[i].a), width,
                 static_cast<unsigned long long>(inputs[i].b), width,
                 static_cast<unsigned long long>(results[i]));
  }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  if (!std::strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 2;
  std::fprintf(stderr, "%s sm_%d%d\n", property.name, property.major, property.minor);
#endif
  FILE* output = std::fopen(argv[1], "w");
  if (!output) return 2;
  run<false, float>(output);
  run<true, float>(output);
  run<false, double>(output);
  run<true, double>(output);
  const int failed = std::ferror(output);
  return std::fclose(output) || failed;
}
