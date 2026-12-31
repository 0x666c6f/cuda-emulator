#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using Word = unsigned long long;
struct Pair {
  Word left, right;
};

__global__ void capture(const Pair* input, Word* output, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
#ifdef VOLATILE_LAYOUT
  const volatile Pair* row = input + i;
  const Word left = row->left;
  const Word right = row->right;
#else
  const Pair row = input[i];
  const Word left = row.left;
  const Word right = row.right;
#endif
  const double a = __longlong_as_double(left);
  const double b = __longlong_as_double(right);
  double result;
  asm volatile("div.rn.f64 %0, %1, %2;" : "=d"(result) : "d"(a), "d"(b));
  output[i] = __double_as_longlong(result);
}

void check(cudaError_t result) {
  if (result == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
  std::exit(1);
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  if (std::string(property.name).find("GB10") == std::string::npos ||
      property.major != 12 || property.minor != 1) return 2;
  std::ifstream input(argv[1]);
  std::vector<Pair> operands(576);
  for (auto& pair : operands) {
    if (!(input >> std::hex >> pair.left >> pair.right)) return 2;
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  std::vector<Word> words(operands.size());
  Pair* device_inputs = nullptr;
  Word* device_words = nullptr;
  const auto input_bytes = sizeof(Pair) * operands.size();
  const auto output_bytes = sizeof(Word) * words.size();
  check(cudaMalloc(&device_inputs, input_bytes));
  check(cudaMalloc(&device_words, output_bytes));
  check(cudaMemcpy(device_inputs, operands.data(), input_bytes, cudaMemcpyHostToDevice));
  capture<<<(operands.size() + 127) / 128, 128>>>(device_inputs, device_words, operands.size());
  check(cudaGetLastError());
  check(cudaMemcpy(words.data(), device_words, output_bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device_inputs));
  check(cudaFree(device_words));
  FILE* output = std::fopen(argv[2], "w");
  if (!output) return 2;
  for (std::size_t i = 0; i < operands.size(); ++i)
    std::fprintf(output, "div 64 %016llx %016llx %016llx\n", operands[i].left, operands[i].right, words[i]);
  const int failed = std::ferror(output);
  return std::fclose(output) || failed;
}
