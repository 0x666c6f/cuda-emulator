// Host-only CUDA channel descriptor consumer. The same source builds against
// CUDA 13.5 and the relocated cuda-emulator package.
#define CUDA_EMU_ENABLE_VECTORS
#include <channel_descriptor.h>

#include <cstdio>

static void print(const char* name, cudaChannelFormatDesc d) {
  std::printf("%s %d %d %d %d %d\n", name, d.x, d.y, d.z, d.w,
              static_cast<int>(d.f));
}

template<class T>
static void templated(const char* name) { print(name, cudaCreateChannelDesc<T>()); }

#define ROW(T, V, NAME) \
  templated<T>(NAME); \
  templated<V##1>(NAME "1"); \
  templated<V##2>(NAME "2"); \
  templated<V##4>(NAME "4")

int main() {
  ROW(signed char, char, "signed_char");
  ROW(unsigned char, uchar, "unsigned_char");
  ROW(short, short, "signed_short");
  ROW(unsigned short, ushort, "unsigned_short");
  ROW(int, int, "signed_int");
  ROW(unsigned int, uint, "unsigned_int");
  ROW(float, float, "float");

  print("half", cudaCreateChannelDescHalf());
  print("half1", cudaCreateChannelDescHalf1());
  print("half2", cudaCreateChannelDescHalf2());
  print("half4", cudaCreateChannelDescHalf4());
  templated<double>("double");

  // The low-level entry point must preserve every argument, including mixed
  // widths, unused zero components, and negative values.
  print("mixed_signed", cudaCreateChannelDesc(8, 16, 32, 64, cudaChannelFormatKindSigned));
  print("mixed_unsigned", cudaCreateChannelDesc(8, 16, 32, 64, cudaChannelFormatKindUnsigned));
  print("mixed_float", cudaCreateChannelDesc(8, 16, 32, 64, cudaChannelFormatKindFloat));
  print("mixed_none", cudaCreateChannelDesc(8, 16, 32, 64, cudaChannelFormatKindNone));
  print("mixed_zeros", cudaCreateChannelDesc(0, 16, 0, 64, cudaChannelFormatKindUnsigned));
  print("mixed_negative", cudaCreateChannelDesc(-8, 0, 16, -32, cudaChannelFormatKindSigned));
  return 0;
}
