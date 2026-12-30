// SPDX-License-Identifier: Apache-2.0
void run_second(int* out);
static void show(const char* what, int* out) {
  int v[32];
  cudaMemcpy(v, out, sizeof v, cudaMemcpyDeviceToHost);
  printf("%s:", what);
  for (int x : v) printf(" %d", x);
  printf("\n");
}
int main() {
  int* out;
  cudaMalloc(&out, 128);
  RUN(first, 1, 32)(out);
  show("first", out), run_second(out), show("second", out);
  const int seven = 7;
  cudaMemcpyToSymbol(step, &seven, 4);
  RUN(first, 1, 32)(out);
  show("first again", out), run_second(out), show("second again", out);
  int back[2];
  cudaMemcpyFromSymbol(back, counter, 8);
  printf("%d %d %s\n", back[0], back[1], cudaGetErrorName(cudaGetLastError()));
}
