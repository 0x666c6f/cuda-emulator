// SPDX-License-Identifier: Apache-2.0
// Read the uncompressed recording from the CTest driver.
static void load_table() {
  std::vector<unsigned char> data(emu::Gb10ApproxFtz::bytes);
  const size_t n = fread(data.data(), 1, data.size(), stdin);
  if (fgetc(stdin) != EOF) std::exit(8);
  if (!emu::ptx::gb10.load(data.data(), n))
    fprintf(stderr, "rejected GB10 table\n");  // The next instruction must still stop by name.
}
