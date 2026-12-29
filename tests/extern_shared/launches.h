// SPDX-License-Identifier: Apache-2.0
// The launches of both sides, each with its own words: LAUNCH(name, kernel, blocks, threads, bytes of shared memory, arguments behind the output).
LAUNCH("words 32", words, 5, 32, 128, , 3u)
LAUNCH("words 1024", words, 4, 1024, 4096, , 7u)
LAUNCH("bytes", bytes, 7, 96, 96 * 40, , 40u)
LAUNCH("bytes, the most", bytes, 2, 256, 101376, , 396u)
LAUNCH("floats", floats, 3, 256, 1024, )
LAUNCH("double", any_type<double>, 3, 128, 1024, )
LAUNCH("int16_t", halves, 3, 128, 256, )
LAUNCH("unsigned long long", long_words, 4, 192, 1536, )
LAUNCH("both", both, 6, 160, 1280, )
