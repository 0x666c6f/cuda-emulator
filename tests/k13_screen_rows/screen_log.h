#ifndef K13_SCREEN_ROWS_LOG_H
#define K13_SCREEN_ROWS_LOG_H

#include <stdint.h>

/* The launches of one call: kernel letter, grid.x, grid.y, threads, shared bytes. */
struct ScreenLog {
  uint32_t n, launch[4][5];
};
extern ScreenLog screen_log;

void screen_shared(); /* gives the emulator this thread's shared memory */

#endif
