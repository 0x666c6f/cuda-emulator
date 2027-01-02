# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_sparse_signed_wide_exclusive_max_progression LANGUAGES CXX)
find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
include(replay.cmake)
