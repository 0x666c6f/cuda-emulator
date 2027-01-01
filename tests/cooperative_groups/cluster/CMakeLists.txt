# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.19)
project(installed_cluster_group LANGUAGES CXX)
find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
include(replay.cmake)
