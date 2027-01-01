// SPDX-License-Identifier: Apache-2.0
#pragma once
#define THRUST_IGNORE_CUB_VERSION_CHECK  // macros of a project for CCCL stand in front of its headers
#include <cmath>
#include <random>

#include <cub/cub.cuh>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
