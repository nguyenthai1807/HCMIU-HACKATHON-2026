#pragma once
#include <intrin.h>
#define __builtin_popcountll(x) ((int)__popcnt64((unsigned long long)(x)))

