#pragma once
#include <intrin.h>
static inline int __builtin_ctzll(unsigned long long x){ unsigned long i; _BitScanForward64(&i, x); return (int)i; }
static inline int __builtin_clzll(unsigned long long x){ unsigned long i; _BitScanReverse64(&i, x); return 63 - (int)i; }
static inline int __builtin_popcountll(unsigned long long x){ return (int)__popcnt64(x); }
