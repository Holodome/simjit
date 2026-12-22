// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/compiler.h"

namespace simjit {

extern "C" {
// NOLINTNEXTLINE(bugprone-reserved-identifier): compiler-runtime ABI symbol.
__int128 __divti3(__int128, __int128);
// NOLINTNEXTLINE(bugprone-reserved-identifier): compiler-runtime ABI symbol.
unsigned __int128 __udivti3(unsigned __int128, unsigned __int128);
// NOLINTNEXTLINE(bugprone-reserved-identifier): compiler-runtime ABI symbol.
__int128 __modti3(__int128, __int128);
// NOLINTNEXTLINE(bugprone-reserved-identifier): compiler-runtime ABI symbol.
unsigned __int128 __umodti3(unsigned __int128, unsigned __int128);
}

extern "C" void memset_i1(uint8_t *dst, uint32_t value, uint64_t rows) {
    uint8_t fill = value ? 0xFF : 0x00;
    size_t full = size_t(rows / 8);
    __builtin_memset(dst, fill, full);
    uint8_t mask = uint8_t((1u << (rows % 8)) - 1u);
    dst[full] = uint8_t((dst[full] & uint8_t(fill | ~mask)) | uint8_t(fill & mask));
}

#if defined(__APPLE__)
extern "C" {
void memset_pattern4(void *, const void *, size_t);
void memset_pattern8(void *, const void *, size_t);
void memset_pattern16(void *, const void *, size_t);
}
#endif

extern "C" void my_memset_pattern2(void *dst, uint16_t pattern, size_t len) {
    uint8_t *out = static_cast<uint8_t *>(dst);
    for (size_t i = 0; i + 2 <= len; i += 2) {
        __builtin_memcpy(out + i, &pattern, 2);
    }
}

extern "C" void my_memset_pattern4(void *dst, uint32_t pattern, size_t len) {
#if defined(__APPLE__)
    memset_pattern4(dst, &pattern, len);
#else
    uint8_t *out = static_cast<uint8_t *>(dst);
    for (size_t i = 0; i + 4 <= len; i += 4) {
        __builtin_memcpy(out + i, &pattern, 4);
    }
#endif
}

extern "C" void my_memset_pattern8(void *dst, uint64_t pattern, size_t len) {
#if defined(__APPLE__)
    memset_pattern8(dst, &pattern, len);
#else
    uint8_t *out = static_cast<uint8_t *>(dst);
    for (size_t i = 0; i + 8 <= len; i += 8) {
        __builtin_memcpy(out + i, &pattern, 8);
    }
#endif
}

extern "C" void my_memset_pattern16(void *dst, unsigned __int128 pattern, size_t len) {
#if defined(__APPLE__)
    memset_pattern16(dst, &pattern, len);
#else
    uint8_t *out = static_cast<uint8_t *>(dst);
    for (size_t i = 0; i + 16 <= len; i += 16) {
        __builtin_memcpy(out + i, &pattern, 16);
    }
#endif
}

const char *runtime_symbol_name(RuntimeSymbol symbol) {
    switch (symbol) {
    case RuntimeSymbol::Memset: return "memset";
    case RuntimeSymbol::Memcpy: return "memcpy";
    case RuntimeSymbol::MemsetI1: return "memset_i1";
    case RuntimeSymbol::I128Div: return "i128_div";
    case RuntimeSymbol::I128UDiv: return "i128_udiv";
    case RuntimeSymbol::I128Mod: return "i128_mod";
    case RuntimeSymbol::I128UMod: return "i128_umod";
    case RuntimeSymbol::MemsetPattern2: return "memset_pattern2";
    case RuntimeSymbol::MemsetPattern4: return "memset_pattern4";
    case RuntimeSymbol::MemsetPattern8: return "memset_pattern8";
    case RuntimeSymbol::MemsetPattern16: return "memset_pattern16";
    }
    SIMJIT_UNREACHABLE();
}

std::optional<RuntimeSymbol> runtime_symbol_from_name(std::string_view name) {
    for (uint32_t i = 0; i <= uint32_t(RuntimeSymbol::MemsetPattern16); ++i) {
        RuntimeSymbol symbol{static_cast<RuntimeSymbol>(i)};
        if (name == runtime_symbol_name(symbol)) { return symbol; }
    }
    return std::nullopt;
}

uintptr_t runtime_symbol_address(RuntimeSymbol symbol) {
    switch (symbol) {
    case RuntimeSymbol::Memset: return reinterpret_cast<uintptr_t>(&memset);
    case RuntimeSymbol::Memcpy: return reinterpret_cast<uintptr_t>(&memcpy);
    case RuntimeSymbol::MemsetI1: return reinterpret_cast<uintptr_t>(&memset_i1);
    case RuntimeSymbol::I128Div: return reinterpret_cast<uintptr_t>(&__divti3);
    case RuntimeSymbol::I128UDiv: return reinterpret_cast<uintptr_t>(&__udivti3);
    case RuntimeSymbol::I128Mod: return reinterpret_cast<uintptr_t>(&__modti3);
    case RuntimeSymbol::I128UMod: return reinterpret_cast<uintptr_t>(&__umodti3);
    case RuntimeSymbol::MemsetPattern2: return reinterpret_cast<uintptr_t>(&my_memset_pattern2);
    case RuntimeSymbol::MemsetPattern4: return reinterpret_cast<uintptr_t>(&my_memset_pattern4);
    case RuntimeSymbol::MemsetPattern8: return reinterpret_cast<uintptr_t>(&my_memset_pattern8);
    case RuntimeSymbol::MemsetPattern16: return reinterpret_cast<uintptr_t>(&my_memset_pattern16);
    }
    SIMJIT_UNREACHABLE();
}

} // namespace simjit
