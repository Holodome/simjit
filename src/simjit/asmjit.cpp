// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/asmjit.h"

#include "simjit/core/hir.h"

#if SIMJIT_ASMJIT_BACKEND_ARM
#include "asmjit/a64.h"
#endif
#if SIMJIT_ASMJIT_BACKEND_X86
#include "asmjit/x86/x86compiler.h"
#endif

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

extern "C" __int128 my_divti3(__int128 a, __int128 b) {
    return __divti3(a, b);
}
extern "C" unsigned __int128 my_udivti3(unsigned __int128 a, unsigned __int128 b) {
    return __udivti3(a, b);
}
extern "C" __int128 my_modti3(__int128 a, __int128 b) {
    return __modti3(a, b);
}
extern "C" unsigned __int128 my_umodti3(unsigned __int128 a, unsigned __int128 b) {
    return __umodti3(a, b);
}

const char *runtime_symbol_name(RuntimeSymbol symbol) {
    switch (symbol) {
    case RuntimeSymbol::Memset: return "memset";
    case RuntimeSymbol::I128Div: return "i128_div";
    case RuntimeSymbol::I128UDiv: return "i128_udiv";
    case RuntimeSymbol::I128Mod: return "i128_mod";
    case RuntimeSymbol::I128UMod: return "i128_umod";
    }
    SIMJIT_UNREACHABLE();
}

std::optional<RuntimeSymbol> runtime_symbol_from_name(std::string_view name) {
    for (uint32_t i = 0; i <= uint32_t(RuntimeSymbol::I128UMod); ++i) {
        RuntimeSymbol symbol{static_cast<RuntimeSymbol>(i)};
        if (name == runtime_symbol_name(symbol)) { return symbol; }
    }
    return std::nullopt;
}

uintptr_t runtime_symbol_address(RuntimeSymbol symbol) {
    switch (symbol) {
    case RuntimeSymbol::Memset: return reinterpret_cast<uintptr_t>(&memset);
    case RuntimeSymbol::I128Div: return reinterpret_cast<uintptr_t>(&my_divti3);
    case RuntimeSymbol::I128UDiv: return reinterpret_cast<uintptr_t>(&my_udivti3);
    case RuntimeSymbol::I128Mod: return reinterpret_cast<uintptr_t>(&my_modti3);
    case RuntimeSymbol::I128UMod: return reinterpret_cast<uintptr_t>(&my_umodti3);
    }
    SIMJIT_UNREACHABLE();
}

namespace {

#define aj_messed_up(...) simjit_exception(ErrorModule::AsmJit, {}, {}, __VA_ARGS__)

class AjErrorHandler : public asmjit::ErrorHandler {
public:
    void handle_error(asmjit::Error, const char *message, asmjit::BaseEmitter *) override {
        aj_messed_up("AsmJit error: %s", message);
    }
};

static asmjit::Environment create_environment(Arch arch) {
    if (is_x86_arch(arch)) {
#if SIMJIT_ASMJIT_BACKEND_X86
        return asmjit::Environment(asmjit::Arch::kX64);
#else
        aj_messed_up("x86 backend is not available");
#endif
    }
    if (arch == Arch::Arm64_NEON) {
#if SIMJIT_ASMJIT_BACKEND_ARM
        return asmjit::Environment(asmjit::Arch::kAArch64);
#else
        aj_messed_up("a64 backend is not available");
#endif
    }
    aj_messed_up("unknown architecture");
}

static std::unique_ptr<asmjit::BaseCompiler> create_compiler(Arch arch) {
    if (is_x86_arch(arch)) {
#if SIMJIT_ASMJIT_BACKEND_X86
        return std::make_unique<asmjit::x86::Compiler>();
#else
        aj_messed_up("x86 backend is not available");
#endif
    }
    if (arch == Arch::Arm64_NEON) {
#if SIMJIT_ASMJIT_BACKEND_ARM
        return std::make_unique<asmjit::a64::Compiler>();
#else
        aj_messed_up("a64 backend is not available");
#endif
    }
    aj_messed_up("unknown architecture");
}

static Arch map_host_arch(asmjit::Arch arch) {
    switch (arch) {
#if SIMJIT_ASMJIT_BACKEND_X86
    case asmjit::Arch::kX64: return Arch::Amd64_AVX512;
#endif
#if SIMJIT_ASMJIT_BACKEND_ARM
    case asmjit::Arch::kAArch64: return Arch::Arm64_NEON;
#endif
    default: aj_messed_up("unsupported host architecture %d", (int)arch);
    }
}

static bool runtime_supports_vectorization(const asmjit::JitRuntime &runtime) noexcept {
    switch (runtime.arch()) {
#if SIMJIT_ASMJIT_BACKEND_X86
    case asmjit::Arch::kX64: {
        const auto &x86 = runtime.cpu_features().x86();
        // Cascade Lake is the baseline. It can execute ordinary AVX-512 vector code, but it lacks the
        // Ice Lake additions used by some special operations.
        return x86.has_avx512_bw() && x86.has_avx512_cd() && x86.has_avx512_dq() && x86.has_avx512_f() &&
               x86.has_avx512_vl();
    }
#endif
#if SIMJIT_ASMJIT_BACKEND_ARM
    case asmjit::Arch::kAArch64: return true;
#endif
    default: return false;
    }
}

} // namespace

AsmjitSession::AsmjitSession(Arch arch) : arch_(arch) {
    if (auto err = code_holder_.init(create_environment(arch_)); err != asmjit::kErrorOk) {
        aj_messed_up("failed to init code holder: %s", asmjit::DebugUtils::error_as_string(err));
    }
    error_handler_ = std::make_unique<AjErrorHandler>();
    code_holder_.set_error_handler(error_handler_.get());
    compiler_ = create_compiler(arch_);
    code_holder_.attach(compiler_.get());
}

AsmjitSession::~AsmjitSession() noexcept = default;

void AsmjitSession::reset() noexcept {
    code_holder_.reinit();
}

Arch AsmjitSession::host_arch() const {
    // map_host_arch can throw but we already checked the arch
    return map_host_arch(runtime_.arch());
}

bool AsmjitSession::host_supports_vectorization() const noexcept {
    return runtime_supports_vectorization(runtime_);
}

hir::SpecialOp AsmjitSession::host_supported_vector_special_ops() const noexcept {
    switch (runtime_.arch()) {
#if SIMJIT_ASMJIT_BACKEND_X86
    case asmjit::Arch::kX64: {
        const auto &x86 = runtime_.cpu_features().x86();
        hir::SpecialOp result = hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512);
        if (!x86.has_avx512_vbmi()) { result &= ~hir::SpecialOp::SmallDeinterleave; }
        if (!x86.has_avx512_vbmi2()) { result &= ~(hir::SpecialOp::SmallPack | hir::SpecialOp::FunnelShift); }
        if (!x86.has_gfni()) { result &= ~(hir::SpecialOp::ArbitraryBitPermute | hir::SpecialOp::I8ConstantShift); }
        if (!x86.has_avx512_bitalg()) { result &= ~hir::SpecialOp::SmallPopcount; }
        if (!x86.has_avx512_vpopcntdq()) { result &= ~hir::SpecialOp::LargePopcount; }
        return result;
    }
#endif
#if SIMJIT_ASMJIT_BACKEND_ARM
    case asmjit::Arch::kAArch64: return hir::supported_vector_special_ops_for_arch(Arch::Arm64_NEON);
#endif
    default: return hir::SpecialOp::None;
    }
}

bool AsmjitSession::host_supports_x86_backend() const noexcept {
#if SIMJIT_ASMJIT_BACKEND_X86
    if (runtime_.arch() != asmjit::Arch::kX64) { return false; }
    const auto &feat = runtime_.cpu_features();
    const auto &x86 = feat.x86();
    return x86.has_bmi2() && x86.has_bmi();
#else
    return false;
#endif
}

void *AsmjitSession::add_compiled_function() {
    if (arch_ != host_arch() && !(is_x86_arch(arch_) && is_x86_arch(host_arch()))) {
        aj_messed_up("cannot add compiled code for non-host architecture to JIT runtime");
    }
    void *fn_ptr = nullptr;
    if (asmjit::Error err = runtime_.add(&fn_ptr, &code_holder_); err != asmjit::Error::kOk) {
        aj_messed_up("failed to add JIT function: %s", asmjit::DebugUtils::error_as_string(err));
    }
    return fn_ptr;
}

void AsmjitSession::release_compiled_function(void *fn_ptr) {
    if (asmjit::Error err = runtime_.release(fn_ptr); err != asmjit::Error::kOk) {
        aj_messed_up("failed to release JIT function: %s", asmjit::DebugUtils::error_as_string(err));
    }
}

AsmjitAllocatorStatistics AsmjitSession::allocator_statistics() const noexcept {
    auto inner = runtime_.allocator().statistics();
    AsmjitAllocatorStatistics result;
    result.allocation_count = inner.allocation_count();
    result.block_count = inner.block_count();
    result.overhead_memory = inner.overhead_size();
    result.reserved_memory = inner.reserved_size();
    result.used_memory = inner.used_size();
    return result;
}

} // namespace simjit
