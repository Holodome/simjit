// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#pragma once

#include "simjit/detail/expected.h"
#include "simjit/detail/function_ref.h"
#include "simjit/simjit.h"
#include <span>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace simjit {
struct BuildLimits;

namespace jit {

// How JIT compiler will approach compilation
enum class CompilePolicy : uint8_t {
    // Try vectorization, if it fails - ignore errors, try scalar
    BestEffort,
    // Only vectorized
    Vectorized,
    // Only scalar
    Scalar
};

enum class DebugStage : uint32_t {
    HIR = 0x1,
    Vectorizer = 0x2,
    MIR = 0x4,
    ASM = 0x8,
    MachineCode = 0x10,
    Serialized = 0x20,

    All = HIR | Vectorizer | MIR | ASM | MachineCode | Serialized,
};
SIMJIT_DEFINE_ENUM_FLAGS(DebugStage)

enum class JitArgumentRole : uint32_t {
    InputArray = 0x1,
    InputConstant = 0x2,
    OutputArray = 0x4,
    OutputScalar = 0x8,
    OutputSafetyCheck = 0x10,
    Unrestricted = InputArray | InputConstant | OutputArray | OutputScalar | OutputSafetyCheck
};
SIMJIT_DEFINE_ENUM_FLAGS(JitArgumentRole)

// Per-call capture parameters. When a capture is provided, the vectorization fallback reason is always recorded
// into the produced snapshot (vectorization_exception); stages gates full stage capture and may be empty for
// reason-only capture.
struct DebugCapture {
    bool on_error = true;
    bool on_success = false;
    DebugStage stages = DebugStage::HIR;

    constexpr bool enabled() const noexcept { return on_error || on_success; }
};

struct DebugSnapshot {
    std::string vectorization_exception{};
    std::string hir{};
    std::string serialized{};
    std::string vectorizer{};
    std::string mir{};
    std::string asm_code{};
    std::vector<uint8_t> machine_code{};
};

// Success value of compile_function. vectorized reports which lowering path produced the function; duration_ns
// covers the whole cache-miss compile.
struct CompileOutcome {
    void *fn = nullptr;
    bool vectorized = false;
    uint64_t duration_ns = 0;
};

// Failure value of compile_function. snapshot holds the requested stage output when capture->on_error was set;
// duration_ns covers the failed cache-miss compile.
struct FailedCompile {
    ErrorInfo info{};
    DebugSnapshot snapshot{};
    uint64_t duration_ns = 0;
};

struct CallerInfo {
    const ScalarDataType *expected_types = nullptr;
    const JitArgumentRole *expected_roles = nullptr;
    size_t expected_arg_count = SIZE_MAX;
};

// Statistics for current state of JitContext.
struct Statistics {
    // How many distinct functions/identifiers are there?
    size_t function_count;
    size_t cache_hits;
    size_t cache_misses;
    size_t compilation_attempts;
    size_t compilation_successes;
    size_t compilation_failures;

    // Information from asmjit::JitAllocator::Statistics.
    // https://asmjit.com/doc/structasmjit_1_1JitAllocator_1_1Statistics.html
    size_t jit_memory_block_count;
    size_t jit_memory_allocation_count;
    size_t jit_used_memory;
    size_t jit_reserved_memory;
    size_t jit_overhead_memory;
};

// Use PIMPL to avoid bringing private state information. This also keeps header cleaner.
class JitContextImpl;

// JitContext owns the compiled-function cache and executable memory for its lifetime.
//
// Usage is as following: keep one context for a workload, compile functions into it by stable identifiers, reuse
// returned functions through cache hits, and release individual identifiers or clear the context when their generated
// code is no longer needed.
//
// Function pointers returned from this context are lightweight execution handles into that cache. They remain valid
// while the owning JitContext keeps the matching identifier alive. Use the matching argument types, keep the context
// alive, and do not call a function after its identifier has been released or the context has been cleared.
class JitContext {
public:
    JitContext();
    explicit JitContext(Arch arch);
    ~JitContext() noexcept;

    JitContext(const JitContext &) = delete;
    JitContext(JitContext &&other) noexcept;
    JitContext &operator=(const JitContext &) = delete;
    JitContext &operator=(JitContext &&other) noexcept;

    // Selecting Vectorized requires host vectorization support and throws otherwise.
    void set_policy(CompilePolicy x);
    CompilePolicy policy() const noexcept;
    void set_transformations(CodeTransformations x) noexcept;
    CodeTransformations transformations() const noexcept;
    void set_build_limits(const BuildLimits &x) noexcept;
    const BuildLimits &build_limits() const noexcept;

    Statistics statistics() const noexcept;
    std::vector<std::string> function_identifiers() const;
    std::string bug_report() const;

    // Look up a compiled function by identifier without invoking a builder.
    // Returns nullptr on cache miss. If caller is provided and the identifier exists, declared argument
    // count, roles, and types are checked before returning the cached function pointer.
    void *find_cached_function(std::string_view identifier, const CallerInfo *caller = nullptr);
    bool delete_cached_function(std::string_view identifier);
    void clear();

    // Non-throwing compile entry. Returns the compiled function with per-call lowering metadata, or structured
    // failure information with captured stage output when capture->on_error is set. Foreign std exceptions from
    // build_fn are converted to FailedCompile with ErrorSubKind::ExternalFailure; exceptions not derived from
    // std::exception propagate. captured receives the stage output on success when capture->on_success is set.
    nonstd::expected<CompileOutcome, FailedCompile>
    compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                     const CallerInfo *caller = nullptr, const DebugCapture *capture = nullptr,
                     DebugSnapshot *captured = nullptr);

    // identifier is the cache key. On cache hit, the stored function is reused without rebuilding the expression or
    // comparing it with build_fn. If caller is provided, only the declared argument count, roles, and types are
    // checked. Use stable, unique identifiers for distinct expressions.
    void *build_and_compile(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                            const CallerInfo *caller = nullptr);

private:
    JitContextImpl *impl_ = nullptr;
};

std::string snapshot_report(const DebugSnapshot &snapshot);
std::string failure_report(const FailedCompile &failure);

// Create special type to indicate bit array. This is made so that library user has to cast his array to (Bitmask *)
// when using it with input/output array. Because size is computed differently (8 bits per byte), this has to be done
// knowingly.
class Bitmask;

template <ScalarDataType s> struct ArrayTypeMap {
    using type = typename ScalarDataTypeMap<s>::type;
};
template <> struct ArrayTypeMap<ScalarDataType::I1> {
    using type = Bitmask;
};

template <JitArgumentRole r, typename T, ScalarDataType s> struct JitTypeWrapper {};

template <ScalarDataType s>
using InputArr = JitTypeWrapper<JitArgumentRole::InputArray, const typename ArrayTypeMap<s>::type *, s>;
template <ScalarDataType s>
using InputConst = JitTypeWrapper<JitArgumentRole::InputConstant, const typename ScalarDataTypeMap<s>::type *, s>;
template <ScalarDataType s>
using OutputArr = JitTypeWrapper<JitArgumentRole::OutputArray, typename ArrayTypeMap<s>::type *, s>;
template <ScalarDataType s>
using OutputScalar = JitTypeWrapper<JitArgumentRole::OutputScalar, typename ScalarDataTypeMap<s>::type *, s>;
template <ScalarDataType s>
using OutputSafetyCheck = JitTypeWrapper<JitArgumentRole::OutputSafetyCheck, typename ScalarDataTypeMap<s>::type *, s>;

template <typename P> struct KernelParamTraits {
    static_assert(sizeof(P *) == 0,
                  "kernel parameter must be const T*/T* for a scalar T (scalars are passed by pointer, never by "
                  "value), or a jit type wrapper");
};

#define SIMJIT_KERNEL_PARAM(_scalar, _cpp)                                                                             \
    template <> struct KernelParamTraits<const _cpp *> {                                                               \
        static constexpr ScalarDataType dtype = ScalarDataType::_scalar;                                               \
        static constexpr JitArgumentRole allowed_roles = JitArgumentRole::InputArray | JitArgumentRole::InputConstant; \
        using abi = const _cpp *;                                                                                      \
    };                                                                                                                 \
    template <> struct KernelParamTraits<_cpp *> {                                                                     \
        static constexpr ScalarDataType dtype = ScalarDataType::_scalar;                                               \
        static constexpr JitArgumentRole allowed_roles =                                                               \
            JitArgumentRole::Unrestricted & ~JitArgumentRole::OutputSafetyCheck;                                       \
        using abi = _cpp *;                                                                                            \
    };

SIMJIT_KERNEL_PARAM(I8, int8_t)
SIMJIT_KERNEL_PARAM(I16, int16_t)
SIMJIT_KERNEL_PARAM(I32, int32_t)
SIMJIT_KERNEL_PARAM(I64, int64_t)
SIMJIT_KERNEL_PARAM(F32, float)
SIMJIT_KERNEL_PARAM(F64, double)
SIMJIT_KERNEL_PARAM(I128, __int128_t)
#undef SIMJIT_KERNEL_PARAM

template <> struct KernelParamTraits<size_t> {
    using abi = size_t;
};
template <> struct KernelParamTraits<bool *> {
    static constexpr ScalarDataType dtype = ScalarDataType::I8;
    static constexpr JitArgumentRole allowed_roles = JitArgumentRole::Unrestricted;
    using abi = bool *;
};

template <> struct KernelParamTraits<const Bitmask *> {
    static constexpr ScalarDataType dtype = ScalarDataType::I1;
    static constexpr JitArgumentRole allowed_roles = JitArgumentRole::InputArray;
    using abi = const Bitmask *;
};
template <> struct KernelParamTraits<Bitmask *> {
    static constexpr ScalarDataType dtype = ScalarDataType::I1;
    static constexpr JitArgumentRole allowed_roles = JitArgumentRole::InputArray | JitArgumentRole::OutputArray;
    using abi = Bitmask *;
};

template <JitArgumentRole r, typename T, ScalarDataType s> struct KernelParamTraits<JitTypeWrapper<r, T, s>> {
    static constexpr ScalarDataType dtype = s;
    static constexpr JitArgumentRole allowed_roles = r;
    using abi = T;
};

template <typename Sig> struct KernelSignature {
    static_assert(sizeof(Sig *) == 0, "kernel signature must be a void function type starting with size_t, followed by "
                                      "raw scalar pointers and/or jit type wrappers");
};

template <typename... Args> struct KernelSignature<void(size_t, Args...)> {
    using Abi = void(size_t, typename KernelParamTraits<Args>::abi...);
    using FnPtr = Abi *;

    static CallerInfo caller_info() {
        static constexpr ScalarDataType types[] = {KernelParamTraits<Args>::dtype...};
        static constexpr JitArgumentRole role_masks[] = {KernelParamTraits<Args>::allowed_roles...};
        return CallerInfo{types, role_masks, sizeof...(Args)};
    }
};

void call_fn_ptr(void *fn, size_t n, std::span<uintptr_t const> args);
inline void call_fn_ptr(void *fn, size_t n, std::span<void *const> args) {
    call_fn_ptr(fn, n, std::span<uintptr_t const>((uintptr_t *)args.data(), args.size()));
}

template <typename Sig> struct FunctionHolder {
    static_assert(sizeof(Sig *) == 0, "kernel signature must be a void function type starting with size_t, followed by "
                                      "raw scalar pointers and/or jit type wrappers");
};

template <typename... Args> struct FunctionHolder<void(size_t, Args...)> {
    using FnPtr = typename KernelSignature<void(size_t, Args...)>::FnPtr;

    FunctionHolder() = delete;
    explicit FunctionHolder(FnPtr x) : fn(x) {}

    void operator()(size_t n, typename KernelParamTraits<Args>::abi... args) {
        SIMJIT_ASSERT(fn != nullptr);
        fn(n, args...);
    }

    FnPtr fn = nullptr;
};

#define SIMJIT_STRINGIFY(x) #x
#define SIMJIT_TOSTRING(x) SIMJIT_STRINGIFY(x)
#define SIMJIT_UNIQUE_FUNCTION_IDENTIFIER __FILE__ ":" SIMJIT_TOSTRING(__LINE__) ":" SIMJIT_TOSTRING(__COUNTER__)

template <typename Sig, typename BuildFn>
inline FunctionHolder<Sig> vectorized_function(JitContext &ctx, std::string_view identifier, BuildFn build_fn,
                                               const DebugCapture *capture = nullptr,
                                               DebugSnapshot *captured = nullptr) {
    CallerInfo caller = KernelSignature<Sig>::caller_info();
    auto result = ctx.compile_function(identifier, build_fn, &caller, capture, captured);
    if (!result) { throw SimjitException(result.error().info); }
    return FunctionHolder<Sig>{reinterpret_cast<typename FunctionHolder<Sig>::FnPtr>(result->fn)};
}

template <typename Sig>
inline std::optional<FunctionHolder<Sig>> find_vectorized_function(JitContext &ctx, std::string_view identifier) {
    CallerInfo caller = KernelSignature<Sig>::caller_info();
    void *fn = ctx.find_cached_function(identifier, &caller);
    if (fn == nullptr) { return std::nullopt; }
    using Holder = FunctionHolder<Sig>;
    return Holder{reinterpret_cast<typename Holder::FnPtr>(fn)};
}

template <typename Sig, typename BuildFn>
inline nonstd::expected<FunctionHolder<Sig>, FailedCompile>
try_vectorized_function(JitContext &ctx, std::string_view identifier, BuildFn build_fn,
                        const DebugCapture *capture = nullptr, DebugSnapshot *captured = nullptr) {
    CallerInfo caller = KernelSignature<Sig>::caller_info();
    auto result = ctx.compile_function(identifier, build_fn, &caller, capture, captured);
    if (!result) { return nonstd::unexpected<FailedCompile>(std::move(result).error()); }
    using Holder = FunctionHolder<Sig>;
    return Holder{reinterpret_cast<typename Holder::FnPtr>(result->fn)};
}

} // namespace jit
} // namespace simjit
