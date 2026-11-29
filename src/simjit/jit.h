// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#pragma once

#include "simjit/detail/expected.h"
#include "simjit/detail/function_ref.h"
#include "simjit/detail/span.h"
#include "simjit/simjit.h"

#include <cstddef>
#include <cstdint>
#include <exception>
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
    HIR = 1,
    Vectorizer = 2,
    MIR = 4,
    ASM = 8,
    MachineCode = 16,
    Serialized = 32,

    All = HIR | Vectorizer | MIR | ASM | MachineCode | Serialized,
};
SIMJIT_DEFINE_ENUM_FLAGS(DebugStage)

enum class JitArgumentRole : uint8_t {
    InputArray,
    InputConstant,
    OutputArray,
    OutputScalar,
    OutputSafetyCheck,
};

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

template <JitArgumentRole r, typename T, ScalarDataType s> struct JitTypeWrapper {
    constexpr static JitArgumentRole role = r;
    constexpr static ScalarDataType scalar = s;
    using type = T;
};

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

void call_fn_ptr(void *fn, size_t n, nonstd::span<void *> args);

template <typename... Types> struct FunctionHolder {
    using FnPtr = void (*)(size_t, Types...);

    FunctionHolder() = delete;
    explicit FunctionHolder(FnPtr x) : fn(x) {}

    // Thin typed wrapper over a JIT function pointer owned by JitContext.
    void operator()(size_t n, Types... args) {
        SIMJIT_ASSERT(fn != nullptr);
        fn(n, args...);
    }

    FnPtr fn = nullptr;
};

template <typename... Args> inline CallerInfo vectorized_caller_info() {
    static constexpr ScalarDataType mapped_types[] = {Args::scalar...};
    static constexpr JitArgumentRole roles[] = {Args::role...};
    return CallerInfo{mapped_types, roles, sizeof...(Args)};
}

template <typename... Args, typename BuildFn>
inline FunctionHolder<typename Args::type...>
vectorized_function(JitContext &ctx, std::string_view identifier, BuildFn build_fn,
                    const DebugCapture *capture = nullptr, DebugSnapshot *captured = nullptr) {
    CallerInfo caller = vectorized_caller_info<Args...>();
    auto result = ctx.compile_function(identifier, build_fn, &caller, capture, captured);
    if (!result) { throw SimjitException(result.error().info); }
    using Holder = FunctionHolder<typename Args::type...>;
    return Holder{(typename Holder::FnPtr)result->fn};
}

template <typename... Args>
inline std::optional<FunctionHolder<typename Args::type...>> find_vectorized_function(JitContext &ctx,
                                                                                      std::string_view identifier) {
    CallerInfo caller = vectorized_caller_info<Args...>();
    void *fn = ctx.find_cached_function(identifier, &caller);
    if (fn == nullptr) return {};
    using Holder = FunctionHolder<typename Args::type...>;
    return Holder{(typename Holder::FnPtr)fn};
}

#define SIMJIT_STRINGIFY(x) #x
#define SIMJIT_TOSTRING(x) SIMJIT_STRINGIFY(x)
#define SIMJIT_UNIQUE_FUNCTION_IDENTIFIER __FILE__ ":" SIMJIT_TOSTRING(__LINE__) ":" SIMJIT_TOSTRING(__COUNTER__)

template <typename... Args, typename BuildFn>
inline simjit::nonstd::expected<FunctionHolder<typename Args::type...>, FailedCompile>
try_vectorized_function(JitContext &ctx, std::string_view identifier, BuildFn build_fn,
                        const DebugCapture *capture = nullptr, DebugSnapshot *captured = nullptr) {
    CallerInfo caller = vectorized_caller_info<Args...>();
    auto result = ctx.compile_function(identifier, build_fn, &caller, capture, captured);
    if (!result) { return simjit::nonstd::unexpected<FailedCompile>(std::move(result).error()); }
    using Holder = FunctionHolder<typename Args::type...>;
    return Holder{(typename Holder::FnPtr)result->fn};
}

} // namespace jit
} // namespace simjit
