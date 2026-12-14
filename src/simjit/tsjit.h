// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#pragma once

#include "simjit/compiler.h"
#include "simjit/jit.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// tsjit - thread-safe jit.
namespace simjit {
namespace tsjit {

struct TsjitContextImpl;

class TsjitContext {
public:
    struct EagerInit {};
    struct DeferredInit {};

    TsjitContext() = delete;
    explicit TsjitContext(EagerInit);
    explicit TsjitContext(DeferredInit) noexcept;
    ~TsjitContext() noexcept;

    TsjitContext(const TsjitContext &) = delete;
    TsjitContext &operator=(const TsjitContext &) = delete;
    TsjitContext(TsjitContext &&) = delete;
    TsjitContext &operator=(TsjitContext &&) = delete;

    void init();

    void *find_cached_function(std::string_view identifier, const jit::CallerInfo *caller = nullptr);
    nonstd::expected<jit::CompileOutcome, jit::FailedCompile>
    compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                     const jit::CallerInfo *caller = nullptr, const jit::DebugCapture *capture = nullptr,
                     jit::DebugSnapshot *captured = nullptr);
    void *build_and_compile(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                            const jit::CallerInfo *caller = nullptr);
    bool delete_cached_function(std::string_view identifier);
    void clear();
    jit::Statistics statistics() const;
    std::vector<std::string> function_identifiers() const;
    std::string bug_report() const;
    void set_policy(jit::CompilePolicy policy);
    jit::CompilePolicy policy() const;
    void set_transformations(CodeTransformations transformations);
    CodeTransformations transformations() const;
    void set_build_limits(const BuildLimits &limits);
    BuildLimits build_limits() const;

private:
    std::unique_ptr<TsjitContextImpl> impl_;
};

inline TsjitContext &context() {
    static TsjitContext *instance = new TsjitContext(TsjitContext::DeferredInit{});
    return *instance;
}

class SimjitFunctionBase {
public:
    SimjitFunctionBase(const SimjitFunctionBase &other);
    SimjitFunctionBase &operator=(const SimjitFunctionBase &other);
    SimjitFunctionBase(SimjitFunctionBase &&other) noexcept;
    SimjitFunctionBase &operator=(SimjitFunctionBase &&other) noexcept;
    ~SimjitFunctionBase() noexcept;

protected:
    SimjitFunctionBase(TsjitContext &ctx, std::string_view identifier, void (*builder)(FunctionBuilder &)) noexcept;

    uintptr_t load_state() const noexcept { return state_.load(std::memory_order_acquire); }
    static bool is_resolved(uintptr_t state) noexcept { return (state & ~kStateFailed) != 0; }
    uintptr_t ensure_ready(uintptr_t state, const jit::CallerInfo &caller);

private:
    void publish(uintptr_t fn) noexcept;
    [[noreturn]] void throw_sticky() const;

    static constexpr uintptr_t kStateNull = 0;
    static constexpr uintptr_t kStateFailed = 1;

    TsjitContext *jit_ctx_ = nullptr;
    std::string identifier_{};
    void (*builder_)(FunctionBuilder &) = nullptr;
    std::atomic<uintptr_t> state_{kStateNull};
};

template <typename Sig> class SimjitFunction {
    static_assert(sizeof(Sig *) == 0,
                  "SimjitFunction must be instantiated with a void function type starting with size_t (the row "
                  "count, with no semantic meaning beyond forcing callers to spell it), followed by raw scalar "
                  "pointers and/or jit type wrappers");
};

template <typename... Args> class SimjitFunction<void(size_t, Args...)> : public SimjitFunctionBase {
    using Sig = jit::KernelSignature<void(size_t, Args...)>;

public:
    using FnPtr = typename Sig::FnPtr;

    SimjitFunction(TsjitContext &ctx, std::string_view identifier, void (*builder)(FunctionBuilder &)) noexcept
        : SimjitFunctionBase(ctx, identifier, builder) {}

    void operator()(size_t n, typename jit::KernelParamTraits<Args>::abi... args) {
        uintptr_t state = load_state();
        if (!is_resolved(state)) { state = ensure_ready(state, Sig::caller_info()); }
        reinterpret_cast<FnPtr>(state)(n, args...);
    }
};

template <typename Sig, typename BuildFn>
jit::FunctionHolder<Sig> vectorized_function(TsjitContext &ctx, std::string_view identifier, BuildFn &&build_fn,
                                             const jit::DebugCapture *capture = nullptr,
                                             jit::DebugSnapshot *captured = nullptr) {
    jit::CallerInfo caller = jit::KernelSignature<Sig>::caller_info();
    auto result = ctx.compile_function(identifier, build_fn, &caller, capture, captured);
    if (!result) { throw SimjitException(result.error().info); }
    return jit::FunctionHolder<Sig>{reinterpret_cast<typename jit::FunctionHolder<Sig>::FnPtr>(result->fn)};
}

template <typename Sig, typename BuildFn>
nonstd::expected<jit::FunctionHolder<Sig>, jit::FailedCompile>
try_vectorized_function(TsjitContext &ctx, std::string_view identifier, BuildFn &&build_fn,
                        const jit::DebugCapture *capture = nullptr, jit::DebugSnapshot *captured = nullptr) {
    jit::CallerInfo caller = jit::KernelSignature<Sig>::caller_info();
    auto result = ctx.compile_function(identifier, build_fn, &caller, capture, captured);
    if (!result) { return nonstd::unexpected<jit::FailedCompile>(std::move(result).error()); }
    return jit::FunctionHolder<Sig>{reinterpret_cast<typename jit::FunctionHolder<Sig>::FnPtr>(result->fn)};
}

template <typename Sig>
std::optional<jit::FunctionHolder<Sig>> find_vectorized_function(TsjitContext &ctx, std::string_view identifier) {
    jit::CallerInfo caller = jit::KernelSignature<Sig>::caller_info();
    void *fn = ctx.find_cached_function(identifier, &caller);
    if (fn == nullptr) { return std::nullopt; }
    return jit::FunctionHolder<Sig>{reinterpret_cast<typename jit::FunctionHolder<Sig>::FnPtr>(fn)};
}

#define SIMJIT_TS_CONCAT_INNER(a, b) a##b
#define SIMJIT_TS_CONCAT(a, b) SIMJIT_TS_CONCAT_INNER(a, b)
#define SIMJIT_TS_UNPAREN_INNER(...) __VA_ARGS__
#define SIMJIT_TS_UNPAREN(args) SIMJIT_TS_UNPAREN_INNER args

#define SIMJIT_TS_FUNCTION(name, identifier, args) SIMJIT_TS_FUNCTION_IMPL(name, identifier, SIMJIT_TS_UNPAREN(args))

#define SIMJIT_TS_FUNCTION_IMPL(name, identifier, ...)                                                        \
    struct SIMJIT_TS_CONCAT(name, _tsjit_builder) {                                                           \
        static void build(FunctionBuilder &b);                                                                \
    };                                                                                                        \
    inline ::simjit::tsjit::SimjitFunction<__VA_ARGS__> name(::simjit::tsjit::context(), identifier,          \
                                                             &SIMJIT_TS_CONCAT(name, _tsjit_builder)::build); \
    void SIMJIT_TS_CONCAT(name, _tsjit_builder)::build(FunctionBuilder &b)

} // namespace tsjit
} // namespace simjit
