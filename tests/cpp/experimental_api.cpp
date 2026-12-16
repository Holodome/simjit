// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/overloads.h"
#include "simjit/tsjit.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

using simjit::FunctionBuilder;
using simjit::jit::JitContext;
using simjit::types::I32;
using simjit::types::I64;
using simjit::tsjit::SimjitFunction;
using simjit::tsjit::TsjitContext;

static void require_experimental(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error(std::string("experimental api test failed: ") + message); }
}

#if !SIMJIT_ASMJIT_BACKEND

int main() {
    std::printf("experimental_api skipped: no asmjit backend\n");
    return 0;
}

#else

template <typename T> constexpr std::string_view experimental_type_name() {
    return __PRETTY_FUNCTION__;
}

static TsjitContext exp_tsjit_context{TsjitContext::DeferredInit{}};

struct ExpAddKernel {
    using Sig = void(size_t, const int32_t *, const int32_t *, int32_t *);

    static void build(FunctionBuilder &b) {
        auto left = b.input_arg(I32);
        auto right = b.input_arg(I32);
        b.output_arg(left + right);
    }
};

static_assert(experimental_type_name<ExpAddKernel>().find("ExpAddKernel") != std::string_view::npos,
              "type name must contain the kernel name");

static void experimental_build_add(FunctionBuilder &b) {
    auto left = b.input_arg(I32);
    auto right = b.input_arg(I32);
    b.output_arg(left + right);
}

template <typename Kernel> class ExpTsjitKernel {
public:
    static constexpr std::string_view name = experimental_type_name<Kernel>();

    explicit ExpTsjitKernel(TsjitContext &ctx) noexcept : ctx_(&ctx) {}

    auto Get() {
        using Sig = typename Kernel::Sig;
        using FnPtr = typename simjit::jit::KernelSignature<Sig>::FnPtr;
        uintptr_t state = state_.load(std::memory_order_acquire);
        if ((state & ~kStateFailed) == 0) { state = compile(); }
        return reinterpret_cast<FnPtr>(state);
    }

private:
    static constexpr uintptr_t kStateFailed = 1;

    uintptr_t compile() {
        using Sig = typename Kernel::Sig;
        auto compiled = simjit::tsjit::try_vectorized_function<Sig>(*ctx_, name, &Kernel::build);
        if (!compiled) {
            state_.store(kStateFailed, std::memory_order_release);
            throw std::runtime_error("[" + std::string(name) + "] failed to compile: " +
                                     simjit::jit::failure_report(compiled.error()));
        }
        uintptr_t fn = reinterpret_cast<uintptr_t>(compiled->fn);
        state_.store(fn, std::memory_order_release);
        return fn;
    }

    TsjitContext *ctx_ = nullptr;
    std::atomic<uintptr_t> state_{0};
};

template <typename Kernel> class ExpKernel {
    ExpKernel() = default;
    friend Kernel;

public:
    static inline ExpTsjitKernel<Kernel> fn{exp_tsjit_context};
};

struct ExpAddCrtpKernel : ExpKernel<ExpAddCrtpKernel> {
    using Sig = void(size_t, const int32_t *, const int32_t *, int32_t *);

    static void build(FunctionBuilder &b) {
        auto left = b.input_arg(I32);
        auto right = b.input_arg(I32);
        b.output_arg(left + right);
    }
};

struct ExpNetCrtpKernel : ExpKernel<ExpNetCrtpKernel> {
    using Sig = void(size_t, const int64_t *, const int64_t *, int64_t *);

    static void build(FunctionBuilder &b) {
        auto price = b.input_arg(I64);
        auto discount = b.input_arg(I64);
        auto base = price * (10000 - discount);
        b.output_arg(base / 10000);
    }
};

static inline ExpTsjitKernel<ExpAddKernel> exp_add_fn{exp_tsjit_context};

static void fill_add_inputs(int32_t *left, int32_t *right, int32_t *out) {
    for (size_t i = 0; i < 5; ++i) {
        left[i] = static_cast<int32_t>(i + 1);
        right[i] = static_cast<int32_t>(10 * (i + 1));
        out[i] = 0;
    }
}

static void require_add_output(const int32_t *out) {
    for (size_t i = 0; i < 5; ++i) {
        require_experimental(out[i] == static_cast<int32_t>(11 * (i + 1)), "add output");
    }
}

static void experimental_option_1(JitContext &ctx) {
    std::printf("1. jit.h manual lookup, identifier \"exp-manual-add\"\n");
    void *raw = ctx.build_and_compile("exp-manual-add", experimental_build_add);
    require_experimental(raw != nullptr, "build_and_compile returned null");
    auto fn = reinterpret_cast<void (*)(size_t, const int32_t *, const int32_t *, int32_t *)>(raw);
    int32_t left[5];
    int32_t right[5];
    int32_t out[5];
    fill_add_inputs(left, right, out);
    fn(5, left, right, out);
    require_add_output(out);
    void *again = ctx.find_cached_function("exp-manual-add");
    require_experimental(again == raw, "cache hit returns the same function");
}

static void experimental_option_2(JitContext &ctx) {
    using Sig = void(size_t, const int32_t *, const int32_t *, int32_t *);
    std::printf("2. jit.h FunctionHolder, identifier \"exp-holder-add\"\n");
    auto held = simjit::jit::vectorized_function<Sig>(ctx, "exp-holder-add", experimental_build_add);
    int32_t left[5];
    int32_t right[5];
    int32_t out[5];
    fill_add_inputs(left, right, out);
    held(5, left, right, out);
    require_add_output(out);
    auto found = simjit::jit::find_vectorized_function<Sig>(ctx, "exp-holder-add");
    require_experimental(found.has_value(), "find_vectorized_function missed");
}

static void experimental_option_3(JitContext &) {
    std::printf("3. tsjit.h manual compile_function, identifier \"exp-tsjit-manual-add\"\n");
    TsjitContext tctx{TsjitContext::EagerInit{}};
    auto outcome = tctx.compile_function("exp-tsjit-manual-add", experimental_build_add);
    require_experimental(outcome.has_value(), "tsjit compile_function failed");
    auto fn = reinterpret_cast<void (*)(size_t, const int32_t *, const int32_t *, int32_t *)>(outcome->fn);
    int32_t left[5];
    int32_t right[5];
    int32_t out[5];
    fill_add_inputs(left, right, out);
    fn(5, left, right, out);
    require_add_output(out);
}

static void experimental_option_4(JitContext &) {
    std::printf("4. tsjit.h SimjitFunction, identifier \"exp-simjit-add\"\n");
    TsjitContext tctx{TsjitContext::EagerInit{}};
    SimjitFunction<void(size_t, const int32_t *, const int32_t *, int32_t *)> kernel(tctx, "exp-simjit-add",
                                                                                     experimental_build_add);
    int32_t left[5];
    int32_t right[5];
    int32_t out[5];
    fill_add_inputs(left, right, out);
    kernel(5, left, right, out);
    require_add_output(out);
}

static void experimental_option_5(JitContext &) {
    std::printf("5. duckdb-like lazy kernel, name derived from the type\n");
    std::printf("   name = \"%.*s\"\n", static_cast<int>(exp_add_fn.name.size()), exp_add_fn.name.data());
    auto fn = exp_add_fn.Get();
    int32_t left[5];
    int32_t right[5];
    int32_t out[5];
    fill_add_inputs(left, right, out);
    fn(5, left, right, out);
    require_add_output(out);
}

static void experimental_option_6(JitContext &) {
    std::printf("6. CRTP kernel, fn and name owned by the parent\n");
    std::printf("   add name = \"%.*s\"\n", static_cast<int>(ExpAddCrtpKernel::fn.name.size()),
                ExpAddCrtpKernel::fn.name.data());
    std::printf("   net name = \"%.*s\"\n", static_cast<int>(ExpNetCrtpKernel::fn.name.size()),
                ExpNetCrtpKernel::fn.name.data());
    int32_t left[5];
    int32_t right[5];
    int32_t out[5];
    fill_add_inputs(left, right, out);
    ExpAddCrtpKernel::fn.Get()(5, left, right, out);
    require_add_output(out);
    int64_t price[4] = {100000, 200000, 50000, 300000};
    int64_t discount[4] = {1000, 2500, 0, 10000};
    int64_t net[4] = {};
    ExpNetCrtpKernel::fn.Get()(4, price, discount, net);
    require_experimental(net[0] == 90000, "net output 0");
    require_experimental(net[1] == 150000, "net output 1");
    require_experimental(net[2] == 50000, "net output 2");
    require_experimental(net[3] == 0, "net output 3");
}

int main() {
    exp_tsjit_context.init();
    JitContext ctx;
    void (*sections[])(JitContext &) = {experimental_option_1, experimental_option_2, experimental_option_3,
                                        experimental_option_4, experimental_option_5, experimental_option_6};
    size_t failures = 0;
    for (size_t i = 0; i < 6; ++i) {
        try {
            sections[i](ctx);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "experimental option %zu failed: %s\n", i + 1, e.what());
            ++failures;
        }
    }
    if (failures != 0) {
        std::printf("%zu of 6 experimental examples failed\n", failures);
        return 1;
    }
    std::printf("All 6 experimental examples passed\n");
    return 0;
}

#endif
