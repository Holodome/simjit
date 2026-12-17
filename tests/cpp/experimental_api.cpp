// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/overloads.h"
#include "simjit/tsjit.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

using namespace std::literals::string_view_literals;
using simjit::FunctionBuilder;
using simjit::jit::JitContext;
using simjit::tsjit::SimjitFunction;
using simjit::tsjit::TsjitContext;
using simjit::types::I32;
using simjit::types::I64;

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

template <typename Kernel> class ExpTsjitKernel : simjit::tsjit::SimjitFunctionBase {
    explicit ExpTsjitKernel(TsjitContext &ctx) noexcept
        : simjit::tsjit::SimjitFunctionBase{ctx, name, &Kernel::build} {}
    friend Kernel;
    template <typename K> friend class ExpKernel;

public:
    static constexpr std::string_view name = experimental_type_name<Kernel>();

    template <typename... A> void operator()(size_t n, A... args) {
        this->template invoke<typename Kernel::Sig>(n, args...);
    }
};

template <typename Kernel> class ExpKernel {
    ExpKernel() = default;
    friend Kernel;

public:
    static inline ExpTsjitKernel<Kernel> fn{exp_tsjit_context};
};

struct ExpAddKernel {
    using Sig = void(size_t, const int32_t *, const int32_t *, int32_t *);

    static void build(FunctionBuilder &b) {
        auto left = b.input_arg(I32);
        auto right = b.input_arg(I32);
        b.output_arg(left + right);
    }

    static inline ExpTsjitKernel<ExpAddKernel> fn{exp_tsjit_context};
};

static_assert(experimental_type_name<ExpAddKernel>().find("ExpAddKernel") != std::string_view::npos,
              "type name must contain the kernel name");

static void experimental_build_add(FunctionBuilder &b) {
    auto left = b.input_arg(I32);
    auto right = b.input_arg(I32);
    b.output_arg(left + right);
}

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

static struct ExpObjectAddKernel : ExpTsjitKernel<ExpObjectAddKernel> {
    using Sig = void(size_t, const int32_t *, const int32_t *, int32_t *);

    static void build(FunctionBuilder &b) {
        auto left = b.input_arg(I32);
        auto right = b.input_arg(I32);
        b.output_arg(left + right);
    }

    explicit ExpObjectAddKernel(TsjitContext &ctx) noexcept : ExpTsjitKernel{ctx} {}
} exp_object_add{exp_tsjit_context};

struct ExpDuckdbAddKernel {
    static void build(FunctionBuilder &b) {
        auto left = b.input_arg(I32);
        auto right = b.input_arg(I32);
        b.output_arg(left + right);
    }

    static inline simjit::tsjit::SimjitFunction<void(size_t, const int32_t *, const int32_t *, int32_t *)> fn{
        exp_tsjit_context, "exp-duckdb-add"sv, &ExpDuckdbAddKernel::build};
};

constexpr int32_t kExpAddLeft[5] = {1, 2, 3, 4, 5};
constexpr int32_t kExpAddRight[5] = {10, 20, 30, 40, 50};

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
    int32_t out[5] = {};
    fn(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
    void *again = ctx.find_cached_function("exp-manual-add");
    require_experimental(again == raw, "cache hit returns the same function");
}

static void experimental_option_2(JitContext &ctx) {
    using Sig = void(size_t, const int32_t *, const int32_t *, int32_t *);
    std::printf("2. jit.h FunctionHolder, identifier \"exp-holder-add\"\n");
    auto held = simjit::jit::vectorized_function<Sig>(ctx, "exp-holder-add", experimental_build_add);
    int32_t out[5] = {};
    held(5, kExpAddLeft, kExpAddRight, out);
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
    int32_t out[5] = {};
    fn(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
}

static void experimental_option_4(JitContext &) {
    std::printf("4. tsjit.h SimjitFunction, identifier \"exp-simjit-add\"\n");
    TsjitContext tctx{TsjitContext::EagerInit{}};
    SimjitFunction<void(size_t, const int32_t *, const int32_t *, int32_t *)> kernel(tctx, "exp-simjit-add",
                                                                                     experimental_build_add);
    int32_t out[5] = {};
    kernel(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
}

static void experimental_option_4b(JitContext &) {
    std::printf("4b. current duckdb style: Sig at the fn variable, hand-typed name\n");
    int32_t out[5] = {};
    ExpDuckdbAddKernel::fn(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
}

static void experimental_option_5(JitContext &) {
    std::printf("5. type-named lazy kernel: Sig in the struct, name from the type\n");
    std::printf("   name = \"%.*s\"\n", static_cast<int>(ExpAddKernel::fn.name.size()), ExpAddKernel::fn.name.data());
    int32_t out[5] = {};
    ExpAddKernel::fn(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
}

static void experimental_option_6(JitContext &) {
    std::printf("6. CRTP kernel, fn and name owned by the parent\n");
    std::printf("   add name = \"%.*s\"\n", static_cast<int>(ExpAddCrtpKernel::fn.name.size()),
                ExpAddCrtpKernel::fn.name.data());
    std::printf("   net name = \"%.*s\"\n", static_cast<int>(ExpNetCrtpKernel::fn.name.size()),
                ExpNetCrtpKernel::fn.name.data());
    int32_t out[5] = {};
    ExpAddCrtpKernel::fn(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
    constexpr int64_t price[4] = {100000, 200000, 50000, 300000};
    constexpr int64_t discount[4] = {1000, 2500, 0, 10000};
    int64_t net[4] = {};
    ExpNetCrtpKernel::fn(4, price, discount, net);
    require_experimental(net[0] == 90000, "net output 0");
    require_experimental(net[1] == 150000, "net output 1");
    require_experimental(net[2] == 50000, "net output 2");
    require_experimental(net[3] == 0, "net output 3");
}

static void experimental_option_5b(JitContext &) {
    std::printf("5b. single-declaration kernel object, state in the instance\n");
    std::printf("   name = \"%.*s\"\n", static_cast<int>(exp_object_add.name.size()), exp_object_add.name.data());
    int32_t out[5] = {};
    exp_object_add(5, kExpAddLeft, kExpAddRight, out);
    require_add_output(out);
}

int main() {
    exp_tsjit_context.init();
    JitContext ctx;
    void (*sections[])(JitContext &) = {experimental_option_1,  experimental_option_2,  experimental_option_3,
                                        experimental_option_4,  experimental_option_4b, experimental_option_5,
                                        experimental_option_5b, experimental_option_6};
    constexpr size_t kSectionCount = sizeof(sections) / sizeof(sections[0]);
    size_t failures = 0;
    for (size_t i = 0; i < kSectionCount; ++i) {
        try {
            sections[i](ctx);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "experimental option %zu failed: %s\n", i + 1, e.what());
            ++failures;
        }
    }
    if (failures != 0) {
        std::printf("%zu of %zu experimental examples failed\n", failures, kSectionCount);
        return 1;
    }
    std::printf("All %zu experimental examples passed\n", kSectionCount);
    return 0;
}

#endif
