// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/asmjit.h"
#include "simjit/compiler.h"
#include "simjit/core/hir.h"
#include "simjit/core/mir.h"
#include "simjit/jit.h"
#include "simjit/overloads.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace simjit;
using namespace simjit::jit;
using namespace simjit::types;

#if SIMJIT_ASMJIT_BACKEND
static void require_api_rt(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error(std::string("api rt failed: ") + message); }
}

static JitContext &&api_rt_move_ref(JitContext &ctx) {
    return static_cast<JitContext &&>(ctx);
}

static void require_api_rt_contains(const std::string &text, const char *needle, const char *message) {
    require_api_rt(text.find(needle) != std::string::npos, message);
}

static void require_api_rt_identifier(const std::vector<std::string> &identifiers, const char *needle,
                                      const char *message) {
    for (const std::string &identifier : identifiers) {
        if (identifier == needle) { return; }
    }
    throw std::runtime_error(std::string("api rt failed: ") + message);
}

static void require_api_rt_error_info(const ErrorInfo &info, ErrorModule module, ErrorKind kind, ErrorSubKind subkind,
                                      const char *message) {
    require_api_rt(info.module == module, message);
    require_api_rt(info.kind == kind, message);
    require_api_rt(info.subkind == subkind, message);
}

template <typename Fn>
static ErrorInfo expect_api_rt_simjit_error(Fn fn, ErrorModule module, ErrorKind kind, ErrorSubKind subkind,
                                            const char *message) {
    try {
        fn();
    } catch (const SimjitException &e) {
        ErrorInfo info = e.info();
        require_api_rt_error_info(info, module, kind, subkind, message);
        return info;
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("api rt failed: ") + message + " (unexpected std::exception: " + e.what() +
                                 ")");
    } catch (...) {
        throw std::runtime_error(std::string("api rt failed: ") + message + " (unexpected non-std exception)");
    }

    throw std::runtime_error(std::string("api rt failed: ") + message + " (expected exception)");
}

static void api_rt_build_sum_i32(FunctionBuilder &b) {
    Value src = b.input_arg(I32);
    Argument dst = b.arg(I32);
    b.sum(src, dst);
}

static void api_rt_build_scaled_sum_i64(FunctionBuilder &b) {
    Value src = b.input_arg(I32);
    Argument dst = b.arg(I64);
    b.sum(b.mul(b.sext(src, I64), b.i64(123)), dst);
}

static void api_rt_build_many_outputs(FunctionBuilder &b) {
    Value src = b.input_arg(I32);
    for (size_t i = 0; i < BuildLimits{}.max_vector_roots + 1; ++i) {
        b.output_arg(src);
    }
}

static void api_rt_raw_build_callbacks() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    int32_t offset = 7;
    void *temporary_lambda = ctx.build_and_compile("api-rt-temporary-builder", [offset](FunctionBuilder &b) {
        Value src = b.input_arg(I32);
        b.sum(b.add(src, b.i32(offset)), b.arg(I32));
    });
    require_api_rt(temporary_lambda != nullptr, "temporary builder lambda");

    auto mutable_builder = [offset](FunctionBuilder &b) mutable {
        Value src = b.input_arg(I32);
        b.sum(b.add(src, b.i32(offset)), b.arg(I32));
    };
    void *mutable_callable = ctx.build_and_compile("api-rt-mutable-builder", mutable_builder);
    require_api_rt(mutable_callable != nullptr, "mutable builder callable");

    const auto const_builder = [](FunctionBuilder &b) { api_rt_build_sum_i32(b); };
    void *const_callable = ctx.build_and_compile("api-rt-const-builder", const_builder);
    require_api_rt(const_callable != nullptr, "const builder callable");
}

static Arch api_rt_host_arch() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return Arch::Arm64_NEON;
#elif defined(__x86_64__) || defined(_M_X64)
    return Arch::Amd64_AVX512;
#else
#error "Unsupported public API test host architecture"
#endif
}

static bool api_rt_host_supports_vectorization() {
    AsmjitSession session(Arch::Native);
    return session.host_supports_vectorization();
}

template <typename BuildFn>
static void require_api_rt_cascade_scalar_special_op(hir::SpecialOp expected, BuildFn build_fn, const char *message) {
    MemoryArena arena{};
    CompilationContext context{arena, "cascade-lake", CodeTransformations::Default, Arch::Amd64_AVX512};
    hir::SpecialOp ice_lake = hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512);
    context.host_supported_vector_special_ops =
        ice_lake & ~(hir::SpecialOp::SmallPack | hir::SpecialOp::ArbitraryBitPermute | hir::SpecialOp::I8ConstantShift |
                     hir::SpecialOp::SmallPopcount | hir::SpecialOp::LargePopcount);
    FunctionBuilder builder{context};
    build_fn(builder);
    hir::Function *fn = builder.build();
    require_api_rt(fn->is_scalar_only(), message);
    require_api_rt(bool(fn->unsupported_vector_special_ops() & expected), message);
}

static void api_rt_special_op_capabilities() {
    using hir::SpecialOp;

    SpecialOp ice_lake = hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512);
    require_api_rt(bool(ice_lake & SpecialOp::SmallPack), "Ice Lake small pack capability");
    require_api_rt(bool(ice_lake & SpecialOp::ArbitraryBitPermute), "Ice Lake GFNI capability");
    require_api_rt(bool(ice_lake & SpecialOp::SmallPopcount), "Ice Lake small popcount capability");
    require_api_rt(bool(ice_lake & SpecialOp::LargePopcount), "Ice Lake large popcount capability");

    SpecialOp arm = hir::supported_vector_special_ops_for_arch(Arch::Arm64_NEON);
    require_api_rt(bool(arm & SpecialOp::SmallPack), "Arm small pack capability");
    require_api_rt(bool(arm & SpecialOp::SmallPopcount), "Arm small popcount capability");
    require_api_rt(bool(arm & SpecialOp::LargePopcount), "Arm large popcount capability");
    require_api_rt(!bool(arm & SpecialOp::ArbitraryBitPermute), "Arm arbitrary bit permute capability");

    MemoryArena scalar_arena{};
    CompilationContext scalar_context{scalar_arena, "cascade-lake", CodeTransformations::Default, Arch::Amd64_AVX512};
    // Synthetic Cascade Lake host mask: retain the AVX-512 baseline but exclude the Ice Lake extensions.
    scalar_context.host_supported_vector_special_ops =
        ice_lake & ~(SpecialOp::SmallPack | SpecialOp::ArbitraryBitPermute | SpecialOp::I8ConstantShift |
                     SpecialOp::SmallPopcount | SpecialOp::LargePopcount);
    FunctionBuilder scalar_builder{scalar_context};
    scalar_builder.pack(scalar_builder.input_arg(I8), scalar_builder.input_predicate_arg(), scalar_builder.arg(I8),
                        scalar_builder.arg(I64));
    hir::Function *scalar_fn = scalar_builder.build();
    require_api_rt(scalar_fn->is_scalar_only(), "Cascade small pack forces scalar");
    require_api_rt(bool(scalar_fn->unsupported_vector_special_ops() & SpecialOp::SmallPack),
                   "Cascade small pack reason");
    require_api_rt_contains(hir::print_function(scalar_fn), "unsupported-vector-special-ops=small-pack",
                            "Cascade special op HIR report");

    require_api_rt_cascade_scalar_special_op(
        SpecialOp::SmallPopcount, [](FunctionBuilder &b) { b.output_arg(b.popcnt(b.input_arg(I8))); },
        "Cascade small popcount forces scalar");
    require_api_rt_cascade_scalar_special_op(
        SpecialOp::LargePopcount, [](FunctionBuilder &b) { b.output_arg(b.popcnt(b.input_arg(I32))); },
        "Cascade large popcount forces scalar");
    require_api_rt_cascade_scalar_special_op(
        SpecialOp::ArbitraryBitPermute,
        [](FunctionBuilder &b) { b.output_arg(b.permute_i8_bits(b.input_arg(I8), 1, 2, 3, 4, 5, 6, 7, 0)); },
        "Cascade arbitrary bit permute forces scalar");
    require_api_rt_cascade_scalar_special_op(
        SpecialOp::I8ConstantShift, [](FunctionBuilder &b) { b.output_arg(b.sll(b.input_arg(I8), b.i8(1))); },
        "Cascade i8 constant shift forces scalar");

    MemoryArena vector_arena{};
    CompilationContext vector_context{vector_arena, "cascade-lake", CodeTransformations::Default, Arch::Amd64_AVX512};
    vector_context.host_supported_vector_special_ops = scalar_context.host_supported_vector_special_ops;
    FunctionBuilder vector_builder{vector_context};
    vector_builder.output_arg(vector_builder.input_arg(I32));
    hir::Function *vector_fn = vector_builder.build();
    require_api_rt(!vector_fn->is_scalar_only(), "Cascade baseline vector HIR remains eligible");
}

static void api_rt_sum() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto outcome = ctx.compile_function("api-rt-sum", api_rt_build_sum_i32);
    require_api_rt(outcome.has_value(), "core miss compile");
    require_api_rt(outcome->fn != nullptr, "core miss function");
    require_api_rt(outcome->duration_ns > 0, "successful compilation timing");

    auto func =
        vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-sum", api_rt_build_sum_i32);
    (void)func;

    auto cached = find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-sum");
    require_api_rt(cached.has_value(), "sum cache hit");

    auto hit = ctx.compile_function("api-rt-sum", api_rt_build_sum_i32);
    require_api_rt(hit.has_value(), "core cache hit");
    require_api_rt(hit->fn == outcome->fn, "core cache hit function");
    require_api_rt(hit->duration_ns == 0, "cache hit skips compile timing");

    int32_t input[1000];
    for (int32_t i = 0; i < 1000; ++i) {
        input[i] = i;
    }

    int32_t output = 0;
    func(1000, input, &output);
    require_api_rt(output == 499500, "sum result");
}

static void api_rt_vectorized_function_types() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto typed =
        vectorized_function<void(size_t, const int32_t *, int32_t *)>(ctx, "api-rt-typed-sum", api_rt_build_sum_i32);
    auto hybrid = vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I64>)>(ctx, "api-rt-hybrid-scaled",
                                                                                      api_rt_build_scaled_sum_i64);
    require_api_rt(
        find_vectorized_function<void(size_t, const int32_t *, int32_t *)>(ctx, "api-rt-typed-sum").has_value(),
        "typed cache hit");
    require_api_rt(!find_vectorized_function<void(size_t, const int32_t *, int32_t *)>(ctx, "api-rt-typed-missing"),
                   "typed cache miss");

    int32_t input[1000];
    for (int32_t i = 0; i < 1000; ++i) {
        input[i] = i;
    }

    int32_t output = 0;
    typed(1000, input, &output);
    require_api_rt(output == 499500, "typed sum result");

    int64_t scaled = 0;
    hybrid(1000, input, &scaled);
    require_api_rt(scaled == 499500 * 123, "hybrid scaled result");

    auto wrong_count =
        try_vectorized_function<void(size_t, const int32_t *)>(ctx, "api-rt-typed-wrong-count", api_rt_build_sum_i32);
    require_api_rt(!wrong_count, "typed wrong prototype should fail");
    require_api_rt_error_info(wrong_count.error().info, ErrorModule::JIT, ErrorKind::JitFailure,
                              ErrorSubKind::ArgumentMismatch, "typed wrong prototype error info");

    auto role_mismatch = try_vectorized_function<void(size_t, const int32_t *, OutputScalar<I32>)>(
        ctx, "api-rt-hybrid-role", [](FunctionBuilder &b) {
            auto src = b.input_arg(I32);
            auto dst = b.arg(I32);
            b.output_arg(src + b.load(dst));
        });
    require_api_rt(!role_mismatch, "hybrid pinned role mismatch should fail");
    require_api_rt_error_info(role_mismatch.error().info, ErrorModule::JIT, ErrorKind::JitFailure,
                              ErrorSubKind::ArgumentMismatch, "hybrid pinned role error info");
}

static void api_rt_try_compile_and_debug() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    DebugCapture capture{};
    capture.on_error = true;
    capture.stages = DebugStage::HIR;

    auto wrong_arg_count =
        try_vectorized_function<void(size_t, InputArr<I32>)>(ctx, "api-rt-wrong-count", api_rt_build_sum_i32, &capture);
    require_api_rt(!wrong_arg_count, "wrong prototype should fail");
    require_api_rt_error_info(wrong_arg_count.error().info, ErrorModule::JIT, ErrorKind::JitFailure,
                              ErrorSubKind::ArgumentMismatch, "wrong prototype error info");
    require_api_rt(!wrong_arg_count.error().snapshot.hir.empty(), "debug HIR should be captured on error");
}

static void api_rt_serialized_debug_stage() {
#if SIMJIT_ENABLE_SERIALIZATION
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    DebugCapture capture{};
    capture.on_success = true;
    capture.stages = DebugStage::Serialized;

    DebugSnapshot snapshot;
    auto outcome =
        ctx.compile_function("api-rt-serialized-debug-stage", api_rt_build_sum_i32, nullptr, &capture, &snapshot);
    require_api_rt(outcome.has_value(), "serialized debug stage compile");
    require_api_rt(snapshot.hir.empty(), "serialized debug stage does not capture HIR");
    require_api_rt(!snapshot.serialized.empty(), "serialized debug stage captures serialized HIR");
#endif
}

static void api_rt_try_compile_generic_error() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto result = try_vectorized_function<void(size_t, InputArr<I32>)>(
        ctx, "api-rt-std-exception", [](FunctionBuilder &) { throw std::runtime_error("builder exploded"); });

    require_api_rt(!result, "std::exception should be returned as expected error");
    require_api_rt_error_info(result.error().info, ErrorModule::Generic, ErrorKind::InternalInvariant,
                              ErrorSubKind::ExternalFailure, "std::exception error info");
    require_api_rt_contains(result.error().info.message, "builder exploded", "std::exception message");

    Statistics stats = ctx.statistics();
    require_api_rt(stats.compilation_attempts == 1, "std::exception attempt count");
    require_api_rt(stats.compilation_failures == 1, "std::exception failure count");
    require_api_rt(stats.compilation_successes == 0, "std::exception success count");
}

static void api_rt_cache_and_casts() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto sum_func = vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-cache-sum",
                                                                                        api_rt_build_sum_i32);
    auto scaled_func = vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I64>)>(ctx, "api-rt-cache-scaled",
                                                                                           api_rt_build_scaled_sum_i64);

    int32_t input[1000];
    for (int32_t i = 0; i < 1000; ++i) {
        input[i] = i;
    }

    int32_t sum = 0;
    int64_t scaled = 0;
    sum_func(1000, input, &sum);
    scaled_func(1000, input, &scaled);

    require_api_rt(sum == 499500, "cached sum result");
    require_api_rt(scaled == 61438500, "scaled i64 sum result");

    ctx.delete_cached_function("api-rt-cache-scaled");
}

static void api_rt_cache_error_paths() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto sum_func = vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-cache-errors",
                                                                                        api_rt_build_sum_i32);
    (void)sum_func;

    require_api_rt(ctx.find_cached_function("api-rt-cache-errors") != nullptr, "raw cache hit");
    require_api_rt(ctx.find_cached_function("api-rt-missing") == nullptr, "raw cache miss");

    auto cached = find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-cache-errors");
    require_api_rt(cached.has_value(), "typed cache hit");
    auto missing = find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-missing");
    require_api_rt(!missing.has_value(), "typed cache miss");

    ErrorInfo count_mismatch = expect_api_rt_simjit_error(
        [&]() { (void)find_vectorized_function<void(size_t, InputArr<I32>)>(ctx, "api-rt-cache-errors"); },
        ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::ArgumentMismatch, "cached argument count mismatch");
    require_api_rt_contains(count_mismatch.message, "Argument count mismatch", "count mismatch message");

    ErrorInfo role_mismatch = expect_api_rt_simjit_error(
        [&]() { (void)find_vectorized_function<void(size_t, InputConst<I32>, int32_t *)>(ctx, "api-rt-cache-errors"); },
        ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::ArgumentMismatch, "cached argument role mismatch");
    require_api_rt_contains(role_mismatch.message, "role mismatch", "role mismatch message");

    ErrorInfo type_mismatch = expect_api_rt_simjit_error(
        [&]() {
            (void)find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I64>)>(ctx, "api-rt-cache-errors");
        },
        ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::ArgumentMismatch, "cached argument type mismatch");
    require_api_rt_contains(type_mismatch.message, "type mismatch", "type mismatch message");

    require_api_rt(ctx.delete_cached_function("api-rt-cache-errors"), "delete cached function");
    require_api_rt(!ctx.delete_cached_function("api-rt-cache-errors"), "delete missing cached function");
}

static void api_rt_cache_limit_error() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    BuildLimits limits = ctx.build_limits();
    limits.max_cached_functions = 0;
    ctx.set_build_limits(limits);

    ErrorInfo info = expect_api_rt_simjit_error(
        [&]() {
            (void)vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-cache-limit",
                                                                                      api_rt_build_sum_i32);
        },
        ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::CacheLimitExceeded, "cache limit exceeded");
    require_api_rt_contains(info.message, "JIT function cache is full", "cache limit message");

    Statistics stats = ctx.statistics();
    require_api_rt(stats.function_count == 0, "cache limit function count");
    require_api_rt(stats.compilation_attempts == 1, "cache limit attempt count");
    require_api_rt(stats.compilation_failures == 1, "cache limit failure count");
    require_api_rt(stats.compilation_successes == 0, "cache limit success count");
}

static void api_rt_vectorized_policy_error() {
    JitContext ctx{};
    if (!api_rt_host_supports_vectorization()) {
        ErrorInfo info = expect_api_rt_simjit_error(
            [&]() { ctx.set_policy(CompilePolicy::Vectorized); }, ErrorModule::JIT, ErrorKind::JitFailure,
            ErrorSubKind::UnsupportedHostFeature, "vectorized policy host capability");
        require_api_rt_contains(info.message, "does not support vectorization", "vectorized policy host message");
        require_api_rt(ctx.policy() == CompilePolicy::BestEffort, "rejected vectorized policy leaves policy unchanged");
        return;
    }
    ctx.set_policy(CompilePolicy::Vectorized);

    ErrorInfo info = expect_api_rt_simjit_error(
        [&]() {
            (void)vectorized_function<void(size_t, InputArr<I32>, OutputArr<I32>)>(ctx, "api-rt-vectorized-scalar-only",
                                                                                   [](FunctionBuilder &b) {
                                                                                       b.scalar_only();
                                                                                       b.output_arg(b.input_arg(I32));
                                                                                   });
        },
        ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::UnsupportedFeature, "vectorized scalar-only function");
    require_api_rt_contains(info.message, "only scalar", "vectorized scalar-only message");
}

static void api_rt_best_effort_records_vectorization_error() {
    JitContext ctx{};

    DebugCapture capture{};
    capture.on_success = true;
    capture.stages = static_cast<DebugStage>(0);

    DebugSnapshot snapshot;
    auto outcome = ctx.compile_function("api-rt-best-effort-vectorization-error", api_rt_build_many_outputs, nullptr,
                                        &capture, &snapshot);
    require_api_rt(outcome.has_value(), "best-effort fallback compile");
    require_api_rt(outcome->fn != nullptr, "best-effort fallback function pointer");
    if (api_rt_host_supports_vectorization()) {
        require_api_rt(!outcome->vectorized, "too-many-roots fallback is scalar");
        require_api_rt(!snapshot.vectorization_exception.empty(), "recorded vectorization error");
        require_api_rt_contains(snapshot.vectorization_exception, "too many roots", "vectorization error details");
    } else {
        require_api_rt(snapshot.vectorization_exception.empty(), "no vectorization attempt without host support");
    }
}

static void api_rt_raw_call_errors() {
    expect_api_rt_simjit_error([&]() { call_fn_ptr(nullptr, 0, nonstd::span<void *>{nullptr, 0}); }, ErrorModule::JIT,
                               ErrorKind::JitFailure, ErrorSubKind::LimitExceeded, "empty raw call args");

    std::array<void *, MaxFunctionArgumentCount + 1> too_many_args{};
    expect_api_rt_simjit_error(
        [&]() { call_fn_ptr(nullptr, 0, nonstd::span<void *>{too_many_args.data(), too_many_args.size()}); },
        ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::LimitExceeded, "too many raw call args");
}

static void api_rt_bug_report() {
    JitContext empty_ctx{};
    std::string empty_report = empty_ctx.bug_report();
    require_api_rt_contains(empty_report, "policy: best-effort", "empty bug report policy");
    require_api_rt_contains(empty_report, "function_identifiers: <empty>", "empty bug report identifiers");
    require_api_rt_contains(snapshot_report(DebugSnapshot{}), "=== HIR ===\n<empty>", "empty snapshot report section");

    if (api_rt_host_supports_vectorization()) {
        JitContext vectorized_ctx{};
        vectorized_ctx.set_policy(CompilePolicy::Vectorized);
        require_api_rt_contains(vectorized_ctx.bug_report(), "policy: vectorized", "vectorized bug report policy");
    }

    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    DebugCapture capture{};
    capture.on_success = true;
    capture.stages = DebugStage::All;

    DebugSnapshot snapshot;
    auto outcome = ctx.compile_function("api-rt-bug-report", api_rt_build_sum_i32, nullptr, &capture, &snapshot);
    require_api_rt(outcome.has_value(), "bug report compile");
    require_api_rt(!snapshot.hir.empty(), "bug report HIR capture");
#if SIMJIT_ENABLE_SERIALIZATION
    require_api_rt(!snapshot.serialized.empty(), "bug report serialized HIR capture");
#endif
    require_api_rt(!snapshot.mir.empty(), "bug report MIR capture");
    require_api_rt(!snapshot.asm_code.empty(), "bug report ASM capture");
    require_api_rt(!snapshot.machine_code.empty(), "bug report machine code capture");

    std::string report = ctx.bug_report();
    require_api_rt_contains(report, "policy: scalar", "bug report scalar policy");
    require_api_rt_contains(report, "- api-rt-bug-report", "bug report identifier");

    std::string snapshot_text = snapshot_report(snapshot);
    require_api_rt_contains(snapshot_text, "=== HIR ===", "snapshot report HIR section");
    require_api_rt_contains(snapshot_text, "=== MIR ===", "snapshot report MIR section");
    require_api_rt_contains(snapshot_text, "=== ASM ===", "snapshot report ASM section");
    require_api_rt_contains(snapshot_text, "=== machine code ===", "snapshot report machine code section");

    DebugCapture error_capture{};
    error_capture.on_error = true;
    error_capture.stages = DebugStage::HIR;
    ScalarDataType types[] = {I32};
    JitArgumentRole roles[] = {JitArgumentRole::InputArray};
    CallerInfo caller{types, roles, 1};
    auto failed = ctx.compile_function("api-rt-bug-report-failure", api_rt_build_sum_i32, &caller, &error_capture);
    require_api_rt(!failed, "bug report failure compile");
    std::string failure_text = failure_report(failed.error());
    require_api_rt_contains(failure_text, "=== error ===", "failure report error section");
    require_api_rt_contains(failure_text, "=== HIR ===", "failure report HIR section");
}

static void api_rt_core_error_parity() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    ScalarDataType types[] = {I32};
    JitArgumentRole roles[] = {JitArgumentRole::InputArray};
    CallerInfo caller{types, roles, 1};

    ErrorInfo thrown_info = expect_api_rt_simjit_error(
        [&]() { (void)ctx.build_and_compile("api-rt-parity", api_rt_build_sum_i32, &caller); }, ErrorModule::JIT,
        ErrorKind::JitFailure, ErrorSubKind::ArgumentMismatch, "throwing flavor error");

    auto failed = ctx.compile_function("api-rt-parity", api_rt_build_sum_i32, &caller);
    require_api_rt(!failed, "core flavor error");
    require_api_rt_error_info(failed.error().info, ErrorModule::JIT, ErrorKind::JitFailure,
                              ErrorSubKind::ArgumentMismatch, "core flavor error info");
    require_api_rt(thrown_info.message == failed.error().info.message, "parity error message");
    require_api_rt(failed.error().duration_ns > 0, "failure compilation timing");
    require_api_rt(failed.error().snapshot.hir.empty(), "no capture leaves failure snapshot empty");
}

static void api_rt_jit_context_arch_constructor() {
    JitContext ctx{api_rt_host_arch()};
    ctx.set_policy(CompilePolicy::Scalar);

    auto func = vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "api-rt-arch-ctor",
                                                                                    api_rt_build_sum_i32);

    int32_t input[3] = {7, 8, 9};
    int32_t output = 0;
    func(3, input, &output);
    require_api_rt(output == 24, "arch constructor function result");
    require_api_rt(ctx.statistics().function_count == 1, "arch constructor function count");
}

static void api_rt_jit_context_move_constructor() {
    static_assert(!std::is_copy_constructible_v<JitContext>, "JitContext must not be copy constructible");
    static_assert(!std::is_copy_assignable_v<JitContext>, "JitContext must not be copy assignable");
    static_assert(std::is_move_constructible_v<JitContext>, "JitContext must be move constructible");
    static_assert(std::is_move_assignable_v<JitContext>, "JitContext must be move assignable");

    JitContext source{};
    source.set_policy(CompilePolicy::Scalar);
    source.set_transformations(CodeTransformations::No);
    BuildLimits limits = source.build_limits();
    limits.max_cached_functions = 4;
    source.set_build_limits(limits);

    auto original = vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(source, "api-rt-move-ctor",
                                                                                        api_rt_build_sum_i32);
    (void)original;
    require_api_rt(source.statistics().function_count == 1, "move ctor source function count before move");

    JitContext moved{std::move(source)};

    require_api_rt(moved.policy() == CompilePolicy::Scalar, "move ctor policy");
    require_api_rt(moved.transformations() == CodeTransformations::No, "move ctor transformations");
    require_api_rt(moved.build_limits().max_cached_functions == 4, "move ctor build limits");
    require_api_rt(moved.statistics().function_count == 1, "move ctor moved function count");
    require_api_rt_identifier(moved.function_identifiers(), "api-rt-move-ctor", "move ctor function identifier");

    auto cached = find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(moved, "api-rt-move-ctor");
    require_api_rt(cached.has_value(), "move ctor typed cache lookup");

    int32_t input[4] = {1, 2, 3, 4};
    int32_t output = 0;
    cached.value()(4, input, &output);
    require_api_rt(output == 10, "move ctor cached function result");

    require_api_rt(moved.delete_cached_function("api-rt-move-ctor"), "move ctor delete cached function");
    require_api_rt(moved.statistics().function_count == 0, "move ctor function count after delete");
}

static void api_rt_jit_context_move_assignment() {
    JitContext old_owner{};
    old_owner.set_policy(CompilePolicy::Scalar);
    (void)vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(old_owner, "api-rt-move-assign-old",
                                                                              api_rt_build_sum_i32);
    require_api_rt(old_owner.statistics().function_count == 1, "move assignment old owner function count");

    JitContext source{};
    source.set_policy(CompilePolicy::Scalar);
    (void)vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(source, "api-rt-move-assign-new",
                                                                              api_rt_build_sum_i32);
    require_api_rt(source.statistics().function_count == 1, "move assignment source function count before move");

    old_owner = std::move(source);

    require_api_rt(old_owner.policy() == CompilePolicy::Scalar, "move assignment policy");
    require_api_rt(old_owner.statistics().function_count == 1, "move assignment moved function count");
    require_api_rt_identifier(old_owner.function_identifiers(), "api-rt-move-assign-new",
                              "move assignment new function identifier");
    require_api_rt(old_owner.find_cached_function("api-rt-move-assign-old") == nullptr,
                   "move assignment old cache replaced");

    auto cached =
        find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(old_owner, "api-rt-move-assign-new");
    require_api_rt(cached.has_value(), "move assignment typed cache lookup");

    int32_t input[5] = {5, 4, 3, 2, 1};
    int32_t output = 0;
    cached.value()(5, input, &output);
    require_api_rt(output == 15, "move assignment cached function result");

    old_owner = api_rt_move_ref(old_owner);
    require_api_rt(old_owner.statistics().function_count == 1, "self move assignment keeps function count");
    auto cached_after_self_move =
        find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(old_owner, "api-rt-move-assign-new");
    require_api_rt(cached_after_self_move.has_value(), "self move assignment keeps cache entry");

    old_owner.clear();
    require_api_rt(old_owner.policy() == CompilePolicy::Scalar, "move assignment clear preserves policy");
    require_api_rt(old_owner.statistics().function_count == 0, "move assignment clear function count");
}

static void api_rt_bitmask_roundtrip() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto isnan_func =
        vectorized_function<void(size_t, InputArr<F32>, OutputArr<I1>)>(ctx, "api-rt-isnan", [](FunctionBuilder &b) {
            Value x = b.input_arg(F32);
            Argument dst = b.arg(I1);
            b.store(b.isnan(x), dst);
        });

    auto count_func = vectorized_function<void(size_t, InputArr<I1>, OutputScalar<I64>)>(
        ctx, "api-rt-count-bits", [](FunctionBuilder &b) {
            Predicate x = b.input_predicate_arg();
            Argument dst = b.arg(I64);
            b.countif(x, dst);
        });

    float input[1000];
    for (int i = 0; i < 1000; ++i) {
        input[i] = (i % 2 == 0) ? static_cast<float>(i) : std::numeric_limits<float>::quiet_NaN();
    }

    uint8_t bits[(1000 + 7) / 8] = {};
    isnan_func(1000, input, reinterpret_cast<Bitmask *>(bits));

    int64_t count = 0;
    count_func(1000, reinterpret_cast<Bitmask *>(bits), &count);
    require_api_rt(count == 500, "bitmask count");
}

static void api_rt_transform_and_aggregate() {
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto func = vectorized_function<void(size_t, InputArr<I32>, OutputArr<I32>, OutputScalar<I64>, OutputScalar<I32>,
                                         OutputScalar<I32>)>(ctx, "api-rt-transform-aggregate", [](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        Argument transformed_out = b.arg(I32);
        Argument sum_out = b.arg(I64);
        Argument min_out = b.arg(I32);
        Argument max_out = b.arg(I32);

        Predicate cond = b.cmp_gt(x, b.i32(100));
        Value transformed = b.select(cond, b.add(b.mul(x, b.i32(3)), b.i32(10)), b.sub(b.mul(x, b.i32(2)), b.i32(5)));

        b.store(transformed, transformed_out);
        b.sum_if(b.sext(transformed, I64), b.cmp_gt(transformed, b.i32(50)), sum_out);
        b.min_agg(transformed, min_out);
        b.max_agg_if(transformed, b.cmp_lt(transformed, b.i32(200)), max_out);
    });

    constexpr int N = 1000;
    int32_t input[N];
    int32_t transformed[N] = {};
    int64_t sum = 0;
    int32_t min_value = 0;
    int32_t max_value = 0;

    for (int i = 0; i < N; ++i) {
        input[i] = i;
    }

    func(N, input, transformed, &sum, &min_value, &max_value);

    int64_t expected_sum = 0;
    int32_t expected_min = std::numeric_limits<int32_t>::max();
    int32_t expected_max = std::numeric_limits<int32_t>::min();
    for (int i = 0; i < N; ++i) {
        int32_t expected = input[i] > 100 ? input[i] * 3 + 10 : input[i] * 2 - 5;
        require_api_rt(transformed[i] == expected, "transformed output");
        if (expected > 50) { expected_sum += expected; }
        if (expected < expected_min) { expected_min = expected; }
        if (expected < 200 && expected > expected_max) { expected_max = expected; }
    }

    require_api_rt(sum == expected_sum, "transform aggregate sum");
    require_api_rt(min_value == expected_min, "transform aggregate min");
    require_api_rt(max_value == expected_max, "transform aggregate max");
}
#endif

static void api_rt_load_deinterleave() {
    using hir::SpecialOp;

    // Repeated calls share lane steps (CSE), and the carrier keeps its explicit
    // interleaved-half declaration.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg_interleaved(I32);
        DeinterleavedPair first = builder.load2(src);
        DeinterleavedPair second = builder.load2(src);
        require_api_rt(first.even.step_ == second.even.step_, "deinterleave even lane CSE");
        require_api_rt(first.odd.step_ == second.odd.step_, "deinterleave odd lane CSE");
        require_api_rt(first.even.step_ != first.odd.step_, "deinterleave lanes are distinct steps");
        builder.store(builder.add(first.even, builder.i32(1)), builder.arg(I32));
        builder.store(second.odd, builder.arg(I32));
        hir::Function *fn = builder.build();
        require_api_rt(fn->args[src.idx_].dtype == I64 && fn->args[src.idx_].interleaved &&
                           fn->args[src.idx_].interleaved_half_dtype == I32,
                       "deinterleave carrier declaration");
        size_t lane_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                if (!step->is(hir::StepKind::LoadDeinterleave)) { return; }
                auto &data = step->step_data<hir::StepKind::LoadDeinterleave>();
                require_api_rt(data.lane_count == 2, "deinterleave lane count is 2");
                require_api_rt(data.lane < data.lane_count, "deinterleave lane index in range");
                ++lane_count;
            });
        }
        require_api_rt(lane_count == 2, "CSE collapses repeated deinterleave to two lane steps");
    }

    // x86 vectorizes deinterleave through vpermi2var.
    {
        SpecialOp x86_ops = hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512);
        require_api_rt(bool(x86_ops & SpecialOp::SmallDeinterleave), "x86 small deinterleave capability");
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        FunctionBuilder builder{context};
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        builder.store(pair.even, builder.arg(I32));
        builder.store(pair.odd, builder.arg(I32));
        hir::Function *fn = builder.build();
        require_api_rt(!fn->is_scalar_only(), "x86 deinterleave vectorizes");
    }

    // i8 lanes require VBMI; hosts without it stage them to scalar while wider lanes stay vectorized.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        context.host_supported_vector_special_ops =
            hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512) & ~SpecialOp::SmallDeinterleave;
        FunctionBuilder builder{context};
        DeinterleavedPair i8_pair = builder.load2(builder.arg_interleaved(I8));
        builder.store(i8_pair.even, builder.arg(I8));
        builder.store(i8_pair.odd, builder.arg(I8));
        builder.store(builder.load2(builder.arg_interleaved(I32)).even, builder.arg(I32));
        hir::Function *fn = builder.build();
        require_api_rt(bool(fn->special_ops & SpecialOp::SmallDeinterleave), "i8 deinterleave op recorded");
        require_api_rt(fn->is_scalar_only(), "i8 deinterleave stages to scalar without VBMI");
        require_api_rt(bool(fn->unsupported_vector_special_ops() & SpecialOp::SmallDeinterleave),
                       "i8 deinterleave unsupported without VBMI");
    }

    // A gather fed by a deinterleave lane marks the interleaved input as a bounded index source.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument pairs = builder.arg_interleaved(I32);
        DeinterleavedPair lanes = builder.load2(pairs);
        builder.store(builder.gather(lanes.even, builder.arg(I32)), builder.arg(I32));
        hir::Function *fn = builder.build();
        require_api_rt(bool(fn->argument_usage[pairs.idx_] & hir::ArgumentUsage::BoundedIndex),
                       "deinterleaved gather index marks input bounded");
        require_api_rt(fn->args[pairs.idx_].interleaved, "deinterleaved gather input stays marked");
    }

    // The single-lane API produces the same leaves as the pair API (cross-API CSE).
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg_interleaved(I32);
        Value single = builder.load2_1(src);
        DeinterleavedPair pair = builder.load2(src);
        require_api_rt(single.step_ == pair.odd.step_, "single-lane API unifies with pair odd lane");
        require_api_rt(pair.even.step_ != nullptr, "pair even lane materialized");
        builder.store(single, builder.arg(I32));
        hir::Function *fn = builder.build();
        size_t lane_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                if (step->is(hir::StepKind::LoadDeinterleave)) { ++lane_count; }
            });
        }
        require_api_rt(lane_count == 1, "only the consumed lane is reachable");
    }
    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.load_deinterleave(builder.arg_interleaved(I32), 2, 2);
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::InvalidConfiguration,
        "out-of-range deinterleave lane is rejected");
    // N-way interleaving is not implemented yet: the general API is restricted to pairs.
    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.load_deinterleave(builder.arg_interleaved(I32), 3, 0);
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::InvalidConfiguration,
        "3-way deinterleave is rejected");

    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.load2(builder.arg(I32));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError, "unmarked deinterleave is rejected");
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument arg = builder.arg(I128);
        builder.mark_arg_interleave(arg, I64);
        DeinterleavedPair pair = builder.load2(arg);
        require_api_rt(pair.even.dtype() == I64 && pair.odd.dtype() == I64, "i128 carrier yields i64 pair values");
    }

    // store_interleave: pair operations use explicit declarations, while ordinary
    // carrier accesses remain legal on the same argument.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument dst = builder.arg_interleaved(I32);
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        builder.store_interleave(dst, pair.even, pair.odd);
        hir::Function *fn = builder.build();
        require_api_rt(bool(fn->argument_usage[dst.idx_] & hir::ArgumentUsage::SequentialWrite),
                       "store interleave marks dst sequential write");
        require_api_rt(fn->args[dst.idx_].interleaved, "store interleave destination is marked");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument dst = builder.arg_interleaved(I32);
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        Predicate cond = builder.input_predicate_arg();
        builder.cond_store_interleave(pair.even, pair.odd, cond, dst, LoadStoreKind::Aligned);
        hir::Function *fn = builder.build();
        hir::Step *root = fn->step_roots[0];
        require_api_rt(root->is(hir::StepKind::StoreInterleave), "conditional interleave store root kind");
        require_api_rt(root->step_data<hir::StepKind::StoreInterleave>().cond == cond.step_,
                       "conditional interleave store keeps predicate");
        require_api_rt(root->step_data<hir::StepKind::StoreInterleave>().kind == LoadStoreKind::Aligned,
                       "conditional interleave store keeps store kind");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument dst = builder.arg_interleaved(I32);
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        builder.cond_store_interleave(pair.even, pair.odd, builder.true_(), dst);
        hir::Function *fn = builder.build();
        require_api_rt(fn->step_roots[0]->step_data<hir::StepKind::StoreInterleave>().cond == nullptr,
                       "true conditional interleave store simplifies to unconditional");
    }
    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.store_interleave(builder.arg(I32), builder.i32(0), builder.i32(1));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError, "unmarked store-interleave is rejected");
    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            Argument dst = builder.arg_interleaved(I64);
            builder.store_interleave(dst, builder.i32(0), builder.i32(1));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError, "mismatched interleave half is rejected");
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument mixed_src = builder.arg_interleaved(I32);
        Argument raw_dst = builder.arg(I64);
        Argument pair_dst = builder.arg_interleaved(I32);
        Value raw = builder.load(mixed_src);
        DeinterleavedPair pair = builder.load2(mixed_src);
        builder.store(raw, raw_dst);
        builder.store_interleave(pair_dst, pair.even, pair.odd);
        hir::Function *fn = builder.build();
        require_api_rt(fn->step_roots.size() == 2, "mixed carrier and pair accesses both remain roots");
        require_api_rt(fn->step_roots[0]->is(hir::StepKind::Store), "mixed carrier access keeps ordinary store");
        require_api_rt(fn->step_roots[1]->is(hir::StepKind::StoreInterleave),
                       "mixed pair access keeps interleaved store");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument left = builder.arg(I128);
        Argument right = builder.arg(I128);
        Argument dst = builder.arg(I128);
        Predicate cond = builder.input_predicate_arg();
        builder.cond_store(builder.add(builder.load(left), builder.load(right)), cond, dst, LoadStoreKind::Aligned);
        hir::Function *fn = builder.build();
        require_api_rt(fn->args[left.idx_].interleaved && fn->args[left.idx_].interleaved_half_dtype == I64,
                       "ordinary i128 input becomes i64 interleaved carrier");
        hir::Step *root = fn->step_roots[0];
        require_api_rt(root->is(hir::StepKind::StoreInterleave), "ordinary i128 store rewrites to pair store");
        const auto &store = root->step_data<hir::StepKind::StoreInterleave>();
        require_api_rt(store.cond == cond.step_ && store.kind == LoadStoreKind::Aligned,
                       "i128 store preserves predicate and kind");
        size_t pair_loads = 0;
        size_t i64_adds = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *step_root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(step_root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->dtype != I128, "rewritten i128 value is not reachable");
                if (step->is(hir::StepKind::LoadDeinterleave)) { ++pair_loads; }
                if (step->is(hir::StepKind::ArithBinary) && step->dtype == I64) { ++i64_adds; }
            });
        }
        require_api_rt(pair_loads == 4, "i128 add has four pair load lanes");
        require_api_rt(i64_adds == 3, "i128 add has low, high, and carry additions");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument left = builder.arg(I128);
        Argument right = builder.arg(I128);
        builder.store(builder.umod(builder.load(left), builder.load(right)), builder.arg(I128));
        hir::Function *fn = builder.build();
        require_api_rt(fn->is_scalar_only(), "i128 division is scalar-only even with all transformations enabled");
        size_t i128_div_words = 0;
        hir::Step *first_word = nullptr;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        hir::traverse_steps_postorder_unique(fn->step_roots[0], traversal_state, [&](hir::Step *step) {
            require_api_rt(step->dtype != I128, "i128 division rewrite leaves no ordinary i128 step");
            if (!step->is(hir::StepKind::I128Div)) { return; }
            ++i128_div_words;
            require_api_rt(step->dtype == I64, "i128 division result words are i64");
            require_api_rt(step->step_data<hir::StepKind::I128Div>().op == ArithBinaryOp::UMod,
                           "i128 division preserves its operation");
            if (first_word == nullptr) {
                first_word = step;
            } else {
                require_api_rt(step->step_data<hir::StepKind::I128Div>().partner == first_word,
                               "i128 division words are mutual partners");
            }
        });
        require_api_rt(i128_div_words == 2, "i128 division has two result words");
        mir::Function *mir_fn = lower_scalar(fn);
        size_t mir_i128_div_words = 0;
        std::vector<uint8_t> mir_traversal_state(mir_fn->step_id_count, 0);
        for (mir::Step *root : mir_fn->remainder_roots) {
            mir::traverse_steps_postorder_unique(root, mir_traversal_state, [&](mir::Step *step) {
                if (step->is(mir::StepKind::I128Div)) { ++mir_i128_div_words; }
            });
        }
        require_api_rt(mir_i128_div_words == 2, "scalar MIR retains the paired i128 division words");
        require_api_rt_contains(emit_llvm_ir(mir_fn), "urem i128", "LLVM emits native i128 remainder IR");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.store(builder.udiv(builder.input_arg(I128), builder.con(7, I128)), builder.arg(I128));
        require_api_rt(builder.build()->is_scalar_only(),
                       "constant i128 division bypasses the const-division vector peephole");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::I128Rewrite,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.store(builder.div(builder.input_arg(I128), builder.input_arg(I128)), builder.arg(I128));
        expect_api_rt_simjit_error([&] { (void)builder.build(); }, ErrorModule::HIR, ErrorKind::Unsupported,
                                   ErrorSubKind::UnsupportedFeature,
                                   "build rejects unlowered i128 division when rewrite is disabled");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Value value = builder.input_arg(I128);
        Predicate cond = builder.input_predicate_arg();
        builder.min_agg(value, builder.arg(I128));
        builder.umax_agg_if(value, cond, builder.arg(I128));
        builder.andnot_agg(value, builder.arg(I128));
        hir::Function *fn = builder.build();
        require_api_rt(fn->step_roots.size() == 3, "i128 aggregate roots are retained");
        for (hir::Step *root : fn->step_roots) {
            require_api_rt(root->is(hir::StepKind::AccI128), "i128 aggregate has dedicated HIR root");
            const auto &agg = root->step_data<hir::StepKind::AccI128>();
            require_api_rt(agg.low->dtype == I64 && agg.high->dtype == I64,
                           "i128 aggregate consumes rewritten i64 pair");
        }
        const auto &conditional = fn->step_roots[1]->step_data<hir::StepKind::AccI128>();
        require_api_rt(conditional.cond == cond.step_, "i128 aggregate preserves its predicate");
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->is(hir::StepKind::AccI128) || step->dtype != I128,
                               "i128 aggregate leaves no ordinary i128 step reachable");
            });
        }
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::I128Rewrite,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.min_agg(builder.input_arg(I128), builder.arg(I128));
        expect_api_rt_simjit_error([&] { (void)builder.build(); }, ErrorModule::HIR, ErrorKind::Unsupported,
                                   ErrorSubKind::UnsupportedFeature,
                                   "build rejects an unlowered i128 aggregate when rewrite is disabled");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.sum(builder.input_arg(I8), builder.arg(I16));
        builder.sum(builder.input_arg(I16), builder.arg(I32));
        builder.sum(builder.input_arg(I32), builder.arg(I64));
        Value i64 = builder.input_arg(I64);
        builder.sum(i64, builder.arg(I128));

        hir::Function *fn = builder.build();
        require_api_rt(fn->step_roots.size() == 4, "all integer sum widths retain a widening root");
        for (size_t i = 0; i < 3; ++i) {
            const auto &sum = fn->step_roots[i]->step_data<hir::StepKind::AccArithBinary>();
            require_api_rt(sum.arg->is(hir::StepKind::IntCast) &&
                               sum.arg->step_data<hir::StepKind::IntCast>().kind == IntCastKind::Sext,
                           "automatic widening sum uses an ordinary sign extension");
        }
        const auto &i128_sum = fn->step_roots[3]->step_data<hir::StepKind::AccI128>();
        require_api_rt(i128_sum.low == i64.step_, "automatic i128 sum widening preserves the low i64 word");
        require_api_rt(i128_sum.high->is(hir::StepKind::ArithBinary) &&
                           i128_sum.high->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::ShiftRightArith,
                       "automatic i128 sum widening sign-extends the high i64 word");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::SumAutoSext,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        expect_api_rt_simjit_error([&] { builder.sum(builder.input_arg(I32), builder.arg(I64)); }, ErrorModule::HIR,
                                   ErrorKind::Unsupported, ErrorSubKind::UnsupportedFeature,
                                   "integer sum widening can be disabled");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::SumAutoSext,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.sum(builder.sext(builder.input_arg(I32), I64), builder.arg(I64));
        require_api_rt(builder.build()->step_roots[0]->is(hir::StepKind::AccArithBinary),
                       "explicit sum sign extension works without SumAutoSext");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        builder.store(builder.rotl(builder.load(src), builder.con(64, I128)), builder.arg(I128));
        hir::Function *fn = builder.build();
        size_t arith_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->dtype != I128, "i128 rotate rewrite leaves no i128 step");
                if (step->is(hir::StepKind::ArithBinary)) { ++arith_count; }
            });
        }
        require_api_rt(arith_count == 0, "i128 rotate by 64 only swaps pair halves");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        Argument count = builder.arg(I128);
        builder.store(builder.sll(builder.load(src), builder.load(count)), builder.arg(I128));
        hir::Function *fn = builder.build();
        size_t i64_funnels = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->dtype != I128, "variable i128 shift rewrite leaves no i128 step");
                if (step->is(hir::StepKind::FunnelShift)) { ++i64_funnels; }
            });
        }
        require_api_rt(i64_funnels == 1, "variable i128 shift uses one i64 funnel shift");
        require_api_rt(bool(fn->special_ops & SpecialOp::FunnelShift), "i128 shift records funnel shift use");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument left = builder.arg(I128);
        Argument right = builder.arg(I128);
        builder.store(builder.mul(builder.load(left), builder.load(right)), builder.arg(I128));
        hir::Function *fn = builder.build();
        size_t mul32_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->dtype != I128, "i128 multiply rewrite leaves no i128 step");
                if (step->is(hir::StepKind::ArithBinary) &&
                    step->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::Mul64ZE) {
                    ++mul32_count;
                }
            });
        }
        require_api_rt(mul32_count == 10, "i128 multiply uses ten 32x32 partial products");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        builder.store(builder.float_cast(builder.load(src), F64, true), builder.arg(F64));
        hir::Function *fn = builder.build();
        size_t casts = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->dtype != I128, "i128 to float rewrite leaves no i128 step");
                if (!step->is(hir::StepKind::FloatCast)) { return; }
                const auto &cast = step->step_data<hir::StepKind::FloatCast>();
                require_api_rt(cast.arg->dtype == I64 && step->dtype == F64,
                               "i128 to float rewrite uses ordinary i64 casts");
                ++casts;
            });
        }
        require_api_rt(casts == 2, "i128 to float rewrites both pair halves");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(F32);
        builder.store(builder.float_cast(builder.load(src), I128), builder.arg(I128));
        hir::Function *fn = builder.build();
        require_api_rt(fn->step_roots[0]->is(hir::StepKind::StoreInterleave), "float to i128 rewrites to pair store");
        size_t casts = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                require_api_rt(step->dtype != I128, "float to i128 rewrite leaves no i128 step");
                if (!step->is(hir::StepKind::FloatCast)) { return; }
                const auto &cast = step->step_data<hir::StepKind::FloatCast>();
                require_api_rt((cast.arg->dtype == F32 && step->dtype == F64) ||
                                   (cast.arg->dtype == F64 && step->dtype == F32) ||
                                   (cast.arg->dtype == F64 && step->dtype == I64) ||
                                   (cast.arg->dtype == I64 && step->dtype == F64),
                               "float to i128 rewrite follows regular cast decomposition");
                ++casts;
            });
        }
        require_api_rt(casts == 6, "float to i128 bridges each i64/f32 conversion through f64");
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::I128Rewrite,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        builder.store(builder.float_cast(builder.load(src), F64), builder.arg(F64));
        expect_api_rt_simjit_error([&] { (void)builder.build(); }, ErrorModule::HIR, ErrorKind::Unsupported,
                                   ErrorSubKind::UnsupportedFeature,
                                   "build rejects unlowered i128 float cast when rewrite is disabled");
    }
}

static void api_rt_funnel_shift() {
    using hir::SpecialOp;

    {
        SpecialOp x86_ops = hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512);
        require_api_rt(bool(x86_ops & SpecialOp::FunnelShift), "x86 funnel shift capability");
        SpecialOp arm_ops = hir::supported_vector_special_ops_for_arch(Arch::Arm64_NEON);
        require_api_rt(bool(arm_ops & SpecialOp::FunnelShift), "arm funnel shift capability");
    }

    // x86 vectorizes funnel shifts through vpshldv, and the special op is recorded.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        FunctionBuilder builder{context};
        Value y = builder.input_arg(I32);
        Value z = builder.input_arg(I32);
        Value w = builder.input_arg(I32);
        builder.store(builder.funnel_shift_left(y, z, w), builder.arg(I32));
        hir::Function *fn = builder.build();
        require_api_rt(bool(fn->special_ops & SpecialOp::FunnelShift), "funnel shift op recorded");
        require_api_rt(!fn->is_scalar_only(), "x86 funnel shift vectorizes");
    }

    // Hosts without VBMI2 stage funnel shift functions to scalar.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        context.host_supported_vector_special_ops =
            hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512) & ~SpecialOp::FunnelShift;
        FunctionBuilder builder{context};
        Value y = builder.input_arg(I32);
        Value z = builder.input_arg(I32);
        Value w = builder.input_arg(I32);
        builder.store(builder.funnel_shift_left(y, z, w), builder.arg(I32));
        hir::Function *fn = builder.build();
        require_api_rt(fn->is_scalar_only(), "funnel shift stages to scalar without VBMI2");
        require_api_rt(bool(fn->unsupported_vector_special_ops() & SpecialOp::FunnelShift),
                       "funnel shift unsupported without VBMI2");
    }

    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.funnel_shift_left(builder.i8(1), builder.i8(2), builder.i8(3));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError, "i8 funnel shift is rejected");
    expect_api_rt_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.funnel_shift_right(builder.i64(1), builder.i32(2), builder.i64(3));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError, "mixed funnel shift types are rejected");
}

static void api_rt_arena_context() {
    static int context_token = 0;
    MemoryArena arena{&context_token};
    require_api_rt(MemoryArena::context_of(arena.create<int>(42)) == &context_token,
                   "arena stores context in first block");

    auto first_block = arena.alloc_array<uint64_t>(2042);
    auto second_block = arena.alloc_array<uint64_t>(64);
    require_api_rt(first_block.size() == 2042 && second_block.data() != nullptr, "arena multi-block allocation");
    require_api_rt(MemoryArena::context_of(first_block.data()) == &context_token, "arena context in first block");
    require_api_rt(MemoryArena::context_of(second_block.data()) == &context_token, "arena context in second block");

    MemoryArena moved{std::move(arena)};
    require_api_rt(MemoryArena::context_of(moved.create<int>(7)) == &context_token, "moved arena keeps context");

    MemoryArena plain;
    require_api_rt(MemoryArena::context_of(plain.create<char>('x')) == nullptr, "default arena has null context");

    MemoryArena restamped;
    restamped.alloc_array<uint64_t>(2042);
    auto restamped_second = restamped.alloc_array<uint64_t>(64);
    restamped.set_context(&context_token);
    require_api_rt(MemoryArena::context_of(restamped_second.data()) == &context_token,
                   "set_context re-stamps existing blocks");
    require_api_rt(MemoryArena::context_of(restamped.alloc_array<uint64_t>(8).data()) == &context_token,
                   "set_context applies to future blocks");
}

static void api_rt_builder_context() {
    MemoryArena arena{};
    CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
    FunctionBuilder builder{context};
    Value src = builder.input_arg(I32);
    Argument dst = builder.arg(I32);
    builder.sum(src, dst);
    hir::Function *fn = builder.build();
    require_api_rt(fn->step_roots.size() >= 1, "builder produced step roots");
    require_api_rt(MemoryArena::context_of(fn->step_roots[0]) == &builder, "step lookup finds builder");

    FunctionBuilder moved{std::move(builder)};
    require_api_rt(MemoryArena::context_of(fn->step_roots[0]) == &moved, "move re-stamps arena context");

    MemoryArena target_arena{};
    CompilationContext target_context{target_arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
    FunctionBuilder target{target_context};
    target = std::move(moved);
    require_api_rt(MemoryArena::context_of(fn->step_roots[0]) == &target, "move assignment re-stamps arena context");

    {
        FunctionBuilder scoped{context};
        require_api_rt(MemoryArena::context_of(fn->step_roots[0]) == &scoped, "fresh builder re-stamps arena");
    }
    require_api_rt(MemoryArena::context_of(fn->step_roots[0]) == nullptr, "builder destruction clears arena context");
}

static void api_rt_operator_overloads() {
    MemoryArena arena{};
    CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
    FunctionBuilder builder{context};
    Value a = builder.input_arg(I32);
    Value b = builder.input_arg(I32);
    builder.store((a + b) * (-a) / b % a, builder.arg(I32));
    Predicate pa = builder.load_predicate(builder.arg(I1));
    Predicate pb = builder.load_predicate(builder.arg(I1));
    builder.store((pa || !pb) && pa, builder.arg(I1));
    Predicate lt = a < b;
    Predicate gt = a > b;
    Predicate le = a <= b;
    Predicate ge = a >= b;
    Predicate eq = a == b;
    Predicate ne = a != b;
    builder.store(((lt || eq) && ge) || !(le && (ne || gt)), builder.arg(I1));

    // Constants bind to the operand dtype, both operand orders.
    builder.store((a + 1) * (2 - a) % (3 * a), builder.arg(I32));
    builder.store(10 <= a, builder.arg(I1));
    Value f64a = builder.input_arg(F64);
    builder.store(f64a * 2.5 + 1.0 - 0.25, builder.arg(F64));
    Value f32a = builder.input_arg(F32);
    builder.store(f32a * 0.5 + 1.0, builder.arg(F32));
    Predicate pc = builder.load_predicate(builder.arg(I1));
    builder.store(pc && true, builder.arg(I1));
    builder.store(((a & 0x0F) ^ (0xF0 | ~b)) << 2, builder.arg(I32));
    builder.store(a >> 2, builder.arg(I32));
    builder.store(1 << a, builder.arg(I32));
    hir::Function *fn = builder.build();
    require_api_rt(fn->step_roots.size() == 11, "operator-built expression roots");

    {
        MemoryArena error_arena{};
        CompilationContext error_context{error_arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder error_builder{error_context};
        Value ei = error_builder.input_arg(I32);
        expect_api_rt_simjit_error([&] { error_builder.store(ei + 2.0, error_builder.arg(I32)); }, ErrorModule::HIR,
                                   ErrorKind::InvalidInput, ErrorSubKind::TypeError,
                                   "float constant on integer operand");
        expect_api_rt_simjit_error([&] { error_builder.store(ei + 10000000000LL, error_builder.arg(I32)); },
                                   ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError,
                                   "out-of-range constant on integer operand");
    }

    FunctionBuilder moved{std::move(builder)};
    Value reused = moved.load(moved.arg(I32));
    Value doubled = reused + reused;
    require_api_rt(MemoryArena::context_of(doubled.step_) == &moved, "operator lookup works after builder move");
}

static void api_rt_strict_empty() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.cond_store(b.add(x, x), b.false_(), dst1);
        b.cond_store(x, b.false_(), dst2);
        hir::Function *fn = b.build();
        require_api_rt(fn->step_roots.empty() && fn->li_roots.empty(),
                       "all-dropped function builds empty by default");
        mir::Function *mir = lower_vectorized(fn);
        require_api_rt(mir->main_loop_roots.empty() && mir->remainder_roots.empty() && mir->epilogue_roots.empty(),
                       "empty function lowers to no loop or epilogue roots");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.cond_store(b.add(x, x), b.false_(), dst1);
        b.store(x, dst2);
        hir::Function *fn = b.build();
        require_api_rt(fn->step_roots.size() == 1, "constant false condition store drops regardless of creation order");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        (void)b.arg_safety_check();
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.store(x, dst1);
        b.cond_store(b.add_checked(x, b.i32(1)), b.false_(), dst2);
        hir::Function *fn = b.build();
        require_api_rt(fn->step_roots.size() == 2, "checked values are not dropped");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        ctx.strict_empty = true;
        FunctionBuilder b{ctx};
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.cond_store(b.add(x, x), b.false_(), dst1);
        b.cond_store(x, b.false_(), dst2);
        ErrorInfo info = expect_api_rt_simjit_error([&] { (void)b.build(); }, ErrorModule::HIR, ErrorKind::InvalidInput,
                                                    ErrorSubKind::EmptyFunction,
                                                    "strict_empty must reject functions emptied by optimization");
        require_api_rt_contains(info.message, "no expressions", "strict_empty message");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        ctx.strict_empty = true;
        FunctionBuilder b{ctx};
        (void)b.arg(I32);
        expect_api_rt_simjit_error([&] { (void)b.build(); }, ErrorModule::HIR, ErrorKind::InvalidInput,
                                   ErrorSubKind::EmptyFunction, "strict_empty rejects functions built empty");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        ctx.strict_empty = true;
        FunctionBuilder b{ctx};
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.store(x, dst1);
        b.cond_store(b.add(x, x), b.false_(), dst2);
        hir::Function *fn = b.build();
        require_api_rt(fn->step_roots.size() == 1, "strict_empty keeps dropping when a real root remains");
    }
}

static void api_rt_row_count() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I64);
        b.store(b.sub(b.row_count(I64), b.index(I64)), dst);
        hir::Function *hir = b.build();
        mir::Function *mir = lower_vectorized(hir);
        bool in_prologue = false;
        for (const mir::Step *step : mir->prologue_roots) {
            if (step->is(mir::StepKind::RowCount)) { in_prologue = step->dtype.is_vec(); }
        }
        require_api_rt(in_prologue, "vector row count is hoisted to the prologue");
        for (const mir::Step *step : mir->main_loop_roots) {
            require_api_rt(!step->is(mir::StepKind::RowCount), "row count does not run inside the main loop");
        }
        bool scalar_row_count_in_remainder = false;
        traverse_steps_postorder_unique(
            mir->step_id_count, nonstd::span<mir::Step *const>{mir->remainder_roots}, [&](mir::Step *step) {
                if (step->is(mir::StepKind::RowCount)) {
                    scalar_row_count_in_remainder = step->dtype.is_scalar() && step->dtype.as_scalar() == I64;
                }
            });
        require_api_rt(scalar_row_count_in_remainder, "scalar remainder lowers row count to a scalar step");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I64);
        b.store(b.row_count(I64), dst);
        hir::Function *hir = b.build();
        mir::Function *mir = mir::hir_to_mir(hir);
        require_api_rt(mir->prologue_roots.empty(), "scalar mode never hoists row count");
        bool in_remainder = false;
        traverse_steps_postorder_unique(mir->step_id_count, nonstd::span<mir::Step *const>{mir->remainder_roots},
                                        [&](mir::Step *step) {
                                            if (step->is(mir::StepKind::RowCount)) { in_remainder = true; }
                                        });
        require_api_rt(in_remainder, "scalar row count lowers to a remainder step");
    }
}

static void api_rt_store_li() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.con(42, I32), b.arg(I32));
        b.store(b.input_arg(I32), b.arg(I32));
        hir::Function *fn = b.build();
        require_api_rt(fn->li_roots.size() == 1, "store-li root is kept in its own root list");
        require_api_rt(fn->step_roots.size() == 1, "store-li does not enter the regular root list");
        require_api_rt(fn->li_roots[0]->is(hir::StepKind::StoreLI), "store-li root has the StoreLI kind");
        mir::Function *mir = lower_vectorized(fn);
        require_api_rt(mir->epilogue_roots.size() == 1, "vectorized lowering moves store-li to the epilogue");
        require_api_rt(mir->epilogue_roots[0]->is(mir::StepKind::AggResult), "store-li lowers to an AggResult");
        const auto &result = mir->epilogue_roots[0]->step_data<mir::StepKind::AggResult>();
        require_api_rt(result.dst == 0, "store-li epilogue result targets its argument");
        require_api_rt(result.arg->is(mir::StepKind::Const), "store-li constant stays constant");
        require_api_rt(!mir->main_loop_roots.empty(), "vectorized store lands in the main loop");
        for (const mir::Step *step : mir->main_loop_roots) {
            require_api_rt(!step->is(mir::StepKind::AggResult), "main loop never stores loop-invariant values");
        }
        mir::Function *scalar = mir::hir_to_mir(fn);
        require_api_rt(scalar->epilogue_roots.size() == 1, "scalar lowering keeps store-li in the epilogue");
        require_api_rt(scalar->epilogue_roots[0]->step_data<mir::StepKind::AggResult>().arg->is(mir::StepKind::Const),
                       "scalar store-li value stays constant");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load_splat(b.arg(I64)), b.arg(I64));
        hir::Function *fn = b.build();
        mir::Function *mir = lower_vectorized(fn);
        require_api_rt(mir->main_loop_roots.empty() && mir->remainder_roots.empty(),
                       "store-li-only function runs no loops");
        require_api_rt(mir->epilogue_roots.size() == 1, "store-li-only function stores from the epilogue");
        require_api_rt(mir->epilogue_roots[0]->step_data<mir::StepKind::AggResult>().arg->is(mir::StepKind::LoadSplat),
                       "store-li load splat stays a load splat");
    }
}

static void api_rt_countif_rewrite() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.countif(b.false_(), b.arg(I64));
        hir::Function *fn = b.build();
        require_api_rt(fn->accs.empty(), "countif(false) does not create an accumulator");
        require_api_rt(fn->step_roots.empty() && fn->li_roots.size() == 1,
                       "countif(false) rewrites to a store-li root");
        const auto &zero = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        require_api_rt(zero.what->is(hir::StepKind::Const) && zero.what->step_data<hir::StepKind::Const>().is_zero(),
                       "countif(false) stores a constant zero");
        mir::Function *mir = lower_vectorized(fn);
        require_api_rt(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::AggResult),
                       "countif(false) lowers to an epilogue result");
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.countif(b.true_(), b.arg(I64));
        hir::Function *fn = b.build();
        require_api_rt(fn->accs.empty(), "countif(true) does not create an accumulator");
        require_api_rt(fn->step_roots.empty() && fn->li_roots.size() == 1,
                       "countif(true) rewrites to a store-li root");
        const auto &count = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        require_api_rt(count.what->is(hir::StepKind::Numeral) &&
                           count.what->step_data<hir::StepKind::Numeral>().kind == NumeralKind::RowCount,
                       "countif(true) stores the row count numeral");
        mir::Function *mir = lower_vectorized(fn);
        require_api_rt(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::AggResult),
                       "countif(true) lowers to an epilogue result");
    }
}

static void run_public_api_rt_tests() {
#if SIMJIT_ASMJIT_BACKEND
    api_rt_arena_context();
    api_rt_builder_context();
    api_rt_strict_empty();
    api_rt_row_count();
    api_rt_store_li();
    api_rt_countif_rewrite();
    api_rt_operator_overloads();
    api_rt_sum();
    api_rt_vectorized_function_types();
    api_rt_special_op_capabilities();
    api_rt_load_deinterleave();
    api_rt_funnel_shift();
    api_rt_raw_build_callbacks();
    api_rt_try_compile_and_debug();
    api_rt_serialized_debug_stage();
    api_rt_try_compile_generic_error();
    api_rt_cache_and_casts();
    api_rt_cache_error_paths();
    api_rt_cache_limit_error();
    api_rt_vectorized_policy_error();
    api_rt_best_effort_records_vectorization_error();
    api_rt_raw_call_errors();
    api_rt_bug_report();
    api_rt_core_error_parity();
    api_rt_jit_context_arch_constructor();
    api_rt_jit_context_move_constructor();
    api_rt_jit_context_move_assignment();
    api_rt_bitmask_roundtrip();
    api_rt_transform_and_aggregate();
#endif
}
