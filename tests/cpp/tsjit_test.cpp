#include "simjit/tsjit.h"

#include <atomic>
#include <exception>
#include <functional>
#include <latch>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace simjit;
using namespace simjit::jit;
using namespace simjit::types;

#if SIMJIT_ASMJIT_BACKEND

static void require_tsjit(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error(std::string("tsjit test failed: ") + message); }
}

static constexpr size_t kTsjitInputSize = 1000;
static constexpr int32_t kTsjitSumResult = 499500;

static void tsjit_build_sum(FunctionBuilder &b) {
    Value src = b.input_arg(I32);
    b.sum(src, b.arg(I32));
}

static void tsjit_fill_input(std::vector<int32_t> &input) {
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<int32_t>(i);
    }
}

static void tsjit_run_concurrently(size_t thread_count, const std::function<void(size_t)> &body,
                                   const std::function<void()> &drive = nullptr) {
    std::vector<std::thread> threads;
    threads.reserve(thread_count);
    for (size_t t = 0; t < thread_count; ++t) {
        threads.emplace_back([&body, t] { body(t); });
    }
    if (drive != nullptr) { drive(); }
    for (std::thread &thread : threads) {
        thread.join();
    }
}

static constexpr uint32_t kTsjitStageEntered = 100;
static constexpr uint32_t kTsjitStageGate = 200;
static std::atomic<uint32_t> tsjit_coord_stage{0};
static std::atomic<uint32_t> tsjit_coord_entries{0};

static void tsjit_coord_reset() {
    tsjit_coord_stage.store(0, std::memory_order_release);
    tsjit_coord_entries.store(0, std::memory_order_release);
}

static void tsjit_coord_reach(uint32_t stage) {
    uint32_t current = tsjit_coord_stage.load(std::memory_order_relaxed);
    while (current < stage && !tsjit_coord_stage.compare_exchange_weak(current, stage, std::memory_order_release,
                                                                       std::memory_order_relaxed)) {}
}

static void tsjit_coord_wait_at_least(uint32_t stage) {
    while (tsjit_coord_stage.load(std::memory_order_acquire) < stage) {
        std::this_thread::yield();
    }
}

static uint32_t tsjit_coord_enter_builder() {
    uint32_t entry = tsjit_coord_entries.fetch_add(1, std::memory_order_acq_rel);
    tsjit_coord_reach(kTsjitStageEntered + entry);
    tsjit_coord_wait_at_least(kTsjitStageGate + entry);
    return entry;
}

static void tsjit_coord_build_block_then_sum(FunctionBuilder &b) {
    tsjit_coord_enter_builder();
    Value src = b.input_arg(I32);
    b.sum(src, b.arg(I32));
}

static void tsjit_coord_build_fail_then_sum(FunctionBuilder &b) {
    if (tsjit_coord_enter_builder() == 0) { throw std::runtime_error("builder exploded"); }
    Value src = b.input_arg(I32);
    b.sum(src, b.arg(I32));
}

static void tsjit_coord_build_always_fail(FunctionBuilder &) {
    tsjit_coord_enter_builder();
    throw std::runtime_error("builder exploded");
}

struct TsjitMacroSumKernel {
    static void build(FunctionBuilder &b) {
        Value src = b.input_arg(I32);
        b.sum(src, b.arg(I32));
    }
    static inline tsjit::SimjitFunction<void(size_t, const int32_t *, int32_t *)> fn{tsjit::context(),
                                                                                     "tsjit-macro-sum",
                                                                                     &TsjitMacroSumKernel::build};
};

static void tsjit_macro_static_object() {
    tsjit::TsjitContext &ctx = tsjit::context();
    ctx.init();
    size_t successes_before = ctx.statistics().compilation_successes;

    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    int32_t output = 0;
    TsjitMacroSumKernel::fn(input.size(), input.data(), &output);
    require_tsjit(output == kTsjitSumResult, "macro static first call");

    size_t successes_after_first = ctx.statistics().compilation_successes;
    require_tsjit(successes_after_first == successes_before + 1, "macro static compiled once");

    output = 0;
    TsjitMacroSumKernel::fn(input.size(), input.data(), &output);
    require_tsjit(output == kTsjitSumResult, "macro static second call");
    require_tsjit(ctx.statistics().compilation_successes == successes_after_first, "macro static cache hit");
}

static void tsjit_concurrent_first_access() {
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)> func(ctx, "tsjit-concurrent-sum",
                                                                               tsjit_build_sum);

    constexpr size_t kThreads = 8;
    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    std::vector<int32_t> outputs(kThreads, 0);
    std::vector<std::exception_ptr> errors(kThreads, nullptr);
    std::latch start{kThreads};

    tsjit_run_concurrently(kThreads, [&](size_t t) {
        start.count_down();
        start.wait();
        try {
            func(input.size(), input.data(), &outputs[t]);
        } catch (...) { errors[t] = std::current_exception(); }
    });

    for (size_t t = 0; t < kThreads; ++t) {
        require_tsjit(errors[t] == nullptr, "concurrent first access call");
        require_tsjit(outputs[t] == kTsjitSumResult, "concurrent first access result");
    }

    jit::Statistics stats = ctx.statistics();
    require_tsjit(stats.compilation_successes == 1, "concurrent first access dedup compile");
    require_tsjit(stats.function_count == 1, "concurrent first access dedup record");
}

static void tsjit_concurrent_distinct_identifiers() {
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
    constexpr size_t kFunctions = 4;
    constexpr size_t kThreads = 8;

    std::vector<tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)>> functions;
    functions.reserve(kFunctions);
    for (size_t f = 0; f < kFunctions; ++f) {
        functions.emplace_back(ctx, "tsjit-distinct-" + std::to_string(f), tsjit_build_sum);
    }

    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    std::vector<int32_t> outputs(kThreads, 0);
    std::vector<std::exception_ptr> errors(kThreads, nullptr);
    std::latch start{kThreads};

    tsjit_run_concurrently(kThreads, [&](size_t t) {
        start.count_down();
        start.wait();
        try {
            functions[t % kFunctions](input.size(), input.data(), &outputs[t]);
        } catch (...) { errors[t] = std::current_exception(); }
    });

    for (size_t t = 0; t < kThreads; ++t) {
        require_tsjit(errors[t] == nullptr, "concurrent distinct call");
        require_tsjit(outputs[t] == kTsjitSumResult, "concurrent distinct result");
    }

    jit::Statistics stats = ctx.statistics();
    require_tsjit(stats.compilation_successes == kFunctions, "concurrent distinct compile count");
    require_tsjit(stats.function_count == kFunctions, "concurrent distinct record count");
}

static void tsjit_sticky_failure() {
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)> func(
        ctx, "tsjit-sticky-failure", [](FunctionBuilder &) { throw std::runtime_error("builder exploded"); });

    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    int32_t output = 0;

    std::string first_message;
    try {
        func(input.size(), input.data(), &output);
        require_tsjit(false, "sticky failure first call should throw");
    } catch (const SimjitException &e) {
        require_tsjit(e.info().subkind == ErrorSubKind::ExternalFailure, "sticky failure first subkind");
        first_message = e.info().message;
    }

    try {
        func(input.size(), input.data(), &output);
        require_tsjit(false, "sticky failure second call should throw");
    } catch (const SimjitException &e) {
        require_tsjit(e.info().module == ErrorModule::JIT, "sticky failure second module");
        require_tsjit(e.info().subkind == ErrorSubKind::None, "sticky failure second subkind");
        require_tsjit(e.info().message != first_message, "sticky failure summary differs from failure");
        require_tsjit(e.info().message.find("tsjit-sticky-failure") != std::string::npos,
                      "sticky failure summary carries identifier");
    }

    jit::Statistics stats = ctx.statistics();
    require_tsjit(stats.compilation_attempts == 1, "sticky failure compiles once");
    require_tsjit(stats.function_count == 0, "sticky failure keeps no record");
}

static void tsjit_eager_mirror() {
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};

    auto func = tsjit::vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "tsjit-eager-sum",
                                                                                           tsjit_build_sum);
    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    int32_t output = 0;
    func(input.size(), input.data(), &output);
    require_tsjit(output == kTsjitSumResult, "eager mirror call");

    auto found =
        tsjit::find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "tsjit-eager-sum");
    require_tsjit(found.has_value(), "eager mirror cache hit");
    output = 0;
    (*found)(input.size(), input.data(), &output);
    require_tsjit(output == kTsjitSumResult, "eager mirror found call");

    auto miss =
        tsjit::find_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "tsjit-eager-missing");
    require_tsjit(!miss.has_value(), "eager mirror cache miss");

    auto exploded = tsjit::try_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(
        ctx, "tsjit-eager-exploded", [](FunctionBuilder &) { throw std::runtime_error("builder exploded"); });
    require_tsjit(!exploded.has_value(), "try mirror failure");
    require_tsjit(exploded.error().info.subkind == ErrorSubKind::ExternalFailure, "try mirror failure subkind");

    auto ok = tsjit::try_vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(ctx, "tsjit-eager-ok",
                                                                                             tsjit_build_sum);
    require_tsjit(ok.has_value(), "try mirror success");
    output = 0;
    (*ok)(input.size(), input.data(), &output);
    require_tsjit(output == kTsjitSumResult, "try mirror call");
}

static void tsjit_context_composition() {
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    int32_t output = 0;

    std::atomic<bool> stop{false};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            (void)ctx.statistics();
            (void)ctx.function_identifiers();
        }
    });

    constexpr int kCompiles = 20;
    for (int i = 0; i < kCompiles; ++i) {
        auto func = tsjit::vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(
            ctx, "tsjit-comp-" + std::to_string(i), tsjit_build_sum);
        func(input.size(), input.data(), &output);
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();

    require_tsjit(ctx.statistics().function_count == kCompiles, "composition compile count");

    ctx.set_policy(CompilePolicy::Scalar);
    require_tsjit(ctx.policy() == CompilePolicy::Scalar, "composition policy roundtrip");
    ctx.set_policy(CompilePolicy::BestEffort);

    require_tsjit(ctx.delete_cached_function("tsjit-comp-0"), "composition delete existing");
    require_tsjit(!ctx.delete_cached_function("tsjit-comp-0"), "composition delete missing");
    require_tsjit(ctx.statistics().function_count == kCompiles - 1, "composition delete count");

    tsjit::TsjitContext other{tsjit::TsjitContext::EagerInit{}};
    (void)tsjit::vectorized_function<void(size_t, InputArr<I32>, OutputScalar<I32>)>(other, "tsjit-clear-me",
                                                                                     tsjit_build_sum);
    require_tsjit(other.statistics().function_count == 1, "clear precheck");
    other.clear();
    require_tsjit(other.statistics().function_count == 0, "clear removes records");
    require_tsjit(other.find_cached_function("tsjit-clear-me", nullptr) == nullptr, "clear removes cached lookup");
}

static void tsjit_require_summary_error(const std::exception_ptr &error, const char *identifier) {
    require_tsjit(error != nullptr, "sticky summary error expected");
    try {
        std::rethrow_exception(error);
    } catch (const SimjitException &e) {
        require_tsjit(e.info().module == ErrorModule::JIT, "sticky summary module");
        require_tsjit(e.info().subkind == ErrorSubKind::None, "sticky summary subkind");
        require_tsjit(e.info().message.find(identifier) != std::string::npos, "sticky summary carries identifier");
        return;
    } catch (...) { require_tsjit(false, "sticky summary error type"); }
}

static void tsjit_deterministic_concurrent_dedup() {
    tsjit_coord_reset();
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)> func(ctx, "tsjit-det-dedup",
                                                                               tsjit_coord_build_block_then_sum);

    constexpr size_t kThreads = 8;
    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    std::vector<int32_t> outputs(kThreads, 0);
    std::vector<std::exception_ptr> errors(kThreads, nullptr);
    std::latch start{kThreads};

    tsjit_run_concurrently(
        kThreads,
        [&](size_t t) {
            start.count_down();
            start.wait();
            try {
                func(input.size(), input.data(), &outputs[t]);
            } catch (...) { errors[t] = std::current_exception(); }
        },
        [&] {
            tsjit_coord_wait_at_least(kTsjitStageEntered);
            tsjit_coord_reach(kTsjitStageGate);
        });

    for (size_t t = 0; t < kThreads; ++t) {
        require_tsjit(errors[t] == nullptr, "deterministic dedup call");
        require_tsjit(outputs[t] == kTsjitSumResult, "deterministic dedup result");
    }
    require_tsjit(tsjit_coord_entries.load(std::memory_order_acquire) == 1, "deterministic dedup single builder entry");

    jit::Statistics stats = ctx.statistics();
    require_tsjit(stats.compilation_successes == 1, "deterministic dedup compile count");
    require_tsjit(stats.function_count == 1, "deterministic dedup record count");
    require_tsjit(stats.cache_misses == 1, "deterministic dedup misses");
    require_tsjit(stats.cache_hits == kThreads - 1, "deterministic dedup hits");
}

static void tsjit_deterministic_failed_then_upgraded() {
    tsjit::TsjitContext sticky_ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)> sticky_func(sticky_ctx, "tsjit-det-sticky",
                                                                                      tsjit_coord_build_always_fail);
    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    int32_t output = 0;

    std::exception_ptr first_error;
    tsjit_coord_reset();
    tsjit_run_concurrently(
        1,
        [&](size_t) {
            try {
                sticky_func(input.size(), input.data(), &output);
            } catch (...) { first_error = std::current_exception(); }
        },
        [&] {
            tsjit_coord_wait_at_least(kTsjitStageEntered);
            tsjit_coord_reach(kTsjitStageGate);
        });
    require_tsjit(first_error != nullptr, "sticky first call error");
    require_tsjit(sticky_ctx.statistics().compilation_attempts == 1, "sticky single attempt");

    constexpr size_t kStickyThreads = 4;
    std::vector<std::exception_ptr> sticky_errors(kStickyThreads, nullptr);
    std::latch sticky_start{kStickyThreads};
    tsjit_run_concurrently(kStickyThreads, [&](size_t t) {
        sticky_start.count_down();
        sticky_start.wait();
        try {
            int32_t discarded = 0;
            sticky_func(input.size(), input.data(), &discarded);
        } catch (...) { sticky_errors[t] = std::current_exception(); }
    });
    for (size_t t = 0; t < kStickyThreads; ++t) {
        tsjit_require_summary_error(sticky_errors[t], "tsjit-det-sticky");
    }
    require_tsjit(sticky_ctx.statistics().compilation_attempts == 1, "sticky never recompiles");
    require_tsjit(sticky_ctx.statistics().function_count == 0, "sticky keeps no record");

    tsjit_coord_reset();
    tsjit::TsjitContext race_ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)> race_func(race_ctx, "tsjit-det-upgrade",
                                                                                    tsjit_coord_build_fail_then_sum);
    constexpr size_t kThreads = 2;
    std::vector<int32_t> outputs(kThreads, 0);
    std::vector<std::exception_ptr> errors(kThreads, nullptr);
    std::latch start{kThreads};
    tsjit_run_concurrently(
        kThreads,
        [&](size_t t) {
            start.count_down();
            start.wait();
            try {
                race_func(input.size(), input.data(), &outputs[t]);
            } catch (...) { errors[t] = std::current_exception(); }
        },
        [&] {
            tsjit_coord_wait_at_least(kTsjitStageEntered);
            tsjit_coord_reach(kTsjitStageGate);
            tsjit_coord_wait_at_least(kTsjitStageEntered + 1);
            tsjit_coord_reach(kTsjitStageGate + 1);
        });

    size_t failures = 0;
    size_t successful = 0;
    for (size_t t = 0; t < kThreads; ++t) {
        if (errors[t] == nullptr) {
            require_tsjit(outputs[t] == kTsjitSumResult, "upgrade race result");
            ++successful;
        } else {
            try {
                std::rethrow_exception(errors[t]);
            } catch (const SimjitException &e) {
                require_tsjit(e.info().subkind == ErrorSubKind::ExternalFailure, "upgrade race failure subkind");
                ++failures;
            } catch (...) { require_tsjit(false, "upgrade race error type"); }
        }
    }
    require_tsjit(failures == 1, "upgrade race single failure");
    require_tsjit(successful == 1, "upgrade race single success");
    require_tsjit(tsjit_coord_entries.load(std::memory_order_acquire) == 2, "upgrade builder entry count");

    output = 0;
    race_func(input.size(), input.data(), &output);
    require_tsjit(output == kTsjitSumResult, "upgrade final call");

    jit::Statistics stats = race_ctx.statistics();
    require_tsjit(stats.compilation_attempts == 2, "upgrade compile attempts");
    require_tsjit(stats.compilation_successes == 1, "upgrade compile successes");
    require_tsjit(stats.function_count == 1, "upgrade record count");
}

static void tsjit_deterministic_concurrent_failures() {
    tsjit_coord_reset();
    tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputScalar<I32>)> func(ctx, "tsjit-det-failures",
                                                                               tsjit_coord_build_always_fail);

    constexpr size_t kThreads = 4;
    std::vector<int32_t> input(kTsjitInputSize);
    tsjit_fill_input(input);
    std::vector<std::exception_ptr> errors(kThreads, nullptr);
    std::latch start{kThreads};

    tsjit_run_concurrently(
        kThreads,
        [&](size_t t) {
            start.count_down();
            start.wait();
            try {
                int32_t output = 0;
                func(input.size(), input.data(), &output);
            } catch (...) { errors[t] = std::current_exception(); }
        },
        [&] {
            for (size_t entry = 0; entry < kThreads; ++entry) {
                tsjit_coord_wait_at_least(kTsjitStageEntered + static_cast<uint32_t>(entry));
                tsjit_coord_reach(kTsjitStageGate + static_cast<uint32_t>(entry));
            }
        });

    for (size_t t = 0; t < kThreads; ++t) {
        require_tsjit(errors[t] != nullptr, "deterministic failures error expected");
        try {
            std::rethrow_exception(errors[t]);
        } catch (const SimjitException &e) {
            // We cannot prevent races between pool lookups and failure publication: a racer whose lookup lands after
            // another thread published receives the memoized failure (None) instead of its own build failure
            // (ExternalFailure), and both outcomes are valid for a racer.
            require_tsjit(e.info().subkind == ErrorSubKind::ExternalFailure || e.info().subkind == ErrorSubKind::None,
                          "deterministic failures subkind");
        } catch (...) { require_tsjit(false, "deterministic failures error type"); }
    }
    require_tsjit(tsjit_coord_entries.load(std::memory_order_acquire) == kThreads,
                  "deterministic failures builder entry count");

    try {
        int32_t output = 0;
        func(input.size(), input.data(), &output);
        require_tsjit(false, "deterministic failures late caller should throw");
    } catch (const SimjitException &e) {
        require_tsjit(e.info().subkind == ErrorSubKind::None, "deterministic failures late caller subkind");
    }

    jit::Statistics stats = ctx.statistics();
    require_tsjit(stats.compilation_attempts == kThreads, "deterministic failures attempts");
    require_tsjit(stats.function_count == 0, "deterministic failures keeps no record");
}

static void run_tsjit_tests() {
    tsjit_macro_static_object();
    tsjit_concurrent_first_access();
    tsjit_concurrent_distinct_identifiers();
    tsjit_sticky_failure();
    tsjit_eager_mirror();
    tsjit_context_composition();
    tsjit_deterministic_concurrent_dedup();
    tsjit_deterministic_failed_then_upgraded();
    tsjit_deterministic_concurrent_failures();
}

#else

static void run_tsjit_tests() {
}

#endif
