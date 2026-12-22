// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

// Dispatch cost comparison of JIT'ed functions:
//
//   - RawPointer / FunctionHolder: jit.h's returned handle; the floor every cache shape is measured against.
//   - AtomicFnPointer / AtomicStateAndFn: call-site caches made of plain atomics, the shape tsjit handles mirror.
//   - RwlockNameCache / MutexNameCache / UnlockedNameCache: name-keyed cache lookups without a per-call-site handle.
//   - TsSimjitFunction / TsEagerFunction: tsjit::SimjitFunction steady state - acquire load + indirect call through
//     the atomic handle.
//   - TsContextFindCached / TsContextCompileHit: tsjit::Context resolve paths for callers that do not cache handles.
//   - CompileFunction / TsCompileFunction: cold compilation through jit.h and tsjit::Context (manual time).
//
// Everything repeats at 4 threads to expose cache and lock contention.

#include "simjit/jit.h"
#include "simjit/tsjit.h"

#include <benchmark/benchmark.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

using namespace simjit;
using namespace simjit::jit;
using namespace simjit::types;

namespace {

using DispatchFn = void (*)(size_t, const int32_t *, int32_t *);

constexpr ScalarDataType kBenchTypes[] = {I32, I32};
constexpr JitArgumentRole kBenchRoles[] = {JitArgumentRole::InputArray, JitArgumentRole::OutputArray};

void bench_build_add(FunctionBuilder &b) {
    b.store(b.add(b.input_arg(I32), b.i32(7)), b.arg(I32));
}

struct StringViewHash {
    using is_transparent = void;
    size_t operator()(std::string_view key) const noexcept { return std::hash<std::string_view>{}(key); }
};

struct Fixtures {
    static constexpr std::string_view kKey = "dispatch-bench-add";
    static constexpr std::string_view kTsKey = "dispatch-bench-add-tsjit";

    DispatchFn fn = nullptr;
    double compile_ns = 0.0;
    double ts_lazy_first_call_ns = 0.0;

    int32_t in_buf[8] = {1, 2, 3, 4, 5, 6, 7, 8};

    std::atomic<void *> atomic_fn{nullptr};
    std::atomic<int> obj_state{1};
    std::atomic<void *> state_fn{nullptr};

    std::shared_mutex rw_mutex;
    std::mutex mutex;
    std::unordered_map<std::string_view, void *, StringViewHash> cache;

    tsjit::TsjitContext ts_ctx{tsjit::TsjitContext::EagerInit{}};
    tsjit::SimjitFunction<void(size_t, InputArr<I32>, OutputArr<I32>)> ts_func{ts_ctx, kTsKey, bench_build_add};

    Fixtures() {
        auto start = std::chrono::steady_clock::now();
        CallerInfo caller{kBenchTypes, kBenchRoles, 2};
        auto result = ctx.compile_function(kKey, bench_build_add, &caller);
        auto stop = std::chrono::steady_clock::now();
        if (!result) { throw std::runtime_error(result.error().info.verbose()); }
        compile_ns = std::chrono::duration<double, std::nano>(stop - start).count();
        fn = reinterpret_cast<DispatchFn>(result->fn);
        atomic_fn.store(reinterpret_cast<void *>(fn), std::memory_order_release);
        state_fn.store(reinterpret_cast<void *>(fn), std::memory_order_release);
        cache.emplace(kKey, reinterpret_cast<void *>(fn));
        std::fprintf(stderr, "compile_function wall time: %.0f ns\n", compile_ns);

        start = std::chrono::steady_clock::now();
        int32_t out = 0;
        ts_func(1, in_buf, &out);
        stop = std::chrono::steady_clock::now();
        ts_lazy_first_call_ns = std::chrono::duration<double, std::nano>(stop - start).count();
        std::fprintf(stderr, "tsjit lazy first call wall time: %.0f ns\n", ts_lazy_first_call_ns);
    }

    static Fixtures &get() {
        static Fixtures fixtures;
        return fixtures;
    }

private:
    JitContext ctx;
};

void run_kernel(DispatchFn fn, const Fixtures &f) {
    int32_t out = 0;
    fn(1, f.in_buf, &out);
    benchmark::DoNotOptimize(out);
}

void BM_RawPointer(benchmark::State &state) {
    auto &f = Fixtures::get();
    DispatchFn fn = f.fn;
    for (auto _ : state) {
        run_kernel(fn, f);
    }
}
BENCHMARK(BM_RawPointer);

void BM_FunctionHolder(benchmark::State &state) {
    auto &f = Fixtures::get();
    jit::FunctionHolder<void(size_t, const int32_t *, int32_t *)> holder{f.fn};
    for (auto _ : state) {
        int32_t out = 0;
        holder(1, f.in_buf, &out);
        benchmark::DoNotOptimize(out);
    }
}
BENCHMARK(BM_FunctionHolder);

void BM_AtomicFnPointer(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        void *p = f.atomic_fn.load(std::memory_order_acquire);
        if (p) { run_kernel(reinterpret_cast<DispatchFn>(p), f); }
    }
}
BENCHMARK(BM_AtomicFnPointer);

void BM_AtomicStateAndFn(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        int s = f.obj_state.load(std::memory_order_acquire);
        if (s == 1) {
            void *p = f.state_fn.load(std::memory_order_acquire);
            if (p) { run_kernel(reinterpret_cast<DispatchFn>(p), f); }
        }
    }
}
BENCHMARK(BM_AtomicStateAndFn);

void BM_RwlockNameCache(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        DispatchFn fn = nullptr;
        {
            std::shared_lock<std::shared_mutex> lock(f.rw_mutex);
            auto it = f.cache.find(Fixtures::kKey);
            if (it != f.cache.end()) { fn = reinterpret_cast<DispatchFn>(it->second); }
        }
        if (fn) { run_kernel(fn, f); }
    }
}
BENCHMARK(BM_RwlockNameCache);

void BM_MutexNameCache(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        DispatchFn fn = nullptr;
        {
            std::lock_guard<std::mutex> lock(f.mutex);
            auto it = f.cache.find(Fixtures::kKey);
            if (it != f.cache.end()) { fn = reinterpret_cast<DispatchFn>(it->second); }
        }
        if (fn) { run_kernel(fn, f); }
    }
}
BENCHMARK(BM_MutexNameCache);

void BM_UnlockedNameCache(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        auto it = f.cache.find(Fixtures::kKey);
        if (it != f.cache.end()) { run_kernel(reinterpret_cast<DispatchFn>(it->second), f); }
    }
}
BENCHMARK(BM_UnlockedNameCache);

void BM_RwlockOnly(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        std::shared_lock<std::shared_mutex> lock(f.rw_mutex);
        benchmark::DoNotOptimize(&lock);
    }
}
BENCHMARK(BM_RwlockOnly);

void BM_CompileFunction(benchmark::State &state) {
    size_t counter = 0;
    for (auto _ : state) {
        JitContext ctx;
        ctx.set_policy(CompilePolicy::Scalar);
        CallerInfo caller{kBenchTypes, kBenchRoles, 2};
        std::string name = "bench-compile-" + std::to_string(counter++);
        auto start = std::chrono::steady_clock::now();
        auto result = ctx.compile_function(name, bench_build_add, &caller);
        auto stop = std::chrono::steady_clock::now();
        if (!result) {
            state.SkipWithError(result.error().info.message.c_str());
            return;
        }
        benchmark::DoNotOptimize(result->fn);
        state.SetIterationTime(std::chrono::duration<double>(stop - start).count());
    }
}
BENCHMARK(BM_CompileFunction)->UseManualTime()->Unit(benchmark::kMicrosecond);

void BM_TsSimjitFunction(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        int32_t out = 0;
        f.ts_func(1, f.in_buf, &out);
        benchmark::DoNotOptimize(out);
    }
}
BENCHMARK(BM_TsSimjitFunction);

void BM_TsEagerFunction(benchmark::State &state) {
    auto &f = Fixtures::get();
    auto eager = tsjit::vectorized_function<void(size_t, InputArr<I32>, OutputArr<I32>)>(
        f.ts_ctx, "dispatch-bench-add-tsjit-eager", bench_build_add);
    for (auto _ : state) {
        int32_t out = 0;
        eager(1, f.in_buf, &out);
        benchmark::DoNotOptimize(out);
    }
}
BENCHMARK(BM_TsEagerFunction);

void BM_TsContextFindCached(benchmark::State &state) {
    auto &f = Fixtures::get();
    CallerInfo caller{kBenchTypes, kBenchRoles, 2};
    for (auto _ : state) {
        void *fn = f.ts_ctx.find_cached_function(Fixtures::kTsKey, &caller);
        benchmark::DoNotOptimize(fn);
    }
}
BENCHMARK(BM_TsContextFindCached);

void BM_TsContextCompileHit(benchmark::State &state) {
    auto &f = Fixtures::get();
    CallerInfo caller{kBenchTypes, kBenchRoles, 2};
    for (auto _ : state) {
        auto result = f.ts_ctx.compile_function(Fixtures::kTsKey, bench_build_add, &caller);
        if (!result) {
            state.SkipWithError(result.error().info.message.c_str());
            return;
        }
        benchmark::DoNotOptimize(result->fn);
    }
}
BENCHMARK(BM_TsContextCompileHit);

void BM_TsCompileFunction(benchmark::State &state) {
    size_t counter = 0;
    for (auto _ : state) {
        tsjit::TsjitContext ctx{tsjit::TsjitContext::EagerInit{}};
        ctx.set_policy(CompilePolicy::Scalar);
        CallerInfo caller{kBenchTypes, kBenchRoles, 2};
        std::string name = "tsjit-bench-compile-" + std::to_string(counter++);
        auto start = std::chrono::steady_clock::now();
        auto result = ctx.compile_function(name, bench_build_add, &caller);
        auto stop = std::chrono::steady_clock::now();
        if (!result) {
            state.SkipWithError(result.error().info.message.c_str());
            return;
        }
        benchmark::DoNotOptimize(result->fn);
        state.SetIterationTime(std::chrono::duration<double>(stop - start).count());
    }
}
BENCHMARK(BM_TsCompileFunction)->UseManualTime()->Unit(benchmark::kMicrosecond);

void BM_RawPointer_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    DispatchFn fn = f.fn;
    for (auto _ : state) {
        run_kernel(fn, f);
    }
}
BENCHMARK(BM_RawPointer_4T)->Threads(4);

void BM_AtomicFnPointer_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        void *p = f.atomic_fn.load(std::memory_order_acquire);
        if (p) { run_kernel(reinterpret_cast<DispatchFn>(p), f); }
    }
}
BENCHMARK(BM_AtomicFnPointer_4T)->Threads(4);

void BM_RwlockNameCache_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        DispatchFn fn = nullptr;
        {
            std::shared_lock<std::shared_mutex> lock(f.rw_mutex);
            auto it = f.cache.find(Fixtures::kKey);
            if (it != f.cache.end()) { fn = reinterpret_cast<DispatchFn>(it->second); }
        }
        if (fn) { run_kernel(fn, f); }
    }
}
BENCHMARK(BM_RwlockNameCache_4T)->Threads(4);

void BM_MutexNameCache_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        DispatchFn fn = nullptr;
        {
            std::lock_guard<std::mutex> lock(f.mutex);
            auto it = f.cache.find(Fixtures::kKey);
            if (it != f.cache.end()) { fn = reinterpret_cast<DispatchFn>(it->second); }
        }
        if (fn) { run_kernel(fn, f); }
    }
}
BENCHMARK(BM_MutexNameCache_4T)->Threads(4);

void BM_TsSimjitFunction_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    for (auto _ : state) {
        int32_t out = 0;
        f.ts_func(1, f.in_buf, &out);
        benchmark::DoNotOptimize(out);
    }
}
BENCHMARK(BM_TsSimjitFunction_4T)->Threads(4);

void BM_TsContextFindCached_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    CallerInfo caller{kBenchTypes, kBenchRoles, 2};
    for (auto _ : state) {
        void *fn = f.ts_ctx.find_cached_function(Fixtures::kTsKey, &caller);
        benchmark::DoNotOptimize(fn);
    }
}
BENCHMARK(BM_TsContextFindCached_4T)->Threads(4);

void BM_TsContextCompileHit_4T(benchmark::State &state) {
    auto &f = Fixtures::get();
    CallerInfo caller{kBenchTypes, kBenchRoles, 2};
    for (auto _ : state) {
        auto result = f.ts_ctx.compile_function(Fixtures::kTsKey, bench_build_add, &caller);
        if (!result) {
            state.SkipWithError(result.error().info.message.c_str());
            return;
        }
        benchmark::DoNotOptimize(result->fn);
    }
}
BENCHMARK(BM_TsContextCompileHit_4T)->Threads(4);

} // namespace

BENCHMARK_MAIN();
