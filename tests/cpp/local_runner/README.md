# Native JSON bundle runner

`build/debug/local_runner` executes existing native `tests.jsonl` bundles without temporary source files, object files,
shared libraries, subprocess compilation, or `dlopen`. It is a developer-only target and requires the C++, LLVM, and
AsmJit backends plus Clang headers, `libclang-cpp`, and Google Benchmark >= 1.8: benchmark registration passes
`std::string` names to `benchmark::RegisterBenchmark`, an overload that only exists from 1.8.0 onward (older releases
take `const char*` only, and the build fails with a `no matching function` error).

```sh
make local-runner
make run-local-runner
```

The runner parses JSON lines concurrently, balances C++ and LLVM expressions into in-memory compilation groups,
materializes raw AsmJit code in worker-local runtimes, and schedules a case as soon as all of its implementations are
ready. Cases execute concurrently, while implementations within a case execute sequentially against the same generated
inputs. Results are retained and reported in JSON input order.

The C++ path uses Clang `EmitLLVMOnlyAction` and an in-memory VFS. The LLVM path links group-local modules and runs the
selected O1 or O3 pipeline with the native target machine. Both paths materialize through persistent worker-owned
`LLVMSession` instances. Each session disables ORC compilation threads and is used by only its scheduler worker, so the
runner's task pool owns all compilation concurrency. AsmJit likewise uses one persistent runtime for each worker.

The runner is native-architecture only and rejects `--isolate`. Python code entries are counted and skipped,
inspection-only code is ignored, and correctness cases with fewer than two stable native implementations are counted as
comparison-skipped.

Use `--bench` to benchmark native implementations in-process through Google Benchmark. Benchmark mode uses 4,096 rows
by default, prepares benchmark descriptors concurrently, initializes buffers outside each measured loop, measures
implementations serially, and adds O3 copies of scalar C++ and LLVM implementations to match the Python benchmark
workflow. `--rows` overrides the benchmark row count. Standard Google Benchmark `--benchmark_*` options are forwarded
when written in `--option=value` form, for example:

```sh
build/debug/local_runner --bench --file tests.jsonl --test-id tpcds:3 \
  --benchmark_min_time=0.1s --benchmark_repetitions=3

make run-local-runner \
  LOCAL_RUNNER_ARGS='--bench --max 1 --benchmark_min_time=0.1s'
```

Use `--test-id`, `--suite`, or `--max` for focused benchmarking. Google Benchmark calibrates every implementation
independently, so benchmarking an entire native bundle is intentionally much slower than correctness execution.
Use the `--backends <csv>` option to select code backends; bare names (`asmjit`, `llvm`, `cpp`) include their `_s` scalar-lowering variants, and explicit names like `asmjit_s` select exactly that entry. `--bench-o3` controls
whether O3 copies are generated for no implementations, scalar implementations only (the default), or all selected C++
and LLVM implementations.

Output is concise by default: successful case labels and structured-error skip lines are suppressed. Use
`--verbose-item` when debugging to restore per-record output.

Use `--timings` to report submitted/completed task counts, active high-water marks, additive per-queue thread CPU time,
each queue's first-start to last-finish wall span, and end-to-end wall time. Compilation averages are reported separately
for C++ text and LLVM IR text, at O1 and O3; every average covers parsing/compilation through executable-pointer lookup
and is amortized by the number of functions in its compilation groups. `--workers`, `--rows`, and `--seed` make
concurrency and generated inputs explicit.

## LLVM and clang selection

local_runner compiles `cpp` code entries in-process through the linked
`libclang-cpp` and `llvm` code entries through the linked LLVM libraries, so the
LLVM installation is fixed at configure time. To target a custom installation,
reconfigure through the Makefile wrapper with the discovery environment:

```sh
LLVM_CONFIG=/path/to/llvm-config make debug
```

`LLVM_CONFIG` (environment, picked up by the CMake discovery) selects the
installation; `LLVM_CLANG` overrides the clang pick, which is version-matched
against that installation's `llvm-config`. Discovery results are cached in the
build directory, so an installation switch needs a clean `build/` (or removing
the cached `LLVM_CONFIG`/`CLANG_EXECUTABLE` entries). The `llvm` code entries in
a bundle must come from the same LLVM major version as the linked libraries. The
standalone inspection tools resolve their clang and objdump at runtime — see
`scripts/llvm_discovery.py`.
