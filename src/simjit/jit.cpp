// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/jit.h"
#include "simjit/asmjit.h"
#include "simjit/compiler.h"
#include "simjit/core/vectorizer.h"

#include <array>
#include <chrono>
#include <unordered_map>
#include <utility>

namespace simjit {
namespace jit {

namespace {

#define jit_failure(_subkind, ...) simjit_exception(ErrorModule::JIT, ErrorKind::JitFailure, _subkind, __VA_ARGS__)

static const char *show_arch(Arch arch) {
    switch (arch) {
    case Arch::Amd64_AVX512: return "x86-avx512";
    case Arch::Amd64_AVX512_YMM: return "x86-avx512-ymm";
    case Arch::Arm64_NEON: return "arm64-neon";
    }
    return "unknown";
}

static bool can_jit_target_on_host(Arch target, Arch host) {
    return target == host || (is_x86_arch(target) && is_x86_arch(host));
}

struct FunctionRecord {
    void *fn_ptr{};
    bool vectorized = false;
    std::vector<ArgumentDecl> args;
    std::vector<hir::ArgumentUsage> usages;
    std::string identifier;
};

struct CaptureSink {
    DebugStage stages = DebugStage::HIR;
    DebugSnapshot *snapshot = nullptr;

    bool captures(DebugStage stage) const noexcept { return snapshot != nullptr && bool(stages & stage); }
};

struct CompiledFn {
    void *fn = nullptr;
    bool vectorized = false;
};

class FunctionCache {
public:
    FunctionRecord *find(std::string_view identifier) {
        auto [first, last] = records_.equal_range(hash_identifier(identifier));
        for (auto it = first; it != last; ++it) {
            if (std::string_view{it->second.identifier} == identifier) { return &it->second; }
        }
        return nullptr;
    }

    const FunctionRecord *find(std::string_view identifier) const {
        auto [first, last] = records_.equal_range(hash_identifier(identifier));
        for (auto it = first; it != last; ++it) {
            if (std::string_view{it->second.identifier} == identifier) { return &it->second; }
        }
        return nullptr;
    }

    void insert_or_assign(std::string_view identifier, FunctionRecord record) {
        record.identifier = std::string{identifier};

        auto [first, last] = records_.equal_range(hash_identifier(identifier));
        for (auto it = first; it != last; ++it) {
            if (std::string_view{it->second.identifier} == identifier) {
                it->second = std::move(record);
                return;
            }
        }
        records_.emplace(hash_identifier(identifier), std::move(record));
    }

    bool erase(std::string_view identifier) {
        auto [first, last] = records_.equal_range(hash_identifier(identifier));
        for (auto it = first; it != last; ++it) {
            if (std::string_view{it->second.identifier} == identifier) {
                records_.erase(it);
                return true;
            }
        }
        return false;
    }

    size_t size() const { return records_.size(); }

    std::vector<std::string> identifiers() const {
        std::vector<std::string> out;
        out.reserve(records_.size());
        for (const auto &[_, record] : records_) {
            out.push_back(record.identifier);
        }
        return out;
    }

private:
    static size_t hash_identifier(std::string_view identifier) { return std::hash<std::string_view>{}(identifier); }

    std::unordered_multimap<size_t, FunctionRecord> records_{};
};

} // namespace

static const char *policy_name(CompilePolicy policy) {
    switch (policy) {
    case CompilePolicy::BestEffort: return "best-effort";
    case CompilePolicy::Vectorized: return "vectorized";
    case CompilePolicy::Scalar: return "scalar";
    }
    SIMJIT_UNREACHABLE();
}

static const char *show_jit_argument_role_name(JitArgumentRole role) {
    switch (role) {
    case JitArgumentRole::InputArray: return "input array";
    case JitArgumentRole::InputConstant: return "input constant";
    case JitArgumentRole::OutputArray: return "output array";
    case JitArgumentRole::OutputScalar: return "output scalar";
    case JitArgumentRole::OutputSafetyCheck: return "output safety check";
    case JitArgumentRole::Unrestricted: return "unrestricted";
    }
    SIMJIT_UNREACHABLE();
}

static std::string show_jit_argument_role(JitArgumentRole mask) {
    constexpr JitArgumentRole named_roles[] = {JitArgumentRole::InputArray, JitArgumentRole::InputConstant,
                                               JitArgumentRole::OutputArray, JitArgumentRole::OutputScalar,
                                               JitArgumentRole::OutputSafetyCheck};
    std::string result;
    for (JitArgumentRole role : named_roles) {
        if ((mask & role) == role) {
            if (!result.empty()) { result += " | "; }
            result += show_jit_argument_role_name(role);
        }
    }
    return result;
}

static JitArgumentRole derived_jit_argument_role(const hir::ArgumentUsage &usage) {
    if (bool(usage & hir::ArgumentUsage::SafetyCheck)) { return JitArgumentRole::OutputSafetyCheck; }
    if (bool(usage & hir::ArgumentUsage::AggregateWrite)) { return JitArgumentRole::OutputScalar; }
    if (bool(usage & (hir::ArgumentUsage::SequentialWrite | hir::ArgumentUsage::RandomWrite |
                      hir::ArgumentUsage::AppendWrite))) {
        return JitArgumentRole::OutputArray;
    }
    if (bool(usage & hir::ArgumentUsage::SplatRead) && !bool(usage & hir::ArgumentUsage::ArrayRead)) {
        return JitArgumentRole::InputConstant;
    }
    return JitArgumentRole::InputArray;
}

static bool can_best_effort_fallback(const ErrorInfo &error) {
    bool vectorizer_rejection =
        (error.module == ErrorModule::Vectorizer) &&
        ((error.kind == ErrorKind::VectorizationFailed) ||
         (error.kind == ErrorKind::Unsupported && error.subkind == ErrorSubKind::UnsupportedFeature));
    bool backend_rejection =
        (error.kind == ErrorKind::Unsupported) && (error.subkind == ErrorSubKind::UnsupportedBackendFeature);
    return vectorizer_rejection || backend_rejection;
}

static uint64_t elapsed_ns(std::chrono::steady_clock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

static void typecheck_function(std::string_view identifier, size_t decl_count, const ArgumentDecl *decls,
                               const hir::ArgumentUsage *usages, const CallerInfo *caller) {
    if (caller == nullptr) { return; }

    if (decl_count != caller->expected_arg_count) {
        jit_failure(ErrorSubKind::ArgumentMismatch, "%.*s Argument count mismatch: expected %zu, got %zu",
                    (int)identifier.length(), identifier.data(), caller->expected_arg_count, decl_count);
    }
    for (size_t i = 0; i < decl_count; ++i) {
        const ArgumentDecl &arg = decls[i];
        JitArgumentRole actual_role = derived_jit_argument_role(usages[i]);
        if ((caller->expected_roles[i] & actual_role) != actual_role) {
            jit_failure(ErrorSubKind::ArgumentMismatch,
                        "[%.*s] Argument [%zu] role mismatch: expected one of {%s}, got %s", (int)identifier.length(),
                        identifier.data(), i, show_jit_argument_role(caller->expected_roles[i]).c_str(),
                        show_jit_argument_role(actual_role).c_str());
        }
        if (caller->expected_types[i] != arg.dtype) {
            jit_failure(ErrorSubKind::ArgumentMismatch, "[%.*s] Argument [%zu] type mismatch: expected %s, got %s",
                        (int)identifier.length(), identifier.data(), i, show_scalar_dtype(caller->expected_types[i]),
                        show_scalar_dtype(arg.dtype));
        }
    }
}

class JitContextImpl {
public:
    JitContextImpl() = delete;
    explicit JitContextImpl(Arch arch) : ctx_(arena_, "expr", CodeTransformations::Default, arch), session_(arch) {
        Arch host_arch = session_.host_arch();
        if (!can_jit_target_on_host(ctx_.arch, host_arch)) {
            jit_failure(ErrorSubKind::UnsupportedHostFeature,
                        "JIT target %s cannot execute on host %s; use inspection emitters for "
                        "cross-target code generation",
                        show_arch(ctx_.arch), show_arch(host_arch));
        }
        if (is_x86_arch(host_arch)) {
            if (!session_.host_supports_x86_backend()) {
                jit_failure(ErrorSubKind::UnsupportedHostFeature,
                            "Amd64 machine should support BMI2 instruction set (Haswell and newer)");
            }
            host_supports_vectorization_ = session_.host_supports_vectorization();
            ctx_.host_supported_vector_special_ops = session_.host_supported_vector_special_ops();
        } else if (host_arch == Arch::Arm64_NEON) {
            host_supports_vectorization_ = true;
            ctx_.host_supported_vector_special_ops = session_.host_supported_vector_special_ops();
        } else {
            jit_failure(ErrorSubKind::UnsupportedHostFeature, "Unknown host architecture %d", (int)host_arch);
        }
    }

    void *call_asmjit(const mir::Function *func, bool emit_machine_code, bool emit_asm, AsmjitCompileResult &result) {
        AsmjitCompileOptions opts{emit_machine_code, emit_asm, &session_};
        compile_asmjit(func, opts, result);
        return session_.add_compiled_function();
    }

    void *compile(const mir::Function *func) {
        AsmjitCompileResult result{};
        return call_asmjit(func, false, false, result);
    }

    void require_host_vectorization() const {
        if (!host_supports_vectorization_) {
            jit_failure(ErrorSubKind::UnsupportedHostFeature, "Host machine does not support vectorization");
        }
    }

    mir::Function *lower_function(const hir::Function *fn) {
        switch (policy_) {
        case CompilePolicy::BestEffort:
            if (host_supports_vectorization_ && !fn->is_scalar_only()) {
                auto vectorized = try_lower_vectorized(fn);
                if (vectorized) { return vectorized.value(); }
                if (!can_best_effort_fallback(vectorized.error())) {
                    throw SimjitException(std::move(vectorized.error()));
                }
            }
            return lower_scalar(fn);
        case CompilePolicy::Vectorized:
            require_host_vectorization();
            if (fn->is_scalar_only()) {
                if (fn->vectorization_hint == hir::VectorizationHint::UnsupportedSpecialOps) {
                    jit_failure(ErrorSubKind::UnsupportedFeature,
                                "Failed to compile vectorized: unsupported vector special operations: %s",
                                hir::show_special_ops(fn->unsupported_vector_special_ops()).c_str());
                }
                jit_failure(ErrorSubKind::UnsupportedFeature,
                            "Failed to compile vectorized: function is marked as only scalar");
            }
            return lower_vectorized(fn);
        case CompilePolicy::Scalar: return lower_scalar(fn);
        }
        SIMJIT_UNREACHABLE();
    }

    CompiledFn lower_and_compile_function(const hir::Function *fn, const CaptureSink &sink) {
        switch (policy_) {
        case CompilePolicy::BestEffort:
            if (host_supports_vectorization_ && !fn->is_scalar_only()) {
                auto vectorized = try_lower_vectorized(fn);
                if (vectorized) {
                    try {
                        return {compile(vectorized.value()), true};
                    } catch (const SimjitException &e) {
                        if (!can_best_effort_fallback(e.info())) { throw; }
                        if (sink.snapshot != nullptr) { sink.snapshot->vectorization_exception = e.info().verbose(); }
                    }
                } else if (can_best_effort_fallback(vectorized.error())) {
                    if (sink.snapshot != nullptr) {
                        sink.snapshot->vectorization_exception = vectorized.error().verbose();
                    }
                } else {
                    throw SimjitException(std::move(vectorized.error()));
                }
            }
            return {compile(lower_scalar(fn)), false};
        case CompilePolicy::Vectorized:
            require_host_vectorization();
            if (fn->is_scalar_only()) {
                if (fn->vectorization_hint == hir::VectorizationHint::UnsupportedSpecialOps) {
                    jit_failure(ErrorSubKind::UnsupportedFeature,
                                "Failed to compile vectorized: unsupported vector special operations: %s",
                                hir::show_special_ops(fn->unsupported_vector_special_ops()).c_str());
                }
                jit_failure(ErrorSubKind::UnsupportedFeature,
                            "Failed to compile vectorized: function is marked as only scalar");
            }
            return {compile(lower_vectorized(fn)), true};
        case CompilePolicy::Scalar: return {compile(lower_scalar(fn)), false};
        }
        SIMJIT_UNREACHABLE();
    }

    const FunctionRecord *find_and_typecheck_function(std::string_view identifier, const CallerInfo *caller) {
        if (const FunctionRecord *record = funcs_.find(identifier)) {
            typecheck_function(identifier, record->args.size(), record->args.data(), record->usages.data(), caller);
            return record;
        }
        return nullptr;
    }

    void save_function(const hir::Function *fn, std::string_view identifier, const CompiledFn &compiled) {
        FunctionRecord record{compiled.fn, compiled.vectorized, {}, {}, {}};
        record.args.insert(record.args.end(), fn->args.begin(), fn->args.end());
        record.usages.assign(fn->argument_usage.begin(), fn->argument_usage.end());
        funcs_.insert_or_assign(identifier, std::move(record));
    }

    CompiledFn compile_internal(std::string_view identifier, const hir::Function *hir, const CallerInfo *caller,
                                const CaptureSink &sink) {
        typecheck_function(identifier, hir->args.size(), hir->args.data(), hir->argument_usage.data(), caller);
        if (funcs_.size() >= ctx_.build_limits.max_cached_functions) {
            jit_failure(ErrorSubKind::CacheLimitExceeded, "JIT function cache is full (%zu >= %zu)", funcs_.size(),
                        ctx_.build_limits.max_cached_functions);
        }
        CompiledFn result = lower_and_compile_function(hir, sink);
        save_function(hir, identifier, result);
        return result;
    }

    Statistics statistics() const {
        Statistics s;
        s.function_count = funcs_.size();
        s.cache_hits = cache_hits_;
        s.cache_misses = cache_misses_;
        s.compilation_attempts = compilation_attempts_;
        s.compilation_failures = compilation_failures_;
        s.compilation_successes = compilation_successes_;

        auto inner = session_.allocator_statistics();
        s.jit_memory_allocation_count = inner.allocation_count;
        s.jit_memory_block_count = inner.block_count;
        s.jit_overhead_memory = inner.overhead_memory;
        s.jit_reserved_memory = inner.reserved_memory;
        s.jit_used_memory = inner.used_memory;

        return s;
    }

    void *find_cached_function(std::string_view identifier, const CallerInfo *caller);
    nonstd::expected<CompileOutcome, FailedCompile>
    compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                     const CallerInfo *caller, const DebugCapture *capture, DebugSnapshot *captured);
    void capture_debug_information(const hir::Function *fn, const CaptureSink &sink, DebugSnapshot &snapshot) noexcept;
    hir::Function *build_hir(const function_ref<void(FunctionBuilder &)> &build_fn, const CaptureSink &sink);
    std::string bug_report() const;

    bool release(std::string_view identifier) {
        if (const FunctionRecord *record = funcs_.find(identifier)) {
            session_.release_compiled_function(record->fn_ptr);
            funcs_.erase(identifier);
            return true;
        }
        return false;
    }

    std::vector<std::string> function_identifiers() const { return funcs_.identifiers(); }

private:
    MemoryArena arena_{};
    CompilationContext ctx_;
    AsmjitSession session_;
    FunctionCache funcs_{};

    bool host_supports_vectorization_ = false;
    CompilePolicy policy_ = CompilePolicy::BestEffort;
    size_t cache_hits_ = 0;
    size_t cache_misses_ = 0;
    size_t compilation_attempts_ = 0;
    size_t compilation_successes_ = 0;
    size_t compilation_failures_ = 0;

    friend class JitContext;
};

JitContext::JitContext() : impl_(new JitContextImpl(Arch::Native)) {
}

JitContext::JitContext(Arch arch) : impl_(new JitContextImpl(arch)) {
}

JitContext::JitContext(JitContext &&other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

JitContext::~JitContext() noexcept {
    delete impl_;
}

void JitContext::set_policy(CompilePolicy compile_policy) {
    if (compile_policy == CompilePolicy::Vectorized) { impl_->require_host_vectorization(); }
    impl_->policy_ = compile_policy;
}

CompilePolicy JitContext::policy() const noexcept {
    return impl_->policy_;
}

void JitContext::set_transformations(CodeTransformations transform_flags) noexcept {
    impl_->ctx_.transformations = transform_flags;
}

CodeTransformations JitContext::transformations() const noexcept {
    return impl_->ctx_.transformations;
}

void JitContext::set_build_limits(const BuildLimits &limits) noexcept {
    impl_->ctx_.build_limits = limits;
}

const BuildLimits &JitContext::build_limits() const noexcept {
    return impl_->ctx_.build_limits;
}

JitContext &JitContext::operator=(JitContext &&other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

static void capture_asmjit(const mir::Function *func, bool emit_machine_code, bool emit_asm,
                           AsmjitCompileResult &result) {
    AsmjitCompileOptions opts{emit_machine_code, emit_asm, nullptr};
    compile_asmjit(func, opts, result);
}

void JitContextImpl::capture_debug_information(const hir::Function *fn, const CaptureSink &sink,
                                               DebugSnapshot &snapshot) noexcept {
    // HIR is captured independently. If it failed, nothing to do.
    if (fn == nullptr) { return; }

    if (sink.captures(DebugStage::HIR)) {
        try {
            snapshot.hir = hir::print_function(fn);
        } catch (...) {}
    }
#if SIMJIT_ENABLE_SERIALIZATION
    if (sink.captures(DebugStage::Serialized)) {
        try {
            snapshot.serialized = serialize(fn);
        } catch (...) {}
    }
#endif
    if (sink.captures(DebugStage::Vectorizer) && policy_ != CompilePolicy::Scalar) {
        try {
            const auto *vec_result = vect::hir_to_vect(fn);
            snapshot.vectorizer = vect::print_function(vec_result);
        } catch (...) {}
    }
    if (sink.captures(DebugStage::MIR)) {
        try {
            const auto *mir = lower_function(fn);
            snapshot.mir = mir::print_function(mir);
        } catch (...) {}
    }
    if (sink.captures(DebugStage::ASM) || sink.captures(DebugStage::MachineCode)) {
        try {
            const auto *mir = lower_function(fn);
            AsmjitCompileResult result{};
            capture_asmjit(mir, sink.captures(DebugStage::MachineCode), sink.captures(DebugStage::ASM), result);
            snapshot.asm_code = std::move(result.asm_code);
            snapshot.machine_code = std::move(result.machine_code);
        } catch (...) {}
    }
}

hir::Function *JitContextImpl::build_hir(const function_ref<void(FunctionBuilder &)> &build_fn,
                                         const CaptureSink &sink) {
    FunctionBuilder builder{ctx_};
    build_fn(builder);
    hir::Function *fn = builder.build();

    // Eager capture for HIR info. This makes sure we have enough debug information available to easily reproduce
    // the error. Obviously, this has non-zero overhead. However, we don't expect debug information to be enabled
    // always.
    if (sink.captures(DebugStage::HIR)) { sink.snapshot->hir = hir::print_function(fn); }
#if SIMJIT_ENABLE_SERIALIZATION
    if (sink.captures(DebugStage::Serialized)) { sink.snapshot->serialized = serialize(fn); }
#endif
    return fn;
}

void *JitContextImpl::find_cached_function(std::string_view identifier, const CallerInfo *caller) {
    if (const FunctionRecord *record = find_and_typecheck_function(identifier, caller)) {
        ++cache_hits_;
        return record->fn_ptr;
    }
    ++cache_misses_;
    return nullptr;
}

nonstd::expected<CompileOutcome, FailedCompile>
JitContextImpl::compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                                 const CallerInfo *caller, const DebugCapture *capture, DebugSnapshot *captured) {
    if (const FunctionRecord *record = find_and_typecheck_function(identifier, caller)) {
        ++cache_hits_;
        return CompileOutcome{record->fn_ptr, record->vectorized, 0};
    }

    ++cache_misses_;
    ++compilation_attempts_;
    const auto compilation_start = std::chrono::steady_clock::now();

    DebugSnapshot captured_snapshot{};
    CaptureSink sink{};
    if (capture != nullptr && capture->enabled()) {
        sink.stages = capture->stages;
        sink.snapshot = &captured_snapshot;
    }

    CompileOutcome outcome{};
    hir::Function *hir = nullptr;
    auto fail = [&](ErrorInfo info) -> nonstd::expected<CompileOutcome, FailedCompile> {
        ++compilation_failures_;
        FailedCompile failure{};
        failure.info = std::move(info);
        failure.duration_ns = elapsed_ns(compilation_start);
        if (capture != nullptr && capture->on_error) {
            failure.snapshot = std::move(captured_snapshot);
            capture_debug_information(hir, sink, failure.snapshot);
        }
        return nonstd::unexpected<FailedCompile>(std::move(failure));
    };

    try {
        arena_.clear();
        hir = build_hir(build_fn, sink);
        CompiledFn compiled = compile_internal(identifier, hir, caller, sink);
        outcome.fn = compiled.fn;
        outcome.vectorized = compiled.vectorized;
    } catch (const SimjitException &e) { return fail(e.info()); } catch (const std::exception &e) {
        return fail(
            ErrorInfo{ErrorModule::Generic, ErrorKind::InternalInvariant, ErrorSubKind::ExternalFailure, e.what()});
    }
    outcome.duration_ns = elapsed_ns(compilation_start);
    if (capture != nullptr && capture->on_success && captured != nullptr) {
        *captured = std::move(captured_snapshot);
        capture_debug_information(hir, sink, *captured);
    }
    ++compilation_successes_;
    return outcome;
}

static void append_section(std::string &out, const char *name, std::string_view content) {
    out += "=== ";
    out += name;
    out += " ===\n";
    if (content.empty()) {
        out += "<empty>\n";
    } else {
        out.append(content.data(), content.size());
        if (content.back() != '\n') { out += '\n'; }
    }
}

static std::string hex_bytes(const std::vector<uint8_t> &bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 3);
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (i != 0) { out += ' '; }
        uint32_t b = bytes[i];
        out += kHex[b >> 4u];
        out += kHex[b & 0xfu];
    }
    return out;
}

std::string snapshot_report(const DebugSnapshot &snapshot) {
    std::string out;
    append_section(out, "vectorization exception", snapshot.vectorization_exception);
    append_section(out, "HIR", snapshot.hir);
#if SIMJIT_ENABLE_SERIALIZATION
    append_section(out, "serialized HIR", snapshot.serialized);
#endif
    append_section(out, "vectorizer", snapshot.vectorizer);
    append_section(out, "MIR", snapshot.mir);
    append_section(out, "ASM", snapshot.asm_code);
    out += "=== machine code ===\n";
    out += simjit::format("size: %zu\n", snapshot.machine_code.size());
    if (!snapshot.machine_code.empty()) { out += hex_bytes(snapshot.machine_code) + '\n'; }
    return out;
}

std::string failure_report(const FailedCompile &failure) {
    std::string out = "=== error ===\n";
    out += failure.info.verbose();
    out += '\n';
    out += snapshot_report(failure.snapshot);
    return out;
}

std::string JitContextImpl::bug_report() const {
    std::string out;
    out.reserve(4096);
    const Statistics s = statistics();
    const auto identifiers = function_identifiers();

    out += "=== context ===\n";
    simjit::format_to(out, "policy: %s\n", policy_name(policy_));
    simjit::format_to(out, "transformations: 0x%llx\n", (unsigned long long)ctx_.transformations);
    simjit::format_to(out, "function_count: %zu\n", s.function_count);
    simjit::format_to(out, "cache_hits: %zu\n", s.cache_hits);
    simjit::format_to(out, "cache_misses: %zu\n", s.cache_misses);
    simjit::format_to(out, "compilation_attempts: %zu\n", s.compilation_attempts);
    simjit::format_to(out, "compilation_successes: %zu\n", s.compilation_successes);
    simjit::format_to(out, "compilation_failures: %zu\n", s.compilation_failures);
    simjit::format_to(out, "jit_memory_block_count: %zu\n", s.jit_memory_block_count);
    simjit::format_to(out, "jit_memory_allocation_count: %zu\n", s.jit_memory_allocation_count);
    simjit::format_to(out, "jit_used_memory: %zu\n", s.jit_used_memory);
    simjit::format_to(out, "jit_reserved_memory: %zu\n", s.jit_reserved_memory);
    simjit::format_to(out, "jit_overhead_memory: %zu\n", s.jit_overhead_memory);

    out += "function_identifiers:";
    if (identifiers.empty()) {
        out += " <empty>\n";
    } else {
        out += '\n';
        for (const std::string &identifier : identifiers) {
            out += "- ";
            out += identifier;
            out += '\n';
        }
    }
    return out;
}

void *JitContext::find_cached_function(std::string_view identifier, const CallerInfo *caller) {
    return impl_->find_cached_function(identifier, caller);
}

nonstd::expected<CompileOutcome, FailedCompile>
JitContext::compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                             const CallerInfo *caller, const DebugCapture *capture, DebugSnapshot *captured) {
    return impl_->compile_function(identifier, build_fn, caller, capture, captured);
}

void *JitContext::build_and_compile(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                                    const CallerInfo *caller) {
    auto result = impl_->compile_function(identifier, build_fn, caller, nullptr, nullptr);
    if (!result) { throw SimjitException(result.error().info); }
    return result->fn;
}

Statistics JitContext::statistics() const noexcept {
    return impl_->statistics();
}

std::vector<std::string> JitContext::function_identifiers() const {
    return impl_->function_identifiers();
}

std::string JitContext::bug_report() const {
    return impl_->bug_report();
}

bool JitContext::delete_cached_function(std::string_view identifier) {
    return impl_->release(identifier);
}

void JitContext::clear() {
    CompilePolicy saved_policy = impl_->policy_;
    CodeTransformations saved_transformations = impl_->ctx_.transformations;
    BuildLimits saved_build_limits = impl_->ctx_.build_limits;
    Arch saved_arch = impl_->ctx_.arch;

    delete impl_;
    impl_ = new JitContextImpl(saved_arch);
    impl_->policy_ = saved_policy;
    impl_->ctx_.transformations = saved_transformations;
    impl_->ctx_.build_limits = saved_build_limits;
}

template <size_t... Idxs> using RawFunctionPtr = void (*)(size_t, decltype((void)Idxs, uintptr_t(0))...);

template <size_t... Idxs>
static void call_fn_ptr_impl(void *fn, size_t n, std::span<uintptr_t const> args, std::index_sequence<Idxs...>) {
    (void)args;
    using FnPtr = RawFunctionPtr<Idxs...>;
    ((FnPtr)(fn))(n, args[Idxs]...);
}

template <size_t N> static void call_fn_ptr_n(void *fn, size_t n, std::span<uintptr_t const> args) {
    SIMJIT_ASSERT(args.size() == N);
    call_fn_ptr_impl(fn, n, args, std::make_index_sequence<N>{});
}

using CallFnPtrThunk = void (*)(void *, size_t, std::span<uintptr_t const>);

template <size_t... Idxs> static constexpr auto make_call_fn_ptr_table(std::index_sequence<Idxs...>) {
    return std::array<CallFnPtrThunk, sizeof...(Idxs)>{&call_fn_ptr_n<Idxs>...};
}

void call_fn_ptr(void *fn, size_t n, std::span<uintptr_t const> args) {
    static constexpr auto dispatch_table =
        make_call_fn_ptr_table(std::make_index_sequence<MaxFunctionArgumentCount + 1>{});
    if (args.size() >= dispatch_table.size() || args.empty()) {
        jit_failure(ErrorSubKind::LimitExceeded, "Don't support argument count %zu", args.size());
    }
    dispatch_table[args.size()](fn, n, args);
}

} // namespace jit
} // namespace simjit
