// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/tsjit.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>

namespace simjit {
namespace tsjit {

struct TsjitContextImpl {
    jit::JitContext jit_ctx;
    std::mutex mutex;
};

[[noreturn]] static void tsjit_fatal(const char *message) noexcept {
    std::fprintf(stderr, "simjit::tsjit: %s\n", message);
    std::abort();
}

static TsjitContextImpl &require_impl(const std::unique_ptr<TsjitContextImpl> &impl) noexcept {
    if (!impl) { tsjit_fatal("context is not initialized; call init() first"); }
    return *impl;
}

SimjitFunctionBase::SimjitFunctionBase(TsjitContext &ctx, std::string_view identifier,
                                       void (*builder)(FunctionBuilder &)) noexcept
    : jit_ctx_(&ctx), builder_(builder) {
    try {
        identifier_ = identifier;
    } catch (const std::bad_alloc &e) { state_ = kStateFailed; }
}

SimjitFunctionBase::SimjitFunctionBase(const SimjitFunctionBase &other)
    : jit_ctx_(other.jit_ctx_), identifier_(other.identifier_), builder_(other.builder_),
      state_(other.state_.load(std::memory_order_acquire)) {
}

SimjitFunctionBase &SimjitFunctionBase::operator=(const SimjitFunctionBase &other) {
    if (this != &other) {
        state_.store(other.state_.load(std::memory_order_acquire), std::memory_order_release);
        jit_ctx_ = other.jit_ctx_;
        identifier_ = other.identifier_;
        builder_ = other.builder_;
    }
    return *this;
}

SimjitFunctionBase::SimjitFunctionBase(SimjitFunctionBase &&other) noexcept
    : jit_ctx_(other.jit_ctx_), identifier_(std::move(other.identifier_)), builder_(other.builder_),
      state_(other.state_.load(std::memory_order_acquire)) {
}

SimjitFunctionBase &SimjitFunctionBase::operator=(SimjitFunctionBase &&other) noexcept {
    if (this != &other) {
        state_.store(other.state_.load(std::memory_order_acquire), std::memory_order_release);
        jit_ctx_ = other.jit_ctx_;
        identifier_ = std::move(other.identifier_);
        builder_ = other.builder_;
    }
    return *this;
}

SimjitFunctionBase::~SimjitFunctionBase() noexcept = default;

uintptr_t SimjitFunctionBase::ensure_ready(uintptr_t state, const jit::CallerInfo &caller) {
    if (state == kStateFailed) { throw_sticky(); }

    auto result = jit_ctx_->compile_function(identifier_, builder_, &caller);
    if (!result) {
        uintptr_t expected = kStateNull;
        uintptr_t failed = kStateFailed;
        state_.compare_exchange_strong(expected, failed, std::memory_order_release, std::memory_order_relaxed);
        throw SimjitException(result.error().info);
    }

    uintptr_t fn = reinterpret_cast<uintptr_t>(result->fn);
    SIMJIT_ASSERT((fn & kStateFailed) == 0);
    publish(fn);
    return state_.load(std::memory_order_acquire);
}

void SimjitFunctionBase::publish(uintptr_t fn) noexcept {
    uintptr_t state = kStateNull;
    if (state_.compare_exchange_strong(state, fn, std::memory_order_release, std::memory_order_relaxed)) { return; }
    if (state == kStateFailed) {
        state_.compare_exchange_strong(state, fn, std::memory_order_release, std::memory_order_relaxed);
    }
}

[[noreturn]] void SimjitFunctionBase::throw_sticky() const {
    std::string message = "[";
    message += identifier_;
    message += "] previously failed to compile; compile it through a Context for the failure details";
    throw SimjitException(ErrorInfo{ErrorModule::JIT, ErrorKind::JitFailure, ErrorSubKind::None, std::move(message)});
}

TsjitContext::TsjitContext(EagerInit) : impl_(std::make_unique<TsjitContextImpl>()) {
}

TsjitContext::TsjitContext(DeferredInit) noexcept : impl_(nullptr) {
}

TsjitContext::~TsjitContext() noexcept = default;

void TsjitContext::init() {
    if (impl_) { tsjit_fatal("context is already initialized"); }
    impl_ = std::make_unique<TsjitContextImpl>();
}

void *TsjitContext::find_cached_function(std::string_view identifier, const jit::CallerInfo *caller) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.find_cached_function(identifier, caller);
}

nonstd::expected<jit::CompileOutcome, jit::FailedCompile>
TsjitContext::compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                               const jit::CallerInfo *caller, const jit::DebugCapture *capture,
                               jit::DebugSnapshot *captured) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.compile_function(identifier, build_fn, caller, capture, captured);
}

void *TsjitContext::build_and_compile(std::string_view identifier,
                                      const function_ref<void(FunctionBuilder &)> &build_fn,
                                      const jit::CallerInfo *caller) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.build_and_compile(identifier, build_fn, caller);
}

bool TsjitContext::delete_cached_function(std::string_view identifier) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.delete_cached_function(identifier);
}

void TsjitContext::clear() {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.clear();
}

jit::Statistics TsjitContext::statistics() const {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.statistics();
}

std::vector<std::string> TsjitContext::function_identifiers() const {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.function_identifiers();
}

std::string TsjitContext::bug_report() const {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.bug_report();
}

void TsjitContext::set_policy(jit::CompilePolicy p) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.set_policy(p);
}

jit::CompilePolicy TsjitContext::policy() const {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.policy();
}

void TsjitContext::set_transformations(CodeTransformations t) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.set_transformations(t);
}

CodeTransformations TsjitContext::transformations() const {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.transformations();
}

void TsjitContext::set_build_limits(const BuildLimits &limits) {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.set_build_limits(limits);
}

BuildLimits TsjitContext::build_limits() const {
    TsjitContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.build_limits();
}

} // namespace tsjit
} // namespace simjit
