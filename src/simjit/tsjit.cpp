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

struct ContextImpl {
    jit::JitContext jit_ctx;
    std::mutex mutex;
};

[[noreturn]] static void tsjit_fatal(const char *message) noexcept {
    std::fprintf(stderr, "simjit::tsjit: %s\n", message);
    std::abort();
}

static ContextImpl &require_impl(const std::unique_ptr<ContextImpl> &impl) noexcept {
    if (!impl) { tsjit_fatal("context is not initialized; call init() first"); }
    return *impl;
}

SimjitFunctionBase::SimjitFunctionBase(Context &ctx, std::string_view identifier,
                                       void (*builder)(FunctionBuilder &)) noexcept
    : jit_ctx_(&ctx), identifier_(identifier), builder_(builder) {
}

SimjitFunctionBase::SimjitFunctionBase(const SimjitFunctionBase &other) noexcept
    : jit_ctx_(other.jit_ctx_), identifier_(other.identifier_), builder_(other.builder_),
      state_(other.state_.load(std::memory_order_acquire)) {
}

SimjitFunctionBase &SimjitFunctionBase::operator=(const SimjitFunctionBase &other) noexcept {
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

Context::Context(EagerInit) : impl_(std::make_unique<ContextImpl>()) {
}

Context::Context(DeferredInit) noexcept : impl_(nullptr) {
}

Context::~Context() noexcept = default;

void Context::init() {
    if (impl_) { tsjit_fatal("context is already initialized"); }
    impl_ = std::make_unique<ContextImpl>();
}

void *Context::find_cached_function(std::string_view identifier, const jit::CallerInfo *caller) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.find_cached_function(identifier, caller);
}

nonstd::expected<jit::CompileOutcome, jit::FailedCompile>
Context::compile_function(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                          const jit::CallerInfo *caller, const jit::DebugCapture *capture,
                          jit::DebugSnapshot *captured) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.compile_function(identifier, build_fn, caller, capture, captured);
}

void *Context::build_and_compile(std::string_view identifier, const function_ref<void(FunctionBuilder &)> &build_fn,
                                 const jit::CallerInfo *caller) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.build_and_compile(identifier, build_fn, caller);
}

bool Context::delete_cached_function(std::string_view identifier) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.delete_cached_function(identifier);
}

void Context::clear() {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.clear();
}

jit::Statistics Context::statistics() const {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.statistics();
}

std::vector<std::string> Context::function_identifiers() const {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.function_identifiers();
}

std::string Context::bug_report() const {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.bug_report();
}

void Context::set_policy(jit::CompilePolicy policy) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.set_policy(policy);
}

jit::CompilePolicy Context::policy() const {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.policy();
}

void Context::set_transformations(CodeTransformations transformations) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.set_transformations(transformations);
}

CodeTransformations Context::transformations() const {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.transformations();
}

void Context::set_build_limits(const BuildLimits &limits) {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    impl.jit_ctx.set_build_limits(limits);
}

BuildLimits Context::build_limits() const {
    ContextImpl &impl = require_impl(impl_);
    std::lock_guard<std::mutex> lock(impl.mutex);
    return impl.jit_ctx.build_limits();
}

} // namespace tsjit
} // namespace simjit
