// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#pragma once

#include "simjit/detail/arena.h"
#include "simjit/simjit.h"

namespace simjit {

inline FunctionBuilder *builder_of(hir::Step *step) {
    return static_cast<FunctionBuilder *>(MemoryArena::context_of(step));
}

inline Value operator+(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Add);
}
inline Value operator-(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Sub);
}
inline Value operator*(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Mul);
}
inline Value operator/(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Div);
}
inline Value operator%(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Mod);
}
inline Value operator-(Value x) {
    return builder_of(x.step_)->arith_unary(x, ArithUnaryOp::Negate);
}

inline Predicate operator!(Predicate x) {
    return builder_of(x.step_)->predicate_not(x);
}

inline Predicate operator&&(Predicate x, Predicate y) {
    return builder_of(x.step_)->predicate_binary(x, y, PredicateBinaryOp::And);
}

inline Predicate operator||(Predicate x, Predicate y) {
    return builder_of(x.step_)->predicate_binary(x, y, PredicateBinaryOp::Or);
}

inline Predicate operator==(Value x, Value y) {
    return builder_of(x.step_)->cmp(x, y, CmpOp::Equal);
}
inline Predicate operator!=(Value x, Value y) {
    return builder_of(x.step_)->cmp(x, y, CmpOp::NotEqual);
}
inline Predicate operator<(Value x, Value y) {
    return builder_of(x.step_)->cmp(x, y, CmpOp::Less);
}
inline Predicate operator>(Value x, Value y) {
    return builder_of(x.step_)->cmp(x, y, CmpOp::Greater);
}
inline Predicate operator<=(Value x, Value y) {
    return builder_of(x.step_)->cmp(x, y, CmpOp::LessEqual);
}
inline Predicate operator>=(Value x, Value y) {
    return builder_of(x.step_)->cmp(x, y, CmpOp::GreaterEqual);
}

} // namespace simjit
