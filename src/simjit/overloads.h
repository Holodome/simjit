// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#pragma once

#include "simjit/core/expr.h"
#include "simjit/detail/arena.h"
#include "simjit/simjit.h"

#include <type_traits>

namespace simjit {

struct Constant {
    ConstData data;

    Constant(int x) noexcept : data(ConstData::i32(x)) {}
    Constant(long x) noexcept : data(ConstData::i64(x)) {}
    Constant(long long x) noexcept : data(ConstData::i64(x)) {}
    Constant(double x) noexcept : data(ConstData::f64(x)) {}
    Constant(bool x) noexcept : data(ConstData::i1(x)) {}
};

namespace detail {
consteval bool arith_constant(int) noexcept {
    return true;
}
consteval bool arith_constant(long) noexcept {
    return true;
}
consteval bool arith_constant(long long) noexcept {
    return true;
}
consteval bool arith_constant(double) noexcept {
    return true;
}
template <typename T> consteval bool arith_constant(T) noexcept {
    return false;
}

consteval bool bit_constant(int) noexcept {
    return true;
}
consteval bool bit_constant(long) noexcept {
    return true;
}
consteval bool bit_constant(long long) noexcept {
    return true;
}
template <typename T> consteval bool bit_constant(T) noexcept {
    return false;
}

consteval bool predicate_constant(bool) noexcept {
    return true;
}
template <typename T> consteval bool predicate_constant(T) noexcept {
    return false;
}
} // namespace detail

Value constant_value(FunctionBuilder *builder, const Constant &c, ScalarDataType dtype);

inline FunctionBuilder *builder_of(const hir::Step *step) {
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

inline Value operator&(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::And);
}
inline Value operator|(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Or);
}
inline Value operator^(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::Xor);
}
inline Value operator~(Value x) {
    return builder_of(x.step_)->arith_unary(x, ArithUnaryOp::Not);
}
inline Value operator<<(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::ShiftLeftLogical,
                                             ArithBinaryOpFlags::ShiftWraparound);
}
inline Value operator>>(Value x, Value y) {
    return builder_of(x.step_)->arith_binary(x, y, ArithBinaryOp::ShiftRightArith, ArithBinaryOpFlags::ShiftWraparound);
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

#define SIMJIT_ARITH_CONST_OP(op, arith_op)                                                          \
    template <typename T>                                                                            \
        requires std::is_arithmetic_v<T>                                                             \
    inline Value operator op(Value x, T c) {                                                         \
        static_assert(detail::arith_constant(T{}), "constant operand must be an integer or double"); \
        FunctionBuilder *builder = builder_of(x.step_);                                              \
        return builder->arith_binary(x, constant_value(builder, Constant(c), x.dtype()), arith_op);  \
    }                                                                                                \
    template <typename T>                                                                            \
        requires std::is_arithmetic_v<T>                                                             \
    inline Value operator op(T c, Value x) {                                                         \
        static_assert(detail::arith_constant(T{}), "constant operand must be an integer or double"); \
        FunctionBuilder *builder = builder_of(x.step_);                                              \
        return builder->arith_binary(constant_value(builder, Constant(c), x.dtype()), x, arith_op);  \
    }

#define SIMJIT_CMP_CONST_OP(op, cmp_op)                                                              \
    template <typename T>                                                                            \
        requires std::is_arithmetic_v<T>                                                             \
    inline Predicate operator op(Value x, T c) {                                                     \
        static_assert(detail::arith_constant(T{}), "constant operand must be an integer or double"); \
        FunctionBuilder *builder = builder_of(x.step_);                                              \
        return builder->cmp(x, constant_value(builder, Constant(c), x.dtype()), cmp_op);             \
    }                                                                                                \
    template <typename T>                                                                            \
        requires std::is_arithmetic_v<T>                                                             \
    inline Predicate operator op(T c, Value x) {                                                     \
        static_assert(detail::arith_constant(T{}), "constant operand must be an integer or double"); \
        FunctionBuilder *builder = builder_of(x.step_);                                              \
        return builder->cmp(constant_value(builder, Constant(c), x.dtype()), x, cmp_op);             \
    }

#define SIMJIT_PRED_CONST_OP(op, pred_op)                                                                              \
    template <typename T>                                                                                              \
        requires std::is_same_v<T, bool>                                                                               \
    inline Predicate operator op(Predicate x, T c) {                                                                   \
        static_assert(detail::predicate_constant(T{}), "predicate constant must be bool");                             \
        FunctionBuilder *builder = builder_of(x.step_);                                                                \
        return builder->predicate_binary(x, Predicate{constant_value(builder, Constant(c), ScalarDataType::I1).step_}, \
                                         pred_op);                                                                     \
    }                                                                                                                  \
    template <typename T>                                                                                              \
        requires std::is_same_v<T, bool>                                                                               \
    inline Predicate operator op(T c, Predicate x) {                                                                   \
        static_assert(detail::predicate_constant(T{}), "predicate constant must be bool");                             \
        FunctionBuilder *builder = builder_of(x.step_);                                                                \
        return builder->predicate_binary(Predicate{constant_value(builder, Constant(c), ScalarDataType::I1).step_}, x, \
                                         pred_op);                                                                     \
    }

#define SIMJIT_BIT_CONST_OP(op, bit_op, flags)                                                           \
    template <typename T>                                                                                \
        requires std::is_arithmetic_v<T>                                                                 \
    inline Value operator op(Value x, T c) {                                                             \
        static_assert(detail::bit_constant(T{}), "bitwise constant must be an integer");                 \
        FunctionBuilder *builder = builder_of(x.step_);                                                  \
        return builder->arith_binary(x, constant_value(builder, Constant(c), x.dtype()), bit_op, flags); \
    }                                                                                                    \
    template <typename T>                                                                                \
        requires std::is_arithmetic_v<T>                                                                 \
    inline Value operator op(T c, Value x) {                                                             \
        static_assert(detail::bit_constant(T{}), "bitwise constant must be an integer");                 \
        FunctionBuilder *builder = builder_of(x.step_);                                                  \
        return builder->arith_binary(constant_value(builder, Constant(c), x.dtype()), x, bit_op, flags); \
    }

SIMJIT_ARITH_CONST_OP(+, ArithBinaryOp::Add)
SIMJIT_ARITH_CONST_OP(-, ArithBinaryOp::Sub)
SIMJIT_ARITH_CONST_OP(*, ArithBinaryOp::Mul)
SIMJIT_ARITH_CONST_OP(/, ArithBinaryOp::Div)
SIMJIT_ARITH_CONST_OP(%, ArithBinaryOp::Mod)

SIMJIT_CMP_CONST_OP(==, CmpOp::Equal)
SIMJIT_CMP_CONST_OP(!=, CmpOp::NotEqual)
SIMJIT_CMP_CONST_OP(<, CmpOp::Less)
SIMJIT_CMP_CONST_OP(>, CmpOp::Greater)
SIMJIT_CMP_CONST_OP(<=, CmpOp::LessEqual)
SIMJIT_CMP_CONST_OP(>=, CmpOp::GreaterEqual)

SIMJIT_PRED_CONST_OP(&&, PredicateBinaryOp::And)
SIMJIT_PRED_CONST_OP(||, PredicateBinaryOp::Or)

SIMJIT_BIT_CONST_OP(&, ArithBinaryOp::And, ArithBinaryOpFlags::No)
SIMJIT_BIT_CONST_OP(|, ArithBinaryOp::Or, ArithBinaryOpFlags::No)
SIMJIT_BIT_CONST_OP(^, ArithBinaryOp::Xor, ArithBinaryOpFlags::No)
SIMJIT_BIT_CONST_OP(<<, ArithBinaryOp::ShiftLeftLogical, ArithBinaryOpFlags::ShiftWraparound)
SIMJIT_BIT_CONST_OP(>>, ArithBinaryOp::ShiftRightArith, ArithBinaryOpFlags::ShiftWraparound)

#undef SIMJIT_ARITH_CONST_OP
#undef SIMJIT_CMP_CONST_OP
#undef SIMJIT_PRED_CONST_OP
#undef SIMJIT_BIT_CONST_OP

} // namespace simjit
