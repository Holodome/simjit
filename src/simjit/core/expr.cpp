// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "expr.h"

#include <limits>
#include <math.h>

#define messed_up(...) simjit_exception(ErrorModule::Generic, {}, {}, __VA_ARGS__)

namespace simjit {

const char *show_scalar_dtype(ScalarDataType dtype) noexcept {
    switch (dtype) {
    case ScalarDataType::I1: return "i1";
    case ScalarDataType::I8: return "i8";
    case ScalarDataType::I16: return "i16";
    case ScalarDataType::I32: return "i32";
    case ScalarDataType::I64: return "i64";
    case ScalarDataType::I128: return "i128";
    case ScalarDataType::F32: return "f32";
    case ScalarDataType::F64: return "f64";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_arith_binary_op(ArithBinaryOp op) noexcept {
    switch (op) {
    case ArithBinaryOp::Add: return "add";
    case ArithBinaryOp::Sub: return "sub";
    case ArithBinaryOp::Mul: return "mul";
    case ArithBinaryOp::Mul64SE: return "mulse";
    case ArithBinaryOp::Mul64ZE: return "mulze";
    case ArithBinaryOp::Min: return "min";
    case ArithBinaryOp::Max: return "max";
    case ArithBinaryOp::UMin: return "umin";
    case ArithBinaryOp::UMax: return "umax";
    case ArithBinaryOp::And: return "and";
    case ArithBinaryOp::Or: return "or";
    case ArithBinaryOp::Xor: return "xor";
    case ArithBinaryOp::AndNot: return "andnot";
    case ArithBinaryOp::ShiftRightArith: return "shra";
    case ArithBinaryOp::ShiftRightLogical: return "shrl";
    case ArithBinaryOp::ShiftLeftLogical: return "shll";
    case ArithBinaryOp::RotateLeft: return "rol";
    case ArithBinaryOp::RotateRight: return "ror";
    case ArithBinaryOp::Div: return "div";
    case ArithBinaryOp::UDiv: return "udiv";
    case ArithBinaryOp::Mod: return "mod";
    case ArithBinaryOp::UMod: return "umod";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_arith_unary_op(ArithUnaryOp op) noexcept {
    switch (op) {
    case ArithUnaryOp::Not: return "not";
    case ArithUnaryOp::Negate: return "neg";
    case ArithUnaryOp::Abs: return "abs";
    case ArithUnaryOp::Lzcnt: return "lzcnt";
    case ArithUnaryOp::Tzcnt: return "tzcnt";
    case ArithUnaryOp::Popcount: return "popcnt";
    case ArithUnaryOp::RoundNearest: return "round";
    case ArithUnaryOp::RoundDown: return "floor";
    case ArithUnaryOp::RoundUp: return "ceil";
    case ArithUnaryOp::RoundTruncate: return "trunc";
    case ArithUnaryOp::Rcp: return "rcp";
    case ArithUnaryOp::Sqrt: return "sqrt";
    case ArithUnaryOp::Rsqrt: return "rsqrt";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_vec_elem_type(VecElemType dtype) noexcept {
    switch (dtype) {
    case VecElemType::I8: return "i8";
    case VecElemType::I16: return "i16";
    case VecElemType::I32: return "i32";
    case VecElemType::I64: return "i64";
    case VecElemType::F32: return "f32";
    case VecElemType::F64: return "f64";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_vec_size(VecSize x) noexcept {
    switch (x) {
    case VecSize::X2: return "x2";
    case VecSize::X4: return "x4";
    case VecSize::X8: return "x8";
    case VecSize::X16: return "x16";
    case VecSize::X32: return "x32";
    case VecSize::X64: return "x64";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_mask_dtype(MaskDataType dtype) noexcept {
    switch (dtype) {
    case MaskDataType::M2: return "m2";
    case MaskDataType::M4: return "m4";
    case MaskDataType::M8: return "m8";
    case MaskDataType::M16: return "m16";
    case MaskDataType::M32: return "m32";
    case MaskDataType::M64: return "m64";
    }
    SIMJIT_UNREACHABLE();
}

#define ALL_SIZES(X) X(2), X(4), X(8), X(16), X(32), X(64)
#define MAKE_DEF0(_size, _dtype) (#_dtype "x" #_size)
#define MAKE_DEF(_size)                                                                                               \
    MAKE_DEF0(_size, i8), MAKE_DEF0(_size, i16), MAKE_DEF0(_size, i32), MAKE_DEF0(_size, i64), MAKE_DEF0(_size, f32), \
        MAKE_DEF0(_size, f64)

const char *show_vec_dtype(VecDataType dtype) noexcept {
    static const char *strs[] = {ALL_SIZES(MAKE_DEF)};
    return strs[(size_t)dtype.size * 6 + (size_t)dtype.elem];
}

#undef MAKE_DEF
#undef MAKE_DEF0
#undef ALL_SIZES

const char *show_dtype(DataType dtype) noexcept {
    switch (dtype.kind) {
    case DataTypeKind::Scalar: return show_scalar_dtype(dtype.scalar);
    case DataTypeKind::Vec: return show_vec_dtype(dtype.vec);
    case DataTypeKind::Mask: return show_mask_dtype(dtype.mask);
    }
    SIMJIT_UNREACHABLE();
}

const char *show_cmp_op(CmpOp op) noexcept {
    switch (op) {
    case CmpOp::Less: return "lt";
    case CmpOp::Greater: return "gt";
    case CmpOp::LessEqual: return "le";
    case CmpOp::GreaterEqual: return "ge";
    case CmpOp::Equal: return "eq";
    case CmpOp::NotEqual: return "ne";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_predicate_binary_op(PredicateBinaryOp op) noexcept {
    switch (op) {
    case PredicateBinaryOp::And: return "and";
    case PredicateBinaryOp::Or: return "or";
    case PredicateBinaryOp::AndNot: return "andnot";
    case PredicateBinaryOp::XNor: return "xnor";
    case PredicateBinaryOp::Xor: return "xor";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_int_cast_kind(IntCastKind kind) noexcept {
    switch (kind) {
    case IntCastKind::Trunc: return "trunc";
    case IntCastKind::Sext: return "sext";
    case IntCastKind::Zext: return "zext";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_load_store_kind(LoadStoreKind kind) noexcept {
    switch (kind) {
    case LoadStoreKind::Aligned: return "aligned";
    case LoadStoreKind::Unaligned: return "unaligned";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_funnel_shift_kind(FunnelShiftKind kind) noexcept {
    switch (kind) {
    case FunnelShiftKind::Left: return "left";
    case FunnelShiftKind::Right: return "right";
    }
    SIMJIT_UNREACHABLE();
}

ConstData scalar_dtype_max(ScalarDataType dt) {
    switch (dt) {
    case ScalarDataType::I128: messed_up("invalid dtype for scalar_dtype_max");
    case ScalarDataType::I1: return ConstData::i1(true);
    case ScalarDataType::I8: return ConstData::i8(INT8_MAX);
    case ScalarDataType::I16: return ConstData::i16(INT16_MAX);
    case ScalarDataType::I32: return ConstData::i32(INT32_MAX);
    case ScalarDataType::I64: return ConstData::i64(INT64_MAX);
    case ScalarDataType::F32: return ConstData::f32(HUGE_VALF);
    case ScalarDataType::F64: return ConstData::f64(HUGE_VAL);
    }
    SIMJIT_UNREACHABLE();
}

uint64_t scalar_dtype_umax(ScalarDataType dt) {
    switch (dt) {
    case ScalarDataType::I1: return 1;
    case ScalarDataType::I8: return (int64_t)(uint64_t)UINT8_MAX;
    case ScalarDataType::I16: return (int64_t)(uint64_t)UINT16_MAX;
    case ScalarDataType::I32: return (int64_t)(uint64_t)UINT32_MAX;
    case ScalarDataType::I64: return (int64_t)(uint64_t)UINT64_MAX;
    case ScalarDataType::I128:
    case ScalarDataType::F32:
    case ScalarDataType::F64: messed_up("invalid dtype %s for scalar_dtype_umax", show_scalar_dtype(dt));
    }
    SIMJIT_UNREACHABLE();
}

ConstData scalar_dtype_min(ScalarDataType dt) {
    switch (dt) {
    case ScalarDataType::I128: messed_up("invalid dtype %s for scalar_dtype_min", show_scalar_dtype(dt));
    case ScalarDataType::I1: return ConstData::i1(false);
    case ScalarDataType::I8: return ConstData::i8(INT8_MIN);
    case ScalarDataType::I16: return ConstData::i16(INT16_MIN);
    case ScalarDataType::I32: return ConstData::i32(INT32_MIN);
    case ScalarDataType::I64: return ConstData::i64(INT64_MIN);
    case ScalarDataType::F32: return ConstData::f32(-HUGE_VALF);
    case ScalarDataType::F64: return ConstData::f64(-HUGE_VAL);
    }
    SIMJIT_UNREACHABLE();
}

std::string show_fpclass(FpClass flags) {
    std::string result{};
    auto append = [&](std::string_view v) {
        if (!result.empty()) { result += '|'; };
        result += v;
    };

    if (bool(flags & FpClass::FPC_INFINITE)) append("inf");
    if (bool(flags & FpClass::FPC_NAN)) append("nan");
    if (bool(flags & FpClass::FPC_SUBNORMAL)) append("subnormal");
    if (bool(flags & FpClass::FPC_ZERO)) append("zero");

    if (result.empty()) result = "no";

    return result;
}

std::string show_arith_binary_flags(ArithBinaryOpFlags flags) {
    std::string result{};
    auto append = [&](std::string_view v) {
        if (!result.empty()) { result += '|'; };
        result += v;
    };
    if (bool(flags & ArithBinaryOpFlags::SafetyCheck)) append("safety-check");
    if (bool(flags & ArithBinaryOpFlags::ShiftWraparound)) append("shift-wraparound");
    if (bool(flags & ArithBinaryOpFlags::SafeDivision)) append("safe-division");

    if (result.empty()) result = "no";
    return result;
}

const char *show_error_module(ErrorModule module) noexcept {
    switch (module) {
    case ErrorModule::Generic: return "generic";
    case ErrorModule::HIR: return "hir";
    case ErrorModule::Vectorizer: return "vectorizer";
    case ErrorModule::MIR: return "mir";
    case ErrorModule::LLVM: return "llvm";
    case ErrorModule::CPP: return "cpp";
    case ErrorModule::AsmJit: return "asmjit";
    case ErrorModule::X86: return "x86";
    case ErrorModule::A64: return "a64";
    case ErrorModule::Serialization: return "serialization";
    case ErrorModule::JIT: return "jit";
    case ErrorModule::Nullable: return "nullable";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_error_kind(ErrorKind kind) noexcept {
    switch (kind) {
    case ErrorKind::InvalidInput: return "invalid-input";
    case ErrorKind::Unsupported: return "unsupported";
    case ErrorKind::VectorizationFailed: return "vectorization-failed";
    case ErrorKind::InternalInvariant: return "internal-invariant";
    case ErrorKind::SerializationFailure: return "serialization-failure";
    case ErrorKind::JitFailure: return "jit-failure";
    }
    SIMJIT_UNREACHABLE();
}

const char *show_error_subkind(ErrorSubKind subkind) noexcept {
    switch (subkind) {
    case ErrorSubKind::None: return "none";
    case ErrorSubKind::TypeError: return "type-error";
    case ErrorSubKind::LimitExceeded: return "limit-exceeded";
    case ErrorSubKind::InvalidConfiguration: return "invalid-configuration";
    case ErrorSubKind::InvalidArgumentAccess: return "invalid-argument-access";
    case ErrorSubKind::MissingRequiredOutput: return "missing-required-output";
    case ErrorSubKind::ArgumentMismatch: return "argument-mismatch";
    case ErrorSubKind::CacheLimitExceeded: return "cache-limit-exceeded";
    case ErrorSubKind::UnsupportedFeature: return "unsupported-feature";
    case ErrorSubKind::UnsupportedBackendFeature: return "unsupported-backend-feature";
    case ErrorSubKind::UnsupportedHostFeature: return "unsupported-host-feature";
    case ErrorSubKind::SerializationParseError: return "serialization-parse-error";
    case ErrorSubKind::SerializationFormatError: return "serialization-format-error";
    case ErrorSubKind::ExternalFailure: return "external-failure";
    case ErrorSubKind::UnsupportedSpecialOps: return "unsupported-special-ops";
    case ErrorSubKind::TooManyRoots: return "too-many-roots";
    case ErrorSubKind::UnresolvedCarrierDType: return "unresolved-carrier-dtype";
    case ErrorSubKind::ConflictingGraphCoefficient: return "conflicting-graph-coefficient";
    case ErrorSubKind::GraphCoefficientLimitExceeded: return "graph-coefficient-limit-exceeded";
    case ErrorSubKind::CoefficientRangeNeedsNormalization: return "coefficient-range-needs-normalization";
    case ErrorSubKind::UpcastSubjectUnreachable: return "upcast-subject-unreachable";
    case ErrorSubKind::UpcastDidNotConverge: return "upcast-did-not-converge";
    case ErrorSubKind::ComponentRangeSubjectUnreachable: return "component-range-subject-unreachable";
    case ErrorSubKind::ComponentRangeDidNotConverge: return "component-range-did-not-converge";
    case ErrorSubKind::MaskCombineTooWide: return "mask-combine-too-wide";
    case ErrorSubKind::DowncastCombineItemWidthMismatch: return "downcast-combine-item-width-mismatch";
    case ErrorSubKind::FloatDowncastCombineItemWidthMismatch: return "float-downcast-combine-item-width-mismatch";
    case ErrorSubKind::SyntheticIntCastItemWidthMismatch: return "synthetic-int-cast-item-width-mismatch";
    case ErrorSubKind::UpcastHalfItemWidthMismatch: return "upcast-half-item-width-mismatch";
    case ErrorSubKind::RootWidthsNotPowerOfTwo: return "root-widths-not-power-of-two";
    case ErrorSubKind::RootWidthsNotDivisible: return "root-widths-not-divisible";
    case ErrorSubKind::RootWidthsMismatch: return "root-widths-mismatch";
    case ErrorSubKind::MaskDTypeTooWide: return "mask-dtype-too-wide";
    case ErrorSubKind::WidthMismatch: return "width-mismatch";
    case ErrorSubKind::EmptyFunction: return "empty-function";
    }
    SIMJIT_UNREACHABLE();
}

} // namespace simjit
