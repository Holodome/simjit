// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#pragma once

#include "simjit/compiler.h"
#include "simjit/core/expr.h"

namespace simjit {
namespace hir {

struct Step;

struct ArithBinaryData {
    ArithBinaryOp op{};
    Step *left{};
    Step *right{};
    ArithBinaryOpFlags flags{};
};

// Internal result word of an i128 division/remainder. `partner` is the other
// result word and deliberately isn't a dependency: both words are produced by
// one compiler-runtime call during scalar lowering.
struct I128DivData {
    ArithBinaryOp op{};
    Step *left_low{};
    Step *left_high{};
    Step *right_low{};
    Step *right_high{};
    Step *partner{};
    bool high_word = false;
    bool safe = false;
};

enum class CheckedOpKind : uint8_t {
    Add,
    Sub,
    Mul,
    Div,
    UDiv,
    Mod,
    UMod,
    I128Div,
    I128AddLow,
    I128AddHigh,
    I128SubLow,
    I128SubHigh,
    I128MulLow,
    I128MulHigh,
    I128SllLow,
    I128SllHigh,
    I128SrlLow,
    I128SrlHigh,
    I128SraLow,
    I128SraHigh,
    I128RotlLow,
    I128RotlHigh,
    I128RotrLow,
    I128RotrHigh,
    I128NegateLow,
    I128NegateHigh,
    I128AbsLow,
    I128AbsHigh,
    I128Trunc,
    ShiftRightArith,
    ShiftRightLogical,
    ShiftLeftLogical,
    RotateLeft,
    RotateRight,
    Trunc,
    Abs,
    Negate,
};

const char *show_checked_op_kind(CheckedOpKind kind) noexcept;

struct CheckedOpData {
    CheckedOpKind kind{};
    Step *op{};
    Step *mask{};
    // The other result word of an i128 checked operation.  This deliberately
    // isn't a dependency: lowering emits and caches both words together.
    Step *partner{};
    // Explicit source words for a checked i128 operation.  They are regular
    // dependencies, so the check never has to recover them from `op`.
    Step *left_low{};
    Step *left_high{};
    Step *right_low{};
    Step *right_high{};
};

struct ArithUnaryData {
    ArithUnaryOp op{};
    Step *arg{};
};

struct IntCastData {
    IntCastKind kind{};
    Step *arg{};
};

struct FloatCastData {
    Step *arg{};
    bool is_unsigned = false;
};

struct StoreData {
    Step *what{};
    ArgumentIdx addr{};
    LoadStoreKind kind{};
    Step *cond = nullptr;
};

struct StoreLIData {
    Step *what{};
    ArgumentIdx dst{};
    bool all_rows{};
};

struct CmpData {
    CmpOp op{};
    Step *left{};
    Step *right{};
    bool is_unsigned = false;
};

struct PredicateBinaryData {
    Step *left{};
    Step *right{};
    PredicateBinaryOp op{};
};

struct AccArithBinaryData {
    ArithBinaryOp op{};
    Step *arg{};
    AccIdx acc{};
    Step *cond{};
};

// Before i128 rewriting, low holds the public i128 input and high is null. The
// rewrite replaces it with the two i64 words that MIR consumes.
struct AccI128Data {
    ArithBinaryOp op{};
    Step *low{};
    Step *high{};
    AccIdx acc{};
    Step *cond{};
};

struct AccPredicateBinData {
    PredicateBinaryOp op{};
    Step *arg{};
    AccIdx acc{};
};

struct SelectData {
    Step *cond{};
    Step *truthy{};
    Step *falsy{};
};

struct NumeralData {
    NumeralKind kind = NumeralKind::Index;
};

struct ScatterData {
    Step *arg{};
    Step *idx{};
    ArgumentIdx dst{};
    Step *cond{};
};

struct StoreInterleaveData {
    Step *even{};
    Step *odd{};
    ArgumentIdx dst{};
    LoadStoreKind kind{};
    Step *cond{};
};

struct PackData {
    Step *arg{};
    Step *cond{};
    ArgumentIdx dst{};
    AccIdx dst_size_acc{};
};

struct Pack128Data {
    Step *low{};
    Step *high{};
    Step *cond{};
    ArgumentIdx dst{};
    AccIdx dst_size_acc{};
};

struct GatherData {
    Step *idx{};
    ArgumentIdx data{};
};

struct PermuteData {
    Step *arg{};
    uint64_t permute{};
    bool is_bit{};
};

struct LoadData {
    ArgumentIdx idx{};
    LoadStoreKind kind{};
    size_t byte_offset{};
};

struct LoadDeinterleaveData {
    ArgumentIdx idx{};
    LoadStoreKind kind{};
    uint8_t lane_count = 2;
    uint8_t lane = 0;
};

struct FunnelShiftData {
    Step *left{};
    Step *right{};
    Step *amount{};
    FunnelShiftKind kind{};
};

struct FpclassData {
    FpClass flags{};
    Step *arg{};
};

enum class StepKind : uint8_t {
    Const,
    ArithBinary,
    I128Div,
    CheckedOp,
    ArithUnary,
    Compare,
    IntCast,
    FloatCast,
    BitCast,
    PredicateBinary,
    PredicateNot,
    Select,
    FunnelShift,
    Numeral,
    Permute,
    Fpclass,

    // Loads
    Load,
    Gather,
    LoadSplat,
    LoadDeinterleave,

    // Stores
    Store,
    Pack,
    Pack128,
    Scatter,
    StoreInterleave,
    StoreLI,

    // Accumulator
    AccArithBinary,
    AccPredicateBinary,
    AccI128,
    Countif
};

struct Step {
    ScalarDataType dtype;
    StepKind kind;
    // Incremented id, going from 0. Makes it easy to make associative arrays without unordered_map.
    // HIR steps are never copied and are guaranteed to be unique by CSE
    // (e.g. there will be only one Load for a given argument).
    uint32_t id;

    template <StepKind Kind> struct Data;
    template <StepKind Kind> typename Data<Kind>::T &step_data() noexcept;
    template <StepKind Kind> const typename Data<Kind>::T &step_data() const noexcept;
    constexpr bool is(StepKind k) const noexcept { return kind == k; }

private:
    struct ConstructorTag {};
    explicit Step(struct ConstructorTag) noexcept {}

    friend class StepMaker;

    union {
        Step *arg;
        CmpData cmp;
        StoreData store;
        SelectData select;
        ArithBinaryData ab;
        I128DivData i128_div;
        CheckedOpData checked_op;
        LoadData load;
        LoadDeinterleaveData load_deinterleave;
        ArithUnaryData au;
        ConstData con;
        GatherData gather;
        PredicateBinaryData pb;
        AccArithBinaryData acc_ab;
        AccI128Data acc_i128;
        NumeralData numeral;
        AccPredicateBinData acc_pb;
        ScatterData scatter;
        PackData pack;
        Pack128Data pack128;
        IntCastData int_cast;
        FloatCastData float_cast;
        PermuteData permute;
        FpclassData fpclass;
        FunnelShiftData funnel;
        StoreInterleaveData store_interleave;
        StoreLIData store_li;
    };
};

#define HIR_STEP_DATA_LIST(X)                                 \
    X(con, Const, con)                                        \
    X(arith_bin, ArithBinary, ab)                             \
    X(i128_div, I128Div, i128_div)                            \
    X(checked_op, CheckedOp, checked_op)                      \
    X(arith_un, ArithUnary, au)                               \
    X(cmp, Compare, cmp)                                      \
    X(int_cast, IntCast, int_cast)                            \
    X(float_cast, FloatCast, float_cast)                      \
    X(load, Load, load)                                       \
    X(load_deinterleave, LoadDeinterleave, load_deinterleave) \
    X(load_splat, LoadSplat, load)                            \
    X(gather, Gather, gather)                                 \
    X(store, Store, store)                                    \
    X(acc_arith_bin, AccArithBinary, acc_ab)                  \
    X(acc_predicate_bin, AccPredicateBinary, acc_pb)          \
    X(predicate_bin, PredicateBinary, pb)                     \
    X(predicate_not, PredicateNot, arg)                       \
    X(select, Select, select)                                 \
    X(funnel_shift, FunnelShift, funnel)                      \
    X(numeral, Numeral, numeral)                              \
    X(scatter, Scatter, scatter)                              \
    X(pack, Pack, pack)                                       \
    X(pack128, Pack128, pack128)                              \
    X(i128_agg, AccI128, acc_i128)                            \
    X(permute, Permute, permute)                              \
    X(bitcast, BitCast, arg)                                  \
    X(fpclass, Fpclass, fpclass)                              \
    X(countif, Countif, acc_ab)                               \
    X(store_interleave, StoreInterleave, store_interleave)    \
    X(store_li, StoreLI, store_li)

#define ASSOC_STEP_DATA(_0, _kind, _field)           \
    template <> struct Step::Data<StepKind::_kind> { \
        using T = decltype(Step::_field);            \
    };

HIR_STEP_DATA_LIST(ASSOC_STEP_DATA)

#undef ASSOC_STEP_DATA

#define STEP_DATA(_0, _kind, _field)                                                                             \
    template <> inline const Step::Data<StepKind::_kind>::T &Step::step_data<StepKind::_kind>() const noexcept { \
        SIMJIT_ASSERT(this->is(StepKind::_kind));                                                                \
        return this->_field;                                                                                     \
    }                                                                                                            \
    template <> inline Step::Data<StepKind::_kind>::T &Step::step_data<StepKind::_kind>() noexcept {             \
        SIMJIT_ASSERT(this->is(StepKind::_kind));                                                                \
        return this->_field;                                                                                     \
    }

HIR_STEP_DATA_LIST(STEP_DATA)

#undef STEP_DATA

class StepMaker {
public:
    StepMaker() = delete;
    explicit StepMaker(MemoryArena *arena) noexcept : arena_(arena) {}

    uint32_t max_id() const noexcept { return counter_; }

#define STEP_DATA(_name, _kind, _field)                                      \
    Step *_name(Step::Data<StepKind::_kind>::T data, ScalarDataType dtype) { \
        Step *step = make_step(StepKind::_kind, dtype);                      \
        step->_field = data;                                                 \
        return step;                                                         \
    }
    HIR_STEP_DATA_LIST(STEP_DATA)

#undef STEP_DATA

    Step *copy(const Step *other) {
        Step *created = arena_->create<Step>(*other);
        created->id = counter_++;
        return created;
    }

private:
    Step *make_step(StepKind kind, ScalarDataType dtype) {
        Step step{Step::ConstructorTag{}};
        step.id = counter_++;
        step.kind = kind;
        step.dtype = dtype;
        return arena_->create<Step>(step);
    }

    MemoryArena *arena_ = nullptr;
    uint32_t counter_ = 0;
};

struct Accumulator {
    ScalarDataType dtype;
    AccIdx idx;
    ArgumentIdx dst_arg;
    Step *agg_expr;
};

enum class SpecialOp : uint32_t {
    None = 0x0,
    I64Mul = 0x1,
    Gather = 0x2,
    Scatter = 0x4,
    CondScatter = 0x8,
    SmallPack = 0x10,
    ArbitraryBitPermute = 0x20,
    SmallGather = 0x200,
    SmallPopcount = 0x400,
    LargePopcount = 0x800,
    I8ConstantShift = 0x1000,
    SmallDeinterleave = 0x4000,
    FunnelShift = 0x8000,
    BitReverse = 0x10000,
};
SIMJIT_DEFINE_ENUM_FLAGS(SpecialOp)

// Early vectorization outcome recorded during HIR construction. Lowering has equivalent validation,
// but this lets the JIT choose scalar code without beginning vectorization.
enum class VectorizationHint : uint8_t {
    None,
    ScalarOnly,
    UnsupportedSpecialOps,
};

enum class ArgumentUsage : uint16_t {
    None = 0x0,
    SequentialRead = 0x1,
    SequentialWrite = 0x2,
    RandomRead = 0x4,
    RandomWrite = 0x8,
    AppendWrite = 0x10,
    AggregateWrite = 0x20,
    AccessMask = 0x3f,
    BoundedIndex = 0x40,
    ArrayRead = 0x80,
    SplatRead = 0x100,
    SafetyCheck = 0x200,
};
SIMJIT_DEFINE_ENUM_FLAGS(ArgumentUsage)

struct Function {
    CompilationContext *ctx = nullptr;
    size_t step_id_count = 0;
    ArenaArray<ArgumentDecl> args{};
    ArenaArray<ArgumentUsage> argument_usage{};
    ArenaArray<Accumulator> accs{};
    ArenaArray<Step *> step_roots;
    // Stores of loop-invariant values; lowered to epilogue Store1 without vectorization.
    ArenaArray<Step *> li_roots;
    std::optional<ArgumentIdx> safety_check_arg{};
    SpecialOp special_ops = SpecialOp::None;
    VectorizationHint vectorization_hint = VectorizationHint::None;

    bool is_scalar_only() const noexcept { return vectorization_hint != VectorizationHint::None; }
    SpecialOp unsupported_vector_special_ops() const noexcept;
};

SpecialOp supported_vector_special_ops_for_arch(Arch arch) noexcept;
void analyze_argument_usage(Function *func);
const char *show_step_kind(StepKind kind) noexcept;
const char *show_numeral_kind(NumeralKind kind) noexcept;
std::string show_special_ops(SpecialOp ops);

template <typename Fn> void step_recurse(Step *step, Fn process) {
    switch (step->kind) {
    case StepKind::Const:
    case StepKind::Load:
    case StepKind::LoadDeinterleave:
    case StepKind::LoadSplat:
    case StepKind::Numeral:
        break;

        SIMJIT_MATCH (StepKind::Gather) {
            process(data.idx);
            break;
        }
        SIMJIT_MATCH (StepKind::ArithBinary) {
            process(data.left);
            process(data.right);
            break;
        }
        SIMJIT_MATCH (StepKind::I128Div) {
            process(data.left_low);
            process(data.left_high);
            process(data.right_low);
            process(data.right_high);
            break;
        }
        SIMJIT_MATCH (StepKind::CheckedOp) {
            process(data.op);
            if (data.mask) { process(data.mask); }
            if (data.left_low) {
                process(data.left_low);
                process(data.left_high);
            }
            if (data.right_low) {
                process(data.right_low);
                process(data.right_high);
            }
            break;
        }
        SIMJIT_MATCH (StepKind::ArithUnary) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::Store) {
            process(data.what);
            if (data.cond) { process(data.cond); }
            break;
        }
        SIMJIT_MATCH (StepKind::Compare) {
            process(data.left);
            process(data.right);
            break;
        }
        SIMJIT_MATCH (StepKind::IntCast) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::FloatCast) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::PredicateNot) {
            process(data);
            break;
        }
        SIMJIT_MATCH (StepKind::PredicateBinary) {
            process(data.left);
            process(data.right);
            break;
        }
        SIMJIT_MATCH (StepKind::AccPredicateBinary) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::AccArithBinary) {
            process(data.arg);
            if (data.cond) process(data.cond);
            break;
        }
        SIMJIT_MATCH (StepKind::AccI128) {
            process(data.low);
            if (data.high) process(data.high);
            if (data.cond) process(data.cond);
            break;
        }
        SIMJIT_MATCH (StepKind::Countif) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::Select) {
            process(data.cond);
            process(data.truthy);
            process(data.falsy);
            break;
        }
        SIMJIT_MATCH (StepKind::FunnelShift) {
            process(data.left);
            process(data.right);
            process(data.amount);
            break;
        }
        SIMJIT_MATCH (StepKind::Scatter) {
            process(data.idx);
            process(data.arg);
            if (data.cond) process(data.cond);
            break;
        }
        SIMJIT_MATCH (StepKind::Pack) {
            process(data.arg);
            process(data.cond);
            break;
        }
        SIMJIT_MATCH (StepKind::Pack128) {
            process(data.low);
            process(data.high);
            process(data.cond);
            break;
        }
        SIMJIT_MATCH (StepKind::Permute) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::BitCast) {
            process(data);
            break;
        }
        SIMJIT_MATCH (StepKind::Fpclass) {
            process(data.arg);
            break;
        }
        SIMJIT_MATCH (StepKind::StoreInterleave) {
            process(data.even);
            process(data.odd);
            if (data.cond) process(data.cond);
            break;
        }
        SIMJIT_MATCH (StepKind::StoreLI) {
            process(data.what);
            break;
        }
    }
}

constexpr bool is_root_step(StepKind kind) {
    switch (kind) {
    case StepKind::Store:
    case StepKind::Pack:
    case StepKind::Pack128:
    case StepKind::Scatter:
    case StepKind::AccArithBinary:
    case StepKind::AccPredicateBinary:
    case StepKind::AccI128:
    case StepKind::Countif:
    case StepKind::StoreInterleave: return true;
    default: break;
    }
    return false;
}

template <typename Fn> void traverse_steps_postorder_impl(Step *step, Fn &fn);
template <typename Fn> void traverse_steps_postorder_unique_impl(Step *step, Fn &fn, std::vector<uint8_t> &state);

template <typename Fn> struct PostorderRecurse {
    Fn &fn;

    void operator()(Step *s) { traverse_steps_postorder_impl(s, fn); }
};

template <typename Fn> struct UniquePostorderRecurse {
    Fn &fn;
    std::vector<uint8_t> &state;

    void operator()(Step *s) { traverse_steps_postorder_unique_impl(s, fn, state); }
};

template <typename Fn> void traverse_steps_postorder_impl(Step *step, Fn &fn) {
    step_recurse(step, PostorderRecurse<Fn>{fn});
    fn(step);
}

template <typename Fn> void traverse_steps_postorder(Step *step, Fn &&fn) {
    traverse_steps_postorder_impl(step, fn);
}

template <typename Fn> void traverse_steps_postorder_unique_impl(Step *step, Fn &fn, std::vector<uint8_t> &state) {
    enum : uint8_t {
        White = 0,
        Gray = 1,
        Black = 2,
    };
    SIMJIT_ASSERT(step->id < state.size());
    if (state[step->id] == Black) return;
    if (state[step->id] == Gray) {
        simjit_exception(ErrorModule::HIR, {}, {}, "cycle detected during traversal at step id %u", step->id);
    }
    state[step->id] = Gray;
    step_recurse(step, UniquePostorderRecurse<Fn>{fn, state});
    state[step->id] = Black;
    fn(step);
}

template <typename Fn> void traverse_steps_postorder_unique(Step *step, std::vector<uint8_t> &state, Fn &&fn) {
    traverse_steps_postorder_unique_impl(step, fn, state);
}

} // namespace hir
} // namespace simjit
