// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/compiler.h"
#include "simjit/core/hir.h"
#include "simjit/core/mir.h"
#include "simjit/core/vectorizer.h"
#if SIMJIT_LLVM_BACKEND
#include "simjit/core/llvm/emitter.h"
#include "simjit/jit.h"
#endif
#if SIMJIT_ASMJIT_BACKEND
#include "simjit/asmjit.h"
#include "simjit/jit.h"
#endif
#include "simjit/simjit.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace simjit;
using namespace simjit::types;

using IntegrationTest = std::function<void()>;

static hir::Step *single_stored_step(hir::Function *fn) {
    SIMJIT_ASSERT(fn->step_roots.size() == 1);
    hir::Step *root = fn->step_roots[0];
    SIMJIT_ASSERT(root->is(hir::StepKind::Store));
    return root->step_data<hir::StepKind::Store>().what;
}

template <typename Fn>
static void expect_simjit_error(Fn fn, ErrorModule module, ErrorKind kind, ErrorSubKind subkind) {
    try {
        fn();
    } catch (const SimjitException &e) {
        ErrorInfo info = e.info();
        SIMJIT_ASSERT(info.module == module);
        SIMJIT_ASSERT(info.kind == kind);
        SIMJIT_ASSERT(info.subkind == subkind);
        return;
    }
    SIMJIT_ASSERT(!"expected SimjitException");
}

static void add_argument_usage_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "argument_usage", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Argument index_input = builder.arg(I32);
        Argument table = builder.arg(I32);
        Argument output = builder.arg(I32);
        Value index = builder.add(builder.load(index_input), builder.i32(1));
        builder.store(builder.gather(index, table), output);

        const auto &usages = builder.build()->argument_usage;
        SIMJIT_ASSERT(bool(usages[index_input.idx_] & hir::ArgumentUsage::BoundedIndex));
        SIMJIT_ASSERT(bool(usages[table.idx_] & hir::ArgumentUsage::RandomRead));
        SIMJIT_ASSERT(bool(usages[output.idx_] & hir::ArgumentUsage::SequentialWrite));
    });

#if SIMJIT_ENABLE_SERIALIZATION
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder builder{ctx};
        bool rejected = false;
        try {
            deserialize("(func (args (arg 0 i32 src-arr)) (steps) (roots))", builder);
        } catch (const SimjitException &) { rejected = true; }
        SIMJIT_ASSERT(rejected);
    });
#endif
}

static void add_pack_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
        FunctionBuilder b{ctx};
        Argument x = b.arg(I32);
        Value idx = b.input_arg(I32);
        Argument dst = b.arg(I32);
        Argument dst_size = b.arg(I64);
        Value tmp = b.gather(idx, x);
        Predicate cond = b.is_positive(tmp);
        b.pack(idx, cond, dst, dst_size);

        auto function = b.build();
        SIMJIT_ASSERT(function->accs.size() == 1);
        SIMJIT_ASSERT(function->accs[0].agg_expr == function->step_roots[0]);
        SIMJIT_ASSERT(function->accs[0].dst_arg == dst_size.idx_);
    });
}

static void add_checked_op_shape_tests(std::vector<IntegrationTest> &tests) {
    for (int32_t multiplier : {3, 4}) {
        tests.emplace_back([multiplier] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            builder.arg_safety_check();
            Value x = builder.input_arg(I32);
            Value checked = builder.checked_op(builder.mul(x, builder.i32(multiplier)));
            builder.store(checked, builder.arg(I32));

            hir::Step *step = single_stored_step(builder.build());
            SIMJIT_ASSERT(step->is(hir::StepKind::CheckedOp));
            const auto &checked_data = step->step_data<hir::StepKind::CheckedOp>();
            SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::Mul);
            hir::Step *operation = checked_data.op;
            SIMJIT_ASSERT(operation->is(hir::StepKind::ArithBinary));
            SIMJIT_ASSERT(operation->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::Mul);
        });
    }

    for (ArithBinaryOp op : {ArithBinaryOp::Add, ArithBinaryOp::Sub, ArithBinaryOp::Mul,
                             ArithBinaryOp::ShiftLeftLogical, ArithBinaryOp::Div}) {
        tests.emplace_back([op] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            builder.arg_safety_check();
            Value left = builder.input_arg(I32);
            Value right = builder.input_arg(I32);
            Value checked = builder.arith_binary(left, right, op, ArithBinaryOpFlags::SafetyCheck);
            builder.store(checked, builder.arg(I32));

            hir::Step *step = single_stored_step(builder.build());
            SIMJIT_ASSERT(step->is(hir::StepKind::CheckedOp));
            const auto &checked_data = step->step_data<hir::StepKind::CheckedOp>();
            switch (op) {
            case ArithBinaryOp::Add: SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::Add); break;
            case ArithBinaryOp::Sub: SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::Sub); break;
            case ArithBinaryOp::Mul: SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::Mul); break;
            case ArithBinaryOp::ShiftLeftLogical:
                SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::ShiftLeftLogical);
                break;
            case ArithBinaryOp::Div: SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::Div); break;
            default: SIMJIT_UNREACHABLE();
            }
            hir::Step *operation = checked_data.op;
            SIMJIT_ASSERT(operation->is(hir::StepKind::ArithBinary));
            const auto &arith = operation->step_data<hir::StepKind::ArithBinary>();
            SIMJIT_ASSERT(arith.op == op);
            SIMJIT_ASSERT(!bool(arith.flags & ArithBinaryOpFlags::SafetyCheck));
        });
    }

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        builder.arg_safety_check();
        Value checked = builder.trunc_checked(builder.input_arg(I64), I8);
        builder.store(checked, builder.arg(I8));

        hir::Step *step = single_stored_step(builder.build());
        SIMJIT_ASSERT(step->is(hir::StepKind::CheckedOp));
        const auto &checked_data = step->step_data<hir::StepKind::CheckedOp>();
        SIMJIT_ASSERT(checked_data.kind == hir::CheckedOpKind::Trunc);
        hir::Step *operation = checked_data.op;
        SIMJIT_ASSERT(operation->is(hir::StepKind::IntCast));
        SIMJIT_ASSERT(operation->step_data<hir::StepKind::IntCast>().kind == IntCastKind::Trunc);
    });

    for (bool is_signed : {false, true}) {
        tests.emplace_back([is_signed] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            builder.arg_safety_check();
            Value left = builder.input_arg(I32);
            Value right = builder.input_arg(I32);
            left = is_signed ? builder.sext(left, I64) : builder.zext(left, I64);
            right = is_signed ? builder.sext(right, I64) : builder.zext(right, I64);
            builder.store(builder.mul_checked(left, right), builder.arg(I64));

            hir::Step *step = single_stored_step(builder.build());
            SIMJIT_ASSERT(step->is(hir::StepKind::ArithBinary));
            ArithBinaryOp op = step->step_data<hir::StepKind::ArithBinary>().op;
            SIMJIT_ASSERT(op == (is_signed ? ArithBinaryOp::Mul64SE : ArithBinaryOp::Mul64ZE));
        });
    }
}

template <typename Predicate> static bool mir_has_step(mir::Function *fn, Predicate predicate) {
    bool found = false;
    std::vector<uint8_t> state(fn->step_id_count);
    auto visit_roots = [&](const auto &roots) {
        for (mir::Step *root : roots) {
            mir::traverse_steps_postorder_unique(root, state, [&](mir::Step *step) {
                if (predicate(step)) { found = true; }
            });
        }
    };
    visit_roots(fn->prologue_roots);
    visit_roots(fn->main_loop_roots);
    visit_roots(fn->remainder_roots);
    visit_roots(fn->epilogue_roots);
    return found;
}

static bool mir_has_arith_op(mir::Function *fn, ArithBinaryOp op) {
    return mir_has_step(fn, [op](mir::Step *step) {
        return step->is(mir::StepKind::ArithBinary) && step->step_data<mir::StepKind::ArithBinary>().op == op;
    });
}

static void add_fast_mul_overflow_tests(std::vector<IntegrationTest> &tests) {
    auto has_lzcnt = [](mir::Function *fn) {
        return mir_has_step(fn, [](mir::Step *step) {
            return step->is(mir::StepKind::ArithUnary) &&
                   step->step_data<mir::StepKind::ArithUnary>().op == ArithUnaryOp::Lzcnt;
        });
    };

    for (auto dtype : {I32, I64}) {
        tests.emplace_back([dtype, has_lzcnt] {
            MemoryArena arena;
            CompilationContext precise_ctx{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
            FunctionBuilder precise_builder{precise_ctx};
            precise_builder.arg_safety_check();
            Value x = precise_builder.input_arg(dtype);
            Value y = precise_builder.input_arg(dtype);
            precise_builder.store(precise_builder.mul_checked(x, y), precise_builder.arg(dtype));
            mir::Function *precise = lower_vectorized(precise_builder.build());
            SIMJIT_ASSERT(!has_lzcnt(precise));

            CompilationContext fast_ctx{
                arena, "expr", CodeTransformations::Default | CodeTransformations::FastMulOverflow, Arch::Amd64_AVX512};
            FunctionBuilder fast_builder{fast_ctx};
            fast_builder.arg_safety_check();
            Value fx = fast_builder.input_arg(dtype);
            Value fy = fast_builder.input_arg(dtype);
            fast_builder.store(fast_builder.mul_checked(fx, fy), fast_builder.arg(dtype));
            mir::Function *fast = lower_vectorized(fast_builder.build());
            SIMJIT_ASSERT(has_lzcnt(fast));
        });
    }

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext precise_ctx{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        FunctionBuilder builder{precise_ctx};
        builder.arg_safety_check();
        Value x = builder.input_arg(I32);
        Value y = builder.input_arg(I32);
        builder.store(builder.mul_checked(x, y), builder.arg(I32));
        mir::Function *precise = lower_vectorized(builder.build());
        SIMJIT_ASSERT(mir_has_step(precise, [](mir::Step *step) { return step->is(mir::StepKind::VecNarrowCombine); }));
    });
}

#if SIMJIT_LLVM_BACKEND
static size_t count_substrings(std::string_view haystack, std::string_view needle) {
    size_t result = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
        ++result;
        pos += needle.size();
    }
    return result;
}

static void execute_llvm_add(void *fn) {
    alignas(64) int32_t input[32];
    alignas(64) int32_t output[32]{};
    for (int32_t i = 0; i < 32; ++i) {
        input[i] = i * 3 - 11;
    }
    void *args[] = {input, output};
    jit::call_fn_ptr(fn, 32, args);
    for (int32_t i = 0; i < 32; ++i) {
        SIMJIT_ASSERT(output[i] == input[i] + 7);
    }
}

static hir::Function *build_llvm_add(FunctionBuilder &builder) {
    Argument input = builder.arg(I32);
    Argument output = builder.arg(I32);
    builder.store(builder.add(builder.load(input), builder.i32(7)), output);
    return builder.build();
}

template <typename F> static void expect_exception(F &&fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) { threw = true; }
    SIMJIT_ASSERT(threw);
}

static void add_llvm_session_execution_tests(std::vector<IntegrationTest> &tests) {
    using llvm_backend::LLVMOptLevel;

    for (jit::CompilePolicy policy : {jit::CompilePolicy::Scalar, jit::CompilePolicy::Vectorized}) {
        for (ArithBinaryOp op : {ArithBinaryOp::Add, ArithBinaryOp::Sub, ArithBinaryOp::Mul}) {
            tests.emplace_back([policy, op] {
                MemoryArena arena;
                CompilationContext ctx{arena, "checked_mask", CodeTransformations::Default, Arch::Native};
                FunctionBuilder builder{ctx};
                builder.arg_safety_check();
                Argument left_arg = builder.arg(I32);
                Argument right_arg = builder.arg(I32);
                Argument mask_arg = builder.arg(I1);
                Argument output_arg = builder.arg(I32);
                Value left = builder.load(left_arg);
                Value right = builder.load(right_arg);
                Predicate active = builder.load_predicate(mask_arg);
                Value operation = builder.arith_binary(left, right, op);
                builder.store(builder.checked_op(operation, active), output_arg);

                constexpr size_t count = 32;
                int32_t left_values[count]{};
                int32_t right_values[count]{};
                uint8_t masks[count]{};
                int32_t output[count]{};
                uint8_t overflow = 0;
                void *args[] = {&overflow, left_values, right_values, masks, output};

                llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
                void *fn = llvm_backend::compile_hir(builder.build(), session, policy);

                auto check = [&](int32_t left_value, int32_t right_value, bool a, bool expected_overflow,
                                 int32_t expected_output) {
                    left_values[0] = left_value;
                    right_values[0] = right_value;
                    masks[0] = a;
                    overflow = 0;
                    jit::call_fn_ptr(fn, count, args);
                    SIMJIT_ASSERT((overflow != 0) == expected_overflow);
                    SIMJIT_ASSERT(output[0] == expected_output);
                };

                int32_t max = std::numeric_limits<int32_t>::max();
                int32_t min = std::numeric_limits<int32_t>::min();
                int32_t overflow_left = op == ArithBinaryOp::Sub ? min : max;
                int32_t overflow_right = op == ArithBinaryOp::Mul ? 2 : 1;
                int32_t wrapped = op == ArithBinaryOp::Add ? min : op == ArithBinaryOp::Sub ? max : -2;
                check(overflow_left, overflow_right, false, false, wrapped);
                check(overflow_left, overflow_right, true, true, wrapped);
                if (op == ArithBinaryOp::Mul) {
                    check(123, 456, true, false, 56088);
                    // 32768 * 32768 fits in i32 and shares operand bit widths with some overflowing products. The
                    // precise widening check reports no overflow, matching scalar lowering.
                    check(32768, 32768, true, false, 1073741824);
                }
            });
        }

        tests.emplace_back([policy] {
            MemoryArena arena;
            CompilationContext ctx{arena, "checked_trunc", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            builder.arg_safety_check();
            Argument input_arg = builder.arg(I64);
            Argument mask_arg = builder.arg(I1);
            Argument output_arg = builder.arg(I8);
            Value input = builder.load(input_arg);
            Predicate active = builder.load_predicate(mask_arg);
            builder.store(builder.checked_op(builder.trunc(input, I8), active), output_arg);

            constexpr size_t count = 32;
            int64_t input_values[count]{};
            uint8_t masks[count]{};
            int8_t output[count]{};
            uint8_t overflow = 0;
            void *args[] = {&overflow, input_values, masks, output};

            llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
            void *fn = llvm_backend::compile_hir(builder.build(), session, policy);

            auto check = [&](int64_t input_value, bool active_value, int8_t expected_output, bool expected_overflow) {
                input_values[0] = input_value;
                masks[0] = active_value;
                overflow = 0;
                jit::call_fn_ptr(fn, count, args);
                SIMJIT_ASSERT(output[0] == expected_output);
                SIMJIT_ASSERT((overflow != 0) == expected_overflow);
            };

            check(127, true, 127, false);
            check(-128, true, -128, false);
            check(128, true, -128, true);
            check(-129, true, 127, true);
            check(int64_t{1} << 40, true, 0, true);
            check(int64_t{1} << 40, false, 0, false);
        });

        tests.emplace_back([policy] {
            MemoryArena arena;
            CompilationContext ctx{arena, "checked_rotate", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            builder.arg_safety_check();
            Argument value_arg = builder.arg(I32);
            Argument amount_arg = builder.arg(I32);
            Value value = builder.load(value_arg);
            Value amount = builder.load(amount_arg);
            builder.store(builder.rotl(value, amount), builder.arg(I32));
            builder.store(builder.rotl_checked(value, amount), builder.arg(I32));

            constexpr size_t count = 32;
            int32_t values[count]{};
            int32_t amounts[count]{};
            int32_t wrapped_output[count]{};
            int32_t checked_output[count]{};
            uint8_t overflow = 0;
            values[0] = int32_t(0xa0000000u);
            void *args[] = {&overflow, values, amounts, wrapped_output, checked_output};

            llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
            void *fn = llvm_backend::compile_hir(builder.build(), session, policy);

            auto check = [&](int32_t a, bool expected_overflow) {
                amounts[0] = a;
                overflow = 0;
                jit::call_fn_ptr(fn, count, args);
                SIMJIT_ASSERT((overflow != 0) == expected_overflow);
                SIMJIT_ASSERT(wrapped_output[0] == int32_t(0x40000001u));
                SIMJIT_ASSERT(checked_output[0] == int32_t(0x40000001u));
            };
            check(1, false);
            check(33, true);
        });

        tests.emplace_back([policy] {
            MemoryArena arena;
            CompilationContext ctx{arena, "checked_const_div", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            builder.arg_safety_check();
            Argument input_arg = builder.arg(I32);
            builder.store(builder.div_checked(builder.load(input_arg), builder.i32(7)), builder.arg(I32));

            constexpr size_t count = 32;
            int32_t input[count]{};
            int32_t output[count]{};
            for (int32_t i = 0; i < int32_t(count); ++i) {
                input[i] = (i - 11) * 21;
            }
            uint8_t overflow = 0;
            void *args[] = {&overflow, input, output};

            hir::Function *hir = builder.build();
            mir::Function *lowered = policy == jit::CompilePolicy::Scalar ? lower_scalar(hir) : lower_vectorized(hir);
#if SIMJIT_USE_LIBDIVIDE
            if (policy == jit::CompilePolicy::Scalar) {
                SIMJIT_ASSERT(mir_has_step(lowered, [](mir::Step *step) { return step->is(mir::StepKind::ConstDiv); }));
            }
            SIMJIT_ASSERT(!mir_has_arith_op(lowered, ArithBinaryOp::Div));
#endif
            llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
            void *fn = llvm_backend::compile_mir(lowered, session);
            jit::call_fn_ptr(fn, count, args);
            SIMJIT_ASSERT(overflow == 0);
            for (size_t i = 0; i < count; ++i) {
                SIMJIT_ASSERT(output[i] == input[i] / 7);
            }
        });
    }

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "checked_runtime_div", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        builder.arg_safety_check();
        Argument left_arg = builder.arg(I32);
        Argument right_arg = builder.arg(I32);
        builder.store(builder.div_checked(builder.load(left_arg), builder.load(right_arg)), builder.arg(I32));

        constexpr size_t count = 32;
        int32_t left[count]{};
        int32_t right[count];
        int32_t output[count]{};
        std::fill(std::begin(right), std::end(right), 1);
        uint8_t overflow = 0;
        void *args[] = {&overflow, left, right, output};

        mir::Function *lowered = lower_scalar(builder.build());
        SIMJIT_ASSERT(mir_has_arith_op(lowered, ArithBinaryOp::Div));
#if SIMJIT_USE_LIBDIVIDE
        SIMJIT_ASSERT(!mir_has_step(lowered, [](mir::Step *step) { return step->is(mir::StepKind::ConstDiv); }));
#endif
        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        void *fn = llvm_backend::compile_mir(lowered, session);

        auto check = [&](int32_t left_value, int32_t right_value, int32_t expected_output, bool expected_overflow) {
            left[0] = left_value;
            right[0] = right_value;
            overflow = 0;
            jit::call_fn_ptr(fn, count, args);
            SIMJIT_ASSERT(output[0] == expected_output);
            SIMJIT_ASSERT((overflow != 0) == expected_overflow);
        };
        check(84, 7, 12, false);
        check(84, 0, 84, true);
        int32_t min = std::numeric_limits<int32_t>::min();
        check(min, -1, min, true);
    });

    for (LLVMOptLevel level : {LLVMOptLevel::O1, LLVMOptLevel::O3}) {
        tests.emplace_back([level] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            hir::Function *hir = build_llvm_add(builder);
            llvm_backend::LLVMSession session{Arch::Native, level};
            SIMJIT_ASSERT(session.opt_level() == level);
            execute_llvm_add(llvm_backend::compile_hir(hir, session, jit::CompilePolicy::Scalar));
        });

        tests.emplace_back([level] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            hir::Function *hir = build_llvm_add(builder);
            llvm_backend::LLVMSession session{Arch::Native, level};
            execute_llvm_add(llvm_backend::compile_hir(hir, session, jit::CompilePolicy::Vectorized));
        });

        tests.emplace_back([level] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            mir::Function *mir = lower_scalar(build_llvm_add(builder));
            llvm_backend::LLVMSession session{Arch::Native, level};
            execute_llvm_add(llvm_backend::compile_mir(mir, session));
        });

        tests.emplace_back([level] {
            MemoryArena arena;
            CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            std::string ir = emit_llvm_ir(lower_scalar(build_llvm_add(builder)));
            llvm_backend::LLVMSession session{Arch::Native, level};
            execute_llvm_add(llvm_backend::compile_ir(ir, "expr", session));
        });
    }

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "expr", CodeTransformations::Default & ~CodeTransformations::AccSplit,
                               Arch::Native};
        FunctionBuilder builder{ctx};
        Argument f64_input = builder.arg(F64);
        Argument f64_output = builder.arg(F64);
        Argument i64_input = builder.arg(I64);
        Argument i128_output = builder.arg(I128);
        builder.sum(builder.load(f64_input), f64_output);
        builder.sum(builder.load(i64_input), i128_output);

        constexpr size_t count = 37;
        double f64_values[count];
        int64_t i64_values[count];
        double expected_f64 = 0;
        __int128 expected_i128 = 0;
        for (size_t i = 0; i < count; ++i) {
            f64_values[i] = double(int(i % 9) - 4);
            i64_values[i] = int64_t(i) * 100000000003LL - 1700000000000LL;
            expected_f64 += f64_values[i];
            expected_i128 += i64_values[i];
        }
        double actual_f64 = 0;
        __int128 actual_i128 = 0;
        void *args[] = {f64_values, &actual_f64, i64_values, &actual_i128};

        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        void *fn = llvm_backend::compile_hir(builder.build(), session, jit::CompilePolicy::Vectorized);
        jit::call_fn_ptr(fn, count, args);
        SIMJIT_ASSERT(actual_f64 == expected_f64);
        SIMJIT_ASSERT(actual_i128 == expected_i128);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "i128_aggregate_shape", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Argument dst = builder.arg(I128);
        builder.sum_if(builder.input_arg(I64), builder.input_predicate_arg(), dst);

        hir::Function *hir = builder.build();
        SIMJIT_ASSERT(hir->accs.size() == 1);
        SIMJIT_ASSERT(hir->accs[0].agg_expr->is(hir::StepKind::AccI128));
        const auto &agg = hir->accs[0].agg_expr->step_data<hir::StepKind::AccI128>();
        SIMJIT_ASSERT(agg.op == ArithBinaryOp::Add);
        SIMJIT_ASSERT(agg.low->dtype == I64 && agg.high->dtype == I64);

        mir::Function *mir = lower_scalar(hir);
        SIMJIT_ASSERT(mir->accs.group_offsets.size() == 2);
        SIMJIT_ASSERT(mir->accs.group_offsets[1] == 2);
        size_t i128_result_words = 0;
        for (mir::Step *step : mir->epilogue_roots) {
            if (!step->is(mir::StepKind::Store1)) continue;
            const auto &result = step->step_data<mir::StepKind::Store1>();
            if (result.dst != dst.idx_ || step->dtype != ScalarDataType::I64) continue;
            SIMJIT_ASSERT(result.byte_offset == i128_result_words * 8);
            ++i128_result_words;
        }
        SIMJIT_ASSERT(i128_result_words == 2);

        mir::Function *vector_mir = lower_vectorized(hir);
        SIMJIT_ASSERT(mir_has_step(vector_mir, [](mir::Step *step) { return step->is(mir::StepKind::VecExtract); }));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "i128_aggregate_pair_lowering", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Value value = builder.input_arg(I128);
        builder.min_agg(value, builder.arg(I128));
        builder.andnot_agg(value, builder.arg(I128));

        hir::Function *hir = builder.build();
        SIMJIT_ASSERT(hir->accs.size() == 2);
        for (const hir::Accumulator &acc : hir->accs) {
            SIMJIT_ASSERT(acc.agg_expr->is(hir::StepKind::AccI128));
            const auto &agg = acc.agg_expr->step_data<hir::StepKind::AccI128>();
            SIMJIT_ASSERT(agg.low->dtype == I64 && agg.high->dtype == I64);
        }

        mir::Function *scalar_mir = lower_scalar(hir);
        SIMJIT_ASSERT(mir_has_step(scalar_mir, [](mir::Step *step) { return step->is(mir::StepKind::Compare); }));
        SIMJIT_ASSERT(mir_has_step(scalar_mir, [](mir::Step *step) { return step->is(mir::StepKind::Select); }));
        SIMJIT_ASSERT(mir_has_arith_op(scalar_mir, ArithBinaryOp::AndNot));

        mir::Function *vector_mir = lower_vectorized(hir);
        SIMJIT_ASSERT(mir_has_step(vector_mir, [](mir::Step *step) { return step->is(mir::StepKind::VecExtract); }));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "i128_to_float_fma_shape", CodeTransformations::Default, Arch::Native};
        auto has_positive_fma = [](mir::Function *mir) {
            return mir_has_step(mir, [](mir::Step *step) {
                return step->is(mir::StepKind::FMA) && step->step_data<mir::StepKind::FMA>().kind == mir::FmaKind::FMA;
            });
        };
        auto has_float_mul_or_add = [](mir::Function *mir) {
            return mir_has_step(mir, [](mir::Step *step) {
                if (!step->is(mir::StepKind::ArithBinary)) { return false; }
                const auto &data = step->step_data<mir::StepKind::ArithBinary>();
                if (data.op != ArithBinaryOp::Mul && data.op != ArithBinaryOp::Add) { return false; }
                return step->dtype.is_scalar() ? is_float_dtype(step->dtype.as_scalar())
                                               : step->dtype.as_vec().is_float();
            });
        };

        for (ScalarDataType dtype : {F32, F64}) {
            for (bool is_unsigned : {false, true}) {
                FunctionBuilder builder{ctx};
                Argument src = builder.arg(I128);
                builder.store(builder.float_cast(builder.load(src), dtype, is_unsigned), builder.arg(dtype));
                hir::Function *hir = builder.build();

                mir::Function *scalar_mir = lower_scalar(hir);
                SIMJIT_ASSERT(has_positive_fma(scalar_mir));
                SIMJIT_ASSERT(!has_float_mul_or_add(scalar_mir));

                // Signed i128 to f32 vectorization is a recorded arm limitation.
                if (dtype == F32 && !is_unsigned && ctx.arch == Arch::Arm64_NEON) { continue; }
                mir::Function *vector_mir = lower_vectorized(hir);
                SIMJIT_ASSERT(has_positive_fma(vector_mir));
                SIMJIT_ASSERT(!has_float_mul_or_add(vector_mir));
            }
        }
    });

    tests.emplace_back([] {
        using U128 = unsigned __int128;
        constexpr size_t count = 9;
        constexpr U128 all_ones = ~U128{0};
        const U128 values[count] = {0,
                                    1,
                                    all_ones,
                                    U128{1} << 63,
                                    U128{1} << 64,
                                    U128{1} << 127,
                                    (U128{0x0123456789abcdefull} << 64) | 0xfedcba9876543210ull,
                                    (U128{0x8000000000000000ull} << 64) | 7,
                                    (U128{0x7fffffffffffffffull} << 64) | all_ones};
        const uint64_t low_counts[count] = {0, 1, 63, 64, 65, 127, 128, 129, uint64_t(-1)};
        U128 counts[count]{};
        for (size_t i = 0; i < count; ++i) {
            counts[i] = (U128{0x9e3779b97f4a7c15ull + i} << 64) | low_counts[i];
        }

        enum class Op : uint8_t {
            ShiftLeft,
            ShiftRightLogical,
            ShiftRightArith,
            RotateLeft,
            RotateRight,
            Multiply,
        };
        auto expected = [](Op op, U128 value, U128 count_value) {
            size_t shift = (size_t)(count_value & 127);
            switch (op) {
            case Op::ShiftLeft: return value << shift;
            case Op::ShiftRightLogical: return value >> shift;
            case Op::ShiftRightArith: {
                if (shift == 0) { return value; }
                U128 result = value >> shift;
                if ((value >> 127) != 0) { result |= all_ones << (128 - shift); }
                return result;
            }
            case Op::RotateLeft: return shift == 0 ? value : (value << shift) | (value >> (128 - shift));
            case Op::RotateRight: return shift == 0 ? value : (value >> shift) | (value << (128 - shift));
            case Op::Multiply: return value * count_value;
            }
            SIMJIT_UNREACHABLE();
        };

        for (Op op : {Op::ShiftLeft, Op::ShiftRightLogical, Op::ShiftRightArith, Op::RotateLeft, Op::RotateRight,
                      Op::Multiply}) {
            MemoryArena arena;
            CompilationContext ctx{arena, "i128_rewrite_execution", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            Argument value_arg = builder.arg(I128);
            Argument count_arg = builder.arg(I128);
            Value value = builder.load(value_arg);
            Value rhs = builder.load(count_arg);
            Argument dst_arg = builder.arg(I128);
            switch (op) {
            case Op::ShiftLeft: builder.store(builder.sll(value, rhs), dst_arg); break;
            case Op::ShiftRightLogical: builder.store(builder.srl(value, rhs), dst_arg); break;
            case Op::ShiftRightArith: builder.store(builder.sra(value, rhs), dst_arg); break;
            case Op::RotateLeft: builder.store(builder.rotl(value, rhs), dst_arg); break;
            case Op::RotateRight: builder.store(builder.rotr(value, rhs), dst_arg); break;
            case Op::Multiply: builder.store(builder.mul(value, rhs), dst_arg); break;
            }

            U128 output[count]{};
            void *args[] = {const_cast<U128 *>(values), counts, output};
            llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
            void *fn = llvm_backend::compile_hir(builder.build(), session, jit::CompilePolicy::Vectorized);
            jit::call_fn_ptr(fn, count, args);
            for (size_t i = 0; i < count; ++i) {
                SIMJIT_ASSERT(output[i] == expected(op, values[i], counts[i]));
            }
        }
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "i128_splat_rewrite", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Argument src = builder.arg(I128);
        builder.store(builder.load_splat(src, 16), builder.arg(I128));
        hir::Function *function = builder.build();

        SIMJIT_ASSERT(function->args[src.idx_].interleaved);
        SIMJIT_ASSERT(function->args[src.idx_].interleaved_half_dtype == I64);
        std::vector<size_t> offsets;
        std::vector<uint8_t> state(function->step_id_count);
        for (hir::Step *root : function->step_roots) {
            hir::traverse_steps_postorder_unique(root, state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (!step->is(hir::StepKind::LoadSplat)) { return; }
                SIMJIT_ASSERT(step->dtype == I64);
                offsets.push_back(step->step_data<hir::StepKind::LoadSplat>().byte_offset);
            });
        }
        std::sort(offsets.begin(), offsets.end());
        std::vector<size_t> expected_offsets{16, 24};
        SIMJIT_ASSERT(offsets == expected_offsets);

#if SIMJIT_ENABLE_SERIALIZATION
        std::string serialized = serialize(function);
        SIMJIT_ASSERT(serialized.find("load-splat i64 (arg 0) 16") != std::string::npos);
        SIMJIT_ASSERT(serialized.find("load-splat i64 (arg 0) 24") != std::string::npos);
#endif
    });

#if SIMJIT_ENABLE_SERIALIZATION
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "checked_i128_pair_shape", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        builder.arg_safety_check();
        builder.store(builder.add_checked(builder.input_arg(I128), builder.input_arg(I128)), builder.arg(I128));
        hir::Function *function = builder.build();
        std::vector<uint8_t> state(function->step_id_count);
        size_t checked_count = 0;
        for (hir::Step *root : function->step_roots) {
            hir::traverse_steps_postorder_unique(root, state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (!step->is(hir::StepKind::CheckedOp)) { return; }
                const auto &data = step->step_data<hir::StepKind::CheckedOp>();
                if (data.kind != hir::CheckedOpKind::I128AddLow && data.kind != hir::CheckedOpKind::I128AddHigh) {
                    return;
                }
                ++checked_count;
                SIMJIT_ASSERT(data.partner != nullptr);
                const auto &partner = data.partner->step_data<hir::StepKind::CheckedOp>();
                SIMJIT_ASSERT(partner.partner == step);
                SIMJIT_ASSERT(data.left_low != nullptr && data.left_high != nullptr);
                SIMJIT_ASSERT(data.right_low != nullptr && data.right_high != nullptr);
            });
        }
        SIMJIT_ASSERT(checked_count == 2);
        std::string serialized = serialize(function);
        MemoryArena roundtrip_arena;
        CompilationContext roundtrip_ctx{roundtrip_arena, "checked_i128_pair_shape", CodeTransformations::Default,
                                         Arch::Native};
        FunctionBuilder roundtrip{roundtrip_ctx};
        deserialize(serialized, roundtrip);
        (void)roundtrip.build();
    });

    tests.emplace_back([] {
        MemoryArena source_arena;
        CompilationContext source_ctx{source_arena, "checked_i128_div_serialize", CodeTransformations::Default,
                                      Arch::Native};
        FunctionBuilder source{source_ctx};
        source.arg_safety_check();
        Argument numerator = source.arg(I128);
        Argument denominator = source.arg(I128);
        source.store(source.mod_checked(source.load(numerator), source.load(denominator)), source.arg(I128));
        std::string serialized = serialize(source.build());

        MemoryArena roundtrip_arena;
        CompilationContext roundtrip_ctx{roundtrip_arena, "checked_i128_div_serialize", CodeTransformations::Default,
                                         Arch::Native};
        FunctionBuilder roundtrip{roundtrip_ctx};
        deserialize(serialized, roundtrip);
        hir::Function *function = roundtrip.build();
        std::vector<uint8_t> state(function->step_id_count);
        for (hir::Step *root : function->step_roots) {
            hir::traverse_steps_postorder_unique(root, state, [](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (step->is(hir::StepKind::CheckedOp)) {
                    SIMJIT_ASSERT(step->step_data<hir::StepKind::CheckedOp>().kind == hir::CheckedOpKind::I128Div);
                }
            });
        }
        (void)lower_scalar(function);
    });
#endif

    tests.emplace_back([] {
        using U128 = unsigned __int128;
        constexpr size_t count = 7;
        const U128 values[count] = {0,
                                    1,
                                    ~U128{0},
                                    U128{1} << 64,
                                    U128{1} << 127,
                                    (U128{1} << 64) - 1,
                                    (U128{0x123456789abcdef0ull} << 64) | 0xfedcba9876543210ull};
        float signed_f32[count]{};
        float unsigned_f32[count]{};
        double signed_f64[count]{};
        double unsigned_f64[count]{};

        MemoryArena arena;
        CompilationContext ctx{arena, "i128_float_to_float", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Argument value_arg = builder.arg(I128);
        Argument signed_f32_arg = builder.arg(F32);
        Argument unsigned_f32_arg = builder.arg(F32);
        Argument signed_f64_arg = builder.arg(F64);
        Argument unsigned_f64_arg = builder.arg(F64);
        Value value = builder.load(value_arg);
        builder.store(builder.float_cast(value, F32), signed_f32_arg);
        builder.store(builder.float_cast(value, F32, true), unsigned_f32_arg);
        builder.store(builder.float_cast(value, F64), signed_f64_arg);
        builder.store(builder.float_cast(value, F64, true), unsigned_f64_arg);

        void *args[] = {const_cast<U128 *>(values), signed_f32, unsigned_f32, signed_f64, unsigned_f64};
        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        void *fn = llvm_backend::compile_hir(builder.build(), session, jit::CompilePolicy::Scalar);
        jit::call_fn_ptr(fn, count, args);

        for (size_t i = 0; i < count; ++i) {
            auto magnitude = [](U128 value) { return (value >> 127) != 0 ? U128{0} - value : value; };
            auto signed_f32_expected = [magnitude](U128 value) {
                float result = float(uint64_t(magnitude(value) >> 64)) * 0x1p64f + float(uint64_t(magnitude(value)));
                return (value >> 127) != 0 ? -result : result;
            };
            auto unsigned_f32_expected = [](U128 value) {
                return float(uint64_t(value >> 64)) * 0x1p64f + float(uint64_t(value));
            };
            auto signed_f64_expected = [magnitude](U128 value) {
                double result = double(uint64_t(magnitude(value) >> 64)) * 0x1p64 + double(uint64_t(magnitude(value)));
                return (value >> 127) != 0 ? -result : result;
            };
            auto unsigned_f64_expected = [](U128 value) {
                return double(uint64_t(value >> 64)) * 0x1p64 + double(uint64_t(value));
            };
            SIMJIT_ASSERT(signed_f32[i] == signed_f32_expected(values[i]));
            SIMJIT_ASSERT(unsigned_f32[i] == unsigned_f32_expected(values[i]));
            SIMJIT_ASSERT(signed_f64[i] == signed_f64_expected(values[i]));
            SIMJIT_ASSERT(unsigned_f64[i] == unsigned_f64_expected(values[i]));
        }
    });

    tests.emplace_back([] {
        using U128 = unsigned __int128;
        constexpr size_t count = 6;
        const float signed_f32_values[count] = {0.0f, 1.75f, -1.75f, -0x1p64f, 0x1p64f, -0x1p80f};
        const float unsigned_f32_values[count] = {0.0f, 1.75f, 0x1p64f, 0x1p80f, 0x1p96f, 0x1p120f};
        const double signed_f64_values[count] = {0.0, 1.75, -1.75, -0x1p64, 0x1p64, -0x1p80};
        const double unsigned_f64_values[count] = {0.0, 1.75, 0x1p64, 0x1p80, 0x1p96, 0x1p120};
        U128 signed_f32[count]{};
        U128 unsigned_f32[count]{};
        U128 signed_f64[count]{};
        U128 unsigned_f64[count]{};

        MemoryArena arena;
        CompilationContext ctx{arena, "float_to_i128", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Argument signed_f32_input = builder.arg(F32);
        Argument unsigned_f32_input = builder.arg(F32);
        Argument signed_f64_input = builder.arg(F64);
        Argument unsigned_f64_input = builder.arg(F64);
        Argument signed_f32_output = builder.arg(I128);
        Argument unsigned_f32_output = builder.arg(I128);
        Argument signed_f64_output = builder.arg(I128);
        Argument unsigned_f64_output = builder.arg(I128);
        builder.store(builder.float_cast(builder.load(signed_f32_input), I128), signed_f32_output);
        builder.store(builder.float_cast(builder.load(unsigned_f32_input), I128, true), unsigned_f32_output);
        builder.store(builder.float_cast(builder.load(signed_f64_input), I128), signed_f64_output);
        builder.store(builder.float_cast(builder.load(unsigned_f64_input), I128, true), unsigned_f64_output);

        void *args[] = {const_cast<float *>(signed_f32_values),
                        const_cast<float *>(unsigned_f32_values),
                        const_cast<double *>(signed_f64_values),
                        const_cast<double *>(unsigned_f64_values),
                        signed_f32,
                        unsigned_f32,
                        signed_f64,
                        unsigned_f64};
        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        void *fn = llvm_backend::compile_hir(builder.build(), session, jit::CompilePolicy::Scalar);
        jit::call_fn_ptr(fn, count, args);

        auto f32_unsigned = [](float value) {
            uint64_t high = uint64_t(value * 0x1p-64f);
            uint64_t low = uint64_t(value - float(high) * 0x1p64f);
            return (U128{high} << 64) | low;
        };
        auto f64_unsigned = [](double value) {
            uint64_t high = uint64_t(value * 0x1p-64);
            uint64_t low = uint64_t(value - double(high) * 0x1p64);
            return (U128{high} << 64) | low;
        };
        for (size_t i = 0; i < count; ++i) {
            U128 expected_signed_f32 = signed_f32_values[i] < 0 ? U128{0} - f32_unsigned(-signed_f32_values[i])
                                                                : f32_unsigned(signed_f32_values[i]);
            U128 expected_signed_f64 = signed_f64_values[i] < 0 ? U128{0} - f64_unsigned(-signed_f64_values[i])
                                                                : f64_unsigned(signed_f64_values[i]);
            SIMJIT_ASSERT(signed_f32[i] == expected_signed_f32);
            SIMJIT_ASSERT(unsigned_f32[i] == f32_unsigned(unsigned_f32_values[i]));
            SIMJIT_ASSERT(signed_f64[i] == expected_signed_f64);
            SIMJIT_ASSERT(unsigned_f64[i] == f64_unsigned(unsigned_f64_values[i]));
        }
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena, "i128_shift_scalar_lowering", CodeTransformations::Default, Arch::Native};
        FunctionBuilder builder{ctx};
        Argument value_arg = builder.arg(I128);
        Argument dst_arg = builder.arg(I128);
        builder.store(builder.sll(builder.load(value_arg), builder.con(13, I128)), dst_arg);
        mir::Function *fixed = lower_scalar(builder.build());
        bool saw_fixed_funnel = false;
        bool fixed_counts_are_valid = true;
        mir_has_step(fixed, [&](mir::Step *step) {
            if (!step->is(mir::StepKind::FunnelShift)) { return false; }
            const auto &data = step->step_data<mir::StepKind::FunnelShift>();
            saw_fixed_funnel = true;
            fixed_counts_are_valid &= data.amount->is(mir::StepKind::Const) &&
                                      data.amount->step_data<mir::StepKind::Const>().as_unsigned() < 64;
            return false;
        });
        SIMJIT_ASSERT(saw_fixed_funnel && fixed_counts_are_valid);

        MemoryArena variable_arena;
        CompilationContext variable_ctx{variable_arena, "i128_shift_scalar_lowering", CodeTransformations::Default,
                                        Arch::Native};
        FunctionBuilder variable_builder{variable_ctx};
        Argument variable_value = variable_builder.arg(I128);
        Argument variable_count = variable_builder.arg(I128);
        variable_builder.store(
            variable_builder.sll(variable_builder.load(variable_value), variable_builder.load(variable_count)),
            variable_builder.arg(I128));
        mir::Function *variable = lower_scalar(variable_builder.build());
        SIMJIT_ASSERT(mir_has_arith_op(variable, ArithBinaryOp::ShiftLeftLogical));
        SIMJIT_ASSERT(mir_has_step(variable, [](mir::Step *step) { return step->is(mir::StepKind::FunnelShift); }));
    });

    tests.emplace_back([] {
        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        expect_exception([&] { (void)llvm_backend::compile_ir("not llvm ir", "expr", session); });
    });

    tests.emplace_back([] {
        static constexpr std::string_view ir = "define void @present(i64 %n) { ret void }";
        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        expect_exception([&] { (void)llvm_backend::compile_ir(ir, "missing", session); });
    });

    tests.emplace_back([] {
        static constexpr std::string_view ir = "define void @duplicate(i64 %n) { ret void }";
        llvm_backend::LLVMSession session{Arch::Native, LLVMOptLevel::O1};
        (void)llvm_backend::compile_ir(ir, "duplicate", session);
        expect_exception([&] { (void)llvm_backend::compile_ir(ir, "duplicate", session); });
    });

    tests.emplace_back([] {
#if defined(_M_X64) || defined(__x86_64__)
        constexpr Arch foreign_arch = Arch::Arm64_NEON;
#else
        constexpr Arch foreign_arch = Arch::Amd64_AVX512;
#endif
        expect_exception([&] { llvm_backend::LLVMSession session{foreign_arch, LLVMOptLevel::O1}; });
    });
}
#endif

static bool is_const_i1(hir::Step *step, bool value) {
    return step->is(hir::StepKind::Const) && step->step_data<hir::StepKind::Const>().dtype == ScalarDataType::I1 &&
           step->step_data<hir::StepKind::Const>().as_unsigned() == (value ? 1 : 0);
}

static bool is_const_zero(hir::Step *step) {
    return step->is(hir::StepKind::Const) && step->step_data<hir::StepKind::Const>().is_zero();
}

static void add_commutative_cse_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Value xy = local.add(x, y);
        Value yx = local.add(y, x);
        SIMJIT_ASSERT(xy.step_ == yx.step_);

        local.store(yx, local.arg(I32));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Value xy = local.min(x, y);
        Value yx = local.min(y, x);
        SIMJIT_ASSERT(xy.step_ == yx.step_);

        local.store(yx, local.arg(I32));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Predicate x = local.load_predicate(local.arg(I1));
        Predicate y = local.load_predicate(local.arg(I1));
        Predicate xy = local.and_(x, y);
        Predicate yx = local.and_(y, x);
        SIMJIT_ASSERT(xy.step_ == yx.step_);

        local.store(yx, local.arg(I1));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Value first = local.andnot(x, y);
        Value second = local.andnot(y, x);
        SIMJIT_ASSERT(first.step_ != second.step_);

        local.store(second, local.arg(I32));
    });
}

static void add_i128_hir_peephole_shape_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.input_arg(I128);
        Value zero = local.con(0, I128);
        Value ones = local.con(-1, I128);
        SIMJIT_ASSERT(local.add(x, zero).step_ == x.step_);
        SIMJIT_ASSERT(local.sub(x, zero).step_ == x.step_);
        SIMJIT_ASSERT(local.mul(x, zero).step_ == zero.step_);
        SIMJIT_ASSERT(local.mul(x, local.con(1, I128)).step_ == x.step_);
        SIMJIT_ASSERT(local.div(x, local.con(1, I128)).step_ == x.step_);
        SIMJIT_ASSERT(local.and_(x, ones).step_ == x.step_);
        SIMJIT_ASSERT(local.or_(x, zero).step_ == x.step_);
        SIMJIT_ASSERT(local.xor_(x, zero).step_ == x.step_);
        SIMJIT_ASSERT(local.sll(x, zero).step_ == x.step_);

        Value self_xor = local.xor_(x, x);
        SIMJIT_ASSERT(self_xor.step_->is(hir::StepKind::Const));
        SIMJIT_ASSERT(self_xor.step_->dtype == I128);
        SIMJIT_ASSERT(is_const_zero(self_xor.step_));

        SIMJIT_ASSERT(is_const_i1(local.cmp_eq(x, x).step_, true));
        SIMJIT_ASSERT(is_const_i1(local.cmp_ne(x, x).step_, false));
        SIMJIT_ASSERT(is_const_i1(local.cmp_uge(x, zero).step_, true));
        SIMJIT_ASSERT(is_const_i1(local.cmp_ult(x, zero).step_, false));
        local.store(self_xor, local.arg(I128));
        (void)local.build();
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.input_arg(I128);
        Value y = local.input_arg(I128);
        Value result = x;
        for (ArithBinaryOp op :
             {ArithBinaryOp::Add, ArithBinaryOp::Mul, ArithBinaryOp::Min, ArithBinaryOp::Max, ArithBinaryOp::UMin,
              ArithBinaryOp::UMax, ArithBinaryOp::And, ArithBinaryOp::Or, ArithBinaryOp::Xor}) {
            Value xy = local.arith_binary(x, y, op);
            Value yx = local.arith_binary(y, x, op);
            SIMJIT_ASSERT(xy.step_ == yx.step_);
            result = xy;
        }
        local.store(result, local.arg(I128));
        (void)local.build();
    });

    for (bool is_signed : {false, true}) {
        tests.emplace_back([is_signed] {
            MemoryArena arena;
            CompilationContext ctx{arena};
            FunctionBuilder local{ctx};

            Value x = local.input_arg(I64);
            Value wide = is_signed ? local.sext(x, I128) : local.zext(x, I128);
            Value roundtrip = local.trunc(wide, I64);
            SIMJIT_ASSERT(roundtrip.step_ == x.step_);
            local.store(roundtrip, local.arg(I64));
            (void)local.build();
        });
    }

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value product = local.mul(local.input_arg(I128), local.con(13, I128));
        SIMJIT_ASSERT(product.step_->is(hir::StepKind::ArithBinary));
        SIMJIT_ASSERT(product.step_->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::Add);
        local.store(product, local.arg(I128));
        (void)local.build();
    });
}

static void add_const_div_quotient_cache_tests(std::vector<IntegrationTest> &tests) {
#if SIMJIT_USE_LIBDIVIDE
    for (bool vectorized : {false, true}) {
        tests.emplace_back([vectorized] {
            MemoryArena arena;
            CompilationContext ctx{arena, "const_div_quotient_cache", CodeTransformations::Default, Arch::Native};
            FunctionBuilder builder{ctx};
            Value x = builder.load(builder.arg(I32));
            Value y = builder.load(builder.arg(I32));
            Value divisor = builder.i32(100);
            Argument x_quotient_out = builder.arg(I32);
            Argument x_remainder_out = builder.arg(I32);
            Argument y_quotient_out = builder.arg(I32);
            builder.store(builder.div(x, divisor), x_quotient_out);
            builder.store(builder.mod(x, divisor), x_remainder_out);
            builder.store(builder.div(y, divisor), y_quotient_out);

            mir::Function *fn = vectorized ? lower_vectorized(builder.build()) : lower_scalar(builder.build());
            auto roots = vectorized ? fn->main_loop_roots : fn->remainder_roots;
            auto stored_values = [&](Argument output) {
                std::vector<mir::Step *> values;
                for (mir::Step *root : roots) {
                    if (root->is(mir::StepKind::Store)) {
                        const auto &store = root->step_data<mir::StepKind::Store>();
                        if (store.addr.arg == output.idx_) { values.push_back(store.what); }
                    } else if (root->is(mir::StepKind::CondStore)) {
                        const auto &store = root->step_data<mir::StepKind::CondStore>();
                        if (store.addr.arg == output.idx_) { values.push_back(store.arg); }
                    }
                }
                SIMJIT_ASSERT(!values.empty());
                return values;
            };
            std::vector<mir::Step *> x_quotients = stored_values(x_quotient_out);
            for (mir::Step *x_remainder : stored_values(x_remainder_out)) {
                bool found = false;
                mir::traverse_steps_postorder(x_remainder, [&](mir::Step *step) {
                    found |= std::find(x_quotients.begin(), x_quotients.end(), step) != x_quotients.end();
                });
                SIMJIT_ASSERT(found);
            }
            for (mir::Step *y_quotient : stored_values(y_quotient_out)) {
                bool found = false;
                mir::traverse_steps_postorder(y_quotient, [&](mir::Step *step) {
                    found |= std::find(x_quotients.begin(), x_quotients.end(), step) != x_quotients.end();
                });
                SIMJIT_ASSERT(!found);
            }
        });
    }
#else
    (void)tests;
#endif
}

static void add_logical_peephole_shape_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Predicate cond = local.load_predicate(local.arg(I1));
        Value truthy = local.load(local.arg(I32));
        Value falsy = local.load(local.arg(I32));
        local.store(local.select(local.not_(cond), truthy, falsy), local.arg(I32));

        hir::Step *selected = single_stored_step(local.build());
        SIMJIT_ASSERT(selected->is(hir::StepKind::Select));
        const auto &data = selected->step_data<hir::StepKind::Select>();
        SIMJIT_ASSERT(data.cond == cond.step_);
        SIMJIT_ASSERT(data.truthy == falsy.step_);
        SIMJIT_ASSERT(data.falsy == truthy.step_);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value truthy = local.load(local.arg(I32));
        Value falsy = local.load(local.arg(I32));
        Predicate cond = local.load_predicate(local.arg(I1));

        SIMJIT_ASSERT(local.select(local.true_(), truthy, falsy).step_ == truthy.step_);
        SIMJIT_ASSERT(local.select(local.false_(), truthy, falsy).step_ == falsy.step_);
        SIMJIT_ASSERT(local.select(cond, truthy, truthy).step_ == truthy.step_);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::ConstantConditionPeephole;
        FunctionBuilder local{ctx};

        Value truthy = local.load(local.arg(I32));
        Value falsy = local.load(local.arg(I32));
        local.store(local.select(local.true_(), truthy, falsy), local.arg(I32));

        hir::Step *selected = single_stored_step(local.build());
        SIMJIT_ASSERT(selected->is(hir::StepKind::Select));
        SIMJIT_ASSERT(is_const_i1(selected->step_data<hir::StepKind::Select>().cond, true));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value zero = local.i32(0);
        Value x = local.load(local.arg(I32));
        local.store(local.cmp_eq(zero, x), local.arg(I1));

        hir::Step *result = single_stored_step(local.build());
        SIMJIT_ASSERT(result->is(hir::StepKind::Compare));
        const auto &data = result->step_data<hir::StepKind::Compare>();
        SIMJIT_ASSERT(data.op == CmpOp::Equal);
        SIMJIT_ASSERT(data.left == x.step_);
        SIMJIT_ASSERT(data.right == zero.step_);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value loaded = local.load(local.arg(I32));
        Value expr = local.add(local.load(local.arg(I32)), local.i32(1));
        local.store(local.cmp_ne(loaded, expr), local.arg(I1));

        hir::Step *result = single_stored_step(local.build());
        SIMJIT_ASSERT(result->is(hir::StepKind::Compare));
        const auto &data = result->step_data<hir::StepKind::Compare>();
        SIMJIT_ASSERT(data.op == CmpOp::NotEqual);
        SIMJIT_ASSERT(data.left == expr.step_);
        SIMJIT_ASSERT(data.right == loaded.step_);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value zero = local.i32(0);
        Value x = local.load(local.arg(I32));
        Value truthy = local.load(local.arg(I32));
        Value falsy = local.load(local.arg(I32));
        Predicate cond = local.not_(local.cmp_eq(zero, x));
        local.store(local.select(cond, truthy, falsy), local.arg(I32));

        hir::Step *selected = single_stored_step(local.build());
        SIMJIT_ASSERT(selected->is(hir::StepKind::Select));
        hir::Step *cmp = selected->step_data<hir::StepKind::Select>().cond;
        SIMJIT_ASSERT(cmp->is(hir::StepKind::Compare));
        const auto &data = cmp->step_data<hir::StepKind::Compare>();
        SIMJIT_ASSERT(data.op == CmpOp::NotEqual);
        SIMJIT_ASSERT(data.left == x.step_);
        SIMJIT_ASSERT(data.right == zero.step_);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Predicate left = local.load_predicate(local.arg(I1));
        Predicate right = local.load_predicate(local.arg(I1));
        local.store(local.andnot(local.not_(left), right), local.arg(I1));

        hir::Step *result = single_stored_step(local.build());
        SIMJIT_ASSERT(result->is(hir::StepKind::PredicateBinary));
        const auto &data = result->step_data<hir::StepKind::PredicateBinary>();
        SIMJIT_ASSERT(data.op == PredicateBinaryOp::And);
        SIMJIT_ASSERT(data.left == left.step_);
        SIMJIT_ASSERT(data.right == right.step_);
    });
}

static void add_binary_identity_peephole_shape_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.add(x, local.i32(0)), local.arg(I32));

        hir::Function *fn = local.build();
        SIMJIT_ASSERT(fn->step_roots.empty());
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        hir::Step *root = fn->li_roots[0];
        SIMJIT_ASSERT(root->is(hir::StepKind::StoreLI));
        const auto &data = root->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(data.what == x.step_);
        SIMJIT_ASSERT(data.all_rows);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::BinaryIdentityPeephole;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.add(x, local.i32(0)), local.arg(I32));

        hir::Step *result = single_stored_step(local.build());
        SIMJIT_ASSERT(result->is(hir::StepKind::ArithBinary));
        const auto &data = result->step_data<hir::StepKind::ArithBinary>();
        SIMJIT_ASSERT(data.op == ArithBinaryOp::Add);
        SIMJIT_ASSERT(data.left == x.step_);
        SIMJIT_ASSERT(data.right->is(hir::StepKind::Const));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value first = local.xor_(x, x);
        Value second = local.xor_(x, x);

        SIMJIT_ASSERT(first.step_ == second.step_);
        SIMJIT_ASSERT(is_const_zero(first.step_));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F32));
        Value mul_one = local.mul(x, local.f32(1.0f));
        local.store(local.mul(x, local.f32(0.0f)), local.arg(F32));

        SIMJIT_ASSERT(mul_one.step_ == x.step_);
        hir::Step *result = single_stored_step(local.build());
        SIMJIT_ASSERT(result->is(hir::StepKind::ArithBinary));
        SIMJIT_ASSERT(result->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::Mul);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Predicate p = local.load_predicate(local.arg(I1));

        SIMJIT_ASSERT(local.and_(p, p).step_ == p.step_);
        SIMJIT_ASSERT(local.andnot(local.false_(), p).step_ == p.step_);
        SIMJIT_ASSERT(is_const_i1(local.xor_(p, p).step_, false));
        SIMJIT_ASSERT(is_const_i1(local.xnor(p, p).step_, true));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));

        SIMJIT_ASSERT(is_const_i1(local.cmp_uge(x, local.i32(0)).step_, true));
        SIMJIT_ASSERT(is_const_i1(local.cmp_ult(x, local.i32(0)).step_, false));
        SIMJIT_ASSERT(is_const_i1(local.cmp_ne(x, x).step_, false));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value chosen = local.load(local.arg(I32));
        Value dead = local.add(local.load(local.arg(I32)), local.i32(17));
        Value cond_input = local.load(local.arg(I32));
        Predicate cond = local.and_(local.cmp_uge(cond_input, local.i32(0)), local.true_());
        local.store(local.select(cond, chosen, dead), local.arg(I32));

        hir::Function *fn = local.build();
        SIMJIT_ASSERT(fn->step_roots.empty());
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        const auto &data = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(data.what == chosen.step_);
        SIMJIT_ASSERT(data.all_rows);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::BinaryIdentityPeephole;
        FunctionBuilder local{ctx};

        Value chosen = local.load(local.arg(I32));
        Value dead = local.add(local.load(local.arg(I32)), local.i32(17));
        Value cond_input = local.load(local.arg(I32));
        Predicate cond = local.and_(local.cmp_uge(cond_input, local.i32(0)), local.true_());
        local.store(local.select(cond, chosen, dead), local.arg(I32));

        hir::Step *selected = single_stored_step(local.build());
        SIMJIT_ASSERT(selected->is(hir::StepKind::Select));
    });
}

static void add_conditional_identity_peephole_shape_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value dead_cond_input = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(dead_cond_input, dead_cond_input);
        local.cond_store(x, cond, local.arg(I32));

        hir::Function *fn = local.build();
        SIMJIT_ASSERT(fn->step_roots.empty());
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        const auto &data = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(data.what == x.step_);
        SIMJIT_ASSERT(data.all_rows);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value idx = local.index(I32);
        Value dead_cond_input = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(dead_cond_input, dead_cond_input);
        local.cond_scatter(x, idx, cond, local.arg(I32));

        hir::Step *root = local.build()->step_roots[0];
        SIMJIT_ASSERT(root->is(hir::StepKind::Scatter));
        SIMJIT_ASSERT(root->step_data<hir::StepKind::Scatter>().cond == nullptr);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I64));
        Value dead_cond_input = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(dead_cond_input, dead_cond_input);
        local.sum_if(x, cond, local.arg(I64));

        hir::Step *root = local.build()->step_roots[0];
        SIMJIT_ASSERT(root->is(hir::StepKind::AccArithBinary));
        SIMJIT_ASSERT(root->step_data<hir::StepKind::AccArithBinary>().cond == nullptr);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::ConstantConditionPeephole;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.cond_store(x, local.true_(), local.arg(I32));

        hir::Step *root = local.build()->step_roots[0];
        SIMJIT_ASSERT(root->is(hir::StepKind::Store));
        SIMJIT_ASSERT(is_const_i1(root->step_data<hir::StepKind::Store>().cond, true));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Value chosen = local.load(local.arg(I32));
        Value dead = local.add(local.load(local.arg(I32)), local.i32(5));
        Value left_input = local.load(local.arg(I32));
        Value right_input = local.load(local.arg(I32));
        Predicate cond = local.or_(local.cmp_ult(left_input, local.i32(0)), local.cmp_eq(right_input, right_input));
        local.cond_store(local.select(cond, chosen, dead), cond, local.arg(I32));

        hir::Function *fn = local.build();
        SIMJIT_ASSERT(fn->step_roots.empty());
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        const auto &data = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(data.what == chosen.step_);
        SIMJIT_ASSERT(data.all_rows);
    });
}

static Value add_f64_constants(FunctionBuilder &b, Value expr, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        expr = b.add(expr, b.f64((double)i + 1.0));
    }
    return expr;
}

static void add_vectorizer_heuristic_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.input_arg(I8);
        Value y = local.input_arg(I8);
        local.store(local.mul(x, y), local.arg(I8));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.input_arg(I8);
        Value y = local.input_arg(I8);
        local.store(local.mul(x, y), local.arg(I8));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x8 = local.input_arg(I8);
        Value x16 = local.input_arg(I16);
        local.store(local.lzcnt(x8), local.arg(I8));
        local.store(local.lzcnt(x16), local.arg(I16));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x8 = local.input_arg(I8);
        Value x16 = local.input_arg(I16);
        local.store(local.lzcnt(x8), local.arg(I8));
        local.store(local.lzcnt(x16), local.arg(I16));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.input_arg(I8);
        Value amount = local.and_(local.input_arg(I8), local.i8(7));
        local.store(local.sll(x, amount), local.arg(I8));
        local.store(local.srl(x, amount), local.arg(I8));
        local.store(local.sra(x, amount), local.arg(I8));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.input_arg(I8);
        Value amount = local.and_(local.input_arg(I8), local.i8(7));
        local.store(local.sll(x, amount), local.arg(I8));
        local.store(local.srl(x, amount), local.arg(I8));
        local.store(local.sra(x, amount), local.arg(I8));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        local.store(local.add(x, local.f64(1.0)), local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 32);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::ProactiveUnroll;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        local.store(local.add(x, local.f64(1.0)), local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 8);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::ProactiveUnroll;
        FunctionBuilder local{ctx};

        local.store(local.add(local.load(local.arg(F64)), local.f64(1.0)), local.arg(F64));
        local.store(local.add(local.load(local.arg(I32)), local.i32(1)), local.arg(I32));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
        SIMJIT_ASSERT(result.value()->loop_width == 16);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        ctx.transformations = CodeTransformations::Default & ~CodeTransformations::ProactiveUnroll;
        FunctionBuilder local{ctx};

        local.store(local.sext(local.input_arg(I8), I32), local.arg(I32));
        local.store(local.add(local.load(local.arg(I16)), local.i16(1)), local.arg(I16));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(result);
        const auto &roots = result.value()->roots;
        SIMJIT_ASSERT(roots.size() == 5);
        for (size_t i = 0; i < 4; ++i) {
            SIMJIT_ASSERT(roots[i].logical_root_idx == 0);
            SIMJIT_ASSERT(roots[i].block.width == 4);
            SIMJIT_ASSERT(roots[i].block.idx == i);
            SIMJIT_ASSERT(roots[i].unroll_coef == 0);
        }
        SIMJIT_ASSERT(roots[4].logical_root_idx == 1);
        SIMJIT_ASSERT(roots[4].block.width == 8);
        SIMJIT_ASSERT(roots[4].block.idx == 0);
        SIMJIT_ASSERT(roots[4].unroll_coef == 1);
        SIMJIT_ASSERT(result.value()->loop_width == 16);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        ctx.transformations =
            CodeTransformations::Default & ~CodeTransformations::ProactiveUnroll & ~CodeTransformations::Unroll;
        FunctionBuilder local{ctx};

        local.store(local.add(local.load(local.arg(F64)), local.f64(1.0)), local.arg(F64));
        local.store(local.add(local.load(local.arg(I32)), local.i32(1)), local.arg(I32));

        auto result = vect::try_hir_to_vect(local.build());
        SIMJIT_ASSERT(!result);
        SIMJIT_ASSERT(result.error().module == ErrorModule::Vectorizer);
        SIMJIT_ASSERT(result.error().kind == ErrorKind::VectorizationFailed);
        SIMJIT_ASSERT(result.error().subkind == ErrorSubKind::RootWidthsMismatch);
    });

    tests.emplace_back([] {
        MemoryArena split_arena;
        CompilationContext split_ctx{split_arena};
        split_ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder split_builder{split_ctx};
        split_builder.sum(split_builder.load(split_builder.arg(F64)), split_builder.arg(F64));
        mir::Function *split = lower_vectorized(split_builder.build());

        MemoryArena shared_arena;
        CompilationContext shared_ctx{shared_arena};
        shared_ctx.arch = Arch::Amd64_AVX512;
        shared_ctx.transformations = CodeTransformations::Default & ~CodeTransformations::AccSplit;
        FunctionBuilder shared_builder{shared_ctx};
        shared_builder.sum(shared_builder.load(shared_builder.arg(F64)), shared_builder.arg(F64));
        mir::Function *shared = lower_vectorized(shared_builder.build());

        SIMJIT_ASSERT(split->loop_width == shared->loop_width);
        SIMJIT_ASSERT(split->accs.agg_count > shared->accs.agg_count);
        SIMJIT_ASSERT(shared->accs.agg_count == 2);
    });

    tests.emplace_back([] {
        MemoryArena split_arena;
        CompilationContext split_ctx{split_arena};
        split_ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder split_builder{split_ctx};
        split_builder.sum(split_builder.load(split_builder.arg(I64)), split_builder.arg(I128));
        mir::Function *split = lower_vectorized(split_builder.build());

        MemoryArena shared_arena;
        CompilationContext shared_ctx{shared_arena};
        shared_ctx.arch = Arch::Amd64_AVX512;
        shared_ctx.transformations = CodeTransformations::Default & ~CodeTransformations::AccSplit;
        FunctionBuilder shared_builder{shared_ctx};
        shared_builder.sum(shared_builder.load(shared_builder.arg(I64)), shared_builder.arg(I128));
        mir::Function *shared = lower_vectorized(shared_builder.build());

        SIMJIT_ASSERT(split->loop_width == shared->loop_width);
        SIMJIT_ASSERT(split->accs.agg_count > shared->accs.agg_count);
        SIMJIT_ASSERT(shared->accs.agg_count == 4);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value left = local.load(local.arg(F64));
        Value right = local.load(local.arg(F64));
        local.store(local.max(left, right), local.arg(F64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_max_pd") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_mov_pd(_mm512_max_pd") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_max_pd(") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        local.max_agg(local.load(local.arg(F64)), local.arg(F64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_max_pd") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_mov_pd(_mm512_max_pd") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_max_pd(") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Value z = local.load(local.arg(I32));
        Predicate inner = local.and_(local.cmp_gt(y, local.i32(10)), local.cmp_eq(z, local.i32(0)));
        local.store(local.and_(local.cmp_lt(x, local.i32(0)), inner), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_mask_cmp_epi32_mask(,") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cmp_epi32_mask(,") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_mask_cmp_epi32_mask(x") != std::string::npos ||
                      cpp.find("_mm512_mask_cmp_epi32_mask(x") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Value z = local.load(local.arg(I32));
        Predicate left = local.and_(local.cmp_gt(x, local.i32(0)), local.cmp_le(y, local.i32(100)));
        Predicate right = local.cmp_lt(z, local.i32(50));
        local.store(local.and_(left, right), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_mask_cmp_epi32_mask(,") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cmp_epi32_mask(,") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value disc_price = local.load(local.arg(F64));
        Value tax = local.load(local.arg(F64));
        local.store(local.mul(disc_price, local.add(local.f64(1.0), tax)), local.arg(F64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_fmadd_pd") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_add_pd") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mul_pd") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value price = local.load(local.arg(F64));
        Value discount = local.load(local.arg(F64));
        local.store(local.mul(price, local.sub(local.f64(1.0), discount)), local.arg(F64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_fnmadd_pd") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_sub_pd") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mul_pd") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Predicate left = local.cmp_gt(x, local.i32(0));
        Predicate right = local.cmp_le(y, local.i32(100));
        local.store(local.and_(left, right), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_mask_cmp_epi32_mask(,") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cmp_epi32_mask(,") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_mask_cmp_epi32_mask(x") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value shared = local.add(x, local.f64(1.0));
        local.store(local.add(shared, shared), local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 16);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value f64_expr = add_f64_constants(local, local.load(local.arg(F64)), 3);
        local.store(f64_expr, local.arg(F64));
        Value i32_expr = local.add(local.load(local.arg(I32)), local.i32(1));
        local.store(i32_expr, local.arg(I32));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 16);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value expr = add_f64_constants(local, local.load(local.arg(F64)), 10);
        local.store(expr, local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 8);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value expr = add_f64_constants(local, local.load(local.arg(F64)), 9);
        local.sum(expr, local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 16);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value idx = local.load(local.arg(I32));
        Value expr = add_f64_constants(local, local.gather(idx, local.arg(F64)), 8);
        local.sum(expr, local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 8);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value expr = local.div(x, local.f64(2.0));
        expr = add_f64_constants(local, expr, 8);
        local.sum(expr, local.arg(F64));

        auto *mir = lower_vectorized(local.build());
        SIMJIT_ASSERT(mir->loop_width == 8);
    });
}

static void add_float_index_lowering_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        local.store(local.index(F32), local.arg(F32));
        mir::Function *fn = lower_vectorized(local.build());
        bool found = false;
        mir::traverse_steps_postorder_unique(fn->step_id_count, fn->main_loop_roots, [&](mir::Step *step) {
            if (!step->is(mir::StepKind::FloatCast)) { return; }
            SIMJIT_ASSERT(step->dtype.as_vec().elem == VecElemType::F32);
            mir::Step *integer_index = step->step_data<mir::StepKind::FloatCast>().arg;
            SIMJIT_ASSERT(integer_index->dtype.as_vec().elem == VecElemType::I32);
            bool found_vec_index = false;
            mir::traverse_steps_postorder(integer_index, [&](mir::Step *index) {
                if (!index->is(mir::StepKind::VecIndex)) { return; }
                SIMJIT_ASSERT(index->dtype.as_vec().elem == VecElemType::I32);
                mir::AccId acc = index->step_data<mir::StepKind::VecIndex>().acc;
                SIMJIT_ASSERT(acc.is_special());
                bool found_init = false;
                for (mir::Step *root : fn->prologue_roots) {
                    if (!root->is(mir::StepKind::AccStore)) continue;
                    const auto &store = root->step_data<mir::StepKind::AccStore>();
                    if (store.acc == acc) {
                        SIMJIT_ASSERT(root->dtype == index->dtype);
                        found_init = true;
                    }
                }
                SIMJIT_ASSERT(found_init);
                found_vec_index = true;
            });
            SIMJIT_ASSERT(found_vec_index);
            found = true;
        });
        SIMJIT_ASSERT(found);
    });
}

static void add_small_gather_scatter_index_tests(std::vector<IntegrationTest> &tests) {
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        Argument data = local.arg(I32);
        Value idx = local.input_arg(I8);
        local.store(local.gather(idx, data), local.arg(I32));

        hir::Function *fn = local.build();
        hir::Step *gather = single_stored_step(fn);
        SIMJIT_ASSERT(gather->is(hir::StepKind::Gather));
        hir::Step *cast = gather->step_data<hir::StepKind::Gather>().idx;
        SIMJIT_ASSERT(cast->is(hir::StepKind::IntCast));
        SIMJIT_ASSERT(cast->dtype == I32);
        const hir::IntCastData &cast_data = cast->step_data<hir::StepKind::IntCast>();
        SIMJIT_ASSERT(cast_data.kind == IntCastKind::Zext);
        SIMJIT_ASSERT(cast_data.arg->dtype == I8);
        SIMJIT_ASSERT(cast_data.arg->is(hir::StepKind::Load));
        ArgumentIdx idx_arg = cast_data.arg->step_data<hir::StepKind::Load>().idx;
        SIMJIT_ASSERT(bool(fn->argument_usage[idx_arg] & hir::ArgumentUsage::BoundedIndex));
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        FunctionBuilder local{ctx};

        local.scatter(local.input_arg(I32), local.input_arg(I16), local.arg(I32));

        hir::Function *fn = local.build();
        SIMJIT_ASSERT(fn->step_roots.size() == 1);
        hir::Step *scatter = fn->step_roots[0];
        SIMJIT_ASSERT(scatter->is(hir::StepKind::Scatter));
        hir::Step *cast = scatter->step_data<hir::StepKind::Scatter>().idx;
        SIMJIT_ASSERT(cast->is(hir::StepKind::IntCast));
        SIMJIT_ASSERT(cast->dtype == I32);
        const hir::IntCastData &cast_data = cast->step_data<hir::StepKind::IntCast>();
        SIMJIT_ASSERT(cast_data.kind == IntCastKind::Zext);
        SIMJIT_ASSERT(cast_data.arg->dtype == I16);
        SIMJIT_ASSERT(cast_data.arg->is(hir::StepKind::Load));
        ArgumentIdx idx_arg = cast_data.arg->step_data<hir::StepKind::Load>().idx;
        SIMJIT_ASSERT(bool(fn->argument_usage[idx_arg] & hir::ArgumentUsage::BoundedIndex));
    });
}

#if SIMJIT_LLVM_BACKEND
static void build_mixed_type_index_case(FunctionBuilder &b) {
    Argument src_const = b.arg(I32);
    Argument scatter_dst = b.arg(I32);
    Argument gather32_src = b.arg(F64);
    Argument gather64_src = b.arg(F64);
    Argument count32_dst = b.arg(I64);
    Argument count64_dst = b.arg(I64);

    Value idx32 = b.index(I32);
    Value idx64 = b.index(I64);
    b.cond_scatter(b.load_splat(src_const), idx32, b.true_(), scatter_dst);

    Value gathered32_bits = b.bitcast(b.gather(idx32, gather32_src), I64);
    Value gathered64_bits = b.bitcast(b.gather(idx64, gather64_src), I64);
    b.countif(b.cmp_ugt(gathered32_bits, b.i64(0)), count32_dst);
    b.countif(b.cmp_ugt(gathered64_bits, b.i64(0)), count64_dst);
}

static void build_mixed_index_store_cast_case(FunctionBuilder &b) {
    Argument dst_i32 = b.arg(I32);
    Argument dst_f64 = b.arg(F64);
    Argument dst_i64_from_i32 = b.arg(I64);
    Argument dst_i64 = b.arg(I64);

    Value idx32 = b.index(I32);
    b.store(idx32, dst_i32);
    b.store(b.float_cast(idx32, F64, true), dst_f64);
    b.store(b.zext(idx32, I64), dst_i64_from_i32);
    b.store(b.index(I64), dst_i64);
}
#endif

static void add_llvm_emitter_format_tests(std::vector<IntegrationTest> &tests) {
#if SIMJIT_LLVM_BACKEND
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value mag = local.abs(x);
        local.store(local.select(local.isnan(mag), local.f64(1.0), mag), local.arg(F64));

        std::string llvm = emit_llvm_ir(lower_vectorized(local.build()));
        SIMJIT_ASSERT(llvm.find("@llvm.fabs.v2f64") != std::string::npos);
        SIMJIT_ASSERT(llvm.find("@llvm.is.fpclass.v2f64") != std::string::npos);
        SIMJIT_ASSERT(llvm.find(" fast") == std::string::npos);
    });
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        build_mixed_type_index_case(local);

        std::string llvm = emit_llvm_ir(lower_vectorized(local.build()));
        SIMJIT_ASSERT(count_substrings(llvm, "store <8 x i32> bitcast (<32 x i8>") == 1);
        SIMJIT_ASSERT(count_substrings(llvm, "store <8 x i64> bitcast (<64 x i8>") == 1);
        SIMJIT_ASSERT(llvm.find("store <8 x i64> bitcast (<32 x i8>") == std::string::npos);
        SIMJIT_ASSERT(llvm.find("store <8 x i32> bitcast (<64 x i8>") == std::string::npos);
    });
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        build_mixed_index_store_cast_case(local);

        std::string llvm = emit_llvm_ir(lower_vectorized(local.build()));
        SIMJIT_ASSERT(count_substrings(llvm, "store <4 x i32> bitcast (<16 x i8>") == 1);
        SIMJIT_ASSERT(count_substrings(llvm, "store <2 x i64> bitcast (<16 x i8>") == 2);
    });
#else
    (void)tests;
#endif
}

static void add_cpp_emitter_format_tests(std::vector<IntegrationTest> &tests) {
#if SIMJIT_CPP_BACKEND
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value idx = local.input_arg(I32);
        local.store(local.gather(idx, local.arg(I32)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("const int32_t gather_values_") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vgetq_lane_s32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vld1q_s32(gather_values_") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        local.store(local.cmp_lt(local.input_arg(I32), local.i32(0)), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(cpp.find("\n((uint64_t *)") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("\n        ((uint64_t *)") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value f32 = local.load(local.arg(F32));
        Value f64 = local.load(local.arg(F64));
        local.store(local.bitcast(local.not_(f32), I32), local.arg(I32));
        local.store(local.bitcast(local.not_(f64), I64), local.arg(I64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("vreinterpretq_f32_u8(vmvnq_u8(vreinterpretq_u8_f32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vreinterpretq_f64_u8(vmvnq_u8(vreinterpretq_u8_f64") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("simjit_arm_not_f32") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("simjit_arm_not_f64") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.cmp_lt(x, local.i32(0)), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(cpp.find("mask_shift_writer_acc_") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("((uint64_t *)") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("mask_store_values") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value selected = local.select(local.cmp_gt(x, local.i32(0)), local.i32(1), local.i32(0));
        local.store(selected, local.arg(I32));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(cpp.find("arg1[i] = (arg0[i] > 0)") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("? 1 : 0") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value selected = local.select(local.cmp_gt(x, local.i32(0)), local.i64(0), local.i64(1));
        local.store(selected, local.arg(I64));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(cpp.find("arg1[i] = !(arg0[i] > 0)") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("? 0 : 1") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.sll(x, local.i32(3)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(cpp.find("arg1[i] = (uint32_t)arg0[i] << 3") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("((uint32_t)(((uint32_t)") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.add(x, local.i32(1)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(
            cpp.find("void expr(size_t nelems, const int32_t * __restrict arg0, int32_t * __restrict arg1)") !=
            std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.add(x, local.i32(1)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("int32x4_t") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vld1q_s32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vaddq_s32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vst1q_s32") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.i32(1), local.i32(0)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("vceqq_s32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("vbslq_s32") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.zext(x, I64), local.arg(I64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("vmovl_u32") != std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.add(x, local.i32(1)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_scalar(local.build()));
        SIMJIT_ASSERT(cpp.find("arg0[i] + 1") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("int32x4_t") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Argument src = local.arg(I32);
        Value x = local.load(src);
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.add(x, local.i32(1)), local.i32(0)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_add_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512_YMM;
        FunctionBuilder local{ctx};

        Argument src = local.arg(I32);
        Value x = local.load(src);
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.add(x, local.i32(1)), local.i32(0)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_maskz_add_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_maskz_mov_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.cmp_eq(x, local.i32(0)), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_testn_epi32_mask") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_cmpeq_epi32_mask") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        local.store(local.bit_test(x, y), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_test_epi32_mask") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_cmpneq_epi32_mask") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Predicate mask = local.load_predicate(local.arg(I1));
        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        local.store(local.and_(mask, local.bit_testn(x, y)), local.arg(I1));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm256_mask_testn_epi32_mask") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_cmpeq_epi32_mask") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_kand_mask") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F32));
        Predicate cond = local.cmp_gt(x, local.f32(0.0f));
        local.store(local.select(cond, local.round_down(x), local.f32(0.0f)), local.arg(F32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_roundscale_ps") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_ps") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_roundscale_ps") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value y = local.load(local.arg(F64));
        Predicate cond = local.cmp_gt(x, local.f64(0.0));
        local.store(local.select(cond, local.round_toward_zero(x), y), local.arg(F64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_roundscale_pd") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_pd") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_roundscale_pd") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.cond_store(local.trunc(x, I16), cond, local.arg(I16), LoadStoreKind::Aligned);

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cvtepi32_storeu_epi16") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_cvtepi32_epi16") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.zext(x, I64), local.i64(0)), local.arg(I64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_cvtepu32_epi64") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi64") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I64));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.sext(x, I64), y), local.arg(I64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cvtepi32_epi64") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi64") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I16));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.trunc(x, I16), y), local.arg(I16));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cvtepi32_epi16") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi16") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_cvtepi32_epi16") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value truthy = local.zext(x, I64);
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, truthy, local.i64(0)), local.arg(I64));
        local.store(truthy, local.arg(I64));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_cvtepu32_epi64") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi64") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_cvtepu32_epi64") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.trunc(x, I16), local.arg(I16), LoadStoreKind::Aligned);

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cvtepi32_storeu_epi16") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_cvtepi32_epi16") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm256_store") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        local.store(local.trunc(x, I16), local.arg(I16), LoadStoreKind::Unaligned);

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cvtepi32_storeu_epi16") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_cvtepi32_epi16") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.cond_store(local.trunc(x, I16), cond, local.arg(I16));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_cvtepi32_storeu_epi16") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_cvtepi32_epi16") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_gt(x, local.i32(0));
        local.sum_if(x, cond, local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_add_epi32(acc") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.sll(x, local.i32(3)), local.i32(0)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_slli_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, y, local.i32(0)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_loadu_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.i32(-1), local.i32(0)), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_movm_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.add(x, local.i32(1)), y), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_add_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi32") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_add_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.sll(x, local.i32(3)), y), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_slli_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, y, x), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_loadu_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi32") == std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_loadu_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Argument table = local.arg(I32);
        Value idx = local.load(local.arg(I32));
        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, local.gather(idx, table), y), local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_mask_i32gather_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value truthy = local.add(x, local.i32(1));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, truthy, local.i32(0)), local.arg(I32));
        local.store(truthy, local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_add_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_mov_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_maskz_add_epi32") == std::string::npos);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I32));
        Value y = local.load(local.arg(I32));
        Value truthy = local.add(x, local.i32(1));
        Predicate cond = local.cmp_eq(x, local.i32(0));
        local.store(local.select(cond, truthy, y), local.arg(I32));
        local.store(truthy, local.arg(I32));

        std::string cpp = emit_cpp_source(lower_vectorized(local.build()));
        SIMJIT_ASSERT(cpp.find("_mm512_add_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_blend_epi32") != std::string::npos);
        SIMJIT_ASSERT(cpp.find("_mm512_mask_add_epi32") == std::string::npos);
    });

#else
    (void)tests;
#endif
}

static void add_asmjit_x86_peephole_tests(std::vector<IntegrationTest> &tests) {
#if SIMJIT_ASMJIT_BACKEND_X86
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value y = local.load(local.arg(F64));
        Value z = local.load(local.arg(F64));
        local.store(local.sub(local.mul(x, y), z), local.arg(F64));

        AsmjitCompileResult result{};
        compile_asmjit(lower_scalar(local.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        bool saw_fma = false;
        bool saw_separate_arithmetic = false;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            saw_fma |= line.find("vfmsub213sd") != std::string_view::npos;
            saw_separate_arithmetic |=
                line.find("vmulsd") != std::string_view::npos || line.find("vsubsd") != std::string_view::npos;
            pos = end + 1;
        }

        SIMJIT_ASSERT(saw_fma);
        SIMJIT_ASSERT(!saw_separate_arithmetic);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value left = local.load(local.arg(F64));
        Value right = local.load(local.arg(F64));
        Predicate cond = local.load_predicate(local.arg(I1));
        local.store(local.select(cond, local.max(left, right), left), local.arg(F64));

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(local.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        bool saw_masked_max = false;
        bool saw_masked_mov_repair = false;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            saw_masked_max |=
                line.find("vmaxpd") != std::string_view::npos && line.find("{k") != std::string_view::npos;
            saw_masked_mov_repair |=
                line.find("vmovapd zmm") != std::string_view::npos && line.find("{k") != std::string_view::npos;
            pos = end + 1;
        }

        SIMJIT_ASSERT(saw_masked_max);
        SIMJIT_ASSERT(!saw_masked_mov_repair);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value y = local.load(local.arg(F64));
        local.sum(local.mul(x, y), local.arg(F64));
        local.sum(local.mul(x, x), local.arg(F64));
        local.sum(local.mul(y, y), local.arg(F64));

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(local.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        size_t fma_acc_updates = 0;
        bool saw_old_fma_form = false;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            if (line.find("vfmadd231pd") != std::string_view::npos) { ++fma_acc_updates; }
            saw_old_fma_form |= line.find("vfmadd213pd") != std::string_view::npos;
            pos = end + 1;
        }

        SIMJIT_ASSERT(fma_acc_updates >= 3);
        SIMJIT_ASSERT(!saw_old_fma_form);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        // This fuzzer case lowers the scalar predicate xor reduction into eight
        // two-lane F64 compare chunks inside a 16-lane AVX512 loop. Those F64
        // splats are XMM values, not ZMM values.
        deserialize(R"SIMJIT(
(func
  (args
    (arg 0 i1)
    (arg 1 f64)
    (arg 2 i1)
    (arg 3 i32))
  (accs
    (acc 0 i1 (arg 0) (step 6))
    (acc 1 i1 (arg 2) (step 11)))
  (steps
    (step 0 const i32 "0x0")
    (step 1 cmp i1 eq (step 0) (step 0) t)
    (step 2 const i1 "0x0")
    (step 3 predicate-binary i1 andnot (step 2) (step 2))
    (step 4 predicate-binary i1 andnot (step 1) (step 3))
    (step 5 predicate-not i1 (step 4))
    (step 6 acc-predicate-bin i1 or (step 5) (acc 0))
    (step 7 load-splat f64 (arg 1))
    (step 8 const f64 "0x4024000000000000")
    (step 9 cmp i1 lt (step 7) (step 8))
    (step 10 predicate-not i1 (step 9))
    (step 11 acc-predicate-bin i1 xor (step 10) (acc 1))
    (step 12 store i32 (step 0) (arg 3) unaligned))
  (roots (step 6) (step 11) (step 12)))
)SIMJIT",
                    local);

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(local.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        size_t xmm_duplicate_count = 0;
        bool saw_invalid_xmm_broadcast = false;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            if (line.find("vmovddup xmm") != std::string_view::npos) { ++xmm_duplicate_count; }
            saw_invalid_xmm_broadcast |= line.find("vbroadcastsd xmm") != std::string_view::npos;
            pos = end + 1;
        }

        SIMJIT_ASSERT(xmm_duplicate_count >= 2);
        SIMJIT_ASSERT(!saw_invalid_xmm_broadcast);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(I64));
        Value y = local.load(local.arg(I64));
        Value expr = local.mul(x, local.sub(local.i64(10000), y));
        local.store(expr, local.arg(I64));

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(local.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        bool saw_mem_mul = false;
        bool saw_standalone_load = false;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            saw_mem_mul |=
                line.find("vpmullq") != std::string_view::npos && line.find("word ptr") != std::string_view::npos;
            saw_standalone_load |= line.find("vmovdqu64 zmm") != std::string_view::npos &&
                                   line.find(", zmmword ptr") != std::string_view::npos;
            pos = end + 1;
        }

        SIMJIT_ASSERT(saw_mem_mul);
        SIMJIT_ASSERT(!saw_standalone_load);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Amd64_AVX512;
        FunctionBuilder local{ctx};

        Value x = local.load(local.arg(F64));
        Value y = local.load(local.arg(F64));
        Value z = local.load(local.arg(F64));
        Predicate cond1 = local.cmp_gt(local.mul(x, local.sub(local.f64(1.0), y)), local.f64(1000.0));
        Predicate cond2 = local.cmp_lt(z, local.f64(0.05));
        local.store(local.and_(cond1, cond2), local.arg(I1));

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(local.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        auto last_operand = [](std::string_view line) {
            size_t comma = line.rfind(',');
            if (comma == std::string_view::npos) { return std::string_view{}; }
            line.remove_prefix(comma + 1);
            while (!line.empty() && line.front() == ' ') {
                line.remove_prefix(1);
            }
            return line;
        };

        bool saw_fma = false;
        bool saw_mem_cmp = false;
        bool saw_old_lt_cmp = false;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            if (line.find("vcmppd") != std::string_view::npos) {
                std::string_view imm = last_operand(line);
                bool has_mem = line.find("word ptr") != std::string_view::npos;
                saw_mem_cmp |= has_mem && imm == "30";
                saw_old_lt_cmp |= has_mem && imm == "17";
            }
            saw_fma |= line.find("vfnmadd213pd") != std::string_view::npos;
            pos = end + 1;
        }

        SIMJIT_ASSERT(saw_fma);
        SIMJIT_ASSERT(saw_mem_cmp);
        SIMJIT_ASSERT(!saw_old_lt_cmp);
    });
#else
    (void)tests;
#endif
}

static void add_asmjit_a64_interleave_tests(std::vector<IntegrationTest> &tests) {
#if SIMJIT_ASMJIT_BACKEND_ARM
    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder builder{ctx};

        Argument left = builder.arg_interleaved(I64);
        Argument right = builder.arg_interleaved(I64);
        Argument dst = builder.arg_interleaved(I64);
        DeinterleavedPair left_lanes = builder.load2(left);
        DeinterleavedPair right_lanes = builder.load2(right);
        builder.store_interleave(dst, builder.xor_(left_lanes.even, right_lanes.even),
                                 builder.xor_(left_lanes.odd, right_lanes.odd));

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(builder.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        size_t ld2_count = 0;
        size_t pos = 0;
        while ((pos = result.asm_code.find("\nld2 ", pos)) != std::string::npos) {
            ++ld2_count;
            pos += 5;
        }
        // The vector loop is unrolled twice: one ld2 per input and unrolled body.
        SIMJIT_ASSERT(ld2_count == 4);
    });

    tests.emplace_back([] {
        MemoryArena arena;
        CompilationContext ctx{arena};
        ctx.arch = Arch::Arm64_NEON;
        FunctionBuilder builder{ctx};

        Argument dst = builder.arg_interleaved(I64);
        Predicate cond = builder.input_predicate_arg();
        builder.cond_store_interleave(builder.i64(1), builder.i64(2), cond, dst, LoadStoreKind::Unaligned);

        AsmjitCompileResult result{};
        compile_asmjit(lower_vectorized(builder.build()), AsmjitCompileOptions{false, true, nullptr}, result);

        size_t pair_loads = 0;
        size_t pair_stores = 0;
        size_t pos = 0;
        while (pos < result.asm_code.size()) {
            size_t end = result.asm_code.find('\n', pos);
            if (end == std::string::npos) { end = result.asm_code.size(); }
            std::string_view line{result.asm_code.data() + pos, end - pos};
            bool is_load = line.substr(0, 4) == "ld2 ";
            bool is_store = line.substr(0, 4) == "st2 ";
            if (is_load || is_store) {
                SIMJIT_ASSERT(line.find("],") == std::string_view::npos);
                if (is_load) {
                    ++pair_loads;
                } else {
                    ++pair_stores;
                }
            }
            pos = end + 1;
        }
        // A conditional pair store reads the old pair and writes the blended pair
        // through the same address. Neither operation may post-index the cursor.
        SIMJIT_ASSERT(pair_loads != 0);
        SIMJIT_ASSERT(pair_stores == pair_loads);
    });
#else
    (void)tests;
#endif
}

static void interleave_and_i128_shapes() {
    using hir::SpecialOp;

    // Repeated calls share lane steps (CSE), and the carrier keeps its explicit
    // interleaved-half declaration.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg_interleaved(I32);
        DeinterleavedPair first = builder.load2(src);
        DeinterleavedPair second = builder.load2(src);
        SIMJIT_ASSERT(first.even.step_ == second.even.step_);
        SIMJIT_ASSERT(first.odd.step_ == second.odd.step_);
        SIMJIT_ASSERT(first.even.step_ != first.odd.step_);
        builder.store(builder.add(first.even, builder.i32(1)), builder.arg(I32));
        builder.store(second.odd, builder.arg(I32));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->args[src.idx_].dtype == I64 && fn->args[src.idx_].interleaved &&
                      fn->args[src.idx_].interleaved_half_dtype == I32);
        size_t lane_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                if (!step->is(hir::StepKind::LoadDeinterleave)) { return; }
                auto &data = step->step_data<hir::StepKind::LoadDeinterleave>();
                SIMJIT_ASSERT(data.lane_count == 2);
                SIMJIT_ASSERT(data.lane < data.lane_count);
                ++lane_count;
            });
        }
        SIMJIT_ASSERT(lane_count == 2);
    }

    // x86 vectorizes deinterleave through vpermi2var.
    {
        SpecialOp x86_ops = hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512);
        SIMJIT_ASSERT(bool(x86_ops & SpecialOp::SmallDeinterleave));
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        FunctionBuilder builder{context};
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        builder.store(pair.even, builder.arg(I32));
        builder.store(pair.odd, builder.arg(I32));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(!fn->is_scalar_only());
    }

    // i8 lanes require VBMI; hosts without it stage them to scalar while wider lanes stay vectorized.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        context.host_supported_vector_special_ops =
            hir::supported_vector_special_ops_for_arch(Arch::Amd64_AVX512) & ~SpecialOp::SmallDeinterleave;
        FunctionBuilder builder{context};
        DeinterleavedPair i8_pair = builder.load2(builder.arg_interleaved(I8));
        builder.store(i8_pair.even, builder.arg(I8));
        builder.store(i8_pair.odd, builder.arg(I8));
        builder.store(builder.load2(builder.arg_interleaved(I32)).even, builder.arg(I32));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(bool(fn->special_ops & SpecialOp::SmallDeinterleave));
        SIMJIT_ASSERT(fn->is_scalar_only());
        SIMJIT_ASSERT(bool(fn->unsupported_vector_special_ops() & SpecialOp::SmallDeinterleave));
    }

    // A gather fed by a deinterleave lane marks the interleaved input as a bounded index source.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument pairs = builder.arg_interleaved(I32);
        DeinterleavedPair lanes = builder.load2(pairs);
        builder.store(builder.gather(lanes.even, builder.arg(I32)), builder.arg(I32));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(bool(fn->argument_usage[pairs.idx_] & hir::ArgumentUsage::BoundedIndex));
        SIMJIT_ASSERT(fn->args[pairs.idx_].interleaved);
    }

    // The single-lane API produces the same leaves as the pair API (cross-API CSE).
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg_interleaved(I32);
        Value single = builder.load2_1(src);
        DeinterleavedPair pair = builder.load2(src);
        SIMJIT_ASSERT(single.step_ == pair.odd.step_);
        SIMJIT_ASSERT(pair.even.step_ != nullptr);
        builder.store(single, builder.arg(I32));
        hir::Function *fn = builder.build();
        size_t lane_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                if (step->is(hir::StepKind::LoadDeinterleave)) { ++lane_count; }
            });
        }
        SIMJIT_ASSERT(lane_count == 1);
    }
    expect_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.load_deinterleave(builder.arg_interleaved(I32), 2, 2);
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::InvalidConfiguration);
    // N-way interleaving is not implemented yet: the general API is restricted to pairs.
    expect_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.load_deinterleave(builder.arg_interleaved(I32), 3, 0);
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::InvalidConfiguration);

    expect_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.load2(builder.arg(I32));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError);
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument arg = builder.arg(I128);
        builder.mark_arg_interleave(arg, I64);
        DeinterleavedPair pair = builder.load2(arg);
        SIMJIT_ASSERT(pair.even.dtype() == I64 && pair.odd.dtype() == I64);
    }

    // store_interleave: pair operations use explicit declarations, while ordinary
    // carrier accesses remain legal on the same argument.
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument dst = builder.arg_interleaved(I32);
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        builder.store_interleave(dst, pair.even, pair.odd);
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(bool(fn->argument_usage[dst.idx_] & hir::ArgumentUsage::SequentialWrite));
        SIMJIT_ASSERT(fn->args[dst.idx_].interleaved);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument dst = builder.arg_interleaved(I32);
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        Predicate cond = builder.input_predicate_arg();
        builder.cond_store_interleave(pair.even, pair.odd, cond, dst, LoadStoreKind::Aligned);
        hir::Function *fn = builder.build();
        hir::Step *root = fn->step_roots[0];
        SIMJIT_ASSERT(root->is(hir::StepKind::StoreInterleave));
        SIMJIT_ASSERT(root->step_data<hir::StepKind::StoreInterleave>().cond == cond.step_);
        SIMJIT_ASSERT(root->step_data<hir::StepKind::StoreInterleave>().kind == LoadStoreKind::Aligned);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument dst = builder.arg_interleaved(I32);
        DeinterleavedPair pair = builder.load2(builder.arg_interleaved(I32));
        builder.cond_store_interleave(pair.even, pair.odd, builder.true_(), dst);
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->step_roots[0]->step_data<hir::StepKind::StoreInterleave>().cond == nullptr);
    }
    expect_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            builder.store_interleave(builder.arg(I32), builder.i32(0), builder.i32(1));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError);
    expect_simjit_error(
        [&] {
            MemoryArena arena{};
            CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
            FunctionBuilder builder{context};
            Argument dst = builder.arg_interleaved(I64);
            builder.store_interleave(dst, builder.i32(0), builder.i32(1));
        },
        ErrorModule::HIR, ErrorKind::InvalidInput, ErrorSubKind::TypeError);
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument mixed_src = builder.arg_interleaved(I32);
        Argument raw_dst = builder.arg(I64);
        Argument pair_dst = builder.arg_interleaved(I32);
        Value raw = builder.load(mixed_src);
        DeinterleavedPair pair = builder.load2(mixed_src);
        builder.store(raw, raw_dst);
        builder.store_interleave(pair_dst, pair.even, pair.odd);
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->step_roots.size() == 1);
        SIMJIT_ASSERT(fn->step_roots[0]->is(hir::StepKind::StoreInterleave));
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        const auto &copy = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(copy.what == raw.step_);
        SIMJIT_ASSERT(copy.all_rows);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument left = builder.arg(I128);
        Argument right = builder.arg(I128);
        Argument dst = builder.arg(I128);
        Predicate cond = builder.input_predicate_arg();
        builder.cond_store(builder.add(builder.load(left), builder.load(right)), cond, dst, LoadStoreKind::Aligned);
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->args[left.idx_].interleaved && fn->args[left.idx_].interleaved_half_dtype == I64);
        hir::Step *root = fn->step_roots[0];
        SIMJIT_ASSERT(root->is(hir::StepKind::StoreInterleave));
        const auto &store = root->step_data<hir::StepKind::StoreInterleave>();
        SIMJIT_ASSERT(store.cond == cond.step_ && store.kind == LoadStoreKind::Aligned);
        size_t pair_loads = 0;
        size_t i64_adds = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *step_root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(step_root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (step->is(hir::StepKind::LoadDeinterleave)) { ++pair_loads; }
                if (step->is(hir::StepKind::ArithBinary) && step->dtype == I64) { ++i64_adds; }
            });
        }
        SIMJIT_ASSERT(pair_loads == 4);
        SIMJIT_ASSERT(i64_adds == 3);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument left = builder.arg(I128);
        Argument right = builder.arg(I128);
        builder.store(builder.umod(builder.load(left), builder.load(right)), builder.arg(I128));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->is_scalar_only());
        size_t i128_div_words = 0;
        hir::Step *first_word = nullptr;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        hir::traverse_steps_postorder_unique(fn->step_roots[0], traversal_state, [&](hir::Step *step) {
            SIMJIT_ASSERT(step->dtype != I128);
            if (!step->is(hir::StepKind::I128Div)) { return; }
            ++i128_div_words;
            SIMJIT_ASSERT(step->dtype == I64);
            SIMJIT_ASSERT(step->step_data<hir::StepKind::I128Div>().op == ArithBinaryOp::UMod);
            if (first_word == nullptr) {
                first_word = step;
            } else {
                SIMJIT_ASSERT(step->step_data<hir::StepKind::I128Div>().partner == first_word);
            }
        });
        SIMJIT_ASSERT(i128_div_words == 2);
        mir::Function *mir_fn = lower_scalar(fn);
        size_t mir_i128_div_words = 0;
        std::vector<uint8_t> mir_traversal_state(mir_fn->step_id_count, 0);
        for (mir::Step *root : mir_fn->remainder_roots) {
            mir::traverse_steps_postorder_unique(root, mir_traversal_state, [&](mir::Step *step) {
                if (step->is(mir::StepKind::I128Div)) { ++mir_i128_div_words; }
            });
        }
        SIMJIT_ASSERT(mir_i128_div_words == 2);
#if SIMJIT_LLVM_BACKEND
        SIMJIT_ASSERT(emit_llvm_ir(mir_fn).find("urem i128") != std::string::npos);
#endif
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.store(builder.udiv(builder.input_arg(I128), builder.con(7, I128)), builder.arg(I128));
        SIMJIT_ASSERT(builder.build()->is_scalar_only());
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::I128Rewrite,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.store(builder.div(builder.input_arg(I128), builder.input_arg(I128)), builder.arg(I128));
        expect_simjit_error([&] { (void)builder.build(); }, ErrorModule::HIR, ErrorKind::Unsupported,
                            ErrorSubKind::UnsupportedFeature);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Value value = builder.input_arg(I128);
        Predicate cond = builder.input_predicate_arg();
        builder.min_agg(value, builder.arg(I128));
        builder.umax_agg_if(value, cond, builder.arg(I128));
        builder.andnot_agg(value, builder.arg(I128));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->step_roots.size() == 3);
        for (hir::Step *root : fn->step_roots) {
            SIMJIT_ASSERT(root->is(hir::StepKind::AccI128));
            const auto &agg = root->step_data<hir::StepKind::AccI128>();
            SIMJIT_ASSERT(agg.low->dtype == I64 && agg.high->dtype == I64);
        }
        const auto &conditional = fn->step_roots[1]->step_data<hir::StepKind::AccI128>();
        SIMJIT_ASSERT(conditional.cond == cond.step_);
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->is(hir::StepKind::AccI128) || step->dtype != I128);
            });
        }
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::I128Rewrite,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.min_agg(builder.input_arg(I128), builder.arg(I128));
        expect_simjit_error([&] { (void)builder.build(); }, ErrorModule::HIR, ErrorKind::Unsupported,
                            ErrorSubKind::UnsupportedFeature);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.sum(builder.input_arg(I8), builder.arg(I16));
        builder.sum(builder.input_arg(I16), builder.arg(I32));
        builder.sum(builder.input_arg(I32), builder.arg(I64));
        Value i64 = builder.input_arg(I64);
        builder.sum(i64, builder.arg(I128));

        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->step_roots.size() == 4);
        for (size_t i = 0; i < 3; ++i) {
            const auto &sum = fn->step_roots[i]->step_data<hir::StepKind::AccArithBinary>();
            SIMJIT_ASSERT(sum.arg->is(hir::StepKind::IntCast) &&
                          sum.arg->step_data<hir::StepKind::IntCast>().kind == IntCastKind::Sext);
        }
        const auto &i128_sum = fn->step_roots[3]->step_data<hir::StepKind::AccI128>();
        SIMJIT_ASSERT(i128_sum.low == i64.step_);
        SIMJIT_ASSERT(i128_sum.high->is(hir::StepKind::ArithBinary) &&
                      i128_sum.high->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::ShiftRightArith);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::SumAutoSext,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        expect_simjit_error([&] { builder.sum(builder.input_arg(I32), builder.arg(I64)); }, ErrorModule::HIR,
                            ErrorKind::Unsupported, ErrorSubKind::UnsupportedFeature);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::SumAutoSext,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        builder.sum(builder.sext(builder.input_arg(I32), I64), builder.arg(I64));
        SIMJIT_ASSERT(builder.build()->step_roots[0]->is(hir::StepKind::AccArithBinary));
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        builder.store(builder.rotl(builder.load(src), builder.con(64, I128)), builder.arg(I128));
        hir::Function *fn = builder.build();
        size_t arith_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (step->is(hir::StepKind::ArithBinary)) { ++arith_count; }
            });
        }
        SIMJIT_ASSERT(arith_count == 0);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        Argument count = builder.arg(I128);
        builder.store(builder.sll(builder.load(src), builder.load(count)), builder.arg(I128));
        hir::Function *fn = builder.build();
        size_t i64_funnels = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (step->is(hir::StepKind::FunnelShift)) { ++i64_funnels; }
            });
        }
        SIMJIT_ASSERT(i64_funnels == 1);
        SIMJIT_ASSERT(bool(fn->special_ops & SpecialOp::FunnelShift));
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument left = builder.arg(I128);
        Argument right = builder.arg(I128);
        builder.store(builder.mul(builder.load(left), builder.load(right)), builder.arg(I128));
        hir::Function *fn = builder.build();
        size_t mul32_count = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (step->is(hir::StepKind::ArithBinary) &&
                    step->step_data<hir::StepKind::ArithBinary>().op == ArithBinaryOp::Mul64ZE) {
                    ++mul32_count;
                }
            });
        }
        SIMJIT_ASSERT(mul32_count == 10);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        builder.store(builder.float_cast(builder.load(src), F64, true), builder.arg(F64));
        hir::Function *fn = builder.build();
        size_t casts = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (!step->is(hir::StepKind::FloatCast)) { return; }
                const auto &cast = step->step_data<hir::StepKind::FloatCast>();
                SIMJIT_ASSERT(cast.arg->dtype == I64 && step->dtype == F64);
                ++casts;
            });
        }
        SIMJIT_ASSERT(casts == 2);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(F32);
        builder.store(builder.float_cast(builder.load(src), I128), builder.arg(I128));
        hir::Function *fn = builder.build();
        SIMJIT_ASSERT(fn->step_roots[0]->is(hir::StepKind::StoreInterleave));
        size_t casts = 0;
        std::vector<uint8_t> traversal_state(fn->step_id_count, 0);
        for (hir::Step *root : fn->step_roots) {
            hir::traverse_steps_postorder_unique(root, traversal_state, [&](hir::Step *step) {
                SIMJIT_ASSERT(step->dtype != I128);
                if (!step->is(hir::StepKind::FloatCast)) { return; }
                const auto &cast = step->step_data<hir::StepKind::FloatCast>();
                SIMJIT_ASSERT(
                    (cast.arg->dtype == F32 && step->dtype == F64) || (cast.arg->dtype == F64 && step->dtype == F32) ||
                    (cast.arg->dtype == F64 && step->dtype == I64) || (cast.arg->dtype == I64 && step->dtype == F64));
                ++casts;
            });
        }
        SIMJIT_ASSERT(casts == 6);
    }
    {
        MemoryArena arena{};
        CompilationContext context{arena, "expr", CodeTransformations::Default & ~CodeTransformations::I128Rewrite,
                                   Arch::Arm64_NEON};
        FunctionBuilder builder{context};
        Argument src = builder.arg(I128);
        builder.store(builder.float_cast(builder.load(src), F64), builder.arg(F64));
        expect_simjit_error([&] { (void)builder.build(); }, ErrorModule::HIR, ErrorKind::Unsupported,
                            ErrorSubKind::UnsupportedFeature);
    }
}

static void row_count_shapes() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I64);
        b.store(b.sub(b.row_count(I64), b.index(I64)), dst);
        hir::Function *hir = b.build();
        mir::Function *mir = lower_vectorized(hir);
        bool in_prologue = false;
        for (const mir::Step *step : mir->prologue_roots) {
            if (step->is(mir::StepKind::RowCount)) { in_prologue = step->dtype.is_vec(); }
        }
        SIMJIT_ASSERT(in_prologue);
        for (const mir::Step *step : mir->main_loop_roots) {
            SIMJIT_ASSERT(!step->is(mir::StepKind::RowCount));
        }
        bool scalar_row_count_in_remainder = false;
        traverse_steps_postorder_unique(
            mir->step_id_count, std::span<mir::Step *const>{mir->remainder_roots}, [&](mir::Step *step) {
                if (step->is(mir::StepKind::RowCount)) {
                    scalar_row_count_in_remainder = step->dtype.is_scalar() && step->dtype.as_scalar() == I64;
                }
            });
        SIMJIT_ASSERT(scalar_row_count_in_remainder);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I64);
        b.store(b.row_count(I64), dst);
        hir::Function *hir = b.build();
        SIMJIT_ASSERT(hir->step_roots.empty());
        SIMJIT_ASSERT(hir->li_roots.size() == 1);
        const auto &li = hir->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(li.all_rows);
        SIMJIT_ASSERT(li.what->is(hir::StepKind::Numeral));
        mir::Function *mir = mir::hir_to_mir(hir);
        SIMJIT_ASSERT(mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        const auto &all = mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>();
        SIMJIT_ASSERT(all.what->is(mir::StepKind::RowCount));
        SIMJIT_ASSERT(all.dst == dst.idx_);
    }
}

static void store_to_store_li_shapes() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I32);
        b.store(b.i32(7), dst);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty());
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        const auto &li = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(li.all_rows);
        SIMJIT_ASSERT(li.dst == dst.idx_);
        SIMJIT_ASSERT(li.what->is(hir::StepKind::Const));
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(
            mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().what->is(mir::StepKind::Const));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument src = b.arg(I64);
        Argument dst = b.arg(I64);
        b.store(b.load_splat(src), dst);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &li = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(li.all_rows && li.what->is(hir::StepKind::LoadSplat));
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument src = b.arg(I32);
        Argument dst = b.arg(I32);
        b.store(b.load(src), dst);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &li = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(li.all_rows && li.what->is(hir::StepKind::Load));
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I64);
        b.store(b.row_count(I64), dst);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &li = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(li.all_rows && li.what->is(hir::StepKind::Numeral));
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(
            mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().what->is(mir::StepKind::RowCount));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Argument dst = b.arg(I32);
        b.store(b.input_arg(I32), dst);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &li = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(li.all_rows && li.what->is(hir::StepKind::Load));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Value x = b.input_arg(I32);
        b.store(b.add(x, b.i32(1)), b.arg(I32));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.size() == 1 && fn->step_roots[0]->is(hir::StepKind::Store));
        SIMJIT_ASSERT(fn->li_roots.empty());
    }
}

static void store_li_shapes() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.con(42, I32), b.arg(I32));
        b.store(b.add(b.input_arg(I32), b.i32(1)), b.arg(I32));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        SIMJIT_ASSERT(fn->step_roots.size() == 1);
        SIMJIT_ASSERT(fn->li_roots[0]->is(hir::StepKind::StoreLI));
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->is(mir::StepKind::Store1));
        const auto &result = mir->epilogue_roots[0]->step_data<mir::StepKind::Store1>();
        SIMJIT_ASSERT(result.dst == 0);
        SIMJIT_ASSERT(result.arg->is(mir::StepKind::Const));
        SIMJIT_ASSERT(!mir->main_loop_roots.empty());
        for (const mir::Step *step : mir->main_loop_roots) {
            SIMJIT_ASSERT(!step->is(mir::StepKind::Store1));
        }
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1);
        SIMJIT_ASSERT(scalar->epilogue_roots[0]->step_data<mir::StepKind::Store1>().arg->is(mir::StepKind::Const));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load_splat(b.arg(I64)), b.arg(I64));
        hir::Function *fn = b.build();
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::Store1>().arg->is(mir::StepKind::LoadSplat));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.con(0, I32), b.arg(I32), true);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        SIMJIT_ASSERT(fn->li_roots[0]->step_data<hir::StepKind::StoreLI>().all_rows);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().dst == 0);
        SIMJIT_ASSERT(
            mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().what->is(mir::StepKind::Const));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->dtype.as_scalar() == I32);
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1 &&
                      scalar->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.i64(-1), b.arg(I64), true);
        hir::Function *fn = b.build();
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(mir->epilogue_roots[0]
                          ->step_data<mir::StepKind::StoreBroadcast>()
                          .what->step_data<mir::StepKind::Const>()
                          .as_unsigned() == uint64_t(-1));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load_splat(b.arg(I32)), b.arg(I32), true);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        SIMJIT_ASSERT(fn->li_roots[0]->step_data<hir::StepKind::StoreLI>().all_rows);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().dst == 1);
        SIMJIT_ASSERT(
            mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().what->is(mir::StepKind::LoadSplat));
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1 &&
                      scalar->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(
            scalar->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().what->is(mir::StepKind::LoadSplat));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load(b.arg(I32)), b.arg(I32), true);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        SIMJIT_ASSERT(fn->li_roots[0]->step_data<hir::StepKind::StoreLI>().all_rows);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::StoreCopy>().src == 0);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::StoreCopy>().dst == 1);
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1 && scalar->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load(b.arg(I128)), b.arg(I128), true);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        SIMJIT_ASSERT(fn->li_roots[0]->dtype == I128);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->dtype.as_scalar() == I128);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::StoreCopy>().src == 0);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->step_data<mir::StepKind::StoreCopy>().dst == 1);
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1 && scalar->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
        SIMJIT_ASSERT(scalar->epilogue_roots[0]->dtype.as_scalar() == I128);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load_predicate(b.arg(I1)), b.arg(I1), true);
        hir::Function *fn = b.build();
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->dtype.as_scalar() == I1);
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1 && scalar->epilogue_roots[0]->is(mir::StepKind::StoreCopy));
        SIMJIT_ASSERT(scalar->epilogue_roots[0]->dtype.as_scalar() == I1);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.load_predicate_splat(b.arg(I1)), b.arg(I1), true);
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->li_roots.size() == 1);
        SIMJIT_ASSERT(fn->li_roots[0]->step_data<hir::StepKind::StoreLI>().all_rows);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->main_loop_roots.empty() && mir->remainder_roots.empty());
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(mir->epilogue_roots[0]->dtype.as_scalar() == I1);
        SIMJIT_ASSERT(
            mir->epilogue_roots[0]->step_data<mir::StepKind::StoreBroadcast>().what->is(mir::StepKind::LoadSplat));
        mir::Function *scalar = mir::hir_to_mir(fn);
        SIMJIT_ASSERT(scalar->epilogue_roots.size() == 1 &&
                      scalar->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store_li(b.con(0, I32), b.arg(I32), true);
        b.store_li(b.con(7, I64), b.arg(I64));
        hir::Function *fn = b.build();
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 2);
        SIMJIT_ASSERT(mir->epilogue_roots[0]->is(mir::StepKind::StoreBroadcast));
        SIMJIT_ASSERT(mir->epilogue_roots[1]->is(mir::StepKind::Store1));
    }
}

static void const_bool_rewrite_shapes() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.countif(b.false_(), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &zero = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(zero.what->is(hir::StepKind::Const) && zero.what->step_data<hir::StepKind::Const>().is_zero());
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::Store1));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.countif(b.true_(), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &count = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(count.what->is(hir::StepKind::Numeral) &&
                      count.what->step_data<hir::StepKind::Numeral>().kind == NumeralKind::RowCount);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::Store1));
    }
    for (PredicateBinaryOp op : {PredicateBinaryOp::And, PredicateBinaryOp::Or, PredicateBinaryOp::AndNot}) {
        for (bool v : {false, true}) {
            MemoryArena arena{};
            CompilationContext ctx{arena};
            FunctionBuilder b{ctx};
            b.predicate_agg(b.i1(v), op, b.arg(I1));
            hir::Function *fn = b.build();
            SIMJIT_ASSERT(fn->accs.empty());
            SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
            const auto &cv = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
            if (op == PredicateBinaryOp::AndNot) v = !v;
            SIMJIT_ASSERT(cv.what->is(hir::StepKind::Const) &&
                          cv.what->step_data<hir::StepKind::Const>().as_unsigned() == v);
            mir::Function *mir = lower_vectorized(fn);
            SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::Store1));
        }
    }
}

static void const_arith_rewrite_shapes() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.sum_if(b.i64(1), b.false_(), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &zero = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(zero.what->is(hir::StepKind::Const) && zero.what->step_data<hir::StepKind::Const>().is_zero());
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::Store1));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.sum(b.i64(1), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &count = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(count.what->is(hir::StepKind::Numeral) &&
                      count.what->step_data<hir::StepKind::Numeral>().kind == NumeralKind::RowCount);
        mir::Function *mir = lower_vectorized(fn);
        SIMJIT_ASSERT(mir->epilogue_roots.size() == 1 && mir->epilogue_roots[0]->is(mir::StepKind::Store1));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.sum(b.i32(1), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &count = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(count.what->is(hir::StepKind::Numeral) &&
                      count.what->step_data<hir::StepKind::Numeral>().kind == NumeralKind::RowCount);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.sum_if(b.i64(1), b.true_(), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &count = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(count.what->is(hir::StepKind::Numeral) &&
                      count.what->step_data<hir::StepKind::Numeral>().kind == NumeralKind::RowCount);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Value x = b.input_arg(I64);
        b.sum_if(b.i64(1), b.cmp_gt(x, b.i64(0)), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.size() == 1);
        SIMJIT_ASSERT(fn->step_roots.size() == 1 && fn->step_roots[0]->is(hir::StepKind::Countif));
        SIMJIT_ASSERT(fn->step_roots[0]->step_data<hir::StepKind::Countif>().arg->is(hir::StepKind::Compare));
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        Value x = b.input_arg(I32);
        b.sum_if(b.i32(1), b.cmp_gt(x, b.i32(0)), b.arg(I32));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.size() == 1);
        SIMJIT_ASSERT(fn->step_roots.size() == 1 && fn->step_roots[0]->is(hir::StepKind::Countif));
    }
}

static void const_cast_shapes() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store(b.sext(b.i8(-1), I64), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &store = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(store.what->is(hir::StepKind::Const));
        SIMJIT_ASSERT(store.what->step_data<hir::StepKind::Const>().as_signed() == -1);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store(b.zext(b.i8(-1), I64), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &store = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(store.what->is(hir::StepKind::Const));
        SIMJIT_ASSERT(store.what->step_data<hir::StepKind::Const>().as_unsigned() == 255);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.store(b.trunc(b.i64(0x123456789abcdef0), I8), b.arg(I8));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &store = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(store.what->is(hir::StepKind::Const));
        SIMJIT_ASSERT(store.what->step_data<hir::StepKind::Const>().as_unsigned() == 0xf0);
    }
    {
        MemoryArena arena{};
        CompilationContext ctx{arena};
        FunctionBuilder b{ctx};
        b.sum(b.i32(1), b.arg(I64));
        hir::Function *fn = b.build();
        SIMJIT_ASSERT(fn->accs.empty());
        SIMJIT_ASSERT(fn->step_roots.empty() && fn->li_roots.size() == 1);
        const auto &count = fn->li_roots[0]->step_data<hir::StepKind::StoreLI>();
        SIMJIT_ASSERT(count.what->is(hir::StepKind::Numeral) &&
                      count.what->step_data<hir::StepKind::Numeral>().kind == NumeralKind::RowCount);
    }
}

static void runtime_symbol_offsets() {
    {
        MemoryArena arena{};
        CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Amd64_AVX512};
        FunctionBuilder b{ctx};
        Value x = b.load_splat(b.arg(I128));
        Value d = b.load_splat(b.arg(I128));
        b.store(b.div(x, d), b.arg(I128));
        mir::Function *mir = mir::hir_to_mir(b.build());
        AsmjitCompileResult result{};
        compile_asmjit_x86(mir, {}, result);
        SIMJIT_ASSERT(result.runtime_symbols.size() == 1);
        SIMJIT_ASSERT(result.runtime_symbols[0].symbol == RuntimeSymbol::I128Div);
        uint32_t offset = result.runtime_symbols[0].offset;
        SIMJIT_ASSERT(offset + sizeof(void *) <= result.machine_code.size());
        uintptr_t baked = 0;
        std::memcpy(&baked, result.machine_code.data() + offset, sizeof(baked));
        SIMJIT_ASSERT(baked == runtime_symbol_address(RuntimeSymbol::I128Div));
    }
#if SIMJIT_ASMJIT_BACKEND_ARM
    {
        MemoryArena arena{};
        CompilationContext ctx{arena, "expr", CodeTransformations::Default, Arch::Arm64_NEON};
        FunctionBuilder b{ctx};
        Value x = b.load_splat(b.arg(I128));
        Value d = b.load_splat(b.arg(I128));
        b.store(b.div(x, d), b.arg(I128));
        mir::Function *mir = mir::hir_to_mir(b.build());
        AsmjitCompileResult result{};
        compile_asmjit_arm(mir, {}, result);
        SIMJIT_ASSERT(result.runtime_symbols.size() == 1);
        SIMJIT_ASSERT(result.runtime_symbols[0].symbol == RuntimeSymbol::I128Div);
        uint32_t offset = result.runtime_symbols[0].offset;
        SIMJIT_ASSERT(offset + sizeof(void *) <= result.machine_code.size());
        uintptr_t baked = 0;
        std::memcpy(&baked, result.machine_code.data() + offset, sizeof(baked));
        SIMJIT_ASSERT(baked == runtime_symbol_address(RuntimeSymbol::I128Div));
    }
#endif
}

#if SIMJIT_ASMJIT_BACKEND
static void bitmask_roundtrip() {
    using namespace simjit::jit;
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto isnan_func =
        vectorized_function<void(size_t, InputArr<F32>, OutputArr<I1>)>(ctx, "api-rt-isnan", [](FunctionBuilder &b) {
            Value x = b.input_arg(F32);
            Argument dst = b.arg(I1);
            b.store(b.isnan(x), dst);
        });

    auto count_func = vectorized_function<void(size_t, InputArr<I1>, OutputScalar<I64>)>(
        ctx, "api-rt-count-bits", [](FunctionBuilder &b) {
            Predicate x = b.input_predicate_arg();
            Argument dst = b.arg(I64);
            b.countif(x, dst);
        });

    float input[1000];
    for (int i = 0; i < 1000; ++i) {
        input[i] = (i % 2 == 0) ? static_cast<float>(i) : std::numeric_limits<float>::quiet_NaN();
    }

    uint8_t bits[(1000 + 7) / 8] = {};
    isnan_func(1000, input, reinterpret_cast<Bitmask *>(bits));

    int64_t count = 0;
    count_func(1000, reinterpret_cast<Bitmask *>(bits), &count);
    SIMJIT_ASSERT(count == 500);
}

static void transform_and_aggregate() {
    using namespace simjit::jit;
    JitContext ctx{};
    ctx.set_policy(CompilePolicy::Scalar);

    auto func = vectorized_function<void(size_t, InputArr<I32>, OutputArr<I32>, OutputScalar<I64>, OutputScalar<I32>,
                                         OutputScalar<I32>)>(ctx, "api-rt-transform-aggregate", [](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        Argument transformed_out = b.arg(I32);
        Argument sum_out = b.arg(I64);
        Argument min_out = b.arg(I32);
        Argument max_out = b.arg(I32);

        Predicate cond = b.cmp_gt(x, b.i32(100));
        Value transformed = b.select(cond, b.add(b.mul(x, b.i32(3)), b.i32(10)), b.sub(b.mul(x, b.i32(2)), b.i32(5)));

        b.store(transformed, transformed_out);
        b.sum_if(b.sext(transformed, I64), b.cmp_gt(transformed, b.i32(50)), sum_out);
        b.min_agg(transformed, min_out);
        b.max_agg_if(transformed, b.cmp_lt(transformed, b.i32(200)), max_out);
    });

    constexpr int N = 1000;
    int32_t input[N];
    int32_t transformed[N] = {};
    int64_t sum = 0;
    int32_t min_value = 0;
    int32_t max_value = 0;

    for (int i = 0; i < N; ++i) {
        input[i] = i;
    }

    func(N, input, transformed, &sum, &min_value, &max_value);

    int64_t expected_sum = 0;
    int32_t expected_min = std::numeric_limits<int32_t>::max();
    int32_t expected_max = std::numeric_limits<int32_t>::min();
    for (int i = 0; i < N; ++i) {
        int32_t expected = input[i] > 100 ? input[i] * 3 + 10 : input[i] * 2 - 5;
        SIMJIT_ASSERT(transformed[i] == expected);
        if (expected > 50) { expected_sum += expected; }
        if (expected < expected_min) { expected_min = expected; }
        if (expected < 200 && expected > expected_max) { expected_max = expected; }
    }

    SIMJIT_ASSERT(sum == expected_sum);
    SIMJIT_ASSERT(min_value == expected_min);
    SIMJIT_ASSERT(max_value == expected_max);
}
#endif

static std::vector<IntegrationTest> make_integration_tests() {
    std::vector<IntegrationTest> tests;
    add_argument_usage_tests(tests);
    add_pack_tests(tests);
    add_checked_op_shape_tests(tests);
    add_fast_mul_overflow_tests(tests);
    add_commutative_cse_tests(tests);
    add_i128_hir_peephole_shape_tests(tests);
    add_const_div_quotient_cache_tests(tests);
    add_logical_peephole_shape_tests(tests);
    add_binary_identity_peephole_shape_tests(tests);
    add_conditional_identity_peephole_shape_tests(tests);
    add_vectorizer_heuristic_tests(tests);
    add_float_index_lowering_tests(tests);
    add_small_gather_scatter_index_tests(tests);
    add_llvm_emitter_format_tests(tests);
#if SIMJIT_LLVM_BACKEND
    add_llvm_session_execution_tests(tests);
#endif
    add_cpp_emitter_format_tests(tests);
    add_asmjit_x86_peephole_tests(tests);
    add_asmjit_a64_interleave_tests(tests);
    tests.emplace_back(interleave_and_i128_shapes);
    tests.emplace_back(row_count_shapes);
    tests.emplace_back(store_li_shapes);
    tests.emplace_back(store_to_store_li_shapes);
    tests.emplace_back(const_bool_rewrite_shapes);
    tests.emplace_back(const_arith_rewrite_shapes);
    tests.emplace_back(const_cast_shapes);
    tests.emplace_back(runtime_symbol_offsets);
#if SIMJIT_ASMJIT_BACKEND
    tests.emplace_back(bitmask_roundtrip);
    tests.emplace_back(transform_and_aggregate);
#endif
    return tests;
}

int main() {
    std::vector<IntegrationTest> tests = make_integration_tests();
    size_t failures = 0;
    for (size_t i = 0; i < tests.size(); ++i) {
        try {
            tests[i]();
        } catch (const std::exception &e) {
            std::fprintf(stderr, "integration test %zu failed: %s\n", i, e.what());
            ++failures;
        } catch (...) {
            std::fprintf(stderr, "integration test %zu failed with an unknown exception\n", i);
            ++failures;
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "%zu of %zu integration tests failed\n", failures, tests.size());
        return 1;
    }
    std::printf("All %zu integration tests passed\n", tests.size());
    return 0;
}
