// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "test.h"

using namespace simjit;
using namespace simjit::types;
static void add_binary_identity_peephole_runtime_tests(std::vector<Test> &tests) {
    tests.push_back(Test{[](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        b.store(b.add(b.mul(x, b.i32(1)), b.mul(x, b.i32(0))), b.arg(I32));
    }});

    tests.push_back(Test{[](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        Value mask = b.i32(-1);
        b.store(b.xor_(b.or_(b.and_(x, mask), b.i32(0)), b.i32(0)), b.arg(I32));
    }});

    tests.push_back(Test{[](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        Predicate cond = b.and_(b.cmp_uge(x, b.i32(0)), b.true_());
        b.store(b.or_(b.xor_(cond, b.false_()), b.andnot(cond, b.false_())), b.arg(I1));
    }});

    tests.push_back(Test{[](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        b.store(b.sub(b.i32(0), x), b.arg(I32));
    }});
}

static void add_input_output_alias_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Argument x = b.arg(I32);
        b.store(b.load(x), x);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument x = b.arg(I1);
        b.store(b.load_predicate(x), x);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.store(b.load(dst), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I1);
        b.store(b.load_predicate(dst), dst);
    });
}

static void add_scalar_integer_fma_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Value a = b.input_arg(I64);
        Value c = b.input_arg(I64);
        b.store(b.add(b.mul(a, a), c), b.arg(I64));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Value a = b.input_arg(I32);
        Value c = b.input_arg(I32);
        b.store(b.sub(c, b.mul(a, a)), b.arg(I32));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Value a = b.input_arg(I16);
        Value c = b.input_arg(I16);
        b.store(b.sub(b.mul(a, a), c), b.arg(I16));
    });
}

static void add_multiple_write_tests(std::vector<Test> &tests) {
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.store(b.input_arg(I32), dst);
        b.store(b.input_arg(I32), dst);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I1);
        b.store(b.input_predicate_arg(), dst);
        b.store(b.input_predicate_arg(), dst);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.sum(b.input_arg(I32), dst);
        b.store(b.input_arg(I32), dst);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I1);
        b.or_agg(b.input_predicate_arg(), dst);
        b.store(b.input_predicate_arg(), dst);
    });
}

static void add_memory_offset_falsification_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        Argument dst = b.arg(I32);
        Value a = b.load(src, LoadStoreKind::Unaligned);
        Value b1 = b.load(src, LoadStoreKind::Aligned);
        b.store(b.add(a, b1), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.load(src);
        b.store(x, dst1);
        b.store(b.add(x, b.i32(1)), dst2);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        Value x = b.input_arg(I32);
        Predicate cond = b.input_predicate_arg();
        Value y = b.input_arg(I32);
        b.cond_store(x, cond, dst);
        b.store(y, dst);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        Value x = b.input_arg(I32);
        Predicate cond = b.input_predicate_arg();
        Value y = b.input_arg(I32);
        b.store(x, dst);
        b.cond_store(y, cond, dst);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(F64);
        b.store(b.input_arg(F64), dst);
        b.store(b.input_arg(F64), dst);
    });
}

static void add_cross_expression_alias_tests(std::vector<Test> &tests) {
    add_valid(
        tests,
        [](FunctionBuilder &b) {
            Argument dst = b.arg(I32);
            b.store(b.input_arg(I32), dst);
            b.output_arg(b.add(b.load(dst), b.i32(1)));
        },
        test_meta()
            .limitation(TestVariant::All)
            .structured_error(TestVariant::All, ErrorModule::HIR, ErrorKind::InvalidInput,
                              ErrorSubKind::InvalidArgumentAccess));
    add_valid(
        tests,
        [](FunctionBuilder &b) {
            Argument dst = b.arg(I1);
            b.store(b.input_predicate_arg(), dst);
            b.output_arg(b.select(b.input_predicate_arg(), b.load_predicate(dst), b.false_()));
        },
        test_meta()
            .limitation(TestVariant::All)
            .structured_error(TestVariant::All, ErrorModule::HIR, ErrorKind::InvalidInput,
                              ErrorSubKind::InvalidArgumentAccess));
}

static void add_grouped_table_alias_tests(std::vector<Test> &tests) {
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument table = b.arg(I32);
        b.grouped_sum(b.input_arg(I32), b.input_arg(I32), table);
        b.store(b.input_arg(I32), table);
    });
    add_invalid(tests, [](FunctionBuilder &b) {
        Argument table = b.arg(I32);
        b.store(b.input_arg(I32), table);
        b.grouped_sum(b.input_arg(I32), b.input_arg(I32), table);
    });
}

static void add_constant_false_condition_store_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.load(src);
        b.store(x, dst1);
        b.cond_store(b.add(x, x), b.false_(), dst2);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.load(src);
        b.cond_store(b.add(x, x), b.false_(), dst2);
        b.store(x, dst1);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        Argument dst = b.arg(I32);
        b.cond_store(b.load(src), b.false_(), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.cond_store(b.add(x, x), b.false_(), dst1);
        b.cond_store(x, b.false_(), dst2);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        Argument dst = b.arg(I32);
        b.cond_store(b.load(src), b.true_(), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.arg_safety_check();
        Argument src = b.arg(I32);
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.load(src);
        b.store(x, dst1);
        b.cond_store(b.add_checked(x, b.i32(1)), b.false_(), dst2);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value idx = b.input_arg(I32);
        Value x = b.input_arg(I32);
        b.store(x, dst1);
        b.cond_scatter(x, idx, b.false_(), dst2);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg_interleaved(I32);
        Value even = b.input_arg(I32);
        Value odd = b.input_arg(I32);
        b.store(even, dst1);
        b.cond_store_interleave(even, odd, b.false_(), dst2, LoadStoreKind::Unaligned);
    });
}

static void add_row_count_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I64);
        b.store(b.row_count(I64), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.store(b.sub(b.row_count(I32), b.index(I32)), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(F32);
        b.store(b.row_count(F32), dst);
    });
}

static void add_store_li_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        b.store_li(b.i32(42), dst1);
        b.store(b.input_arg(I32), dst2);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I64);
        Argument dst = b.arg(I64);
        b.store_li(b.load_splat(src), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I64);
        b.store_li(b.iteration_width(I64), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.store_li(b.elem_count(I32), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.store_li(b.bit_count(I32), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I32);
        b.store_li(b.i32(7), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst1 = b.arg(I32);
        Argument dst2 = b.arg(I32);
        Value x = b.input_arg(I32);
        b.cond_store(b.add(x, x), b.false_(), dst1);
        b.store_li(b.i32(5), dst2);
    });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.i32(0), b.arg(I32), true); });
    add_valid(tests, [](FunctionBuilder &b) {
        b.store_li(b.i32(0), b.arg(I32), true);
        b.store(b.input_arg(I32), b.arg(I32));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.store_li(b.i64(0), b.arg(I64), true);
        b.store_li(b.i32(0), b.arg(I32), true);
    });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.i8(-85), b.arg(I8), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.i64(-1), b.arg(I64), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.i32(16843009), b.arg(I32), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.true_(), b.arg(I1), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.false_(), b.arg(I1), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.i16(0x1234), b.arg(I16), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.i32(0x11223344), b.arg(I32), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.u64(0x8899AABBCCDDEEFF), b.arg(I64), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.f64(1.5), b.arg(F64), true); });
    add_valid(tests, [](FunctionBuilder &b) { b.store_li(b.load_predicate_splat(b.arg(I1)), b.arg(I1), true); });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        b.store_li(b.load_splat(src), b.arg(I32), true);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(F64);
        b.store_li(b.load_splat(src), b.arg(F64), true);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src1 = b.arg(I16);
        Argument src2 = b.arg(F32);
        b.store_li(b.load_splat(src1), b.arg(I16), true);
        b.store_li(b.load_splat(src2), b.arg(F32), true);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I64);
        b.store_li(b.load_splat(src), b.arg(I64), true);
        b.store(b.input_arg(I64), b.arg(I64));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I32);
        b.store_li(b.load(src), b.arg(I32), true);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(F64);
        b.store_li(b.load(src), b.arg(F64), true);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I1);
        b.store_li(b.load_predicate(src), b.arg(I1), true);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument src = b.arg(I128);
        b.store_li(b.load(src), b.arg(I128), true);
    });
    add_valid(tests, [](FunctionBuilder &b) { b.store(b.input_arg(I128), b.arg(I128)); });
    add_valid(tests, [](FunctionBuilder &b) { b.store(b.i64(0x1122334455667788), b.arg(I64)); });
    add_valid(tests, [](FunctionBuilder &b) { b.store(b.i32(7), b.arg(I32)); });
    add_valid(tests, [](FunctionBuilder &b) { b.store(b.true_(), b.arg(I1)); });
    add_valid(tests, [](FunctionBuilder &b) { b.store(b.false_(), b.arg(I1)); });
    add_valid(tests, [](FunctionBuilder &b) { b.store(b.load(b.arg(I32)), b.arg(I32)); });
}

static void add_cross_domain_select_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_gt(b.input_arg(F32), b.input_arg(F32)), b.input_arg(I32), b.input_arg(I32)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_le(b.input_arg(F64), b.input_arg(F64)), b.input_arg(I64), b.input_arg(I64)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_eq(b.input_arg(F32), b.input_arg(F32)), b.input_arg(I32), b.input_arg(I32)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_ne(b.input_arg(F32), b.input_arg(F32)), b.input_arg(I32), b.input_arg(I32)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_gt(b.input_arg(I32), b.input_arg(I32)), b.input_arg(F32), b.input_arg(F32)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_ne(b.input_arg(I64), b.input_arg(I64)), b.input_arg(F64), b.input_arg(F64)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp(b.input_arg(I32), b.input_arg(I32), CmpOp::Greater, true), b.input_arg(F32),
                              b.input_arg(F32)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(
            b.select(b.cmp(b.input_arg(I64), b.input_arg(I64), CmpOp::Less, true), b.input_arg(F64), b.input_arg(F64)));
    });
    add_valid(
        tests,
        [](FunctionBuilder &b) {
            Predicate fcond = b.cmp_lt(b.input_arg(F64), b.input_arg(F64));
            Predicate icond = b.cmp_ge(b.input_arg(I64), b.input_arg(I64));
            b.output_arg(b.select(fcond, b.input_arg(I32), b.input_arg(I32)));
            b.output_arg(b.select(icond, b.input_arg(F32), b.input_arg(F32)));
        },
        LIMIT_ARM_VECTOR.vectorization_failure(TestVariant::ArmVector,
                                               simjit::ErrorSubKind::CoefficientRangeNeedsNormalization));
}

static void add_float_select_mem_operand_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_gt(b.input_arg(F32), b.input_arg(F32)), b.input_arg(F32), b.input_arg(F32)));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        b.output_arg(b.select(b.cmp_ge(b.input_arg(F64), b.input_arg(F64)), b.input_arg(F64), b.input_arg(F64)));
    });
}

static void add_empty_function_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) { (void)b.arg(I32); });
    add_valid(tests, [](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        (void)x;
    });
}

static void add_countif_constant_condition_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I64);
        b.countif(b.false_(), dst);
        b.store(b.input_arg(I32), b.arg(I32));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I64);
        b.countif(b.true_(), dst);
        b.store(b.input_arg(I32), b.arg(I32));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I64);
        b.countif(b.false_(), dst);
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Argument dst = b.arg(I64);
        b.countif(b.true_(), dst);
    });
}

static void add_constant_one_sum_tests(std::vector<Test> &tests) {
    add_valid(tests, [](FunctionBuilder &b) {
        Value x = b.input_arg(I64);
        b.sum_if(b.i64(1), b.cmp_gt(x, b.i64(0)), b.arg(I64));
        b.store(x, b.arg(I64));
    });
    add_valid(tests, [](FunctionBuilder &b) { b.sum(b.i64(1), b.arg(I64)); });
    add_valid(tests, [](FunctionBuilder &b) { b.sum(b.i32(1), b.arg(I64)); });
    add_valid(tests, [](FunctionBuilder &b) {
        Value x = b.input_arg(I32);
        b.sum_if(b.i32(1), b.cmp_gt(x, b.i32(0)), b.arg(I32));
        b.store(x, b.arg(I32));
    });
    add_valid(tests, [](FunctionBuilder &b) {
        Value x = b.input_arg(I16);
        b.sum_if(b.i16(1), b.cmp_gt(x, b.i16(0)), b.arg(I16));
        b.store(x, b.arg(I16));
    });
    add_valid(tests, [](FunctionBuilder &b) { b.sum(b.f32(1.0f), b.arg(F32)); });
}

static std::vector<Test> make_misc_tests() {
    std::vector<Test> tests;
    add_binary_identity_peephole_runtime_tests(tests);
    add_scalar_integer_fma_tests(tests);
    add_input_output_alias_tests(tests);
    add_multiple_write_tests(tests);
    add_memory_offset_falsification_tests(tests);
    add_cross_expression_alias_tests(tests);
    add_grouped_table_alias_tests(tests);
    add_constant_false_condition_store_tests(tests);
    add_row_count_tests(tests);
    add_store_li_tests(tests);
    add_cross_domain_select_tests(tests);
    add_float_select_mem_operand_tests(tests);
    add_empty_function_tests(tests);
    add_countif_constant_condition_tests(tests);
    add_constant_one_sum_tests(tests);
    return tests;
}

std::vector<Test> misc_tests = make_misc_tests();
