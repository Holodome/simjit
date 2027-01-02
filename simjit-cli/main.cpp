// This file is part of Simjit project <https://simjit.org>
//
// See LICENSE for license and copyright information
// SPDX-License-Identifier: Zlib

#include "simjit/compiler.h"
#include "simjit/core/hir.h"
#include "simjit/simjit.h"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if !SIMJIT_ENABLE_SERIALIZATION
#error "simjit-cli requires SIMJIT_ENABLE_SERIALIZATION"
#endif

simjit::MemoryArena arena{};
simjit::CompilationContext opts{arena, "expr", simjit::CodeTransformations::Default, simjit::Arch::Native};

struct CliOptions {
    std::string input{};
    bool is_scalar = false;
    bool print_hir = false;
    bool print_mir = false;
    bool print_serialized = false;
    std::set<std::string> backends{};
    bool arch_all = false;
    bool dump_json = false;
    std::string json_path{};
};

static CliOptions cli_opts{};

struct OutputSection {
    std::string title;
    std::string content;
};

static void print_sections(const std::vector<OutputSection> &sections) {
    if (sections.empty()) { return; }

    if (sections.size() == 1) {
        printf("%s\n", sections[0].content.c_str());
        return;
    }

    for (const auto &section : sections) {
        printf("=== %s ===\n%s\n", section.title.c_str(), section.content.c_str());
    }
}

static std::string read_file(std::string_view path) {
    std::ifstream f{std::string(path)};
    if (!f) { throw std::runtime_error("failed to open input file '" + std::string(path) + "'"); }
    return std::string{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static simjit::Arch parse_arch(std::string_view value) {
    if (value == "native" || value == "auto") { return simjit::Arch::Native; }
    if (value == "amd64-avx512" || value == "x86" || value == "x86-64" || value == "x64" || value == "avx512") {
        return simjit::Arch::Amd64_AVX512;
    }
    if (value == "amd64-avx512-ymm" || value == "avx512-ymm" || value == "x86-ymm") {
        return simjit::Arch::Amd64_AVX512_YMM;
    }
    if (value == "arm64-neon" || value == "arm64" || value == "aarch64" || value == "arm" || value == "neon") {
        return simjit::Arch::Arm64_NEON;
    }
    throw std::runtime_error(std::string("unknown architecture '") + std::string(value) +
                             "'; expected one of: native, x86, x86-ymm, arm");
}

static void print_usage(FILE *out, const char *argv0) {
    fprintf(out,
            "Usage: %s (-s HIR | --serialized-string HIR | --serialized-file PATH) [options]\n"
            "\n"
            "Input:\n"
            "  -s, --serialized-string HIR\n"
            "                            Serialized HIR s-expression from --serialized or a bug report\n"
            "      --serialized-file PATH\n"
            "                            Read serialized HIR s-expression from a file\n"
            "      --name SYMBOL        Symbol name for generated code (default: expr)\n"
            "\n"
            "Compilation mode:\n"
            "      --mode <auto|scalar> Lowering mode (default: auto)\n"
            "      --variant <x86-scalar|x86-vector|arm-scalar|arm-vector>\n"
            "                           Shorthand setting both --arch and --mode\n"
            "      --arch ARCH          Target architecture: native, x86, x86-ymm, arm, all\n"
            "\n"
            "Output backends:\n"
            "      --backends <csv>     Comma-separated: cpp,llvm,asmjit\n"
            "      --serialized         Print serialized HIR s-expression\n"
            "      --dump-json PATH     Write tests.jsonl-compatible records; use '-' for stdout\n"
            "\n"
            "IR dumps:\n"
            "      --show-hir           Print readable HIR\n"
            "      --show-mir           Print readable MIR\n"
            "\n"
            "General:\n"
            "  -h, --help               Show this help message\n"
            "\n"
            "If no output format is selected explicitly, the CLI prints C++ by default.\n",
            argv0);
}

static std::string escape_json(std::string_view src) {
    std::string result;
    result.reserve(src.size());

    for (unsigned char c : src) {
        switch (c) {
        case '"': result += "\\\""; break;
        case '\\': result += "\\\\"; break;
        case '/': result += "\\/"; break;
        case '\b': result += "\\b"; break;
        case '\f': result += "\\f"; break;
        case '\n': result += "\\n"; break;
        case '\r': result += "\\r"; break;
        case '\t': result += "\\t"; break;
        default:
            if (std::isprint(c) != 0) {
                result += static_cast<char>(c);
                break;
            }
            throw std::runtime_error("cannot encode non-printable byte in JSON output");
        }
    }

    return result;
}

static const char *base64_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                  "abcdefghijklmnopqrstuvwxyz"
                                  "0123456789+/";

static std::string base64_encode(const uint8_t *buf, size_t buf_len) {
    std::string ret;
    int i = 0;
    int j = 0;
    uint8_t char_array_3[3]{};
    uint8_t char_array_4[4]{};

    while (buf_len-- != 0) {
        char_array_3[i++] = *(buf++);
        if (i == 3) {
            char_array_4[0] = (char_array_3[0] & 0xfc) >> 2;
            char_array_4[1] = static_cast<uint8_t>(((char_array_3[0] & 0x03) << 4) + ((char_array_3[1] & 0xf0) >> 4));
            char_array_4[2] = static_cast<uint8_t>(((char_array_3[1] & 0x0f) << 2) + ((char_array_3[2] & 0xc0) >> 6));
            char_array_4[3] = char_array_3[2] & 0x3f;

            for (i = 0; i < 4; ++i) {
                ret += base64_chars[char_array_4[i]];
            }
            i = 0;
        }
    }

    if (i != 0) {
        for (j = i; j < 3; ++j) {
            char_array_3[j] = '\0';
        }

        char_array_4[0] = (char_array_3[0] & 0xfc) >> 2;
        char_array_4[1] = static_cast<uint8_t>(((char_array_3[0] & 0x03) << 4) + ((char_array_3[1] & 0xf0) >> 4));
        char_array_4[2] = static_cast<uint8_t>(((char_array_3[1] & 0x0f) << 2) + ((char_array_3[2] & 0xc0) >> 6));
        char_array_4[3] = char_array_3[2] & 0x3f;

        for (j = 0; j < i + 1; ++j) {
            ret += base64_chars[char_array_4[j]];
        }

        while (i++ < 3) {
            ret += '=';
        }
    }

    return ret;
}

[[maybe_unused]] static std::string make_base64(const std::vector<uint8_t> &memory) {
    return base64_encode(memory.data(), memory.size());
}

static const char *bundle_variant_name() {
    if (simjit::is_x86_arch(opts.arch)) { return cli_opts.is_scalar ? "x86-scalar" : "x86-vector"; }
    return cli_opts.is_scalar ? "arm-scalar" : "arm-vector";
}

// Pack defines only elements [0, packed_count) of its destination buffer, so the bundle marks each packed
// destination with the index of the argument that receives the packed count.
static std::vector<size_t> pack_dst_size_args(const simjit::hir::Function *func) {
    std::vector<size_t> dst_size_args(func->args.size(), SIZE_MAX);
    std::vector<uint8_t> state(func->step_id_count, 0);
    for (simjit::hir::Step *root : func->step_roots) {
        simjit::hir::traverse_steps_postorder_unique(root, state, [&](simjit::hir::Step *step) {
            simjit::ArgumentIdx dst;
            simjit::AccIdx acc_idx;
            switch (step->kind) {
            case simjit::hir::StepKind::Pack:
                dst = step->step_data<simjit::hir::StepKind::Pack>().dst;
                acc_idx = step->step_data<simjit::hir::StepKind::Pack>().dst_size_acc;
                break;
            case simjit::hir::StepKind::Pack128:
                dst = step->step_data<simjit::hir::StepKind::Pack128>().dst;
                acc_idx = step->step_data<simjit::hir::StepKind::Pack128>().dst_size_acc;
                break;
            default: return;
            }
            dst_size_args[dst] = func->accs[acc_idx].dst_arg;
        });
    }
    return dst_size_args;
}

static const char *bundle_arg_kind(simjit::hir::ArgumentUsage usage) {
    if (bool(usage & simjit::hir::ArgumentUsage::BoundedIndex)) { return "sv"; }
    if (bool(usage & simjit::hir::ArgumentUsage::SafetyCheck)) { return "safety"; }
    if (bool(usage & simjit::hir::ArgumentUsage::AggregateWrite)) { return "outs"; }
    if (bool(usage & (simjit::hir::ArgumentUsage::SequentialWrite | simjit::hir::ArgumentUsage::RandomWrite |
                      simjit::hir::ArgumentUsage::AppendWrite))) {
        return "out";
    }
    return "in";
}

static std::string schema_json(const simjit::hir::Function *func) {
    const auto &args = func->args;
    const auto &usages = func->argument_usage;
    std::vector<size_t> pack_dst_sizes = pack_dst_size_args(func);
    std::vector<uint8_t> pack_count_args(args.size(), 0);
    for (size_t count_arg : pack_dst_sizes) {
        if (count_arg != SIZE_MAX) { pack_count_args[count_arg] = 1; }
    }
    std::string result = "{\"args\":[";
    for (size_t i = 0; i < args.size(); ++i) {
        const auto &arg = args[i];
        if (i != 0) { result += ","; }
        result += "{\"dtype\":\"";
        result += simjit::show_scalar_dtype(arg.dtype);
        result += "\",\"kind\":\"";
        size_t dst_size_arg = pack_dst_sizes[arg.idx];
        if (dst_size_arg != SIZE_MAX) {
            result += "packed";
        } else if (pack_count_args[i]) {
            result += "packcount";
        } else {
            result += bundle_arg_kind(usages[i]);
        }
        result += "\"";
        if (dst_size_arg != SIZE_MAX) {
            result += ",\"dst_size\":";
            result += std::to_string(dst_size_arg);
        }
        result += "}";
    }
    result += "]}";
    return result;
}

static std::string make_code_obj(std::string_view name, std::string_view code, std::string_view symbols = {}) {
    std::string result = "{\"name\":\"";
    result += name;
    result += "\",\"code\":\"";
    result += code;
    result += '\"';
    if (!symbols.empty()) {
        result += ",\"symbols\":";
        result += symbols;
    }
    result += '}';
    return result;
}

#if SIMJIT_ASMJIT_BACKEND
static std::string make_symbols_json(const std::vector<simjit::RuntimeSymbolEntry> &symbols) {
    if (symbols.empty()) { return {}; }
    std::string result = "[";
    for (size_t i = 0; i < symbols.size(); ++i) {
        if (i != 0) { result += ","; }
        result += "{\"symbol\":\"";
        result += simjit::runtime_symbol_name(symbols[i].symbol);
        result += "\",\"offset\":";
        result += std::to_string(symbols[i].offset);
        result += '}';
    }
    result += ']';
    return result;
}
#endif

static bool backend_selected(std::string_view name) {
    return cli_opts.backends.contains(std::string{name});
}

static bool wants_any_backend_output() {
    return !cli_opts.backends.empty();
}

static bool should_dump_cpp_code() {
#if SIMJIT_CPP_BACKEND
    return backend_selected("cpp") || !wants_any_backend_output();
#else
    return false;
#endif
}

static bool should_dump_llvm_code() {
#if SIMJIT_LLVM_BACKEND
    return backend_selected("llvm") || !wants_any_backend_output();
#else
    return false;
#endif
}

static bool should_dump_asmjit_code() {
#if SIMJIT_ASMJIT_BACKEND
    return backend_selected("asmjit") || !wants_any_backend_output();
#else
    return false;
#endif
}

static void append_codes_json(const simjit::mir::Function *mir, std::vector<std::string> &codes) {
    const char *suffix = cli_opts.is_scalar ? "_s" : "";
    if (should_dump_cpp_code()) {
#if SIMJIT_CPP_BACKEND
        codes.push_back(make_code_obj(std::string("cpp") + suffix, escape_json(simjit::emit_cpp_source(mir))));
#endif
    }
    if (should_dump_llvm_code()) {
#if SIMJIT_LLVM_BACKEND
        codes.push_back(make_code_obj(std::string("llvm") + suffix, escape_json(simjit::emit_llvm_ir(mir))));
#endif
    }
    if (should_dump_asmjit_code()) {
#if SIMJIT_ASMJIT_BACKEND
        simjit::AsmjitCompileOptions ajopts{true, true};
        simjit::AsmjitCompileResult result{};
        simjit::compile_asmjit(mir, ajopts, result);
        codes.push_back(make_code_obj(std::string("asmjit") + suffix, make_base64(result.machine_code),
                                      make_symbols_json(result.runtime_symbols)));
        codes.push_back(make_code_obj(std::string("asmjit_asm") + suffix, escape_json(result.asm_code)));
#endif
    }
    if (codes.empty()) { throw std::runtime_error("JSON dump requested, but no selected code backend is enabled"); }
}

static std::string build_json_record(const simjit::hir::Function *hir, const simjit::mir::Function *mir,
                                     std::string_view hir_str, std::string_view mir_str,
                                     std::string_view serialized_str) {
    std::vector<std::string> codes{};
    append_codes_json(mir, codes);

    std::string obj = "{";
    obj += "\"n\":0";
    obj += ",\"id\":\"cli:0\"";
    obj += ",\"suite\":\"cli\"";
    obj += ",\"suite_idx\":0";
    obj += ",\"case_idx\":0";
    obj += ",\"variant\":\"";
    obj += bundle_variant_name();
    obj += "\"";
    obj += ",\"expected\":\"pass\"";
    obj += ",\"file\":\"simjit-cli\"";
    obj += ",\"line\":0";
    obj += ",\"schema\":";
    obj += schema_json(hir);
    obj += ",\"src\":\"";
    obj += escape_json(hir_str);
    obj += "\"";
    obj += ",\"mir\":\"";
    obj += escape_json(mir_str);
    obj += "\"";
    obj += ",\"serialized\":\"";
    obj += escape_json(serialized_str);
    obj += "\"";
    obj += ",\"hir_time\":0";
    obj += ",\"vectorizer_time\":0";
    obj += ",\"mir_time\":0";
    obj += ",\"asmjit_time\":0";
    obj += ",\"llvm_time\":0";
    obj += ",\"codes\":[";
    for (size_t i = 0; i < codes.size(); ++i) {
        if (i != 0) { obj += ","; }
        obj += codes[i];
    }
    obj += "]}";
    (void)hir;
    return obj;
}

static void write_json_records(std::string_view path, const std::vector<std::string> &records) {
    if (path == "-") {
        for (const auto &record : records) {
            printf("%s\n", record.c_str());
        }
        return;
    }
    std::ofstream f{std::string(path)};
    if (!f) { throw std::runtime_error("failed to open JSON output file '" + std::string(path) + "'"); }
    for (const auto &record : records) {
        f << record << '\n';
    }
    if (!f) { throw std::runtime_error("failed to write JSON output file '" + std::string(path) + "'"); }
}

static bool wants_any_explicit_output_format() {
    return !cli_opts.backends.empty() || cli_opts.print_serialized || cli_opts.dump_json;
}

static bool wants_cpp_output() {
    if (backend_selected("cpp")) { return true; }
    if (wants_any_explicit_output_format()) { return false; }
    return true;
}

static bool needs_mir() {
    return cli_opts.print_mir || wants_cpp_output() || backend_selected("llvm") || backend_selected("asmjit") ||
           cli_opts.dump_json;
}

static void validate_requested_outputs() {
    if (cli_opts.dump_json && cli_opts.json_path == "-" &&
        (cli_opts.print_hir || cli_opts.print_mir || cli_opts.print_serialized || wants_any_backend_output())) {
        throw std::runtime_error("--dump-json - cannot be combined with other stdout output options");
    }
    if (wants_cpp_output()) {
#if !SIMJIT_CPP_BACKEND
        throw std::runtime_error("C++ output requested, but this binary was built without the C++ backend");
#endif
    }
    if (backend_selected("llvm")) {
#if !SIMJIT_LLVM_BACKEND
        throw std::runtime_error("LLVM output requested, but this binary was built without the LLVM backend");
#endif
    }
    if (backend_selected("asmjit")) {
#if !SIMJIT_ASMJIT_BACKEND
        throw std::runtime_error("asmjit output requested, but this binary was built without the asmjit backend");
#endif
    }
}

static void process(std::vector<std::string> &records) {
    simjit::FunctionBuilder builder{opts};
    simjit::deserialize(cli_opts.input, builder);
    auto hir = builder.build();
    std::string hir_str;
    std::string mir_str;
    std::string serialized_str;
    std::vector<OutputSection> sections{};

    validate_requested_outputs();

    if (cli_opts.print_hir || cli_opts.dump_json) { hir_str = simjit::hir::print_function(hir); }
    if (cli_opts.print_serialized || cli_opts.dump_json) { serialized_str = simjit::serialize(hir); }
    if (cli_opts.print_hir) { sections.push_back({"HIR", hir_str}); }
    if (cli_opts.print_serialized) { sections.push_back({"Serialized HIR", serialized_str}); }
    if (!needs_mir()) {
        print_sections(sections);
        return;
    }

    simjit::mir::Function *mir = cli_opts.is_scalar ? simjit::lower_scalar(hir) : simjit::lower_vectorized(hir);

    if (cli_opts.print_mir || cli_opts.dump_json) { mir_str = simjit::mir::print_function(mir); }
    if (cli_opts.print_mir) { sections.push_back({"MIR", mir_str}); }
    if (wants_cpp_output()) {
#if SIMJIT_CPP_BACKEND
        sections.push_back({"C++", simjit::emit_cpp_source(mir)});
#endif
    }
    if (backend_selected("llvm")) {
#if SIMJIT_LLVM_BACKEND
        sections.push_back({"LLVM IR", simjit::emit_llvm_ir(mir)});
#endif
    }
    if (backend_selected("asmjit")) {
#if SIMJIT_ASMJIT_BACKEND
        simjit::AsmjitCompileOptions ajopts{false, true};
        simjit::AsmjitCompileResult result{};
        simjit::compile_asmjit(mir, ajopts, result);
        sections.push_back({"AsmJit", result.asm_code});
#endif
    }
    if (cli_opts.dump_json) { records.push_back(build_json_record(hir, mir, hir_str, mir_str, serialized_str)); }

    if (cli_opts.arch_all && !sections.empty()) { std::printf("# %s\n", bundle_variant_name()); }
    print_sections(sections);
}

static std::string_view require_value(int argc, char **argv, int &cursor, std::string_view opt) {
    ++cursor;
    if (cursor >= argc) {
        throw std::runtime_error(std::string("option '") + std::string{opt} +
                                 "' requires a value\n\nTry --help' for usage.");
    }
    return argv[cursor];
}

static std::vector<std::string_view> split_csv(std::string_view value) {
    std::vector<std::string_view> items;
    size_t start = 0;
    while (start <= value.size()) {
        size_t comma = value.find(',', start);
        std::string_view item =
            value.substr(start, comma == std::string_view::npos ? value.size() - start : comma - start);
        if (item.empty()) { throw std::runtime_error("empty value in comma-separated list"); }
        items.push_back(item);
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    return items;
}

static void apply_backends_csv(const std::vector<std::string_view> &values) {
    for (std::string_view value : values) {
        if (value == "cpp") {
#if SIMJIT_CPP_BACKEND
            cli_opts.backends.insert("cpp");
#else
            throw std::runtime_error("this binary was built without the C++ backend");
#endif
        } else if (value == "llvm") {
#if SIMJIT_LLVM_BACKEND
            cli_opts.backends.insert("llvm");
#else
            throw std::runtime_error("this binary was built without LLVM backend support");
#endif
        } else if (value == "asmjit") {
#if SIMJIT_ASMJIT_BACKEND
            cli_opts.backends.insert("asmjit");
#else
            throw std::runtime_error("this binary was built without asmjit backend support");
#endif
        } else {
            throw std::runtime_error(std::string("invalid --backends value '") + std::string{value} +
                                     "'; expected cpp, llvm, or asmjit");
        }
    }
}

static void apply_variant(std::string_view value) {
    if (value == "x86-scalar") {
        opts.arch = simjit::Arch::Amd64_AVX512;
        cli_opts.is_scalar = true;
    } else if (value == "x86-vector") {
        opts.arch = simjit::Arch::Amd64_AVX512;
        cli_opts.is_scalar = false;
    } else if (value == "arm-scalar") {
        opts.arch = simjit::Arch::Arm64_NEON;
        cli_opts.is_scalar = true;
    } else if (value == "arm-vector") {
        opts.arch = simjit::Arch::Arm64_NEON;
        cli_opts.is_scalar = false;
    } else {
        throw std::runtime_error(std::string("invalid --variant value '") + std::string{value} +
                                 "'; expected x86-scalar, x86-vector, arm-scalar, or arm-vector");
    }
}

static void parse_cli_opts(int argc, char **argv) {
    int cursor = 1;
    while (cursor < argc) {
        std::string_view opt = argv[cursor];
        if (opt == "-s" || opt == "--serialized-string" || opt == "--serialized-input") {
            if (!cli_opts.input.empty()) { throw std::runtime_error("only one input option can be specified"); }
            cli_opts.input = require_value(argc, argv, cursor, opt);
        } else if (opt == "--serialized-file") {
            if (!cli_opts.input.empty()) { throw std::runtime_error("only one input option can be specified"); }
            cli_opts.input = read_file(require_value(argc, argv, cursor, opt));
        } else if (opt == "--name") {
            opts.symbol_name = require_value(argc, argv, cursor, opt);
        } else if (opt == "--arch") {
            std::string_view value = require_value(argc, argv, cursor, opt);
            if (value == "all") {
                cli_opts.arch_all = true;
            } else {
                opts.arch = parse_arch(value);
            }
        } else if (opt == "--mode") {
            std::string_view value = require_value(argc, argv, cursor, opt);
            if (value == "auto") {
                cli_opts.is_scalar = false;
            } else if (value == "scalar") {
                cli_opts.is_scalar = true;
            } else {
                throw std::runtime_error(std::string("invalid --mode value '") + std::string{value} +
                                         "'; expected auto or scalar");
            }
        } else if (opt == "--variant") {
            apply_variant(require_value(argc, argv, cursor, opt));
        } else if (opt == "--show-mir") {
            cli_opts.print_mir = true;
        } else if (opt == "--show-hir") {
            cli_opts.print_hir = true;
        } else if (opt == "--serialized") {
            cli_opts.print_serialized = true;
        } else if (opt == "--dump-json") {
            cli_opts.dump_json = true;
            cli_opts.json_path = require_value(argc, argv, cursor, opt);
        } else if (opt == "--backends") {
            apply_backends_csv(split_csv(require_value(argc, argv, cursor, opt)));
        } else if (opt == "-h" || opt == "--help") {
            print_usage(stdout, argv[0]);
            exit(0);
        } else {
            throw std::runtime_error(
                std::string("unknown option '" + std::string{opt} + "'\n\nTry '--help' for usage."));
        }

        ++cursor;
    }

    if (cli_opts.input.empty()) {
        throw std::runtime_error(
            std::string("missing required --serialized-string argument\n\nTry '--help' for usage."));
    }
}

int main(int argc, char **argv) {
    try {
        parse_cli_opts(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "error parsing CLI arguments: %s\n", e.what());
        return 1;
    }

    try {
        std::vector<simjit::Arch> arches;
        if (cli_opts.arch_all) {
            arches = {simjit::Arch::Amd64_AVX512, simjit::Arch::Arm64_NEON};
        } else {
            arches = {opts.arch};
        }

        std::vector<std::string> records;
        for (auto arch : arches) {
            opts.arch = arch;
            process(records);
        }
        if (cli_opts.dump_json) { write_json_records(cli_opts.json_path, records); }
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    return 0;
}
