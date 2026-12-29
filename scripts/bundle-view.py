#!/usr/bin/env python3
# This file is part of Simjit project <https://simjit.org>
#
# See LICENSE for license and copyright information
# SPDX-License-Identifier: Zlib
#
# Diff and view Simjit JSONL bundles (--dump-json output).
#
#   scripts/bundle-view.py diff tests-base.jsonl tests-new.jsonl
#   scripts/bundle-view.py diff tests-base.jsonl tests-new.jsonl --suite misc --all
#   scripts/bundle-view.py diff tests-base.jsonl tests-new.jsonl --code blobs
#   scripts/bundle-view.py view tests.jsonl --grep vcmpss
#   scripts/bundle-view.py view tests.jsonl --test-id float:132 --variant x86-scalar
#   scripts/bundle-view.py view tests.jsonl --test-id tpcds:3 --variant x86-scalar --code cpp --jq

from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import importlib.util
import json
import platform
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

SYMBOL_PLACEHOLDER_BYTES = 8
RAW_INSN_ADDR_RE = re.compile(r"^\s*([0-9a-fA-F]+):(.*)$")
BLOB_CODE_NAMES = ("asmjit", "asmjit_s")
ASMLISTING_CODE_NAMES = ("asmjit_asm", "asmjit_asm_s")
OBJDUMP_SOURCE_NAMES = BLOB_CODE_NAMES + ("llvm", "llvm_s")
CODE_GROUPS = {
    "blobs": BLOB_CODE_NAMES,
    "text": ("llvm", "llvm_s", "cpp", "cpp_s", "asmjit_asm", "asmjit_asm_s", "py", "py_s"),
    "objdump": tuple(f"{name}-objdump" for name in OBJDUMP_SOURCE_NAMES),
}
VOLATILE_FIELDS = (
    "n",
    "hir_time",
    "vectorizer_time",
    "mir_time",
    "asmjit_time",
    "llvm_time",
    "_jsonl_line",
)
IDENTITY_FIELDS = ("id", "file", "line", "suite", "suite_idx", "case_idx", "expected", "iteration")
RAW_INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F \t]+)\s+([A-Za-z].*)$")
LISTING_PLACEHOLDER_RE = re.compile(r"^\s*\.(?:db|byte)\s+0x[0-9A-Fa-f]{2}(?:,\s*0x[0-9A-Fa-f]{2})+\s*$")

_objdump_module = None
_llvm_discovery_module = None


@dataclass(frozen=True)
class Token:
    type: str
    value: str


class FormatError(ValueError):
    pass


def tokenize(code: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    length = len(code)
    while i < length:
        ch = code[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "()":
            tokens.append(Token("paren", ch))
            i += 1
            continue
        if ch == '"':
            start = i
            i += 1
            while i < length:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == '"':
                    i += 1
                    break
                i += 1
            else:
                raise FormatError("unterminated string")
            tokens.append(Token("string", code[start:i]))
            continue

        start = i
        while i < length and not code[i].isspace() and code[i] not in "()":
            i += 1
        word = code[start:i]
        if not word:
            continue
        tokens.append(Token("number" if _is_number(word) else "symbol", word))
    return tokens


def _is_number(word: str) -> bool:
    if word.startswith("-"):
        word = word[1:]
    if not word:
        return False
    if word.count(".") > 1:
        return False
    if "." in word:
        left, right = word.split(".", 1)
        return bool(left) and bool(right) and left.isdigit() and right.isdigit()
    return word.isdigit()


def parse_tokens(tokens: list[Token]) -> list[object]:
    root: list[object] = []
    stack: list[list[object]] = [root]
    for token in tokens:
        if token.type == "paren" and token.value == "(":
            new_list: list[object] = []
            stack[-1].append(new_list)
            stack.append(new_list)
            continue
        if token.type == "paren" and token.value == ")":
            if len(stack) == 1:
                raise FormatError("unmatched )")
            stack.pop()
            continue
        stack[-1].append(token.value)
    if len(stack) != 1:
        raise FormatError("unmatched (")
    return root


def inline_repr(node: object) -> str:
    if not isinstance(node, list):
        return str(node)
    if not node:
        return "()"
    return "(" + " ".join(inline_repr(child) for child in node) + ")"


def _format_node(node: object, indent: str, column_limit: int, special_names: set[str]) -> str:
    if not isinstance(node, list):
        return str(node)
    if not node:
        return "()"

    inline_version = inline_repr(node)
    first = node[0]
    is_special = not isinstance(first, list) and str(first) in special_names
    if is_special or len(inline_version) <= column_limit:
        return inline_version

    pieces = ["(" + _format_node(node[0], indent + "  ", column_limit, special_names)]
    for child in node[1:]:
        pieces.append("\n" + indent + "  " + _format_node(child, indent + "  ", column_limit, special_names))
    pieces.append(")")
    return "".join(pieces)


def format_lisp(
    code: str,
    column_limit: int = 40,
    special_names: tuple[str, ...] | list[str] = ("arg", "step"),
) -> str:
    special_set = set(special_names)
    ast = parse_tokens(tokenize(code))
    return "\n".join(_format_node(node, "", column_limit, special_set) for node in ast)


def die(message: str) -> None:
    print(f"bundle-view: {message}", file=sys.stderr)
    sys.exit(2)


def objdump_module():
    global _objdump_module
    if _objdump_module is None:
        _objdump_module = load_sibling_module("objdump-asmjit-json")
    return _objdump_module


def llvm_discovery_module():
    global _llvm_discovery_module
    if _llvm_discovery_module is None:
        _llvm_discovery_module = load_sibling_module("llvm_discovery")
    return _llvm_discovery_module


def load_sibling_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    if spec is None or spec.loader is None:
        die(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Palette:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)


def color_enabled(args) -> bool:
    if args.color == "always":
        return True
    if args.color == "never":
        return False
    return sys.stdout.isatty()


class Tools:
    def __init__(self, args) -> None:
        discovery = llvm_discovery_module()
        self.clang = discovery.resolve_clang(args.clang)
        if not discovery.clang_explicitly_selected(args.clang):
            discovery.warn_clang_version_mismatch(self.clang)
        self.objdump = discovery.resolve_objdump(args.objdump)


def load_bundle(path: Path) -> list[dict]:
    if not path.is_file():
        die(f"file not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as error:
                die(f"{path}:{line_no}: invalid JSON: {error}")
            if not isinstance(rec, dict):
                die(f"{path}:{line_no}: expected a JSON object")
            rec["_jsonl_line"] = line_no
            records.append(rec)
    return records


def record_key(rec: dict):
    serialized = rec.get("serialized")
    if serialized is None:
        return ("error", str(rec.get("id", "")), str(rec.get("variant", "")))
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return (digest, str(rec.get("variant", "")))


def stable_view(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in VOLATILE_FIELDS}


def build_index(records: list[dict]) -> dict:
    index = {}
    for rec in records:
        index.setdefault(record_key(rec), []).append(rec)
    return index


def record_label(rec: dict) -> str:
    location = str(rec.get("file", "<no-file>"))
    if rec.get("line") is not None:
        location = f"{location}:{rec['line']}"
    return (
        f"{rec.get('id', '?')} {rec.get('variant', '?')} {location} {rec.get('expected', '?')}"
    )


def record_header_fields(rec: dict) -> list[str]:
    return [
        str(rec.get("id", "?")),
        str(rec.get("variant", "?")),
        f"{rec.get('file', '?')}:{rec.get('line', '?')}",
        str(rec.get("expected", "?")),
    ]


def format_header_rows(rows: list[list[str]]) -> list[str]:
    widths = [
        max(len(row[column]) for row in rows) for column in range(len(rows[0]) - 1)
    ]
    lines = []
    for row in rows:
        padded = [cell.ljust(width) for cell, width in zip(row, widths)]
        padded.append(row[-1])
        lines.append("  ".join(padded))
    return lines


def blob_symbols(entry: dict) -> tuple:
    return tuple(
        sorted(
            (str(s.get("symbol", "")), int(s.get("offset", 0)))
            for s in entry.get("symbols", [])
        )
    )


def normalized_blob(entry: dict) -> bytes:
    blob = bytearray(base64.b64decode(entry.get("code", "")))
    for _, offset in blob_symbols(entry):
        start = max(0, min(offset, len(blob)))
        end = min(offset + SYMBOL_PLACEHOLDER_BYTES, len(blob))
        blob[start:end] = bytes(end - start)
    return bytes(blob)


def entries_equal(old_entry: dict, new_entry: dict) -> bool:
    if old_entry.get("name") in BLOB_CODE_NAMES:
        return normalized_blob(old_entry) == normalized_blob(new_entry) and blob_symbols(
            old_entry
        ) == blob_symbols(new_entry)
    if old_entry.get("name") in ASMLISTING_CODE_NAMES:
        return listing_lines(old_entry.get("code", "")) == listing_lines(new_entry.get("code", ""))
    return old_entry.get("code", "") == new_entry.get("code", "")


def listing_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if not LISTING_PLACEHOLDER_RE.match(line)]


def expand_code_filter(spec: str | None, available: set[str]) -> set[str]:
    if spec is None:
        return set(available)
    names = set()
    requested = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        requested.append(part)
        if part == "all":
            names.update(available)
        elif part in CODE_GROUPS:
            names.update(CODE_GROUPS[part])
        else:
            names.add(part)
    unknown = [
        part
        for part in requested
        if part not in available and part not in CODE_GROUPS and part != "all"
    ]
    if unknown:
        die(
            f"unknown panel(s): {', '.join(unknown)}; available: "
            f"{', '.join(sorted(available | set(CODE_GROUPS)))}"
        )
    return names


def split_csv(value: str | None) -> set[str] | None:
    if value is None:
        return None
    return {part.strip() for part in value.split(",") if part.strip()}


def records_equal(old: dict, new: dict, names: set[str]) -> bool:
    if old.get("serialized") is None or new.get("serialized") is None:
        return stable_view(old) == stable_view(new)
    if old.get("expected") != new.get("expected"):
        return False
    old_schema = json.dumps(old.get("schema"), sort_keys=True)
    new_schema = json.dumps(new.get("schema"), sort_keys=True)
    if old_schema != new_schema:
        return False
    old_codes = [c for c in old.get("codes", []) if c.get("name") in names]
    new_codes = [c for c in new.get("codes", []) if c.get("name") in names]
    if [c.get("name") for c in old_codes] != [c.get("name") for c in new_codes]:
        return False
    return all(entries_equal(a, b) for a, b in zip(old_codes, new_codes))


def parse_objdump_output(text: str) -> list[tuple]:
    insns = []
    for line in text.splitlines():
        match = RAW_INSN_ADDR_RE.match(line)
        if match is None:
            continue
        start = int(match.group(1), 16)
        segments = [s.strip() for s in match.group(2).split("\t") if s.strip()]
        if not segments:
            continue
        if _looks_like_bytes(segments[0]):
            size = len(segments[0].replace(" ", "")) // 2
            body = " ".join(segments[1:])
        else:
            size = 0
            body = " ".join(segments)
        body = re.sub(r"\s+<[^>]*>$", "", body)
        if not body:
            continue
        insns.append((start, size, body))
    return insns


def _looks_like_bytes(segment: str) -> bool:
    tokens = segment.split()
    return bool(tokens) and all(
        len(token) % 2 == 0 and re.fullmatch(r"[0-9a-fA-F]+", token) is not None for token in tokens
    )


def disassemble(entry: dict, rec: dict, tools: Tools, work_dir: Path, tag: str) -> list[tuple]:
    module = objdump_module()
    blob = normalized_blob(entry)
    arch, target, options = module.resolve_arch_config(rec, "auto", None)
    _, _, obj_path = module.write_executable_object(
        blob, module.sanitize_symbol(tag), work_dir, tools.clang, target, arch
    )
    text = module.objdump(obj_path, tools.objdump, True, options)
    return parse_objdump_output(text)


def disassemble_llvm(ir_text: str, rec: dict, tools: Tools, objdump_options: list[str], work_dir: Path, tag: str):
    module = objdump_module()
    arch, target, _ = module.resolve_arch_config(rec, "auto", None)
    host = platform.machine().lower()
    host_arch = "arm" if host in ("arm64", "aarch64") else "x86" if host in ("x86_64", "amd64") else None
    ll_path = work_dir / f"{tag}.ll"
    obj_path = work_dir / f"{tag}.o"
    ll_path.write_text(ir_text, encoding="utf-8")
    command = [tools.clang, "-O3", "-target", target]
    if arch == host_arch:
        command.append("-march=native")
    command.extend(["-c", str(ll_path), "-o", str(obj_path)])
    try:
        subprocess.check_output(command, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        tail = "\n".join(error.output.splitlines()[-12:]) if error.output else "no diagnostics captured"
        die(f"clang failed to compile IR for {tag}:\n{tail}\ncheck --clang/CLANG resolution against the IR version")
    text = module.objdump(obj_path, tools.objdump, True, objdump_options)
    return parse_objdump_output(text)


def is_branch_mnemonic(mnemonic: str) -> bool:
    return (
        mnemonic.startswith("j")
        or mnemonic.startswith("b.")
        or mnemonic in ("b", "bl", "call", "cbz", "cbnz", "tbz", "tbnz", "loop")
    )


def instruction_compare_text(insns: list[tuple]) -> list[str]:
    start_index = {start: i for i, (start, _, _) in enumerate(insns)}
    parts = []
    for start, _, text in insns:
        tokens = text.split()
        if (
            len(tokens) >= 2
            and is_branch_mnemonic(tokens[0])
            and re.fullmatch(r"0x[0-9a-fA-F]+", tokens[-1])
        ):
            target_index = start_index.get(int(tokens[-1], 16))
            if target_index is not None:
                tokens[-1] = f"->{target_index}"
        parts.append(" ".join(tokens))
    return parts


def render_insns(insns: list[tuple], symbols: tuple) -> list[str]:
    lines = []
    covered = set()
    for start, size, text in insns:
        note = ""
        for symbol, offset in symbols:
            if start <= offset < start + size:
                note = f"   ; <{symbol}>"
                covered.add((symbol, offset))
                break
        lines.append(f"{start:6x}: {text}{note}")
    for symbol, offset in symbols:
        if (symbol, offset) not in covered:
            lines.append(f"{offset:6x}: ; <{symbol}>")
    return lines


def print_structural_diff(pal: Palette, old_insns: list[tuple], new_insns: list[tuple], old_syms: tuple, new_syms: tuple, context: int) -> None:
    old_display = render_insns(old_insns, old_syms)
    new_display = render_insns(new_insns, new_syms)
    matcher = difflib.SequenceMatcher(None, instruction_compare_text(old_insns), instruction_compare_text(new_insns), autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            segment = old_display[i1:i2]
            if len(segment) > 2 * context + 1:
                for line in segment[:context]:
                    print(pal.dim(f"    {line}"))
                print(pal.dim(f"    ... ({len(segment) - 2 * context} unchanged)"))
                for line in segment[-context:]:
                    print(pal.dim(f"    {line}"))
            else:
                for line in segment:
                    print(pal.dim(f"    {line}"))
            continue
        for line in old_display[i1:i2]:
            print(pal.red(f"    - {line}"))
        for line in new_display[j1:j2]:
            print(pal.green(f"    + {line}"))


def colorize_diff(pal: Palette, diff_lines: list[str]) -> list[str]:
    colored = []
    for line in diff_lines:
        if line.startswith("---") or line.startswith("+++"):
            colored.append(pal.dim(line))
        elif line.startswith("@@"):
            colored.append(pal.cyan(line))
        elif line.startswith("-"):
            colored.append(pal.red(line))
        elif line.startswith("+"):
            colored.append(pal.green(line))
        else:
            colored.append(pal.dim(line))
    return colored


def print_symbol_changes(old_syms: tuple, new_syms: tuple) -> list[str]:
    changes = []
    for sym in old_syms:
        if sym not in new_syms:
            changes.append(f"-{sym[0]}@0x{sym[1]:x}")
    for sym in new_syms:
        if sym not in old_syms:
            changes.append(f"+{sym[0]}@0x{sym[1]:x}")
    return changes


def print_code_section(
    pal: Palette,
    code_name: str,
    old_entry: dict | None,
    new_entry: dict | None,
    old_rec: dict,
    new_rec: dict,
    args,
    tools_holder: list,
    work_dir: Path,
) -> None:
    unstable = bool((new_entry or old_entry or {}).get("comparison_unstable"))
    tag = " (unstable - expected to differ)" if unstable else ""
    if old_entry is None:
        print(pal.green(f"  {code_name}: added{tag}"))
    elif new_entry is None:
        print(pal.red(f"  {code_name}: removed{tag}"))
        return
    else:
        print(f"  {code_name}:{tag}")

    if code_name in BLOB_CODE_NAMES and old_entry is not None and new_entry is not None:
        old_syms = blob_symbols(old_entry)
        new_syms = blob_symbols(new_entry)
        old_blob = normalized_blob(old_entry)
        new_blob = normalized_blob(new_entry)
        if old_blob == new_blob and old_syms != new_syms:
            changes = print_symbol_changes(old_syms, new_syms)
            print(pal.yellow(f"    symbols changed: {' '.join(changes)}"))
            return
        print(
            f"    bytes: {len(base64.b64decode(old_entry.get('code', '')))} -> "
            f"{len(base64.b64decode(new_entry.get('code', '')))}"
        )
        if old_syms != new_syms:
            changes = print_symbol_changes(old_syms, new_syms)
            print(pal.yellow(f"    symbols changed: {' '.join(changes)}"))
        if tools_holder[0] is None:
            tools_holder[0] = Tools(args)
        old_insns = disassemble(old_entry, old_rec, tools_holder[0], work_dir, f"diff_{code_name}_old")
        new_insns = disassemble(new_entry, new_rec, tools_holder[0], work_dir, f"diff_{code_name}_new")
        print_structural_diff(
            pal, old_insns, new_insns, old_syms, new_syms, args.context
        )
        return

    old_text = (old_entry or {}).get("code", "")
    new_text = (new_entry or {}).get("code", "")
    if code_name in ASMLISTING_CODE_NAMES:
        old_text = "\n".join(listing_lines(old_text))
        new_text = "\n".join(listing_lines(new_text))
    diff = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile="old",
            tofile="new",
            lineterm="",
            n=args.context,
        )
    )
    for line in colorize_diff(pal, diff):
        print(f"    {line}")


def print_diff_record(
    pal: Palette,
    old: dict,
    new: dict,
    names: set[str],
    args,
    tools_holder: list,
    work_dir: Path,
) -> None:
    if old.get("id") != new.get("id"):
        header = f"{old.get('id', '?')} -> {new.get('id', '?')} {new.get('variant', '?')} {new.get('file', '?')}:{new.get('line', '?')}"
    else:
        header = record_label(new)
    print(pal.bold(f"== {header} =="))
    if old.get("serialized") is None or new.get("serialized") is None:
        print(pal.yellow("  error record changed"))
        return
    if old.get("expected") != new.get("expected"):
        print(pal.yellow(f"  expected: {old.get('expected')} -> {new.get('expected')}"))
    old_schema = json.dumps(old.get("schema"), sort_keys=True)
    new_schema = json.dumps(new.get("schema"), sort_keys=True)
    if old_schema != new_schema:
        print(pal.yellow(f"  schema: {old_schema} -> {new_schema}"))
    old_map = {c.get("name", ""): c for c in old.get("codes", []) if c.get("name") in names}
    new_map = {c.get("name", ""): c for c in new.get("codes", []) if c.get("name") in names}
    ordered = [c.get("name", "") for c in old.get("codes", []) if c.get("name") in names]
    ordered += [n for n in new_map if n not in old_map]
    for name in ordered:
        old_entry = old_map.get(name)
        new_entry = new_map.get(name)
        if old_entry is not None and new_entry is not None and entries_equal(old_entry, new_entry):
            continue
        print_code_section(
            pal, name, old_entry, new_entry, old, new, args, tools_holder, work_dir
        )
    print()


def cmd_diff(args) -> int:
    pal = Palette(color_enabled(args))
    old_index = build_index(load_bundle(args.old))
    new_index = build_index(load_bundle(args.new))

    suites = csv_values(args.suite)
    variants = csv_values(args.variant)

    def keep(rec: dict) -> bool:
        if suites and rec.get("suite") not in suites:
            return False
        if variants and not variant_selected(str(rec.get("variant", "")), variants):
            return False
        return True

    old_kept = {k: [r for r in recs if keep(r)] for k, recs in old_index.items()}
    new_kept = {k: [r for r in recs if keep(r)] for k, recs in new_index.items()}
    old_kept = {k: recs for k, recs in old_kept.items() if recs}
    new_kept = {k: recs for k, recs in new_kept.items() if recs}

    available = set()
    for recs in list(old_kept.values()) + list(new_kept.values()):
        for rec in recs:
            available.update(c.get("name", "") for c in rec.get("codes", []))
    names = expand_code_filter(args.code, available)

    only_old = []
    only_new = []
    changed = []
    identical = 0
    for key in sorted(set(old_kept) | set(new_kept)):
        old_list = old_kept.get(key, [])
        new_list = new_kept.get(key, [])
        for i in range(max(len(old_list), len(new_list))):
            old_rec = old_list[i] if i < len(old_list) else None
            new_rec = new_list[i] if i < len(new_list) else None
            if old_rec is None:
                only_new.append(new_rec)
            elif new_rec is None:
                only_old.append(old_rec)
            elif records_equal(old_rec, new_rec, names):
                identical += 1
            else:
                changed.append((old_rec, new_rec))

    def pair_sort(pair):
        return (str(pair[0].get("suite", "?")), str(pair[0].get("id", "?")))

    changed.sort(key=pair_sort)
    only_old.sort(key=lambda rec: (str(rec.get("suite", "?")), str(rec.get("id", "?"))))
    only_new.sort(key=lambda rec: (str(rec.get("suite", "?")), str(rec.get("id", "?"))))

    print(
        f"old: {sum(len(v) for v in old_kept.values())} records  "
        f"new: {sum(len(v) for v in new_kept.values())} records  "
        f"codes: {', '.join(sorted(names)) if names else '(none)'}"
    )
    print(
        f"identical: {identical}  changed: {len(changed)}  "
        f"only-in-old: {len(only_old)}  only-in-new: {len(only_new)}"
    )
    per_suite = {}
    for old_rec, _ in changed:
        suite = str(old_rec.get("suite", "?"))
        per_suite[suite] = per_suite.get(suite, 0) + 1
    if len(per_suite) > 1:
        print("changed by suite: " + "  ".join(f"{s}={c}" for s, c in sorted(per_suite.items())))

    for rec in only_new:
        print(pal.green(f"+ {record_label(rec)}"))
    for rec in only_old:
        print(pal.red(f"- {record_label(rec)}"))
    for old_rec, new_rec in changed:
        marker = (
            f"{old_rec.get('id', '?')} ~= {new_rec.get('id', '?')}"
            if old_rec.get("id") != new_rec.get("id")
            else old_rec.get("id", "?")
        )
        print(
            pal.dim(
                f"~ {marker} {old_rec.get('variant', '?')} {old_rec.get('file', '?')}:{old_rec.get('line', '?')}"
            )
        )

    limit = None if args.all else args.max
    total_interesting = len(changed) + len(only_old) + len(only_new)
    if limit is not None and len(changed) > limit:
        shown = changed[:limit]
        print(f"\nshowing {len(shown)} of {len(changed)} changed records; use --all for the rest")
    else:
        shown = changed
    if total_interesting:
        print()
    with tempfile.TemporaryDirectory(prefix="simjit-bundle-view-") as tmp:
        work_dir = Path(tmp)
        tools_holder: list = [None]
        for old_rec, new_rec in shown:
            print_diff_record(pal, old_rec, new_rec, names, args, tools_holder, work_dir)

    return 1 if total_interesting else 0


def csv_values(values: str | list[str] | None) -> set[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    result: set[str] = set()
    for value in values:
        result.update(split_csv(value))
    return result or None


def variant_selected(variant: str, wanted: set[str]) -> bool:
    parts = variant.split("-")
    return any(value == variant or value in parts for value in wanted)


def jq_filter_literal(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def jq_selection(args) -> str:
    parts = []
    if args.test_id is not None:
        parts.append("(" + " or ".join(f'.id=="{i}"' for i in sorted(csv_values(args.test_id))) + ")")
    suites = csv_values(args.suite)
    if suites:
        parts.append("(" + " or ".join(f'.suite=="{s}"' for s in sorted(suites)) + ")")
    variants = csv_values(args.variant)
    if variants:
        conds = [
            f'(.variant == "{value}" or any(.variant|split("-")[]; . == "{value}"))'
            for value in sorted(variants)
        ]
        parts.append("(" + " or ".join(conds) + ")")
    if args.expected is not None:
        parts.append(f'.expected=="{args.expected}"')
    if args.grep is not None:
        needle = args.grep.lower().replace('"', '\\"')
        parts.append(
            '([.id,.suite,.variant,.file,.src,.mir,.serialized]+[.codes[]?.code]|map(tostring)|join("")'
            f'|ascii_downcase|contains("{needle}"))'
        )
    return " and ".join(parts) if parts else "true"


def jq_panel_expr(name: str, array: bool) -> str:
    if name == "hir":
        return ".src"
    if name == "serialized":
        return ".serialized"
    if name == "mir":
        return ".mir"
    if name.endswith("-objdump"):
        name = name[: -len("-objdump")]
    expr = f'.codes[]?|select(.name=="{name}")|.code'
    return f"[{expr}]" if array else expr


def build_jq_command(args, records: list[dict]) -> str:
    codes_present: list[str] = []
    for rec in records:
        for entry in rec.get("codes", []):
            name = entry.get("name", "")
            if name not in codes_present:
                codes_present.append(name)
    available = {"hir", "mir", "serialized"} | set(codes_present)
    available |= {f"{n}-objdump" for n in codes_present if n in OBJDUMP_SOURCE_NAMES}
    if args.code is not None:
        wanted = expand_code_filter(args.code, available)
    else:
        wanted = set(codes_present) | {"serialized"}
    panels = [name for name in ["hir", "serialized", "mir"] + codes_present if name in wanted]
    selection = jq_selection(args)
    selector = "." if selection == "true" else f"select({selection})"
    if not panels:
        body = selector
    elif len(panels) == 1:
        body = f"{selector} | {jq_panel_expr(panels[0], array=False)}"
    else:
        fields = ", ".join(f"{name}: {jq_panel_expr(name, array=True)}" for name in panels)
        body = f"{selector} | {{{fields}}}"
    return f"jq -r {jq_filter_literal(body)} {args.bundle}"


def record_matches(rec: dict, args, skip_variant: bool = False) -> bool:
    if args.test_id is not None and rec.get("id") not in csv_values(args.test_id):
        return False
    suites = csv_values(args.suite)
    if suites and rec.get("suite") not in suites:
        return False
    variants = csv_values(args.variant)
    if variants and not skip_variant and not variant_selected(str(rec.get("variant", "")), variants):
        return False
    if args.expected is not None and rec.get("expected") != args.expected:
        return False
    if args.grep is not None:
        parts = [
            str(rec.get(k, ""))
            for k in (
                "id",
                "suite",
                "variant",
                "file",
                "src",
                "serialized",
                "mir",
                "error_module",
                "error_kind",
                "error_subkind",
                "error_message",
            )
        ]
        for entry in rec.get("codes", []):
            parts.append(str(entry.get("code", "")))
        if args.grep.lower() not in "\n".join(parts).lower():
            return False
    return True


class Emitter:
    def __init__(self, annotate: bool, pal: "Palette") -> None:
        self.annotate = annotate
        self.pal = pal
        self.emitted = False

    def begin_section(self, title: str | None = None) -> None:
        if self.emitted and not self.annotate:
            print("\n\n")
        self.emitted = True
        if self.annotate and title is not None:
            print(self.pal.cyan(f"--- {title} ---"))


def print_record(rec: dict, args, pal: Palette, tools_holder: list, work_dir: Path, emitter: Emitter) -> None:
    annotate = emitter.annotate
    if annotate:
        if emitter.emitted:
            print()
        print(
            pal.bold(
                f"== {rec.get('id', '?')}  {rec.get('variant', '?')}  "
                f"{rec.get('file', '?')}:{rec.get('line', '?')}  {rec.get('expected', '?')} =="
            )
        )
    if rec.get("serialized") is None:
        if annotate:
            for field in ("error_module", "error_kind", "error_subkind", "error_message"):
                if field in rec:
                    print(pal.yellow(f"{field}: {rec[field]}"))
        return
    codes = {c.get("name", ""): c for c in rec.get("codes", [])}
    available = set(codes) | {"serialized", "hir", "mir"}
    available |= {f"{name}-objdump" for name in codes if name in OBJDUMP_SOURCE_NAMES}
    if args.code is None:
        wanted = {f"{name}-objdump" if name in BLOB_CODE_NAMES else name for name in codes}
        wanted.add("serialized")
    else:
        wanted = expand_code_filter(args.code, available)
    if args.show_hir:
        wanted.add("hir")
    if args.show_mir:
        wanted.add("mir")
    if rec.get("src") and "hir" in wanted:
        emitter.begin_section("hir")
        print(rec["src"].rstrip("\n"))
    if rec.get("serialized") and "serialized" in wanted:
        emitter.begin_section("serialized")
        try:
            print(format_lisp(rec["serialized"]).rstrip("\n"))
        except FormatError:
            print(rec["serialized"].rstrip("\n"))
    if rec.get("mir") and "mir" in wanted:
        emitter.begin_section("mir")
        print(rec["mir"].rstrip("\n"))
    for name, entry in codes.items():
        if name in BLOB_CODE_NAMES:
            continue
        if name in wanted:
            emitter.begin_section(name)
            print(entry.get("code", "").rstrip("\n"))
    for name in BLOB_CODE_NAMES:
        entry = codes.get(name)
        if entry is None:
            continue
        if f"{name}-objdump" in wanted:
            blob = base64.b64decode(entry.get("code", ""))
            symbols = blob_symbols(entry)
            title = f"{name}-objdump ({len(blob)} bytes"
            if symbols:
                title += "; " + " ".join(f"{s}@0x{o:x}" for s, o in symbols)
            emitter.begin_section(title + ")")
            if tools_holder[0] is None:
                tools_holder[0] = Tools(args)
            for line in render_insns(disassemble(entry, rec, tools_holder[0], work_dir, f"view_{name}"), symbols):
                print(line)
        elif name in wanted:
            emitter.begin_section(name)
            print(entry.get("code", ""))
    for name in ("llvm", "llvm_s"):
        entry = codes.get(name)
        if entry is None or f"{name}-objdump" not in wanted:
            continue
        _, _, objdump_options = objdump_module().resolve_arch_config(rec, "auto", None)
        if tools_holder[0] is None:
            tools_holder[0] = Tools(args)
        insns = disassemble_llvm(
            entry.get("code", ""), rec, tools_holder[0], objdump_options, work_dir, f"view_{name}"
        )
        emitter.begin_section(f"{name}-objdump")
        for line in render_insns(insns, ()):
            print(line)


def cmd_view(args) -> int:
    pal = Palette(color_enabled(args))
    emitter = Emitter(
        annotate=args.annotate == "always" or (args.annotate == "auto" and sys.stdout.isatty()), pal=pal
    )
    records = load_bundle(args.bundle)
    selected = [rec for rec in records if record_matches(rec, args)]
    detailed = args.test_id is not None or args.code is not None
    if not detailed:
        rows = [record_header_fields(rec) for rec in selected]
        if rows:
            for line in format_header_rows(rows):
                print(line)
        print(f"{len(selected)} record(s)", file=sys.stderr)
        return 0
    if not selected:
        hints = []
        if args.variant is not None:
            others = [rec for rec in records if record_matches(rec, args, skip_variant=True)]
            present = sorted({str(rec.get("variant", "?")) for rec in others})
            if present:
                hints.append(f"variants matching the other filters: {', '.join(present)}")
        if args.test_id is not None:
            ids_by_suite: dict[str, list[int]] = {}
            for rec in records:
                suite, _, idx = str(rec.get("id", "")).partition(":")
                if idx.isdigit():
                    ids_by_suite.setdefault(suite, []).append(int(idx))
            for test_id in sorted(csv_values(args.test_id)):
                suite, sep, idx = test_id.partition(":")
                if not sep:
                    hints.append(f"{test_id}: expected <suite>:<index> format")
                elif suite not in ids_by_suite:
                    hints.append(f"{test_id}: no suite '{suite}'; suites in bundle: {', '.join(sorted(ids_by_suite))}")
                else:
                    distinct = sorted(set(ids_by_suite[suite]))
                    if len(distinct) <= 8:
                        shown = ", ".join(str(i) for i in distinct)
                    else:
                        shown = f"{distinct[0]}..{distinct[-1]}"
                    hints.append(f"{test_id}: suite '{suite}' has ids {shown}")
        die("no matching records" + ("; " + "; ".join(hints) if hints else ""))
    if args.jq:
        print(build_jq_command(args, selected))
        return 0
    if args.code is not None:
        available = {"hir", "mir", "serialized"}
        for rec in selected:
            for entry in rec.get("codes", []):
                name = entry.get("name", "")
                available.add(name)
                if name in OBJDUMP_SOURCE_NAMES:
                    available.add(f"{name}-objdump")
        expand_code_filter(args.code, available)
    limit = len(selected) if args.max is None else min(args.max, len(selected))
    with tempfile.TemporaryDirectory(prefix="simjit-bundle-view-") as tmp:
        work_dir = Path(tmp)
        tools_holder: list = [None]
        for rec in selected[:limit]:
            print_record(rec, args, pal, tools_holder, work_dir, emitter)
    if limit < len(selected):
        print(f"... {len(selected) - limit} more record(s); use --max", file=sys.stderr)
    return 0


def add_toolchain_args(parser) -> None:
    parser.add_argument(
        "--clang",
        default=None,
        help="clang executable; default: CLANG env, then the llvm-config installation, then PATH",
    )
    parser.add_argument(
        "--objdump",
        default=None,
        help="objdump executable; default: OBJDUMP env, then the llvm-config installation, then PATH",
    )
    parser.add_argument(
        "--color",
        choices=("always", "never", "auto"),
        default="auto",
        help="colorize output (default: auto = when stdout is a terminal)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bundle-view",
        description="Diff and view Simjit JSONL bundles produced by --dump-json.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_diff = sub.add_parser("diff", help="diff two bundles, symbol-relocation aware")
    p_diff.add_argument("old", type=Path)
    p_diff.add_argument("new", type=Path)
    p_diff.add_argument("--suite", action="append", help="restrict to suite(s), comma separated, repeatable")
    p_diff.add_argument("--variant", help="restrict to variant(s), comma separated")
    p_diff.add_argument(
        "--code",
        default="all",
        help="code names to compare: comma list, or groups blobs/text/all (default all; "
        "asmjit_asm listings compare with relocation placeholder lines filtered out)",
    )
    p_diff.add_argument("--max", type=int, default=20, help="max changed records to print")
    p_diff.add_argument("--all", action="store_true", help="print all changed records")
    p_diff.add_argument("--context", type=int, default=3, help="diff context lines")
    add_toolchain_args(p_diff)
    p_diff.set_defaults(func=cmd_diff)

    p_view = sub.add_parser("view", help="find records and print their code")
    p_view.add_argument("bundle", type=Path)
    p_view.add_argument("--grep", help="case-insensitive substring over record text")
    p_view.add_argument("--test-id", help="select record(s) by test id, comma separated, repeatable")
    p_view.add_argument("--suite", action="append", help="restrict to suite(s), comma separated, repeatable")
    p_view.add_argument(
        "--variant",
        help="restrict to variant(s), comma separated; values match whole dash-separated parts, "
        "so x86 matches x86-scalar and x86-vector, scalar matches x86-scalar and arm-scalar",
    )
    p_view.add_argument("--expected", help="restrict by expected: pass, bug, limitation")
    p_view.add_argument(
        "--code",
        default=None,
        help="panels to print: comma list of code names (asmjit = base64), machine-code views "
        "(llvm-objdump, asmjit-objdump and their _s forms), hir/serialized/mir, or groups "
        "blobs/objdump/text/all (default: code panels + serialized, asmjit shown disassembled)",
    )
    p_view.add_argument(
        "--annotate",
        choices=("always", "never", "auto"),
        default="auto",
        help="annotate output with record and section headers "
        "(default: auto = headers only when stdout is a terminal)",
    )
    p_view.add_argument("--show-hir", action="store_true", help="include the HIR panel")
    p_view.add_argument("--show-mir", action="store_true", help="include the MIR panel")
    p_view.add_argument("--max", type=int, default=None, help="max records to print in detail")
    p_view.add_argument(
        "--jq", action="store_true", help="print an equivalent jq command instead of the panels"
    )
    add_toolchain_args(p_view)
    p_view.set_defaults(func=cmd_view)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
