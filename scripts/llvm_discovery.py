# This file is part of Simjit project <https://simjit.org>
#
# See LICENSE for license and copyright information
# SPDX-License-Identifier: Zlib
#
# Runtime resolution of clang and objdump for the inspection tools
# (bundle-view.py, objdump-asmjit-json.py).
#
# clang: --clang flag or CLANG environment variable, then the clang shipped in
# the llvm-config installation, then PATH. objdump: --objdump flag or OBJDUMP
# environment variable, then llvm-objdump from the llvm-config installation,
# then GNU objdump, then llvm-objdump from PATH. When clang resolves without an
# explicit selection and its major version differs from llvm-config's, a
# mismatch warning is printed.

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

LLVM_CONFIG_CANDIDATES = ("llvm-config", "llvm-config-23", "llvm-config-22", "llvm-config-21", "llvm-config-20")


def which(name: str) -> str | None:
    return shutil.which(name)


def _executable(path: str) -> bool:
    candidate = shutil.which(path)
    return candidate is not None


def _run_version(program: str) -> str | None:
    try:
        output = subprocess.check_output([program, "--version"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"version\s+(\d+)", output)
    if match:
        return match.group(1)
    match = re.match(r"\s*(\d+)", output)
    return match.group(1) if match else None


def llvm_config_query() -> str | None:
    config = os.environ.get("LLVM_CONFIG")
    if config:
        return shutil.which(config)
    for candidate in LLVM_CONFIG_CANDIDATES:
        path = shutil.which(candidate)
        if path is not None:
            return path
    return None


def llvm_bindir() -> str | None:
    config = llvm_config_query()
    if config is None:
        return None
    try:
        bindir = subprocess.check_output([config, "--bindir"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return bindir or None


def resolve_clang(explicit: str | None) -> str:
    if explicit:
        path = shutil.which(explicit)
        if path is None:
            fail(f"clang not found: {explicit}")
        return path
    if os.environ.get("CLANG"):
        path = shutil.which(os.environ["CLANG"])
        if path is not None:
            return path
    bindir = llvm_bindir()
    if bindir:
        config = llvm_config_query()
        major = _run_version(config) if config else None
        candidates = [f"{bindir}/clang"]
        if major:
            candidates.append(f"{bindir}/clang-{major}")
        for candidate in candidates:
            if _executable(candidate):
                return candidate
    path = shutil.which("clang")
    if path is None:
        fail("clang not found; pass --clang, set CLANG, or install an LLVM providing llvm-config")
    return path


def resolve_objdump(explicit: str | None) -> str:
    if explicit:
        path = shutil.which(explicit)
        if path is None:
            fail(f"objdump not found: {explicit}")
        return path
    if os.environ.get("OBJDUMP"):
        path = shutil.which(os.environ["OBJDUMP"])
        if path is not None:
            return path
    bindir = llvm_bindir()
    if bindir:
        candidate = f"{bindir}/llvm-objdump"
        if _executable(candidate):
            return candidate
    for candidate in ("objdump", "llvm-objdump"):
        path = shutil.which(candidate)
        if path is not None:
            return path
    fail("objdump not found; pass --objdump, set OBJDUMP, or install an LLVM providing llvm-objdump")
    raise AssertionError("unreachable")


def clang_explicitly_selected(explicit: str | None) -> bool:
    return bool(explicit) or bool(os.environ.get("CLANG"))


def warn_clang_version_mismatch(clang: str) -> None:
    clang_version = _run_version(clang)
    if clang_version is None:
        return
    config = llvm_config_query()
    if config is None:
        return
    config_version = _run_version(config)
    if config_version is None or clang_version == config_version:
        return
    print(
        f"warning: clang ({clang}) is version {clang_version} but llvm-config ({config}) reports {config_version}; "
        "LLVM IR produced by a different LLVM version may fail to compile",
        file=sys.stderr,
    )


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)
