"""Cross-platform Cython build script supporting Native Windows (MSVC) and Linux/Colab (GCC).

Usage (after installing Visual Studio Build Tools C++ workload on Windows, or out-of-the-box on Colab):
    python setup_cython.py build_ext --inplace

Strict ABI Rules enforced for Windows LLP64 vs Linux LP64 parity:
1. All `.pyx` modules MUST use `libc.stdint.int64_t` (NEVER C `long`, which is 32-bit on Windows MSVC!).
2. Never use GCC-only `__int128`; use `muldiv64_ceil` quotient-remainder arithmetic.
3. Never enable `/fp:fast` or `-ffast-math`.
"""

from __future__ import annotations

from pathlib import Path
import sys
from setuptools import Extension, setup

try:
    from Cython.Build import cythonize
except ImportError as exc:
    raise SystemExit(
        "Cython is not installed. Run: python -m pip install cython>=3.0"
    ) from exc


IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    # MSVC cl.exe optimization flags: /O2 speed, /GL whole-program opt, /fp:precise strict IEEE
    COMPILE_ARGS = ["/O2", "/GL", "/fp:precise", "/W3"]
    LINK_ARGS = ["/LTCG"]
else:
    # GCC / Clang flags (Linux & Google Colab)
    COMPILE_ARGS = ["-O3", "-fno-fast-math", "-Wall"]
    LINK_ARGS = []


def collect_extensions() -> list[Extension]:
    root = Path(__file__).parent
    pyx_files = sorted(root.glob("src/**/*.pyx"))
    exts: list[Extension] = []
    for pyx in pyx_files:
        rel_mod = ".".join(pyx.relative_to(root).with_suffix("").parts)
        exts.append(
            Extension(
                name=rel_mod,
                sources=[str(pyx.relative_to(root))],
                extra_compile_args=COMPILE_ARGS,
                extra_link_args=LINK_ARGS,
            )
        )
    return exts


extensions = collect_extensions()
if not extensions:
    print(
        "[setup_cython] No .pyx kernel files registered yet (Phase 1 Cython target: "
        "src/matching/_fast_core.pyx combining LOB + integer double-entry ledger)."
    )
else:
    setup(
        name="quant_sim_exchange_kernels",
        ext_modules=cythonize(
            extensions,
            compiler_directives={
                "language_level": "3",
                "boundscheck": False,
                "wraparound": False,
                "cdivision": True,
                "initializedcheck": False,
            },
            annotate=True,  # Generates HTML hotspot report for both Windows & Colab inspection
        ),
    )
