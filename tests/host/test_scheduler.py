"""Build the scheduler and layout regressions without a GPU toolkit."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("name", ["scheduler", "hopper_layout"])
def test_scheduler(tmp_path, name):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++17 compiler not installed")
    source = Path(__file__).with_name(f"{name}.cpp")
    exe = tmp_path / name
    subprocess.run([cxx, "-std=c++17", "-O2", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=15)


def test_concurrent_tiles(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler not installed")
    flags = [cxx, "-std=c++20", "-pthread"]
    probe = b"#include <atomic>\n#include <bit>\nstd::atomic_ref<unsigned>* x;"
    if subprocess.run([*flags, "-x", "c++", "-fsyntax-only", "-"], input=probe).returncode:
        pytest.skip("C++20 atomic_ref support required for concurrent tile test")
    source = Path(__file__).with_name("tiles.cpp")
    exe = tmp_path / "tiles"
    subprocess.run([*flags, "-O2", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=30)
