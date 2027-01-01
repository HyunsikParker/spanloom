"""Build the offline C++17 interval kernel with the system compiler."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def build():
    root = Path(__file__).resolve().parent / "spanloom"
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        raise RuntimeError("Set CXX to the path of a C++17 compiler (Clang or GCC)")
    library = root / ("_span.dll" if sys.platform.startswith("win") else "_span.so")
    flags = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", "-fvisibility=hidden"]
    flags.append("-dynamiclib" if sys.platform == "darwin" else "-shared")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / library.name
        subprocess.run(
            [compiler, *flags, str(root / "kernel.cpp"), "-o", str(out)], check=True
        )
        os.replace(out, library)
    print("Built", library.name)


if __name__ == "__main__":
    build()
