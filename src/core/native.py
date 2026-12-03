"""Build the checked C++20 engines in a caller-owned temporary directory."""
from pathlib import Path
import os
import shutil
import subprocess


def build(source, directory, *, shared=False):
    target = Path(directory) / ("check.exe" if os.name == "nt" else "check")
    if shared:
        target = Path(directory) / ("cosets.dll" if os.name == "nt" else "cosets.so")
    env = os.environ.copy()
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if os.name == "nt" and not compiler:
        compiler = shutil.which("cl")
        if not compiler:
            locator = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            install = subprocess.check_output([str(locator), "-latest", "-products", "*", "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
            setup = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
            if not setup.is_file():
                raise RuntimeError("Install an x64 C++20 compiler or set CXX.")
            text = subprocess.check_output(f'call "{setup}" >nul && set', shell=True, encoding="mbcs")
            env = dict(line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("="))
            compiler = shutil.which("cl", path=next(value for key, value in env.items() if key.upper() == "PATH"))
    if not compiler:
        raise RuntimeError("Install a C++20 compiler or set CXX.")
    if Path(compiler).stem.lower() in ("cl", "clang-cl"):
        cmd = [compiler, *(["/LD"] if shared else []), "/nologo", "/O2", "/std:c++20", "/EHsc", str(source), "/Fe:" + str(target)]
    else:
        cmd = [compiler, *(["-shared","-fPIC"] if shared else []), "-O2", "-std=c++20", str(source), "-o", str(target)]
    proc = subprocess.run(cmd, cwd=directory, env=env, text=True, capture_output=True, errors="replace")
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return target
