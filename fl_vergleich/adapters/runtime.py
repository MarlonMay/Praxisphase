"""Dispatch to the isolated framework environment from Windows or Linux."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def enter_framework_environment(framework, device=None):
    packages = {"flower": "flwr", "fedml": "fedml", "openfl": "openfl", "fate": "fate"}
    package = packages[framework]
    os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
    repo = Path(__file__).resolve().parents[1]
    env_name = ".venv-cuda" if device == "cuda" else ".venv"
    env_python = Path("fl-benchmark-spikes") / framework / env_name / "bin/python"
    python = Path.home() / env_python
    if os.name == "nt":
        wsl = ["wsl.exe", "-d", "Ubuntu", "--cd", str(repo), "--exec"]
        home = subprocess.check_output([*wsl, "printenv", "HOME"], encoding="utf-8").strip()
        command = [*wsl, f"{home}/{env_python.as_posix()}"]
    elif importlib.util.find_spec(package) is None or (device == "cuda" and python.is_file()
                                                      and Path(sys.executable) != python):
        if not python.is_file() or python == Path(sys.executable):
            raise RuntimeError(f"Run main.py using the {framework} virtual environment.")
        command = [str(python)]
    else:
        return
    raise SystemExit(subprocess.run([*command, "-m", "main", *sys.argv[1:]], cwd=repo).returncode)
