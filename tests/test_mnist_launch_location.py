"""Exercise the Bash launcher using a local Python stand-in."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("sibling", [True, False])
def test_launcher_preserves_paths_and_cli_tokens(tmp_path, sibling):
    bash = shutil.which("bash")
    if sys.platform == "win32":
        git = shutil.which("git")
        bash = Path(git).parents[1] / "bin/bash.exe" if git else None
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash required for the launcher test")

    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    example = tmp_path / "example files"
    example.mkdir()
    script = example / "run_pipeline.sh"
    shutil.copyfile(root / script.name, script)
    (example / "run_pipeline.py").write_text(
        "import json, sys, os\nprint(json.dumps([os.getcwd(), sys.argv[1:]]))\nsys.exit(37)\n",
        encoding="utf-8",
    )
    cwd = tmp_path / "caller files" if sibling else example
    cwd.mkdir(exist_ok=True)
    extra = ["--epochs", "15", "--output-dir", "my results"]
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    run = subprocess.run([str(bash), Path(os.path.relpath(script, cwd)).as_posix(), *extra],
                         cwd=cwd, env=env, capture_output=True, text=True)
    assert run.returncode == 37, run.stderr
    directory, argv = json.loads(run.stdout)
    assert Path(directory).resolve() == cwd.resolve()
    assert "--compute_energy" in argv
    assert argv[-len(extra):] == extra
