"""Exercise the real Bash launchers without training, datasets or an SDK."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = [
    ("qvae_cell/scripts/train.sh", "train_qvae_cell.py", "--output-dir",
     "./outputs_100ep_sa_mse_split_q_rbm3e-4"),
    ("qvae_cell/scripts/train_v2.sh", "train_qvae_cell.py", "--output-dir",
     "./outputs_100ep_sa_mse_fullbm_batch_q_binpos"),
    ("qvae_cell/scripts/eval.sh", "evaluate_benchmark.py", "--metrics",
     "clustering,classification,scib,scgraph,dpt"),
    ("qvae_cell/scripts/eval_clustering.sh", "evaluate_benchmark.py", "--metrics",
     "clustering"),
    ("qvae_mnist/run_pipeline.sh", "run_pipeline.py", "--data-path", "./data"),
]


@pytest.fixture(scope="module")
def bash():
    executable = shutil.which("bash")
    if executable is None and os.name == "nt":
        git = shutil.which("git")
        if git:
            candidate = Path(git).resolve().parents[1] / "bin/bash.exe"
            if candidate.is_file():
                executable = str(candidate)
    if executable is None:
        pytest.skip("Bash is required to exercise the example launchers")
    return executable


@pytest.mark.parametrize("launcher,entrypoint,option,value", LAUNCHERS)
@pytest.mark.parametrize("origin", ["repository", "example", "scripts", "unrelated"])
def test_launchers_resolve_paths_and_preserve_arguments(
    bash, tmp_path, launcher, entrypoint, option, value, origin
):
    # A checkout containing spaces catches unquoted script-location expansions.
    checkout = tmp_path / "checkout with spaces"
    script = checkout / "example" / launcher
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "example" / launcher, script)
    example = checkout / "example" / Path(launcher).parts[0]
    shutil.copyfile(ROOT / "example" / Path(launcher).parts[0] / entrypoint,
                    example / entrypoint)
    capture = tmp_path / "arguments.bin"
    cwd = {"repository": checkout, "example": example,
           "scripts": script.parent, "unrelated": tmp_path}[origin]
    # Only replace the Python command; Bash still evaluates the actual script.
    command = r'''
python() {
    [[ "$PWD" -ef "$EXPECTED_DIR" ]] || return 97
    [[ -f "$1" ]] || return 98
    printf '%s\0' "$@" > "$CAPTURE"
}
export -f python
bash "$1"
'''
    result = subprocess.run(
        [bash, "-c", command, "launcher-test", script.as_posix()],
        cwd=cwd, env={**os.environ, "CAPTURE": capture.as_posix(),
                      "EXPECTED_DIR": example.as_posix()},
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""  # Includes malformed shebang/BOM errors.
    arguments = capture.read_bytes().decode().split("\0")[:-1]
    assert arguments[0] == entrypoint
    assert arguments[arguments.index(option) + 1] == value
    assert all("\r" not in argument for argument in arguments)
    if option == "--metrics":
        assert arguments[arguments.index("--h5ad") + 1] == (
            "./outputs_100ep_sa_mse_split_q_rbm3e-4/immune_kpp_qvae.h5ad"
        )


@pytest.mark.parametrize("launcher,entrypoint,option,value", LAUNCHERS)
def test_launchers_have_portable_shell_encoding(launcher, entrypoint, option, value):
    content = (ROOT / "example" / launcher).read_bytes()
    assert content.startswith(b"#!/bin/bash\n")
    assert b"\r" not in content


@pytest.mark.parametrize("launcher,entrypoint,option,value", LAUNCHERS)
def test_launchers_propagate_python_failure(bash, launcher, entrypoint, option, value):
    result = subprocess.run(
        [bash, "-c", 'python() { return 23; }; export -f python; bash "$1"',
         "launcher-test", (ROOT / "example" / launcher).as_posix()],
        cwd=ROOT, capture_output=True, text=True, timeout=20, check=False,
    )
    assert result.returncode == 23, result.stdout + result.stderr
