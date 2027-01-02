"""scripts/train_overnight.sh with a pretend GPU, a pretend Windows and a pretend train.py."""
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).parent.parent / "scripts/train_overnight.sh"
RUNS = ("memory_frames", "memory_actions", "own_pictures", "normal_more", "compass")
FAKE_TRAIN = """
import sys, torch, yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[2]).read_text())
ckpt = Path("checkpoints") / cfg["name"] / "last.pt"
assert ckpt.exists() == ("--resume" in sys.argv)
print("TRAINING", cfg["name"], "resume" if ckpt.exists() else "new")
ckpt.parent.mkdir(parents=True, exist_ok=True)
crash = Path("crash").exists()
torch.save({"step": cfg["steps"] // 2 if crash else cfg["steps"]}, ckpt)
sys.exit(1 if crash else 0)
"""


@pytest.fixture
def repo(tmp_path):
    for folder in ("scripts", "configs", "bin"):
        (tmp_path / folder).mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts")
    (tmp_path / "train.py").write_text(FAKE_TRAIN)
    for name in RUNS:
        (tmp_path / f"configs/{name}.yaml").write_text(f"name: {name}\nsteps: 1000\nckpt_minutes: 10\n")
    machine(tmp_path)
    return tmp_path


def machine(repo, gpu_mb=200, gpu_busy=0, windows_free_mb=12000):
    """What nvidia-smi and Windows will say."""
    for name, text in {"nvidia-smi": f"echo '{gpu_mb}, {gpu_busy}'",
                       "powershell.exe": f"printf 'MEM {windows_free_mb} 500\\r\\nGPU llama-server 3788\\r\\n'"}.items():
        (repo / "bin" / name).write_text(f"#!/bin/bash\n{text}\n")
        (repo / "bin" / name).chmod(0o755)


def run(repo, *args):
    env = {"PATH": f"{repo / 'bin'}:/usr/bin:/bin", "HOME": str(Path.home()), "RETRY_SECONDS": "0", "LOOK_SECONDS": "0"}
    done = subprocess.run(["bash", str(repo / "scripts/train_overnight.sh"), *args], env=env, text=True,
                          capture_output=True, cwd="/", timeout=60)
    return done.returncode, done.stdout


def saved(repo, name, step):
    (repo / "checkpoints" / name).mkdir(parents=True)
    torch.save({"step": step}, repo / "checkpoints" / name / "last.pt")


def test_resumes_the_first_run_then_starts_the_second_and_writes_a_log(repo):
    saved(repo, "memory_frames", 400)
    code, out = run(repo)
    assert code == 0 and out.index("TRAINING memory_frames resume") < out.index("TRAINING memory_actions new")
    log = (repo / "outputs/train_overnight.log").read_text()
    assert "TRAINING memory_actions new" in log and "ALL DONE" in log


def test_after_the_memory_runs_come_the_other_ones(repo):
    for name in RUNS[:2]:
        saved(repo, name, 1000)
    code, out = run(repo)
    assert code == 0 and "TRAINING memory" not in out
    assert out.index("TRAINING own_pictures new") < out.index("TRAINING normal_more new") < out.index("TRAINING compass new") < out.index("ALL DONE")


def test_running_it_again_skips_finished_work(repo):
    saved(repo, "memory_frames", 1000)
    saved(repo, "memory_actions", 300)
    code, out = run(repo)
    assert code == 0 and "TRAINING memory_frames" not in out and "TRAINING memory_actions resume" in out
    code, out = run(repo)
    assert code == 0 and "TRAINING" not in out and "ALL DONE" in out


@pytest.mark.parametrize("state, word", [({"gpu_mb": 3783}, "llama-server"), ({"gpu_busy": 80}, "GPU"),
                                         ({"windows_free_mb": 1600}, "memory")])
def test_stops_with_a_clear_message_and_trains_nothing(repo, state, word):
    machine(repo, **state)
    code, out = run(repo)
    assert code == 1 and "STOPPED" in out and word in out and "TRAINING" not in out


def test_a_crash_stops_before_the_second_run_and_the_next_try_continues(repo):
    (repo / "crash").touch()
    code, out = run(repo)
    assert code == 1 and "STOPPED" in out and "memory_actions new" not in out
    (repo / "crash").unlink()
    code, out = run(repo)
    assert code == 0 and "TRAINING memory_frames resume" in out


def test_a_damaged_checkpoint_is_reported_and_left_alone(repo):
    saved(repo, "memory_frames", 400)
    (repo / "checkpoints/memory_frames/last.pt").write_bytes(b"broken")
    code, out = run(repo)
    assert code == 1 and "STOPPED" in out and "TRAINING" not in out
    assert (repo / "checkpoints/memory_frames/last.pt").read_bytes() == b"broken"


def test_check_only_shows_the_plan(repo):
    saved(repo, "memory_frames", 400)
    code, out = run(repo, "--check")
    assert code == 0 and "TRAINING" not in out and "400 of 1000" in out


def test_two_copies_never_run_at_once(repo):
    (repo / "outputs").mkdir()
    with subprocess.Popen(["flock", str(repo / "outputs/train_overnight.lock"), "sleep", "20"]) as holder:
        subprocess.run(["sleep", "0.5"])
        code, out = run(repo)
        holder.terminate()
    assert code == 1 and "already running" in out and "TRAINING" not in out
