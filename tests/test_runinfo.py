import json
import subprocess

from chrl.runinfo import collect_run_info, write_run_info


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_commit_in_git_repo(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "f.txt").write_text("x")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init")
    info = collect_run_info(tmp_path)
    assert len(info["git_commit"]) == 40
    assert info["git_dirty"] is False


def test_no_git_gives_none(tmp_path):
    info = collect_run_info(tmp_path)
    assert info["git_commit"] is None
    assert info["python"].startswith("3.10")
    assert "torch" in info["packages"]


def test_write_creates_json(tmp_path):
    path = write_run_info(tmp_path, {"git_commit": None})
    assert path.name == "run_info.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"git_commit": None}
