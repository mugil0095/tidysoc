import pytest

from triagecrew.score import check_golden


def test_golden_check_passes_on_same_scores_and_names_the_mismatch():
    golden = {"1:2": 0.25, "3:4": 0.0}
    check_golden(lambda key: {"p_TP": golden[f"{key[0]}:{key[1]}"]}, golden)
    with pytest.raises(RuntimeError, match="1:2"):
        check_golden(lambda key: {"p_TP": 0.31 if key == ("1", "2") else 0.0}, golden)


def test_space_requirements_pin_the_training_versions(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("push_space", "scripts/push_space.py")
    push = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(push)
    reqs = push.requirements().splitlines()
    lock = [line for line in open("models/phase1/requirements-lock.txt").read().splitlines() if "==" in line]
    assert lock and all(pin in reqs for pin in lock)
    names = [r.split("==")[0].split(">=")[0].split("[")[0].lower() for r in reqs]
    assert len(names) == len(set(names))  # each package once: the pin replaces the loose requirement
