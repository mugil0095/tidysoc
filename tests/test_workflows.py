"""The deploy holds the Hugging Face token, so nobody else's code may ever start it."""
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def test_a_pull_request_from_a_fork_never_starts_the_deploy():
    """workflow_run matches the branch by name, and a fork's branch can be called main too."""
    condition = yaml.safe_load((WORKFLOWS / "deploy.yml").read_text(encoding="utf-8"))["jobs"]["deploy"]["if"]
    assert "github.event.workflow_run.event == 'push'" in condition
    assert "github.event.workflow_run.head_repository.full_name == github.repository" in condition


def test_only_the_deploy_uses_a_secret():
    assert [f.name for f in sorted(WORKFLOWS.glob("*.yml")) if "secrets." in f.read_text(encoding="utf-8")] == ["deploy.yml"]
