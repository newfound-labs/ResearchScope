import subprocess
from pathlib import Path


def test_frontend_paper_versions_node_suite():
    repo_root = Path(__file__).resolve().parent.parent
    test_file = repo_root / "tests" / "frontend" / "paper-versions.test.js"
    result = subprocess.run(
        ["node", "--test", str(test_file)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, (
        "Node paper-versions tests failed.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
