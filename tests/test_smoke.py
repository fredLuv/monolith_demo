from pathlib import Path

from monolith_demo import run_demo


def test_run_demo_smoke(tmp_path: Path) -> None:
    results = run_demo(tmp_path / "demo")
    assert results["requests"] == 420
    assert results["joined_examples"] > 0
    assert results["eval_auc"] >= 0.55
    assert results["failure_recoveries"] == 1
