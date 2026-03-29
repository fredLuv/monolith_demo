from pathlib import Path

from .simulation import run_demo


if __name__ == "__main__":
    run_demo(Path.cwd() / "run_output")
