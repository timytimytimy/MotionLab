"""Run the training workflow from the project root."""

from motionlab.experiments.cli import main

if __name__ == "__main__":
    status = main()
    if type(status) is int:
        raise SystemExit(status)
