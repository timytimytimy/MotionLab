"""Compatibility entry for train.py harvest."""

from motionlab.data.visits import harvest, harvest_one, selected

__all__ = ["harvest", "harvest_one", "selected"]
if __name__ == "__main__":
    import sys

    from motionlab.experiments.cli import main

    main(["harvest", *sys.argv[1:]])
