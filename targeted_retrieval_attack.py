"""Compatibility wrapper for the retrieval targeted attack entry."""

import os
import sys


if __name__ == "__main__":
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tasks",
        "retrieval",
        "targeted_attack.py",
    )
    os.execv(sys.executable, [sys.executable, script] + sys.argv[1:])
