"""Compatibility wrapper for the RefCOCO+ visual grounding instance attack."""

import os
import sys


if __name__ == "__main__":
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tasks",
        "refcoco_plus",
        "targeted_grounding_attack.py",
    )
    os.execv(sys.executable, [sys.executable, script] + sys.argv[1:])
