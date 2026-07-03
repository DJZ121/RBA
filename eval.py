"""Compatibility entry for retrieval targeted attacks.

The universal UAP evaluation path has been removed. New code lives in
tasks/retrieval/targeted_attack.py; this wrapper keeps old targeted attack commands
working while making the task-specific entry explicit.
"""

import os
import sys


def main():
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tasks",
        "retrieval",
        "targeted_attack.py",
    )
    raw_args = sys.argv[1:]
    if "--attack_mode" in raw_args and "universal" in raw_args:
        raise SystemExit(
            "Universal UAP evaluation has been removed. "
            "Use tasks/retrieval/targeted_attack.py for per-image targeted attacks."
        )
    if any(arg == "--attack_mode=universal" for arg in raw_args):
        raise SystemExit(
            "Universal UAP evaluation has been removed. "
            "Use tasks/retrieval/targeted_attack.py for per-image targeted attacks."
        )
    argv = []
    skip_next = False
    for arg in raw_args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--attack_mode":
            skip_next = True
            continue
        if arg == "--attack_mode=instance":
            continue
        argv.append(arg)
    os.execv(sys.executable, [sys.executable, script] + argv)


if __name__ == "__main__":
    main()
