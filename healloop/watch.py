"""File watcher: retrain automatically when a new run-to-failure file lands in data/incoming/.

    python -m healloop.watch            (Ctrl+C to stop)
Drop a file named train_<SUBSET>_<anything>.txt (C-MAPSS format) into data/incoming/.
"""
from __future__ import annotations

import re
import time

from healloop.config import INCOMING_DIR, ensure_dirs
from healloop.mlops.retrain import retrain

PATTERN = re.compile(r"train_(FD00[1-4])_.+\.txt$")


def main(poll_seconds: int = 5) -> None:
    ensure_dirs()
    print(f"Watching {INCOMING_DIR} for train_FD00x_*.txt files (Ctrl+C to stop)")
    seen: set[str] = set()
    while True:
        for p in sorted(INCOMING_DIR.glob("train_FD00*_*.txt")):
            m = PATTERN.search(p.name)
            if m and p.name not in seen:
                seen.add(p.name)
                time.sleep(1)  # let the copy finish
                print(f"New data: {p.name} -> retraining {m.group(1)}")
                rec = retrain(m.group(1), reason=f"new file {p.name}")
                print(f"  decision: {rec['decision']}")
                for c in rec["checks"]:
                    print("   ", c)
        time.sleep(poll_seconds)


if __name__ == "__main__":
    main()
