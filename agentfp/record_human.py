"""Record a person doing one of the tasks, for the agent-vs-human comparison.

    python -m agentfp.record_human --task books_category

A normal browser window opens on the task's start page, routed through the
same relay and captured the same way as the agent. Do the task by hand, then
close the window. The trace is saved with policy "human".
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

from .capture import PacketCapture
from .relay import PortRange, RelayThread
from .tasks import BY_NAME
from .trace import append_manifest, init_manifest

SOCKS_PORT = 11095
PORTS = PortRange(47600, 48999)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True, choices=sorted(BY_NAME))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    task = BY_NAME[args.task]
    param, goal, _ = task.instantiate(random.Random())
    print(f"Your task: {goal}\nClose the browser window when you are done.")
    init_manifest(args.out)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.time()

    with RelayThread(SOCKS_PORT, PORTS) as relay, sync_playwright() as pw:
        with PacketCapture(PORTS) as capture:
            browser = pw.chromium.launch(channel="chromium", headless=False, proxy={"server": relay.url})
            page = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()
            page.goto(task.start_url)
            page.wait_for_event("close", timeout=0)
            browser.close()

    trace = capture.trace
    trace_id = f"direct-human-{task.name}-{int(started)}"
    rel_path = Path("traces") / "human" / task.name / f"{trace_id}.npz"
    trace.save(args.out / rel_path)
    append_manifest(args.out, {
        "trace_id": trace_id, "condition": "direct", "category": task.category, "site": task.site,
        "task": task.name, "policy": "human", "param": param, "steps": "",
        "duration_s": f"{time.time() - started:.2f}", "packets": len(trace),
        "started_at": started_at, "path": str(rel_path),
    })
    print(f"saved {len(trace)} packets to {rel_path}")


if __name__ == "__main__":
    main()
