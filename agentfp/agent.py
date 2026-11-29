"""The browsing agent: an observe / decide / act loop over a Playwright page.

A policy decides the next action from the current page. Two policies exist:

* ScriptedPolicy replays the steps written for a task in tasks.py. It makes no
  model calls, so a session has no "thinking" pauses and no LLM API traffic.
* LLMPolicy (llm_policy.py) asks Claude for each step.
* LocalLLMPolicy (local_llm_policy.py) asks a local model through Ollama.

The loop itself does not know which one it is driving.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Protocol

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Locator, Page, sync_playwright

from .tasks import Action, Task

MAX_STEPS = 15
ACTION_TIMEOUT_MS = 12_000
NAVIGATION_TIMEOUT_MS = 30_000
IDLE_TIMEOUT_MS = 4_000


class PolicyError(RuntimeError):
    """The policy could not produce a usable next step; the run counts as failed."""


class Policy(Protocol):
    name: str

    def next_action(self, page: Page) -> Action | None:
        """Return the next step, or None when the task is finished."""


class ScriptedPolicy:
    name = "scripted"

    def __init__(self, steps: list[Action]):
        self._steps = iter(steps)

    def next_action(self, page: Page) -> Action | None:
        return next(self._steps, None)


@dataclass
class RunResult:
    ok: bool
    steps: int
    duration_s: float
    error: str = ""


def _visible(page: Page, selector: str) -> Locator:
    """Matches for `selector` that are actually shown.

    Plenty of pages keep a hidden duplicate of a heading or search box (sticky
    headers, mobile menus), and that copy is often the first match.
    """
    return page.locator(selector).locator("visible=true")


def _settle(page: Page) -> None:
    """Wait for the page to go quiet after an action, without insisting on it.

    Pages with polling or analytics never reach network idle, so a timeout
    here is normal and not a failure.
    """
    try:
        page.wait_for_load_state("load", timeout=NAVIGATION_TIMEOUT_MS)
        page.wait_for_load_state("networkidle", timeout=IDLE_TIMEOUT_MS)
    except PlaywrightError:
        pass


def execute(page: Page, action: Action) -> None:
    if action.kind == "goto":
        page.goto(action.target, wait_until="domcontentloaded", timeout=NAVIGATION_TIMEOUT_MS)
    elif action.kind == "click":
        matches = _visible(page, action.target)
        matches.first.wait_for(state="visible", timeout=ACTION_TIMEOUT_MS)
        # the script may ask for the 6th result on a page that only has 4
        index = min(action.nth, matches.count() - 1)
        matches.nth(index).click(timeout=ACTION_TIMEOUT_MS)
    elif action.kind == "fill":
        field = _visible(page, action.target).first
        field.fill(action.text, timeout=ACTION_TIMEOUT_MS)
        if action.submit:
            field.press("Enter")
    elif action.kind == "select":
        menu = page.locator(action.target).first
        try:
            menu.select_option(label=action.text, timeout=ACTION_TIMEOUT_MS)
        except PlaywrightError:
            # an LLM may name the option loosely ("paris" for "Paris"): take the
            # first option whose label contains the text
            labels = menu.locator("option").all_inner_texts()
            wanted = action.text.strip().lower()
            match = next((label for label in labels if wanted and wanted in label.lower()), None)
            if match is None:
                raise
            menu.select_option(label=match, timeout=ACTION_TIMEOUT_MS)
    elif action.kind == "scroll":
        for _ in range(3):
            page.mouse.wheel(0, 1200)
            page.wait_for_timeout(250)
    else:
        raise ValueError(f"unknown action kind {action.kind!r}")
    _settle(page)


def run_task(task: Task, policy: Policy, proxy: str, headless: bool = True) -> RunResult:
    """Run one task in a fresh browser and report whether it reached its goal.

    A new browser per run means no cache, cookies or open connections carry
    over from the previous trace.
    """
    started = time.time()
    steps = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chromium", headless=headless, proxy={"server": proxy},
        )
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()
            limit = getattr(policy, "max_steps", MAX_STEPS)
            while steps < limit:
                action = policy.next_action(page)
                if action is None or action.kind == "done":
                    break
                steps += 1
                try:
                    execute(page, action)
                except PlaywrightError as e:
                    # an LLM policy is told and tries something else; a script has no plan B
                    on_failure = getattr(policy, "action_failed", None)
                    if on_failure is None:
                        raise
                    on_failure(str(e).splitlines()[0])
            _visible(page, task.done_when).first.wait_for(state="visible", timeout=ACTION_TIMEOUT_MS)
            # policies that choose their own path also have to end on the goal page
            verify = getattr(policy, "verify", None)
            if verify is not None and not verify(page):
                return RunResult(False, steps, time.time() - started, f"goal not reached (ended on {page.url[:80]})")
            return RunResult(True, steps, time.time() - started)
        except (PlaywrightError, PolicyError) as e:
            reason = str(e).splitlines()[0][:200]
            return RunResult(False, steps, time.time() - started, reason)
        finally:
            browser.close()


def scripted_run(task: Task, proxy: str, rng: random.Random, headless: bool = True) -> tuple[str, RunResult]:
    """Convenience wrapper: draw a parameter, replay the script, return (param, result)."""
    param, _goal, steps = task.instantiate(rng)
    return param, run_task(task, ScriptedPolicy(steps), proxy, headless)
