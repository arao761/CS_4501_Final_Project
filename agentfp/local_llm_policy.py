"""LLM-driven policy that runs on a local model through Ollama.

The same observe / decide / act loop as `llm_policy.LLMPolicy`, but the model
(Qwen2.5 7B by default) runs on this machine, so it needs no API key and costs
nothing. Each step the model is shown the goal, the steps so far and the
numbered interactive elements of the page, and it answers with one JSON
action. Inference takes a second or more, so a session has real "thinking"
pauses between page loads, and the model's choices differ from run to run.

Because the model is local, its traffic never reaches the network: the capture
shows the pauses but no LLM API traffic. To study what a cloud-hosted agent
adds, every model call is logged (when it started and ended, prompt and reply
size) so `agentfp.cloud_sim` can later insert the API exchange an observer
would see into the trace.

Two departures from a fully autonomous agent, both to keep an 8B model on task:

* The policy stops as soon as the task's goal is reached (the success marker
  `done_when` is on the page and the URL checks `goal_url` / `via_url` in
  tasks.py pass), instead of trusting the model to say "done". Small models
  often keep clicking after finishing and wander off the goal page. The same
  check decides afterwards whether the run succeeded (`verify`).
* When an action fails in the browser (an element that cannot be clicked,
  a menu option that does not exist), the run carries on and the model sees
  the failure in its list of steps, as in any agent loop.
* A run may take at most a few steps more than the scripted version of the
  task (EXTRA_STEPS) before it counts as failed.
* A reply that is not a usable action (not JSON, an element that is not on
  the page, typing into a link) is sent back with the reason, up to twice,
  before the run counts as failed. The retries are model calls like any
  other and show up as pauses.

The model can be changed with AGENTFP_LOCAL_MODEL and the server with
OLLAMA_HOST.
"""

from __future__ import annotations

import json
import os
import random
import time
from urllib.parse import urljoin

import ollama
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page

from .agent import PolicyError
from .llm_policy import observe, to_action
from .tasks import Action, Task

MODEL = os.environ.get("AGENTFP_LOCAL_MODEL", "qwen2.5:7b")
EXTRA_STEPS = 4  # an LLM run may take this many more steps than the script before it counts as lost
MAX_HISTORY = 12
MAX_RETRIES = 2

SYSTEM = """You operate a web browser to complete a task for a user.

Each turn you get the task, the steps taken so far, and the interactive \
elements on the current page, numbered like [3]. Reply with ONLY a JSON object \
for the single next step, with these keys:

  "action":  one of "click", "type", "select", "scroll", "goto", "done"
  "element": the element number for click, type and select, otherwise -1
  "text":    the text to type, the option to select, or the URL for goto; otherwise ""
  "submit":  true to press Enter after typing, otherwise false

Rules:
- Element numbers are only valid for the page you are shown now.
- Fill each form field once, then click the button that submits the form.
- Use the exact usernames and passwords given in the task.
- Do not repeat a step that is already in the list of steps taken.
- When the task is complete, reply {"action": "done", "element": -1, "text": "", "submit": false}."""

ACTIONS = {"click", "type", "select", "scroll", "goto", "done"}


class InvalidReply(PolicyError):
    pass


TYPEABLE = ("input", "textarea")


def parse_reply(raw: str, kinds: list[str], labels: list[str] | None = None) -> dict:
    """Validate the model's JSON reply against the page and fill in missing keys.

    `kinds` is the tag of each numbered element ("a", "button", "input[text]",
    "select", ...), so a reply can be checked for typing into a link or
    selecting from something that is not a menu.
    """
    n_elements = len(kinds)
    try:
        choice = json.loads(raw)
    except json.JSONDecodeError as e:
        raise InvalidReply(f"not JSON: {raw[:80]!r}") from e
    if not isinstance(choice, dict):
        raise InvalidReply("reply is not an object")
    action = str(choice.get("action", "")).lower().strip()
    if action not in ACTIONS:
        raise InvalidReply(f"unknown action {action!r}")
    try:
        element = int(choice.get("element", -1))
    except (TypeError, ValueError):
        element = -1
    text = choice.get("text", "")
    text = "" if text is None else str(text)
    if action in ("click", "type", "select") and not 0 <= element < n_elements:
        raise InvalidReply(f"{action} needs an element in 0..{n_elements - 1}, got {element}")
    if action == "type" and not kinds[element].startswith(TYPEABLE):
        raise InvalidReply(f"element {element} is a {kinds[element]}, not a text field; you can only click it")
    if action == "type" and kinds[element].startswith(("input[submit]", "input[button]", "input[checkbox]")):
        raise InvalidReply(f"element {element} is a button; click it instead")
    if action == "select" and kinds[element] != "select":
        raise InvalidReply(f"element {element} is a {kinds[element]}, not a drop-down menu; click it instead")
    if action == "select" and labels is not None and text.strip().lower() not in labels[element].lower():
        raise InvalidReply(f"{text!r} is not an option of element {element}; its options are {labels[element]}")
    if action == "goto" and not text.startswith(("http", "/")):
        raise InvalidReply(f"goto needs a URL, got {text!r}")
    return {"action": action, "element": element, "text": text,
            "submit": bool(choice.get("submit", False))}


class LocalLLMPolicy:
    name = "local_llm"

    def __init__(self, task: Task, param: str, goal: str, script_steps: int,
                 model: str = MODEL, seed: int | None = None):
        self.task = task
        self.max_steps = script_steps + EXTRA_STEPS
        self.param = param
        self.goal = goal
        self.start_url = task.start_url
        self.visited: list[str] = []
        self.model = model
        self.seed = seed if seed is not None else random.randrange(2**31)
        self.client = ollama.Client()
        self.history: list[str] = []
        # one entry per model call: wall-clock start/end, prompt and reply size in bytes
        self.calls: list[dict] = []

    def verify(self, page: Page) -> bool:
        """Did the run end on the task's goal?"""
        self.visited.append(page.url)
        if not self.task.reached_goal(self.param, page.url, self.visited):
            return False
        try:
            return page.locator(self.task.done_when).locator("visible=true").count() > 0
        except PlaywrightError:
            return False

    def _ask(self, messages: list[dict]) -> str:
        started = time.time()
        response = self.client.chat(
            model=self.model, messages=messages, format="json",
            options={"temperature": 0.7, "seed": self.seed + len(self.calls), "num_predict": 120},
        )
        reply = response["message"]["content"]
        prompt_bytes = sum(len(m["content"].encode()) for m in messages)
        self.calls.append({"start": started, "end": time.time(),
                           "prompt_bytes": prompt_bytes, "reply_bytes": len(reply.encode())})
        return reply

    def action_failed(self, error: str) -> None:
        """The last action could not be carried out; the model sees this in its step list."""
        self.history[-1] += f"  (FAILED: {error[:120]})"

    def next_action(self, page: Page) -> Action | None:
        if not self.history:
            # the first step never needs the model: go to the task's site
            self.history.append(f"goto {self.start_url}")
            return Action("goto", self.start_url)
        if self.verify(page):
            return None

        view = _observe_settled(page)
        kinds = _element_kinds(view)
        if not kinds:  # the page has not rendered its controls yet
            page.wait_for_timeout(1500)
            view = observe(page)
            kinds = _element_kinds(view)
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(self.history[-MAX_HISTORY:], 1))
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Task: {self.goal}\n\nSteps so far:\n{steps}\n\n{view}"}]
        for attempt in range(MAX_RETRIES + 1):
            reply = self._ask(messages)
            try:
                choice = parse_reply(reply, kinds, _element_labels(view))
                break
            except InvalidReply as e:
                if attempt == MAX_RETRIES:
                    raise  # ends the run as a failure
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": f"That reply was not usable: {e}. "
                                                         "Answer again with one JSON action."}]

        if choice["action"] == "goto":
            choice["text"] = urljoin(page.url, choice["text"])  # the model may give a path
        label = _element_label(view, choice["element"])
        self.history.append(" ".join(x for x in (choice["action"], label, choice["text"]) if x))
        if os.environ.get("AGENTFP_DEBUG"):
            print(f"  [{self.task.name}] {self.history[-1]}", flush=True)
        return to_action(choice)


def _observe_settled(page: Page) -> str:
    """observe(), retried once if the page navigates away while it is being read."""
    try:
        return observe(page)
    except PlaywrightError:
        page.wait_for_load_state("load")
        return observe(page)


def _element_kinds(view: str) -> list[str]:
    """Tag of each numbered element in an observe() listing, e.g. 'input[text]'."""
    return [line.split("] ", 1)[1].split(" ", 1)[0] for line in view.splitlines() if line.startswith("[")]


def _element_labels(view: str) -> list[str]:
    """Visible text of each numbered element (for a menu, its options)."""
    return [line.split(" ", 2)[2] if line.count(" ") >= 2 else "" for line in view.splitlines() if line.startswith("[")]


def _element_label(view: str, element: int) -> str:
    """The description of element `element` in an observe() listing, for the history."""
    prefix = f"[{element}] "
    for line in view.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):]
    return ""
