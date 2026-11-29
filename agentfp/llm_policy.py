"""LLM-driven policy: Claude picks each browser step from a summary of the page.

Every step is one Messages API call. The model is shown the goal, the steps
taken so far and a numbered list of the visible interactive elements, and it
answers by calling the `act` tool. The call takes a second or more, which is
the "thinking" pause between page loads that the scripted policy does not have.

The API calls go straight to Anthropic, not through the capture relay, so a
capture of an LLM-driven run shows the pauses but not the API traffic itself.

Needs credentials for the Anthropic API (ANTHROPIC_API_KEY or an `ant auth
login` profile). The model can be changed with AGENTFP_MODEL.
"""

from __future__ import annotations

import os

import anthropic
from playwright.sync_api import Page

from .tasks import Action

MODEL = os.environ.get("AGENTFP_MODEL", "claude-opus-5-5")
MAX_ELEMENTS = 80
ELEMENT_ATTR = "data-agentfp-id"

SYSTEM = """You operate a web browser to complete a task for a user.

Each turn you are given the task, the steps taken so far, and the interactive \
elements visible on the current page, numbered. Call the `act` tool once with \
the single next step. Element numbers are only valid for the page you are \
shown. When the task is complete, call `act` with action "done"."""

ACT_TOOL = {
    "name": "act",
    "description": "Perform the next browser step.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["click", "type", "select", "scroll", "goto", "done"]},
            "element": {"type": "integer", "description": "Element number for click, type and select. Use -1 otherwise."},
            "text": {"type": "string", "description": "Text to type, option label to select, or URL for goto. Empty otherwise."},
            "submit": {"type": "boolean", "description": "For type: press Enter afterwards."},
        },
        "required": ["action", "element", "text", "submit"],
        "additionalProperties": False,
    },
}

# Numbers the visible interactive elements and returns a one-line description of each.
OBSERVE_JS = """
([attr, limit]) => {
  document.querySelectorAll(`[${attr}]`).forEach(e => e.removeAttribute(attr));
  const out = [];
  for (const el of document.querySelectorAll('a[href], button, input, select, textarea, [role=button]')) {
    if (out.length >= limit) break;
    const box = el.getBoundingClientRect();
    if (box.width < 2 || box.height < 2 || el.type === 'hidden') continue;
    const style = getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    // A text field is named by what it is for, not by what was typed into it,
    // and what was typed is shown separately (masked for passwords).
    const isField = el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' &&
      !['submit', 'button', 'reset', 'checkbox', 'radio', 'image'].includes(el.type));
    const name = isField
      ? (el.getAttribute('aria-label') || el.placeholder || el.name || el.id || '')
      : (el.innerText || el.value || el.getAttribute('aria-label') || el.title || el.name || el.id ||
         (typeof el.className === 'string' ? el.className : '') || '');
    let label = name.trim().replace(/\\s+/g, ' ').slice(0, 80);
    // icons with a counter or a single glyph ("1", "X"): add the id or class, which says what they are
    const hint = el.id || (typeof el.className === 'string' ? el.className.split(' ')[0] : '');
    if (!isField && label.length < 3 && hint) label = `${label} (${hint})`.trim();
    el.setAttribute(attr, out.length);
    const kind = el.tagName.toLowerCase() + (el.type && el.tagName === 'INPUT' ? `[${el.type}]` : '');
    let value = '';
    if (isField && el.value) value = el.type === 'password' ? ' value="********"' : ` value="${el.value.slice(0, 40)}"`;
    out.push(`[${out.length}] ${kind} "${label}"${value}`);
  }
  return out;
}
"""


def observe(page: Page) -> str:
    elements = page.evaluate(OBSERVE_JS, [ELEMENT_ATTR, MAX_ELEMENTS])
    return f"URL: {page.url}\nTitle: {page.title()}\nElements:\n" + "\n".join(elements)


def to_action(choice: dict) -> Action | None:
    """Translate the model's tool input into the agent's Action."""
    kind, text = choice["action"], choice["text"]
    selector = f"[{ELEMENT_ATTR}='{choice['element']}']"
    if kind == "done":
        return None
    if kind == "click":
        return Action("click", selector)
    if kind == "type":
        return Action("fill", selector, text=text, submit=choice["submit"])
    if kind == "select":
        return Action("select", selector, text=text)
    if kind == "goto":
        return Action("goto", text)
    return Action("scroll")


class LLMPolicy:
    name = "llm"

    def __init__(self, goal: str, start_url: str, client: anthropic.Anthropic | None = None):
        self.goal = goal
        self.start_url = start_url
        self.client = client or anthropic.Anthropic()
        self.history: list[str] = []

    def next_action(self, page: Page) -> Action | None:
        if not self.history:
            # the first step never needs a model call: go to the task's site
            self.history.append(f"goto {self.start_url}")
            return Action("goto", self.start_url)

        steps = "\n".join(f"{i}. {step}" for i, step in enumerate(self.history, 1))
        response = self.client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM,
            tools=[ACT_TOOL],
            output_config={"effort": "low"},
            messages=[{"role": "user",
                       "content": f"Task: {self.goal}\n\nSteps so far:\n{steps}\n\n{observe(page)}"}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"model declined the task: {response.stop_details}")
        call = next((block for block in response.content if block.type == "tool_use"), None)
        if call is None:
            return None  # the model answered in text, which means it considers the task finished

        choice = call.input
        self.history.append(" ".join(str(choice[k]) for k in ("action", "element", "text") if choice[k] not in ("", -1)))
        return to_action(choice)
