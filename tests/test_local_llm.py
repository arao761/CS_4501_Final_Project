import numpy as np
import pytest

from agentfp import cloud_sim
from agentfp.agent import PolicyError
from agentfp.local_llm_policy import InvalidReply, _element_kinds, _element_label, parse_reply
from agentfp.trace import Trace

KINDS = ["a", "button", "input[text]", "select", "input[password]", "a", "a", "a", "a", "a"]


def test_parse_reply_accepts_a_click():
    choice = parse_reply('{"action": "click", "element": 3, "text": "", "submit": false}', KINDS)
    assert choice == {"action": "click", "element": 3, "text": "", "submit": False}


def test_parse_reply_fills_missing_keys_and_normalises_case():
    choice = parse_reply('{"action": "Done"}', KINDS)
    assert choice["action"] == "done" and choice["element"] == -1 and choice["text"] == ""


@pytest.mark.parametrize("raw", [
    "click the login button",                        # not JSON
    '{"action": "hover", "element": 1}',             # not an action we support
    '{"action": "click", "element": 12}',            # element not on the page
    '{"action": "type", "element": -1, "text": "x"}',
    '{"action": "goto", "element": -1, "text": "login page"}',
    '{"action": "select", "element": 0, "text": "Paris"}',  # a link is not a menu
    '{"action": "type", "element": 1, "text": "x"}',        # nor is a button a text field
])
def test_parse_reply_rejects_unusable_answers(raw):
    with pytest.raises(InvalidReply):
        parse_reply(raw, KINDS)


def test_invalid_reply_ends_the_run_like_a_browser_error():
    assert issubclass(InvalidReply, PolicyError)


def test_parse_reply_accepts_typing_and_selecting_on_the_right_elements():
    assert parse_reply('{"action": "type", "element": 2, "text": "bob", "submit": true}', KINDS)["submit"]
    assert parse_reply('{"action": "select", "element": 3, "text": "Paris"}', KINDS)["text"] == "Paris"


def test_parse_reply_checks_menu_options_when_known():
    labels = ["", "", "", "Paris Boston Portland", "", "", "", "", "", ""]
    assert parse_reply('{"action": "select", "element": 3, "text": "boston"}', KINDS, labels)["text"] == "boston"
    with pytest.raises(InvalidReply, match="not an option"):
        parse_reply('{"action": "select", "element": 3, "text": "Cairo"}', KINDS, labels)


def test_element_label_finds_the_line():
    view = 'URL: x\nTitle: y\nElements:\n[0] a "Home"\n[1] button "Log in"'
    assert _element_kinds(view) == ["a", "button"]
    assert _element_label(view, 1) == 'button "Log in"'
    assert _element_label(view, 7) == ""


@pytest.fixture
def trace():
    t = np.array([0.0, 0.1, 0.2, 3.0, 3.1])
    return Trace(t, np.array([500, -1500, -1500, 400, -1200]))


CALLS = [{"start": 1.0, "end": 2.5, "prompt_bytes": 4000, "reply_bytes": 80},
         {"start": 4.0, "end": 5.0, "prompt_bytes": 3000, "reply_bytes": 70}]


def test_api_traffic_is_added_without_touching_the_browser_packets(trace):
    out = cloud_sim.with_api_traffic(trace, CALLS)
    assert len(out) > len(trace)
    assert np.all(np.diff(out.t) >= 0) and out.t[0] == 0
    # every original packet is still there
    for size in trace.size:
        assert (out.size == size).sum() >= (trace.size == size).sum()


def test_api_traffic_carries_the_prompt_out_and_the_reply_in(trace):
    t, size = cloud_sim.api_packets(CALLS)
    first = (t >= 1.0) & (t < 2.4)
    sent = size[first & (size > 0)].sum() - cloud_sim.HEADERS * (first & (size > 0)).sum()
    # handshake + request payload; at least the prompt itself goes out during the call
    assert sent >= 4000
    reply = (t >= 2.5) & (t < 3.0) & (size < 0)
    assert -size[reply].sum() >= 80 + cloud_sim.REPLY_ENVELOPE


def test_no_calls_means_no_change(trace):
    out = cloud_sim.with_api_traffic(trace, [])
    assert np.array_equal(out.size, trace.size)
