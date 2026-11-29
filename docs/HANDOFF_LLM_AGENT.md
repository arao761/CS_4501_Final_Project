# Handoff: the LLM-agent experiment (in progress)

Status as of 2026-11-29. The code is done and tested; data collection was
stopped early and the experiment has not been run on a full dataset. This file
says what exists, what the partial data looks like, and exactly what is left.

## Why this was added

The main study used a scripted agent (fixed click/type steps, no model). A
grader can fairly say that is plain website fingerprinting on a bot. This adds
an agent that is actually driven by an LLM, so we can answer the question the
proposal raised: do the model's "thinking" pauses and run-to-run variation make
an agent easier or harder to fingerprint than a script?

We had no Anthropic API key, so the agent uses a **free local model through
Ollama** (Qwen2.5 7B). No key or account is needed.

## What was built

| File | What it does |
|---|---|
| `agentfp/local_llm_policy.py` | The LLM agent. Each step it shows the model the goal, the steps so far and a numbered list of the page's buttons/links/fields, and the model answers with one JSON action. Invalid answers (typing into a link, a menu option that doesn't exist) are sent back with the reason, up to twice. Failed browser actions are shown to the model in its step list instead of ending the run. Every model call is logged (start, end, prompt and reply size). |
| `agentfp/cloud_sim.py` | The local model's traffic never touches the network. This adds the packets a **cloud** LLM API call would put on the wire (TLS handshake, prompt upload, reply download) at the logged call times, so we can compare "local agent" vs "cloud agent" traffic. Simulated, like the defenses. |
| `agentfp/tasks.py` | Every task now has `goal_url` / `via_url` regexes. The LLM picks its own path, and the old success check (`done_when` selector) is already true on the start page for several sites, so LLM runs must also end on the right URL. |
| `agentfp/agent.py` | Runner supports per-policy step limits, failed-action feedback, and a final `verify` for LLM runs. Select menus match option labels loosely. |
| `agentfp/llm_policy.py` | Page description fixed: text fields keep their name ("username") and show the typed value separately; icon links ("1", "X") get their id/class as a hint. Shared with the Claude policy. |
| `agentfp/collect.py` | New policies `local_llm` and `scripted_control`; `--max-attempts`; writes `<trace>.calls.json` next to LLM traces; logs every attempt (including failures) to `data/runs.csv`; workers now clean up tcpdump when stopped. |
| `experiments/run_llm_agent.py` | The experiment (6 questions, below). Writes `results/llm_agent.json`. |
| `experiments/make_figures.py` | Draws `llm_agent.png` and `llm_timeline.png` when `results/llm_agent.json` exists. |
| `tests/test_local_llm.py` | 16 new tests (reply parsing/validation, API-traffic simulation). All 35 tests pass. |

`scripted_control` is the same scripted agent under a separate label,
collected **at the same time** as the LLM runs, so the comparison is not
confounded by the day, the network or changed site content. It does not touch
the main `scripted` dataset, and none of the main results changed.

## Data collected so far

18 tasks on 12 sites (list in "Step 1"), chosen from a pilot as the ones the
7B model can usually finish.

- `local_llm`: 123 successful traces out of 146 attempts (84% success). Per
  task: 3 to 9 traces (medline_topics 3, blaze_search 4, sauce_view_item 4,
  wikivoyage_search 5, hn_comments 6, sauce_checkout 6, the rest 7 to 9).
- `scripted_control`: 266 successful out of 270, about 15 per task.

The experiment keeps a task only if both agents have at least
`MIN_PER_TASK = 8` traces, so **most tasks need a few more LLM runs** before
the analysis is meaningful.

## Preliminary results (NOT final, do not quote as results)

A dry run on the partial data (3 traces per task minimum, 3 folds, 14 tasks)
gave:

| | Site | Task |
|---|---|---|
| Scripted agent | 100% | 90% |
| LLM agent (local) | 100% | 88% |
| LLM agent + simulated API traffic | 100% | 86% |
| Classifier trained on the **old scripted** data, tested on LLM traces | 98% | 86% |

- Telling the LLM agent from the script: **92%** on tasks seen in training,
  **89%** on tasks never seen. The top feature is the longest idle gap, i.e.
  the model's thinking pause.
- LLM runs take about 3x longer (15 s vs 5 s per task). About 63% of an LLM
  session is the model thinking (about 3 s per call). Duration varies about
  4x more between runs (CV 0.21 vs 0.05).
- Defenses behaved about the same as on the scripted agent.

Tentative takeaway: the thinking pauses do **not** hide what the agent is
doing (site/task accuracy barely changes), but they make it easy to tell that
an LLM agent is the one browsing. Confirm this on the full data.

## What is left to finish (in order)

### Step 1: finish collection (about 30 to 40 minutes, unattended)

Prerequisites: Ollama running with the model pulled (`ollama pull qwen2.5:7b`),
tcpdump permission (`access_bpf` group on macOS), and the venv set up as in the
README. Run from the repo root; the two commands can run at the same time.

```bash
source .venv/bin/activate
TASKS="pta_login pta_session herokuapp_login herokuapp_session npr_story npr_text webscraper_computers webscraper_phones sauce_view_item sauce_checkout medline_search medline_topics wikivoyage_search blaze_search osm_search who_factsheet parabank_activity hn_comments"

# LLM agent: tops up to 12 successful runs per task, at most 25 attempts per task
python -m agentfp.collect --policy local_llm --runs 12 --max-attempts 25 --workers 3 --tasks ${=TASKS}

# matching scripted control, if any task has fewer than 12
python -m agentfp.collect --policy scripted_control --runs 12 --max-attempts 25 --workers 2 --first-worker 3 --tasks ${=TASKS}
```

(`${=TASKS}` splits the list in zsh; in bash use `$TASKS`.) The collector only
runs what is missing, so it is safe to stop (Ctrl-C) and rerun. Set
`AGENTFP_DEBUG=1` to print each step the model takes. Tasks the model can't
finish within 25 attempts simply end up with fewer traces and get dropped by
the experiment. That is fine; report them.

Check progress:

```bash
python -c "import csv,collections; print(collections.Counter(r['task'] for r in csv.DictReader(open('data/manifest.csv')) if r['policy']=='local_llm'))"
```

### Step 2: run the experiment and figures (about 5 minutes)

```bash
python -m experiments.run_llm_agent      # writes results/llm_agent.json
python -m experiments.make_figures       # adds results/figures/llm_agent.png and llm_timeline.png
python -m pytest tests
```

Look at the printed `dropped` task list and success rate.

### Step 3: write it up

1. **README:** add a section "LLM-driven agent" after "Defenses" with:
   - the fingerprinting table (site/task for scripted, LLM, LLM + API),
   - the transfer numbers (trained on the old scripted set → tested on LLM),
   - the detection numbers (seen/unseen tasks),
   - the variation numbers (duration, thinking time, steps),
   - the two figures,
   - the success rate per task (from `results/llm_agent.json` → `success_rate`).
2. **README, "Limitations":** replace the "agent is scripted" bullet with:
   the LLM agent is a 7B local model; it stops when a goal check passes rather
   than deciding on its own; the cloud-API traffic is simulated from logged
   call times and prompt sizes (real cloud agents send bigger prompts, e.g.
   screenshots, so this is conservative); call durations are local-model
   times, not cloud latency; only 18 of 30 tasks.
3. **README, "Running it":** add the Step 1/Step 2 commands and the Ollama
   requirement (`pip install ollama`, which is not yet in `requirements.txt`;
   add it).
4. **`docs/NOTEBOOK.md`:** add a section "8. LLM agent" with what happened:
   - llama3 8B finished about a third of the pilot tasks; switched to
     qwen2.5:7b (about 53% before the fixes below, 84% after);
   - the `done_when` selector was already true on start pages, so the
     goal-URL checks were added;
   - the page view showed typed values as field labels (the model typed the
     password into the username box), which was fixed;
   - failed actions are now fed back to the model;
   - collection stopped early on 2026-11-29 and was finished later.
   Also remove "LLM-driven agent" from "Things we did not get to".
5. **`docs/STUDY_GUIDE.md`:** add expected questions:
   - "Where is the AI part?"
   - "Why a local model?"
   - "Isn't the API traffic simulated?"
   - "Why can the observer tell it's an LLM?" (idle gaps)

### Optional, if time allows

- Collect the full 30 tasks or more runs per task (more attempts needed for
  the hard ones: bbc, books, hn_pages, nhs, osm_open, blaze_purchase).
- With an Anthropic API key, run the real cloud agent
  (`--policy llm`, `agentfp/llm_policy.py`). Its API calls go directly, not
  through the relay, so route the Anthropic client through the relay's SOCKS
  proxy first if you want them captured.
- Delete this file once the README covers everything.
