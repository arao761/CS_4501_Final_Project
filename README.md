# Fingerprinting AI Browsing Agents from Encrypted Network Traffic

CS 4501 final project.

When an AI agent browses the web for you, its traffic is encrypted, but anyone
on the network path still sees the size, direction and timing of every packet.
We asked whether that is enough to tell which sites the agent visited and what
it was doing there, whether Tor hides it, and what it costs to defend against.

**Short answer.** In a closed world of 30 tasks on 15 sites, a random forest
that sees only packet sizes and times identifies the site 99.8% of the time
and the exact task 95% of the time. Through Tor it still gets the site 92% of
the time. Padding, jitter and batching do not help against an attacker who
retrains on defended traffic. Getting the attacker below 40% on site took at
least 7x the original bytes.

## Results

All numbers are 5-fold cross-validated accuracy, mean ± standard deviation
across folds. "Majority" is the accuracy of always guessing the commonest class.

### What the observer can infer

| Question | Classes | Random forest | k-NN | 1D CNN | Majority |
|---|---|---|---|---|---|
| **Direct** (1,188 traces) | | | | | |
| Which site | 15 | **99.8 ± 0.2** | 97.6 ± 0.5 | 99.8 ± 0.2 | 6.7 |
| Which task | 30 | **95.0 ± 1.5** | 77.9 ± 2.1 | 92.6 ± 2.2 | 3.4 |
| Which category | 5 | **100.0 ± 0.0** | 98.0 ± 0.8 | 99.8 ± 0.2 | 20.1 |
| Which category, sites never seen in training | 5 | **55.1 ± 8.8** | 23.0 ± 18.0 | 23.7 ± 4.8 | 20.1 |
| **Tor** (330 traces) | | | | | |
| Which site | 13 | **92.4 ± 1.7** | 64.5 ± 4.8 | 90.0 ± 3.0 | 8.8 |
| Which task | 25 | **74.2 ± 4.0** | 45.5 ± 3.5 | 64.8 ± 5.4 | 4.5 |
| Which category | 5 | 92.7 ± 3.8 | 74.2 ± 5.1 | **93.6 ± 2.0** | 24.8 |
| Which category, sites never seen in training | 5 | 29.5 ± 16.6 | 19.2 ± 2.2 | 47.3 ± 14.8 | 22.0 |

![attack accuracy](results/figures/attack_accuracy.png)

What we take from this:

- **The site leaks almost completely**, directly and through Tor.
- **The task leaks too.** Each site has two tasks, so 95% on 30 classes means
  the classifier usually separates two different jobs on the same site. The
  exception is the two webscraper.io tasks (F1 about 0.55 each), which are the
  same click sequence in different menu sections.
- **"Category" is mostly site identity.** It is 100% when the test sites were
  seen in training and 55% when they were not. What transfers is uneven: unseen
  news sites are recognised as news 98% of the time, unseen travel sites 12%.
  The CNN and k-NN are at chance on unseen sites. We would not claim that a
  task category has a traffic signature of its own from this data.
- **Tor reduces accuracy but does not remove the signal.** A model trained on
  direct traffic does not transfer to Tor (36% on site); the attacker has to
  collect Tor traces to train on, and then gets 92%.
- **The random forest matches or beats the CNN.** With about 40 traces per
  task there is too little data for the CNN to pull ahead.

### Why it works, and how little the observer needs

![depth](results/figures/depth.png)

- One training trace per task is enough for 97% on site; five is enough for
  91% on task.
- The first 10 packets of a session give 96% on site. The task needs most of
  the session (49% after 10 packets, 95% after 3,000).
- Any single feature family identifies the site at 95 to 99% by itself, so no
  one family is necessary. For the task, timing is the most useful family
  (92% alone, and the only one whose removal costs accuracy: 95.0 to 92.5).

| Feature family | Site, only this | Site, without it | Task, only this | Task, without it |
|---|---|---|---|---|
| packet sizes | 99.1 | 99.7 | 80.4 | 94.9 |
| cumulative curve | 98.8 | 99.9 | 91.2 | 94.0 |
| bursts | 98.3 | 99.8 | 81.6 | 95.0 |
| volume | 98.2 | 99.9 | 90.5 | 95.4 |
| timing | 97.8 | 99.8 | 91.6 | 92.5 |
| first 30 packets | 97.6 | 99.8 | 63.6 | 95.4 |
| steps | 94.7 | 99.8 | 86.0 | 95.8 |

### Defenses

Each defense rewrites the recorded traces as the observer would have seen
them, and the random forest is **retrained on the defended traces** before
scoring. Direct condition, site identification (99.8% undefended):

| Defense | Setting | Site accuracy | Extra bytes | Mean delay |
|---|---|---|---|---|
| Packet padding | every packet to 1500 B | 99.2 | +96% | 0 |
| Timing jitter | up to 2 s per packet | 99.8 | 0 | 1.0 s |
| Batching | 5 s windows | 98.7 | +1% | 4.1 s |
| Gap filling | ~1 MB dummy load per idle gap | 99.7 | +773% | 0 |
| Tamaraw-style | pad to multiple of 50 packets | 93.6 | +334% | 0.75 s |
| Tamaraw-style | multiple of 500 | 82.2 | +1,192% | 0.75 s |
| Tamaraw-style | multiple of 2,000 | 45.4 | +2,564% | 0.75 s |
| Tamaraw-style | multiple of 8,000 | 32.4 | +10,011% | 0.75 s |
| Constant rate | 1 packet / 20 ms each way | 35.9 | +632% | 14.6 s |
| Constant rate | 1 packet / 8 ms | 26.3 | +1,561% | 5.2 s |
| Constant rate | 1 packet / 4 ms | 19.1 | +3,165% | 2.2 s |

![defense tradeoff](results/figures/defense_tradeoff.png)

The cheap defenses change what individual packets look like but leave the
total volume and the shape of the session intact, and that is what the
classifier uses. Only shaping that hides volume works, and it is expensive:
the cheapest setting that got site accuracy under 40% (constant rate at one
packet per 20 ms) sent 7x the bytes and held data back 15 s on average.
Overheads look especially large here because many of our sessions are small
(median 1,046 packets), so padding to a fixed amount multiplies them.

Full per-class precision and recall, confusion matrices and feature
importances are in `results/attacks.json` and `results/figures/`.

## How it works

```
user task ─> agent (Playwright + policy) ─> SOCKS relay ─> internet
                                              │  source ports 40000-48999
                              tcpdump on the Wi-Fi interface,
                              filter: tcp portrange 40000-48999
                                              │
                         trace = (time, signed size) per packet
                                              │
                   features / raw sequence ─> classifier ─> site, task
```

- **Isolation without root.** The browser goes through a local SOCKS5 relay
  that opens every real connection from a reserved source port range, and
  tcpdump filters on that range. An idle capture records 0 packets.
- **Metadata only.** tcpdump keeps 96 bytes per packet (headers). Each pcap is
  reduced to packet times and signed sizes, then deleted. The dataset contains
  no addresses, ports or payload.
- **Tor.** A private tor client reaches its guard through the same relay, so
  the capture is the tor-to-guard link, which is what a local observer sees.
- **Tasks.** 5 categories x 3 sites x 2 tasks, each run with a randomly drawn
  parameter (search term, product, route). Runs are interleaved round-robin
  and failed runs are discarded.

## Repository layout

```
agentfp/        relay, capture, tasks, agent, collection, features, attacks, defenses
experiments/    scripts that produce everything in results/
demo/           live and replay demo
tests/          19 unit tests
data/           manifest.csv and the scrubbed traces (1,188 direct, 340 Tor)
results/        JSON results and figures
docs/           NOTEBOOK.md (what we tried, in order) and STUDY_GUIDE.md
```

## Running it

Requires Python 3.11+, tcpdump with capture permission, and for collection,
Chromium via Playwright and `tor`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium

python -m pytest tests

# reproduce the results from the included dataset
python -m experiments.run_attacks      # add --no-cnn without a GPU: the CNN takes over an hour on CPU
python -m experiments.run_defenses
python -m experiments.run_depth
python -m experiments.make_figures

# collect more data
python -m agentfp.collect --condition direct --runs 40 --workers 3
python -m agentfp.collect --condition tor --runs 15 --workers 2 --first-worker 3
```

### Demo

```bash
python -m demo.live                           # run a random task live, then guess it
python -m demo.live --task blaze_purchase
python -m demo.live --replay                  # held-out saved trace, no network needed
python -m demo.live --replay --defense tamaraw-style
```

The demo prints what the observer captured (packet counts, bytes, an activity
timeline), then its top three guesses for site, category and task, then the
real task.

## Limitations

- **In progress: an LLM-driven agent** (local model via Ollama) has been added; see `docs/HANDOFF_LLM_AGENT.md`.
- **The agent is scripted, not LLM-driven.** It replays written steps, so
  there are no model "thinking" pauses and no LLM API traffic. An LLM policy
  exists (`agentfp/llm_policy.py`) and its page-reading half is exercised, but
  we had no API key, so it has never made a live call and no traces were
  collected with it. Our results are about automated browsing sessions.
  Whether an LLM agent's timing makes it easier or harder to fingerprint is
  open. The LLM policy also calls the API directly, not through the relay, so
  even with a key its API traffic would be missing from the capture; only the
  pauses would show.
- **Timing partly reflects our agent's wait rule.** After each step the agent
  waits up to 4 s for the page to go quiet. Pages that never do (saucedemo.com)
  get a fixed 4 s per step, with or without the relay. A different agent would
  have different pauses.
- **Closed world.** The observer knows the 30 candidate tasks. Real accuracy
  against arbitrary browsing would be lower.
- **Easy site set.** Several sites are small automation sandboxes that look
  nothing like one another.
- **One afternoon, one network, one machine.** No test of whether a model
  still works weeks later or from another vantage point. Direct and Tor
  collection ran at the same time, which adds noise to timing.
- **No VPN condition.** There was no VPN on the collection machine and we did
  not simulate one.
- **No agent-vs-human comparison.** The recorder
  (`python -m agentfp.record_human`) and the experiment
  (`experiments/run_agent_vs_human.py`) are written, but no human sessions
  were recorded and the recorder has not been tested end to end.
- **No QUIC or DNS in the traces.** A SOCKS proxy carries TCP only, and the
  relay does the name lookups.
- **Tor set is smaller and incomplete.** 340 traces. ParaBank never loaded
  through Tor, and three tasks (both blazedemo.com tasks and one Wikivoyage
  task) had too few successful runs to score, leaving 13 sites and 25 tasks.
  This is Chromium over Tor, not Tor Browser.
- **Defenses are simulated on recorded traces.** They do not model how servers
  or TCP react to delay, so latency costs are lower bounds. They were scored on
  the direct condition only.
- **The LLM streaming side channel** (optional in the proposal) was not attempted.

## Ethics

All traffic is our own. Every site is either a public sandbox built for
automation practice, used with its published demo credentials, or a public
information site that we only read, at a low request rate. No real accounts
were used and no third-party traffic was captured. The dataset holds packet
sizes and times only.

## Sources

**Papers the methods come from**

- A. Hintz. "Fingerprinting Websites Using Traffic Analysis." PET 2002.
- D. Herrmann, R. Wendolsky, H. Federrath. "Website Fingerprinting: Attacking
  Popular Privacy Enhancing Technologies with the Multinomial Naive-Bayes
  Classifier." CCSW 2009.
- K. Dyer, S. Coull, T. Ristenpart, T. Shrimpton. "Peek-a-Boo, I Still See
  You: Why Efficient Traffic Analysis Countermeasures Fail." IEEE S&P 2012.
  (BuFLO; retraining the attacker on defended traffic.)
- T. Wang, X. Cai, R. Nithyanand, R. Johnson, I. Goldberg. "Effective Attacks
  and Provable Defenses for Website Fingerprinting." USENIX Security 2014.
  (k-NN attack.)
- X. Cai, R. Nithyanand, T. Wang, R. Johnson, I. Goldberg. "A Systematic
  Approach to Developing and Evaluating Website Fingerprinting Defenses."
  CCS 2014. (Tamaraw.)
- M. Juarez, S. Afroz, G. Acar, C. Diaz, R. Greenstadt. "A Critical Evaluation
  of Website Fingerprinting Attacks." CCS 2014. (Limits of closed-world results.)
- J. Hayes, G. Danezis. "k-fingerprinting: A Robust Scalable Website
  Fingerprinting Technique." USENIX Security 2016. (Random forest features.)
- A. Panchenko et al. "Website Fingerprinting at Internet Scale." NDSS 2016.
  (CUMUL features.)
- P. Sirinam, M. Imani, M. Juarez, M. Wright. "Deep Fingerprinting: Undermining
  Website Fingerprinting Defenses with Deep Learning." CCS 2018. (CNN on raw
  sequences.)
- R. Weiss, D. Ayzenshteyn, G. Amit, Y. Mirsky. "What Was Your Prompt? A Remote
  Keylogging Attack on AI Assistants." USENIX Security 2024. (Token-length
  side channel; motivation only.)

No code from these papers or their repositories was used; the features,
attacks and defenses here are our own implementations of the ideas.

**Tools and libraries**

Python 3.13, Playwright and Chromium (browser automation), tcpdump/libpcap
(capture), Tor 0.4.x (Tor condition), dpkt (pcap parsing), NumPy,
scikit-learn (random forest, k-NN, cross-validation), PyTorch (CNN),
Matplotlib (figures), pytest, the Anthropic Python SDK (LLM policy).

**Sites used as targets**

books.toscrape.com, webscraper.io test sites, saucedemo.com,
the-internet.herokuapp.com, practicetestautomation.com, ParaBank
(parabank.parasoft.com), en.wikivoyage.org, blazedemo.com, openstreetmap.org,
medlineplus.gov, nhs.uk, who.int, news.ycombinator.com, bbc.com, npr.org.

**Use of generative AI**

The team chose the project topic, research question and threat model, and
directed the work. The implementation in this repository (capture pipeline,
agent, experiments, figures and documentation) was developed with Claude Code,
Anthropic's AI coding assistant, working from our project description. We ran
and reviewed the experiments, and we are responsible for the results and
conclusions reported here.
