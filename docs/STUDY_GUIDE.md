# Study guide for the oral exam

Everything a team member should be able to explain without notes, with the
file to open for each. Numbers are from `results/` at the time of writing; if
you rerun the experiments, reread them from the JSON files.

## The project in four sentences

An AI agent browses the web for a user. Its traffic is encrypted, but anyone
on the path still sees how big each packet is, which way it is going and when.
We recorded 30 agent tasks on 15 sites many times and trained classifiers on
those sizes and times alone, and they recover the site almost always and the
exact task most of the time. Cheap defenses do not stop this; the ones that do
cost several times the original traffic.

## Threat model

- **Who:** a passive observer on the path. An ISP, the Wi-Fi operator, a VPN
  provider, or for Tor, whoever sees the link to the guard relay.
- **Sees:** per packet, the time, the size and the direction. Nothing else is
  in our dataset.
- **Does not do:** decrypt, inject, delay or drop anything.
- **Wants:** which site the agent went to, and what it did there.
- **Closed world:** the observer knows the agent did one of our 30 tasks. This
  is the easiest setting for the attacker and the standard starting point in
  the literature. In an open world (any site on the internet) the numbers
  would be lower. Juarez et al. 2014 is the paper to cite on why closed-world
  results overstate the real risk.

## Pipeline, file by file

| Step | File | What to be able to explain |
|---|---|---|
| Isolate the agent's traffic | `agentfp/relay.py` | Why a SOCKS relay with a reserved source port range, instead of Docker or root |
| Capture | `agentfp/capture.py` | 96 byte snaplen (headers only), pcap reduced to (time, signed size), pcap deleted |
| Tasks | `agentfp/tasks.py` | 5 categories x 3 sites x 2 tasks, and why that shape |
| Agent | `agentfp/agent.py`, `agentfp/llm_policy.py` | The observe/decide/act loop and the two policies |
| Collection | `agentfp/collect.py`, `agentfp/tor.py` | Round-robin schedule, discarding failed runs, how the Tor leg is captured |
| Features | `agentfp/features.py` | The seven feature families |
| Attacks | `agentfp/attacks.py`, `agentfp/cnn.py` | Random forest, k-NN, 1D CNN, and the two kinds of split |
| Defenses | `agentfp/defenses.py` | What each one hides and what it costs |
| Experiments | `experiments/` | Which script produces which number |

## Questions you should expect

**How do you know the capture contains only the agent's traffic?**
The browser is told to use a SOCKS5 proxy on loopback. That relay opens every
outgoing connection from a source port between 40000 and 48999, a range the OS
never hands out by itself (macOS ephemeral ports start at 49152). tcpdump's
filter is `tcp portrange <low>-<high>`. With the relay running and no agent,
a capture records 0 packets.

**Why not capture inside Docker as proposed?**
The Docker VM on the collection laptop had no working outbound network, and
per-process capture on macOS needs root. The relay gets the same isolation
with neither. The cost: no QUIC (SOCKS carries TCP only) and no DNS in the
traces. Details in `docs/NOTEBOOK.md`.

**What exactly is in a trace? Could it identify someone?**
Two arrays: seconds since the first packet, and signed IP length (+ out,
- in). No addresses, ports or payload. tcpdump never stores more than the
first 96 bytes of a packet, and the pcap is deleted as soon as it is parsed.

**How does the Tor condition work?**
We run our own tor client and set its `Socks5Proxy` option to the relay. The
browser talks to tor, tor talks to its guard relay through our relay, so the
captured packets are the tor-to-guard link. That is the link a local observer
sees. Each run asks tor for new circuits (`SIGNAL NEWNYM`). Note this is plain
Chromium over Tor, not Tor Browser, so none of Tor Browser's own protections
are present.

**What features does the random forest use?**
Seven families, 173 numbers per trace (`agentfp/features.py`):
1. volume: packet and byte counts per direction
2. packet sizes: mean, spread and percentiles per direction
3. timing: gaps between packets, duration, when half the packets had arrived
4. bursts: runs of same-direction packets, their lengths and byte totals
5. steps: the session cut at silences longer than 0.75 s, with bytes per step
6. first packets: the signed sizes of the first 30 packets
7. cumulative curve: the running signed byte total, resampled to 40 points
   (the CUMUL idea from Panchenko et al. 2016)

**Why does it work so well on site identification?**
Every site serves different pages from different servers, so the sizes differ
from the very first packets. With only the first 10 packets the forest is
already 96% right about the site. Those packets are the TCP and TLS
handshakes, and our best explanation (we did not test it directly) is that
the size of each server's handshake response, which includes its certificate
chain, is enough to separate most of these 15 sites.
Any single feature family reaches 95 to 99% by itself (see the ablation in
`results/depth.json`), which is why removing any one of them changes nothing.

**Is "which task" just "which site" again?**
Partly, and we measured how much. Task identification is 30 classes with two
tasks per site, so the classifier has to tell apart two tasks on the same
site. It gets 95%. The pair it cannot separate is the two webscraper.io tasks
(about 55% each), which are the same click sequence in different menu
sections. Timing is the most useful family for tasks, since a task is mostly
a number of steps and how long each takes.

**What is the held-out-site experiment and why does it matter?**
On a random split the category (shopping, account, travel, health, news) is
identified 100% of the time. But the test traces come from sites the model
trained on, so it can simply recognise the site and look up its category. In
`held_out_site_splits` each fold tests on one site per category that was never
in training. Accuracy drops to 55% for the random forest (chance is 20%), and
the CNN and k-NN fall to about chance. So most of the "category" signal is
site identity. What survives is uneven: news sites look alike (98% recall on
unseen news sites), travel does not transfer at all (12%).

**Why is the random forest as good as or better than the CNN?**
There are about 40 traces per task. Deep Fingerprinting was trained on
hundreds to thousands of traces per class. With little data, hand-built
summary statistics give a tree model a head start. The CNN matches the forest
on site (99.8%) and is a little behind on task (93% vs 95%).

**How are the models evaluated? What stops leakage?**
Stratified 5-fold cross-validation, reporting the mean and standard deviation
over folds. The k-NN's scaler is inside a scikit-learn pipeline so it is
fitted on training folds only. Runs are collected round-robin in shuffled
order so that no task is recorded in one block of time. Failed runs are
discarded, not labelled.

**Why retrain the attacker on defended traces?**
An attacker who knows a defense is deployed will train on defended traffic.
Testing an undefended model on defended traces measures how surprised the
model is, not how much information is left. Dyer et al. 2012 make this point
and show that padding-style countermeasures fail against a retrained attacker,
which is what we see too.

**What does each defense hide, and what did it cost?** (site accuracy, direct)

| Defense | Hides | Still leaks | Result |
|---|---|---|---|
| Packet padding | individual packet sizes | counts, order, timing, total volume | 99% at +96% bytes |
| Timing jitter | fine timing | everything about sizes and volume | 99.8% even with 1 s mean delay |
| Batching | sizes and timing inside a window | volume per window, number of windows | 99% at 4 s mean delay |
| Gap filling | how many steps a task has | everything about the real bursts | 99.7% at +773% bytes |
| Tamaraw-style | sizes, rates, exact volume | coarse volume per burst, burst count | 94% at 4x bytes, down to 32% at 100x |
| Constant rate | almost everything | session length rounded to 10 s | 36% to 19%, at 7x to 33x bytes |

The pattern: a defense only works once it hides total volume and the shape of
the cumulative curve, and hiding those means sending a lot of dummy traffic.
Nothing got the attacker under 40% for less than 7x the original bytes.

**Are the defense numbers realistic?**
They are simulations on recorded traces. Sizes and times are rewritten after
the fact. A real implementation would delay real requests, which changes how
servers and TCP respond, so true latency cost would be higher than we report.

**What are the limitations?** Say these before you are asked.
- The agent is scripted. It has no LLM "thinking" pauses and makes no LLM API
  calls, so the result is about automated browsing sessions, and whether an
  LLM agent's timing makes it easier or harder to fingerprint is not answered.
- Closed world, 15 sites, one vantage point, one afternoon. No test of whether
  a model trained today still works next month.
- Several of the 15 sites are tiny automation sandboxes that look nothing like
  each other, which makes site identification easy.
- No VPN condition, no agent-vs-human comparison, no LLM streaming side channel.
- No QUIC, no DNS (see the relay question).
- Tor: 340 traces. ParaBank never loaded through Tor and three tasks had too few
  successful runs to score, leaving 13 sites and 25 tasks. Tor numbers: site 92%,
  task 74%, and a direct-trained model scores only 36% on Tor traces.
- Direct and Tor collection ran at the same time on one laptop, so timing
  features carry some load noise.

**What are the implications?**
Delegating a task to an agent does not hide the task from the network. For
sensitive categories (health, banking) the site alone is the leak. Encryption
and even Tor reduce accuracy but do not remove the signal in a closed world.
Agent developers could shape traffic, but the defenses that work cost several
times the bandwidth, so the realistic options are routing through a shared
relay or accepting the leak for non-sensitive tasks.

## Terms to know

- **Website fingerprinting:** identifying a site from the size and timing
  pattern of encrypted traffic.
- **Closed world / open world:** attacker knows the candidate set / does not.
- **Burst:** consecutive packets in the same direction.
- **CUMUL:** features from the cumulative sum of signed packet sizes.
- **BuFLO:** constant-rate, fixed-size sending with dummy packets (Dyer et al.).
- **Tamaraw:** BuFLO variant with different rates per direction and padding to
  a multiple of L packets (Cai et al.).
- **Guard relay:** the first Tor relay; the only one a local observer sees.

## Commands to have run at least once yourself

```
python -m pytest tests                 # 19 tests
python -m demo.live --replay           # demo without network
python -m demo.live --task blaze_purchase
python -m experiments.run_attacks      # minutes on an Apple GPU; use --no-cnn on CPU (the CNN takes over an hour)
python -m experiments.run_defenses
python -m experiments.run_depth
python -m experiments.make_figures
```
