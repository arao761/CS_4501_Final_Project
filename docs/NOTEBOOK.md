# Lab notebook

What we tried, in the order we tried it, including the parts that did not
work. Numbers quoted here are from the stage they describe; final numbers are
in the README and `results/`.

## 1. Getting a clean capture

**Goal.** Record only the agent's packets, with nothing else from the laptop
mixed in, and without root.

**Attempt 1: Docker.** The proposal put the browser, tcpdump and tor in one
container so a capture on the container's interface would be clean by
construction. The image would not even pull: the Docker VM (Colima) on the
collection laptop had no outbound connectivity. We traced this later to the
network itself (see 3) and did not want to restart a VM that was running other
things, so we dropped the container.

**Attempt 2: per-process capture on macOS.** Apple's tcpdump can filter by
process through the `pktap` pseudo-interface. It needs root
(`ioctl(SIOCIFCREATE): Operation not permitted`), which we did not have.

**What worked: a local relay with a reserved port range.** The browser talks
SOCKS5 to a relay on loopback (`agentfp/relay.py`). The relay opens the real
connection from a source port in a range we reserve (40000 upward, below the OS
ephemeral range). tcpdump on the Wi-Fi interface with `tcp portrange` then sees
the agent's real packets and nothing else. Reading packets only needs
membership of `access_bpf`, not root.

**Check.** An idle capture with the relay running records 0 packets. One page
fetch through it records about 1,000 packets and 1.35 MB, matching the size
curl reports.

**What this changes compared with the proposal.**
- The browser cannot use QUIC through a SOCKS proxy, so everything is
  HTTP/2 over TCP. A real agent would use HTTP/3 on some of these sites.
- DNS lookups are made by the relay and are not in the traces.
- The relay copies bytes; it does not re-time or re-size anything on purpose,
  but the kernel may segment slightly differently than the browser would have.

## 2. A capture bug that looked like a network problem

The first full pilot returned traces with 0 packets while standalone tests
worked. Two separate causes:

- Some hosts publish several addresses and one does not answer from our
  network. The relay only tried the first. It now walks the list like a browser.
- IPv4 on the collection network drops out for stretches while IPv6 keeps
  working (`curl -4` timed out for example.com in the same minute `curl -6`
  succeeded). The relay was IPv4-only. It is now dual-stack, and the parser
  takes packet direction from the TCP source port instead of comparing
  addresses, so both families go through one code path.

## 3. Throughput

Each run spent about 5 extra seconds after the page had finished. tcpdump only
handles the interrupt signal when its next read returns, and with a narrow
filter on a quiet connection that takes seconds. Because `-U` flushes every
packet as it is written, we now kill tcpdump after half a second and tolerate a
truncated last record. Collection went from about 10 to about 23 runs a minute.

While restarting the workers for that fix we killed tcpdump under runs that
were in progress, which produced traces that were labelled as successful but
cut short. We deleted every trace started in the two affected windows (62
traces) rather than try to tell which were intact.

## 4. Choosing tasks and sites

- Big retail and airline sites block headless browsers and Tor exits, so the
  catalogue uses automation sandboxes (books.toscrape.com, saucedemo.com,
  blazedemo.com, ParaBank and others) and public reference sites we only read.
- First catalogue draft had one site per category. Then "which category" and
  "which site" would be one question, so every category got three sites and
  every site two tasks.
- 25 of 30 scripts passed the first pilot. Fixes: an expired TLS certificate on
  one demo bank (replaced with ParaBank), pages with a hidden duplicate of the
  heading or search box that came first in the DOM (the agent now only acts on
  visible matches), and two selector mistakes.

## 5. First results and what they made us check

With 68 traces the random forest already identified the site 97% of the time.
Category was 93% on a random split, which looked like the headline result.
On a split where the test sites were never seen in training it fell to roughly
chance. So at that point the "task category" signal was really the site
signal, and we report both numbers side by side.

The CNN was far behind the forest at that size (about 50% on site). We kept it
in the comparison instead of dropping it.

## 6. Defenses

- First sweep: padding, jitter, batching and gap filling barely moved an
  attacker who retrains on defended traces (still above 93% on site).
  Evaluating the undefended model on defended traces would have made them look
  effective, which is the mistake we were warned about in the literature.
- Constant-rate shaping worked (18 to 31% on site) but at 7x to 33x the bytes.
- That left a hole in the middle of the curve, so we added Tamaraw-style
  shaping: fixed rates only while there is data, with packet counts padded to
  a multiple.

## 7. Things we did not get to

- VPN condition: no VPN on the collection machine. Not simulated.
- LLM-driven agent: the policy is written and its page-observation half is
  exercised, but no API key was available, so no traces were collected with it.
  The scripted agent has no model "thinking" pauses and makes no LLM API calls.
- Agent vs human: needs human recordings. The recorder and the experiment
  exist; the experiment refuses to run without data.
- LLM streaming side channel (optional experiment 5): not attempted.
