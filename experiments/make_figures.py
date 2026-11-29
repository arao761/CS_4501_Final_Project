"""Draw the report figures from results/*.json.

    python -m experiments.make_figures
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import DATA, FIGURES, RESULTS, load_json

# One fixed colour per series, assigned in this order everywhere.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#519ced", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})

QUESTION_LABELS = {"site": "Which site\n(15 classes)", "task": "Which task\n(30 classes)",
                   "category": "Which category\n(5 classes)",
                   "category_unseen_sites": "Category,\nunseen sites"}


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"wrote results/figures/{name}")


def _question_rows(block: dict) -> dict[str, list[dict]]:
    return {**block["questions"], "category_unseen_sites": block["category_unseen_sites"]}


def attack_accuracy(attacks: dict) -> None:
    conditions = [c for c in ("direct", "tor") if c in attacks]
    fig, axes = plt.subplots(1, len(conditions), figsize=(5.6 * len(conditions), 3.6), sharey=True, squeeze=False)
    for ax, condition in zip(axes[0], conditions):
        rows = _question_rows(attacks[condition])
        names = [r["attack"] for r in next(iter(rows.values()))]
        width = 0.8 / len(names)
        for i, name in enumerate(names):
            x = np.arange(len(rows)) + (i - (len(names) - 1) / 2) * width
            accuracy = [rows[q][i]["accuracy"] for q in rows]
            spread = [rows[q][i]["accuracy_std"] for q in rows]
            ax.bar(x, accuracy, width * 0.9, yerr=spread, color=SERIES[i], label=name,
                   error_kw={"ecolor": MUTED, "elinewidth": 1})
            for xi, a, sd in zip(x, accuracy, spread):
                ax.text(xi, a + sd + 0.015, f"{a:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
        # the level a majority-class guess reaches, per question
        for j, q in enumerate(rows):
            chance = rows[q][0]["chance"]
            ax.hlines(chance, j - 0.42, j + 0.42, color=INK, linewidth=1, linestyles="dotted", zorder=3)
        ax.set_xticks(np.arange(len(rows)), [QUESTION_LABELS[q] for q in rows])
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{condition.capitalize()} ({attacks[condition]['traces']} traces)")
    axes[0][0].set_ylabel("Attacker accuracy")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.98, 1.06), ncol=len(names))
    fig.tight_layout()
    fig.text(0.01, -0.04, "Dotted line: accuracy of always guessing the most common class. "
             "Error bars: standard deviation across folds.", fontsize=8, color=MUTED)
    _save(fig, "attack_accuracy.png")


def confusion(attacks: dict, condition: str, question: str = "site") -> None:
    result = attacks[condition]["questions"][question][0]
    matrix = np.array(result["confusion"], dtype=float)
    matrix /= matrix.sum(axis=1, keepdims=True).clip(min=1)
    classes = result["classes"]
    side = 5.6 if len(classes) <= 15 else 8.5
    fig, ax = plt.subplots(figsize=(side + 0.8, side))
    image = ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if matrix[i, j] >= 0.05:
                ax.text(j, i, f"{matrix[i, j]:.0%}".rstrip("%"), ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if matrix[i, j] > 0.55 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, format=matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"{result['attack'].capitalize()}, {question} identification, {condition} "
                 f"({result['accuracy']:.1%} overall)")
    _save(fig, f"confusion_{question}_{condition}.png")


def feature_importance(attacks: dict, condition: str = "direct") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
    for ax, question in zip(axes, ("site", "category")):
        groups = attacks[condition]["importance"][question]["groups"]
        names, values = list(groups)[::-1], list(groups.values())[::-1]
        ax.barh(names, values, color=SERIES[0], height=0.6)
        for y, v in enumerate(values):
            ax.text(v + 0.006, y, f"{v:.0%}", va="center", fontsize=8, color=INK)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"What the forest uses to tell the {question}")
        ax.set_xlabel("Share of feature importance")
    fig.tight_layout()
    _save(fig, "feature_importance.png")


def defense_tradeoff(defenses: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    panels = (("bandwidth_overhead", "Extra bytes sent (multiple of the original)", lambda v: v),
              ("delay_s", "Mean delay added to real data (seconds)", lambda v: v))
    baseline = defenses["baseline"]["site"]
    for ax, (key, label, scale) in zip(axes, panels):
        for i, (name, rows) in enumerate(defenses["defenses"].items()):
            x = [scale(r[key]) for r in rows]
            y = [r["site_accuracy"] for r in rows]
            if max(x) == 0:
                continue  # this defense costs nothing on this axis; it is shown on the other panel
            ax.plot(x, y, marker="o", markersize=5, linewidth=2, color=SERIES[i], label=name)
        ax.axhline(baseline, color=INK, linewidth=1, linestyle="dotted")
        ax.text(0.99, baseline + 0.015, f"no defense: {baseline:.0%}", transform=ax.get_yaxis_transform(),
                ha="right", fontsize=8, color=MUTED)
        ax.axhline(1 / 15, color=AXIS, linewidth=1, linestyle="dotted")
        ax.text(0.99, 1 / 15 + 0.015, "random guess", transform=ax.get_yaxis_transform(),
                ha="right", fontsize=8, color=MUTED)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Site identification accuracy\n(attacker retrained on defended traces)")
    axes[0].set_title("Privacy bought per byte")
    axes[1].set_title("Privacy bought per second of delay")
    handles, labels = [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    _save(fig, "defense_tradeoff.png")


def depth(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    panels = ((axes[0], "learning_curve", "per_task", "Training traces per task",
               "How much data the observer needs"),
              (axes[1], "early_guess", "packets", "Packets seen from the start of the session",
               "How early the observer can tell"))
    for ax, key, x_key, label, title in panels:
        for i, question in enumerate(("site", "task")):
            rows = results[key][question]
            x = [r[x_key] for r in rows]
            y = np.array([r["accuracy"] for r in rows])
            sd = np.array([r["std"] for r in rows])
            ax.fill_between(x, y - sd, y + sd, color=SERIES[i], alpha=0.15, linewidth=0)
            ax.plot(x, y, marker="o", markersize=5, linewidth=2, color=SERIES[i],
                    label=f"which {question}")
            offset = 0.03 if question == "site" else -0.08  # site labels above the line, task below
            for xi, yi in ((x[0], y[0]), (x[-1], y[-1])):
                ax.text(xi, yi + offset, f"{yi:.0%}", ha="center", fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_xlabel(label)
        ax.set_title(title)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Attacker accuracy (random forest)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, "depth.png")


AGENT_LABELS = {"scripted": "Scripted agent", "llm": "LLM agent (local)", "llm+api": "LLM agent + API traffic\n(simulated cloud model)"}


def llm_agent(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})

    ax = axes[0]
    agents = list(results["fingerprint"])
    width = 0.8 / len(agents)
    for i, agent in enumerate(agents):
        for j, question in enumerate(("site", "task")):
            r = results["fingerprint"][agent][question]
            x = j + (i - (len(agents) - 1) / 2) * width
            ax.bar(x, r["accuracy"], width * 0.9, yerr=r["std"], color=SERIES[i],
                   label=AGENT_LABELS[agent] if j == 0 else None, error_kw={"ecolor": MUTED, "elinewidth": 1})
            ax.text(x, r["accuracy"] + r["std"] + 0.015, f"{r['accuracy']:.0%}", ha="center", fontsize=7)
            # transfer from the scripted main set, as a hollow marker on the same bar
            t = results["transfer"][agent][question]
            ax.plot(x, t, marker="D", markersize=5, markerfacecolor="white", markeredgecolor=INK,
                    linestyle="none", label="Trained on scripted main set" if i == j == 0 else None)
    n_sites, n_tasks = len(results["sites"]), len(results["tasks"])
    ax.set_xticks([0, 1], [f"Which site\n({n_sites} classes)", f"Which task\n({n_tasks} classes)"])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Attacker accuracy (random forest)")
    ax.set_title("Fingerprinting each agent")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)

    ax = axes[1]
    others = list(results["detection"])
    width = 0.8 / len(others)
    for i, other in enumerate(others):
        for j, split in enumerate(("seen tasks", "unseen tasks")):
            r = results["detection"][other][split]
            x = j + (i - (len(others) - 1) / 2) * width
            ax.bar(x, r["accuracy"], width * 0.9, yerr=r["std"], color=SERIES[i + 1],
                   label=("Script vs LLM agent" if other == "llm" else "Script vs LLM agent + API traffic")
                   if j == 0 else None,
                   error_kw={"ecolor": MUTED, "elinewidth": 1})
            ax.text(x, r["accuracy"] + r["std"] + 0.015, f"{r['accuracy']:.0%}", ha="center", fontsize=7)
    ax.axhline(0.5, color=INK, linewidth=1, linestyle="dotted")
    ax.text(1.45, 0.52, "chance", ha="right", fontsize=8, color=MUTED)
    ax.set_xticks([0, 1], ["Tasks seen\nin training", "Tasks never seen\nin training"])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Telling an LLM agent from a script")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=7.5)
    fig.tight_layout()
    _save(fig, "llm_agent.png")


def llm_timeline(task: str) -> None:
    """One run of the same task by each agent: cumulative bytes over time, model calls shaded."""
    from agentfp import cloud_sim
    from agentfp.trace import load_dataset

    fig, ax = plt.subplots(figsize=(10, 3.2))
    for i, policy in enumerate(("scripted_control", "local_llm")):
        runs = sorted((t for t in load_dataset(DATA, "direct", policy=policy) if t.meta["task"] == task),
                      key=lambda t: t.duration)
        if not runs:
            return
        trace = runs[len(runs) // 2]  # the median-length run
        ax.plot(trace.t, np.cumsum(np.abs(trace.size)) / 1e6, color=SERIES[i], linewidth=2,
                label="Scripted agent" if i == 0 else "LLM agent (local)", drawstyle="steps-post")
        for k, call in enumerate(cloud_sim.load_calls(DATA / trace.meta["path"])):
            ax.axvspan(call["start"], call["end"], color=SERIES[i], alpha=0.12, linewidth=0,
                       label="LLM agent thinking (model call)" if k == 0 else None)
    ax.set_xlabel("Seconds since the first packet")
    ax.set_ylabel("Cumulative MB, both directions")
    ax.set_title(f"One run of {task} by each agent")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save(fig, "llm_timeline.png")


def main() -> None:
    attacks = load_json("attacks.json")
    attack_accuracy(attacks)
    for condition in ("direct", "tor"):
        if condition in attacks:
            confusion(attacks, condition, "site")
    confusion(attacks, "direct", "task")
    feature_importance(attacks)
    defense_tradeoff(load_json("defenses.json"))
    depth(load_json("depth.json"))
    if (RESULTS / "llm_agent.json").exists():
        results = load_json("llm_agent.json")
        llm_agent(results)
        llm_timeline("pta_session" if "pta_session" in results["tasks"] else results["tasks"][0])


if __name__ == "__main__":
    main()
