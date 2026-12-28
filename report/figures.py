"""Draws the figures of the report from the evaluation results: python report/figures.py"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
SUMMARY = HERE.parent / "evaluation" / "results" / "test" / "summary.json"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
PALE_BLUE, PALE_ORANGE, PALE_GRAY = "#e3effc", "#fdeade", "#f1f1f1"
plt.rcParams |= {"font.family": "Segoe UI", "font.size": 10, "text.color": INK}


def box(axes, x, y, title, detail="", *, fill=PALE_BLUE, width=1.7, height=0.78):
    axes.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0,rounding_size=0.1", facecolor=fill, edgecolor="none",
        )
    )  # fmt: skip
    offset = 0.14 if detail else 0
    axes.text(x, y + offset, title, ha="center", va="center", weight="bold", size=10.5)
    if detail:
        axes.text(x, y - 0.18, detail, ha="center", va="center", size=8.2, color=INK)


def arrow(axes, start, end, label="", *, curve=0.0, at=None, align="center"):
    axes.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=11, color=MUTED, linewidth=1.2,
            connectionstyle=f"arc3,rad={curve}", shrinkA=0, shrinkB=0,
        )
    )  # fmt: skip
    if label:
        axes.text(*at, label, ha=align, va="center", size=8.6, color=MUTED)


def canvas(width, height, x_max, y_max):
    figure, axes = plt.subplots(figsize=(width, height))
    axes.set(xlim=(0, x_max), ylim=(0, y_max))
    axes.set_aspect("equal")
    axes.axis("off")
    return figure, axes


def save(figure, name):
    (HERE / "figures").mkdir(exist_ok=True)
    figure.savefig(HERE / "figures" / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_workflow():
    figure, axes = canvas(9.2, 4.3, 11.2, 5.2)
    box(axes, 1.0, 4.2, "diagnose", "1 question per topic")
    box(axes, 1.0, 2.6, "interview", "weakest topic first")
    box(axes, 3.7, 3.4, "ask", "waits for the answer", fill=PALE_ORANGE)
    box(axes, 6.2, 3.4, "screen", "guardrail, no model")
    box(axes, 8.6, 3.4, "assess", "rubric and calculator")
    box(axes, 8.6, 1.7, "adapt", "rules, no model")
    box(axes, 6.2, 1.7, "follow_up", "one question")
    box(axes, 6.2, 0.5, "explain", "course notes")
    box(axes, 3.7, 0.5, "practise", "easier exercise")
    box(axes, 1.0, 0.9, "report", "strengths, gaps", fill=PALE_GRAY)
    arrow(axes, (1.85, 4.1), (2.85, 3.62))
    arrow(axes, (1.85, 2.7), (2.85, 3.2))
    arrow(axes, (1.0, 3.81), (1.0, 2.99), "all topics seen", at=(1.1, 3.4), align="left")
    arrow(axes, (1.0, 2.21), (1.0, 1.29), "question budget spent", at=(1.1, 1.75), align="left")
    arrow(axes, (4.55, 3.4), (5.35, 3.4))
    arrow(axes, (6.2, 3.79), (3.7, 3.79), "empty or manipulated text: ask again once",
          curve=0.38, at=(4.95, 4.45))  # fmt: skip
    arrow(axes, (7.05, 3.4), (7.75, 3.4))
    arrow(axes, (8.6, 3.01), (8.6, 2.09))
    arrow(axes, (7.75, 1.7), (7.05, 1.7), "vague", at=(7.4, 1.88))
    arrow(axes, (5.35, 1.85), (3.95, 3.01))
    arrow(axes, (8.3, 1.31), (7.05, 0.5), "repeated mistake\nor knowledge gap", at=(7.95, 0.62),
          align="left")  # fmt: skip
    arrow(axes, (5.35, 0.5), (4.55, 0.5))
    arrow(axes, (3.5, 0.89), (3.5, 3.01))
    axes.plot([9.45, 10.6, 10.6, 1.0], [1.7, 1.7, 5.0, 5.0], color=MUTED, linewidth=1.2)
    arrow(axes, (1.0, 5.0), (1.0, 4.59))
    axes.text(10.5, 4.8, "move on", ha="right", va="center", size=8.6, color=MUTED)
    save(figure, "workflow.png")


def draw_architecture():
    figure, axes = canvas(9.2, 3.6, 11.2, 4.4)
    rows = [
        (3.95, PALE_GRAY, "Interface", ["Streamlit app", "Notebooks", "Evaluation scripts"]),
        (3.05, PALE_BLUE, "Control", ["Session", "LangGraph workflow", "Adaptation rules"]),
        (2.15, PALE_BLUE, "Skills", ["Grade", "Follow up", "Explain", "Exercise", "Report"]),
        (1.25, PALE_BLUE, "Services", ["Validated client", "Tool registry", "Traces"]),
        (0.35, PALE_ORANGE, "Resources",
         ["Gemini, Ollama, replay", "Calculator, note search", "Course content", "SQLite"]),
    ]  # fmt: skip
    for y, fill, layer, items in rows:
        axes.text(0.05, y, layer, va="center", weight="bold", size=10.5)
        width = 9.4 / len(items)
        for index, item in enumerate(items):
            box(axes, 1.75 + width * (index + 0.5), y, "", fill=fill, width=width - 0.14,
                height=0.62)  # fmt: skip
            axes.text(1.75 + width * (index + 0.5), y, item, ha="center", va="center", size=9.6)
    save(figure, "architecture.png")


def draw_comparison(summary):
    """Probe against its two references, on the test examples."""
    interviews, grading = summary["interviews"], summary["grading"]
    panels = [
        ("Adaptation", "Fixed list", [
            ("Weak topics\nfound (F1)", interviews["weak_topics"]["probe"]["f1"],
             interviews["weak_topics"]["fixed_list"]["f1"]),
            ("Interview questions\non weak topics",
             interviews["interview_questions_on_weak_topics"]["probe"]["value"],
             interviews["interview_questions_on_weak_topics"]["fixed_list"]["value"]),
            ("Misconceptions\nseen twice",
             interviews["misconceptions_confirmed_twice"]["probe"]["value"],
             interviews["misconceptions_confirmed_twice"]["fixed_list"]["value"]),
        ]),
        ("Grading", "Simple prompt", [
            (label, grading["probe"][key]["value"], grading["simple_prompt"][key]["value"])
            for label, key in [
                ("Correct\nverdicts", "correct_verdicts"),
                ("Insufficient answers\naccepted", "insufficient_answers_accepted"),
                ("Good answers\nrejected", "good_answers_rejected"),
            ]
        ]),
    ]  # fmt: skip
    figure, both = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    for axes, (title, reference, groups) in zip(both, panels, strict=True):
        for index, (_, ours, other) in enumerate(groups):
            for shift, value, color in ((-0.17, ours, BLUE), (0.17, other, ORANGE)):
                axes.bar(index + shift, 100 * value, width=0.31, color=color)
                axes.text(
                    index + shift, 100 * value + 2, f"{100 * value:.0f}%", ha="center", size=9
                )
        axes.set_xticks(range(len(groups)), [group[0] for group in groups], size=9)
        axes.set_title(title, loc="left", weight="bold", size=11, pad=26)
        axes.set(ylim=(0, 112), yticks=[0, 25, 50, 75, 100])
        axes.yaxis.set_major_formatter("{x:.0f}%")
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.tick_params(length=0, colors=INK)
        axes.tick_params(axis="y", labelcolor=MUTED)
        axes.spines[:].set_visible(False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (BLUE, ORANGE)]
        axes.legend(handles, ["Probe", reference], ncols=2, frameon=False, loc="lower left",
                    bbox_to_anchor=(-0.02, 1.0), handlelength=0.9, handleheight=0.9)  # fmt: skip
    figure.tight_layout(w_pad=2.5)
    save(figure, "comparison.png")


if __name__ == "__main__":
    draw_workflow()
    draw_architecture()
    if SUMMARY.exists():
        draw_comparison(json.loads(SUMMARY.read_text("utf-8")))
