"""Draws the figures of the report from the evaluation results: python report/figures.py"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
SUMMARY = HERE.parent / "evaluation" / "results" / "test" / "summary.json"
# Colours of the application theme.
RUST, TEAL, INK, MUTED, GRID = "#c2410c", "#008a7b", "#1f1a14", "#6b6359", "#e5ddcf"
SAND, PALE_RUST, PALE_TEAL = "#f0eadf", "#f7dcc8", "#d5ebe7"
plt.rcParams |= {"font.family": "Segoe UI", "font.size": 10, "text.color": INK}


def box(axes, x, y, title, detail="", *, fill=SAND, width=1.7, height=0.78):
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
    figure.savefig(HERE / "figures" / name, dpi=220, bbox_inches="tight", transparent=True)
    plt.close(figure)


def draw_workflow():
    figure, axes = canvas(9.2, 4.3, 11.2, 5.2)
    box(axes, 1.0, 4.2, "diagnose", "1 question per topic", fill=PALE_TEAL)
    box(axes, 1.0, 2.6, "interview", "weakest topic first", fill=PALE_TEAL)
    box(axes, 3.7, 3.4, "ask", "waits for the answer", fill=PALE_RUST)
    box(axes, 6.2, 3.4, "screen", "filter, no model", fill=PALE_TEAL)
    box(axes, 8.6, 3.4, "assess", "model, then checks")
    box(axes, 8.6, 1.7, "adapt", "rules, no model", fill=PALE_TEAL)
    box(axes, 6.2, 1.7, "follow_up", "one question")
    box(axes, 6.2, 0.5, "explain", "course notes")
    box(axes, 3.7, 0.5, "practise", "easier exercise")
    box(axes, 1.0, 0.9, "report", "no model", fill=PALE_TEAL)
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
        (3.95, SAND, "Interface", ["Streamlit app", "Notebooks", "Evaluation scripts"]),
        (3.05, SAND, "Control", ["Session", "LangGraph workflow", "Adaptation rules"]),
        (2.15, SAND, "Skills", ["Grade", "Follow up", "Explain", "Exercise", "Report"]),
        (1.25, SAND, "Services", ["Validated client", "Tool registry", "Traces"]),
        (0.35, PALE_RUST, "Resources",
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


def draw_adaptation(interviews):
    """Probe against the fixed list of questions, on the simulated test candidates."""
    groups = [
        ("Weak topics found (F1)", "weak_topics", "f1"),
        ("Interview questions on weak topics", "interview_questions_on_weak_topics", "value"),
        ("Misconceptions seen twice", "misconceptions_confirmed_twice", "value"),
    ]
    figure, axes = plt.subplots(figsize=(9.2, 2.7))
    for index, (_, key, field) in enumerate(groups):
        for shift, system, color in ((-0.18, "probe", RUST), (0.18, "fixed_list", TEAL)):
            value = 100 * interviews[key][system][field]
            axes.barh(index + shift, value, height=0.32, color=color)
            axes.text(value + 1, index + shift, f"{value:.0f}%", va="center", size=9.5)
    axes.set_yticks(range(len(groups)), [group[0] for group in groups], size=10)
    axes.invert_yaxis()
    axes.set(xlim=(0, 106), xticks=[])
    axes.tick_params(length=0, colors=INK)
    axes.spines[:].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (RUST, TEAL)]
    axes.legend(handles, ["Probe", "Fixed list"], ncols=2, frameon=False, loc="lower left",
                bbox_to_anchor=(-0.01, 1.0), handlelength=0.9, handleheight=0.9)  # fmt: skip
    save(figure, "adaptation.png")


if __name__ == "__main__":
    draw_workflow()
    draw_architecture()
    draw_adaptation(json.loads(SUMMARY.read_text("utf-8"))["interviews"])
