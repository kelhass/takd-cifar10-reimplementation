import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle


BASE_DIR = Path(__file__).resolve().parent
FIXED_STUDENT_RESULTS_PATH = BASE_DIR / "blkd_fixedstudent_results.json"
FIXED_TEACHER_RESULTS_PATH = BASE_DIR / "blkd_fixedteacher_results.json"
TAKD_RESULTS_PATH = BASE_DIR / "takd_results.json"
MULTIPLE_TAKD_RESULTS_PATH = BASE_DIR / "multiple_takd_results.json"
FIGURE_DIR = BASE_DIR / "k_report_figures"
FIGURE2_PATH = FIGURE_DIR / "k_figure2.png"
FIGURE3_PATH = FIGURE_DIR / "k_figure3.png"
FIGURE4_PATH = FIGURE_DIR / "k_figure4.png"
FIGURE5_PATH = FIGURE_DIR / "k_figure5.png"

# These font sizes are intentionally larger than matplotlib's defaults because
# report figures often shrink when inserted into a document.
TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 16
TICK_FONT_SIZE = 14
LEGEND_FONT_SIZE = 13
TABLE_HEADER_FONT_SIZE = 16
TABLE_BODY_FONT_SIZE = 14
TABLE_NODE_FONT_SIZE = 13

plt.rcParams.update(
    {
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "xtick.labelsize": TICK_FONT_SIZE,
        "ytick.labelsize": TICK_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
    }
)


def model_size_to_int(model_size):
    """Convert a model name like plain10 into the integer 10."""
    return int(model_size.replace("plain", ""))


def plot_fixed_student_results(
    results_path=FIXED_STUDENT_RESULTS_PATH,
    output_path=FIGURE2_PATH,
):
    """Plot fixed-student BLKD results and save the figure as a PNG."""
    with open(results_path, "r") as f:
        results = json.load(f)

    # Sort by teacher size so the x-axis progresses from smaller to larger teachers.
    results = sorted(results, key=lambda row: model_size_to_int(row["teacher_size"]))

    teacher_sizes = np.array(
        [model_size_to_int(row["teacher_size"]) for row in results]
    )
    student_accuracies = np.array(
        [row["student_accuracy"] for row in results]
    )
    teacher_accuracies = np.array(
        [row["teacher_accuracy"] for row in results]
    )

    x_positions = np.arange(len(teacher_sizes))
    bar_width = 0.35

    fig, left_axis = plt.subplots(figsize=(9, 6))
    right_axis = left_axis.twinx()

    left_axis.bar(
        x_positions - bar_width / 2,
        student_accuracies,
        width=bar_width,
        color="tab:blue",
        label="Student accuracy",
    )
    right_axis.bar(
        x_positions + bar_width / 2,
        teacher_accuracies,
        width=bar_width,
        color="tab:red",
        label="Teacher accuracy",
    )

    # Trendlines are fit against the actual teacher sizes: 4, 6, 8, 10.
    smooth_teacher_sizes = np.linspace(
        teacher_sizes.min(),
        teacher_sizes.max(),
        100,
    )
    smooth_x_positions = np.interp(
        smooth_teacher_sizes,
        teacher_sizes,
        x_positions,
    )

    student_trend = np.poly1d(np.polyfit(teacher_sizes, student_accuracies, 2))
    teacher_trend = np.poly1d(np.polyfit(teacher_sizes, teacher_accuracies, 1))

    left_axis.plot(
        smooth_x_positions,
        student_trend(smooth_teacher_sizes),
        color="tab:blue",
        linestyle="--",
        linewidth=2,
        label="Student quadratic trend",
    )
    right_axis.plot(
        smooth_x_positions,
        teacher_trend(smooth_teacher_sizes),
        color="tab:red",
        linestyle="--",
        linewidth=2,
        label="Teacher linear trend",
    )

    left_axis.set_xlabel("Teacher size", fontsize=AXIS_LABEL_FONT_SIZE)
    left_axis.set_ylabel(
        "Student accuracy (%)",
        color="tab:blue",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )
    right_axis.set_ylabel(
        "Teacher accuracy (%)",
        color="tab:red",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )
    left_axis.set_ylim(70, 74)
    right_axis.set_ylim(70, 90)
    left_axis.set_xticks(x_positions)
    left_axis.set_xticklabels([str(size) for size in teacher_sizes])
    left_axis.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    left_axis.tick_params(axis="y", labelcolor="tab:blue")
    right_axis.tick_params(axis="y", labelcolor="tab:red", labelsize=TICK_FONT_SIZE)

    left_axis.set_title("Fixed Student BLKD Results", fontsize=TITLE_FONT_SIZE)
    left_axis.grid(axis="y", linestyle=":", alpha=0.5)

    left_handles, left_labels = left_axis.get_legend_handles_labels()
    right_handles, right_labels = right_axis.get_legend_handles_labels()
    left_axis.legend(
        left_handles + right_handles,
        left_labels + right_labels,
        loc="upper left",
        fontsize=LEGEND_FONT_SIZE,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved figure to: {output_path}")


def load_fixed_teacher_results(
    fixed_teacher_results_path=FIXED_TEACHER_RESULTS_PATH,
    fixed_student_results_path=FIXED_STUDENT_RESULTS_PATH,
):
    """Load the fixed-teacher BLKD results, including plain2 from fixed-student results."""
    with open(fixed_teacher_results_path, "r") as f:
        fixed_teacher_results = json.load(f)

    with open(fixed_student_results_path, "r") as f:
        fixed_student_results = json.load(f)

    plain2_result = None
    for result in fixed_student_results:
        if result["teacher_size"] == "plain10" and result["student_size"] == "plain2":
            plain2_result = result
            break

    if plain2_result is None:
        raise ValueError("Could not find plain2 distilled from plain10 result.")

    return [plain2_result] + fixed_teacher_results


def plot_fixed_teacher_results(
    fixed_teacher_results_path=FIXED_TEACHER_RESULTS_PATH,
    fixed_student_results_path=FIXED_STUDENT_RESULTS_PATH,
    output_path=FIGURE3_PATH,
):
    """Plot fixed-teacher BLKD accuracy gains and save the figure as a PNG."""
    results = load_fixed_teacher_results(
        fixed_teacher_results_path=fixed_teacher_results_path,
        fixed_student_results_path=fixed_student_results_path,
    )
    results = sorted(
        results,
        key=lambda row: model_size_to_int(row["student_size"]),
        reverse=True,
    )

    student_sizes = np.array(
        [model_size_to_int(row["student_size"]) for row in results]
    )
    accuracy_gains = np.array(
        [row["accuracy_gain_from_baseline"] for row in results]
    )

    x_positions = np.arange(len(student_sizes))

    fig, axis = plt.subplots(figsize=(9, 6))
    axis.bar(
        x_positions,
        accuracy_gains,
        color="tab:blue",
        label="Accuracy gain vs. NOKD",
    )

    # The x-axis is intentionally reversed, so fit the trendline to the plotted
    # positions instead of the raw network sizes. This keeps the curve aligned
    # with the visible bar order: 8, 6, 4, 2.
    smooth_x_positions = np.linspace(
        x_positions.min(),
        x_positions.max(),
        100,
    )
    gain_trend = np.poly1d(np.polyfit(x_positions, accuracy_gains, 2))
    axis.plot(
        smooth_x_positions,
        gain_trend(smooth_x_positions),
        color="tab:blue",
        linestyle="--",
        linewidth=2,
        label="Quadratic trend",
    )

    axis.set_xlabel("Network size", fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylabel(
        "Accuracy gain vs. NOKD (%)",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )
    axis.set_ylim(0, 4)
    axis.set_xticks(x_positions)
    axis.set_xticklabels([str(size) for size in student_sizes])
    axis.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    axis.set_title(
        "Fixed Teacher BLKD Accuracy Gain",
        fontsize=TITLE_FONT_SIZE,
    )
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved figure to: {output_path}")


def load_nokd_results(
    fixed_teacher_results_path=FIXED_TEACHER_RESULTS_PATH,
    fixed_student_results_path=FIXED_STUDENT_RESULTS_PATH,
):
    """Load NOKD accuracies for plain2, plain4, plain6, plain8, and plain10."""
    with open(fixed_student_results_path, "r") as f:
        fixed_student_results = json.load(f)

    with open(fixed_teacher_results_path, "r") as f:
        fixed_teacher_results = json.load(f)

    nokd_accuracies = {}

    # The fixed-student results store the plain2 NOKD model as a baseline.
    if fixed_student_results:
        plain2_baseline = fixed_student_results[0]
        nokd_accuracies[plain2_baseline["student_size"]] = (
            plain2_baseline["baseline_nokd_student_accuracy"]
        )

    # The fixed-teacher results store plain4/plain6/plain8 NOKD accuracies as
    # baselines and the plain10 NOKD accuracy as the teacher accuracy.
    for result in fixed_teacher_results:
        nokd_accuracies[result["student_size"]] = (
            result["baseline_nokd_student_accuracy"]
        )
        nokd_accuracies[result["teacher_size"]] = result["teacher_accuracy"]

    return [
        {"network_size": model_size, "nokd_accuracy": accuracy}
        for model_size, accuracy in nokd_accuracies.items()
    ]


def load_selected_blkd_results(
    fixed_teacher_results_path=FIXED_TEACHER_RESULTS_PATH,
    selected_paths=None,
):
    """Load selected BLKD accuracies for Figure 4 overlays."""
    if selected_paths is None:
        selected_paths = [
            ("plain10", "plain6"),
            ("plain10", "plain4"),
        ]

    with open(fixed_teacher_results_path, "r") as f:
        fixed_teacher_results = json.load(f)

    selected = []
    for teacher_size, student_size in selected_paths:
        match = None
        for result in fixed_teacher_results:
            if (
                result["teacher_size"] == teacher_size
                and result["student_size"] == student_size
            ):
                match = result
                break

        if match is None:
            raise ValueError(
                f"Could not find BLKD result for {teacher_size} -> "
                f"{student_size}."
            )

        selected.append(
            {
                "path_label": f"{teacher_size} -> {student_size}",
                "student_accuracy": match["student_accuracy"],
            }
        )

    return selected


def plot_nokd_accuracy_results(
    fixed_teacher_results_path=FIXED_TEACHER_RESULTS_PATH,
    fixed_student_results_path=FIXED_STUDENT_RESULTS_PATH,
    output_path=FIGURE4_PATH,
):
    """Plot NOKD accuracy by network size and save the figure as a PNG."""
    results = load_nokd_results(
        fixed_teacher_results_path=fixed_teacher_results_path,
        fixed_student_results_path=fixed_student_results_path,
    )
    results = sorted(results, key=lambda row: model_size_to_int(row["network_size"]))

    network_sizes = np.array(
        [model_size_to_int(row["network_size"]) for row in results]
    )
    nokd_accuracies = np.array(
        [row["nokd_accuracy"] for row in results]
    )

    mean_accuracy = (
        nokd_accuracies[0] + nokd_accuracies[-1]
    ) / 2

    fig, axis = plt.subplots(figsize=(9, 6))
    axis.plot(
        network_sizes,
        nokd_accuracies,
        color="tab:blue",
        marker="o",
        linewidth=2,
        label="NOKD accuracy",
    )
    axis.axhline(
        mean_accuracy,
        color="tab:red",
        linestyle="--",
        linewidth=2,
        label="mean accuracy",
    )

    blkd_line_colors = ["tab:orange", "tab:green"]
    selected_blkd_results = load_selected_blkd_results(
        fixed_teacher_results_path=fixed_teacher_results_path
    )
    for result, color in zip(selected_blkd_results, blkd_line_colors):
        axis.axhline(
            result["student_accuracy"],
            color=color,
            linestyle="--",
            linewidth=2,
            label=result["path_label"],
        )

    axis.set_xlabel("Network size", fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylabel("NOKD accuracy (%)", fontsize=AXIS_LABEL_FONT_SIZE)
    axis.set_ylim(70, 87)
    axis.set_xticks(network_sizes)
    axis.set_xticklabels([str(size) for size in network_sizes])
    axis.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
    axis.set_title("NOKD Accuracy by Network Size", fontsize=TITLE_FONT_SIZE)
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved figure to: {output_path}")


def plot_multiple_takd_results(
    multiple_takd_results_path=MULTIPLE_TAKD_RESULTS_PATH,
    takd_results_path=TAKD_RESULTS_PATH,
    fixed_teacher_results_path=FIXED_TEACHER_RESULTS_PATH,
    fixed_student_results_path=FIXED_STUDENT_RESULTS_PATH,
    output_path=FIGURE5_PATH,
):
    """Draw a path diagram for BLKD, single-step TAKD, and multi-step TAKD."""
    with open(multiple_takd_results_path, "r") as f:
        multiple_takd_results = json.load(f)

    with open(takd_results_path, "r") as f:
        takd_results = json.load(f)

    with open(fixed_student_results_path, "r") as f:
        fixed_student_results = json.load(f)

    nokd_results = load_nokd_results(
        fixed_teacher_results_path=fixed_teacher_results_path,
        fixed_student_results_path=fixed_student_results_path,
    )
    nokd_by_size = {
        model_size_to_int(row["network_size"]): row["nokd_accuracy"]
        for row in nokd_results
    }
    teacher_accuracy = nokd_by_size[10]

    path_rows = []

    # Direct BLKD row: plain10 teaches plain2 with no teacher assistant.
    for result in fixed_student_results:
        if result["teacher_size"] == "plain10" and result["student_size"] == "plain2":
            path_rows.append(
                {
                    "path_sizes": [10, 2],
                    "accuracy_by_size": {2: result["student_accuracy"]},
                }
            )
            break

    # Single-step TAKD rows: plain10 -> TA -> plain2.
    for result in takd_results:
        ta_size = model_size_to_int(result["ta_size"])
        path_rows.append(
            {
                "path_sizes": [10, ta_size, 2],
                "accuracy_by_size": {
                    ta_size: result["ta_accuracy"],
                    2: result["student_accuracy"],
                },
            }
        )

    # Multi-step TAKD rows from multiple_takd_results.json.
    for result in multiple_takd_results:
        path_sizes = [
            model_size_to_int(model_size)
            for model_size in result["path"]
        ]
        accuracy_by_size = {
            model_size_to_int(step["student_size"]): step["accuracy"]
            for step in result["steps"]
        }
        path_rows.append(
            {
                "path_sizes": path_sizes,
                "accuracy_by_size": accuracy_by_size,
            }
        )

    path_order = [
        [10, 8, 6, 4, 2],
        [10, 8, 6, 2],
        [10, 8, 4, 2],
        [10, 8, 2],
        [10, 6, 4, 2],
        [10, 6, 2],
        [10, 4, 2],
        [10, 2],
    ]
    path_order_lookup = {
        tuple(path): row_index
        for row_index, path in enumerate(path_order)
    }
    path_rows = sorted(
        path_rows,
        key=lambda row: path_order_lookup.get(tuple(row["path_sizes"]), 999),
    )

    network_sizes = [10, 8, 6, 4, 2]
    x_by_size = {
        network_size: column + 1.5
        for column, network_size in enumerate(network_sizes)
    }
    row_count = len(path_rows)
    header_rows = 2
    total_rows = header_rows + row_count + 1

    fig, axis = plt.subplots(figsize=(13, 1.1 * total_rows))
    axis.set_xlim(0, 7)
    axis.set_ylim(total_rows, 0)
    axis.axis("off")

    # Light column shading mirrors the table-like diagram from the paper.
    for column in range(1, 6):
        shade_color = "#eef4fa" if column % 2 else "#d8d8d8"
        axis.add_patch(
            Rectangle(
                (column, 0),
                1,
                total_rows,
                facecolor=shade_color,
                edgecolor="none",
                alpha=0.65,
                zorder=0,
            )
        )

    # Dashed table grid.
    for x_position in range(0, 8):
        axis.plot(
            [x_position, x_position],
            [0, total_rows],
            color="#9a9a9a",
            linestyle=(0, (6, 3)),
            linewidth=1,
            zorder=1,
        )
    for y_position in range(0, total_rows + 1):
        axis.plot(
            [0, 7],
            [y_position, y_position],
            color="#9a9a9a",
            linestyle=(0, (6, 3)),
            linewidth=1,
            zorder=1,
        )

    axis.text(
        0.5,
        0.5,
        "Size",
        ha="center",
        va="center",
        fontsize=TABLE_HEADER_FONT_SIZE,
        weight="bold",
    )
    for network_size in network_sizes:
        axis.text(
            x_by_size[network_size],
            0.5,
            str(network_size),
            ha="center",
            va="center",
            fontsize=TABLE_HEADER_FONT_SIZE,
            weight="bold",
        )
    axis.text(
        6.5,
        1.5,
        "Path for S=2",
        ha="center",
        va="center",
        fontsize=TABLE_HEADER_FONT_SIZE,
        weight="bold",
    )

    axis.text(
        2.5,
        1.5,
        "BLKD / TAKD paths",
        ha="center",
        va="center",
        fontsize=TABLE_HEADER_FONT_SIZE,
    )

    node_width = 0.58
    node_height = 0.42

    def draw_node(x_position, y_position, accuracy, node_kind):
        """Draw one oval accuracy node in the path diagram."""
        if node_kind == "teacher":
            face_color = "#fff2cc"
        elif node_kind == "student":
            face_color = "#cfe2f3"
        else:
            face_color = "#d9ead3"

        axis.add_patch(
            Ellipse(
                (x_position, y_position),
                width=node_width,
                height=node_height,
                facecolor=face_color,
                edgecolor="#5f5f5f",
                linewidth=1.4,
                zorder=4,
            )
        )
        axis.text(
            x_position,
            y_position,
            f"{accuracy:.2f}",
            ha="center",
            va="center",
            fontsize=TABLE_NODE_FONT_SIZE,
            zorder=5,
        )

    def draw_arrow(start_x, end_x, y_position):
        """Draw one distillation arrow from a teacher size to a student size."""
        axis.add_patch(
            FancyArrowPatch(
                (start_x + node_width / 2, y_position),
                (end_x - node_width / 2, y_position),
                arrowstyle="->",
                mutation_scale=16,
                linewidth=1.8,
                color="#5f5f5f",
                zorder=3,
            )
        )

    for row_index, result in enumerate(path_rows, start=1):
        y_position = header_rows + row_index - 0.5
        path_sizes = result["path_sizes"]
        accuracy_by_size = result["accuracy_by_size"]

        axis.text(
            0.5,
            y_position,
            str(row_index),
            ha="center",
            va="center",
            fontsize=TABLE_BODY_FONT_SIZE,
            weight="bold",
        )
        axis.text(
            6.5,
            y_position,
            "->".join(str(size) for size in path_sizes),
            ha="center",
            va="center",
            fontsize=TABLE_BODY_FONT_SIZE,
        )

        for teacher_size, student_size in zip(path_sizes[:-1], path_sizes[1:]):
            draw_arrow(
                x_by_size[teacher_size],
                x_by_size[student_size],
                y_position,
            )

        draw_node(
            x_by_size[10],
            y_position,
            teacher_accuracy,
            node_kind="teacher",
        )
        for student_size, accuracy in accuracy_by_size.items():
            node_kind = "student" if student_size == path_sizes[-1] else "assistant"
            draw_node(
                x_by_size[student_size],
                y_position,
                accuracy,
                node_kind=node_kind,
            )

    nokd_y_position = total_rows - 0.5
    axis.text(
        0.5,
        nokd_y_position,
        "NOKD",
        ha="center",
        va="center",
        fontsize=TABLE_BODY_FONT_SIZE,
        weight="bold",
    )
    for network_size in network_sizes:
        axis.text(
            x_by_size[network_size],
            nokd_y_position,
            f"{nokd_by_size[network_size]:.2f}",
            ha="center",
            va="center",
            fontsize=TABLE_BODY_FONT_SIZE,
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    #plot_fixed_student_results()
    plot_fixed_teacher_results()
    #plot_nokd_accuracy_results()
    #plot_multiple_takd_results()
