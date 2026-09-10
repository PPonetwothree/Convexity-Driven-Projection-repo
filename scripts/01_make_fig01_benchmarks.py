import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.config import FIGURE_FILES, PAPER_FIGURES_DIR

BENCHMARKS = [
    "annulus",
    "u_shaped_domain",
    "two_room_layout",
    "punctured_swiss_roll",
    "torus",
    "warehouse_layout",
]

DISPLAY_NAMES = {
    "annulus": "Annulus",
    "u_shaped_domain": "U-shaped domain",
    "two_room_layout": "Two-room layout",
    "punctured_swiss_roll": "Punctured Swiss roll",
    "torus": "Torus",
    "warehouse_layout": "Warehouse layout",
}

from src.fig01_geometries import generate_fig01_geometry


def plot_2d(ax, X, name, params):
    ax.scatter(
        X[:, 0],
        X[:, 1],
        s=5,
        alpha=0.65,
        c="tab:blue",
        edgecolors="none",
        zorder=2,
    )

    if name == "two_room_layout":
        # Draw the wall explicitly, leaving a doorway open.
        wall_xmin, wall_xmax, wall_ymin, wall_ymax = params["wall"]
        door_xmin, door_xmax, door_ymin, door_ymax = params["door"]

        # lower wall segment
        lower_wall = Rectangle(
            (wall_xmin, wall_ymin),
            wall_xmax - wall_xmin,
            door_ymin - wall_ymin,
            facecolor="tab:gray",
            edgecolor="black",
            alpha=0.75,
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(lower_wall)

        # upper wall segment
        upper_wall = Rectangle(
            (wall_xmin, door_ymax),
            wall_xmax - wall_xmin,
            wall_ymax - door_ymax,
            facecolor="tab:gray",
            edgecolor="black",
            alpha=0.75,
            linewidth=0.8,
            zorder=3,
        )
        ax.add_patch(upper_wall)

        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)

    if name == "warehouse_layout":
        for x_min, x_max, y_min, y_max in params["obstacles"]:
            rect = Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                facecolor="tab:gray",
                edgecolor="black",
                alpha=0.75,
                linewidth=0.8,
                zorder=3,
            )
            ax.add_patch(rect)

        ax.set_xlim(0, params["floor_side"])
        ax.set_ylim(0, params["floor_side"])

    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=7)
    ax.set_title(DISPLAY_NAMES[name], fontsize=10)

def plot_3d(ax, X, name, params):
    if name == "punctured_swiss_roll":
        color_values = params.get("t", X[:, 0])
        ax.view_init(elev=22, azim=-60)

    elif name == "torus":
        color_values = params.get("u", X[:, 0])
        ax.view_init(elev=22, azim=-55)

    else:
        color_values = X[:, 0]

    ax.scatter(
        X[:, 0],
        X[:, 1],
        X[:, 2],
        s=5,
        alpha=0.75,
        c=color_values,
        cmap="viridis",
        edgecolors="none",
    )

    ax.tick_params(labelsize=7)
    ax.set_title(DISPLAY_NAMES[name], fontsize=10)


def main():
    print("Generating Fig. 1 controlled benchmark geometries...")

    fig = plt.figure(figsize=(11, 7))

    for idx, name in enumerate(BENCHMARKS, start=1):
        X, params = generate_fig01_geometry(name, n=1000, seed=42)

        if X.shape[1] == 2:
            ax = fig.add_subplot(2, 3, idx)
            plot_2d(ax, X, name, params)
        else:
            ax = fig.add_subplot(2, 3, idx, projection="3d")
            plot_3d(ax, X, name, params)

    fig.tight_layout()

    output_path = PAPER_FIGURES_DIR / FIGURE_FILES["fig01"]
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()