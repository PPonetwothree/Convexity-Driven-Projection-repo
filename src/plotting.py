import numpy as np
import matplotlib.pyplot as plt


def save_fig01_benchmarks(benchmark_data, display_names, output_path):
    """
    Figure 1: controlled benchmark geometries.
    benchmark_data: dict name -> canonical X
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(11, 7))

    names = list(benchmark_data.keys())

    for idx, name in enumerate(names, start=1):
        X = benchmark_data[name]

        is_3d = X.shape[1] == 3
        ax = fig.add_subplot(2, 3, idx, projection="3d" if is_3d else None)

        if not is_3d:
            ax.scatter(X[:, 0], X[:, 1], s=6, alpha=0.75)

            if name == "warehouse_layout":
                # Obstacles in canonical coordinates after normalization are not
                # directly the original [0,4] scale. So draw approximate obstacle
                # blocks based on empty regions only if original-scale plotting is used.
                # For normalized plotting, leave points visible.
                pass

            ax.set_aspect("equal", adjustable="box")

        else:
            color_values = X[:, 0]
            ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=6, alpha=0.75, c=color_values)
            ax.view_init(elev=22, azim=-60)

        ax.set_title(display_names.get(name, name), fontsize=10)
        ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_fig02_subspace_stability(summary_df, display_names, output_path):
    """
    Figure 2: sample-size stability of the CDP subspace.

    Final paper version:
    - One compact 2 x 3 figure
    - Individual y-limits so stable cases are visible
    - Punctured Swiss roll and Torus remain readable
    """
    import numpy as np
    import matplotlib.pyplot as plt

    benchmarks = list(summary_df["benchmark"].unique())

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    axes = axes.ravel()

    for ax, benchmark in zip(axes, benchmarks):
        dfb = summary_df[summary_df["benchmark"] == benchmark].sort_values("n")

        x = dfb["n"].values
        y = dfb["Dsub_mean"].values
        ylow = dfb["Dsub_ci_low"].values
        yhigh = dfb["Dsub_ci_high"].values

        ax.plot(x, y, marker="o", linewidth=1.8)
        ax.fill_between(x, ylow, yhigh, alpha=0.20)

        ax.set_title(display_names.get(benchmark, benchmark), fontsize=10)
        ax.set_xlabel("Sample size n", fontsize=9)
        ax.set_ylabel("Subspace distance", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

        # Benchmark-specific y-limits for readability
        ymax = max(np.nanmax(yhigh), np.nanmax(y)) * 1.15

        if benchmark in ["annulus", "u_shaped_domain", "two_room_layout", "warehouse_layout"]:
            ymax = max(ymax, 0.05)
            ymax = min(ymax, 0.08)

        elif benchmark == "torus":
            ymax = max(ymax, 0.20)

        elif benchmark == "punctured_swiss_roll":
            ymax = max(ymax, 0.80)

        else:
            ymax = max(ymax, 0.10)

        ax.set_ylim(0, ymax)


    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def save_fig03_heldout_retention(summary_df, display_names, output_path):
    """
    Figure 3: held-out retention calibration.

    Shows median and 90th percentile additive certificate gap.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    df = summary_df.copy()
    df["display"] = df["benchmark"].map(display_names).fillna(df["benchmark"])

    x = np.arange(len(df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    ax.bar(
        x - width / 2,
        df["gap_median"],
        width,
        label="Median gap",
    )

    ax.bar(
        x + width / 2,
        df["gap_p90"],
        width,
        label="90th percentile gap",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["display"], rotation=25, ha="right")
    ax.set_ylabel("Additive certificate gap")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)