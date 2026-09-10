import numpy as np


def _rng(seed):
    return np.random.default_rng(seed)


def normalize_to_unit_diameter(X):
    """
    Center and scale so that the maximum Euclidean distance is approximately 1.
    This keeps tau comparable across benchmarks.
    """
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)

    # Approximate diameter using pairwise distances to avoid very heavy computation.
    norms = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    diameter = np.max(norms)

    if diameter <= 1e-12:
        return X

    return X / diameter


def lift_to_ambient(X_can, damb=10, seed=0, nuisance_scale=0.01):
    """
    Lift canonical coordinates to damb dimensions by adding small independent
    nuisance coordinates. The canonical geometry stays in the first dcan columns.
    """
    X_can = np.asarray(X_can, dtype=float)
    n, dcan = X_can.shape

    if damb < dcan:
        raise ValueError("damb must be >= canonical dimension")

    if damb == dcan:
        return X_can

    rng = _rng(seed)
    noise = nuisance_scale * rng.normal(size=(n, damb - dcan))
    return np.hstack([X_can, noise])


def annulus(n=1000, seed=42):
    rng = _rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(rng.uniform(0.35**2, 1.0**2, n))
    X = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    return normalize_to_unit_diameter(X)


def u_shaped_domain(n=1000, seed=42):
    rng = _rng(seed)
    pts = []

    while len(pts) < n:
        x = rng.uniform(0, 2)
        y = rng.uniform(0, 2)

        # U-shape: keep left bar, right bar, and bottom bar
        in_left = x <= 0.45
        in_right = x >= 1.55
        in_bottom = y <= 0.45

        if in_left or in_right or in_bottom:
            pts.append([x, y])

    return normalize_to_unit_diameter(np.array(pts))


def two_room_layout(n=1000, seed=42):
    rng = _rng(seed)
    pts = []

    while len(pts) < n:
        x = rng.uniform(0, 2)
        y = rng.uniform(0, 2)

        # Vertical wall at x=1, with a doorway around y=1
        in_wall = (0.95 <= x <= 1.05) and not (0.85 <= y <= 1.15)

        if not in_wall:
            pts.append([x, y])

    return normalize_to_unit_diameter(np.array(pts))


def warehouse_layout(n=1000, seed=42):
    rng = _rng(seed)
    pts = []

    # 3x3 obstacle blocks
    obstacles = []
    for cx in [0.8, 2.0, 3.2]:
        for cy in [0.8, 2.0, 3.2]:
            obstacles.append((cx - 0.25, cx + 0.25, cy - 0.25, cy + 0.25))

    while len(pts) < n:
        x = rng.uniform(0, 4)
        y = rng.uniform(0, 4)

        inside_obstacle = any(
            xmin <= x <= xmax and ymin <= y <= ymax
            for xmin, xmax, ymin, ymax in obstacles
        )

        if not inside_obstacle:
            pts.append([x, y])

    return normalize_to_unit_diameter(np.array(pts))


def punctured_swiss_roll(n=1000, seed=42):
    rng = _rng(seed)

    pts = []
    while len(pts) < n:
        t = rng.uniform(1.5 * np.pi, 4.5 * np.pi)
        h = rng.uniform(0, 2)

        x = t * np.cos(t)
        y = h
        z = t * np.sin(t)

        # Remove a middle patch to create a puncture/missing region
        if not (7.0 <= t <= 9.0 and 0.7 <= h <= 1.3):
            pts.append([x, y, z])

    return normalize_to_unit_diameter(np.array(pts))


def torus(n=1000, seed=42):
    rng = _rng(seed)
    u = rng.uniform(0, 2 * np.pi, n)
    v = rng.uniform(0, 2 * np.pi, n)

    R = 1.0
    r = 0.35

    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)

    X = np.column_stack([x, y, z])
    return normalize_to_unit_diameter(X)


def generate_benchmark(name, n=1000, seed=42, damb=10):
    if name == "annulus":
        X_can = annulus(n, seed)
    elif name == "u_shaped_domain":
        X_can = u_shaped_domain(n, seed)
    elif name == "two_room_layout":
        X_can = two_room_layout(n, seed)
    elif name == "warehouse_layout":
        X_can = warehouse_layout(n, seed)
    elif name == "punctured_swiss_roll":
        X_can = punctured_swiss_roll(n, seed)
    elif name == "torus":
        X_can = torus(n, seed)
    else:
        raise ValueError(f"Unknown benchmark: {name}")

    X = lift_to_ambient(X_can, damb=damb, seed=seed)
    return X_can, X