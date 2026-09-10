import numpy as np


def _rng(seed):
    return np.random.default_rng(seed)


def annulus_raw(n=1000, seed=42):
    rng = _rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(rng.uniform(0.35**2, 1.0**2, n))

    X = np.column_stack([
        r * np.cos(theta),
        r * np.sin(theta),
    ])

    params = {
        "name": "annulus",
        "dcan": 2,
        "inner_radius": 0.35,
        "outer_radius": 1.0,
    }

    return X, params


def u_shaped_domain_raw(n=1000, seed=42):
    rng = _rng(seed)
    points = []

    while len(points) < n:
        x = rng.uniform(0.0, 2.0)
        y = rng.uniform(0.0, 2.0)

        in_left_bar = x <= 0.45
        in_right_bar = x >= 1.55
        in_bottom_bar = y <= 0.45

        if in_left_bar or in_right_bar or in_bottom_bar:
            points.append([x, y])

    X = np.array(points)

    params = {
        "name": "u_shaped_domain",
        "dcan": 2,
    }

    return X, params


def two_room_layout_raw(n=1000, seed=42):
    rng = _rng(seed)
    points = []

    while len(points) < n:
        x = rng.uniform(0.0, 2.0)
        y = rng.uniform(0.0, 2.0)

        # Vertical wall at x = 1, with a doorway around y = 1
        in_wall = (0.95 <= x <= 1.05) and not (0.85 <= y <= 1.15)

        if not in_wall:
            points.append([x, y])

    X = np.array(points)

    params = {
        "name": "two_room_layout",
        "dcan": 2,
        "wall": (0.95, 1.05, 0.0, 2.0),
        "door": (0.95, 1.05, 0.85, 1.15),
    }

    return X, params


def punctured_swiss_roll_raw(n=1000, seed=42):
    rng = _rng(seed)
    points = []
    t_values = []

    while len(points) < n:
        t = rng.uniform(1.5 * np.pi, 4.5 * np.pi)
        h = rng.uniform(0.0, 2.0)

        x = t * np.cos(t)
        y = h
        z = t * np.sin(t)

        # Remove a patch to create a puncture/missing region
        if not (7.0 <= t <= 9.0 and 0.7 <= h <= 1.3):
            points.append([x, y, z])
            t_values.append(t)

    X = np.array(points)

    params = {
        "name": "punctured_swiss_roll",
        "dcan": 3,
        "t": np.array(t_values),
    }

    return X, params


def torus_raw(n=1000, seed=42):
    rng = _rng(seed)

    u = rng.uniform(0.0, 2 * np.pi, n)
    v = rng.uniform(0.0, 2 * np.pi, n)

    R = 1.0
    r = 0.35

    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)

    X = np.column_stack([x, y, z])

    params = {
        "name": "torus",
        "dcan": 3,
        "u": u,
        "v": v,
        "major_radius": R,
        "minor_radius": r,
    }

    return X, params


def _warehouse_obstacles(
    floor_side=4.0,
    grid_size=3,
    obstacle_size=0.8,
    aisle_width=0.4,
):
    rects = []
    pitch = obstacle_size + aisle_width

    for i in range(grid_size):
        for j in range(grid_size):
            x0 = aisle_width + i * pitch
            y0 = aisle_width + j * pitch
            rects.append((x0, x0 + obstacle_size, y0, y0 + obstacle_size))

    return rects


def warehouse_layout_raw(n=1000, seed=42):
    rng = _rng(seed)

    floor_side = 4.0
    grid_size = 3
    obstacle_size = 0.8
    aisle_width = 0.4

    obstacles = _warehouse_obstacles(
        floor_side=floor_side,
        grid_size=grid_size,
        obstacle_size=obstacle_size,
        aisle_width=aisle_width,
    )

    points = []

    while len(points) < n:
        x = rng.uniform(0.0, floor_side)
        y = rng.uniform(0.0, floor_side)

        inside_obstacle = False

        for x_min, x_max, y_min, y_max in obstacles:
            if x_min < x < x_max and y_min < y < y_max:
                inside_obstacle = True
                break

        if not inside_obstacle:
            points.append([x, y])

    X = np.array(points)

    params = {
        "name": "warehouse_layout",
        "dcan": 2,
        "floor_side": floor_side,
        "grid_size": grid_size,
        "obstacle_size": obstacle_size,
        "aisle_width": aisle_width,
        "obstacles": obstacles,
    }

    return X, params


def generate_fig01_geometry(name, n=1000, seed=42):
    if name == "annulus":
        return annulus_raw(n=n, seed=seed)

    if name == "u_shaped_domain":
        return u_shaped_domain_raw(n=n, seed=seed)

    if name == "two_room_layout":
        return two_room_layout_raw(n=n, seed=seed)

    if name == "punctured_swiss_roll":
        return punctured_swiss_roll_raw(n=n, seed=seed)

    if name == "torus":
        return torus_raw(n=n, seed=seed)

    if name == "warehouse_layout":
        return warehouse_layout_raw(n=n, seed=seed)

    raise ValueError(f"Unknown Figure 1 geometry: {name}")