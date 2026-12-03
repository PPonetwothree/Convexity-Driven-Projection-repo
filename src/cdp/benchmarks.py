"""The plotted obstacles and sampled domains use this same geometry definition."""
import numpy as np
from scipy.spatial.distance import pdist
from src.cdp.config import CFG
from src.cdp.randomness import rng

def warehouse_obstacles():
    g = CFG['geometry']; h = g['warehouse_obstacle_side'] / 2
    return [(x-h, x+h, y-h, y+h) for x in g['warehouse_centers'] for y in g['warehouse_centers']]

def raw_geometry(name, n, random):
    g = CFG['geometry']
    if name == 'annulus':
        a = random.uniform(0, 2*np.pi, n)
        lo, hi = g['annulus_radii']; r = np.sqrt(random.uniform(lo*lo, hi*hi, n))
        return np.column_stack((r*np.cos(a), r*np.sin(a)))
    if name == 'torus':
        u, v = random.uniform(0, 2*np.pi, (2, n)); R, r = g['torus_radii']
        return np.column_stack(((R+r*np.cos(v))*np.cos(u), (R+r*np.cos(v))*np.sin(u), r*np.sin(v)))
    pts = []
    while len(pts) < n:
        if name == 'punctured_swiss_roll':
            t = random.uniform(*np.array(g['swiss_t_pi'])*np.pi); h = random.uniform(*g['swiss_height'])
            if g['swiss_hole_t'][0] <= t <= g['swiss_hole_t'][1] and g['swiss_hole_h'][0] <= h <= g['swiss_hole_h'][1]:
                continue
            pts.append((t*np.cos(t), h, t*np.sin(t))); continue
        side = g.get({'u_shaped_domain':'u_square', 'two_room_layout':'two_room_square', 'warehouse_layout':'warehouse_square'}[name])
        x, y = random.uniform(0, side, 2)
        if name == 'u_shaped_domain' and not (x <= g['u_arm_width'] or x >= side-g['u_arm_width'] or y <= g['u_arm_width']):
            continue
        if name == 'two_room_layout' and g['wall_x'][0] <= x <= g['wall_x'][1] and not g['door_y'][0] <= y <= g['door_y'][1]:
            continue
        if name == 'warehouse_layout' and any(a <= x <= b and c <= y <= d for a,b,c,d in warehouse_obstacles()):
            continue
        pts.append((x,y))
    return np.array(pts)

def cloud(name, n, seed, calibration=False, transform=None):
    domain = 'calibration_' if calibration else ''
    raw = raw_geometry(name, n, rng(name, seed, n, domain+'geometry'))
    if transform is None:
        center = raw.mean(0); scale = float(pdist(raw).max()) if n > 1 else 1.
        transform = {'center': center.tolist(), 'scale': scale or 1.}
    canonical = (raw - transform['center']) / transform['scale']
    noise = rng(name, seed, n, domain+'nuisance').normal(0, CFG['nuisance_sd'], (n, CFG['ambient_dimension']-raw.shape[1]))
    return canonical, np.column_stack((canonical, noise)), transform
