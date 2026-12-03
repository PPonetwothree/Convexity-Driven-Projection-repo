"""Single protocol source. Importing this module never creates output files."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'config' / 'protocol.json'
CFG = json.loads(CONFIG_PATH.read_text())
DISPLAY = dict(zip(CFG['benchmarks'], ['Annulus', 'U-shaped domain', 'Two-room layout', 'Punctured Swiss roll', 'Torus', 'Warehouse layout']))

def output_dir(mode):
    if mode not in ('full', 'quick', 'pilot'):
        raise ValueError('Unknown run mode')
    return ROOT / 'outputs' / mode
