"""Stable, disjoint SeedSequence keys; no process-dependent Python hashes."""
import numpy as np
from src.cdp.config import CFG

def key(benchmark, seed, n, stream, *extra):
    r = CFG['random']
    return [r['root_entropy'], r['benchmark_ids'].get(benchmark, 0), int(seed), int(n), r['streams'][stream], *map(int, extra)]

def rng(benchmark, seed, n, stream, *extra):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key(benchmark, seed, n, stream, *extra))))

def integer_seed(benchmark, seed, n, stream, *extra):
    return int(rng(benchmark, seed, n, stream, *extra).integers(0, 2**31 - 1))
