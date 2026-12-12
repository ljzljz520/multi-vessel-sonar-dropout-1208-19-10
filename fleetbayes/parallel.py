"""Four-core worker pool for full-grid prediction bands."""

import multiprocessing as mp
import os

import numpy as np

from . import gnb

_G = {}


def _init_worker(x, labels, region_of_cell, held_mask, width):
    _G["x"] = x
    _G["labels"] = labels
    _G["region_of_cell"] = region_of_cell
    _G["held_mask"] = held_mask
    _G["width"] = width


def _predict_band(args):
    start, end, mean, var, prior = args
    return gnb.predict_proba(_G["x"][start:end], mean, var, prior)


class WorkerPool:
    def __init__(self, lake, n_workers=None):
        n_workers = n_workers or min(4, os.cpu_count() or 1)
        ctx = mp.get_context("fork")
        self.n_workers = n_workers
        self._pool = ctx.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(
                lake.x,
                lake.labels,
                lake.region_of_cell,
                lake.held_mask,
                lake.width,
            ),
        )

    def predict_proba(self, n_cells, mean, var, prior):
        edges = np_linspace_edges(n_cells, self.n_workers)
        args = [
            (edges[i], edges[i + 1], mean, var, prior)
            for i in range(len(edges) - 1)
        ]
        parts = self._pool.map(_predict_band, args)
        return np.concatenate(parts, axis=0)

    def close(self):
        self._pool.close()
        self._pool.join()


def np_linspace_edges(n, chunks):
    edges = np.linspace(0, n, chunks + 1, dtype=np.int64)
    return edges.tolist()
