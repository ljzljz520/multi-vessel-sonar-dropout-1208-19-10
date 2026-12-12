"""Deterministic synthetic lake-grid dataset.

The lake is a fixed H x W grid of cells. Each cell carries d features drawn
around one of K habitat-class centers; the hidden class field is spatially
smooth so adjacent cells tend to agree. The grid is tiled into regions and
checkerboard regions are held out for scoring.

Everything is seeded, so two runs with the same seed are bit-identical.
"""

import numpy as np

DEFAULT_HEIGHT = 600
DEFAULT_WIDTH = 600
DEFAULT_CLASSES = 5
DEFAULT_FEATURES = 6
DEFAULT_REGION_ROWS = 6
DEFAULT_REGION_COLS = 6
DEFAULT_BOATS = 3
DEFAULT_STEPS = 6


class Lake:
    def __init__(
        self,
        height=DEFAULT_HEIGHT,
        width=DEFAULT_WIDTH,
        n_classes=DEFAULT_CLASSES,
        n_features=DEFAULT_FEATURES,
        region_rows=DEFAULT_REGION_ROWS,
        region_cols=DEFAULT_REGION_COLS,
        n_boats=DEFAULT_BOATS,
        n_steps=DEFAULT_STEPS,
        seed=20261212,
    ):
        self.height = height
        self.width = width
        self.n_cells = height * width
        self.n_classes = n_classes
        self.n_features = n_features
        self.region_rows = region_rows
        self.region_cols = region_cols
        self.n_regions = region_rows * region_cols
        self.n_boats = n_boats
        self.n_steps = n_steps

        rng = np.random.default_rng(seed)
        self.centers = rng.normal(0.0, 4.0, size=(n_classes, n_features))

        rows = np.arange(height)[:, None]
        cols = np.arange(width)[None, :]
        yy = (rows / max(height - 1, 1)) * 2.0 - 1.0
        xx = (cols / max(width - 1, 1)) * 2.0 - 1.0

        # Smooth, deterministic per-class spatial field.
        field = np.zeros((n_classes, height, width), dtype=np.float64)
        for c in range(n_classes):
            f1 = 1.0 + rng.uniform(0.0, 2.0)
            f2 = 1.0 + rng.uniform(0.0, 2.0)
            p1 = rng.uniform(0.0, 2 * np.pi)
            p2 = rng.uniform(0.0, 2 * np.pi)
            a = rng.uniform(0.6, 1.4)
            b = rng.uniform(0.6, 1.4)
            field[c] = a * np.sin(f1 * np.pi * yy + p1) + b * np.cos(
                f2 * np.pi * xx + p2
            )

        noise = rng.normal(0.0, 0.35, size=(n_classes, height, width))
        labels = np.argmax(field + noise, axis=0).astype(np.int64)
        self.labels = labels.reshape(-1)

        # Fixed cell features: habitat center plus per-cell observation noise.
        cell_noise = rng.normal(0.0, 1.0, size=(self.n_cells, n_features))
        self.x = self.centers[self.labels] + cell_noise

        rh = height // region_rows
        rw = width // region_cols
        cell_rows = np.arange(self.n_cells) // width
        cell_cols = np.arange(self.n_cells) % width
        region_of_cell = (cell_rows // rh) * region_cols + (cell_cols // rw)
        self.region_of_cell = region_of_cell
        self.region_held = np.zeros(self.n_regions, dtype=bool)
        for r in range(region_rows):
            for c in range(region_cols):
                rid = r * region_cols + c
                self.region_held[rid] = (r + c) % 2 == 0
        self.held_regions = np.flatnonzero(self.region_held)
        assert len(self.held_regions) == self.n_regions // 2

        held_cells = self.region_held[region_of_cell]
        train_cells = np.flatnonzero(~held_cells)
        perm = np.random.default_rng(seed + 1).permutation(train_cells)
        shards = np.array_split(perm, n_boats)

        # Fixed "valid global batches": identical sequence in every run.
        self.batch_cells = []   # [step][boat] -> index array
        for s in range(n_steps):
            step_batches = []
            for b in range(n_boats):
                chunks = np.array_split(shards[b], n_steps)
                step_batches.append(np.asarray(chunks[s], dtype=np.int64))
            self.batch_cells.append(step_batches)

        self.boat_names = [f"船{chr(0x41 + b)}" for b in range(n_boats)]
        self.held_mask = held_cells

    def batch(self, step, boat):
        idx = self.batch_cells[step][boat]
        return self.x[idx], self.labels[idx], idx

    def held_region_cells(self, region_id):
        return np.flatnonzero(
            self.held_mask & (self.region_of_cell == region_id)
        )
