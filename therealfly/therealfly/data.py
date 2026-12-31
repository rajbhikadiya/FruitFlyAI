"""
Read-only access to the connectome files that therealfly is built on.

Why a separate module: the data currently lives inside a sibling project
(flybrain) that must not be modified. Every reader here opens files for
reading only and returns copies; keeping the paths in one place means the
day the data gets its own download step, one file changes.

TODO: replace FLYBRAIN_ROOT with a fetch of the public FlyEM male CNS v1.0
release (CC-BY, storage.googleapis.com/flyem-male-cns) plus a local
build_graph step, so the public repo does not depend on a private checkout.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FLYBRAIN_ROOT = Path(__file__).resolve().parents[2] / "flybrain"
# the release's annotation table, as downloaded (CC-BY 4.0)
ANNOTATIONS = FLYBRAIN_ROOT / "data" / "body-annotations.feather"
# NOT the release: flybrain's build of its synapse table (flybrain/build_graph.py):
# pairs with < 3 synapses dropped, weight = sign x count x 0.275 mV, sign from the
# predicted transmitter with monoamines at zero. cord.rhythm.MODEL lists the choices.
GRAPH = FLYBRAIN_ROOT / "build" / "graph.npz"

# MEASURED (FlyEM male CNS v1.0, as indexed by flybrain/build_graph.py):
# the number of traced, non-glia neurons, and therefore the row count of
# the connectivity matrix. Any other value means a different build.
N_NEURONS = 165_122


def load_annotations(path: Path = ANNOTATIONS) -> pd.DataFrame:
    """One row per annotated body (211,577 rows, 36 columns), unmodified."""
    return pd.read_feather(path)


def load_graph_index(path: Path = GRAPH) -> dict:
    """
    The neuron index of the simulator without the 2.5 GB matrix.

    np.load on an .npz decompresses one member at a time, so reading
    `bodies` and `superclass` costs a few MB, not the whole graph. That is
    why this exists: stage 0 must run while another process holds a brain.
    Returns {"bodies": int64[N] sorted, "superclass": str[N]}.
    """
    with np.load(path, allow_pickle=False) as z:
        bodies = np.array(z["bodies"], dtype=np.int64)
        superclass = np.array(z["superclass"]).astype(str)
    if len(bodies) != N_NEURONS:
        raise ValueError(f"{path}: {len(bodies)} neurons, expected {N_NEURONS}")
    if not np.all(np.diff(bodies) > 0):
        raise ValueError(f"{path}: bodies are not strictly sorted")
    return {"bodies": bodies, "superclass": superclass}


def index_of(bodies: np.ndarray, body_ids) -> np.ndarray:
    """Connectome row index for each bodyId; raises if any is not a neuron."""
    body_ids = np.asarray(body_ids, dtype=np.int64)
    pos = np.searchsorted(bodies, body_ids)
    pos = np.minimum(pos, len(bodies) - 1)
    missing = bodies[pos] != body_ids
    if missing.any():
        raise KeyError(f"{int(missing.sum())} bodyIds are not in the graph, e.g. {body_ids[missing][:5].tolist()}")
    return pos.astype(np.int64)
