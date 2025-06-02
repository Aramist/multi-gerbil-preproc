import typing as tp
from functools import partial

import numpy as np
import pandas as pd
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge


class Animal:
    low_score_threshold = 0.2

    def __init__(
        self,
        frame_indices: np.ndarray,
        nodes: dict[str, np.ndarray],
        node_scores: dict[str, np.ndarray],
        node_names: tp.Optional[list[str]] = None,
    ):
        """A wrapper around animal track data which allows for automatic interpolation.

        Args:
            frame_indices (np.ndarray): Indices (in the video) associated with each track.
                Should have same length as all value arrays in nodes
            nodes (dict[str, np.ndarray]): Dictionary of (n, 2) arrays containing (x,y) coordinates for each track
            node_scores (dict[str, np.ndarray]): Dictionary of (n,) arrays containing SLEAP scores for each track
            node_names (tp.Optional[list[str]]): Ordering to use for nodes.
        """

        self.node_names = node_names
        if node_names is None:
            self.node_names = list(nodes.keys())
        self.nodes = nodes
        self.scores = node_scores
        self.indices = frame_indices
        self.models: dict[str, "partial"] = {}

        # Construct interpolation functions
        for node_name, node in self.nodes.items():
            for dim_idx in range(2):
                node_dim = node[:, dim_idx]  # 1d
                # For each node, create a subset of frame_idx where no nans are present
                valid_mask = ~np.isnan(node_dim)
                valid_mask &= ~np.isnan(self.scores[node_name])
                weight = self.scores[node_name]
                valid_mask &= weight > Animal.low_score_threshold

                node_dim = node_dim[valid_mask]
                idx = self.indices[valid_mask]  # 1d
                # Threshold for low scores
                model = partial(
                    np.interp, xp=idx, fp=node_dim, left=np.nan, right=np.nan
                )
                dim = ("x", "y")[dim_idx]
                self.models[f"{node_name}.{dim}"] = model

    def __getitem__(self, frame_idx: int | np.ndarray | tuple):
        arr_slice = (slice(None, None, None),)
        # tuple unpacking
        if isinstance(frame_idx, tuple):
            arr_slice = (slice(None, None, None), *frame_idx[1:])
            frame_idx = frame_idx[0]

        if isinstance(frame_idx, int):
            frame_idx = np.array(frame_idx)
        elif isinstance(frame_idx, np.ndarray):
            pass
        elif isinstance(frame_idx, slice):
            start = frame_idx.start or 0
            stop = frame_idx.stop or self.indices.max() + 1
            step = frame_idx.step or 1
            frame_idx = np.arange(start, stop, step)
        else:
            raise ValueError(
                f"Invalid indexing argument type: {type(frame_idx)}. Expected int, np.ndarray, or slice."
            )

        tracks = []
        for node_name in self.node_names:
            xy = np.stack(
                [
                    self.models[f"{node_name}.x"](frame_idx),
                    self.models[f"{node_name}.y"](frame_idx),
                ],
                axis=-1,
            )
            tracks.append(xy)
        return np.stack(tracks, axis=1)[arr_slice]  # batch, nodes, 2

    def __setitem__(self, *args):
        raise AttributeError("Animal is immutable")

    def __delitem__(self, *args):
        raise AttributeError("Animal is immutable")

    def __len__(self):
        return self.indices.max()


def extract_tracks(df: pd.DataFrame) -> list[Animal]:
    """Extracts animal tracks from a DataFrame containing SLEAP tracking data.

    Args:
        df (pd.DataFrame): DataFrame containing SLEAP tracking data with columns for animal tracks.
        This script uses the nose and head nodes, so the columns should include nose.x, nose.y, nose.score,
        and the corresponding columns for head.

    Returns:
        list[Animal]: A list of Animal instances, each representing a tracked animal with interpolated coordinates.
    """
    # For each animal and node of interest, extract the coords, frame indices, and scores:
    # Currently care about nose and head
    nodes_we_care_abt = (
        "nose",
        "head",
    )
    animal_ids = df["track"].unique()
    animal_tracks = []
    for animal in animal_ids:
        animal_df = df[df["track"] == animal]
        frame_indices = animal_df["frame_idx"].to_numpy()
        nodes = {}
        scores = {}
        for node_name in nodes_we_care_abt:
            x = animal_df[f"{node_name}.x"].to_numpy()
            y = animal_df[f"{node_name}.y"].to_numpy()
            score = animal_df[f"{node_name}.score"].to_numpy()
            nodes[node_name] = np.stack([x, y], axis=-1)
            scores[node_name] = score
        animal_instance = Animal(frame_indices, nodes, scores, nodes_we_care_abt)
        animal_tracks.append(animal_instance)

    return animal_tracks


if __name__ == "__main__":
    test_file = "/Users/atanelus/center-session_135_video-0.tracks.csv"
    df = pd.read_csv(test_file)
    print(df.columns)
    print(df.head())
    print()

    animals = extract_tracks(df)
    a0 = animals[0]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    nose = a0[:, 0]
    head = a0[:, 1]

    print(a0.nodes["nose"].shape)
    ax.plot(nose[:, 0], nose[:, 1], label="nose, interpolated", c="blue")
    ax.scatter(
        a0.nodes["nose"][:, 0],
        a0.nodes["nose"][:, 1],
        label="nose, original",
        s=10,
        c="red",
    )
    ax.legend()

    plt.show()
