"""BirdNET+ Geomodel: species occurrence by location and week of the year

Example:

    import bioacoustics_model_zoo as bmz
    geo = bmz.BirdNETGeomodel()
    scores = geo(40.7128, -74.0060, 20)  # one row, one column per species
    species = geo.get_species_list(40.7128, -74.0060, 20)  # sorted, threshold 0.1
"""

import numpy as np
import pandas as pd

from bioacoustics_model_zoo.utils import (
    hf_download_cached,
    register_bmz_model,
    require,
)

GEOMODEL_REPO_ID = "sammlapp/BirdNET_GeoModel"
# pinned commit of the HF repo: files are loaded from the cache once downloaded
GEOMODEL_HF_REVISION = "976d2041372e442807f67cb9dfca7e1d08e9f68b"

# files on the HF repo for each version. File names changed between versions
# (12K / 17K classes), and only some formats are on HF for each version.
GEOMODEL_HF_FILES = {
    "4.0": {
        "checkpoint": "BirdNET+_Geomodel_V4.0_Global_17K_TorchScript.pt",
        "labels": "BirdNET+_Geomodel_V4.0_Global_17K_Labels.txt",
    },
    "3.0.3": {
        "checkpoint": "BirdNET+_Geomodel_V3.0.3_Global_12K_FP32.onnx",
        "labels": "BirdNET+_Geomodel_V3.0.3_Global_12K_Labels.txt",
    },
}

N_WEEKS = 48
_BATCH_ROWS = 4096  # rows per forward pass, to bound memory for large queries


def load_labels(labels_path):
    """Read a geomodel label file: id, scientific name, common name per line (tab-separated)

    Returns a DataFrame with columns species_id, scientific_name, common_name, in
    the model's output order.
    """
    rows = []
    with open(labels_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            parts += [parts[-1]] * (
                3 - len(parts)
            )  # missing names: repeat the last field
            rows.append(parts[:3])
    return pd.DataFrame(rows, columns=["species_id", "scientific_name", "common_name"])


def _year_round_mask(week):
    """week None, -1 or 0 means year-round"""
    return np.array([w is None or w in (-1, 0) for w in np.ravel(week)]).reshape(
        np.shape(week)
    )


@register_bmz_model
class BirdNETGeomodel:
    """BirdNET+ Geomodel: how likely each species is to occur at a place and week of the year

    Developed by the BirdNET team and provided under the model license at
    https://github.com/birdnet-team/geomodel (MIT code license; see MODEL_LICENSE.txt
    on the Hugging Face repo for the model weights).

    Version 4.0 (default) scores 17,612 species of the BirdNET taxonomy (birds,
    mammals, amphibians, insects, reptiles and fish). Its scores follow encounter
    rates: a score of 0.1 corresponds to a species reported on about 0.3% of eBird
    checklists, and 0.1 is the threshold the BirdNET team recommends for filtering.
    Version 3.0.3 (12,314 species) scored anything ever recorded nearby close to 1.

    For the BirdNET 2.4 meta-model, use `BirdNETOccurrenceModel`.

    Args:
        version: "4.0" (default) or "3.0.3"
        checkpoint_path: optional local checkpoint, instead of downloading the
            version's file from Hugging Face: a TorchScript `.pt` file or an `.onnx` file
        label_path: optional local label file (id, scientific name, common name per
            line, tab-separated), instead of downloading the version's file

    Attributes:
        classes: scientific names, in output order (the columns of `__call__`'s output)
        species_ids: BirdNET ids (v4.0, e.g. "BN00001") or GBIF taxon keys (v3.0.3)
        scientific_names, common_names: in output order

    Example:

    ```python
    import bioacoustics_model_zoo as bmz
    geo = bmz.BirdNETGeomodel()

    # scores for every species: a DataFrame with one row per query
    scores = geo(40.7128, -74.0060, 20)  # New York City, week 20
    scores = geo([40.71, 51.51], [-74.01, -0.13], [20, 20])  # several queries at once
    scores = geo(40.7128, -74.0060)  # week=None: year-round (max over the 48 weeks)

    # species above the threshold, sorted by score
    species = geo.get_species_list(40.7128, -74.0060, 20)  # threshold=0.1
    ```

    Weeks run from 1 to 48, four per month (days 1-7, 8-14, 15-21, 22-end).
    """

    def __init__(self, version="4.0", checkpoint_path=None, label_path=None):
        self.version = str(version)
        if (checkpoint_path is None or label_path is None) and (
            self.version not in GEOMODEL_HF_FILES
        ):
            raise ValueError(
                f"No download available for BirdNETGeomodel version {self.version!r}; "
                f"available: {list(GEOMODEL_HF_FILES)}. For another version, pass "
                "checkpoint_path and label_path."
            )

        if checkpoint_path is None or label_path is None:
            files = GEOMODEL_HF_FILES[self.version]
            if label_path is None:
                label_path = hf_download_cached(
                    GEOMODEL_REPO_ID, files["labels"], revision=GEOMODEL_HF_REVISION
                )
            if checkpoint_path is None:
                checkpoint_path = hf_download_cached(
                    GEOMODEL_REPO_ID,
                    files["checkpoint"],
                    revision=GEOMODEL_HF_REVISION,
                )
        checkpoint_path = str(checkpoint_path)

        labels = load_labels(label_path)
        self.species_ids = labels["species_id"].tolist()
        self.scientific_names = labels["scientific_name"].tolist()
        self.common_names = labels["common_name"].tolist()
        self.classes = self.scientific_names

        if checkpoint_path.endswith(".onnx"):
            ort = require(
                "onnxruntime",
                "pip install onnxruntime",
                needed_by=f"BirdNETGeomodel ({checkpoint_path.rsplit('/', 1)[-1]})",
            )
            self.backend = "onnx"
            self._session = ort.InferenceSession(
                checkpoint_path, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
        else:
            import torch

            self.backend = "torchscript"
            self._model = torch.jit.load(checkpoint_path, map_location="cpu").eval()

        n_out = self._scores(np.zeros((1, 3), np.float32) + [0, 0, 1]).shape[1]
        if n_out != len(self.classes):
            raise ValueError(
                f"Checkpoint has {n_out} outputs but the label file has "
                f"{len(self.classes)} rows"
            )

    def _scores(self, x):
        """model scores for rows of [lat, lon, week] (float32, week in 1..48)"""
        out = []
        for i in range(0, len(x), _BATCH_ROWS):
            chunk = np.ascontiguousarray(x[i : i + _BATCH_ROWS], dtype=np.float32)
            if self.backend == "onnx":
                out.append(self._session.run(None, {self._input_name: chunk})[0])
            else:
                import torch

                with torch.no_grad():
                    out.append(self._model(torch.from_numpy(chunk)).numpy())
        return np.concatenate(out)

    def __call__(self, lat, lon, week=None):
        """Scores for every species at one or more (lat, lon, week) queries

        Args:
            lat: latitude in [-90, 90], a number or an array of numbers
            lon: longitude in [-180, 180], a number or an array
            week: week of the year, 1-48, or None (default), -1 or 0 for year-round:
                the maximum score over the 48 weeks, as in the geomodel's predict.py.
                A number, None or an array (which may mix weeks and None/-1/0).
            lat, lon and week are broadcast against each other.

        Returns:
            DataFrame with one row per query and one column per species
            (`self.classes`), indexed by (lat, lon, week); year-round rows have week -1.
            Scores are not thresholded; see `get_species_list`.
        """
        week = np.asarray(week, dtype=object)
        lat, lon, week = np.broadcast_arrays(
            np.asarray(lat, dtype=object), np.asarray(lon, dtype=object), week
        )
        lat, lon, week = lat.ravel(), lon.ravel(), week.ravel()
        if any(v is None for v in lat) or any(v is None for v in lon):
            raise ValueError(
                "lat and lon are required; use get_species_list(None, None) for "
                "every species without a location"
            )
        lat, lon = lat.astype(np.float64), lon.astype(np.float64)
        if not ((np.abs(lat) <= 90).all() and (np.abs(lon) <= 180).all()):
            raise ValueError("lat must be in [-90, 90] and lon in [-180, 180]")

        year_round = _year_round_mask(week)
        weeks = np.where(year_round, -1, week).astype(np.float64)
        if not np.isin(weeks[~year_round], np.arange(1, N_WEEKS + 1)).all():
            raise ValueError(
                "week must be an integer 1-48, or None, -1 or 0 for year-round"
            )

        # one forward pass: each dated query once, each year-round query for all 48 weeks
        dated = np.flatnonzero(~year_round)
        yearly = np.flatnonzero(year_round)
        all_weeks = np.arange(1, N_WEEKS + 1)
        x = np.concatenate(
            [
                np.stack([lat[dated], lon[dated], weeks[dated]], axis=1),
                np.stack(
                    [
                        np.repeat(lat[yearly], N_WEEKS),
                        np.repeat(lon[yearly], N_WEEKS),
                        np.tile(all_weeks, len(yearly)),
                    ],
                    axis=1,
                ),
            ]
        ).astype(np.float32)
        raw = self._scores(x)

        scores = np.empty((len(lat), len(self.classes)), dtype=raw.dtype)
        scores[dated] = raw[: len(dated)]
        if len(yearly):
            scores[yearly] = (
                raw[len(dated) :].reshape(len(yearly), N_WEEKS, -1).max(axis=1)
            )

        index = pd.MultiIndex.from_arrays(
            [lat, lon, weeks.astype(int)], names=["lat", "lon", "week"]
        )
        return pd.DataFrame(scores, index=index, columns=self.classes)

    def get_species_list(self, lat, lon, week=None, threshold=0.1):
        """Species with score >= threshold at a location and week, sorted by score

        Args:
            lat, lon: location, as for `__call__`. Pass lat=None and lon=None for
                every species without scores (no filtering by location).
                Arrays of locations give a list of DataFrames, computed in one pass.
            week: 1-48, or None (default), -1 or 0 for year-round
            threshold: keep species with score >= threshold [default: 0.1, the
                BirdNET team's recommended threshold for version 4.0].
                None keeps every species.

        Returns:
            DataFrame with columns species_id, scientific_name, common_name,
            probability, sorted by probability (descending). With lat=lon=None, every
            species in output order, with probability NaN. For array inputs, a list
            of such DataFrames, one per query.
        """
        species = pd.DataFrame(
            {
                "species_id": self.species_ids,
                "scientific_name": self.scientific_names,
                "common_name": self.common_names,
            }
        )
        if lat is None and lon is None:
            species["probability"] = np.nan
            return species
        if lat is None or lon is None:
            raise ValueError(
                "Pass both lat and lon, or neither (lat=None, lon=None) for every "
                f"species; got lat={lat}, lon={lon}"
            )

        scores = self(lat, lon, week).to_numpy()
        lists = []
        for row in scores:
            keep = np.ones(len(row), bool) if threshold is None else row >= threshold
            order = np.flatnonzero(keep)[np.argsort(-row[keep], kind="stable")]
            df = species.iloc[order].reset_index(drop=True)
            df["probability"] = row[order]
            lists.append(df)

        is_batch = any(np.ndim(v) > 0 for v in (lat, lon, week))
        return lists if is_batch else lists[0]
