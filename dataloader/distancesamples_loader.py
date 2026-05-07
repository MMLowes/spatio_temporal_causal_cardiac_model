import os

import numpy as np
import pandas as pd
import torch
import torch.utils.data


class DistanceSamplesLoader_wConditions(torch.utils.data.Dataset):
    """
    Dataset of 4D SDF samples with per-subject demographic conditions.

    Two condition sources are supported (mutually exclusive):

    CSV mode (causal model):
        Pass demography_csv, subject_id_col, and scm_node_order.
        The CSV is loaded once at __init__ and indexed by subject ID.
        The condition vector is [csv[node] for node in scm_node_order] in
        natural units (years, mmHg, 0/1), matching the ClinicalSCM's
        expected input.

    NPZ mode (baseline model):
        Leave demography_csv=None. Conditions are read from
        <subject_dir>/<conditions_file> (key "cond") as before.

    In both modes, the condition vector is returned under the key "condition"
    as a float32 numpy array, and the subject_id is returned under "subject_id"
    for downstream logging and counterfactual bookkeeping.
    """

    def __init__(
        self,
        data_path,
        split_file=None,
        test=False,
        time_sequence=None,
        n_samples_train=800,
        n_samples_test=8000,
        test_timeframe=0,
        time_encoding=True,
        cache_in_memory=False,
        # NPZ fallback (baseline model)
        conditions_file="conditions_v2.npz",
        # CSV mode (causal model)
        demography_csv=None,
        subject_id_col="ID",
        scm_node_order=None,
        column_mapping=None,
    ):
        super().__init__()

        self.test = test
        self.n_samples = n_samples_test if test else n_samples_train
        self.time_encoding = time_encoding
        self.conditions_file = conditions_file

        if time_sequence is not None:
            self.time_sequence = time_sequence
        elif test:
            self.time_sequence = np.array([test_timeframe])
        else:
            self.time_sequence = np.arange(0, 100, 5)

        self.base_paths, self.subject_ids = self._get_base_paths(data_path, split_file)
        print(f"dataset len: {len(self.base_paths)}")

        # ── CSV demographics ───────────────────────────────────────────────────
        self._demography = None
        if demography_csv is not None:
            if scm_node_order is None:
                raise ValueError(
                    "scm_node_order must be provided when demography_csv is set."
                )
            self._demography = self._load_demography_csv(
                demography_csv, subject_id_col, scm_node_order, column_mapping
            )
            # Verify every subject in the split has a CSV entry
            missing = [sid for sid in self.subject_ids if sid not in self._demography]
            if missing:
                raise KeyError(
                    f"{len(missing)} subject(s) from the split are missing in "
                    f"{demography_csv}: {missing[:5]}{'…' if len(missing) > 5 else ''}"
                )

        # ── SDF sample cache ───────────────────────────────────────────────────
        mmap_mode = None if cache_in_memory else "r"
        self._file_cache = {}
        for idx, path in enumerate(self.base_paths):
            self._file_cache[idx] = {
                ts: np.load(
                    os.path.join(path, f"samples_{str(ts).zfill(2)}.npz"),
                    mmap_mode=mmap_mode,
                )
                for ts in self.time_sequence
            }

    # ──────────────────────────────────────────────────────────────────────────
    # Construction helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _load_demography_csv(csv_path, subject_id_col, scm_node_order, column_mapping=None):
        """
        Load CSV and return {subject_id: float32 array} for scm_node_order columns.

        column_mapping: optional {scm_node_name: csv_column_name} dict for cases
        where the CSV uses different names than the SCM nodes (e.g. {"hr": "HR",
        "diabetes": "diabets", "smoking": "smoker"}).  Only entries that differ
        from the node name need to be listed.
        """
        df = pd.read_csv(csv_path)

        if subject_id_col not in df.columns:
            raise ValueError(
                f"subject_id_col '{subject_id_col}' not found in {csv_path}. "
                f"Available columns: {list(df.columns)}"
            )

        # Resolve each SCM node to its actual CSV column name
        mapping = column_mapping or {}
        resolved = {node: mapping.get(node, node) for node in scm_node_order}

        missing_cols = [
            f"{node} -> {col}" for node, col in resolved.items() if col not in df.columns
        ]
        if missing_cols:
            raise ValueError(
                f"CSV columns not found in {csv_path}: {missing_cols}. "
                f"Available columns: {list(df.columns)}"
            )

        df = df.set_index(subject_id_col)
        csv_columns = [resolved[node] for node in scm_node_order]
        return {
            str(sid): df.loc[sid, csv_columns].to_numpy(dtype=np.float32)
            for sid in df.index
        }

    @staticmethod
    def _get_base_paths(data_source, split):
        """Return (paths, subject_ids) for every subject in the split file."""
        paths = []
        subject_ids = []
        for dataset in split:
            for class_name in split[dataset]:
                for instance_name in split[dataset][class_name]:
                    path = os.path.join(data_source, instance_name)
                    if not os.path.exists(path):
                        print(f"Not a path: {path}")
                        continue
                    paths.append(path)
                    subject_ids.append(instance_name)
        return paths, subject_ids

    # ──────────────────────────────────────────────────────────────────────────
    # Dataset interface
    # ──────────────────────────────────────────────────────────────────────────

    def __len__(self):
        return len(self.base_paths)

    def __getitem__(self, index):
        n_samples = self.n_samples
        n_timesteps = self.time_sequence.shape[0]
        coord = np.zeros((n_samples * n_timesteps, 5 if self.time_encoding else 4), dtype=np.float32)
        dist  = np.zeros((n_samples * n_timesteps,),  dtype=np.float32)

        for i, time_step in enumerate(self.time_sequence):
            sample_file = self._file_cache[index][time_step]
            sample = np.concatenate((sample_file["pos"], sample_file["neg"]))
            idx = np.random.choice(sample.shape[0], n_samples, replace=False)
            if self.time_encoding:
                coord[i * n_samples:(i + 1) * n_samples] = np.column_stack(
                [sample[idx, 0:3], np.cos(2*np.pi*sample[idx, 4] / 100), np.sin(2*np.pi*sample[idx, 4] / 100)]
                ) 
            else:
                coord[i * n_samples:(i + 1) * n_samples] = sample[idx, 0:4]
            
            dist[i * n_samples:(i + 1) * n_samples] = sample[idx, 3]

        # Demographics
        subject_id = self.subject_ids[index]
        if self._demography is not None:
            condition = self._demography[subject_id]
        else:
            condition = np.load(
                os.path.join(self.base_paths[index], self.conditions_file)
            )["cond"].astype(np.float32)

        return {
            "coord":      coord,
            "dist":       dist,
            "index":      index,
            "condition":  condition,
            "subject_id": subject_id,
        }
