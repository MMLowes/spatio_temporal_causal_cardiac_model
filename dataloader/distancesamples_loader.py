import torch
import torch.utils.data
import numpy as np
import os


class DistanceSamplesLoader_wConditions(torch.utils.data.Dataset):
    def __init__(self, data_path, split_file=None, test=False,
                 time_sequence=None, n_samples_train=800, n_samples_test=8000,
                 test_timeframe=0, time_normalization=100, cache_in_memory=False,
                 conditions_file="conditions_v2.npz"):
        super().__init__()

        self.test = test
        self.n_samples = n_samples_test if test else n_samples_train
        self.time_normalization = time_normalization

        if time_sequence is not None:
            self.time_sequence = time_sequence
        elif test:
            self.time_sequence = np.array([test_timeframe])
        else:
            self.time_sequence = np.arange(0, 100, 5)

        self.conditions_file = conditions_file
        self.base_paths = self.get_base_paths(data_path, split_file)
        print("dataset len: ", len(self.base_paths))

        # Open all .npz files once, either memory-mapped (default) or fully loaded into RAM.
        # Memory-mapped (mmap_mode='r'): file handles stay open, the OS page cache keeps
        # hot pages in RAM, but only the ~800 sampled rows are actually read per step.
        # Full in-memory load (cache_in_memory=True): fastest per-step access, but costs
        # ~80 MB per patient — only practical for small datasets (< ~100 subjects).
        mmap_mode = None if cache_in_memory else 'r'
        self._file_cache = {}
        for idx, path in enumerate(self.base_paths):
            self._file_cache[idx] = {
                ts: np.load(path + "/samples_" + str(ts).zfill(2) + ".npz", mmap_mode=mmap_mode)
                for ts in self.time_sequence
            }

    def __len__(self):
        return len(self.base_paths)

    def _load_timestep(self, index, time_step):
        return self._file_cache[index][time_step]

    def __getitem__(self, index):
        n_samples = self.n_samples
        coord = np.zeros((n_samples * self.time_sequence.shape[0], 4))
        dist = np.zeros((n_samples * self.time_sequence.shape[0]))

        for i, time_step in enumerate(self.time_sequence):
            sample_file = self._load_timestep(index, time_step)
            sample = np.concatenate((sample_file["pos"], sample_file["neg"]))
            selected_indices = np.random.choice(sample.shape[0], n_samples, replace=False)
            sampled_time = sample[selected_indices, 4] / self.time_normalization
            coord[i * n_samples:(i + 1) * n_samples, :] = np.concatenate(
                [sample[selected_indices, 0:3], np.expand_dims(sampled_time, 1)], axis=1
            )
            dist[i * n_samples:(i + 1) * n_samples] = sample[selected_indices, 3]

        condition_path = self.base_paths[index] + "/" + self.conditions_file
        condition = np.load(condition_path)["cond"]

        return {
            "coord": coord,
            "dist": dist,
            "index": index,
            "condition": condition,
        }

    def get_base_paths(self, data_source, split, extension=""):
        file_path = []
        for dataset in split:
            for class_name in split[dataset]:
                for instance_name in split[dataset][class_name]:
                    instance_filename = os.path.join(data_source, instance_name, extension)
                    if not os.path.exists(instance_filename):
                        print("Not a path: ", instance_filename)
                        continue
                    file_path.append(instance_filename)
        return file_path
