import numpy as np
import torch
from torch.utils.data import Dataset
import warnings
warnings.filterwarnings('ignore')


class PlantTimeSeriesDataset(Dataset):


    def __init__(self, X, y, plant_ids, seq_len=10, stride=1):

        self.seq_len = seq_len
        self.stride = stride
        self.n_plants = len(np.unique(plant_ids))
        self.n_features = X.shape[1]

        # Organize data by plant and create sequences
        self.sequences = []
        self.labels = []
        self.plant_ids_seq = []

        print(f"\nCreating sequences with seq_len={seq_len}, stride={stride}...")

        for plant_id in np.unique(plant_ids):
            plant_mask = plant_ids == plant_id
            plant_X = X[plant_mask]
            plant_y = y[plant_mask]

            # Skip plants with insufficient data
            if len(plant_X) < seq_len:
                print(f"  Skipping Plant {plant_id}: only {len(plant_X)} timesteps (need {seq_len})")
                continue

            # Create sequences with sliding window
            n_sequences = 0
            for i in range(0, len(plant_X) - seq_len + 1, stride):
                seq_X = plant_X[i:i + seq_len]
                seq_y = plant_y[i + seq_len - 1]  # Label of last timestep

                self.sequences.append(seq_X)
                self.labels.append(seq_y)
                self.plant_ids_seq.append(plant_id)
                n_sequences += 1

            print(f"  Plant {plant_id}: {len(plant_X)} timesteps => {n_sequences} sequences")

        # Convert to numpy arrays for efficiency
        self.sequences = np.array(self.sequences)
        self.labels = np.array(self.labels)
        self.plant_ids_seq = np.array(self.plant_ids_seq)

        print(f"\nTotal sequences created: {len(self.sequences)}")

        # Print class distribution
        from collections import Counter
        label_dist = Counter(self.labels)
        print(f"Sequence label distribution:")
        for label_idx, count in sorted(label_dist.items()):
            print(f"  Class {label_idx}: {count} sequences ({count / len(self.labels) * 100:.1f}%)")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {
            'plant_id': self.plant_ids_seq[idx],
            'sequence': torch.FloatTensor(self.sequences[idx]),
            'label': torch.LongTensor([self.labels[idx]])
        }


class PlantTimeSeriesDatasetFromArrays(Dataset):


    def __init__(self, sequences, labels, plant_ids):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
        self.plant_ids = plant_ids

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {
            'plant_id': self.plant_ids[idx],
            'sequence': self.sequences[idx],
            'label': torch.LongTensor([self.labels[idx]])
        }


def collate_fn(batch, n_plants, n_features, seq_len):

    batch_size = len(batch)

    # Initialize tensors
    X = torch.zeros(batch_size, seq_len, n_plants, n_features)
    y = torch.zeros(batch_size, n_plants, dtype=torch.long)

    for i, sample in enumerate(batch):
        plant_id = sample['plant_id']
        # Handle plant_id as index (0-based or 1-based)
        plant_idx = int(plant_id) - 1 if plant_id > 0 else 0
        plant_idx = min(plant_idx, n_plants - 1)  # Clamp to valid range

        X[i, :, plant_idx, :] = sample['sequence']
        y[i, plant_idx] = sample['label']

    return X, y