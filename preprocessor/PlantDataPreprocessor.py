import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
from preprocessor.PlantTimeSeriesDataset import *


class PlantDataPreprocessor:

    def __init__(self, csv_path):
        """Load and initialize data"""
        print("=" * 70)
        print("LOADING DATA")
        print("=" * 70)

        self.df = pd.read_csv(csv_path)
        print(f"Loaded {len(self.df)} rows from {csv_path}")

        # Show data structure
        print(f"\nColumns: {list(self.df.columns)}")
        print(f"\nFirst few rows:")
        print(self.df.head())

        # Initialize
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_cols = None
        self.X = None
        self.y = None
        self.plant_ids = None
        self.timestamps = None

    def preprocess(self):

        print("\n" + "=" * 70)
        print("PREPROCESSING")
        print("=" * 70)

        # Check for required columns
        required_cols = ['Plant_ID', 'Timestamp', 'Plant_Health_Status']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Missing required column: {col}")

        # Sort by Plant_ID and Timestamp (CRITICAL for time series)
        print("\nSorting by Plant_ID and Timestamp...")
        self.df = self.df.sort_values(['Plant_ID', 'Timestamp']).reset_index(drop=True)

        # Check original class distribution
        print("\n" + "-" * 70)
        print("ORIGINAL CLASS DISTRIBUTION")
        print("-" * 70)
        status_counts = self.df['Plant_Health_Status'].value_counts()
        print(status_counts)
        print(f"\nTotal samples: {len(self.df)}")
        for status, count in status_counts.items():
            print(f"  {status}: {count} ({count / len(self.df) * 100:.1f}%)")

        # Check data per plant
        print("\n" + "-" * 70)
        print("PER-PLANT SUMMARY")
        print("-" * 70)
        n_plants = self.df['Plant_ID'].nunique()
        print(f"Number of unique plants: {n_plants}")

        plant_summary = self.df.groupby('Plant_ID').agg({
            'Timestamp': 'count',
            'Plant_Health_Status': lambda x: x.value_counts().to_dict()
        }).rename(columns={'Timestamp': 'n_samples'})

        print("\nFirst 10 plants:")
        print(plant_summary.head(10))

        # Check if any plants have too few samples
        min_samples = plant_summary['n_samples'].min()
        max_samples = plant_summary['n_samples'].max()
        avg_samples = plant_summary['n_samples'].mean()
        print(f"\nSamples per plant - Min: {min_samples}, Max: {max_samples}, Avg: {avg_samples:.1f}")

        # Identify feature columns (numeric columns except ID, timestamp, label)
        exclude_cols = ['Plant_ID', 'Timestamp', 'Plant_Health_Status']
        self.feature_cols = [col for col in self.df.columns
                             if col not in exclude_cols and
                             pd.api.types.is_numeric_dtype(self.df[col])]

        print(f"\n" + "-" * 70)
        print(f"FEATURE COLUMNS ({len(self.feature_cols)})")
        print("-" * 70)
        print(self.feature_cols)

        # Handle missing values
        if self.df[self.feature_cols].isnull().any().any():
            print("\nWarning: Missing values detected. Filling with column means...")
            self.df[self.feature_cols] = self.df[self.feature_cols].fillna(
                self.df[self.feature_cols].mean()
            )

        # Normalize features
        print("\nNormalizing features with StandardScaler...")
        self.df[self.feature_cols] = self.scaler.fit_transform(self.df[self.feature_cols])

        # Encode labels
        print("\nEncoding labels...")
        self.label_encoder.fit(self.df['Plant_Health_Status'])
        print(f"Label mapping: {dict(enumerate(self.label_encoder.classes_))}")

        # Extract arrays
        self.X = self.df[self.feature_cols].values
        self.y = self.label_encoder.transform(self.df['Plant_Health_Status'])
        self.plant_ids = self.df['Plant_ID'].values
        self.timestamps = self.df['Timestamp'].values

        print("\n" + "=" * 70)
        print("PREPROCESSING COMPLETE")
        print("=" * 70)
        print(f"Features shape: {self.X.shape}")
        print(f"Labels shape: {self.y.shape}")
        print(f"Unique plants: {len(np.unique(self.plant_ids))}")

        return self.X, self.y, self.plant_ids, self.timestamps, self.feature_cols

    def get_label_mapping(self):

        return dict(enumerate(self.label_encoder.classes_))

    def split_for_decision_tree(self, test_size=0.2, random_state=42):

        print("\n" + "=" * 70)
        print("SPLITTING FOR DECISION TREE")
        print("=" * 70)

        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y,
            test_size=test_size,
            random_state=random_state,
            stratify=self.y
        )

        print(f"Train: {len(X_train)} samples")
        print(f"Test: {len(X_test)} samples")

        # Check distribution
        train_dist = Counter(y_train)
        test_dist = Counter(y_test)

        print("\nTrain distribution:")
        for class_idx in sorted(train_dist.keys()):
            print(f"  Class {class_idx}: {train_dist[class_idx]} ({train_dist[class_idx] / len(y_train) * 100:.1f}%)")

        print("\nTest distribution:")
        for class_idx in sorted(test_dist.keys()):
            print(f"  Class {class_idx}: {test_dist[class_idx]} ({test_dist[class_idx] / len(y_test) * 100:.1f}%)")

        return X_train, y_train, X_test, y_test

    def split_for_tgcn(self, seq_len=10, batch_size=16, train_ratio=0.7, val_ratio=0.15,
                       stride=1, augment=True, seed=42):

        print("\n" + "=" * 70)
        print("CREATING T-GCN SEQUENCES")
        print("=" * 70)

        n_plants = len(np.unique(self.plant_ids))
        n_features = self.X.shape[1]

        # Check distribution before sequence creation
        print("\n1. ORIGINAL DATA DISTRIBUTION:")
        print(f"   Total samples: {len(self.y)}")
        original_dist = Counter(self.y)
        for class_idx in sorted(original_dist.keys()):
            class_name = self.label_encoder.classes_[class_idx]
            print(f"   Class {class_idx} ({class_name}): {original_dist[class_idx]} "
                  f"({original_dist[class_idx] / len(self.y) * 100:.1f}%)")

        # Create sequences with sliding window
        print(f"\n2. CREATING SEQUENCES (seq_len={seq_len}, stride={stride}):")

        sequences = []
        labels = []
        seq_plant_ids = []

        for plant_id in np.unique(self.plant_ids):
            plant_mask = self.plant_ids == plant_id
            plant_X = self.X[plant_mask]
            plant_y = self.y[plant_mask]

            # Skip plants with insufficient data
            if len(plant_X) < seq_len:
                print(f"   Skipping Plant {plant_id}: only {len(plant_X)} timesteps")
                continue

            # Check this plant's label distribution
            plant_label_dist = Counter(plant_y)

            # Create sequences with sliding window
            n_sequences = 0
            for i in range(0, len(plant_X) - seq_len + 1, stride):
                seq_X = plant_X[i:i + seq_len]
                seq_y = plant_y[i + seq_len - 1]  # Label of last timestep

                sequences.append(seq_X)
                labels.append(seq_y)
                seq_plant_ids.append(plant_id)
                n_sequences += 1

            if n_sequences > 0:
                print(f"   Plant {plant_id}: {len(plant_X)} timesteps => {n_sequences} sequences "
                      f"(labels: {dict(plant_label_dist)})")

        sequences = np.array(sequences)
        labels = np.array(labels)
        seq_plant_ids = np.array(seq_plant_ids)

        print(f"\n   Total sequences created: {len(sequences)}")
        print(f"   Data utilization: {len(sequences) / len(self.X) * 100:.1f}%")

        # Check distribution after sequence creation
        print("\n3. SEQUENCE DISTRIBUTION (BEFORE AUGMENTATION):")
        seq_dist = Counter(labels)
        for class_idx in sorted(seq_dist.keys()):
            class_name = self.label_encoder.classes_[class_idx]
            print(f"   Class {class_idx} ({class_name}): {seq_dist[class_idx]} "
                  f"({seq_dist[class_idx] / len(labels) * 100:.1f}%)")

        # Augment minority classes if requested
        if augment:
            sequences, labels = self._augment_minority_classes(
                sequences, labels, target_ratio=0.4
            )
            seq_plant_ids = np.zeros(len(labels))  # Reset plant IDs after augmentation

        # Create dataset
        dataset = PlantTimeSeriesDatasetFromArrays(sequences, labels, seq_plant_ids)

        # Stratified split into train/val/test
        print("\n4. SPLITTING INTO TRAIN/VAL/TEST:")

        # First split: train vs (val + test)
        test_ratio = 1 - train_ratio - val_ratio
        train_indices, temp_indices = train_test_split(
            np.arange(len(dataset)),
            test_size=(val_ratio + test_ratio),
            stratify=labels,
            random_state=seed
        )

        # Second split: val vs test
        temp_labels = [labels[i] for i in temp_indices]
        val_size = val_ratio / (val_ratio + test_ratio)  # Proportion of temp for validation

        val_indices, test_indices = train_test_split(
            temp_indices,
            test_size=(1 - val_size),
            stratify=temp_labels,
            random_state=seed
        )

        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        val_dataset = torch.utils.data.Subset(dataset, val_indices)
        test_dataset = torch.utils.data.Subset(dataset, test_indices)

        print(f"   Train sequences: {len(train_dataset)} ({train_ratio * 100:.1f}%)")
        print(f"   Val sequences: {len(val_dataset)} ({val_ratio * 100:.1f}%)")
        print(f"   Test sequences: {len(test_dataset)} ({test_ratio * 100:.1f}%)")

        # Check train distribution
        train_labels = [labels[i] for i in train_indices]
        train_dist = Counter(train_labels)
        print("\n   Train distribution:")
        for class_idx in sorted(train_dist.keys()):
            class_name = self.label_encoder.classes_[class_idx]
            print(f"      Class {class_idx} ({class_name}): {train_dist[class_idx]} "
                  f"({train_dist[class_idx] / len(train_labels) * 100:.1f}%)")

        # Check validation distribution
        val_labels = [labels[i] for i in val_indices]
        val_dist = Counter(val_labels)
        print("\n   Validation distribution:")
        for class_idx in sorted(val_dist.keys()):
            class_name = self.label_encoder.classes_[class_idx]
            print(f"      Class {class_idx} ({class_name}): {val_dist[class_idx]} "
                  f"({val_dist[class_idx] / len(val_labels) * 100:.1f}%)")

        # Check test distribution
        test_labels = [labels[i] for i in test_indices]
        test_dist = Counter(test_labels)
        print("\n   Test distribution:")
        for class_idx in sorted(test_dist.keys()):
            class_name = self.label_encoder.classes_[class_idx]
            print(f"      Class {class_idx} ({class_name}): {test_dist[class_idx]} "
                  f"({test_dist[class_idx] / len(test_labels) * 100:.1f}%)")

        # Create WeightedRandomSampler for training
        print("\n5. CREATING WEIGHTED SAMPLER:")
        class_counts = Counter(train_labels)
        sample_weights = [1.0 / class_counts[label] for label in train_labels]
        train_sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True
        )

        for class_idx in sorted(class_counts.keys()):
            weight = 1.0 / class_counts[class_idx]
            print(f"   Class {class_idx}: weight = {weight:.4f}")

        # Create dataloaders
        from torch.utils.data import DataLoader

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            collate_fn=lambda batch: collate_fn(batch, n_plants, n_features, seq_len)
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,  # Never shuffle validation
            collate_fn=lambda batch: collate_fn(batch, n_plants, n_features, seq_len)
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate_fn(batch, n_plants, n_features, seq_len)
        )

        print("\n" + "=" * 70)
        print("T-GCN DATASET CREATION COMPLETE")
        print("=" * 70)

        return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset, n_plants, n_features



    def _augment_minority_classes(self, sequences, labels, target_ratio=0.4):

        print("\n   AUGMENTING MINORITY CLASSES:")

        class_counts = Counter(labels)
        majority_count = max(class_counts.values())
        target_count = int(majority_count * target_ratio)

        augmented_sequences = list(sequences)
        augmented_labels = list(labels)

        for class_idx in sorted(class_counts.keys()):
            current_count = class_counts[class_idx]

            if current_count < target_count:
                class_mask = labels == class_idx
                class_sequences = sequences[class_mask]

                n_to_generate = target_count - current_count

                print(f"      Class {class_idx}: {current_count} => {target_count} "
                      f"(+{n_to_generate} synthetic)")

                for _ in range(n_to_generate):
                    if len(class_sequences) > 1:
                        # Interpolate between two random sequences
                        idx1, idx2 = np.random.choice(len(class_sequences), 2, replace=False)
                        seq1, seq2 = class_sequences[idx1], class_sequences[idx2]

                        alpha = np.random.uniform(0.3, 0.7)
                        synthetic_seq = alpha * seq1 + (1 - alpha) * seq2

                        # Add small noise
                        noise = np.random.normal(0, 0.02, synthetic_seq.shape)
                        synthetic_seq = synthetic_seq + noise
                    else:
                        # Only one sequence, add noise
                        seq = class_sequences[0]
                        noise = np.random.normal(0, 0.05, seq.shape)
                        synthetic_seq = seq + noise

                    augmented_sequences.append(synthetic_seq)
                    augmented_labels.append(class_idx)

        augmented_sequences = np.array(augmented_sequences)
        augmented_labels = np.array(augmented_labels)

        # Shuffle
        shuffle_idx = np.random.permutation(len(augmented_sequences))
        augmented_sequences = augmented_sequences[shuffle_idx]
        augmented_labels = augmented_labels[shuffle_idx]

        print(f"\n   AFTER AUGMENTATION:")
        print(f"      Total sequences: {len(augmented_sequences)}")
        new_counts = Counter(augmented_labels)
        for class_idx in sorted(new_counts.keys()):
            class_name = self.label_encoder.classes_[class_idx]
            print(f"      Class {class_idx} ({class_name}): {new_counts[class_idx]} "
                  f"({new_counts[class_idx] / len(augmented_labels) * 100:.1f}%)")

        return augmented_sequences, augmented_labels

