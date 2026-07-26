"""Dataset generation and feature engineering for IRS-DNN.

The feature vector implements Eq. (8)'s product-aware design:

    [Re(vec(H_BI * h_IU^T), h_BU), Im(vec(H_BI * h_IU^T), h_BU)]

where H_BI has shape (M, N), h_IU has shape (N, 1), and h_BU has shape
(M, 1).  The resulting real feature dimension is 2 * (M*N + M).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset

from channel import ChannelModel
from config import (
    BATCH_SIZE,
    EPSILON,
    INPUT_DIM,
    NUM_TEST_SAMPLES,
    NUM_TRAIN_SAMPLES,
    NUM_VALID_SAMPLES,
    NUM_WORKERS,
    PIN_MEMORY,
    RANDOM_SEED,
)


class IRSDataset(Dataset):
    def __init__(
        self,
        num_samples: int,
        normalize: bool = False,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
        dataset_name: str = "Dataset",
        fixed_user_distance: Optional[float] = None,
        channel_model: Optional[ChannelModel] = None,
    ) -> None:
        self.num_samples = int(num_samples)
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.dataset_name = dataset_name
        self.channel_model = channel_model or ChannelModel()

        print(f"Generating {dataset_name} dataset ({self.num_samples} samples)...")

        features = []
        H_BI = []
        h_IU = []
        h_BU = []
        distances = []

        for _ in range(self.num_samples):
            sample = self.channel_model.generate_sample(fixed_user_distance)
            H = sample["H_BI"]
            h_i = sample["h_IU"]
            h_b = sample["h_BU"]

            features.append(self.build_feature_vector(H, h_i, h_b))
            H_BI.append(H)
            h_IU.append(h_i)
            h_BU.append(h_b)
            distances.append(sample["distance"])

        self.features = torch.stack(features)
        self.H_BI = torch.stack(H_BI)
        self.h_IU = torch.stack(h_IU)
        self.h_BU = torch.stack(h_BU)
        self.distance = torch.stack(distances)

        if self.features.shape[1] != INPUT_DIM:
            raise ValueError(
                f"Feature dimension mismatch: got {self.features.shape[1]}, "
                f"expected {INPUT_DIM}."
            )

        if normalize:
            self.standardize(mean=mean, std=std)

        print(f"{dataset_name} feature shape: {tuple(self.features.shape)}")

    @staticmethod
    def build_feature_vector(
        H_BI: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
    ) -> torch.Tensor:
        cascaded_channel = (H_BI * h_IU.squeeze(-1).unsqueeze(0)).reshape(-1)
        direct_channel = h_BU.reshape(-1)
        complex_feature = torch.cat((cascaded_channel, direct_channel), dim=0)
        return torch.cat(
            (torch.real(complex_feature), torch.imag(complex_feature)), dim=0
        ).float()

    def feature_statistics(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.features.mean(dim=0, keepdim=True)
        std = self.features.std(dim=0, keepdim=True)
        std = torch.where(std < EPSILON, torch.ones_like(std), std)
        return mean, std

    def standardize(
        self,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mean is None or std is None:
            mean, std = self.feature_statistics()
        std = torch.where(std < EPSILON, torch.ones_like(std), std)
        self.mean = mean
        self.std = std
        self.features = (self.features - mean) / std
        self.normalize = True
        return mean, std

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        return {
            "feature": self.features[idx],
            "H_BI": self.H_BI[idx],
            "h_IU": self.h_IU[idx],
            "h_BU": self.h_BU[idx],
            "distance": self.distance[idx],
        }


def _loader(dataset: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
    kwargs = {
        "batch_size": BATCH_SIZE,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
    }
    if NUM_WORKERS > 0:
        kwargs["persistent_workers"] = True
    if shuffle:
        kwargs["generator"] = torch.Generator().manual_seed(RANDOM_SEED)
    return DataLoader(dataset, **kwargs)


def create_dataloaders(
    num_train_samples: int = NUM_TRAIN_SAMPLES,
    num_valid_samples: int = NUM_VALID_SAMPLES,
    num_test_samples: int = NUM_TEST_SAMPLES,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor, torch.Tensor]:
    train_dataset = IRSDataset(
        num_samples=num_train_samples,
        normalize=False,
        dataset_name="Train",
    )
    feature_mean, feature_std = train_dataset.standardize()

    valid_dataset = IRSDataset(
        num_samples=num_valid_samples,
        normalize=True,
        mean=feature_mean,
        std=feature_std,
        dataset_name="Validation",
    )
    test_dataset = IRSDataset(
        num_samples=num_test_samples,
        normalize=True,
        mean=feature_mean,
        std=feature_std,
        dataset_name="Test",
    )

    return (
        _loader(train_dataset, shuffle=True, drop_last=True),
        _loader(valid_dataset, shuffle=False, drop_last=False),
        _loader(test_dataset, shuffle=False, drop_last=False),
        feature_mean,
        feature_std,
    )


def create_test_loader(
    num_samples: int,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    user_distance: Optional[float] = None,
) -> DataLoader:
    dataset = IRSDataset(
        num_samples=num_samples,
        normalize=True,
        mean=feature_mean,
        std=feature_std,
        dataset_name=f"Test(d1={user_distance})" if user_distance else "Test",
        fixed_user_distance=user_distance,
    )
    return _loader(dataset, shuffle=False, drop_last=False)


if __name__ == "__main__":
    loaders = create_dataloaders()
    batch = next(iter(loaders[0]))
    for key, value in batch.items():
        print(key, tuple(value.shape))
