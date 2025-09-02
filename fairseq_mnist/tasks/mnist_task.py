import os
import json
import argparse
from typing import Dict

import numpy as np
import torch
from torch.utils.data import random_split
from torchvision import datasets, transforms

from dataclasses import dataclass
from fairseq.dataclass import FairseqDataclass

from omegaconf import OmegaConf, DictConfig

from fairseq.tasks import FairseqTask, register_task
from fairseq.data import FairseqDataset


@dataclass
class MNISTTaskConfig(FairseqDataclass):
    data: str = "data"
    val_fraction: float = 0.1667
    split_seed: int = 1
    download: bool = False


class MNISTDataset(FairseqDataset):
    def __init__(self, ds, split: str = "train", shuffle: bool = True):
        self.ds = ds
        self.split = split
        self._shuffle = shuffle

    def __getitem__(self, idx: int):
        img, label = self.ds[idx]
        return {"id": idx, "source": img, "target": label}

    def __len__(self) -> int:
        return len(self.ds)

    def collater(self, samples):
        if len(samples) == 0:
            return {}
        ids = torch.tensor([s["id"] for s in samples], dtype=torch.long)
        x = torch.stack([s["source"] for s in samples], dim=0)  # [B,1,28,28]
        y = torch.tensor([s["target"] for s in samples], dtype=torch.long)
        return {
            "id": ids,
            "net_input": {"src_tokens": x},
            "target": y,
            "nsentences": x.size(0),
            "ntokens": x.size(0),
        }

    def num_tokens(self, index: int) -> int:
        return 1

    def size(self, index: int):
        return 1

    def ordered_indices(self):
        inds = np.arange(len(self), dtype=np.int64)
        if self._shuffle and self.split == "train":
            np.random.shuffle(inds)
        return inds

    def supports_prefetch(self) -> bool:
        return False

    def prefetch(self, indices):
        return


@register_task("mnist_task", dataclass=MNISTTaskConfig)
class MNISTTask(FairseqTask):
    @staticmethod
    def add_args(parser):
        # 兼容 argparse（可选）
        parser.add_argument("--data", type=str, default="data", help="MNIST data dir")
        parser.add_argument("--val-fraction", type=float, default=0.1667, help="val split fraction")
        parser.add_argument("--split-seed", type=int, default=1, help="seed for train/val split")
        parser.add_argument("--download", action="store_true", help="download MNIST if needed")

    def __init__(self, args: MNISTTaskConfig | argparse.Namespace | DictConfig):
        # 兼容多种传参来源
        if isinstance(args, DictConfig):
            args = argparse.Namespace(**OmegaConf.to_container(args, resolve=True))
        super().__init__(args)
        self.args = args
        self.datasets: Dict[str, FairseqDataset] = {}

        os.makedirs(self.args.data, exist_ok=True)
        self._train_val_index_file = os.path.join(self.args.data, "mnist_train_val_indices.json")

        # 直接用 dataclass/argparse 里的 split_seed（已是 int）
        self.split_seed = int(getattr(self.args, "split_seed", 1))

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )

    @classmethod
    def setup_task(cls, args, **kwargs):
        return cls(args)

    def load_dataset(self, split, **kwargs):
        if split in ("train", "valid"):
            full = datasets.MNIST(
                root=self.args.data, train=True, download=self.args.download, transform=self.transform
            )
            n_total = len(full)
            n_val = int(round(n_total * self.args.val_fraction))
            n_train = n_total - n_val

            if os.path.exists(self._train_val_index_file):
                with open(self._train_val_index_file, "r") as f:
                    idx = json.load(f)
                train_indices = idx["train"]
                val_indices = idx["valid"]
                train_ds = torch.utils.data.Subset(full, train_indices)
                val_ds = torch.utils.data.Subset(full, val_indices)
            else:
                gen = torch.Generator().manual_seed(self.split_seed)
                train_ds, val_ds = random_split(full, [n_train, n_val], generator=gen)
                with open(self._train_val_index_file, "w") as f:
                    json.dump(
                        {"train": list(train_ds.indices), "valid": list(val_ds.indices)},
                        f,
                    )

            self.datasets["train"] = MNISTDataset(train_ds, split="train", shuffle=True)
            self.datasets["valid"] = MNISTDataset(val_ds, split="valid", shuffle=False)

        elif split == "test":
            test = datasets.MNIST(
                root=self.args.data, train=False, download=self.args.download, transform=self.transform
            )
            self.datasets["test"] = MNISTDataset(test, split="test", shuffle=False)
        else:
            raise ValueError(f"Unknown split: {split}")

    def dataset(self, split):
        return self.datasets[split]

    @property
    def target_dictionary(self):
        return None

    @property
    def source_dictionary(self):
        return None
