from __future__ import annotations
import os
import sys
import random
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from fairseq import checkpoint_utils, utils as fs_utils


class Inferencer:
    def __init__(self, ckpt: str, user_dir: str = "fairseq_mnist",
                 data_dir: str = "data", device: str = "cpu"):
        self.device = torch.device(device)
        self.data_dir = data_dir

        # 确保 fairseq 能识别注册
        if os.path.abspath(user_dir) not in sys.path:
            sys.path.insert(0, os.path.abspath(user_dir))
        class _Args: pass
        _a = _Args()
        _a.user_dir = user_dir
        fs_utils.import_user_module(_a)

        models, saved_cfg, task = checkpoint_utils.load_model_ensemble_and_task([ckpt])
        assert len(models) > 0, f"没在 {ckpt} 里加载到模型"
        self.model = models[0].to(self.device).eval()
        self.task = task

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        self.test_ds = datasets.MNIST(root=data_dir, train=False,
                                      download=True, transform=self.transform)

    def classify(self, idx: int | None = None) -> tuple[int, int, float]:
        if idx is None or idx < 0:
            idx = random.randrange(len(self.test_ds))
        img, label = self.test_ds[idx]
        x = img.unsqueeze(0).to(self.device)   # [1,1,28,28]

        with torch.no_grad():
            logits = self.model.encoder(x)
            prob = F.softmax(logits, dim=-1)
            conf, pred = prob.max(dim=-1)

        return label, pred.item(), conf.item()

    def infer_image(self, img_tensor: torch.Tensor) -> tuple[int, float]:
        x = img_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model.encoder(x)
            prob = F.softmax(logits, dim=-1)
            conf, pred = prob.max(dim=-1)
        return pred.item(), conf.item()
