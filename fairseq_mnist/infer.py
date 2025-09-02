import torch
import argparse as _ap
torch.serialization.add_safe_globals([_ap.Namespace])
from inference.mnist_inferencer import Inferencer


def main_inferencer(idx: int | None = None):
    ckpt = "outputs/mnist1/checkpoint_best.pt"
    infer = Inferencer(ckpt, user_dir="fairseq_mnist", data_dir="data", device="cuda")

    if idx is None:
        gt, pred, conf = infer.classify()
        print(f"[idx={idx}] Ground truth: {gt}, Pred: {pred}, Conf: {conf:.4f}")
    else:
        gt, pred, conf = infer.classify(idx)