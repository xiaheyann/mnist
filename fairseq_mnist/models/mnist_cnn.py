
# fairseq_mnist/models/mnist_cnn.py
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from fairseq.models import (
    FairseqEncoderModel,
    register_model,
    register_model_architecture,
)
from fairseq.models.fairseq_encoder import FairseqEncoder


class MNISTEncoder(FairseqEncoder):
    """A FairseqEncoder that directly produces class logits via a small CNN."""
    def __init__(self, args, num_classes: int = 10):
        # 图像任务不需要 dictionary，这里传 None
        super().__init__(dictionary=None)
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)

        # Kaiming init
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, src_tokens, **kwargs):
        """
        src_tokens: [B, 1, 28, 28] (float, normalized)
        Return: logits [B, num_classes]
        """
        x = F.relu(self.conv1(src_tokens))
        x = F.relu(self.conv2(x))
        x = self.pool1(x)
        x = F.relu(self.conv3(x))
        x = self.pool2(x)
        x = x.flatten(1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x  # logits

    def reorder_encoder_out(self, encoder_out, new_order):
        # 直接返回 logits，不涉及 beam search 的重排
        return encoder_out

    @property
    def output_dim(self):
        return self.num_classes


@register_model("mnist_cnn")
class MNISTCNN(FairseqEncoderModel):
    """Fairseq wrapper that holds the encoder."""
    def __init__(self, encoder: FairseqEncoder):
        super().__init__(encoder)
        self.encoder = encoder

    @staticmethod
    def add_args(parser):
        pass

    @classmethod
    def build_model(cls, args, task):
        encoder = MNISTEncoder(args, num_classes=10)
        return cls(encoder)

    def forward(self, src_tokens, **kwargs):
        # 直接返回 logits，criterion 会用 cross_entropy 计算损失
        return self.encoder(src_tokens, **kwargs)


@register_model_architecture("mnist_cnn", "mnist_cnn_base")
def mnist_cnn_base(args):
    return

@register_model_architecture("mnist_cnn", "mnist_cnn")
def mnist_cnn_arch(args):
    return
