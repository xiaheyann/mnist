import torch
import torch.nn.functional as F
from dataclasses import dataclass
from fairseq.dataclass import FairseqDataclass
from fairseq.criterions import FairseqCriterion, register_criterion
from fairseq import metrics

@dataclass
class MNISTCrossEntropyConfig(FairseqDataclass):
    pass


@register_criterion("mnist_cross_entropy", dataclass=MNISTCrossEntropyConfig)
class MNISTCrossEntropyCriterion(FairseqCriterion):
    def __init__(self, task):
        super().__init__(task)

    def forward(self, model, sample, reduce: bool = True):
        logits = model(**sample["net_input"])          # [B, 10]
        target = sample["target"]                      # [B]
        loss = F.cross_entropy(logits, target, reduction="sum" if reduce else "none")

        sample_size = sample.get("ntokens", target.size(0))
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            ncorrect = (preds == target).sum().item()
            nsentences = sample.get("nsentences", target.size(0))

        logging_output = {
            "loss": loss.detach().item(),     # 总和，汇总时再做平均
            "ncorrect": ncorrect,
            "nsentences": nsentences,
            "sample_size": sample_size,
        }
        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        loss_sum = sum(lo.get("loss", 0.0) for lo in logging_outputs)
        sample_size = sum(lo.get("sample_size", 0) for lo in logging_outputs)
        ncorrect = sum(lo.get("ncorrect", 0) for lo in logging_outputs)
        nsentences = sum(lo.get("nsentences", 0) for lo in logging_outputs)

        if sample_size > 0:
            metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=6)
        if nsentences > 0:
            metrics.log_scalar("accuracy", ncorrect / nsentences, nsentences, round=6)

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        return True
