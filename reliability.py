"""Reliability-conditioned synthesis network for Task 2.

A backbone from models.py wrapped with two kinds of conditioning, both
entering as constant feature maps concatenated to the 2 source channels:

- **Target code (all modes, 3 maps):** a one-hot of the target contrast.
  Task 1 baselines infer the target from which two contrasts are present;
  once a source can be dropped or heavily corrupted that is ambiguous
  ([T1, 0] could ask for T2 or for PD), so every Task 2 model is told the
  target explicitly. This is identical across blind / oracle / inferred,
  so it cannot explain differences between them.
- **Reliability (2 maps, per source):** 1 = clean, 0 = missing,
  1 - 0.9 * severity when corrupted (corruptions.reliability_from_severity).
    - ``blind``    no reliability maps (ablation: corruption augmentation
                   alone).
    - ``oracle``   the true reliabilities (ceiling).
    - ``inferred`` reliabilities predicted from the input by a small head,
                   supervised directly with the true values; the headline
                   configuration. With ``detach_reliability`` the synthesis
                   loss does not back-propagate into the head.
                   Loss (config ``loss.reliability_loss``): ``l1`` on the
                   sigmoid output was used in the first seed-0 run and
                   COLLAPSED — more than half of all targets are exactly
                   1, so the L1-optimal constant is 1 and the saturated
                   sigmoid then has no gradient; the head output 1 for
                   every corrupted source. ``bce`` (on logits, soft
                   targets) is the fix and the default for new configs.

DESIGN.md's "residual prediction" is not applicable: input and target are
different contrasts, so no identity path exists (as for the baselines).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import build_model

MODES = ("blind", "oracle", "inferred", "anchor")


class ReliabilityHead(nn.Module):
    """(B, 5, H, W) sources + target code -> (B, 2) reliability LOGITS."""

    def __init__(self, in_ch=5, width=32):
        super().__init__()
        chans = [in_ch, width, width * 2, width * 4, width * 4]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1),
                       nn.GroupNorm(8, b), nn.SiLU()]
        self.features = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(chans[-1] * 2, 64), nn.SiLU(),
                                nn.Linear(64, 2))

    def forward(self, x):
        f = self.features(x)
        f = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.fc(f.float())  # logits


class ReliabilityConditionedNet(nn.Module):
    def __init__(self, backbone="nafnet32", mode="inferred",
                 detach_reliability=False, n_src=2):
        super().__init__()
        assert mode in MODES, mode
        assert n_src == 2 or mode in ("blind", "anchor"), (mode, n_src)
        self.mode = mode
        self.detach_reliability = detach_reliability
        # n_src > 2: through-plane context (context.py), 2 x (2W+1) slices,
        # source 0's window first, then source 1's
        self.n_src = n_src
        in_ch = n_src + 3 + (0 if mode == "blind" else 2)
        self.backbone = build_model(backbone, in_ch=in_ch, out_ch=1)
        self.head = ReliabilityHead() if mode == "inferred" else None
        self.r_logit = None

    def forward(self, x, target, r_true=None):
        """x (B, n_src, H, W); target (B,) long; r_true (B, 2), used by
        ``oracle`` (reliabilities) and ``anchor`` (geometry code). Returns
        (prediction, r_hat or None)."""
        b, _, h, w = x.shape
        code = F.one_hot(target.long(), 3).to(x.dtype)
        inp = torch.cat([x, code[:, :, None, None].expand(b, 3, h, w)], dim=1)
        r_hat = None
        if self.mode in ("oracle", "anchor"):
            # "anchor": the two extra channels carry a one-hot GEOMETRY code
            # (which source defines the target grid), not a reliability
            r = r_true
        elif self.mode == "inferred":
            # logits are kept for the loss: a BCE on logits cannot stall
            # the way L1 on a saturated sigmoid did in the first seed-0 run
            self.r_logit = self.head(inp)
            r_hat = torch.sigmoid(self.r_logit)
            r = r_hat.detach() if self.detach_reliability else r_hat
        if self.mode != "blind":
            inp = torch.cat(
                [inp, r.to(x.dtype)[:, :, None, None].expand(b, 2, h, w)],
                dim=1)
        return self.backbone(inp), r_hat


class Task1Adapter(nn.Module):
    """Lets a Task 1 baseline (plain ``model(x)``) run through the Task 2
    evaluation: no target code, no reliability."""
    mode = "task1"

    def __init__(self, backbone):
        super().__init__()
        self.backbone = build_model(backbone)

    def forward(self, x, target, r_true=None):
        return self.backbone(x), None


def build_task2_model(cfg):
    if "task2" not in cfg:
        return Task1Adapter(cfg["model"])
    t2 = cfg["task2"]
    return ReliabilityConditionedNet(
        backbone=cfg["model"], mode=t2["mode"],
        detach_reliability=t2.get("detach_reliability", False),
        n_src=2 * (2 * int(t2.get("context", 0)) + 1))


def load_checkpoint_model(ckpt):
    """Rebuild the model a checkpoint was saved from (Task 1 or Task 2)."""
    model = build_task2_model(ckpt["config"])
    if isinstance(model, Task1Adapter):
        model.backbone.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt["model"])
    return model
