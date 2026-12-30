"""Network architectures for W2, plus parameter and MAC counting."""
import torch
import torch.nn as nn

NUM_CLASSES = 7


class ExpressionCNN(nn.Module):
    """Convolutional blocks followed by two fully connected layers.

    The defaults are the baseline: three blocks of Conv(3x3) -> ReLU -> MaxPool with
    32, 64 and 128 kernels, then 256 hidden units. Each keyword switches on exactly one
    ablation strategy, so the experiments share a single implementation.
    """

    def __init__(self, channels=(32, 64, 128), convs_per_block=1, hidden=256,
                 batch_norm=False, dropout=0.0, global_pool=False):
        super().__init__()
        layers, c_in, size = [], 1, 48
        for c_out in channels:
            for _ in range(convs_per_block):
                layers.append(nn.Conv2d(c_in, c_out, 3, padding=1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(c_out))
                layers.append(nn.ReLU())
                c_in = c_out
            layers.append(nn.MaxPool2d(2))
            size //= 2
        self.features = nn.Sequential(*layers)

        # Global average pooling keeps one number per feature map, which removes most parameters.
        head = [nn.AdaptiveAvgPool2d(1), nn.Flatten()] if global_pool else [nn.Flatten()]
        n_features = c_in if global_pool else c_in * size * size
        if dropout:
            head.append(nn.Dropout(dropout))
        head += [nn.Linear(n_features, hidden), nn.ReLU()]
        if dropout:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(hidden, NUM_CLASSES))
        self.classifier = nn.Sequential(*head)

        # He initialisation suits ReLU networks (He et al., 2015). Every CNN here uses it,
        # so it is a constant of the study and not an extra change in any one experiment.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(cfg):
    """Create the network described by a configuration dictionary."""
    return ExpressionCNN(tuple(cfg["channels"]), cfg["convs_per_block"], cfg["hidden"],
                         cfg["batch_norm"], cfg["dropout"], cfg["global_pool"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def layer_table(model):
    """Output shape, parameters and multiply-accumulates (MACs) of each layer, for one face."""
    rows, hooks = [], []

    def hook(layer, _inputs, out):
        weight = getattr(layer, "weight", None)
        macs = 0
        if isinstance(layer, nn.Conv2d):
            macs = weight[0].numel() * out.shape[2] * out.shape[3] * out.shape[1]
        elif isinstance(layer, nn.Linear):
            macs = weight.numel()
        rows.append({"layer": type(layer).__name__, "output": tuple(out.shape[1:]),
                     "params": sum(p.numel() for p in layer.parameters(recurse=False)),
                     "macs": macs})

    for m in model.modules():
        if not list(m.children()):
            hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    model(torch.zeros(1, 1, 48, 48, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return rows


def count_macs(model):
    return sum(r["macs"] for r in layer_table(model))
