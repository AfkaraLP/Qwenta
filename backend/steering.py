"""Santa steering at the output of the 16th decoder block."""

import json
from pathlib import Path

import torch

VECTOR = Path(__file__).with_name("steering.json")


class SantaSteering:
    """Enable for one generation at a time in the serial inference worker."""

    def __init__(self, model, device="cuda"):
        config = json.loads(VECTOR.read_text())
        delta = torch.tensor(config["delta"], dtype=torch.float32, device=device)
        self.shift = (delta * config["prefill"]).bfloat16()
        self.enabled = False
        self.handle = model.model.layers[config["layer"]].register_forward_hook(
            self.apply
        )

    def apply(self, module, args, output):
        # Cached decoding passes one token at a time. Only edit the prompt.
        width = self.shift.size(0)
        if self.enabled and output.size(1) >= width:
            output[:, -width:] += self.shift
        return output
