import unittest
from types import SimpleNamespace

import torch
from steering import SantaSteering


class SteeringTest(unittest.TestCase):
    def test_only_final_prompt_positions_change(self):
        layers = [torch.nn.Identity() for _ in range(16)]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        hook = SantaSteering(model, device="cpu")
        prompt = torch.zeros(1, 24, 8192, dtype=torch.bfloat16)
        self.assertFalse(layers[15](prompt.clone()).any())
        hook.enabled = True
        self.assertFalse(layers[14](prompt.clone()).any())
        out = layers[15](prompt.clone())
        self.assertFalse(out[:, :8].any())
        self.assertTrue(out[:, 8:].any())
        self.assertTrue(torch.equal(out[0, 8:], hook.shift))
        self.assertFalse(layers[15](prompt[:, :1]).any())


if __name__ == "__main__":
    unittest.main()
