"""CPU checks for the Hybrid readouts. The CUDA Mamba kernel is not needed."""
import unittest

import torch

from hybrid.train_hybrid import CenterPooling, HybridClassifier, encode


class HybridPoolingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def model(self, **kwargs):
        # Keep the real attention, embeddings and classification head.
        return HybridClassifier(d_model=8, n_mamba=0, attn_pos=0, attn_heads=2,
                                attn_dropout=0, **kwargs)

    def test_default_matches_legacy(self):
        model = self.model().eval()
        ids = torch.randint(0, 5, (2, 12))
        h = model.layers[0](model.embed(ids))
        expected = model.head(model.final_norm(h).mean(1))
        torch.testing.assert_close(model(ids), expected, rtol=0, atol=0)
        self.assertFalse(any(k.startswith(("pool.", "complement")) for k in model.state_dict()))

    def test_gate_starts_at_fixed_blend_and_learns(self):
        gate = CenterPooling(256, "gated")
        h = torch.randn(2, 512, 256)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 768)
        torch.testing.assert_close(gate(h, 255), CenterPooling(256, "fixed")(h, 255))
        gate(h, 255).square().mean().backward()
        for param in gate.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()), 0)

    def test_gate_extremes(self):
        h = torch.randn(2, 512, 8)
        gate = CenterPooling(8, "gated")
        with torch.no_grad():
            gate.bias.fill_(100)
            torch.testing.assert_close(gate(h, 255), h[:, 255])
            gate.bias.fill_(-100)
            torch.testing.assert_close(gate(h, 255), h.mean(1))

    def test_two_orientations_preserve_the_labelled_site(self):
        model = self.model(pooling="gated", rc_average=True).eval()
        with torch.no_grad():
            model.pool.center_weight.normal_()
        ids = encode("A" * 255 + "C" + "G" * 255 + "N").unsqueeze(0)
        reverse = encode("N" + "C" * 255 + "G" + "T" * 255).unsqueeze(0)
        torch.testing.assert_close(model.complement[ids.flip(1)], reverse)
        expected = (model._one_orientation(ids, 255) +
                    model._one_orientation(reverse, 256)) / 2
        torch.testing.assert_close(model(ids), expected)
        torch.testing.assert_close(model(ids), model(reverse, anchor=256))

    def test_no_attention_control(self):
        model = self.model(no_attention=True, pooling="center")
        self.assertEqual(len(model.layers), 0)
        ids = torch.randint(0, 5, (4, 10))
        expected = model.head(model.final_norm(model.embed(ids))[:, 4])
        torch.testing.assert_close(model(ids), expected)
        with self.assertRaises(ValueError):
            model(ids, anchor=10)


if __name__ == "__main__":
    unittest.main()
