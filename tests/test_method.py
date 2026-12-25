from unittest import TestCase
from pathlib import Path
import tempfile
import torch

from examples.synthetic import fixture
from examples.evaluate import score
from rgcone import regional_update, project_non_conflicting
from rgcone.acoustics import direct_reference
from rgcone.fields import FieldModel, Condition
from rgcone.response import decomposition, switch
from rgcone.training import load_city, adapt
from rgcone.vp import VP


class TestMethods(TestCase):
    def test_figure5(self):
        p = torch.tensor([1.0, -3 / 14], dtype=torch.float64)
        g = p.new_tensor([[1, 0], [0, 1], [0, 1]])
        data = p.new_tensor([5, 0])
        for plus, expected in [(False, [1, 0]), (True, [0.96, 0.28])]:
            d = regional_update(p, g, data, gain=plus)
            torch.testing.assert_close(d, p.new_tensor(expected))

    def test_finite_projection(self):
        p = torch.tensor([0.0, -1.0])
        refs = [torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])]
        d, _ = project_non_conflicting(p, refs)
        torch.testing.assert_close(d, torch.tensor([-0.125, -0.125]))

    def test_gain_constraints(self):
        rng = torch.Generator().manual_seed(3407)
        for size in (2, 17):
            for i in range(20):
                p, data, *refs = torch.randn(5, size, generator=rng, dtype=torch.float64)
                if i % 2:
                    refs[2] = refs[1]
                if i % 3 == 0:
                    refs[0].zero_()
                if i == 0:
                    data.zero_()
                dc = regional_update(p, refs, data)
                d = regional_update(p, refs, data, gain=True)
                g = torch.stack(refs)
                self.assertLessEqual(dc.norm(), 0.25 * data.norm() + 1e-8)
                self.assertLessEqual(d.norm(), dc.norm() + 1e-8)
                self.assertTrue((g @ d >= (g @ dc).clamp_max(0) - 1e-5).all())
                self.assertGreaterEqual((g @ d).mean(), (g @ dc).mean() - 1e-6)
                if p @ dc >= 0:
                    self.assertGreaterEqual(p @ d, 0.9 * (p @ dc) - 1e-5)

    def test_crossing(self):
        e = torch.tensor([-1.0, 0.0, 1.0])
        d = torch.tensor([2.0, -0.6, -3.0])
        for beta in [0, 0.25, 0.5, 1.0]:
            slope, cross = decomposition(e, d, beta)
            torch.testing.assert_close(
                beta * slope + cross, ((e + beta * d).abs() - e.abs()).mean()
            )

    def test_propagation(self):
        # Only receiver 0 gets a direct injection. Receiver 1 depends on its state.
        def a(x, t, c):
            return torch.stack([0 * x[:, 0], x[:, 0]], dim=1)

        def b(x, t, c):
            return a(x, t, c) + 1

        x = torch.zeros(1, 2, dtype=torch.float64)
        result = switch(
            a, b, Condition(None, None, x == 0), x, torch.tensor([[True, False]]), range(20)
        )
        self.assertEqual(float(result["direct"][0, 1]), 0.0)
        self.assertAlmostEqual(float(result["observed"][0, 1]), 0.475)
        torch.testing.assert_close(result["observed"], result["propagated"])

    def test_direct_paths(self):
        radii = torch.tensor([[10.0, 15.0], [12.0, 13.0]])
        weights = torch.ones_like(radii) / 2
        self.assertAlmostEqual(
            float(direct_reference(radii, 1.0, 0.0, weights)),
            float((0.005 / radii.square()).mean()),
        )
        a = direct_reference(radii, 1.0, 0.005, weights)
        torch.testing.assert_close(
            a, direct_reference(radii, 1.0, 0.005, weights, spreading_area=radii.square())
        )

    def test_fields(self):
        torch.manual_seed(3407)
        model = FieldModel()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1539025)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "fixture.pt"
            torch.save(fixture(), f)
            city = load_city(f, "cpu", "geometric")
        self.assertEqual(score(city.target, city)["city_mae"], 0.0)
        noise = torch.randn_like(city.target)
        for vp, t, method in [(None, 0.3, "rgcone_plus"), (VP("cpu"), 600, "rgcone")]:
            model.zero_grad()
            adapt(model, city, noise, torch.tensor([t]), method, steps=2, vp=vp)
            norm = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
            self.assertTrue(torch.isfinite(norm) and norm > 0)
            if vp:
                self.assertLessEqual(norm, 1.00001)
