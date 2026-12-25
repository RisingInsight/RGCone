"""VP diffusion in source-normalized amplitude coordinates. Index 0 is clean."""

import torch


class VP:
    def __init__(self, device, prediction="vp_v"):
        if prediction not in ("vp_epsilon", "vp_v"):
            raise ValueError(f"Unknown VP prediction: {prediction}")
        self.prediction = prediction
        beta = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        power = torch.cat([torch.ones(1), (1 - beta).cumprod(0)])
        self.signal = power.sqrt().to(device, torch.float32)
        self.sigma = (1 - power).sqrt().to(device, torch.float32)

    def components(self, state, estimate, index):
        """Recover x0 and epsilon from either model output, for training and DDIM."""
        signal = self.signal[index].reshape(-1, 1, 1, 1, 1)
        sigma = self.sigma[index].reshape_as(signal)
        if self.prediction == "vp_v":
            return signal * state - sigma * estimate, sigma * state + signal * estimate
        return (state - sigma * estimate) / signal, estimate

    def denoise(self, model, target, condition, noise, index):
        signal = self.signal[index].view(-1, 1, 1, 1, 1)
        sigma = self.sigma[index].view_as(signal)
        noisy = torch.where(condition.mask, signal * target + sigma * noise, 0.0)
        estimate = model(noisy, index.float() / 1000, condition)
        clean, _ = self.components(noisy, estimate, index)
        objective = signal * noise - sigma * target if self.prediction == "vp_v" else noise
        return estimate, objective, torch.where(condition.mask, clean, 0.0)

    @torch.no_grad()
    def sample(self, model, noise, condition):
        """Deterministic DDIM, 20 evaluations from step 1000 to the clean field."""
        state = torch.where(condition.mask, noise, 0.0)
        for k in range(1000, 0, -50):
            time = noise.new_full((len(noise),), k / 1000)
            clean, epsilon = self.components(state, model(state, time, condition), k)
            state = self.signal[k - 50] * clean + self.sigma[k - 50] * epsilon
            state = torch.where(condition.mask, state, 0.0)
        return state
