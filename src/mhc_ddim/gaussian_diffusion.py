"""
Gaussian Diffusion utilities.

Combines:
- A minimal, readable NoiseScheduler interface (linear & cosine schedules).
- The full OpenAI guided-diffusion implementation: DDPM, DDIM, learned variance,
  KL/VB losses, BPD evaluation, and progressive sampling.

Ported and adapted from:
    https://github.com/openai/guided-diffusion
    https://github.com/hojonathanho/diffusion

Supported options
-----------------
ModelMeanType:
    - PREVIOUS_X : model predicts x_{t-1}
    - START_X    : model predicts x_0
    - EPSILON    : model predicts eps (noise)

ModelVarType:
    - FIXED_SMALL   : posterior_variance_t
    - FIXED_LARGE   : posterior_variance_1 (for t=0), betas_t (for t>0)
    - LEARNED       : model outputs log-variance directly
    - LEARNED_RANGE : model outputs values in [-1,1], interpolated between
                      FIXED_SMALL and FIXED_LARGE log-variances

LossType:
    - MSE           : raw MSE on the model target
    - RESCALED_MSE  : MSE, and (if variance is learned) VB term scaled by T/1000
    - KL            : full variational lower bound
    - RESCALED_KL   : full VLB scaled by T
"""

from abc import ABC, abstractmethod
import enum
import numpy as np

import torch

from .nn import mean_flat
from .losses import normal_kl, discretized_gaussian_log_likelihood


# =============================================================================
# Noise schedulers
# =============================================================================

class NoiseScheduler(ABC):
    """
    Abstract base class for beta schedules.

    Subclasses must implement `_make_beta_schedule`, which returns a 1-D numpy
    array of `total_timesteps` betas in (0, 1].
    """

    def __init__(self, total_timesteps: int = 1000):
        self.total_timesteps = total_timesteps

        # [T]
        self.betas = self._make_beta_schedule()

        assert self.betas.shape == (total_timesteps,)
        assert np.all(self.betas > 0)
        assert np.all(self.betas <= 1)

    @abstractmethod
    def _make_beta_schedule(self) -> np.ndarray:
        pass


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Return a pre-defined beta schedule by name.

    :param schedule_name: one of {"linear", "cosine", "cosine_0.008"}.
    :param num_diffusion_timesteps: number of diffusion steps T.
    :return: 1-D numpy array of betas of length `num_diffusion_timesteps`.
    """
    if schedule_name == "linear":
        return LinearNoiseScheduler(num_diffusion_timesteps).betas
    if schedule_name in ("cosine", "cosine_0.008"):
        return CosineNoiseScheduler(num_diffusion_timesteps).betas
    raise ValueError(f"unknown beta schedule: {schedule_name}")


class LinearNoiseScheduler(NoiseScheduler):
    """
    Linear beta schedule from Ho et al. (2020).

    `beta_t` increases linearly from `min_beta` to `max_beta`, scaled by
    `1000 / T` so the schedule stays comparable across different T.
    """

    def __init__(
        self,
        total_timesteps: int = 1000,
        min_beta: float = 1e-4,
        max_beta: float = 2e-2,
    ):
        self.min_beta = min_beta
        self.max_beta = max_beta

        super().__init__(total_timesteps)

    def _make_beta_schedule(self) -> np.ndarray:
        scale = 1000.0 / self.total_timesteps

        beta_start = scale * self.min_beta
        beta_end = scale * self.max_beta

        # Guard against pathological configurations.
        beta_start = min(beta_start, 0.999)
        beta_end = min(beta_end, 0.999)

        return np.linspace(
            beta_start,
            beta_end,
            self.total_timesteps,
            dtype=np.float64,
        )


class CosineNoiseScheduler(NoiseScheduler):
    """
    Cosine beta schedule from Nichol & Dhariwal (2021).

    Uses

        alpha_bar(t) = cos((t + s) / (1 + s) * pi / 2)^2

    normalized so that `alpha_bar(0) = 1`.
    """

    def __init__(
        self,
        total_timesteps: int = 1000,
        s: float = 0.008,
    ):
        self.s = s

        super().__init__(total_timesteps)

    def _make_beta_schedule(self) -> np.ndarray:
        timesteps = np.arange(self.total_timesteps + 1, dtype=np.float64)

        t = timesteps / self.total_timesteps

        alpha_bar = (np.cos((t + self.s) / (1.0 + self.s) * np.pi / 2.0) ** 2)

        # Normalize so alpha_bar(0) = 1.
        alpha_bar = alpha_bar / alpha_bar[0]

        betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])

        # Prevent beta from reaching exactly 1.
        return np.clip(betas, 1e-8, 0.999)


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given `alpha_bar` function.

    :param num_diffusion_timesteps: number of betas to produce.
    :param alpha_bar: a function of t in [0, 1] producing the cumulative
                      product of (1 - beta) up to that point.
    :param max_beta: upper clip on betas; keep below 1 to avoid singularities.
    :return: 1-D numpy array of betas.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


# =============================================================================
# Enums
# =============================================================================

class ModelMeanType(enum.Enum):
    """
    What the model predicts.
    """

    PREVIOUS_X = enum.auto()  # model predicts x_{t-1}
    START_X = enum.auto()     # model predicts x_0
    EPSILON = enum.auto()     # model predicts epsilon (the noise)


class ModelVarType(enum.Enum):
    """
    How the reverse-process variance is determined.

    LEARNED_RANGE lets the model predict values that are interpolated between
    FIXED_SMALL and FIXED_LARGE, which is easier to learn than raw variance.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    """
    Training loss variants.

    MSE           : raw MSE on the target prediction.
    RESCALED_MSE  : raw MSE, plus a scaled VB term when the variance is learned.
    KL            : the full variational lower bound (VLB), in bits-per-dim.
    RESCALED_KL   : VLB multiplied by T so it estimates the full VLB.
    """

    MSE = enum.auto()
    RESCALED_MSE = enum.auto()
    KL = enum.auto()
    RESCALED_KL = enum.auto()

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL


# =============================================================================
# Gaussian Diffusion
# =============================================================================

class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.

    :param betas: 1-D numpy array of betas, one per diffusion timestep.
    :param model_mean_type: a ModelMeanType describing the model's prediction.
    :param model_var_type: a ModelVarType describing the variance handling.
    :param loss_type: a LossType selecting the training objective.
    :param rescale_timesteps: if True, feed the model float timesteps scaled
                              to [0, 1000] regardless of `num_timesteps`.
    """

    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type,
        rescale_timesteps=False,
    ):
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.rescale_timesteps = rescale_timesteps

        # Use float64 for numerical accuracy during schedule construction.
        self.betas = np.array(betas, dtype=np.float64)
        assert self.betas.ndim == 1, "betas should be 1-D"
        assert np.all(self.betas > 0), "betas must be > 0"
        assert np.all(self.betas <= 1), "betas must be <= 1"

        self.num_timesteps = int(self.betas.shape[0])

        # alpha_t = 1 - beta_t
        self.alphas = 1.0 - self.betas

        # alpha_bar_t = prod_{s<=t} alpha_s
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)

        # alpha_bar_{t-1}, with alpha_bar_{-1} := 1
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])

        # alpha_bar_{t+1}, with alpha_bar_T := 0
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)

        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # Quantities used for q(x_t | x_0) and q(x_{t-1} | x_t, x_0).
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1.0)

        # Posterior q(x_{t-1} | x_t, x_0) = N(mean, variance).
        self.posterior_variance = (
            self.betas
            * (1.0 - self.alphas_cumprod_prev)
            / (1.0 - self.alphas_cumprod)
        )

        # posterior_variance[0] is exactly 0, so log(0) = -inf. Match the
        # reference implementation and reuse the t=1 value at index 0.
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )

        # Posterior mean coefficients:
        #   coef1 multiplies x_0, coef2 multiplies x_t.
        self.posterior_mean_coef1 = (
            self.betas
            * np.sqrt(self.alphas_cumprod_prev)
            / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(self.alphas)
            / (1.0 - self.alphas_cumprod)
        )

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _extract_into_tensor(arr, timesteps, broadcast_shape, dtype=torch.float32):
        """
        Extract values from a 1-D numpy array for a batch of indices.

        :param arr: the 1-D numpy array.
        :param timesteps: a tensor of indices into `arr`.
        :param broadcast_shape: the target shape; dim 0 must equal len(timesteps).
        :return: a tensor of shape `broadcast_shape`.
        """
        res = torch.as_tensor(arr, dtype=dtype, device=timesteps.device)
        res = res[timesteps.long()]
        while res.ndim < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def _scale_timesteps(self, t):
        """
        Optionally rescale integer timesteps to the [0, 1000] range used in
        the original paper, so the same model works for any `num_timesteps`.
        If i want to have another range like [0, 2000] I can add another parameter.
        """
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t

    # -------------------------------------------------------------------------
    # Forward process
    # -------------------------------------------------------------------------

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).

        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the diffusion step (0-indexed).
        :return: (mean, variance, log_variance) each of shape x_start.shape.
        """
        mean = (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape)
            * x_start
        )
        variance = self._extract_into_tensor(
            1.0 - self.alphas_cumprod, t, x_start.shape
        )
        log_variance = self._extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        Sample x_t ~ q(x_t | x_0).

        :param x_start: the initial data batch.
        :param t: 1-D tensor of diffusion steps.
        :param noise: optional noise; defaults to standard normal.
        :return: a noisy version of x_start.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape)
            * x_start
            + self._extract_into_tensor(
                self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
            )
            * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute mean and variance of q(x_{t-1} | x_t, x_0).

        :param x_start: the initial data batch.
        :param x_t: the noisy batch at step t.
        :param t: 1-D tensor of diffusion steps.
        :return: (posterior_mean, posterior_variance, posterior_log_variance).
        """
        assert x_start.shape == x_t.shape
        mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape)
            * x_start
            + self._extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape)
            * x_t
        )
        var = self._extract_into_tensor(self.posterior_variance, t, x_t.shape)
        log_var = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return mean, var, log_var

    # -------------------------------------------------------------------------
    # Prediction helpers
    # -------------------------------------------------------------------------

    def _predict_xstart_from_eps(self, x_t, t, eps):
        """
        Recover x_0 from eps given x_t:

            x_0 = (x_t - sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_bar_t)
        """
        assert x_t.shape == eps.shape
        return (
            self._extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
            * x_t
            - self._extract_into_tensor(
                self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
            )
            * eps
        )

    def _predict_xstart_from_xprev(self, x_t, t, xprev):
        """
        Recover x_0 from x_{t-1} given x_t using the posterior coefficients:

            x_0 = (x_{t-1} - coef2 * x_t) / coef1
        """
        assert x_t.shape == xprev.shape
        return (
            self._extract_into_tensor(1.0 / self.posterior_mean_coef1, t, x_t.shape)
            * xprev
            - self._extract_into_tensor(
                self.posterior_mean_coef2 / self.posterior_mean_coef1, t, x_t.shape
            )
            * x_t
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        """
        Recover eps from x_0 given x_t:

            eps = (x_t - sqrt(alpha_bar_t) * x_0) / sqrt(1 - alpha_bar_t)
        """
        return (
            self._extract_into_tensor(
                self.sqrt_recip_alphas_cumprod, t, x_t.shape
            )
            * x_t
            - pred_xstart
        ) / self._extract_into_tensor(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

    # -------------------------------------------------------------------------
    # Reverse-process distribution
    # -------------------------------------------------------------------------

    def p_mean_variance(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
    ):
        """
        Compute p(x_{t-1} | x_t) and the model's x_0 prediction.

        :param model: callable `(x, t, **model_kwargs) -> prediction`.
        :param x: the noisy tensor at step t.
        :param t: 1-D tensor of timesteps.
        :param clip_denoised: if True, clamp the x_0 prediction to [-1, 1].
        :param denoised_fn: optional callable applied to x_0 prediction first.
        :param model_kwargs: extra kwargs passed to the model.
        :return: dict with keys "mean", "variance", "log_variance",
                 and "pred_xstart".
        """
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, self._scale_timesteps(t), **model_kwargs)

        # -- Variance ---------------------------------------------------------
        if self.model_var_type in (
            ModelVarType.LEARNED,
            ModelVarType.LEARNED_RANGE,
        ):
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = torch.split(model_output, C, dim=1)

            if self.model_var_type == ModelVarType.LEARNED:
                model_log_variance = model_var_values
                model_variance = torch.exp(model_log_variance)
            else:
                # LEARNED_RANGE: interpolate between fixed small and large
                # log-variances using values in [-1, 1].
                min_log = self._extract_into_tensor(
                    self.posterior_log_variance_clipped, t, x.shape
                )
                max_log = self._extract_into_tensor(np.log(self.betas), t, x.shape)
                frac = (model_var_values + 1.0) / 2.0
                model_log_variance = frac * max_log + (1.0 - frac) * min_log
                model_variance = torch.exp(model_log_variance)
        else:
            if self.model_var_type == ModelVarType.FIXED_LARGE:
                # Use posterior_variance[1] at t=0 and betas at t>=1.
                variance_np = np.append(
                    self.posterior_variance[1], self.betas[1:]
                )
                log_variance_np = np.log(variance_np)
            elif self.model_var_type == ModelVarType.FIXED_SMALL:
                variance_np = self.posterior_variance
                log_variance_np = self.posterior_log_variance_clipped
            else:
                raise NotImplementedError(self.model_var_type)

            model_variance = self._extract_into_tensor(
                variance_np, t, x.shape
            )
            model_log_variance = self._extract_into_tensor(
                log_variance_np, t, x.shape
            )

        # -- Post-process x_0 prediction --------------------------------------
        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        # -- Mean -------------------------------------------------------------
        if self.model_mean_type == ModelMeanType.PREVIOUS_X:
            pred_xstart = process_xstart(
                self._predict_xstart_from_xprev(x_t=x, t=t, xprev=model_output)
            )
            model_mean = model_output
        elif self.model_mean_type in (
            ModelMeanType.START_X,
            ModelMeanType.EPSILON,
        ):
            if self.model_mean_type == ModelMeanType.START_X:
                pred_xstart = process_xstart(model_output)
            else:
                pred_xstart = process_xstart(
                    self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
                )
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t
            )
        else:
            raise NotImplementedError(self.model_mean_type)

        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    # -------------------------------------------------------------------------
    # DDPM sampling
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def p_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
    ):
        """
        Sample x_{t-1} from the model at step t.

        :return: dict with "sample" and "pred_xstart".
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        noise = torch.randn_like(x)
        # No noise when t == 0.
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x.ndim - 1)))
        sample = (
            out["mean"]
            + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise
        )
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    @torch.no_grad()
    def p_sample_loop(
        self,
        model,
        shape,
        device,
        model_kwargs=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        progress=False,
    ):
        """
        Generate samples by running the full reverse chain.

        :param model: the model.
        :param shape: output shape, e.g. (B, C, H, W).
        :param device: torch device.
        :param model_kwargs: extra kwargs for the model.
        :param noise: optional starting noise (default: standard normal).
        :param clip_denoised: clip x_0 predictions to [-1, 1].
        :param denoised_fn: optional post-processing of x_0 prediction.
        :param progress: if True, wrap the loop in a tqdm progress bar.
        :return: a tensor of samples.
        """
        final = None
        for sample in self.p_sample_loop_progressive(
            model,
            shape,
            device,
            model_kwargs=model_kwargs,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            progress=progress,
        ):
            final = sample
        assert final is not None
        return final["sample"]

    def p_sample_loop_progressive(
        self,
        model,
        shape,
        device,
        model_kwargs=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        progress=False,
    ):
        """
        Generator over intermediate reverse-process samples.

        Yields dicts as returned by `p_sample`.
        """
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)

        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        for i in indices:
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            out = self.p_sample(
                model,
                img,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
            )
            yield out
            img = out["sample"]

    # -------------------------------------------------------------------------
    # DDIM sampling
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t-1} using DDIM (Song et al., 2021).

        :param eta: stochasticity in [0, 1]. eta=0 gives the deterministic
                    DDIM update; eta=1 matches DDPM.
        :return: dict with "sample" and "pred_xstart".
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        # Recover eps from the x_0 prediction, regardless of the model's
        # configured mean type.
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        alpha_bar = self._extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = self._extract_into_tensor(
            self.alphas_cumprod_prev, t, x.shape
        )
        sigma = (
            eta
            * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * torch.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        noise = torch.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * torch.sqrt(alpha_bar_prev)
            + torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x.ndim - 1)))
        sample = mean_pred + nonzero_mask * sigma * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    @torch.no_grad()
    def ddim_reverse_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t+1} from the model using the DDIM reverse ODE.

        Only valid when eta == 0 (deterministic path).
        """
        assert eta == 0.0, "Reverse ODE only for deterministic path"
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        eps = (
            self._extract_into_tensor(
                self.sqrt_recip_alphas_cumprod, t, x.shape
            )
            * x
            - out["pred_xstart"]
        ) / self._extract_into_tensor(
            self.sqrt_recipm1_alphas_cumprod, t, x.shape
        )
        alpha_bar_next = self._extract_into_tensor(
            self.alphas_cumprod_next, t, x.shape
        )
        mean_pred = (
            out["pred_xstart"] * torch.sqrt(alpha_bar_next)
            + torch.sqrt(1 - alpha_bar_next) * eps
        )
        return {"sample": mean_pred, "pred_xstart": out["pred_xstart"]}

    @torch.no_grad()
    def ddim_sample_loop(
        self,
        model,
        shape,
        device,
        model_kwargs=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        progress=False,
        eta=0.0,
    ):
        """
        Generate samples from the model using DDIM.

        Same arguments as `p_sample_loop`.
        """
        final = None
        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            device,
            model_kwargs=model_kwargs,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            progress=progress,
            eta=eta,
        ):
            final = sample
        assert final is not None
        return final["sample"]

    @torch.no_grad()
    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        device,
        model_kwargs=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        progress=False,
        eta=0.0,
    ):
        """
        Generator over intermediate DDIM samples.
        """
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)

        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        for i in indices:
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            out = self.ddim_sample(
                model,
                img,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                eta=eta,
            )
            yield out
            img = out["sample"]

    # -------------------------------------------------------------------------
    # Variational bound terms
    # -------------------------------------------------------------------------

    def _vb_terms_bpd(
        self,
        model,
        x_start,
        x_t,
        t,
        clip_denoised=True,
        model_kwargs=None,
    ):
        """
        Compute a single term of the variational lower bound, in bits-per-dim.

        For t > 0: returns KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t)).
        For t = 0: returns the discretized decoder NLL.

        :return: dict with "output" ([N]) and "pred_xstart".
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        out = self.p_mean_variance(
            model,
            x_t,
            t,
            clip_denoised=clip_denoised,
            model_kwargs=model_kwargs,
        )
        kl = normal_kl(
            true_mean,
            true_log_variance_clipped,
            out["mean"],
            out["log_variance"],
        )
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start,
            means=out["mean"],
            log_scales=0.5 * out["log_variance"],
        )
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        output = torch.where((t == 0), decoder_nll, kl)
        return {"output": output, "pred_xstart": out["pred_xstart"]}

    def _prior_bpd(self, x_start):
        """
        Compute the prior KL term of the VLB (in bits-per-dim), which is not
        optimized during training.

        :param x_start: the [N x C x ...] input batch.
        :return: [N] tensor of per-sample prior BPD.
        """
        batch_size = x_start.shape[0]
        t = torch.full(
            (batch_size,), self.num_timesteps - 1, device=x_start.device, dtype=torch.long
        )
        qt_mean, _, qt_log_variance = self.q_mean_variance(x_start, t)
        kl_prior = normal_kl(
            mean1=qt_mean,
            logvar1=qt_log_variance,
            mean2=0.0,
            logvar2=0.0,
        )
        return mean_flat(kl_prior) / np.log(2.0)

    # -------------------------------------------------------------------------
    # Training losses
    # -------------------------------------------------------------------------

    def training_losses(self, model, x_start, t, model_kwargs=None, noise=None):
        """
        Compute training losses for a single diffusion step.

        :param model: callable `(x_t, scaled_t, **model_kwargs) -> prediction`.
        :param x_start: the [N x C x ...] clean input batch.
        :param t: 1-D tensor of timestep indices.
        :param model_kwargs: extra kwargs passed to the model.
        :param noise: optional noise to add; default standard normal.
        :return: dict of per-sample tensors. Always contains "loss"; may
                 additionally contain "mse" and/or "vb".
        """
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = torch.randn_like(x_start)

        x_t = self.q_sample(x_start, t, noise=noise)
        terms = {}

        if self.loss_type in (LossType.KL, LossType.RESCALED_KL):
            # Full variational lower bound.
            terms["loss"] = self._vb_terms_bpd(
                model=model,
                x_start=x_start,
                x_t=x_t,
                t=t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )["output"]
            if self.loss_type == LossType.RESCALED_KL:
                terms["loss"] = terms["loss"] * self.num_timesteps

        elif self.loss_type in (LossType.MSE, LossType.RESCALED_MSE):
            model_output = model(x_t, self._scale_timesteps(t), **model_kwargs)

            # If the variance is learned, train it with a VB term while
            # keeping the mean prediction gradient-free for that term.
            if self.model_var_type in (
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ):
                B, C = x_t.shape[:2]
                assert model_output.shape == (B, C * 2, *x_t.shape[2:])
                model_output, model_var_values = torch.split(
                    model_output, C, dim=1
                )
                frozen_out = torch.cat(
                    [model_output.detach(), model_var_values], dim=1
                )
                terms["vb"] = self._vb_terms_bpd(
                    model=lambda *args, r=frozen_out: r,
                    x_start=x_start,
                    x_t=x_t,
                    t=t,
                    clip_denoised=False,
                )["output"]
                if self.loss_type == LossType.RESCALED_MSE:
                    # Scale VB so it is comparable to MSE (see reference).
                    terms["vb"] = terms["vb"] * self.num_timesteps / 1000.0

            # Target depends on what the model predicts.
            if self.model_mean_type == ModelMeanType.PREVIOUS_X:
                target = self.q_posterior_mean_variance(
                    x_start=x_start, x_t=x_t, t=t
                )[0]
            elif self.model_mean_type == ModelMeanType.START_X:
                target = x_start
            elif self.model_mean_type == ModelMeanType.EPSILON:
                target = noise
            else:
                raise NotImplementedError(self.model_mean_type)

            assert model_output.shape == target.shape == x_start.shape
            terms["mse"] = mean_flat((target - model_output) ** 2)

            if "vb" in terms:
                terms["loss"] = terms["mse"] + terms["vb"]
            else:
                terms["loss"] = terms["mse"]

        else:
            raise NotImplementedError(self.loss_type)

        return terms

    # -------------------------------------------------------------------------
    # Full BPD evaluation
    # -------------------------------------------------------------------------

    def calc_bpd_loop(self, model, x_start, clip_denoised=True, model_kwargs=None):
        """
        Compute the full variational lower bound (BPD) and related quantities.

        :return: dict with keys:
            - total_bpd   : [N] total VLB.
            - prior_bpd   : [N] prior KL term.
            - vb          : [N x T] per-timestep VLB terms.
            - xstart_mse  : [N x T] x_0 MSEs per timestep.
            - mse         : [N x T] eps MSEs per timestep.
        """
        device = x_start.device
        batch_size = x_start.shape[0]

        vb = []
        xstart_mse = []
        mse = []
        for t in list(range(self.num_timesteps))[::-1]:
            t_batch = torch.full(
                (batch_size,), t, device=device, dtype=torch.long
            )
            noise = torch.randn_like(x_start)
            x_t = self.q_sample(x_start=x_start, t=t_batch, noise=noise)

            with torch.no_grad():
                out = self._vb_terms_bpd(
                    model,
                    x_start=x_start,
                    x_t=x_t,
                    t=t_batch,
                    clip_denoised=clip_denoised,
                    model_kwargs=model_kwargs,
                )
            vb.append(out["output"])
            xstart_mse.append(
                mean_flat((out["pred_xstart"] - x_start) ** 2)
            )
            eps = self._predict_eps_from_xstart(
                x_t, t_batch, out["pred_xstart"]
            )
            mse.append(mean_flat((eps - noise) ** 2))

        vb = torch.stack(vb, dim=1)
        xstart_mse = torch.stack(xstart_mse, dim=1)
        mse = torch.stack(mse, dim=1)

        prior_bpd = self._prior_bpd(x_start)
        total_bpd = vb.sum(dim=1) + prior_bpd

        return {
            "total_bpd": total_bpd,
            "prior_bpd": prior_bpd,
            "vb": vb,
            "xstart_mse": xstart_mse,
            "mse": mse,
        }