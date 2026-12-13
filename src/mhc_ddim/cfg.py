import torch


class CFGModelWrapper:
    """
    Wraps a conditional UNet to implement classifier-free guidance at sampling.

    Runs the model twice per step — once with the given class labels, once
    with the null class — then combines:

        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    Set guidance_scale = 1.0 to recover plain conditional sampling.
    Set guidance_scale = 0.0 to recover plain unconditional sampling.

    Only valid for ModelMeanType.EPSILON. For START_X or PREVIOUS_X you
    would need the analogous combination on those quantities.
    """
    def __init__(self, model, null_class, guidance_scale=3.0):
        self.model = model
        self.null_class = null_class
        self.guidance_scale = guidance_scale

    def __call__(self, x, t, **kwargs):
        y = kwargs.get("y", None)
        if y is None:
            # No label provided: behave like the plain unconditional model.
            return self.model(x, t, **kwargs)

        null_y = torch.full_like(y, self.null_class)

        kwargs_cond   = {**kwargs, "y": y}
        kwargs_uncond = {**kwargs, "y": null_y}

        out_cond   = self.model(x, t, **kwargs_cond)
        out_uncond = self.model(x, t, **kwargs_uncond)

        # If the model outputs variance too (learn_sigma=True), the second
        # half of the channels must NOT be guided. Split and re-combine.
        if out_cond.shape[1] == 2 * x.shape[1]:
            eps_c, var_c = out_cond.chunk(2, dim=1)
            eps_u, var_u = out_uncond.chunk(2, dim=1)
            eps = eps_u + self.guidance_scale * (eps_c - eps_u)
            # Use conditional variance; using unconditional is also fine.
            return torch.cat([eps, var_c], dim=1)

        # Standard case: pure epsilon prediction.
        return out_uncond + self.guidance_scale * (out_cond - out_uncond)