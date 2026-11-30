"""User-supplied support mask (port of the TF `FixedSupport`).

border_width == 0 : the support is the supplied mask, nothing is trainable.
border_width  > 0 : a shell straddling the mask boundary gets a trainable logit
                    perturbation; deep interior and exterior stay as supplied.

The constants (mask, base logit, band) live in `support_data`, NOT in `params`:
the optimizer never sees them and all restarts share a single copy.
"""

import jax
import jax.numpy as jnp
from jax import lax


def _binary_dilate3d(mask, radius):
    k = 2 * radius + 1
    # same as tf.nn.max_pool3d(..., strides=1, padding='SAME')
    return lax.reduce_window(mask, -jnp.inf, lax.max, (k, k, k), (1, 1, 1), "SAME")


def _binary_erode3d(mask, radius):
    return 1.0 - _binary_dilate3d(1.0 - mask, radius)


def prepare_fixed_support(grid_shape, mask=None, resize=True, border_width=0,
                          border_threshold=0.5, band_clip=None):
    """Build the non-trainable arrays. Call once, outside jit.

    mask       : (D, H, W) array, or (batch, D, H, W) of which the first is used.
    resize     : linearly resample a mask whose shape differs from grid_shape.
    band_clip  : None reproduces the TF code (mask clipped to [1e-6, 1-1e-6]).
        With a binary mask this leaves dS/ddelta = S(1-S) ~ 1e-6 in the shell, so
        the border hardly moves. A value such as 0.05 clips the mask to
        [band_clip, 1-band_clip] inside the shell only, which restores the
        gradient (and softens the initial support there).

    Returns {"mask": ...} if border_width == 0, else
    {"mask": ..., "base_logit": ..., "band": ...}.
    """
    if mask is None:
        raise ValueError(
            "support_type='fixed' requires support_kwargs={'mask': ...}.")
    mask = jnp.asarray(mask, jnp.float32)
    if mask.ndim == 4:
        mask = mask[0]

    grid_shape = tuple(grid_shape)
    if mask.shape != grid_shape:
        if not resize:
            raise ValueError(
                f"Fixed support mask has shape {mask.shape}, but grid_shape is "
                f"{grid_shape}. Pass a mask on that grid, or use resize=True.")
        print(f"[fixed support] mask shape {mask.shape} != grid_shape "
              f"{grid_shape}; resampling by linear interpolation.")
        mask = jax.image.resize(mask, grid_shape, method="linear", antialias=False)

    mask = jnp.clip(mask, 1e-6, 1.0 - 1e-6)
    border_width = int(border_width)
    if border_width <= 0:
        return {"mask": mask}

    binary = (mask > border_threshold).astype(jnp.float32)
    band = (_binary_dilate3d(binary, border_width)
            * (1.0 - _binary_erode3d(binary, border_width)))
    if band_clip is not None:
        mask = jnp.where(band > 0, jnp.clip(mask, band_clip, 1.0 - band_clip), mask)
    return {"mask": mask,
            "base_logit": jnp.log(mask) - jnp.log1p(-mask),
            "band": band}


def init_fixed_support_params(grid_shape, border_width=0):
    """Trainable parameters: none, or one logit perturbation per voxel (only the
    voxels inside the shell ever receive a gradient)."""
    if int(border_width) <= 0:
        return {}
    return {"delta": jnp.zeros(grid_shape, jnp.float32)}


def compute_fixed_support(params, support_data):
    if "delta" not in params:
        return support_data["mask"]
    return jax.nn.sigmoid(
        support_data["base_logit"] + support_data["band"] * params["delta"])
