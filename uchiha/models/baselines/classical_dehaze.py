import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import MODEL


def _min_filter(x, kernel_size):
    pad = kernel_size // 2
    return -F.max_pool2d(-x, kernel_size=kernel_size, stride=1, padding=pad)


def _max_filter(x, kernel_size):
    pad = kernel_size // 2
    return F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)


def _box_filter(x, kernel_size):
    pad = kernel_size // 2
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)


def _band_index(num_bands, wavelength, wavelength_range):
    start, end = wavelength_range
    if num_bands <= 1:
        return 0
    ratio = (wavelength - start) / (end - start)
    return int(round(min(max(ratio, 0.0), 1.0) * (num_bands - 1)))


def _band_indices_in_range(num_bands, band_range, wavelength_range):
    start, end = wavelength_range
    lo, hi = band_range
    if num_bands <= 1:
        return [0]
    step = (end - start) / (num_bands - 1)
    indices = [idx for idx in range(num_bands) if lo <= start + idx * step <= hi]
    return indices or [_band_index(num_bands, (lo + hi) / 2, wavelength_range)]


def _rgb_from_hsi(x, wavelength_range=(365.0, 2396.0), rgb_wavelengths=(650.0, 550.0, 450.0)):
    _, channels, _, _ = x.shape
    if channels >= 3:
        indices = [_band_index(channels, wavelength, wavelength_range) for wavelength in rgb_wavelengths]
        return x[:, indices, :, :]
    return x.repeat(1, 3, 1, 1)[:, :3, :, :]


def _saturation_and_intensity(rgb, eps=1e-6):
    max_rgb = rgb.max(dim=1, keepdim=True).values
    min_rgb = rgb.min(dim=1, keepdim=True).values
    saturation = (max_rgb - min_rgb) / (max_rgb + eps)
    intensity = rgb.mean(dim=1, keepdim=True)
    return saturation.clamp(0, 1), intensity.clamp(0, 1)


def _dark_channel(rgb, patch_size):
    return _min_filter(rgb.min(dim=1, keepdim=True).values, patch_size)


def _estimate_airlight(x, score, ratio=0.001, eps=1e-6):
    batch, channels, height, width = x.shape
    num_pixels = height * width
    topk = max(1, int(num_pixels * ratio))
    score_flat = score.reshape(batch, -1)
    indices = torch.topk(score_flat, k=topk, dim=1, largest=True).indices
    x_flat = x.reshape(batch, channels, num_pixels)
    gathered = x_flat.gather(2, indices.unsqueeze(1).expand(-1, channels, -1))
    return gathered.mean(dim=2).clamp_min(eps).view(batch, channels, 1, 1)


def _dcp_transmission(rgb, airlight_rgb, patch_size, omega, t_min):
    normalized = rgb / airlight_rgb.clamp_min(1e-6)
    transmission = 1.0 - omega * _dark_channel(normalized, patch_size)
    return transmission.clamp(t_min, 1.0)


def _recover_scene(x, transmission, airlight, t_min):
    transmission = transmission.clamp_min(t_min)
    return ((x - airlight) / transmission + airlight).clamp(0, 1)


class DCPBase(nn.Module):
    def __init__(self, input_image_channel=182, patch_size=15, omega=0.95, t_min=0.1,
                 airlight_ratio=0.001, transmission_smooth=15,
                 wavelength_range=(365.0, 2396.0), rgb_wavelengths=(650.0, 550.0, 450.0)):
        super().__init__()
        self.input_image_channel = input_image_channel
        self.patch_size = patch_size
        self.omega = omega
        self.t_min = t_min
        self.airlight_ratio = airlight_ratio
        self.transmission_smooth = transmission_smooth
        self.wavelength_range = tuple(wavelength_range)
        self.rgb_wavelengths = tuple(rgb_wavelengths)

    def _rgb(self, x):
        return _rgb_from_hsi(x, self.wavelength_range, self.rgb_wavelengths)

    def _estimate_airlights(self, x, score):
        rgb = self._rgb(x)
        return (
            _estimate_airlight(rgb, score, self.airlight_ratio),
            _estimate_airlight(x, score, self.airlight_ratio),
        )

    def _smooth_transmission(self, transmission):
        if self.transmission_smooth and self.transmission_smooth > 1:
            transmission = _box_filter(transmission, self.transmission_smooth)
        return transmission.clamp(self.t_min, 1.0)

    def forward(self, x):
        rgb = self._rgb(x)
        dark = _dark_channel(rgb, self.patch_size)
        airlight_rgb, airlight_full = self._estimate_airlights(x, dark)
        transmission = _dcp_transmission(
            rgb, airlight_rgb, self.patch_size, self.omega, self.t_min)
        transmission = self._smooth_transmission(transmission)
        return _recover_scene(x, transmission, airlight_full, self.t_min)


@MODEL.register_module()
class DCP(DCPBase):
    """Dark Channel Prior dehazing applied to HSI through a pseudo-RGB transmission."""


@MODEL.register_module()
class ADM(DCPBase):
    """Adaptive dark channel-saturation prior for remote sensing images."""

    def __init__(self, *args, grid_step=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.grid_step = grid_step

    def forward(self, x):
        rgb = self._rgb(x)
        dark = _dark_channel(rgb, self.patch_size)
        saturation, _ = _saturation_and_intensity(rgb)
        dark_saturation = (dark - _max_filter(saturation, self.patch_size)).clamp_min(0)
        airlight_rgb, airlight_full = self._estimate_airlights(x, dark_saturation)

        best_score = torch.full_like(dark_saturation, float('inf'))
        best_t = torch.full_like(dark_saturation, self.t_min)
        num_steps = max(1, int(round(1.0 / self.grid_step)))
        for step in range(1, num_steps + 1):
            t_value = min(1.0, step * self.grid_step)
            t_map = torch.full_like(dark_saturation, t_value)
            candidate = _recover_scene(rgb, t_map, airlight_rgb, self.t_min)
            cand_dark = _dark_channel(candidate, self.patch_size)
            cand_sat, _ = _saturation_and_intensity(candidate)
            cand_sat = _max_filter(cand_sat, self.patch_size)
            score = (cand_dark - cand_sat).abs()
            update = score < best_score
            best_score = torch.where(update, score, best_score)
            best_t = torch.where(update, t_map, best_t)

        transmission = self._smooth_transmission(best_t)
        return _recover_scene(x, transmission, airlight_full, self.t_min)


@MODEL.register_module()
class Defog(nn.Module):
    """Fast HSI dehazing with dark-object subtraction."""

    def __init__(self, input_image_channel=182, wavelength_range=(365.0, 2396.0),
                 visible_range=(360.0, 650.0), infrared_range=(2010.0, 2360.0),
                 rgb_wavelengths=(650.0, 550.0, 450.0), top_ratio=0.001,
                 alpha_max=2.0):
        super().__init__()
        self.input_image_channel = input_image_channel
        self.wavelength_range = tuple(wavelength_range)
        self.visible_range = tuple(visible_range)
        self.infrared_range = tuple(infrared_range)
        self.rgb_wavelengths = tuple(rgb_wavelengths)
        self.top_ratio = top_ratio
        self.alpha_max = alpha_max

    def _top_mean(self, x, score, largest=True):
        batch, channels, height, width = x.shape
        num_pixels = height * width
        topk = max(1, int(num_pixels * self.top_ratio))
        indices = torch.topk(score.reshape(batch, -1), k=topk, dim=1, largest=largest).indices
        x_flat = x.reshape(batch, channels, num_pixels)
        gathered = x_flat.gather(2, indices.unsqueeze(1).expand(-1, channels, -1))
        return gathered.mean(dim=2)

    def forward(self, x):
        channels = x.shape[1]
        visible_idx = _band_indices_in_range(channels, self.visible_range, self.wavelength_range)
        infrared_idx = _band_indices_in_range(channels, self.infrared_range, self.wavelength_range)

        visible_mean = x[:, visible_idx, :, :].mean(dim=1, keepdim=True)
        infrared_mean = x[:, infrared_idx, :, :].mean(dim=1, keepdim=True)
        haze_density = (visible_mean - infrared_mean).clamp_min(0)
        haze_density = haze_density - haze_density.amin(dim=(2, 3), keepdim=True)
        haze_density = haze_density / haze_density.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)

        rgb = _rgb_from_hsi(x, self.wavelength_range, self.rgb_wavelengths)
        saturation, intensity = _saturation_and_intensity(rgb)
        haze_free_saliency = (1.0 - haze_density) * saturation
        haze_saliency = haze_density * intensity

        hazy_reflectance = self._top_mean(x, haze_saliency, largest=True)
        clean_reflectance = self._top_mean(x, haze_free_saliency, largest=True)
        haze_f = self._top_mean(haze_density, haze_saliency, largest=True)
        clean_f = self._top_mean(haze_density, haze_density, largest=False)
        alpha = (hazy_reflectance - clean_reflectance) / (haze_f - clean_f).clamp_min(1e-6)
        alpha = alpha.clamp(0, self.alpha_max).view(x.shape[0], channels, 1, 1)

        return (x - alpha * haze_density).clamp(0, 1)


@MODEL.register_module()
class IDeRS(DCPBase):
    """Iterative remote sensing dehazing using fused pixel-wise and patch-wise DCP."""

    def __init__(self, *args, iterations=2, sigmoid_gain=12.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.iterations = iterations
        self.sigmoid_gain = sigmoid_gain

    def _fused_transmission(self, rgb, airlight_rgb):
        t_pi = _dcp_transmission(rgb, airlight_rgb, 1, self.omega, self.t_min)
        t_pa = _dcp_transmission(rgb, airlight_rgb, self.patch_size, self.omega, self.t_min)
        if (t_pa.mean(dim=(1, 2, 3)) - t_pi.mean(dim=(1, 2, 3))).abs().max() < 0.1:
            return t_pa

        diff = t_pa - t_pi
        diff_smooth = _box_filter(diff, self.patch_size)
        center = diff_smooth.mean(dim=(2, 3), keepdim=True)
        tmr_weight = torch.sigmoid(self.sigmoid_gain * (diff_smooth - center))
        transmission = t_pa - tmr_weight * diff
        return self._smooth_transmission(transmission)

    def forward(self, x):
        current = x
        for _ in range(self.iterations):
            rgb = self._rgb(current)
            dark = _dark_channel(rgb, self.patch_size)
            airlight_rgb, airlight_full = self._estimate_airlights(current, dark)
            transmission = self._fused_transmission(rgb, airlight_rgb)
            current = _recover_scene(current, transmission, airlight_full, self.t_min)
        return current.clamp(0, 1)


@MODEL.register_module()
class SLP(DCPBase):
    """Saturation line prior dehazing with boundary-constraint fallback."""

    def __init__(self, *args, patch_size=15, min_selected=10, min_line_length=0.1,
                 selection_ratio=0.5, adaptive_t_percent=0.05, **kwargs):
        super().__init__(*args, patch_size=patch_size, **kwargs)
        self.min_selected = min_selected
        self.min_line_length = min_line_length
        self.selection_ratio = selection_ratio
        self.adaptive_t_percent = adaptive_t_percent

    def _boundary_transmission(self, rgb, airlight_rgb):
        lower = torch.full_like(airlight_rgb, 20.0 / 255.0)
        upper = torch.full_like(airlight_rgb, 300.0 / 255.0)
        tb0 = (airlight_rgb - rgb) / (airlight_rgb - lower).clamp_min(1e-6)
        tb1 = (airlight_rgb - rgb) / (airlight_rgb - upper).clamp_max(-1e-6)
        tb = torch.maximum(tb0, tb1).max(dim=1, keepdim=True).values
        return _max_filter(tb, self.patch_size).clamp(self.t_min, 1.0)

    def _slp_transmission(self, rgb, airlight_rgb):
        batch, _, height, width = rgb.shape
        normalized = (rgb / airlight_rgb.clamp_min(1e-6)).clamp(0, 2)
        max_rgb = normalized.max(dim=1, keepdim=True).values
        min_rgb = normalized.min(dim=1, keepdim=True).values
        saturation = ((max_rgb - min_rgb) / max_rgb.clamp_min(1e-6)).clamp(0, 1)
        vinv = 1.0 / max_rgb.clamp_min(1e-6)

        fallback = self._boundary_transmission(rgb, airlight_rgb)
        transmission = fallback.clone()
        patch = self.patch_size

        for b in range(batch):
            for top in range(0, height, patch):
                bottom = min(top + patch, height)
                for left in range(0, width, patch):
                    right = min(left + patch, width)
                    s = saturation[b, 0, top:bottom, left:right].reshape(-1)
                    v = vinv[b, 0, top:bottom, left:right].reshape(-1)
                    if s.numel() < self.min_selected:
                        continue

                    dv = v[:, None] - v[None, :]
                    ds = s[:, None] - s[None, :]
                    valid_delta = dv.abs() > 1e-6
                    safe_dv = torch.where(valid_delta, dv, torch.ones_like(dv) * 1e-6)
                    slopes = ds / safe_dv
                    valid = (slopes > -1.0) & (slopes < 0.0) & valid_delta
                    proportion = valid.float().mean(dim=1)
                    selected = proportion >= self.selection_ratio
                    if int(selected.sum()) < self.min_selected:
                        continue

                    xv = v[selected]
                    yv = s[selected]
                    x_mean = xv.mean()
                    y_mean = yv.mean()
                    denom = ((xv - x_mean) ** 2).sum()
                    if denom <= 1e-6:
                        continue
                    slope = ((xv - x_mean) * (yv - y_mean)).sum() / denom
                    intercept = y_mean - slope * x_mean
                    line_length = torch.sqrt(1 + slope ** 2) * (xv.max() - xv.min())
                    if not (-1.0 < float(slope) < 0.0):
                        continue
                    if intercept <= 1e-6 or line_length < self.min_line_length:
                        continue

                    t_patch = (1.0 + slope / intercept).clamp(self.t_min, 1.0)
                    transmission[b, :, top:bottom, left:right] = t_patch

        flat = transmission.reshape(batch, -1)
        topk = max(1, int(flat.shape[1] * self.adaptive_t_percent))
        adaptive_min = torch.topk(flat, k=topk, dim=1, largest=False).values.mean(dim=1)
        transmission = torch.maximum(transmission, adaptive_min.view(batch, 1, 1, 1))
        return self._smooth_transmission(transmission)

    def forward(self, x):
        rgb = self._rgb(x)
        dark = _dark_channel(rgb, self.patch_size)
        airlight_rgb, airlight_full = self._estimate_airlights(x, dark)
        transmission = self._slp_transmission(rgb, airlight_rgb)
        return _recover_scene(x, transmission, airlight_full, self.t_min)
