import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adapt_agora_to_line001_npy import compute_geometry_for_ffid, parse_sps_or_rps, parse_xps
from agora_style_ffid231 import agc_per_trace, read_ffid_with_tracf
from school10_style_ffid231 import anti_alias_and_subsample, build_offsets_km, first_break_mute, stft_noise_separation


CONFIG_PATH = Path("./agora_final_ffid231_config.json")


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cosine_taper_mask(x, xmin, xmax, taper_frac=0.15):
    mask = np.zeros_like(x, dtype=np.float32)
    if xmax <= xmin:
        return mask

    width = xmax - xmin
    taper = max(width * taper_frac, 1e-6)
    left_inner = xmin + taper
    right_inner = xmax - taper

    plateau = (x >= left_inner) & (x <= right_inner)
    mask[plateau] = 1.0

    left = (x >= xmin) & (x < left_inner)
    if np.any(left):
        phase = (x[left] - xmin) / max(left_inner - xmin, 1e-6)
        mask[left] = 0.5 * (1.0 - np.cos(np.pi * phase))

    right = (x > right_inner) & (x <= xmax)
    if np.any(right):
        phase = (xmax - x[right]) / max(xmax - right_inner, 1e-6)
        mask[right] = 0.5 * (1.0 - np.cos(np.pi * phase))

    return mask.astype(np.float32)


def compute_fk_spectrum(gather, dt_ms, dx_m):
    fk = np.fft.fftshift(np.fft.fft2(gather))
    power = np.log10(np.abs(fk) ** 2 + 1e-6)
    freqs = np.fft.fftshift(np.fft.fftfreq(gather.shape[1], d=dt_ms / 1000.0))
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(gather.shape[0], d=dx_m))
    return power, freqs, wavenumbers


def compute_fk_magnitude(gather, dt_ms, dx_m):
    fk = np.fft.fftshift(np.fft.fft2(gather))
    magnitude = np.abs(fk)
    freqs = np.fft.fftshift(np.fft.fftfreq(gather.shape[1], d=dt_ms / 1000.0))
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(gather.shape[0], d=dx_m))
    return magnitude, freqs, wavenumbers


def save_gather(panel, twt_ms, offsets_km, out_path, title):
    fig, ax = plt.subplots(figsize=(6.2, 8.2))
    vmax = np.percentile(np.abs(panel), 99.5)
    extent = [float(offsets_km[0]), float(offsets_km[-1]), float(twt_ms[-1] / 1000.0), float(twt_ms[0] / 1000.0)]
    ax.imshow(panel.T, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax, extent=extent)
    ax.set_title(title)
    ax.set_xlabel("Offset (km)")
    ax.set_ylabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_three_panel(before, removed, clean, twt_ms, offsets_km, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 8), squeeze=False)
    extent = [float(offsets_km[0]), float(offsets_km[-1]), float(twt_ms[-1] / 1000.0), float(twt_ms[0] / 1000.0)]
    for ax, panel, label in zip(axes[0], [before, removed, clean], ["Input", "Removed", "Clean"]):
        vmax = np.percentile(np.abs(panel), 99.5)
        ax.imshow(panel.T, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax, extent=extent)
        ax.set_title(label)
        ax.set_xlabel("Offset (km)")
        ax.set_ylabel("Time (s)")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_two_panel(
    left,
    right,
    twt_ms,
    offsets_km,
    out_path,
    title,
    left_label,
    right_label,
    right_offsets_km=None,
    right_twt_ms=None,
):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 8), squeeze=False)
    if right_offsets_km is None:
        right_offsets_km = offsets_km
    if right_twt_ms is None:
        right_twt_ms = twt_ms
    extents = [
        [float(offsets_km[0]), float(offsets_km[-1]), float(twt_ms[-1] / 1000.0), float(twt_ms[0] / 1000.0)],
        [float(right_offsets_km[0]), float(right_offsets_km[-1]), float(right_twt_ms[-1] / 1000.0), float(right_twt_ms[0] / 1000.0)],
    ]
    for ax, panel, label, extent in zip(axes[0], [left, right], [left_label, right_label], extents):
        vmax = np.percentile(np.abs(panel), 99.5)
        ax.imshow(panel.T, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax, extent=extent)
        ax.set_title(label)
        ax.set_xlabel("Offset (km)")
        ax.set_ylabel("Time (s)")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mask_overlay(mask, twt_ms, offsets_km, out_path, title):
    fig, ax = plt.subplots(figsize=(6.4, 8))
    extent = [float(offsets_km[0]), float(offsets_km[-1]), float(twt_ms[-1] / 1000.0), float(twt_ms[0] / 1000.0)]
    im = ax.imshow(mask.T, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0, extent=extent)
    ax.set_title(title)
    ax.set_xlabel("Offset (km)")
    ax.set_ylabel("Time (s)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Protection Weight")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_geometry_plot(geom, out_path, title):
    receiver_xy = np.array([[row["x"], row["y"]] for row in geom["receivers"]], dtype=np.float64)
    source_xy = np.array([geom["source"]["x"], geom["source"]["y"]], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(receiver_xy[:, 0], receiver_xy[:, 1], "-o", markersize=2.5, linewidth=1.0, label="Receivers")
    ax.scatter(source_xy[0], source_xy[1], marker="*", s=120, color="crimson", label="Source")
    ax.set_title(title)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_offset_qc_plot(offsets_m, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, offsets_m.size + 1), offsets_m, linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Receiver Trace")
    ax.set_ylabel("Signed Offset (m)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_characterization_plot(char_cfg, out_path, title):
    vmax = max(char_cfg["vgmax_mps"] * 1.15, char_cfg["vpmax_mps"] * 1.05)
    fmax = char_cfg["fmax_hz"] * 1.15
    velocities = np.linspace(0.0, vmax, 400)
    freqs = np.linspace(0.0, fmax, 300)
    V, F = np.meshgrid(velocities, freqs)

    window = np.zeros_like(V, dtype=np.float32)
    vg = (V >= char_cfg["vgmin_mps"]) & (V <= char_cfg["vgmax_mps"])
    fg = (F >= char_cfg["fmin_hz"]) & (F <= char_cfg["fmax_hz"])
    window[vg & fg] = 1.0

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(
        window,
        origin="lower",
        aspect="auto",
        cmap="plasma",
        extent=[velocities[0], velocities[-1], freqs[0], freqs[-1]],
        vmin=0.0,
        vmax=1.0,
    )
    ax.axvline(char_cfg["vgmin_mps"], color="white", linestyle="--", linewidth=1.2, label="VG window")
    ax.axvline(char_cfg["vgmax_mps"], color="white", linestyle="--", linewidth=1.2)
    ax.axhline(char_cfg["fmin_hz"], color="cyan", linestyle="--", linewidth=1.2, label="F window")
    ax.axhline(char_cfg["fmax_hz"], color="cyan", linestyle="--", linewidth=1.2)
    ax.axvline(char_cfg["vpmin_mps"], color="lime", linestyle=":", linewidth=1.2, label="VP search")
    ax.axvline(char_cfg["vpmax_mps"], color="lime", linestyle=":", linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.legend(loc="upper right")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Characterization Window")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fk_plot(gather, dt_ms, dx_m, out_path, title):
    power, freqs, wavenumbers = compute_fk_spectrum(gather, dt_ms=dt_ms, dx_m=dx_m)
    fig, ax = plt.subplots(figsize=(8, 7))
    vmax = np.percentile(power, 99.5)
    vmin = np.percentile(power, 60.0)
    ax.imshow(
        power,
        cmap="magma",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
        extent=[wavenumbers[0], wavenumbers[-1], freqs[0], freqs[-1]],
        origin="lower",
    )
    ax.set_title(title)
    ax.set_xlabel("Wavenumber (cycles/m)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_corresponding_fk_panels(before, removed, clean, twt_ms, offsets_km, dt_ms, dx_m, out_path, title):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), squeeze=False)
    gather_panels = [("Input", before), ("Removed", removed), ("Clean", clean)]
    extent_xt = [float(offsets_km[0]), float(offsets_km[-1]), float(twt_ms[-1] / 1000.0), float(twt_ms[0] / 1000.0)]

    for ax, (label, panel) in zip(axes[0], gather_panels):
        vmax = np.percentile(np.abs(panel), 99.5)
        ax.imshow(panel.T, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax, extent=extent_xt)
        ax.set_title(label)
        ax.set_xlabel("Offset (km)")
        ax.set_ylabel("Time (s)")

    for ax, (label, panel) in zip(axes[1], gather_panels):
        power, freqs, wavenumbers = compute_fk_spectrum(panel, dt_ms=dt_ms, dx_m=dx_m)
        vmax = np.percentile(power, 99.5)
        vmin = np.percentile(power, 60.0)
        ax.imshow(
            power,
            cmap="magma",
            aspect="auto",
            vmin=vmin,
            vmax=vmax,
            extent=[wavenumbers[0], wavenumbers[-1], freqs[0], freqs[-1]],
            origin="lower",
        )
        ax.set_title(f"{label} F-K")
        ax.set_xlabel("Wavenumber (cycles/m)")
        ax.set_ylabel("Frequency (Hz)")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_su_style_xt_fk_pair(
    panel_agc,
    panel_physical,
    twt_ms,
    dt_ms,
    dx_m,
    out_path,
    gather_title,
    fk_title,
    fk_mode="log_power",
    fk_vmin=None,
    fk_vmax=None,
):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), squeeze=False)

    xt_ax = axes[0, 0]
    fk_ax = axes[0, 1]

    vmax = np.percentile(np.abs(panel_agc), 99.5)
    xt_ax.imshow(
        panel_agc.T,
        cmap="gray",
        aspect="auto",
        vmin=-vmax,
        vmax=vmax,
        extent=[1, panel_agc.shape[0], float(twt_ms[-1]), float(twt_ms[0])],
    )
    xt_ax.set_title(gather_title)
    xt_ax.set_xlabel("Trace")
    xt_ax.set_ylabel("Time (ms)")
    xt_ax.xaxis.set_label_position("top")
    xt_ax.xaxis.tick_top()

    if fk_mode == "linear_magnitude":
        power, freqs, wavenumbers = compute_fk_magnitude(panel_physical, dt_ms=dt_ms, dx_m=dx_m)
        cbar_label = "FK Magnitude"
    else:
        power, freqs, wavenumbers = compute_fk_spectrum(panel_physical, dt_ms=dt_ms, dx_m=dx_m)
        cbar_label = "FK Log-Power"

    freq_positive = freqs >= 0.0
    power_pos = power[:, freq_positive].T
    freqs_pos = freqs[freq_positive]

    vmax_fk = np.percentile(power_pos, 99.5) if fk_vmax is None else fk_vmax
    vmin_fk = np.percentile(power_pos, 5.0) if fk_vmin is None else fk_vmin
    fk_im = fk_ax.imshow(
        power_pos,
        cmap="jet",
        aspect="auto",
        vmin=vmin_fk,
        vmax=vmax_fk,
        extent=[wavenumbers[0], wavenumbers[-1], float(freqs_pos[-1]), float(freqs_pos[0])],
        origin="upper",
    )
    fk_ax.set_title(fk_title)
    fk_ax.set_xlabel("K")
    fk_ax.set_ylabel("Frequency (Hz)")
    fk_ax.xaxis.set_label_position("top")
    fk_ax.xaxis.tick_top()
    cbar = fig.colorbar(fk_im, ax=fk_ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mask_plot(mask, dt_ms, dx_m, out_path, title):
    freqs = np.fft.fftshift(np.fft.fftfreq(mask.shape[1], d=dt_ms / 1000.0))
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(mask.shape[0], d=dx_m))
    mask_shifted = np.fft.fftshift(mask, axes=(0, 1))

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(
        mask_shifted,
        cmap="viridis",
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        extent=[wavenumbers[0], wavenumbers[-1], freqs[0], freqs[-1]],
        origin="lower",
    )
    ax.set_title(title)
    ax.set_xlabel("Wavenumber (cycles/m)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def stage_1_input_gather_grouping(cfg):
    ffid = cfg["input"]["ffid"]
    prepared_raw_path = cfg["input"].get("prepared_raw_path")
    prepared_tracf_path = cfg["input"].get("prepared_tracf_path")
    twt_path = cfg["input"]["twt_path"]

    if prepared_raw_path and prepared_tracf_path:
        gather_raw = np.load(prepared_raw_path).astype(np.float32)
        tracf_values = np.load(prepared_tracf_path).astype(np.int32)
        twt_ms = np.load(twt_path).astype(np.float32)
    else:
        gather_raw, tracf_values, twt_ms = read_ffid_with_tracf(
            ffid=ffid,
            segy_path=cfg["input"]["segy_path"],
            twt_path=twt_path,
        )

    if cfg["stage_1_input_gather_grouping"]["drop_nonreceiver_traces"]:
        valid_mask = tracf_values > 0
        gather_receiver = gather_raw[valid_mask].astype(np.float32)
    else:
        valid_mask = np.ones_like(tracf_values, dtype=bool)
        gather_receiver = gather_raw.astype(np.float32)

    return {
        "ffid": ffid,
        "gather_raw": gather_raw,
        "tracf_values": tracf_values,
        "valid_mask": valid_mask,
        "gather_receiver": gather_receiver,
        "twt_ms": twt_ms.astype(np.float32),
    }


def stage_2_geometry_header_qc(cfg, state):
    sps = parse_sps_or_rps(cfg["input"]["sps_path"])
    rps = parse_sps_or_rps(cfg["input"]["rps_path"])
    xps_records = parse_xps(cfg["input"]["xps_path"])
    geom = compute_geometry_for_ffid(state["ffid"], sps, rps, xps_records)

    expected = cfg["stage_2_geometry_header_qc"]["expected_dx_m"]
    tol = cfg["stage_2_geometry_header_qc"]["dx_tolerance_m"]
    dx_m = geom["receiver_spacing_median"]
    dx_ok = abs(dx_m - expected) <= tol

    state["geometry"] = geom
    state["offsets_m"] = geom["signed_offsets_m"]
    state["offsets_km"] = geom["signed_offsets_m"] / 1000.0
    state["dx_m"] = dx_m
    state["geometry_qc"] = {
        "receiver_count": int(geom["receiver_count"]),
        "receiver_spacing_median_m": float(dx_m),
        "receiver_spacing_mean_m": float(geom["receiver_spacing_mean"]),
        "receiver_spacing_std_m": float(geom["receiver_spacing_std"]),
        "offset_min_m": float(np.min(geom["signed_offsets_m"])),
        "offset_max_m": float(np.max(geom["signed_offsets_m"])),
        "dx_matches_expectation": bool(dx_ok),
    }
    return state


def clip_spikes_per_trace(gather, percentile):
    clipped = gather.copy().astype(np.float32)
    for i in range(clipped.shape[0]):
        clip = np.percentile(np.abs(clipped[i]), percentile)
        clipped[i] = np.clip(clipped[i], -clip, clip)
    return clipped


def stage_3_preclean(cfg, state):
    gather = state["gather_receiver"].astype(np.float32)
    params = cfg["stage_3_preclean"]

    if params["despike_enabled"]:
        gather = clip_spikes_per_trace(gather, params["despike_clip_percentile"])

    if params["demean_per_trace"]:
        gather = gather - np.mean(gather, axis=1, keepdims=True)

    state["gather_preclean"] = gather.astype(np.float32)
    return state


def build_first_break_protection(twt_ms, offsets_m, velocity_mps, taper_ms):
    protected = np.ones((offsets_m.size, twt_ms.size), dtype=np.float32)
    twt_sec = twt_ms / 1000.0
    taper_sec = taper_ms / 1000.0

    for i, offset_m in enumerate(offsets_m):
        protect_time_sec = abs(float(offset_m)) / velocity_mps
        full_pass = twt_sec <= protect_time_sec
        taper_zone = (twt_sec > protect_time_sec) & (twt_sec < protect_time_sec + taper_sec)
        protected[i, full_pass] = 0.0
        if np.any(taper_zone):
            phase = (twt_sec[taper_zone] - protect_time_sec) / max(taper_sec, 1e-6)
            protected[i, taper_zone] = 0.5 * (1.0 - np.cos(np.pi * phase))
    return protected


def stage_4_first_break_protection(cfg, state):
    params = cfg["stage_4_first_break_protection"]
    gather = state["gather_preclean"]

    if params["optional_mute"]["enabled"]:
        gather_out = first_break_mute(
            gather,
            twt_ms=state["twt_ms"],
            offsets_km=state["offsets_km"],
            t0_s=params["optional_mute"]["t0_s"],
            v0_km_s=params["optional_mute"]["v0_km_s"],
        )
        protection_mask = np.where(gather_out == 0.0, 0.0, 1.0).astype(np.float32)
    else:
        protection_mask = build_first_break_protection(
            state["twt_ms"],
            state["offsets_m"],
            velocity_mps=params["wmutex_velocity_mps"],
            taper_ms=params["wtapex_ms"],
        )
        gather_out = gather * protection_mask

    state["first_break_protection_mask"] = protection_mask
    state["gather_protected"] = gather_out.astype(np.float32)
    return state


def stage_5_bandlimit_resample(cfg, state):
    params = cfg["stage_5_bandlimit_resample"]
    dt_ms = float(np.median(np.diff(state["twt_ms"])))
    fs_hz = 1000.0 / dt_ms
    gather = state["gather_protected"]

    if not params["enabled"]:
        state["gather_process"] = gather.astype(np.float32)
        state["twt_process_ms"] = state["twt_ms"].copy()
        state["dt_process_ms"] = dt_ms
        state["fs_process_hz"] = fs_hz
        return state

    filtered, gather_sub, fs_sub_hz = anti_alias_and_subsample(
        gather,
        fs_hz=fs_hz,
        new_dt_ms=params["output_dt_ms"],
        flo=params["bandpass_flo_hz"],
        fhi=params["bandpass_fhi_hz"],
        order=params["filter_order"],
    )
    decim = int(round(params["output_dt_ms"] / dt_ms))
    state["gather_filtered"] = filtered.astype(np.float32)
    state["gather_process"] = gather_sub.astype(np.float32)
    state["twt_process_ms"] = state["twt_ms"][::decim].astype(np.float32)
    state["dt_process_ms"] = float(params["output_dt_ms"])
    state["fs_process_hz"] = float(fs_sub_hz)
    return state


def stage_6_agora_characterization(cfg, state):
    params = cfg["stage_6_agora_characterization"]
    state["agora_characterization"] = {
        "fmin_hz": float(params["fmin_hz"]),
        "fmax_hz": float(params["fmax_hz"]),
        "vgmin_mps": float(params["vgmin_mps"]),
        "vgmax_mps": float(params["vgmax_mps"]),
        "vpmin_mps": float(params["vpmin_mps"]),
        "vpmax_mps": float(params["vpmax_mps"]),
        "lvi": int(params["lvi"]),
        "niter": int(params["niter"]),
        "nt": int(params["nt"]),
        "numcurv": int(params["numcurv"]),
        "nummod": int(params["nummod"]),
        "amcut": float(params["amcut"]),
        "shall_ms": float(params["shall_ms"]),
    }
    return state


def build_agora_aligned_fk_model(gather, dt_ms, dx_m, char_cfg, fx_cfg):
    ntraces, nsamples = gather.shape
    dt_sec = dt_ms / 1000.0
    freqs = np.fft.fftfreq(nsamples, d=dt_sec)
    wavenumbers = np.fft.fftfreq(ntraces, d=dx_m)
    freq_abs = np.abs(freqs)
    wavenumber_abs = np.abs(wavenumbers)

    freq_mask = cosine_taper_mask(freq_abs, char_cfg["fmin_hz"], char_cfg["fmax_hz"], fx_cfg["fk_taper_fraction"])
    vg_mask = np.zeros((ntraces, nsamples), dtype=np.float32)

    for ik, kval in enumerate(wavenumber_abs):
        if kval < 1e-9:
            continue
        apparent_velocity = freq_abs / kval
        vg_mask[ik] = cosine_taper_mask(
            apparent_velocity,
            char_cfg["vgmin_mps"],
            char_cfg["vgmax_mps"],
            fx_cfg["fk_taper_fraction"],
        )

    fk_mask = vg_mask * freq_mask[None, :]
    if fx_cfg["preserve_below_fmin"]:
        fk_mask[:, freq_abs < char_cfg["fmin_hz"]] = 0.0

    spectrum = np.fft.fft2(gather)
    removed = np.fft.ifft2(spectrum * fk_mask).real.astype(np.float32)
    clean = gather - removed

    if fx_cfg["backscatter_cleanup_enabled"]:
        backscatter_scale = 1.0 - min(max(fx_cfg["flexvel"], 0.0), 1.0) * 0.15
        removed = removed * backscatter_scale
        clean = gather - removed

    return removed.astype(np.float32), clean.astype(np.float32), fk_mask.astype(np.float32)


def stage_7_fx_modeling_backscatter_cleanup(cfg, state):
    removed, clean, fk_mask = build_agora_aligned_fk_model(
        state["gather_process"],
        dt_ms=state["dt_process_ms"],
        dx_m=state["dx_m"],
        char_cfg=state["agora_characterization"],
        fx_cfg=cfg["stage_7_fx_modeling_backscatter_cleanup"],
    )
    state["agora_removed"] = removed
    state["agora_clean"] = clean
    state["agora_fk_mask"] = fk_mask
    return state


def stage_8_qc_and_tuning(cfg, state, output_dir):
    params = cfg["stage_8_qc_and_tuning"]
    twt_ms = state["twt_process_ms"]
    offsets_km = state["offsets_km"]
    dt_ms = state["dt_process_ms"]

    input_agc = agc_per_trace(state["gather_process"], dt_ms=dt_ms, wagc_sec=params["qc_agc_window_sec"])
    removed_agc = agc_per_trace(state["agora_removed"], dt_ms=dt_ms, wagc_sec=params["qc_agc_window_sec"])
    clean_agc = agc_per_trace(state["agora_clean"], dt_ms=dt_ms, wagc_sec=params["qc_agc_window_sec"])

    fk_input_log, freqs_fk, _ = compute_fk_spectrum(state["gather_process"], dt_ms=dt_ms, dx_m=state["dx_m"])
    fk_removed_log, _, _ = compute_fk_spectrum(state["agora_removed"], dt_ms=dt_ms, dx_m=state["dx_m"])
    fk_clean_log, _, _ = compute_fk_spectrum(state["agora_clean"], dt_ms=dt_ms, dx_m=state["dx_m"])
    fk_input_lin, _, _ = compute_fk_magnitude(state["gather_process"], dt_ms=dt_ms, dx_m=state["dx_m"])
    fk_removed_lin, _, _ = compute_fk_magnitude(state["agora_removed"], dt_ms=dt_ms, dx_m=state["dx_m"])
    fk_clean_lin, _, _ = compute_fk_magnitude(state["agora_clean"], dt_ms=dt_ms, dx_m=state["dx_m"])

    freq_positive = freqs_fk >= 0.0
    log_stack = np.concatenate(
        [
            fk_input_log[:, freq_positive].ravel(),
            fk_removed_log[:, freq_positive].ravel(),
            fk_clean_log[:, freq_positive].ravel(),
        ]
    )
    lin_stack = np.concatenate(
        [
            fk_input_lin[:, freq_positive].ravel(),
            fk_removed_lin[:, freq_positive].ravel(),
            fk_clean_lin[:, freq_positive].ravel(),
        ]
    )
    shared_log_vmin = float(np.percentile(log_stack, 5.0))
    shared_log_vmax = float(np.percentile(log_stack, 99.5))
    shared_lin_vmin = float(np.percentile(lin_stack, 5.0))
    shared_lin_vmax = float(np.percentile(lin_stack, 99.5))

    np.save(os.path.join(output_dir, "stage_08_input_process.npy"), state["gather_process"])
    np.save(os.path.join(output_dir, "stage_08_removed_agora.npy"), state["agora_removed"])
    np.save(os.path.join(output_dir, "stage_08_clean_agora.npy"), state["agora_clean"])
    np.save(os.path.join(output_dir, "stage_08_fk_mask.npy"), state["agora_fk_mask"])
    np.save(os.path.join(output_dir, "stage_08_offsets_m.npy"), state["offsets_m"])

    # Stage 1 visualizations: raw gather vs receiver-only gather.
    raw_offsets_km = build_offsets_km(state["gather_raw"].shape[0], d3_km=0.025, o3_km=-3.55)
    raw_agc = agc_per_trace(state["gather_raw"], dt_ms=float(np.median(np.diff(state["twt_ms"]))), wagc_sec=params["qc_agc_window_sec"])
    receiver_agc = agc_per_trace(state["gather_receiver"], dt_ms=float(np.median(np.diff(state["twt_ms"]))), wagc_sec=params["qc_agc_window_sec"])
    save_two_panel(
        raw_agc,
        receiver_agc,
        state["twt_ms"],
        raw_offsets_km,
        os.path.join(output_dir, "stage_1_raw_vs_receiver_only.png"),
        "Stage 1: Raw FFID 231 vs Receiver-Only Gather",
        "Raw Gather",
        "Receiver-Only Gather",
        right_offsets_km=offsets_km,
    )

    # Stage 2 visualizations: geometry map and offset QC.
    save_geometry_plot(
        state["geometry"],
        os.path.join(output_dir, "stage_2_geometry_map.png"),
        "Stage 2: Source-Receiver Geometry for FFID 231",
    )
    save_offset_qc_plot(
        state["offsets_m"],
        os.path.join(output_dir, "stage_2_signed_offsets.png"),
        "Stage 2: Signed Offset QC",
    )

    # Stage 3 visualizations: preclean before/after.
    save_two_panel(
        receiver_agc,
        agc_per_trace(state["gather_preclean"], dt_ms=float(np.median(np.diff(state["twt_ms"]))), wagc_sec=params["qc_agc_window_sec"]),
        state["twt_ms"],
        offsets_km,
        os.path.join(output_dir, "stage_3_preclean_before_after.png"),
        "Stage 3: Preclean Before vs After",
        "Receiver Input",
        "After Preclean",
    )

    # Stage 4 visualizations: protection mask and protected gather.
    save_mask_overlay(
        state["first_break_protection_mask"],
        state["twt_ms"],
        offsets_km,
        os.path.join(output_dir, "stage_4_first_break_protection_mask.png"),
        "Stage 4: First-Break Protection Mask",
    )
    save_two_panel(
        agc_per_trace(state["gather_preclean"], dt_ms=float(np.median(np.diff(state["twt_ms"]))), wagc_sec=params["qc_agc_window_sec"]),
        agc_per_trace(state["gather_protected"], dt_ms=float(np.median(np.diff(state["twt_ms"]))), wagc_sec=params["qc_agc_window_sec"]),
        state["twt_ms"],
        offsets_km,
        os.path.join(output_dir, "stage_4_preclean_vs_protected.png"),
        "Stage 4: Before vs After First-Break Protection",
        "Preclean Gather",
        "Protected Gather",
    )

    # Stage 5 visualizations: filtered 2 ms vs process gather.
    if "gather_filtered" in state:
        save_two_panel(
            agc_per_trace(state["gather_filtered"], dt_ms=float(np.median(np.diff(state["twt_ms"]))), wagc_sec=params["qc_agc_window_sec"]),
            input_agc,
            state["twt_ms"],
            offsets_km,
            os.path.join(output_dir, "stage_5_filtered_vs_resampled.png"),
            "Stage 5: Band-Limited 2 ms vs Process Gather 4 ms",
            "Filtered 2 ms",
            "Resampled 4 ms",
            right_twt_ms=twt_ms,
        )

    # Stage 6 visualization: characterization window from config.
    save_characterization_plot(
        state["agora_characterization"],
        os.path.join(output_dir, "stage_6_agora_characterization.png"),
        "Stage 6: AGORA Characterization Window",
    )

    # Stage 7 visualization: physical-domain input, removed, clean.
    save_three_panel(
        state["gather_process"],
        state["agora_removed"],
        state["agora_clean"],
        twt_ms,
        offsets_km,
        os.path.join(output_dir, "stage_7_modeling_removed_clean.png"),
        "Stage 7: AGORA Modeling Result in Physical Amplitude",
    )

    if params["save_input_clean_removed_panels"]:
        save_three_panel(
            input_agc,
            removed_agc,
            clean_agc,
            twt_ms,
            offsets_km,
            os.path.join(output_dir, "stage_08_agora_final_panels.png"),
            "FFID 231 AGORA Final Workflow: Input vs Removed vs Clean",
        )
        save_gather(input_agc, twt_ms, offsets_km, os.path.join(output_dir, "stage_08_input_agc.png"), "FFID 231 Input + AGC")
        save_gather(removed_agc, twt_ms, offsets_km, os.path.join(output_dir, "stage_08_removed_agc.png"), "FFID 231 Removed Ground-Roll + AGC")
        save_gather(clean_agc, twt_ms, offsets_km, os.path.join(output_dir, "stage_08_clean_agc.png"), "FFID 231 Clean Output + AGC")
        save_corresponding_fk_panels(
            input_agc,
            removed_agc,
            clean_agc,
            twt_ms=twt_ms,
            offsets_km=offsets_km,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_corresponding_fk_panels.png"),
            title="FFID 231 Input / Removed / Clean with Corresponding F-K Spectra",
        )
        save_su_style_xt_fk_pair(
            input_agc,
            state["gather_process"],
            twt_ms=twt_ms,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_input_su_style_xt_fk.png"),
            gather_title="Input Gather",
            fk_title="Input F-K Spectrum",
            fk_mode="log_power",
            fk_vmin=shared_log_vmin,
            fk_vmax=shared_log_vmax,
        )
        save_su_style_xt_fk_pair(
            removed_agc,
            state["agora_removed"],
            twt_ms=twt_ms,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_removed_su_style_xt_fk.png"),
            gather_title="Removed Ground-Roll",
            fk_title="Removed F-K Spectrum",
            fk_mode="log_power",
            fk_vmin=shared_log_vmin,
            fk_vmax=shared_log_vmax,
        )
        save_su_style_xt_fk_pair(
            clean_agc,
            state["agora_clean"],
            twt_ms=twt_ms,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_clean_su_style_xt_fk.png"),
            gather_title="Clean Gather",
            fk_title="Clean F-K Spectrum",
            fk_mode="log_power",
            fk_vmin=shared_log_vmin,
            fk_vmax=shared_log_vmax,
        )
        save_su_style_xt_fk_pair(
            input_agc,
            state["gather_process"],
            twt_ms=twt_ms,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_input_su_style_xt_fk_linear.png"),
            gather_title="Input Gather",
            fk_title="Input F-K Spectrum (Linear)",
            fk_mode="linear_magnitude",
            fk_vmin=shared_lin_vmin,
            fk_vmax=shared_lin_vmax,
        )
        save_su_style_xt_fk_pair(
            removed_agc,
            state["agora_removed"],
            twt_ms=twt_ms,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_removed_su_style_xt_fk_linear.png"),
            gather_title="Removed Ground-Roll",
            fk_title="Removed F-K Spectrum (Linear)",
            fk_mode="linear_magnitude",
            fk_vmin=shared_lin_vmin,
            fk_vmax=shared_lin_vmax,
        )
        save_su_style_xt_fk_pair(
            clean_agc,
            state["agora_clean"],
            twt_ms=twt_ms,
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_clean_su_style_xt_fk_linear.png"),
            gather_title="Clean Gather",
            fk_title="Clean F-K Spectrum (Linear)",
            fk_mode="linear_magnitude",
            fk_vmin=shared_lin_vmin,
            fk_vmax=shared_lin_vmax,
        )

    if params["save_fk_plots"]:
        save_fk_plot(
            state["gather_process"],
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_fk_before.png"),
            title="FFID 231 F-K Before AGORA Final",
        )
        save_fk_plot(
            state["agora_clean"],
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_fk_after.png"),
            title="FFID 231 F-K After AGORA Final",
        )

    if params["save_fk_mask_plot"]:
        save_mask_plot(
            state["agora_fk_mask"],
            dt_ms=dt_ms,
            dx_m=state["dx_m"],
            out_path=os.path.join(output_dir, "stage_08_fk_mask.png"),
            title="FFID 231 AGORA Final FK Mask",
        )

    summary = {
        "ffid": int(state["ffid"]),
        "workflow_type": "AGORA-aligned 8-stage 2D shot-domain pipeline",
        "stage_1": {
            "mode": cfg["stage_1_input_gather_grouping"]["mode"],
            "one": cfg["stage_1_input_gather_grouping"]["one"],
            "raw_trace_count": int(state["gather_raw"].shape[0]),
            "receiver_trace_count": int(state["gather_receiver"].shape[0]),
            "removed_nonreceiver_traces": int(np.sum(~state["valid_mask"])),
        },
        "stage_2": state["geometry_qc"],
        "stage_3": cfg["stage_3_preclean"],
        "stage_4": cfg["stage_4_first_break_protection"],
        "stage_5": cfg["stage_5_bandlimit_resample"],
        "stage_6": state["agora_characterization"],
        "stage_7": cfg["stage_7_fx_modeling_backscatter_cleanup"],
        "stage_8": cfg["stage_8_qc_and_tuning"],
        "output_metrics": {
            "input_rms": float(np.sqrt(np.mean(state["gather_process"] ** 2))),
            "removed_rms": float(np.sqrt(np.mean(state["agora_removed"] ** 2))),
            "clean_rms": float(np.sqrt(np.mean(state["agora_clean"] ** 2))),
            "removed_energy_ratio": float(np.linalg.norm(state["agora_removed"]) / max(np.linalg.norm(state["gather_process"]), 1e-12)),
            "shared_fk_log_scale": {"vmin": shared_log_vmin, "vmax": shared_log_vmax},
            "shared_fk_linear_scale": {"vmin": shared_lin_vmin, "vmax": shared_lin_vmax},
        },
    }

    if params["save_auxiliary_tf_reference"]:
        ref_cfg = params["auxiliary_tf_reference"]
        auxiliary_noise, auxiliary_signal = stft_noise_separation(
            state["gather_process"],
            fs_hz=state["fs_process_hz"],
            nperseg=ref_cfg["nperseg"],
            noverlap=ref_cfg["noverlap"],
            pclip=ref_cfg["pclip"],
            freq_limit_hz=ref_cfg["freq_limit_hz"],
        )
        np.save(os.path.join(output_dir, "stage_08_auxiliary_tf_noise.npy"), auxiliary_noise)
        np.save(os.path.join(output_dir, "stage_08_auxiliary_tf_signal.npy"), auxiliary_signal)
        summary["auxiliary_tf_reference"] = {
            "signal_correlation": float(np.corrcoef(auxiliary_signal.ravel(), state["agora_clean"].ravel())[0, 1]),
            "noise_correlation": float(np.corrcoef(auxiliary_noise.ravel(), state["agora_removed"].ravel())[0, 1]),
            "signal_rmse": float(np.sqrt(np.mean((auxiliary_signal - state["agora_clean"]) ** 2))),
            "noise_rmse": float(np.sqrt(np.mean((auxiliary_noise - state["agora_removed"]) ** 2))),
            "auxiliary_removed_energy_ratio": float(np.linalg.norm(auxiliary_noise) / max(np.linalg.norm(state["gather_process"]), 1e-12)),
        }

    if params["save_stage_summary_json"]:
        with open(os.path.join(output_dir, "stage_08_agora_final_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def main():
    cfg = load_config(CONFIG_PATH)
    output_dir = cfg["input"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    state = stage_1_input_gather_grouping(cfg)
    state = stage_2_geometry_header_qc(cfg, state)
    state = stage_3_preclean(cfg, state)
    state = stage_4_first_break_protection(cfg, state)
    state = stage_5_bandlimit_resample(cfg, state)
    state = stage_6_agora_characterization(cfg, state)
    state = stage_7_fx_modeling_backscatter_cleanup(cfg, state)
    summary = stage_8_qc_and_tuning(cfg, state, output_dir)

    print("AGORA final workflow complete")
    print("FFID                 :", state["ffid"])
    print("Output directory     :", output_dir)
    print("Receiver traces kept :", state["gather_receiver"].shape[0])
    print("DX median (m)        :", state["dx_m"])
    print("Removed energy ratio :", summary["output_metrics"]["removed_energy_ratio"])
    if "auxiliary_tf_reference" in summary:
        print("Signal correlation   :", summary["auxiliary_tf_reference"]["signal_correlation"])
        print("Noise correlation    :", summary["auxiliary_tf_reference"]["noise_correlation"])


if __name__ == "__main__":
    main()
