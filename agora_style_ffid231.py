import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ibm_to_ieee32(trace_data):
    raw = np.frombuffer(trace_data, dtype=">u4")
    if raw.size == 0:
        return np.array([], dtype=np.float32)

    sign = np.where((raw >> 31) & 0x1, -1.0, 1.0)
    exponent = ((raw >> 24) & 0x7F).astype(np.int32) - 64
    fraction = (raw & 0x00FFFFFF).astype(np.float64) / float(0x01000000)
    samples = sign * fraction * np.power(16.0, exponent)
    samples[raw == 0] = 0.0
    return samples.astype(np.float32)


def read_ffid_with_tracf(
    ffid=231,
    segy_path=r"./2D_Land_vibro_data_2ms/Line_001.sgy",
    twt_path="./NUMPY/Line_001_twt.npy",
):
    twt = np.load(twt_path)

    with open(segy_path, "rb") as f:
        f.seek(3200)
        binhead = f.read(400)

    ns = int.from_bytes(binhead[20:22], byteorder="big", signed=False)
    sample_format = int.from_bytes(binhead[24:26], byteorder="big", signed=False)
    if sample_format != 1:
        raise ValueError("This script expects IBM float SEG-Y data (sample format code 1).")

    trace_size = 240 + ns * 4
    ntraces = (os.path.getsize(segy_path) - 3600) // trace_size

    traces = []
    tracf_values = []
    with open(segy_path, "rb") as f:
        f.seek(3600)
        for _ in range(ntraces):
            trace_header = f.read(240)
            current_ffid = int.from_bytes(trace_header[8:12], byteorder="big", signed=True)
            tracf = int.from_bytes(trace_header[12:16], byteorder="big", signed=True)
            trace_data = f.read(ns * 4)

            if current_ffid != ffid:
                continue

            traces.append(ibm_to_ieee32(trace_data))
            tracf_values.append(tracf)

    if not traces:
        raise ValueError(f"FFID {ffid} not found")

    return np.vstack(traces), np.array(tracf_values, dtype=np.int32), twt


def demean_per_trace(gather):
    return gather - np.mean(gather, axis=1, keepdims=True)


def agc_per_trace(gather, dt_ms, wagc_sec=0.2, eps=1e-6):
    half_window = max(1, int((wagc_sec * 1000.0 / dt_ms) / 2))
    kernel = np.ones(2 * half_window + 1, dtype=np.float32)
    kernel /= kernel.sum()

    output = np.zeros_like(gather, dtype=np.float32)
    for i, trace in enumerate(gather):
        energy = trace.astype(np.float32) ** 2
        smooth_energy = np.convolve(energy, kernel, mode="same")
        rms = np.sqrt(smooth_energy + eps)
        output[i] = trace / rms
    return output


def fft_bandpass(gather, dt_ms, f1, f2, f3, f4):
    dt = dt_ms / 1000.0
    nsamples = gather.shape[1]
    freqs = np.fft.rfftfreq(nsamples, d=dt)

    mask = np.zeros_like(freqs)
    if f2 > f1:
        rising = (freqs >= f1) & (freqs < f2)
        mask[rising] = (freqs[rising] - f1) / (f2 - f1)

    mask[(freqs >= f2) & (freqs <= f3)] = 1.0

    if f4 > f3:
        falling = (freqs > f3) & (freqs <= f4)
        mask[falling] = (f4 - freqs[falling]) / (f4 - f3)

    spectrum = np.fft.rfft(gather, axis=1)
    filtered = np.fft.irfft(spectrum * mask[None, :], n=nsamples, axis=1)
    return filtered.astype(np.float32)


def moving_average_along_traces(gather, window=11):
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")

    pad = window // 2
    padded = np.pad(gather, ((pad, pad), (0, 0)), mode="edge")
    smoothed = np.zeros_like(gather, dtype=np.float32)

    for i in range(gather.shape[0]):
        smoothed[i] = np.mean(padded[i : i + window], axis=0)

    return smoothed


def build_time_taper(twt, full_energy_until_ms=800.0, fade_to_zero_ms=1400.0):
    taper = np.ones_like(twt, dtype=np.float32)
    fade = (twt > full_energy_until_ms) & (twt < fade_to_zero_ms)
    taper[twt >= fade_to_zero_ms] = 0.0
    if np.any(fade):
        taper[fade] = 1.0 - (
            (twt[fade] - full_energy_until_ms) / (fade_to_zero_ms - full_energy_until_ms)
        )
    return taper


def compute_fk_spectrum(gather, dt_ms, dx_m=25.0):
    dt = dt_ms / 1000.0
    dx = dx_m

    fk = np.fft.fftshift(np.fft.fft2(gather))
    power = np.log10(np.abs(fk) ** 2 + 1e-6)
    freqs = np.fft.fftshift(np.fft.fftfreq(gather.shape[1], d=dt))
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(gather.shape[0], d=dx))
    return power, freqs, wavenumbers


def build_groundroll_model_v1(gather, twt, dt_ms):
    """
    Simple AGORA-style approximation:
    low-frequency extraction + lateral coherence + early-time taper.
    """
    low_band = fft_bandpass(gather, dt_ms=dt_ms, f1=1.0, f2=2.0, f3=14.0, f4=18.0)
    coherent = moving_average_along_traces(low_band, window=11)
    taper = build_time_taper(twt, full_energy_until_ms=800.0, fade_to_zero_ms=1400.0)
    model = coherent * taper[None, :]
    clean = gather - model
    return model.astype(np.float32), clean.astype(np.float32)


def build_groundroll_model_v2(gather, twt, dt_ms):
    """
    Stronger AGORA-style approximation:
    wider low-frequency band + larger lateral coherence + adaptive subtraction.
    """
    low_band = fft_bandpass(gather, dt_ms=dt_ms, f1=0.5, f2=1.5, f3=18.0, f4=24.0)
    coherent = moving_average_along_traces(low_band, window=21)
    taper = build_time_taper(twt, full_energy_until_ms=1000.0, fade_to_zero_ms=1700.0)
    model = coherent * taper[None, :]

    # Adaptive subtraction weight: stronger at early times and where model dominates.
    model_abs = np.abs(model)
    gather_abs = np.abs(gather) + 1e-6
    ratio = model_abs / gather_abs
    alpha = 0.65 + 0.30 * np.clip(ratio, 0.0, 1.0)
    clean = gather - alpha * model
    return model.astype(np.float32), clean.astype(np.float32), alpha.astype(np.float32)


def save_three_panel(before, after, difference, twt, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(16, 8), squeeze=False)
    panels = [("Before", before), ("After", after), ("Removed Energy", difference)]

    for ax, (label, panel) in zip(axes[0], panels):
        vmax = np.percentile(np.abs(panel), 99.5)
        ax.imshow(
            panel.T,
            cmap="gray",
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            extent=[0, panel.shape[0] - 1, float(twt[-1]), float(twt[0])],
        )
        ax.set_title(label)
        ax.set_xlabel("Trace")
        ax.set_ylabel("TWT (ms)")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot to :", out_path)


def save_side_by_side_shot(before, after, twt, out_path, title, max_twt_ms=1600.0):
    """
    Save a focused 2-panel shot gather comparison with shared clip scale.
    """
    sample_limit = int(np.searchsorted(twt, max_twt_ms, side="right"))
    if sample_limit <= 0:
        sample_limit = before.shape[1]

    before_view = before[:, :sample_limit]
    after_view = after[:, :sample_limit]
    shared_clip = np.percentile(np.abs(np.concatenate([before_view, after_view], axis=0)), 99.3)

    fig, axes = plt.subplots(1, 2, figsize=(13, 8), squeeze=False)
    panels = [("Before", before_view), ("After", after_view)]

    for ax, (label, panel) in zip(axes[0], panels):
        ax.imshow(
            panel.T,
            cmap="gray",
            aspect="auto",
            vmin=-shared_clip,
            vmax=shared_clip,
            extent=[0, panel.shape[0] - 1, float(twt[sample_limit - 1]), float(twt[0])],
        )
        ax.set_title(label)
        ax.set_xlabel("Trace")
        ax.set_ylabel("TWT (ms)")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot to :", out_path)


def save_fk_plot(gather, dt_ms, out_path, title, dx_m=25.0):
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
    print("Saved plot to :", out_path)


def main():
    ffid = 231
    output_dir = "./NUMPY/agora_style_ffid_231"
    os.makedirs(output_dir, exist_ok=True)

    gather_raw, tracf_values, twt = read_ffid_with_tracf(ffid=ffid)
    valid_mask = tracf_values > 0
    gather_receiver = gather_raw[valid_mask]
    dt_ms = float(twt[1] - twt[0])

    gather_physical = demean_per_trace(gather_receiver)
    gather_display = agc_per_trace(gather_receiver, dt_ms=dt_ms, wagc_sec=0.2)

    model_v1, clean_v1 = build_groundroll_model_v1(gather_physical, twt, dt_ms=dt_ms)
    clean_v1_display = agc_per_trace(clean_v1, dt_ms=dt_ms, wagc_sec=0.2)
    model_v1_display = agc_per_trace(model_v1, dt_ms=dt_ms, wagc_sec=0.2)

    model_v2, clean_v2, alpha_v2 = build_groundroll_model_v2(gather_physical, twt, dt_ms=dt_ms)
    clean_v2_display = agc_per_trace(clean_v2, dt_ms=dt_ms, wagc_sec=0.2)
    model_v2_display = agc_per_trace(model_v2, dt_ms=dt_ms, wagc_sec=0.2)

    np.save(os.path.join(output_dir, "ffid_231_receiver_only.npy"), gather_receiver)
    np.save(os.path.join(output_dir, "ffid_231_physical_demeaned.npy"), gather_physical)
    np.save(os.path.join(output_dir, "ffid_231_display_agc.npy"), gather_display)
    np.save(os.path.join(output_dir, "ffid_231_groundroll_model_v1.npy"), model_v1)
    np.save(os.path.join(output_dir, "ffid_231_clean_v1.npy"), clean_v1)
    np.save(os.path.join(output_dir, "ffid_231_groundroll_model_v2.npy"), model_v2)
    np.save(os.path.join(output_dir, "ffid_231_clean_v2.npy"), clean_v2)
    np.save(os.path.join(output_dir, "ffid_231_alpha_v2.npy"), alpha_v2)

    metadata = {
        "ffid": ffid,
        "raw_trace_count": int(len(tracf_values)),
        "removed_trace_count": int(np.sum(~valid_mask)),
        "kept_trace_count": int(np.sum(valid_mask)),
        "removed_tracf_values": [int(v) for v in tracf_values[~valid_mask]],
        "dt_ms": dt_ms,
        "dx_m_assumed": 25.0,
        "agc_window_sec": 0.2,
        "groundroll_model_v1": {
            "method": "low-frequency + lateral coherence + early-time taper",
            "bandpass_hz": [1.0, 2.0, 14.0, 18.0],
            "trace_smoothing_window": 11,
            "full_energy_until_ms": 800.0,
            "fade_to_zero_ms": 1400.0,
        },
        "groundroll_model_v2": {
            "method": "wider low-frequency + stronger lateral coherence + adaptive subtraction",
            "bandpass_hz": [0.5, 1.5, 18.0, 24.0],
            "trace_smoothing_window": 21,
            "full_energy_until_ms": 1000.0,
            "fade_to_zero_ms": 1700.0,
            "adaptive_alpha_range": [0.65, 0.95],
        },
    }
    with open(os.path.join(output_dir, "ffid_231_agora_style_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    save_three_panel(
        before=gather_display,
        after=clean_v1_display,
        difference=model_v1_display,
        twt=twt,
        out_path=os.path.join(output_dir, "ffid_231_agora_v1_panels.png"),
        title="FFID 231: AGORA-style V1 Before vs After vs Removed Energy",
    )

    save_fk_plot(
        gather=gather_physical,
        dt_ms=dt_ms,
        out_path=os.path.join(output_dir, "ffid_231_fk_before.png"),
        title="FFID 231 F-K Spectrum Before Removal",
    )

    save_fk_plot(
        gather=clean_v1,
        dt_ms=dt_ms,
        out_path=os.path.join(output_dir, "ffid_231_fk_after.png"),
        title="FFID 231 F-K Spectrum After AGORA-style V1 Removal",
    )

    save_three_panel(
        before=gather_display,
        after=clean_v2_display,
        difference=model_v2_display,
        twt=twt,
        out_path=os.path.join(output_dir, "ffid_231_agora_v2_panels.png"),
        title="FFID 231: AGORA-style V2 Before vs After vs Removed Energy",
    )

    save_side_by_side_shot(
        before=gather_display,
        after=clean_v1_display,
        twt=twt,
        out_path=os.path.join(output_dir, "ffid_231_agora_v1_side_by_side.png"),
        title="FFID 231 Shot Gather: AGORA-style V1 Before vs After",
    )

    save_side_by_side_shot(
        before=gather_display,
        after=clean_v2_display,
        twt=twt,
        out_path=os.path.join(output_dir, "ffid_231_agora_v2_side_by_side.png"),
        title="FFID 231 Shot Gather: AGORA-style V2 Before vs After",
    )

    save_fk_plot(
        gather=clean_v2,
        dt_ms=dt_ms,
        out_path=os.path.join(output_dir, "ffid_231_fk_after_v2.png"),
        title="FFID 231 F-K Spectrum After AGORA-style V2 Removal",
    )

    print("FFID                 :", ffid)
    print("Raw traces           :", len(tracf_values))
    print("Receiver traces kept :", int(np.sum(valid_mask)))
    print("Removed tracf values :", tracf_values[~valid_mask].tolist())
    print("Ground-roll model V1 :", metadata["groundroll_model_v1"]["method"])
    print("Ground-roll model V2 :", metadata["groundroll_model_v2"]["method"])


if __name__ == "__main__":
    main()
