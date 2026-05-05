import json
import os

import matplotlib
import numpy as np
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agora_style_ffid231 import agc_per_trace, read_ffid_with_tracf


def shot_index_to_ffid(shot_index, ffid_start=231, ffid_end=481):
    ffid = ffid_start + int(shot_index)
    if ffid < ffid_start or ffid > ffid_end:
        raise ValueError(
            f"shot_index {shot_index} out of range for available FFID {ffid_start}..{ffid_end}"
        )
    return ffid


def build_offsets_km(ntraces, d3_km=0.025, o3_km=-3.5):
    """
    Build regular offset axis following the school10 tutorial assumption.
    """
    return o3_km + np.arange(ntraces, dtype=np.float32) * d3_km


def first_break_mute(gather, twt_ms, offsets_km, t0_s=0.1, v0_km_s=5.2):
    """
    Approximate Madagascar `mutter t0=0.1 v0=5.2`.
    Mute everything earlier than t0 + |offset|/v0.
    """
    twt_s = twt_ms / 1000.0
    muted = gather.copy().astype(np.float32)

    for i, offset_km in enumerate(offsets_km):
        mute_time_s = t0_s + abs(float(offset_km)) / v0_km_s
        muted[i, twt_s < mute_time_s] = 0.0

    return muted


def anti_alias_and_subsample(gather, fs_hz, new_dt_ms=4.0, flo=3.0, fhi=125.0, order=6):
    """
    Tutorial-inspired anti-aliasing + decimation from 2 ms to 4 ms.
    """
    nyq = 0.5 * fs_hz
    low = max(flo / nyq, 1e-6)
    high = min(fhi / nyq, 0.999)
    b, a = signal.butter(order, [low, high], btype="band")
    filtered = signal.filtfilt(b, a, gather, axis=1).astype(np.float32)

    decim = int(round(new_dt_ms / (1000.0 / fs_hz)))
    if decim < 1:
        raise ValueError("Invalid decimation factor")

    subsampled = filtered[:, ::decim]
    new_fs_hz = fs_hz / decim
    return filtered, subsampled.astype(np.float32), new_fs_hz


def stft_noise_separation(
    gather,
    fs_hz,
    nperseg=128,
    noverlap=96,
    pclip=25.0,
    freq_limit_hz=18.0,
):
    """
    Approximate the tutorial's LTFT + threshold2 workflow.

    Steps:
    - STFT trace by trace
    - keep strongest low-frequency energy (candidate ground roll)
    - inverse STFT to estimate noise
    - residual = signal
    """
    noise = np.zeros_like(gather, dtype=np.float32)

    for i, trace in enumerate(gather):
        freqs, times, Zxx = signal.stft(
            trace,
            fs=fs_hz,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )

        mag = np.abs(Zxx)
        low_band = freqs <= freq_limit_hz
        if np.any(low_band):
            threshold = np.percentile(mag[low_band], 100.0 - pclip)
        else:
            threshold = np.percentile(mag, 100.0 - pclip)

        keep = np.zeros_like(Zxx, dtype=bool)
        keep[low_band] = mag[low_band] >= threshold

        Znoise = np.where(keep, Zxx, 0.0)
        _, trace_noise = signal.istft(
            Znoise,
            fs=fs_hz,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            input_onesided=True,
            boundary=True,
        )

        if trace_noise.size < gather.shape[1]:
            padded = np.zeros(gather.shape[1], dtype=np.float32)
            padded[: trace_noise.size] = trace_noise.astype(np.float32)
            trace_noise = padded
        else:
            trace_noise = trace_noise[: gather.shape[1]].astype(np.float32)

        noise[i] = trace_noise

    signal_out = gather - noise
    return noise.astype(np.float32), signal_out.astype(np.float32)


def compute_fk_spectrum(gather, dt_ms, dx_km=0.025):
    fk = np.fft.fftshift(np.fft.fft2(gather))
    power = np.log10(np.abs(fk) ** 2 + 1e-6)
    freqs = np.fft.fftshift(np.fft.fftfreq(gather.shape[1], d=dt_ms / 1000.0))
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(gather.shape[0], d=dx_km))
    return power, freqs, wavenumbers


def save_three_panel(before, noise, signal_out, twt_ms, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(16, 8), squeeze=False)
    panels = [("Input", before), ("Ground-Roll", noise), ("Signal", signal_out)]

    for ax, (label, panel) in zip(axes[0], panels):
        vmax = np.percentile(np.abs(panel), 99.5)
        ax.imshow(
            panel.T,
            cmap="gray",
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            extent=[0, panel.shape[0] - 1, float(twt_ms[-1]), float(twt_ms[0])],
        )
        ax.set_title(label)
        ax.set_xlabel("Trace")
        ax.set_ylabel("TWT (ms)")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot to :", out_path)


def save_single_panel(panel, twt_ms, offsets_km, out_path, title):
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
    print("Saved plot to :", out_path)


def save_school10_style_panel(before, noise, signal_out, twt_ms, offsets_km, out_path, title):
    """
    Display panels with layout closer to the Madagascar tutorial:
    horizontal = Offset (km), vertical = Time (s).
    """
    twt_s = twt_ms / 1000.0
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 8.5), squeeze=False)
    panels = [("Input", before), ("Ground-Roll", noise), ("Signal", signal_out)]
    extent = [float(offsets_km[0]), float(offsets_km[-1]), float(twt_s[-1]), float(twt_s[0])]

    for ax, (label, panel) in zip(axes[0], panels):
        vmax = np.percentile(np.abs(panel), 99.5)
        ax.imshow(
            panel.T,
            cmap="gray",
            aspect="auto",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
        )
        ax.set_title(label, fontsize=14)
        ax.set_xlabel("Offset (km)")
        ax.set_ylabel("Time (s)")
        ax.set_xlim(float(offsets_km[0]), float(offsets_km[-1]))
        ax.set_ylim(float(twt_s[-1]), float(twt_s[0]))

    fig.suptitle(title, fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot to :", out_path)


def save_fk_plot(gather, dt_ms, out_path, title, dx_km=0.025):
    power, freqs, wavenumbers = compute_fk_spectrum(gather, dt_ms=dt_ms, dx_km=dx_km)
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
    ax.set_xlabel("Wavenumber (1/km)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved plot to :", out_path)


def main():
    ffid = 231
    output_dir = "./NUMPY/school10_style_ffid_231"
    os.makedirs(output_dir, exist_ok=True)

    gather_raw, tracf_values, twt_ms = read_ffid_with_tracf(ffid=ffid)
    valid_mask = tracf_values > 0
    gather_receiver = gather_raw[valid_mask].astype(np.float32)

    offsets_km = build_offsets_km(gather_receiver.shape[0], d3_km=0.025, o3_km=-3.5)
    dt_ms = float(twt_ms[1] - twt_ms[0])
    fs_hz = 1000.0 / dt_ms

    gather_muted = first_break_mute(
        gather_receiver,
        twt_ms=twt_ms,
        offsets_km=offsets_km,
        t0_s=0.1,
        v0_km_s=5.2,
    )

    gather_filtered, gather_sub, fs_sub_hz = anti_alias_and_subsample(
        gather_muted,
        fs_hz=fs_hz,
        new_dt_ms=4.0,
        flo=3.0,
        fhi=125.0,
        order=6,
    )

    twt_sub_ms = twt_ms[::2]
    noise_sub, signal_sub = stft_noise_separation(
        gather_sub,
        fs_hz=fs_sub_hz,
        nperseg=128,
        noverlap=96,
        pclip=25.0,
        freq_limit_hz=18.0,
    )

    display_input = agc_per_trace(gather_sub, dt_ms=4.0, wagc_sec=0.2)
    display_noise = agc_per_trace(noise_sub, dt_ms=4.0, wagc_sec=0.2)
    display_signal = agc_per_trace(signal_sub, dt_ms=4.0, wagc_sec=0.2)

    np.save(os.path.join(output_dir, "ffid_231_receiver_only.npy"), gather_receiver)
    np.save(os.path.join(output_dir, "ffid_231_muted.npy"), gather_muted)
    np.save(os.path.join(output_dir, "ffid_231_filtered_2ms.npy"), gather_filtered)
    np.save(os.path.join(output_dir, "ffid_231_subsampled_4ms.npy"), gather_sub)
    np.save(os.path.join(output_dir, "ffid_231_groundroll_noise_4ms.npy"), noise_sub)
    np.save(os.path.join(output_dir, "ffid_231_signal_4ms.npy"), signal_sub)
    np.save(os.path.join(output_dir, "ffid_231_display_input_agc.npy"), display_input)
    np.save(os.path.join(output_dir, "ffid_231_display_noise_agc.npy"), display_noise)
    np.save(os.path.join(output_dir, "ffid_231_display_signal_agc.npy"), display_signal)

    meta = {
        "ffid": ffid,
        "raw_trace_count": int(len(tracf_values)),
        "receiver_trace_count": int(gather_receiver.shape[0]),
        "removed_tracf_values": [int(v) for v in tracf_values[~valid_mask]],
        "regular_geometry_assumption": {
            "d2_km": 0.05,
            "d3_km": 0.025,
            "o3_km": -3.5,
        },
        "processing": {
            "first_break_mute": {"t0_s": 0.1, "v0_km_s": 5.2},
            "anti_alias_subsample": {"flo_hz": 3.0, "fhi_hz": 125.0, "output_dt_ms": 4.0},
            "time_frequency_separation": {
                "method": "STFT approximation of school10 LTFT workflow",
                "nperseg": 128,
                "noverlap": 96,
                "threshold_pclip": 25.0,
                "freq_limit_hz": 18.0,
            },
        },
    }
    with open(os.path.join(output_dir, "ffid_231_school10_style_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    save_three_panel(
        before=display_input,
        noise=display_noise,
        signal_out=display_signal,
        twt_ms=twt_sub_ms,
        out_path=os.path.join(output_dir, "ffid_231_school10_panels.png"),
        title="FFID 231: School10-style Input vs Ground-Roll vs Signal",
    )

    save_fk_plot(
        gather=gather_sub,
        dt_ms=4.0,
        out_path=os.path.join(output_dir, "ffid_231_school10_fk_input.png"),
        title="FFID 231 School10-style F-K Input",
    )

    save_fk_plot(
        gather=signal_sub,
        dt_ms=4.0,
        out_path=os.path.join(output_dir, "ffid_231_school10_fk_signal.png"),
        title="FFID 231 School10-style F-K Signal",
    )

    save_single_panel(
        panel=display_input,
        twt_ms=twt_sub_ms,
        offsets_km=offsets_km,
        out_path=os.path.join(output_dir, "ffid_231_school10_input_agc.png"),
        title="FFID 231 Input (AGC)",
    )

    save_single_panel(
        panel=display_noise,
        twt_ms=twt_sub_ms,
        offsets_km=offsets_km,
        out_path=os.path.join(output_dir, "ffid_231_school10_groundroll_agc.png"),
        title="FFID 231 Ground-Roll (AGC)",
    )

    save_single_panel(
        panel=display_signal,
        twt_ms=twt_sub_ms,
        offsets_km=offsets_km,
        out_path=os.path.join(output_dir, "ffid_231_school10_signal_agc.png"),
        title="FFID 231 Signal (AGC)",
    )

    print("FFID                 :", ffid)
    print("Receiver traces kept :", gather_receiver.shape[0])
    print("Mute                 : t0=0.1 s, v0=5.2 km/s")
    print("Subsample            : 2 ms -> 4 ms")
    print("TF separation        : STFT approximation with percentile thresholding")


if __name__ == "__main__":
    main()
