import importlib.util
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "2D_Land_vibro_data_2ms"
NUMPY_DIR = REPO_ROOT / "NUMPY"

NXY_FILE = NUMPY_DIR / "Line_001.npy"
TWT_FILE = NUMPY_DIR / "Line_001_twt.npy"
SPS_FILE = DATA_DIR / "Line_001.SPS"
RPS_FILE = DATA_DIR / "Line_001.RPS"
XPS_FILE = DATA_DIR / "Line_001.XPS"

AGORA_FK_PATH = Path(r"C:\Users\IDstar\Downloads\agora_fk_transform.py")
AGORA_PREPROCESS_PATH = Path(r"C:\Users\IDstar\Downloads\run_agora_realdata_preprocess.py")

TARGET_FFID = 231
FFID_FIRST = 231
NTRACES_PER_SHOT = 284
DISPLAY_AGC_WINDOW_MS = 400.0
OUTPUT_DIR = NUMPY_DIR / f"agora_adapted_ffid_{TARGET_FFID}"


def load_external_module(module_path: Path, module_name: str):
    if not module_path.exists():
        raise FileNotFoundError(f"External module not found: {module_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_sps_or_rps(path: Path):
    records = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] not in {"S", "R"}:
                continue

            point = int(line[17:25].strip())
            point_index = line[25:26].strip() or "1"
            easting = float(line[46:55].strip())
            northing = float(line[55:65].strip())
            elevation = float(line[65:71].strip())

            records[(point, point_index)] = {
                "point": point,
                "point_index": point_index,
                "x": easting,
                "y": northing,
                "elev": elevation,
            }
    return records


def parse_xps(path: Path):
    records = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("X"):
                continue

            records.append(
                {
                    "ffid": int(line[7:11].strip()),
                    "ffid_inc": int(line[11:12].strip()),
                    "instrument": line[12:13].strip(),
                    "src_point": int(line[29:37].strip()),
                    "src_index": line[37:38].strip() or "1",
                    "from_channel": int(line[38:42].strip()),
                    "to_channel": int(line[42:46].strip()),
                    "channel_inc": int(line[46:47].strip()),
                    "from_receiver": int(line[63:71].strip()),
                    "to_receiver": int(line[71:79].strip()),
                    "receiver_index": line[79:80].strip() or "1",
                }
            )
    return records


def cosine_taper(n, frac):
    frac = float(np.clip(frac, 0.0, 0.5))
    if n <= 1 or frac <= 0.0:
        return np.ones(n, dtype=np.float32)

    nt = max(1, int(round(n * frac)))
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, nt, dtype=np.float64)))
    win = np.ones(n, dtype=np.float32)
    win[:nt] = ramp
    win[-nt:] = ramp[::-1]
    return win


def agc_per_trace(data: np.ndarray, dt_ms: float, window_ms: float) -> np.ndarray:
    ns = max(1, int(round(window_ms / dt_ms)))
    if ns % 2 == 0:
        ns += 1

    kernel = np.ones(ns, dtype=np.float32) / ns
    out = np.empty_like(data, dtype=np.float32)

    for i, trace in enumerate(data):
        env = np.abs(trace).astype(np.float32)
        smooth = np.convolve(env, kernel, mode="same")
        out[i] = trace / np.maximum(smooth, 1e-6)

    return out


def get_clip(data: np.ndarray, pct: float = 99.0):
    return float(np.percentile(np.abs(data), pct))


def plot_gather(ax, data, offsets_km, time_s, title, clip_pct=99.0):
    clip = get_clip(data, clip_pct)
    extent = [
        float(offsets_km[0]),
        float(offsets_km[-1]),
        float(time_s[-1]),
        float(time_s[0]),
    ]
    ax.imshow(
        data.T,
        cmap="gray",
        aspect="auto",
        extent=extent,
        vmin=-clip,
        vmax=clip,
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.set_xlabel("Offset (km)")
    ax.set_ylabel("Time (s)")


def load_shot_from_flat_npy(ffid: int):
    data = np.load(NXY_FILE)
    twt_ms = np.load(TWT_FILE).astype(np.float32)

    if data.ndim != 2:
        raise ValueError(f"Expected 2D Line_001.npy, got shape {data.shape}")

    shot_index = ffid - FFID_FIRST
    if shot_index < 0:
        raise ValueError(f"FFID {ffid} is below first FFID {FFID_FIRST}")

    if data.shape[0] % NTRACES_PER_SHOT != 0:
        raise ValueError("Line_001.npy does not reshape cleanly into shot gathers")

    gathers = data.reshape((-1, NTRACES_PER_SHOT, data.shape[1]))
    if shot_index >= gathers.shape[0]:
        raise ValueError(f"FFID {ffid} out of range for Line_001.npy")

    return gathers[shot_index].astype(np.float32), twt_ms


def compute_geometry_for_ffid(ffid: int, sps, rps, xps_records):
    xps = next((row for row in xps_records if row["ffid"] == ffid), None)
    if xps is None:
        raise ValueError(f"FFID {ffid} not found in XPS")

    src_key = (xps["src_point"], xps["src_index"])
    if src_key not in sps:
        raise KeyError(f"Source point {src_key} not found in SPS")

    source = sps[src_key]
    channel_count = ((xps["to_channel"] - xps["from_channel"]) // xps["channel_inc"]) + 1
    receiver_points = list(
        range(
            xps["from_receiver"],
            xps["to_receiver"] + xps["channel_inc"],
            xps["channel_inc"],
        )
    )
    receiver_keys = [(point, xps["receiver_index"]) for point in receiver_points]

    receivers = []
    missing = []
    for key in receiver_keys:
        if key in rps:
            receivers.append(rps[key])
        else:
            missing.append(key)

    if missing:
        raise KeyError(f"Missing receiver points in RPS: {missing[:5]}")

    receiver_xy = np.array([[row["x"], row["y"]] for row in receivers], dtype=np.float64)
    source_xy = np.array([source["x"], source["y"]], dtype=np.float64)

    line_vec = receiver_xy[-1] - receiver_xy[0]
    line_norm = np.linalg.norm(line_vec)
    if line_norm == 0:
        raise ValueError("Receiver geometry has zero line length")
    line_dir = line_vec / line_norm

    projected = receiver_xy @ line_dir
    source_proj = float(source_xy @ line_dir)
    signed_offsets_m = projected - source_proj

    receiver_spacing_m = np.diff(projected)
    receiver_spacing_abs_m = np.abs(receiver_spacing_m)

    return {
        "xps": xps,
        "source": source,
        "receivers": receivers,
        "signed_offsets_m": signed_offsets_m.astype(np.float32),
        "receiver_spacing_median": float(np.median(receiver_spacing_abs_m)),
        "receiver_spacing_mean": float(np.mean(receiver_spacing_abs_m)),
        "receiver_spacing_min": float(np.min(receiver_spacing_abs_m)),
        "receiver_spacing_max": float(np.max(receiver_spacing_abs_m)),
        "receiver_spacing_std": float(np.std(receiver_spacing_abs_m)),
        "channel_count": channel_count,
        "receiver_count": len(receivers),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    agora_fk_module = load_external_module(AGORA_FK_PATH, "agora_fk_external")
    AGORAProcessor = agora_fk_module.AGORAProcessor

    sps = parse_sps_or_rps(SPS_FILE)
    rps = parse_sps_or_rps(RPS_FILE)
    xps_records = parse_xps(XPS_FILE)

    shot_raw, twt_ms = load_shot_from_flat_npy(TARGET_FFID)
    geom = compute_geometry_for_ffid(TARGET_FFID, sps, rps, xps_records)

    if shot_raw.shape[0] < geom["channel_count"]:
        raise ValueError(
            f"Shot has only {shot_raw.shape[0]} traces, but geometry expects {geom['channel_count']}"
        )

    n_nonreceiver = shot_raw.shape[0] - geom["channel_count"]
    receiver_only = shot_raw[n_nonreceiver:, :]

    dt_sec = float(np.median(np.diff(twt_ms)) / 1000.0)
    dt_ms = dt_sec * 1000.0
    dx_m = geom["receiver_spacing_median"]

    processor = AGORAProcessor(
        dt=dt_sec,
        dx=dx_m,
        verbose=False,
        spatial_taper_frac=0.05,
        pad_traces_frac=0.50,
        pad_to_pow2=True,
    )

    clean, metadata = processor.process(
        receiver_only,
        vgmin=400.0,
        vgmax=1500.0,
        fmin=3.0,
        fmax=25.0,
        taper_width=0.20,
        freq_taper_frac=0.50,
        preserve_below_fmin=True,
        amplitude_preserve=False,
    )
    removed = receiver_only - clean

    offsets_km = geom["signed_offsets_m"] / 1000.0
    time_s = twt_ms / 1000.0

    display_before = agc_per_trace(receiver_only, dt_ms=dt_ms, window_ms=DISPLAY_AGC_WINDOW_MS)
    display_after = agc_per_trace(clean, dt_ms=dt_ms, window_ms=DISPLAY_AGC_WINDOW_MS)
    display_removed = agc_per_trace(removed, dt_ms=dt_ms, window_ms=DISPLAY_AGC_WINDOW_MS)

    fig, axes = plt.subplots(1, 3, figsize=(15, 8), constrained_layout=True)
    plot_gather(axes[0], display_before, offsets_km, time_s, f"FFID {TARGET_FFID} Input + AGC", 99.0)
    plot_gather(axes[1], display_after, offsets_km, time_s, f"FFID {TARGET_FFID} AGORA Clean + AGC", 99.0)
    plot_gather(axes[2], display_removed, offsets_km, time_s, f"FFID {TARGET_FFID} Removed + AGC", 99.0)
    fig.savefig(OUTPUT_DIR / f"ffid_{TARGET_FFID}_agora_external_panels.png", dpi=150)
    plt.close(fig)

    for name, panel in (
        ("input", display_before),
        ("clean", display_after),
        ("removed", display_removed),
    ):
        fig, ax = plt.subplots(figsize=(5.5, 8), constrained_layout=True)
        plot_gather(ax, panel, offsets_km, time_s, f"FFID {TARGET_FFID} {name.title()} + AGC", 99.0)
        fig.savefig(OUTPUT_DIR / f"ffid_{TARGET_FFID}_{name}_agc.png", dpi=150)
        plt.close(fig)

    np.save(OUTPUT_DIR / f"ffid_{TARGET_FFID}_receiver_only.npy", receiver_only)
    np.save(OUTPUT_DIR / f"ffid_{TARGET_FFID}_agora_clean.npy", clean)
    np.save(OUTPUT_DIR / f"ffid_{TARGET_FFID}_agora_removed.npy", removed)
    np.save(OUTPUT_DIR / f"ffid_{TARGET_FFID}_signed_offsets_m.npy", geom["signed_offsets_m"])

    report = {
        "ffid": TARGET_FFID,
        "possible_to_apply": True,
        "npy_input": str(NXY_FILE),
        "twt_input": str(TWT_FILE),
        "external_scripts": {
            "agora_fk_transform": str(AGORA_FK_PATH),
            "run_agora_realdata_preprocess": str(AGORA_PREPROCESS_PATH),
        },
        "input_shape_raw_shot": list(shot_raw.shape),
        "input_shape_receiver_only": list(receiver_only.shape),
        "non_receiver_traces_removed": int(n_nonreceiver),
        "dt_ms": dt_ms,
        "dx_used_m": dx_m,
        "geometry": {
            "source_point": geom["xps"]["src_point"],
            "receiver_from": geom["xps"]["from_receiver"],
            "receiver_to": geom["xps"]["to_receiver"],
            "channel_count_from_xps": geom["channel_count"],
            "receiver_count_loaded": geom["receiver_count"],
            "receiver_spacing_median_m": geom["receiver_spacing_median"],
            "receiver_spacing_mean_m": geom["receiver_spacing_mean"],
            "receiver_spacing_min_m": geom["receiver_spacing_min"],
            "receiver_spacing_max_m": geom["receiver_spacing_max"],
            "receiver_spacing_std_m": geom["receiver_spacing_std"],
            "offset_min_m": float(np.min(geom["signed_offsets_m"])),
            "offset_max_m": float(np.max(geom["signed_offsets_m"])),
        },
        "adaptation_notes": [
            "AGORA FK script expects a 2D gather shaped (ntraces, nsamples); Line_001 receiver-only shot matches this.",
            "DT was adapted from 1.0 ms in the external real-data script to 2.0 ms from Line_001_twt.npy.",
            "DX was not hard-coded; it was estimated from RPS/XPS receiver geometry for the selected FFID.",
            "The flat Line_001.npy includes 284 traces per shot, but XPS maps only 282 receiver channels, so the first 2 non-receiver traces are dropped before AGORA.",
            "This AGORA FK implementation assumes near-regular receiver spacing, which is acceptable here because receiver spacing is approximately 25 m with low variation.",
            "SPS source spacing is not perfectly constant across all shots, but that does not block single-shot FK AGORA on the receiver axis.",
        ],
        "agora_parameters": {
            "vgmin_mps": 400.0,
            "vgmax_mps": 1500.0,
            "fmin_hz": 3.0,
            "fmax_hz": 25.0,
            "taper_width": 0.20,
            "freq_taper_frac": 0.50,
            "preserve_below_fmin": True,
            "amplitude_preserve": False,
        },
        "output_rms": float(metadata["output_rms"]),
        "input_rms": float(metadata["input_rms"]),
    }

    with open(OUTPUT_DIR / f"ffid_{TARGET_FFID}_agora_adaptation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nAGORA adaptation complete.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
