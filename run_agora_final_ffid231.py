from pathlib import Path

from agora_final_ffid231_pipeline import (
    load_config,
    stage_1_input_gather_grouping,
    stage_2_geometry_header_qc,
    stage_3_preclean,
    stage_4_first_break_protection,
    stage_5_bandlimit_resample,
    stage_6_agora_characterization,
    stage_7_fx_modeling_backscatter_cleanup,
    stage_8_qc_and_tuning,
)

SUBPROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SUBPROJECT_DIR / "config" / "agora_final_ffid231_config.json"


def resolve_config_paths(cfg, base_dir: Path):
    def resolve_rel(path_str: str) -> str:
        if path_str is None:
            return None
        return str((base_dir / path_str).resolve())

    for key, value in list(cfg["input"].items()):
        if key.endswith("_path") or key == "output_dir":
            cfg["input"][key] = resolve_rel(value)
    return cfg


def main():
    cfg = load_config(CONFIG_PATH)
    cfg = resolve_config_paths(cfg, SUBPROJECT_DIR)

    output_dir = Path(cfg["input"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    state = stage_1_input_gather_grouping(cfg)
    state = stage_2_geometry_header_qc(cfg, state)
    state = stage_3_preclean(cfg, state)
    state = stage_4_first_break_protection(cfg, state)
    state = stage_5_bandlimit_resample(cfg, state)
    state = stage_6_agora_characterization(cfg, state)
    state = stage_7_fx_modeling_backscatter_cleanup(cfg, state)
    summary = stage_8_qc_and_tuning(cfg, state, str(output_dir))

    print("Subproject AGORA final workflow complete")
    print("Config path          :", CONFIG_PATH)
    print("Output directory     :", output_dir)
    print("Removed energy ratio :", summary["output_metrics"]["removed_energy_ratio"])


if __name__ == "__main__":
    main()
