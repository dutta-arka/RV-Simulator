"""
YAML configuration file parser.
"""

from datetime import datetime
import yaml
from ..utils.helpers import parse_time_step, parse_date_list


def load_config(yaml_path):
    """Load and parse a YAML configuration file."""
    with open(yaml_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Config file '{yaml_path}' did not parse to a mapping.")
    return config


def config_to_cli_args(config):
    """Convert a parsed YAML config dict into a structured argument dictionary.

    Supports both ``simulation:`` (used in ``many_planet.yaml``) and legacy ``files:``
    keys for file/output settings.
    """
    if "star" not in config or "mass" not in config["star"]:
        raise KeyError("Config must include star.mass.")
    star_mass = float(config["star"]["mass"])

    if "planets" not in config or not isinstance(config["planets"], list):
        raise KeyError("Config must include a 'planets' list.")

    planets_list = []
    for planet in config["planets"]:
        parts = [
            float(planet["mass"]),
            float(planet["period"]),
            float(planet["eccentricity"]),
            float(planet["inclination"]),
        ]
        if "omega" in planet:
            parts.append(float(planet["omega"]))
            if "t0" in planet:
                parts.append(float(planet["t0"]))
        planets_list.append(",".join(str(p) for p in parts))
    planets_str = ";".join(planets_list)

    obs_cfg = config.get("observations", {})
    obs_times = None
    num_obs = None
    cadence = None
    if "times" in obs_cfg and obs_cfg["times"]:
        obs_times = list(obs_cfg["times"])
        # Validate ISO formatting early
        parsed_dt = parse_date_list(obs_times)
        num_obs = len(parsed_dt)
    elif "uniform" in obs_cfg and obs_cfg["uniform"]:
        uniform = obs_cfg["uniform"]
        num_obs = int(uniform["num_obs"])
        cadence = str(uniform["cadence"])
        step = parse_time_step(cadence)
        base_time = datetime.fromisoformat(str(uniform.get("start_time", "2025-02-06T00:00:00")))
        obs_times = [(base_time + i * step).isoformat() for i in range(num_obs)]

    # Support both 'simulation' and legacy 'files' sections
    if "simulation" in config and config["simulation"] is not None:
        files_cfg = dict(config["simulation"])
    elif "files" in config and config["files"] is not None:
        files_cfg = dict(config["files"])
    else:
        raise KeyError("Config must contain either a 'simulation' or 'files' section.")

    return {
        "star_mass": star_mass,
        "planets": planets_str,
        "observation_times": obs_times,
        "num_obs": num_obs,
        "cadence": cadence,
        "instrument": dict(config.get("instrument", {})),
        "simulation": files_cfg,
        "files": files_cfg,
    }
