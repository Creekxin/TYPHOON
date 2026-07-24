"""YAML configuration loader with validation."""

from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(path: str = "config/default.yaml") -> Dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    path : str
        Path to YAML file (relative to project root or absolute).

    Returns
    -------
    dict
        Parsed configuration tree.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    yaml.YAMLError
        If the file contains invalid YAML.
    """
    config_path = Path(path)
    if not config_path.is_absolute():
        # Resolve relative to project root (parent of typhoon_sim package)
        project_root = Path(__file__).resolve().parent.parent.parent
        config_path = project_root / path

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ValueError(f"Config file is empty: {config_path}")

    return data


def build_components(config: Dict[str, Any]) -> Dict[str, Any]:
    """Instantiate simulation components from a config dict.

    Returns a dict with keys: ship_model, typhoon, target, planners, ship_state.
    """
    from typhoon_sim.core.ship import ShipState, ShipModel
    from typhoon_sim.core.typhoon import TyphoonModel

    ship_cfg = config["ship"]
    ship_model = ShipModel(**ship_cfg["constraints"])
    ship_state = ShipState(**ship_cfg["initial"])

    typh_cfg = config["typhoon"]["initial"]
    typhoon = TyphoonModel(
        x=typh_cfg["x"],
        y=typh_cfg["y"],
        vx=typh_cfg["velocity"][0],
        vy=typh_cfg["velocity"][1],
        radius=typh_cfg["radius"],
        risk_radius_factor=config["typhoon"]["risk_radius_factor"],
    )

    target = tuple(config["target"])

    return {
        "ship_model": ship_model,
        "ship_state": ship_state,
        "typhoon": typhoon,
        "target": target,
    }
