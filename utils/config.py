"""Config loading and merging utility.

Usage:
    cfg = load_config("configs/endtoend/eurosat.yaml")
    cfg = load_config("configs/endtoend/eurosat.yaml",
                      overrides=["training.lr=1e-4", "training.epochs=5"])

load_config(yaml_path, overrides=[]) → SimpleNamespace (dot-accessible tree)
  1. Load configs/default.yaml as the base
  2. Deep-merge the dataset YAML on top
  3. Apply CLI override strings of the form "section.key=value"

The returned object supports attribute access at every level:
    cfg.training.lr        # float
    cfg.model.arch         # str
    cfg.training.epochs    # int

CLI integration (argparse):
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")   # positional or --key=val
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
"""

import os
from argparse import ArgumentParser
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import yaml

# Path to default.yaml relative to this file's location
_DEFAULT_CONFIG = os.path.join(
    os.path.dirname(__file__), "..", "configs", "default.yaml"
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge *override* into a copy of *base*.

    - dict values are merged recursively
    - all other values in *override* replace those in *base*
    """
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _to_namespace(d: Any) -> Any:
    """Recursively convert dicts to SimpleNamespace for dot-access."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_namespace(i) for i in d]
    return d


def _set_dotted(d: Dict, key_path: str, value: Any) -> None:
    """Set a nested dict entry via a dotted key like 'training.lr'."""
    parts = key_path.split(".")
    for part in parts[:-1]:
        d = d.setdefault(part, {})
    d[parts[-1]] = value


def _parse_value(s: str) -> Any:
    """Best-effort type coercion for CLI override values."""
    # bool
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    # None
    if s.lower() in ("none", "null"):
        return None
    # int
    try:
        return int(s)
    except ValueError:
        pass
    # float (includes scientific notation like 1e-4)
    try:
        return float(s)
    except ValueError:
        pass
    # fallback: string
    return s


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(
    yaml_path: str,
    overrides: Optional[List[str]] = None,
) -> SimpleNamespace:
    """Load and merge configs, return a dot-accessible namespace.

    Args:
        yaml_path:  Path to the experiment YAML (e.g. configs/endtoend/eurosat.yaml).
        overrides:  List of "section.key=value" strings applied after merging.
                    Supports nested dotted paths and type coercion.

    Returns:
        SimpleNamespace with the merged configuration.

    Raises:
        FileNotFoundError: if yaml_path or default.yaml do not exist.
        ValueError: if an override string is malformed (no '=').
    """
    # 1. Load default
    default_path = os.path.normpath(_DEFAULT_CONFIG)
    if not os.path.exists(default_path):
        raise FileNotFoundError(f"default.yaml not found at: {default_path}")
    with open(default_path) as f:
        cfg: Dict = yaml.safe_load(f) or {}

    # 2. Load and merge experiment config
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Config not found: {yaml_path}")
    with open(yaml_path) as f:
        experiment: Dict = yaml.safe_load(f) or {}
    cfg = _deep_merge(cfg, experiment)

    # 3. Apply CLI overrides
    for override in (overrides or []):
        if "=" not in override:
            raise ValueError(
                f"Override must be in 'key=value' form, got: {override!r}"
            )
        key_path, _, raw_value = override.partition("=")
        _set_dotted(cfg, key_path.strip(), _parse_value(raw_value.strip()))

    return _to_namespace(cfg)


def make_parser(description: str = "") -> ArgumentParser:
    """Return an ArgumentParser pre-wired for config loading.

    Usage:
        parser = make_parser("Train end-to-end with Proxy-FDA")
        parser.add_argument("--method", default="proxy_fda")
        args = parser.parse_args()
        cfg = load_config(args.config, args.overrides)
    """
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "--config", required=True,
        help="Path to experiment YAML (e.g. configs/endtoend/eurosat.yaml)",
    )
    parser.add_argument(
        "overrides", nargs="*",
        metavar="KEY=VALUE",
        help="Dot-path overrides, e.g. training.lr=1e-4  training.epochs=5",
    )
    return parser
