from __future__ import annotations

import logging
import logging.config
import os
from importlib.resources import files
from pathlib import Path

try:
    import coloredlogs
except ImportError:
    coloredlogs = None

try:
    from envyaml import EnvYAML
except ImportError:
    EnvYAML = None

_LOGGING_INITIALIZED = False
_ACTIVE_CONFIG_PATH = None
_ACTIVE_LOG_DIR = None

ENV_LOGGING_CFG = "AWARDS_LOGGING_CONFIG"
ENV_LOG_DIR = "LOG_DIR"

DEFAULT_LOG_DIR = "~/awards_log"
DEFAULT_LOGGING_CFG = "config/logging.yaml"


def default_logging_config():
    """Return packaged default logging config."""
    return files("awards").joinpath(DEFAULT_LOGGING_CFG)


def reset_existing_handlers() -> None:
    """Avoid duplicated log messages in Jupyter or repeated setup calls."""
    root = logging.getLogger()

    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()

    for name in list(logging.Logger.manager.loggerDict.keys()):
        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()


def load_envyaml(path) -> dict:
    """Load EnvYAML config and convert to a plain dict."""
    if EnvYAML is None:
        raise ImportError("envyaml is not installed")
    config = EnvYAML(str(path), strict=False)
    return {k: config.get(k) for k in config.keys()}


def expand_log_filenames(cfg: dict, log_dir: Path) -> dict:
    """Expand $LOG_DIR in file handler paths."""
    for handler in cfg.get("handlers", {}).values():
        if isinstance(handler, dict) and "filename" in handler:
            handler["filename"] = str(handler["filename"]).replace("$LOG_DIR", str(log_dir))
            handler["filename"] = os.path.expandvars(handler["filename"])
    return cfg


def setup_logging(
    config_path=None,
    log_dir=None,
    default_level=logging.INFO,
    reset_handlers=True,
    force=False,
):
    global _LOGGING_INITIALIZED, _ACTIVE_CONFIG_PATH, _ACTIVE_LOG_DIR

    if log_dir is None:
        log_dir = os.getenv(ENV_LOG_DIR, DEFAULT_LOG_DIR)

    log_dir = Path(log_dir).expanduser().resolve()

    if config_path is not None:
        cfg_path = Path(config_path).expanduser().resolve()
    elif os.getenv(ENV_LOGGING_CFG):
        cfg_path = Path(os.environ[ENV_LOGGING_CFG]).expanduser().resolve()
    else:
        cfg_path = default_logging_config()

    if _LOGGING_INITIALIZED and not force:
        return logging.getLogger()

    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ[ENV_LOG_DIR] = str(log_dir)

    if reset_handlers:
        reset_existing_handlers()

    try:
        if not cfg_path.exists():
            raise FileNotFoundError(f"Logging config not found: {cfg_path}")

        cfg = load_envyaml(cfg_path)
        cfg = expand_log_filenames(cfg, log_dir)

        logging.config.dictConfig(cfg)

        _LOGGING_INITIALIZED = True
        _ACTIVE_CONFIG_PATH = str(cfg_path)
        _ACTIVE_LOG_DIR = str(log_dir)

    except Exception:
        logging.basicConfig(
            level=default_level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            force=True,
        )
        if coloredlogs is not None:
            coloredlogs.install(level=default_level)

        _LOGGING_INITIALIZED = True
        _ACTIVE_CONFIG_PATH = None
        _ACTIVE_LOG_DIR = str(log_dir)

    logging.getLogger("rasterio").setLevel(logging.WARNING)
    logging.getLogger("rasterio._env").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    return logging.getLogger()


class CompressedNameFormatter(logging.Formatter):
    def __init__(self, *args, max_name_width: int = 24, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_name_width = max_name_width

    def compress_logger_name(self, name: str) -> str:
        parts = name.split(".")

        if parts and parts[0] == "awards":
            parts = parts[1:]

        if not parts:
            return name

        if len(parts) <= 2:
            return ".".join(parts)

        compressed = f"{parts[0]}...{parts[-1]}"

        if len(compressed) > self.max_name_width:
            compressed = compressed[: self.max_name_width]

        return compressed

    def format(self, record: logging.LogRecord) -> str:
        original_name = record.name
        try:
            compressed = self.compress_logger_name(record.name)
            record.name = f"{compressed:<{self.max_name_width}}"
            return super().format(record)
        finally:
            record.name = original_name
