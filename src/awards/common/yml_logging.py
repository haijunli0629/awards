#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging.config
import os
from pathlib import Path

import coloredlogs
from envyaml import EnvYAML

ROOT = Path(__file__).parents[3]  # project root

PATH_LOGGING_CFG = ROOT / "src" / "config" / "logging.yaml"
PATH_LOG_DIR = ROOT / "log"
PATH_LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = str(PATH_LOG_DIR)
LOGGING_CFG = str(PATH_LOGGING_CFG)

os.environ["LOG_DIR"] = LOG_DIR

print(f"Init logging config: {PATH_LOGGING_CFG.relative_to(ROOT)}, log_dir: {PATH_LOG_DIR.relative_to(ROOT)}")


def setup_logging(default_path=LOGGING_CFG, default_level=logging.INFO, env_key='LOG_CFG'):
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    logging.getLogger("rasterio._env").setLevel(logging.WARNING)

    """
    | **@author:** Prathyush SP
    | Logging Setup
    """
    # CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    # LOGGING_CFG = CURRENT_DIR + '/../config/logging.yaml'
    # LOG_DIR = CURRENT_DIR + "/../log"
    # LOG_DIR = "/gpfs/glad1/Haijun/repo/awards/python/log"
    # if not os.path.exists(LOG_DIR):
    #     os.makedirs(LOG_DIR, exist_ok=True)
#
    # print(f"initial LOG_DIR: {LOG_DIR}")
    # os.environ["LOG_DIR"] = LOG_DIR

    path = default_path
    value = os.getenv(env_key, None)
    if value:
        path = value
    if os.path.exists(path):
        try:
            # read file env.yaml and parse config
            config = EnvYAML(default_path, strict=False)

            cfg = dict()
            for k in config.keys():
                cfg[k] = config.get(k)

            for level in ["info", "debug", "warn", "error"]:
                key = f'handlers.{level}_file_handler'
                a_dict = cfg[key]
                a_dict['filename'] = a_dict['filename'].replace('$LOG_DIR', LOG_DIR)
                cfg[key] = a_dict

            logging.config.dictConfig(cfg)
            # coloredlogs.install()
        except Exception as e:
            print(e)
            print('Error in Logging Configuration. Using default configs')
            logging.basicConfig(level=default_level)
            coloredlogs.install(level=default_level)
    else:
        logging.basicConfig(level=default_level)
        coloredlogs.install(level=default_level)
        print('Failed to load configuration file. Using default configs')

    return logging.getLogger()


class CompressedNameFormatter(logging.Formatter):
    def __init__(self, *args, max_name_width: int = 24, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_name_width = max_name_width

    def compress_logger_name(self, name: str) -> str:
        parts = name.split(".")

        # 👇 Remove "awards" prefix if present
        if parts and parts[0] == "awards":
            parts = parts[1:]

        # If nothing left (unlikely but safe)
        if not parts:
            return name

        # Short names → keep as-is
        if len(parts) <= 2:
            return ".".join(parts)

        # Compress middle
        compressed = f"{parts[0]}...{parts[-1]}"

        # Truncate if still too long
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
            