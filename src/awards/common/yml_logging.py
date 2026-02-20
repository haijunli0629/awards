#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging.config
import os

import coloredlogs
from envyaml import EnvYAML

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOGGING_CFG = CURRENT_DIR + '/../../config/logging.yaml'
LOG_DIR = CURRENT_DIR + "/../../../log"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR, exist_ok=True)

print(f"initial LOG_DIR: {LOG_DIR}")
os.environ["LOG_DIR"] = LOG_DIR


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
