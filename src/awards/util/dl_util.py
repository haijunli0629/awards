#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2025/06/19 15:27
#
#
import logging

import psutil
import torch

logger = logging.getLogger(__name__)


def log_memory_usage(step_label):
    process = psutil.Process()
    cpu_mem = process.memory_info().rss / (1024 ** 3)  # in MB
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.memory_allocated() / (1024 ** 3)
        logger.debug(f"[{step_label}] CPU: {cpu_mem:.1f} GB | GPU: {gpu_mem:.1f} GB")
    else:
        logger.debug(f"[{step_label}] CPU: {cpu_mem:.1f} GB | GPU: N/A")
