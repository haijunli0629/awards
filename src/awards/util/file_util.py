#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import fnmatch
import logging
import os
import os.path
import shutil
from datetime import datetime
from os import listdir
from os.path import isfile, join
from pathlib import Path

logger = logging.getLogger(__name__)


def get_parent_dirname(path):
    path = Path(path)
    dir_path = path.parent.absolute()
    return get_filename_in_path(dir_path)


def read_file_to_arr(infile):
    res = []
    if infile is not None:
        with open(infile) as file:
            res = file.read().split('\n')
    arr = []
    for a in res:
        tmp = a.replace('\n', '')
        if tmp is not None and tmp != "":
            arr.append(tmp)
    return arr


def cp(src, dest, with_overwrite=False):
    if not with_overwrite and exists(dest):
        logger.warning(f"dest already exists, skip: {dest}")
        return
    rmdir(dest)
    shutil.copy(src, dest)


def rename(src, tgt):
    os.rename(src, tgt)


def read_lines(filename):
    with open(filename) as f:
        content = f.readlines()
    content = [x.strip() for x in content if x.strip() and not x.lstrip().startswith('#')]
    return content


def backup_file(filepath):
    if not (os.path.exists(filepath)):
        return

    now_str = datetime.now().strftime("%Y.%m.%d-%H.%M.%S.%f")[:-3]
    bak = "{}.bak.{}".format(filepath, now_str)
    os.rename(filepath, bak)


def mkdir(tgt_dir):
    if not os.path.exists(tgt_dir):
        os.makedirs(tgt_dir, exist_ok=True)


def rmdir(tgt_dir):
    if os.path.exists(tgt_dir):
        logger.warning("rmdir when exists: %s" % tgt_dir)
        if os.path.isfile(tgt_dir):
            os.remove(tgt_dir)
        if os.path.isdir(tgt_dir):
            shutil.rmtree(tgt_dir)


def mkdir_for_file(filepath):
    tgt_dir = os.path.dirname(filepath)
    if tgt_dir and not os.path.exists(tgt_dir):
        os.makedirs(tgt_dir, exist_ok=True)


def exists(file):
    return os.path.exists(file)


def list_files(root, suffix, recursive=False):
    filelist = []
    if not exists(root):
        return filelist
    for path, dirs, files in os.walk(str(root)):
        dirs.sort()
        for file in sorted(files):
            if str(file).endswith(suffix):
                filelist.append(os.path.join(path, file))
        if not recursive:
            break  # prevent descending into subfolders

    return sorted(filelist)


def select_files(files, suffix):
    filelist = []
    for file in files:
        if str(file).endswith(suffix):
            filelist.append(file)
    return filelist


def list_all_files(root):
    onlyfiles = sorted(join(root, f) for f in listdir(root) if isfile(join(root, f)))
    return onlyfiles


def list_files_in_pattern(root, pattern, recursive=False):
    filelist = []
    for path, dirs, files in os.walk(str(root)):
        dirs.sort()
        for file in sorted(files):
            if fnmatch.fnmatch(file, pattern):
                filelist.append(os.path.join(path, file))
        if not recursive:
            break  # prevent descending into subfolders

    return sorted(filelist)


def list_dirs_in_pattern(root, pattern, recursive=False):
    dirlist = []
    for path, dirs, files in os.walk(str(root)):
        dirs.sort()
        for a_dir in sorted(dirs):
            # print(a_dir)
            if fnmatch.fnmatch(a_dir, pattern):
                dirlist.append(os.path.join(path, a_dir))
        if not recursive:
            break  # prevent descending into subfolders

    return sorted(dirlist)


def list_files_start_with(root, prefix, recursive=False):
    filelist = []
    for path, dirs, files in os.walk(str(root)):
        dirs.sort()
        for file in sorted(files):
            if str(file).startswith(prefix):
                filelist.append(os.path.join(path, file))
        if not recursive:
            break

    return sorted(filelist)


def list_files_of(root, prefix, suffix, recursive=False):
    filelist = []
    for path, dirs, files in os.walk(str(root)):
        dirs.sort()
        for file in sorted(files):
            if str(file).startswith(prefix) and str(file).endswith(suffix):
                filelist.append(os.path.join(path, file))
        if not recursive:
            break

    return sorted(filelist)


def list_files_indir(root):
    onlyfiles = sorted(join(root, f) for f in listdir(root) if isfile(join(root, f)))
    return onlyfiles


def list_dirs(root, suffix="", recursive=False):
    dir_list = []
    for path, dirs, files in os.walk(str(root)):
        dirs.sort()
        for dirname in sorted(dirs):
            if dirname.endswith(suffix):
                a_dir = os.path.join(path, dirname)
                dir_list.append(a_dir)
        if not recursive:
            break  # prevent descending into subfolders

    return dir_list


def scan_dirs(dirname, prefix="", suffix="", recursive=False):
    """ faster then os.walk() """
    subfolders = [f.path for f in os.scandir(dirname) if f.is_dir()]
    if recursive:
        for dirname in list(subfolders):
            subfolders.extend(scan_dirs(dirname, prefix, suffix, recursive))
    results = []
    for path in subfolders:
        folder_name = get_filename_in_path(path)
        if folder_name.startswith(prefix) and folder_name.endswith(suffix):
            results.append(path)
    # results = [folder for folder in subfolders if folder.startswith(prefix) and folder.endswith(suffix)]
    return sorted(results)


def get_first_filename(root, suffix, recursive=False):
    filelist = list_files(root, suffix, recursive)
    if len(filelist) == 0:
        logger.warning("no files found in dir [%s] with suffix [%s], skip." % (root, suffix))
        return None

    return filelist[0]


def must_arr_len(arr, tgt_len):
    arr_len = len(arr)
    if tgt_len != arr_len:
        raise ValueError("ERROR: arr len should be %s, but actual %s, arr: %s" % (tgt_len, arr_len, arr))


def must_contain_substr(src_str, substr):
    if substr not in src_str:
        raise ValueError("ERROR: substr (%s) not exists in src_str (%s)" % (substr, src_str))


def get_filename_in_path(filepath):
    return os.path.basename(filepath)


def get_filename_without_extension(basename):
    return os.path.splitext(basename)[0]


def get_dir_in_path(filepath):
    return os.path.dirname(filepath)


def touch(filepath):
    mkdir_for_file(filepath)
    with open(filepath, 'a'):
        os.utime(filepath, None)


def touch_file_with_timestamp(outdir, suffix):
    time_str = datetime.now().strftime("%Y%m%dT%H%M%S")
    flag_file = "%s/%s%s" % (outdir, time_str, suffix)
    touch(flag_file)
    return flag_file


def touch_newest_flag(outdir, suffix):
    mkdir(outdir)
    flags = list_files(outdir, suffix=suffix, recursive=False)
    if len(flags) > 0:
        logger.debug("remove previous flag and re-touch a new one: %s" % flags)
        for flag in flags:
            rmdir(flag)
    return touch_file_with_timestamp(outdir, suffix)


def exist_then_return(outfile, with_overwrite=False):
    if not with_overwrite and exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return

