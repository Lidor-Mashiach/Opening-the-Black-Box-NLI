"""Atomic writes - the one place every shared or sealed file is written from.

WHY THIS EXISTS
    Many combinations run at the same time, as separate SLURM jobs on
    separate machines, all writing into one project tree. Two failure modes
    follow from that, and both have already happened in this study:

      * a file shared by several combinations is overwritten by whichever job
        writes last, so a job that reads it back finds another combination's
        contents instead of its own
      * a job killed mid-write leaves a file that exists but is truncated,
        and the next reader treats half a file as a whole one

    The first is solved by DESIGN - every per-combination result lives in
    that combination's own folder, and nothing a job needs is ever read back
    from a shared file. This module solves the second, and makes the shared
    summary files that remain safe to rebuild from several jobs at once.

HOW
    Every write goes to a temporary file in the SAME directory, then replaces
    the target with os.replace, which is atomic on POSIX: a reader sees either
    the complete old file or the complete new one, never a mixture. The
    temporary name carries the process id and a random suffix, so two jobs
    writing the same target never share a temporary file either.
"""
import json
import os
import uuid
from pathlib import Path


def _tmp_for(path):
    path = Path(path)
    # keep the suffix so tools that infer a format from the name (matplotlib)
    # still see .png / .csv / .json
    return path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp{path.suffix}")


def _replace(tmp, path):
    try:
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(path)
    try:
        tmp.write_text(text)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _replace(tmp, path)
    return path


def write_json(path, obj, **kwargs):
    kwargs.setdefault("indent", 2)
    return write_text(path, json.dumps(obj, **kwargs))


def to_csv(df, path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(path)
    try:
        df.to_csv(tmp, **kwargs)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _replace(tmp, path)
    return path


def savefig(fig, path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(path)
    kwargs.setdefault("format", path.suffix.lstrip(".") or "png")
    try:
        fig.savefig(tmp, **kwargs)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _replace(tmp, path)
    return path
