"""Explicit external data paths shared by the host CLI and ifx container."""

import os
from pathlib import Path
import tempfile


def require_data(*, ifx=False):
    value = os.environ.get('RRI_DATA_ROOT')
    if not value:
        raise OSError('Set RRI_DATA_ROOT to an existing writable absolute data directory')
    root = Path(value)
    if not root.is_absolute():
        raise OSError('RRI_DATA_ROOT must be an absolute path')
    if root.is_symlink() or not root.is_dir() or not os.access(root, os.W_OK):
        raise OSError(f'RRI_DATA_ROOT must be an existing writable directory, not a symlink: {root}')
    root = root.resolve()
    if ifx:
        mountinfo = Path('/proc/self/mountinfo')
        mounted = mountinfo.is_file() and any(
            line.split()[4].replace('\\040', ' ').replace('\\011', '\t').replace('\\134', '\\') == str(root)
            for line in mountinfo.read_text().splitlines()
        )
        if not os.environ.get('RRI_IMAGE_ID') or not mounted:
            raise OSError('Run ifx with ./scripts/ifx and the RRI_DATA_ROOT bind mount')
    return root


def upstream_root(data):
    value = os.environ.get('RRI_UPSTREAM_ROOT')
    if value is None:
        return data / 'upstream/cui-1.4.2.7'
    root = Path(value)
    if not value or not root.is_absolute() or not root.is_dir():
        raise OSError('RRI_UPSTREAM_ROOT must be an existing absolute directory')
    return root.resolve()


def verification_dir(data, prefix):
    parent = data / 'verification'
    parent.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
