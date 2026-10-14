"""Shared checks for test data stored in Git LFS."""

import os
import unittest


def require_lfs_contents(path):
    """Fail on LFS pointers, or skip when SKIP_MISSING_LFS=1 is set."""
    with path.open('rb') as handle:
        first_line = handle.readline().rstrip(b'\r\n')
    if first_line == b'version https://git-lfs.github.com/spec/v1':
        message = (
            f'{path} is a Git LFS pointer, not the dataset contents. '
            'Run `git lfs pull` from the repository to download the data, '
            'then rerun these tests.'
        )
        if os.environ.get('SKIP_MISSING_LFS') == '1':
            raise unittest.SkipTest(message)
        raise AssertionError(message)
