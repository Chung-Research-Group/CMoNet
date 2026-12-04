#!/usr/bin/env python3
"""Path map of the CMoNet repository.

The scripts were written on the original server, where all material lived under one project folder (for example
revision/stageB/runs/group/best_gcca_f0_s22). In this repository the same material is arranged by paper content (for
example results/runs/regression/group/best_gcca_f0_s22). path_map.tsv (next to this file) lists, for every copied folder
or file, its old location and its location here; inside a listed folder the structure is unchanged.

legacy('revision/stageB') returns a path object that behaves like pathlib.Path. Joining with '/' continues in the old
layout, and the result always points to the new location (longest listed prefix). Old locations that are not part of the
release resolve under not_released/ and do not exist.

CMONET_ROOT = the environment variable CMONET_ROOT, else the nearest parent folder that holds the file .cmonet_root.
Command line: python cmonet/release_paths.py <old path>  -> prints the new absolute path."""
import os
import sys
from pathlib import Path, PurePosixPath

_HERE = Path(__file__).resolve().parent
CMONET_ROOT = Path(os.environ.get('CMONET_ROOT') or next(p for p in _HERE.parents if (p / '.cmonet_root').exists()))
_MAP = {}
for _l in open(_HERE / 'path_map.tsv', encoding='utf-8').read().splitlines()[1:]:
    _o, _n = _l.split('\t')
    _MAP[_o] = _n


def new_location(old):
    """old relative path -> new relative path (longest listed prefix; '' = the project folder)."""
    old = str(PurePosixPath(old)).strip('/')
    old = '' if old == '.' else old
    o = old
    while True:
        if o in _MAP:
            rest = old[len(o):].lstrip('/')
            return f'{_MAP[o]}/{rest}' if rest else _MAP[o]
        if not o:
            return old
        o = o.rsplit('/', 1)[0] if '/' in o else ''


class LegacyPath(os.PathLike):
    """A path given by its old location; every use goes to the new location."""
    __slots__ = ('old', 'real')

    def __init__(self, old):
        self.old = str(PurePosixPath(str(old))).strip('/')
        self.old = '' if self.old == '.' else self.old
        self.real = CMONET_ROOT / new_location(self.old)

    def __truediv__(self, other):
        if isinstance(other, LegacyPath):
            return other
        other = os.fspath(other)
        if os.path.isabs(other):
            return Path(other)
        return LegacyPath(f'{self.old}/{other}' if self.old else other)

    def joinpath(self, *parts):
        p = self
        for x in parts:
            p = p / x
        return p

    @property
    def parent(self):
        return LegacyPath(self.old.rsplit('/', 1)[0] if '/' in self.old else '')

    @property
    def parents(self):
        out, p = [], self
        while p.old:
            p = p.parent; out.append(p)
        return out

    @property
    def name(self):
        return self.old.rsplit('/', 1)[-1]

    def resolve(self, *a, **k):
        return self

    def absolute(self):
        return self

    def __fspath__(self):
        return str(self.real)

    def __str__(self):
        return str(self.real)

    def __format__(self, spec):
        return format(str(self.real), spec)

    def __repr__(self):
        return f"legacy('{self.old}') -> {self.real}"

    def __eq__(self, other):
        return os.fspath(self) == (os.fspath(other) if isinstance(other, (str, os.PathLike)) else other)

    def __hash__(self):
        return hash(str(self.real))

    def __getattr__(self, a):  # exists, glob, iterdir, open, read_text, mkdir, stat, suffix, stem, with_suffix, ...
        return getattr(self.real, a)


def legacy(old=''):
    return LegacyPath(old)


if __name__ == '__main__':
    print(legacy(sys.argv[1] if len(sys.argv) > 1 else ''))
