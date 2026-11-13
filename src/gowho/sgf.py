"""Parsing for the competition's SGF payloads.

Every one of the 1,000,000 training records was checked and the format is
completely rigid::

    (;SZ[19]HD[0];B[pd];W[dp];...;W[dl])

with no passes, no AB/AW setup stones, no variations and no tags other than
``SZ[19]`` and an optional ``HD[n]``. The first data release had no ``HD`` tag;
v1.1 and the official test files carry it on every record. ``HD[1]`` is a game
played without komi, and ``HD[2+]`` (training only, ~3%) is a handicap game
whose handicap stones are *not* in the record. Colours strictly alternate
starting from black, so the colour of ply *t* is implied by ``t % 2`` and is
never stored.

That rigidity lets us slice the string at fixed offsets instead of running a
general SGF parser, which matters when packing a million games.
"""

from __future__ import annotations

import re

import numpy as np

BOARD_SIZE = 19
NUM_POINTS = BOARD_SIZE * BOARD_SIZE

_PREFIX = "(;SZ[19]"
_HANDICAP = re.compile(r"HD\[(\d+)\]")
_MOVE_LEN = len(";B[aa]")  # 6

#: Value used in a packed move array for "not a real move" (padding).
PAD = np.uint16(NUM_POINTS)


class SgfFormatError(ValueError):
    """Raised when a record does not match the competition's fixed layout."""


def _split_header(sgf: str) -> tuple[int | None, str]:
    """Return ``(handicap, move section)``; ``handicap`` is ``None`` without an HD tag."""
    s = sgf.strip()
    if not s.startswith(_PREFIX) or not s.endswith(")"):
        raise SgfFormatError(f"expected {_PREFIX}...) but got {s[:20]!r}...{s[-10:]!r}")
    body = s[len(_PREFIX) : -1]
    handicap = None
    if not body.startswith(";"):
        tag = _HANDICAP.match(body)
        if tag is None:
            raise SgfFormatError(f"unexpected tag after {_PREFIX}: {body[:12]!r}")
        handicap = int(tag.group(1))
        body = body[tag.end() :]
    return handicap, body


def parse_handicap(sgf: str) -> int | None:
    """The ``HD[n]`` value of ``sgf``, or ``None`` if the record has no HD tag."""
    return _split_header(sgf)[0]


def parse_moves(sgf: str) -> np.ndarray:
    """Return the move sequence of ``sgf`` as ``uint16`` point indices.

    A point index is ``row * 19 + col`` where ``col`` is the first SGF letter and
    ``row`` the second (``B[pd]`` -> col ``p``, row ``d``). An ``HD[n]`` tag is
    accepted and skipped; read it with :func:`parse_handicap`.

    Raises:
        SgfFormatError: if the record deviates from the fixed layout in any way.
    """
    _, body = _split_header(sgf)
    if len(body) % _MOVE_LEN != 0:
        raise SgfFormatError(f"move section length {len(body)} is not a multiple of {_MOVE_LEN}")

    raw = np.frombuffer(body.encode("ascii"), dtype=np.uint8).reshape(-1, _MOVE_LEN)

    if not (
        np.all(raw[:, 0] == ord(";"))
        and np.all(raw[:, 2] == ord("["))
        and np.all(raw[:, 5] == ord("]"))
    ):
        raise SgfFormatError("move punctuation does not match ';X[yy]'")

    # Colours must alternate B, W, B, W, ... starting from black.
    colours = raw[:, 1]
    expected = np.where(np.arange(len(raw)) % 2 == 0, ord("B"), ord("W")).astype(np.uint8)
    if not np.array_equal(colours, expected):
        bad = int(np.flatnonzero(colours != expected)[0])
        raise SgfFormatError(f"colours do not alternate from black at ply {bad}")

    col = raw[:, 3].astype(np.int32) - ord("a")
    row = raw[:, 4].astype(np.int32) - ord("a")
    if np.any((col < 0) | (col >= BOARD_SIZE) | (row < 0) | (row >= BOARD_SIZE)):
        raise SgfFormatError("coordinate outside the 19x19 board (a pass would look like this)")

    return (row * BOARD_SIZE + col).astype(np.uint16)


def moves_to_sgf(moves: np.ndarray, handicap: int | None = None) -> str:
    """Inverse of :func:`parse_moves`; writes ``HD[handicap]`` unless it is ``None``."""
    parts = [_PREFIX]
    if handicap is not None:
        if handicap < 0:
            raise ValueError(f"handicap must be non-negative, got {handicap}")
        parts.append(f"HD[{int(handicap)}]")
    for t, pos in enumerate(moves):
        row, col = divmod(int(pos), BOARD_SIZE)
        colour = "B" if t % 2 == 0 else "W"
        parts.append(f";{colour}[{chr(ord('a') + col)}{chr(ord('a') + row)}]")
    parts.append(")")
    return "".join(parts)


def point_to_coord(pos: int) -> tuple[int, int]:
    """``pos`` -> ``(row, col)``."""
    return divmod(int(pos), BOARD_SIZE)


def coord_to_point(row: int, col: int) -> int:
    """``(row, col)`` -> ``pos``."""
    return row * BOARD_SIZE + col
