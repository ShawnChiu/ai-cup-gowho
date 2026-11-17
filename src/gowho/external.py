"""External game records with player identities: the Fox (野狐) dump.

How many players the sequence model has seen is the strongest lever found so
far: training without 20% of them costs 0.044 top-1 on unseen players
(research issue #24). The featurecat/go-dataset repository holds 21.1 million
Fox games of 2012--2019 whose SGF headers name both players, so this module
packs them into a :class:`gowho.data.GameStore` of *extra* identities that
``moveseq-train`` can add as further ArcFace classes (``train.extra_store``).

Fox SGFs, as checked on the 8d archive (67k games), look like::

    (;GM[1]FF[4]  SZ[19]  GN[]  DT[2017-09-24]  PB[name]  PW[name]  BR[7段]
     WR[8段]  KM[0]HA[1]RU[Japanese]...TT[30]  ;B[cq];W[pq];...)

* ``HA[0]`` and ``HA[1]`` games start with black and have no setup stones;
  ``HA[1]`` (black without komi) is read as the competition's ``HD[1]``.
  ``HA[2+]`` games carry ``AB`` stones and white moves first; they are left
  out, as the official test sets have none.
* No passes were seen; a pass, or anything off the board, ends the game here.
* Many nicknames lost characters to a bad decode (``?`` or U+FFFD). A name
  with fewer than ``min_intact_chars`` real characters left is dropped, since
  different players could have collapsed onto it.

**Overlap with the competition.** The competition's games come from the Nihon
Ki-in's Yugen no Ma server, 2021--2023, so none should be in this dump. As a
cheap safeguard all the same, every Fox game is keyed by its first
``match_moves`` moves and looked up among the competition store and the
official test files:

* a match with an official test game, or with a val/test split game, drops
  *both* nicknames of that Fox game -- otherwise their other games would leak
  test identities into training, or inflate the local score;
* a match with a train split game drops the nickname on the competition
  player's side, who is a class already (both names for an ``HD[2+]`` record,
  whose colours are swapped), and records the mapping.

One Fox game can sit in two rank folders; a repeated full move sequence is
kept once.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from array import array
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import META_FILE, MOVES_FILE, OFFSETS_FILE, GameStore
from .sgf import BOARD_SIZE, SgfFormatError, parse_moves
from .utils.logging import get_logger

#: Every Fox SGF starts with this, which is how a 7z stream is cut into games.
GAME_START = b"(;GM["

_PROPERTY = re.compile(rb"([A-Z]{1,2})((?:\[(?:\\.|[^\]\\])*\]\s*)+)")
_FIRST_MOVE = re.compile(rb";\s*[BW]\[")
# A B or W property (not the tail of TB, AB, ...), any other value, or a ')'.
_TOKEN = re.compile(rb"(?<![A-Z])([BW])\[((?:\\.|[^\]\\])*)\]|\[(?:\\.|[^\]\\])*\]|(\))")
_HANDICAP_LIMIT = 1
_BROKEN = ("?", "�")

#: Reasons a nickname is left out, most severe last.
TRAIN, VAL_TEST, OFFICIAL = 1, 2, 3
REASONS = {TRAIN: "train_split", VAL_TEST: "val_test_split", OFFICIAL: "official_test"}


@dataclass
class FoxGame:
    """The parts of one Fox SGF this module uses."""

    black: str
    white: str
    black_rank: str
    white_rank: str
    handicap: int
    date: int
    size: int
    setup: bool
    moves: np.ndarray
    alternates: bool

    @property
    def usable(self) -> bool:
        """Shaped like a competition record: 19x19, HA <= 1, black first, no setup stones."""
        return (
            self.size == BOARD_SIZE
            and 0 <= self.handicap <= _HANDICAP_LIMIT
            and not self.setup
            and self.alternates
        )


def _text(value: bytes) -> str:
    return value.replace(b"\\]", b"]").decode("utf-8", errors="replace").strip()


def _int(value: str, default: int) -> int:
    digits = re.match(r"\d+", value)
    return int(digits.group()) if digits else default


def _fast_moves(section: bytes) -> np.ndarray | None:
    """``;B[pd];W[dp]...)`` with nothing else in it, or None to take the slow path."""
    body = section.rstrip()
    if not body.endswith(b")"):
        return None
    body = body[:-1]
    if len(body) % 6:
        return None
    raw = np.frombuffer(body, dtype=np.uint8).reshape(-1, 6)
    if not (
        np.all(raw[:, 0] == ord(";"))
        and np.all(raw[:, 2] == ord("["))
        and np.all(raw[:, 5] == ord("]"))
        and np.all((raw[:, 1] == ord("B")) | (raw[:, 1] == ord("W")))
    ):
        return None
    return raw


def _slow_moves(section: bytes) -> np.ndarray:
    """Main-line moves of any section, as ``(n, 6)`` rows shaped like the fast path's."""
    rows = []
    for match in _TOKEN.finditer(section):
        if match.group(3):  # the first ')' closes the main line
            break
        if match.group(1) is None:  # some other property's value
            continue
        value = match.group(2)
        point = value if len(value) == 2 else b"tt"  # B[] is a pass too
        rows.append(b";" + match.group(1) + b"[" + point + b"]")
    if not rows:
        return np.zeros((0, 6), dtype=np.uint8)
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(-1, 6)


def parse_fox_sgf(data: bytes) -> FoxGame:
    """Header and main-line moves of one Fox SGF.

    The moves stop at the first pass or off-board point; ``alternates`` tells
    whether what is left runs B, W, B, ... from black.
    """
    first = _FIRST_MOVE.search(data)
    split = first.start() if first else len(data)
    header: dict[bytes, bytes] = {}
    for key, values in _PROPERTY.findall(data[:split]):
        header.setdefault(key, values.strip()[1:-1])
    raw = _fast_moves(data[split:])
    if raw is None:
        raw = _slow_moves(data[split:])
    col = raw[:, 3].astype(np.int32) - ord("a")
    row = raw[:, 4].astype(np.int32) - ord("a")
    off = np.flatnonzero((col < 0) | (col >= BOARD_SIZE) | (row < 0) | (row >= BOARD_SIZE))
    n = int(off[0]) if len(off) else len(raw)
    expected = np.where(np.arange(n) % 2 == 0, ord("B"), ord("W"))
    return FoxGame(
        black=_text(header.get(b"PB", b"")),
        white=_text(header.get(b"PW", b"")),
        black_rank=_text(header.get(b"BR", b"")),
        white_rank=_text(header.get(b"WR", b"")),
        handicap=_int(_text(header.get(b"HA", b"0")), -1),
        date=_int(_text(header.get(b"DT", b"")).replace("-", ""), 0),
        size=_int(_text(header.get(b"SZ", b"19")), -1),
        setup=b"AB" in header or b"AW" in header,
        moves=(row[:n] * BOARD_SIZE + col[:n]).astype(np.uint16),
        alternates=bool(np.array_equal(raw[:n, 1], expected)),
    )


_RANK = re.compile(r"(\d+)\s*([kdp]|段|级|級)", re.I)


def rank_level(rank: str) -> float:
    """``'5k'`` -> -5, ``'1d'`` / ``'1段'`` -> 1, ``'3p'`` -> 10; NaN if unreadable.

    Kyu ranks are negative and dan ranks positive, so ``level >= -5`` means 5k
    or stronger. Professional ranks count as 10 (above every amateur dan).
    """
    found = _RANK.search(rank or "")
    if not found:
        return float("nan")
    value, unit = int(found.group(1)), found.group(2).lower()
    if unit in ("k", "级", "級"):
        return float(-value)
    if unit == "p":
        return 10.0
    return float(value)


def intact_chars(name: str) -> int:
    """Characters of ``name`` that survived the decode."""
    return sum(1 for ch in name if ch not in _BROKEN)


def name_is_usable(name: str, min_intact_chars: int = 2) -> bool:
    """A nickname is an identity unless it is empty or mostly lost to the decode."""
    if not name:
        return False
    if any(ch in _BROKEN for ch in name):
        return intact_chars(name) >= min_intact_chars
    return True


def game_key(moves: np.ndarray, match_moves: int) -> int:
    """64-bit key of the first ``match_moves`` moves (all of them if fewer)."""
    head = np.ascontiguousarray(moves[:match_moves], dtype=np.uint16).tobytes()
    return int.from_bytes(hashlib.blake2b(head, digest_size=8).digest(), "little", signed=True)


def _split_games(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Cut a concatenation of SGF files into games at :data:`GAME_START`."""
    buffer = b""
    for chunk in chunks:
        buffer += chunk
        start = buffer.find(GAME_START)
        if start < 0:
            continue
        while True:
            nxt = buffer.find(GAME_START, start + 1)
            if nxt < 0:
                break
            yield buffer[start:nxt]
            start = nxt
        buffer = buffer[start:]
    if buffer.startswith(GAME_START):
        yield buffer


def _archive_chunks(path: Path, sevenzip: str, chunk_size: int = 1 << 24) -> Iterator[bytes]:
    """The concatenated files of a 7z archive, streamed from ``7z x -so``."""
    # stderr goes to a file: a pipe nobody reads could fill up and stall 7-Zip.
    with tempfile.TemporaryFile() as errors:
        try:
            proc = subprocess.Popen(
                [sevenzip, "x", "-so", str(path)], stdout=subprocess.PIPE, stderr=errors
            )
        except FileNotFoundError as exc:
            raise SystemExit(
                f"cannot run {sevenzip!r}; install 7-Zip or set external.sevenzip to its path"
            ) from exc
        while chunk := proc.stdout.read(chunk_size):
            yield chunk
        proc.stdout.close()
        if proc.wait():
            errors.seek(0)
            message = errors.read().decode(errors="replace").strip()
            raise RuntimeError(f"{sevenzip} failed on {path}: {message}")


_TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz")


def _tar_games(path: Path) -> Iterator[tuple[str, bytes]]:
    """``(top folder, SGF bytes)`` of every ``.sgf`` in a tar archive, streamed in one pass.

    OGS's ``sgfs-by-date.tar.gz`` holds one SGF per file under
    ``sgfs-by-date/<year>/<month>/<day>/``; the label is the year.
    """
    with tarfile.open(path, mode="r|*") as tar:
        while (member := tar.next()) is not None:
            # TarFile keeps every header it has read; with tens of millions of
            # files that alone exhausts memory, and a stream never seeks back.
            tar.members.clear()
            if not member.isfile() or not member.name.endswith(".sgf"):
                continue
            parts = member.name.split("/")
            label = parts[1] if len(parts) > 2 else path.name.split(".t")[0]
            handle = tar.extractfile(member)
            if handle is not None:
                yield label, handle.read()


def archives_in(source: Path) -> list[Path]:
    """The ``.7z`` / tar archives and loose ``.sgf`` files of ``source``, in a fixed order.

    A multi-volume archive is opened at its ``.7z.001`` part; 7-Zip reads the
    rest itself.
    """
    if source.is_file():
        return [source]
    found = [
        p
        for p in source.rglob("*")
        if p.is_file()
        and (p.name.endswith((".7z", ".7z.001", *_TAR_SUFFIXES)) or p.suffix == ".sgf")
    ]
    return sorted(found)


def iter_games(sources: list[Path], sevenzip: str = "7z") -> Iterator[tuple[str, bytes]]:
    """``(source label, SGF bytes)`` for every game under ``sources``."""
    for source in sources:
        for path in archives_in(source):
            if path.suffix == ".sgf":
                yield path.stem, path.read_bytes()
                continue
            if path.name.endswith(_TAR_SUFFIXES):
                yield from _tar_games(path)
                continue
            label = path.name.split(".7z")[0]
            for game in _split_games(_archive_chunks(path, sevenzip)):
                yield label, game


def _official_keys(tests_dir: Path, match_moves: int) -> np.ndarray:
    """Keys of every game in the official test files (candidates and questions)."""
    files = sorted(tests_dir.glob("player_identification_*.csv"))
    if not files:
        raise SystemExit(f"no player_identification_*.csv under {tests_dir}")
    keys = []
    for path in files:
        frame = pd.read_csv(path)
        columns = [c for c in frame.columns if c == "sgf_content" or c.startswith("sgf_")]
        for column in columns:
            for sgf in frame[column].dropna():
                try:
                    keys.append(game_key(parse_moves(sgf), match_moves))
                except SgfFormatError:
                    continue
    return np.unique(np.array(keys, dtype=np.int64))


def _store_keys(store: GameStore, match_moves: int) -> np.ndarray:
    moves, offsets = store._moves, store.offsets
    return np.fromiter(
        (game_key(moves[offsets[i] : offsets[i + 1]], match_moves) for i in range(len(store))),
        dtype=np.int64,
        count=len(store),
    )


def _lookup(keys: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Index into ``table`` of each key, -1 where it is absent."""
    order = np.argsort(table, kind="stable")
    ordered = table[order]
    pos = np.clip(np.searchsorted(ordered, keys), 0, max(len(ordered) - 1, 0))
    if not len(ordered):
        return np.full(len(keys), -1, dtype=np.int64)
    return np.where(ordered[pos] == keys, order[pos], -1)


class _Ids:
    """Strings to dense ids."""

    def __init__(self) -> None:
        self.index: dict[str, int] = {}
        self.values: list[str] = []

    def __call__(self, value: str) -> int:
        found = self.index.get(value)
        if found is None:
            found = self.index[value] = len(self.values)
            self.values.append(value)
        return found


def build_external_store(
    sources: list[Path],
    out_dir: Path,
    *,
    competition: GameStore | None,
    splits: pd.DataFrame | None,
    tests_dir: Path | None,
    min_moves: int = 100,
    min_games: int = 20,
    max_games_per_player: int | None = 300,
    max_players: int | None = None,
    min_intact_chars: int = 2,
    match_moves: int = 60,
    seed: int = 0,
    sevenzip: str = "7z",
    log_every: int = 1_000_000,
    id_prefix: str = "fox",
    exclude_names: str | None = None,
    min_rank: float | None = None,
) -> dict:
    """Pack Fox games into a store of extra identities; return the build report.

    A record is one (nickname, game) pair, so a game between two kept players
    yields two records, like the competition store's. ``competition`` and
    ``splits`` drive the overlap rules of the module docstring; ``tests_dir``
    holds the official ``player_identification_*.csv`` files. Passing None
    skips that check, which only tests should do.

    ``id_prefix`` starts every ``player_id`` (``fox:<name>``, ``ogs:<name>``).
    ``exclude_names`` is a case-insensitive regex; a nickname it matches
    anywhere (e.g. bots: ``bot|katago``) is dropped. With ``min_rank`` (see
    :func:`rank_level`; -5 is 5k) a nickname is kept only if the median rank
    of its kept records is at least that, unreadable ranks ignored.

    Games that are not 19x19 are counted and then forgotten before anything
    else is stored, which keeps a dump with many small-board games in RAM.
    """
    log = get_logger()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / "moves.tmp.u16"
    names, ranks, labels = _Ids(), _Ids(), _Ids()
    black, white = array("i"), array("i")
    black_rank, white_rank = array("i"), array("i")
    handicap, date, label, ordinal = array("b"), array("i"), array("h"), array("i")
    prefix, full = array("q"), array("q")
    start, length = array("q"), array("i")
    skipped: Counter = Counter()
    seen_labels: Counter = Counter()
    written = 0

    with tmp_path.open("wb") as tmp:
        for source_label, data in iter_games(sources, sevenzip):
            seen_labels[source_label] += 1
            try:
                game = parse_fox_sgf(data)
            except Exception:  # noqa: BLE001 -- a broken file is counted, not fatal
                skipped["unparsable"] += 1
                continue
            if not len(game.moves):
                skipped["no_moves"] += 1
                continue
            if game.size != BOARD_SIZE:
                skipped["not_19x19"] += 1
                continue
            black.append(names(game.black))
            white.append(names(game.white))
            black_rank.append(ranks(game.black_rank))
            white_rank.append(ranks(game.white_rank))
            handicap.append(max(min(game.handicap, 127), -1))
            date.append(game.date)
            label.append(labels(source_label))
            ordinal.append(seen_labels[source_label] - 1)
            prefix.append(game_key(game.moves, match_moves))
            full.append(game_key(game.moves, len(game.moves)))
            if not game.usable:
                skipped["handicap_or_setup"] += 1
            elif len(game.moves) < min_moves:
                skipped["short"] += 1
            else:
                tmp.write(game.moves.tobytes())
                start.append(written)
                length.append(len(game.moves))
                written += len(game.moves)
                skipped["usable"] += 1
                if skipped["usable"] % log_every == 0:
                    log.info(
                        "%d usable games so far (%d names)", skipped["usable"], len(names.values)
                    )
                continue
            start.append(-1)
            length.append(0)

    n = len(black)
    black_a, white_a = np.frombuffer(black, np.int32), np.frombuffer(white, np.int32)
    start_a = np.frombuffer(start, np.int64)
    prefix_a, full_a = np.frombuffer(prefix, np.int64), np.frombuffer(full, np.int64)
    usable = start_a >= 0
    first = np.zeros(n, dtype=bool)
    first[np.unique(full_a, return_index=True)[1]] = True
    usable_count = skipped.pop("usable", 0)
    report: dict = {
        "games_read": int(sum(seen_labels.values())),
        "games_parsed": n,
        "games_usable": usable_count,
        "skipped": dict(skipped),
        "repeated_games": int(n - first.sum()),
    }
    log.info("read %d games, %d usable, %d repeats", n, int(usable.sum()), n - int(first.sum()))

    # ---- overlap with the competition --------------------------------------
    severity = np.zeros(len(names.values), dtype=np.int8)

    def drop(name_ids: np.ndarray, code: int) -> None:
        np.maximum.at(severity, name_ids, np.int8(code))

    matches: dict = {}
    links = pd.DataFrame({"name_id": [], "player_idx": []}, dtype=np.int64)
    if tests_dir is not None:
        hit = np.isin(prefix_a, _official_keys(tests_dir, match_moves))
        drop(black_a[hit], OFFICIAL)
        drop(white_a[hit], OFFICIAL)
        matches["official_test_games"] = int(hit.sum())
    if competition is not None and splits is not None:
        meta = competition.meta
        split_of = splits.set_index("player_idx")["split"]
        comp_split = split_of.reindex(meta["player_idx"]).to_numpy()
        found = _lookup(prefix_a, _store_keys(competition, match_moves))
        hit = found >= 0
        rec = found[hit]
        # Anything not plainly in train (val, test, missing from the split file)
        # counts as held out.
        held_out = comp_split[rec] != "train"
        swapped = meta["hd"].to_numpy()[rec] >= 2
        on_black = (meta["color"].to_numpy()[rec] == "B") & ~swapped
        games = np.flatnonzero(hit)
        drop(black_a[games[held_out]], VAL_TEST)
        drop(white_a[games[held_out]], VAL_TEST)
        train = ~held_out
        side = np.where(on_black, black_a[games], white_a[games])
        drop(side[train & ~swapped], TRAIN)
        drop(black_a[games[train & swapped]], TRAIN)
        drop(white_a[games[train & swapped]], TRAIN)
        comp_player = meta["player_idx"].to_numpy()[rec]
        links = pd.DataFrame(
            {"name_id": side[train & ~swapped], "player_idx": comp_player[train & ~swapped]}
        )
        matches.update(
            competition_games=int(hit.sum()),
            val_test_split_games=int(held_out.sum()),
            train_split_games=int(train.sum()),
        )
        fox_ha = np.frombuffer(handicap, np.int8)[games]
        fox_rank = np.where(
            on_black,
            np.frombuffer(black_rank, np.int32)[games],
            np.frombuffer(white_rank, np.int32)[games],
        )
        report["hd_vs_ha"] = _crosstab(meta["hd"].to_numpy()[rec], fox_ha)
        report["rank_vs_fox_rank"] = _crosstab(
            meta["rank"].to_numpy()[rec][~swapped],
            np.array(ranks.values, dtype=object)[fox_rank[~swapped]],
        )
    report["matches"] = matches
    if tests_dir is None:
        log.warning("external.tests_dir is unset: official test games are NOT screened out")

    # ---- records of eligible names -----------------------------------------
    valid = np.array([name_is_usable(v, min_intact_chars) for v in names.values], dtype=bool)
    excluded = np.zeros(len(names.values), dtype=bool)
    if exclude_names:
        pattern = re.compile(exclude_names, re.I)
        excluded = np.array([bool(pattern.search(v)) for v in names.values], dtype=bool)
        valid &= ~excluded
    keep_game = usable & first & (black_a != white_a)
    games = np.flatnonzero(keep_game)
    rec_game = np.concatenate([games, games])
    rec_name = np.concatenate([black_a[games], white_a[games]])
    rec_black = np.repeat([True, False], len(games))
    ok = valid[rec_name] & (severity[rec_name] == 0)
    rec_game, rec_name, rec_black = rec_game[ok], rec_name[ok], rec_black[ok]
    below_rank = 0
    if min_rank is not None and len(rec_name):
        levels = np.array([rank_level(v) for v in ranks.values], dtype=np.float64)
        rec_rank = np.where(
            rec_black,
            np.frombuffer(black_rank, np.int32)[rec_game],
            np.frombuffer(white_rank, np.int32)[rec_game],
        )
        median = pd.Series(levels[rec_rank]).groupby(rec_name).median()
        strong = median.index[median.to_numpy() >= min_rank].to_numpy()
        below_rank = int(len(median) - len(strong))
        keep = np.isin(rec_name, strong)
        rec_game, rec_name, rec_black = rec_game[keep], rec_name[keep], rec_black[keep]
    counts = np.bincount(rec_name, minlength=len(names.values))
    eligible = np.flatnonzero(counts >= min_games)
    rng = np.random.default_rng(seed)
    if max_players is not None and len(eligible) > max_players:
        eligible = np.sort(rng.choice(eligible, max_players, replace=False))
    chosen = np.isin(rec_name, eligible)
    rec_game, rec_name, rec_black = rec_game[chosen], rec_name[chosen], rec_black[chosen]
    if max_games_per_player is not None and len(rec_name):
        shuffled = rng.permutation(len(rec_name))
        order = shuffled[np.argsort(rec_name[shuffled], kind="stable")]
        grouped = rec_name[order]
        firsts = np.r_[0, np.flatnonzero(np.diff(grouped)) + 1]
        rank_in_group = np.arange(len(order)) - np.repeat(
            firsts, np.diff(np.r_[firsts, len(order)])
        )
        capped = order[rank_in_group < max_games_per_player]
        rec_game, rec_name, rec_black = rec_game[capped], rec_name[capped], rec_black[capped]

    player_ids = np.array(
        [f"{id_prefix}:{names.values[i]}" for i in range(len(names.values))], dtype=object
    )
    kept_names = np.unique(rec_name)
    by_id = np.argsort(player_ids[kept_names], kind="stable")
    player_idx = np.full(len(names.values), -1, dtype=np.int64)
    player_idx[kept_names[by_id]] = np.arange(len(kept_names))
    order = np.lexsort((rec_game, player_idx[rec_name]))
    rec_game, rec_name, rec_black = rec_game[order], rec_name[order], rec_black[order]

    # ---- write the store ----------------------------------------------------
    length_a = np.frombuffer(length, np.int32)
    with (out_dir / MOVES_FILE).open("wb") as fh:
        if written:
            tmp_moves = np.memmap(tmp_path, dtype=np.uint16, mode="r")
            for g in rec_game:
                fh.write(tmp_moves[start_a[g] : start_a[g] + length_a[g]].tobytes())
            del tmp_moves  # Windows cannot delete a file that is still mapped
    tmp_path.unlink()
    n_moves = length_a[rec_game].astype(np.int64)
    offsets = np.zeros(len(rec_game) + 1, dtype=np.int64)
    np.cumsum(n_moves, out=offsets[1:])
    offsets.tofile(out_dir / OFFSETS_FILE)
    rank_values = np.array(ranks.values, dtype=object)
    label_values = np.array(labels.values, dtype=object)
    side_rank = np.where(
        rec_black,
        np.frombuffer(black_rank, np.int32)[rec_game],
        np.frombuffer(white_rank, np.int32)[rec_game],
    )
    ordinal_a = np.frombuffer(ordinal, np.int32)[rec_game]
    meta = pd.DataFrame(
        {
            "player_id": player_ids[rec_name].astype(str),
            "game_id": [
                f"{label_values[s]}:{o}"
                for s, o in zip(np.frombuffer(label, np.int16)[rec_game], ordinal_a)
            ],
            "rank": rank_values[side_rank].astype(str),
            "color": np.where(rec_black, "B", "W"),
            "hd": np.frombuffer(handicap, np.int8)[rec_game],
            "n_moves": n_moves,
            "player_idx": player_idx[rec_name].astype(np.int32),
            "rank_idx": np.full(len(rec_game), -1, dtype=np.int8),
            "date": np.frombuffer(date, np.int32)[rec_game],
        }
    )
    meta.to_parquet(out_dir / META_FILE, index=False)

    # Every dropped nickname; for train-split matches, which player it is.
    dropped = np.flatnonzero(severity > 0)
    linked = links.groupby(["name_id", "player_idx"]).size().rename("games").reset_index()
    matched = pd.DataFrame(
        {"name_id": dropped, "reason": [REASONS[int(severity[i])] for i in dropped]}
    ).merge(linked, on="name_id", how="left")
    matched.insert(0, "name", [names.values[i] for i in matched["name_id"]])
    matched.drop(columns="name_id").to_csv(out_dir / "matched_names.csv", index=False)

    per_player = np.bincount(player_idx[rec_name]) if len(rec_name) else np.zeros(0, np.int64)
    report.update(
        names_seen=len(names.values),
        names_unusable=int((~valid).sum()),
        names_excluded=int(excluded.sum()),
        names_below_rank=below_rank,
        names_dropped={REASONS[c]: int((severity == c).sum()) for c in REASONS},
        players=len(kept_names),
        records=len(rec_game),
        games_per_player=_quantiles(per_player),
        hd_share=float((meta["hd"] == 1).mean()) if len(meta) else 0.0,
        settings={
            "min_moves": min_moves,
            "min_games": min_games,
            "max_games_per_player": max_games_per_player,
            "max_players": max_players,
            "min_intact_chars": min_intact_chars,
            "match_moves": match_moves,
            "seed": seed,
            "id_prefix": id_prefix,
            "exclude_names": exclude_names,
            "min_rank": min_rank,
        },
    )
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    log.info(
        "external store: %d players, %d records at %s", len(kept_names), len(rec_game), out_dir
    )
    return report


def _crosstab(left: np.ndarray, right: np.ndarray) -> dict:
    """``{left: {right: count}}`` with string keys, for the JSON report."""
    table: dict = {}
    for a, b in zip(left.tolist(), right.tolist()):
        row = table.setdefault(str(a), {})
        row[str(b)] = row.get(str(b), 0) + 1
    return table


def _quantiles(values: np.ndarray) -> dict:
    if not len(values):
        return {}
    qs = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    return dict(zip(("min", "p25", "median", "p75", "max"), (int(q) for q in qs)))
