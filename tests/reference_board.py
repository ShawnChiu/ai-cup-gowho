"""A deliberately naive Go implementation, used only to check the fast one.

Written from scratch with python sets and no shared code with
:mod:`gowho.board`, so agreement between the two is real evidence rather than a
test of whether numba compiled.
"""

from __future__ import annotations

BOARD_SIZE = 19


def neighbours(point: int) -> list[int]:
    row, col = divmod(point, BOARD_SIZE)
    out = []
    if row > 0:
        out.append(point - BOARD_SIZE)
    if row < BOARD_SIZE - 1:
        out.append(point + BOARD_SIZE)
    if col > 0:
        out.append(point - 1)
    if col < BOARD_SIZE - 1:
        out.append(point + 1)
    return out


def group_and_liberties(board: dict[int, int], point: int) -> tuple[set[int], set[int]]:
    colour = board[point]
    group, liberties, frontier = {point}, set(), [point]
    while frontier:
        current = frontier.pop()
        for neighbour in neighbours(current):
            value = board.get(neighbour, 0)
            if value == 0:
                liberties.add(neighbour)
            elif value == colour and neighbour not in group:
                group.add(neighbour)
                frontier.append(neighbour)
    return group, liberties


def play(board: dict[int, int], point: int, colour: int) -> tuple[int, int, bool]:
    """Place a stone, returning ``(ko_point, captured, is_suicide)``."""
    board[point] = colour
    opponent = 3 - colour

    captured: set[int] = set()
    for neighbour in neighbours(point):
        if board.get(neighbour, 0) == opponent:
            group, liberties = group_and_liberties(board, neighbour)
            if not liberties:
                captured |= group
    for stone in captured:
        del board[stone]

    own_group, own_liberties = group_and_liberties(board, point)

    ko = -1
    if len(captured) == 1 and len(own_group) == 1 and len(own_liberties) == 1:
        ko = next(iter(captured))
    return ko, len(captured), not own_liberties


def replay(moves, upto: int) -> tuple[dict[int, int], int]:
    board: dict[int, int] = {}
    ko = -1
    for ply in range(upto):
        colour = 1 if ply % 2 == 0 else 2
        ko, _captured, suicide = play(board, int(moves[ply]), colour)
        if suicide:
            raise ValueError(f"suicide at ply {ply}")
    return board, ko


def board_array(board: dict[int, int]) -> list[int]:
    out = [0] * (BOARD_SIZE * BOARD_SIZE)
    for point, colour in board.items():
        out[point] = colour
    return out


def liberty_array(board: dict[int, int]) -> list[int]:
    out = [0] * (BOARD_SIZE * BOARD_SIZE)
    seen: set[int] = set()
    for point in board:
        if point in seen:
            continue
        group, liberties = group_and_liberties(board, point)
        seen |= group
        for stone in group:
            out[stone] = len(liberties)
    return out
