import numpy as np
import pytest

from gowho.sgf import SgfFormatError, coord_to_point, moves_to_sgf, parse_moves

SAMPLE = "(;SZ[19];B[pd];W[dp];B[qp];W[dc];B[oq];W[qf])"


def test_parses_coordinates_column_then_row():
    # B[pd] -> column 'p' (15), row 'd' (3)
    assert parse_moves(SAMPLE)[0] == coord_to_point(3, 15)


def test_round_trip_is_exact():
    assert moves_to_sgf(parse_moves(SAMPLE)) == SAMPLE


def test_tolerates_the_crlf_the_csvs_carry():
    assert np.array_equal(parse_moves(SAMPLE + "\r\n"), parse_moves(SAMPLE))


@pytest.mark.parametrize(
    "bad",
    [
        "(;SZ[9];B[pd])",  # wrong board size
        "(;SZ[19];B[pd];B[dp])",  # colours do not alternate
        "(;SZ[19];W[pd];B[dp])",  # does not start with black
        "(;SZ[19];B[tt])",  # off-board, which is how a pass would look
        "(;SZ[19];B[pd]",  # unterminated
    ],
)
def test_rejects_anything_off_format(bad):
    with pytest.raises(SgfFormatError):
        parse_moves(bad)
