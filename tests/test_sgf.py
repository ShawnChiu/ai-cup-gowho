import numpy as np
import pytest

from gowho.sgf import SgfFormatError, coord_to_point, moves_to_sgf, parse_handicap, parse_moves

SAMPLE = "(;SZ[19];B[pd];W[dp];B[qp];W[dc];B[oq];W[qf])"
SAMPLE_HD = "(;SZ[19]HD[1];B[pd];W[dp];B[qp];W[dc];B[oq];W[qf])"


def test_handicap_tag_is_skipped_by_the_move_parser():
    assert np.array_equal(parse_moves(SAMPLE_HD), parse_moves(SAMPLE))


@pytest.mark.parametrize(
    ("sgf", "expected"),
    [
        (SAMPLE, None),
        (SAMPLE_HD, 1),
        (SAMPLE_HD.replace("HD[1]", "HD[0]"), 0),
        (SAMPLE_HD.replace("HD[1]", "HD[12]"), 12),
    ],
)
def test_parse_handicap(sgf, expected):
    assert parse_handicap(sgf) == expected


def test_round_trip_with_handicap():
    assert moves_to_sgf(parse_moves(SAMPLE_HD), handicap=parse_handicap(SAMPLE_HD)) == SAMPLE_HD


def test_official_record_layout_parses():
    # First record of the official public candidate file, truncated to whole moves.
    sgf = "(;SZ[19]HD[0];B[pp];W[dq];B[pc];W[dd];B[do];W[dl])"
    assert parse_handicap(sgf) == 0
    assert len(parse_moves(sgf)) == 6


@pytest.mark.parametrize(
    "bad",
    [
        "(;SZ[19]HD[];B[pd])",  # empty value
        "(;SZ[19]HD[x];B[pd])",  # non-numeric value
        "(;SZ[19]HD[0]HD[1];B[pd])",  # repeated tag
        "(;SZ[19]KM[6.5];B[pd])",  # any other tag
    ],
)
def test_rejects_malformed_header(bad):
    with pytest.raises(SgfFormatError):
        parse_moves(bad)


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
