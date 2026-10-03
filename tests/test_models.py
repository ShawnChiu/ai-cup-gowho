import pytest

torch = pytest.importorskip("torch")

from gowho.features import NUM_CHANNELS  # noqa: E402
from gowho.models import GoWhoModel  # noqa: E402
from gowho.models.heads import ArcFaceHead  # noqa: E402
from gowho.models.sequence import GameEncoder  # noqa: E402


def test_w3_model_forward_and_backward_shapes():
    model = GoWhoModel(
        n_players=5,
        in_channels=NUM_CHANNELS,
        embedding_dim=16,
        cnn_channels=8,
        cnn_blocks=1,
        transformer_layers=1,
        transformer_heads=4,
        transformer_ffn=32,
        max_plies=3,
    )
    frames = torch.randn(2, 3, NUM_CHANNELS, 19, 19)
    embedding, identity_logits, rank_logits = model(frames, torch.tensor([1, 2]))

    assert embedding.shape == (2, 16)
    assert identity_logits.shape == (2, 5)
    assert rank_logits.shape == (2, 10)
    (identity_logits.mean() + rank_logits.mean()).backward()


def test_arcface_head_preserves_non_target_logits():
    head = ArcFaceHead(embedding_dim=4, n_classes=3, scale=10.0, margin=0.2)
    embeddings = torch.randn(2, 4)
    targets = torch.tensor([0, 1])
    with_margin = head(embeddings, targets)
    without_margin = head(embeddings)

    assert with_margin.shape == (2, 3)
    assert torch.allclose(with_margin[0, 1:], without_margin[0, 1:])
    assert torch.allclose(with_margin[1, [0, 2]], without_margin[1, [0, 2]])


def test_arcface_margin_never_rewards_a_badly_wrong_target():
    """Past theta = pi - m the naive cos(theta + m) turns back upwards."""
    import torch.nn.functional as F

    head = ArcFaceHead(embedding_dim=4, n_classes=3, scale=1.0, margin=0.5)
    # An embedding pointing straight away from its own class weight: the worst
    # possible prediction, cosine = -1.
    embeddings = -F.normalize(head.weight)[0:1] * 3.0
    targets = torch.tensor([0])

    with_margin = head(embeddings, targets)
    without_margin = head(embeddings)
    assert with_margin[0, 0] < without_margin[0, 0]


def test_attention_pooling_returns_one_embedding_per_game():
    encoder = GameEncoder(
        in_channels=NUM_CHANNELS,
        embedding_dim=16,
        cnn_channels=8,
        cnn_blocks=1,
        transformer_layers=1,
        transformer_heads=4,
        transformer_ffn=32,
        max_plies=3,
        sequence_pooling="attention",
    )
    frames = torch.randn(2, 3, NUM_CHANNELS, 19, 19)

    embedding = encoder(frames)

    assert embedding.shape == (2, 16)


def test_sequence_pooling_rejects_unknown_mode():
    with pytest.raises(ValueError, match="sequence_pooling"):
        GameEncoder(sequence_pooling="max")


def _board_model(**kwargs):
    return GoWhoModel(
        n_players=5,
        in_channels=NUM_CHANNELS,
        embedding_dim=16,
        cnn_channels=8,
        cnn_blocks=1,
        transformer_layers=1,
        transformer_heads=4,
        transformer_ffn=32,
        max_plies=3,
        **kwargs,
    )


@pytest.mark.parametrize(
    "projection,pool",
    [
        ("flatten", "mean_max"),
        ("bottleneck", "mean_max"),
        ("landing_point", "mean"),
        ("landing_point", "mean_max"),
        ("landing_point", "attention"),
        ("landing_point", "coarse"),
    ],
)
def test_every_board_projection_trains(projection, pool):
    model = _board_model(board_projection=projection, global_pool=pool)
    frames = torch.randn(2, 3, NUM_CHANNELS, 19, 19)

    embedding, identity_logits, _ = model(frames, torch.tensor([1, 2]))

    assert embedding.shape == (2, 16)
    identity_logits.mean().backward()


def test_flatten_keeps_the_old_state_dict_keys():
    """Checkpoints from before board_projection existed have to load as-is."""
    keys = _board_model().encoder.board.state_dict().keys()
    assert {key.split(".")[0] for key in keys} == {
        "stem",
        "blocks",
        "output_norm",
        "projection",
    }


def test_landing_point_reads_the_played_plane_and_maps_a_pass_to_361():
    from gowho.features import C_PLAYED

    board = _board_model(board_projection="landing_point").encoder.board
    x = torch.zeros(2, NUM_CHANNELS, 19, 19)
    x[0, C_PLAYED, 3, 4] = 1.0  # the second board marks nothing: a pass

    assert board.landing_points(x).tolist() == [3 * 19 + 4, 361]
    assert board(x).shape == (2, 16)


def test_unknown_projection_and_pool_are_rejected():
    with pytest.raises(ValueError, match="board_projection"):
        _board_model(board_projection="pool")
    with pytest.raises(ValueError, match="global_pool"):
        _board_model(board_projection="landing_point", global_pool="max")
