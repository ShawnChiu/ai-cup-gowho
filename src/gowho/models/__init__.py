"""CNN + Transformer + ArcFace model for player identification.

Target shape, sized for an 8 GB GPU:

    encoder.py   8 pre-activation residual blocks x 128ch over 19x19 -> 256-d per position
    sequence.py  4-layer Transformer over the K sampled plies -> 256-d per game
    heads.py     ArcFace over the 8,007 training identities + a 10-way rank head

The rank head is not an afterthought: a soft rank prior cuts the effective
candidate set from 400 to roughly 40 at inference (see gowho.matching), and it is
also most of what competition 2 asks for.
"""

from .heads import ArcFaceHead
from .model import GoWhoModel
from .sequence import GameEncoder

__all__ = ["ArcFaceHead", "GameEncoder", "GoWhoModel"]
