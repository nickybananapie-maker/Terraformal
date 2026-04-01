"""
Floor plan tokenizer.
Converts parsed blueprint data into discrete token sequences
suitable for transformer training.

Token format (each element is a fixed-width tuple):
  [TYPE, X0, Y0, X1, Y1, W, H, ATTR1, ATTR2]
where coordinates are quantised to a fixed grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np


class TokenType(IntEnum):
    PAD = 0
    BOS = 1    # beginning of sequence
    EOS = 2    # end of sequence
    SEP = 3    # room separator
    ROOM = 4
    WALL = 5
    DOOR = 6
    WINDOW = 7
    STAIR = 8
    COLUMN = 9
    BEAM = 10
    FLOOR = 11
    CEILING = 12
    BALCONY = 13
    GARAGE = 14
    KITCHEN = 15
    BATHROOM = 16
    # Coordinate / value tokens start at 256
    _COORD_OFFSET = 256


COORD_BINS = 256       # quantise [0, max_dim] into 256 bins
MAX_DIM_MM = 50_000    # 50 metres max plan dimension


def _quantise(value_mm: float) -> int:
    """Quantise a mm coordinate into [0, COORD_BINS-1]."""
    v = max(0.0, min(float(value_mm), MAX_DIM_MM))
    return int(v / MAX_DIM_MM * (COORD_BINS - 1))


def _dequantise(token: int) -> float:
    """Recover mm value from a quantised token."""
    return token / (COORD_BINS - 1) * MAX_DIM_MM


@dataclass
class FloorPlanToken:
    type: TokenType
    x0: int = 0   # quantised
    y0: int = 0
    x1: int = 0
    y1: int = 0
    attr1: int = 0   # e.g. door swing direction, window type
    attr2: int = 0   # e.g. floor number, material index

    def to_tuple(self) -> tuple[int, ...]:
        return (int(self.type), self.x0, self.y0, self.x1, self.y1, self.attr1, self.attr2)

    @classmethod
    def from_tuple(cls, t: tuple[int, ...]) -> "FloorPlanToken":
        return cls(
            type=TokenType(t[0]),
            x0=t[1], y0=t[2],
            x1=t[3], y1=t[4],
            attr1=t[5], attr2=t[6],
        )


TOKEN_DIM = 7   # number of fields per token


class FloorPlanTokenizer:
    """
    Converts a normalised floor plan dict into a token sequence and back.

    Expected input dict format:
    {
        "rooms": [
            {
                "label": "bedroom",
                "bbox": [x0_mm, y0_mm, x1_mm, y1_mm],
                "elements": [
                    {"type": "door", "bbox": [...], "attr1": 0, "attr2": 0},
                    {"type": "window", "bbox": [...], "attr1": 0, "attr2": 0},
                ]
            }
        ]
    }
    """

    LABEL_TO_TYPE: dict[str, TokenType] = {
        "room": TokenType.ROOM,
        "bedroom": TokenType.ROOM,
        "living": TokenType.ROOM,
        "kitchen": TokenType.KITCHEN,
        "bathroom": TokenType.BATHROOM,
        "garage": TokenType.GARAGE,
        "balcony": TokenType.BALCONY,
        "wall": TokenType.WALL,
        "door": TokenType.DOOR,
        "window": TokenType.WINDOW,
        "stair": TokenType.STAIR,
        "column": TokenType.COLUMN,
        "beam": TokenType.BEAM,
        "floor": TokenType.FLOOR,
        "ceiling": TokenType.CEILING,
    }

    def encode(self, plan: dict[str, Any]) -> list[tuple[int, ...]]:
        """Encode a floor plan dict to a list of token tuples."""
        tokens: list[tuple[int, ...]] = []
        tokens.append(FloorPlanToken(TokenType.BOS).to_tuple())

        for room in plan.get("rooms", []):
            label = room.get("label", "room").lower()
            ttype = self._resolve_type(label)
            bbox = room.get("bbox", [0, 0, 0, 0])
            tokens.append(FloorPlanToken(
                type=ttype,
                x0=_quantise(bbox[0]),
                y0=_quantise(bbox[1]),
                x1=_quantise(bbox[2]),
                y1=_quantise(bbox[3]),
            ).to_tuple())

            for elem in room.get("elements", []):
                etype = self._resolve_type(elem.get("type", "wall"))
                ebbox = elem.get("bbox", [0, 0, 0, 0])
                tokens.append(FloorPlanToken(
                    type=etype,
                    x0=_quantise(ebbox[0]),
                    y0=_quantise(ebbox[1]),
                    x1=_quantise(ebbox[2]),
                    y1=_quantise(ebbox[3]),
                    attr1=elem.get("attr1", 0),
                    attr2=elem.get("attr2", 0),
                ).to_tuple())

            tokens.append(FloorPlanToken(TokenType.SEP).to_tuple())

        tokens.append(FloorPlanToken(TokenType.EOS).to_tuple())
        return tokens

    def decode(self, tokens: list[tuple[int, ...]]) -> dict[str, Any]:
        """Decode a token sequence back into a floor plan dict."""
        rooms: list[dict[str, Any]] = []
        current_room: dict[str, Any] | None = None

        for t in tokens:
            tok = FloorPlanToken.from_tuple(t)

            if tok.type in (TokenType.BOS, TokenType.EOS, TokenType.PAD):
                continue

            if tok.type == TokenType.SEP:
                if current_room is not None:
                    rooms.append(current_room)
                current_room = None
                continue

            bbox = [
                _dequantise(tok.x0),
                _dequantise(tok.y0),
                _dequantise(tok.x1),
                _dequantise(tok.y1),
            ]

            if tok.type in (
                TokenType.ROOM, TokenType.KITCHEN, TokenType.BATHROOM,
                TokenType.GARAGE, TokenType.BALCONY,
            ):
                current_room = {
                    "label": tok.type.name.lower(),
                    "bbox": bbox,
                    "elements": [],
                }
            elif current_room is not None:
                current_room["elements"].append({
                    "type": tok.type.name.lower(),
                    "bbox": bbox,
                    "attr1": tok.attr1,
                    "attr2": tok.attr2,
                })

        if current_room is not None:
            rooms.append(current_room)

        return {"rooms": rooms}

    def _resolve_type(self, label: str) -> TokenType:
        for key, ttype in self.LABEL_TO_TYPE.items():
            if key in label:
                return ttype
        return TokenType.ROOM

    def tokens_to_array(self, tokens: list[tuple[int, ...]]) -> np.ndarray:
        """Stack token tuples into (seq_len, TOKEN_DIM) int32 array."""
        return np.array(tokens, dtype=np.int32)

    def array_to_tokens(self, arr: np.ndarray) -> list[tuple[int, ...]]:
        return [tuple(int(x) for x in row) for row in arr]
