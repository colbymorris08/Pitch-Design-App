"""Project vertical approach angle for a middle-middle pitch."""

from __future__ import annotations

import math

MOUND_TO_PLATE_FT = 60.5
PLATE_FRONT_FT = 17.0 / 12.0
MIDDLE_MIDDLE_Z_FT = 2.5  # ~belt-high middle of zone


def project_vaa_middle_middle(
    release_height_ft: float,
    extension_ft: float,
    *,
    plate_z_ft: float = MIDDLE_MIDDLE_Z_FT,
) -> float:
    """
    Chord-style VAA (degrees) for a pitch aimed middle-middle.

    Uses release height + extension only (movement affects flight path slightly;
    for design work the chord estimate is stable and matches the Streamlit
    high/low VAA heuristic directionally). Negative = downward.
    """
    dy = max(MOUND_TO_PLATE_FT - float(extension_ft) - PLATE_FRONT_FT, 0.25)
    dz = float(plate_z_ft) - float(release_height_ft)
    return math.degrees(math.atan2(dz, dy))


def classify_vaa_high_low(fb_ivb: float, release_height: float) -> str:
    """Retained from pdcode.py / test.py decision-tree VAA guardrail."""
    if (
        (fb_ivb > 12 and release_height < 5.0)
        or (fb_ivb > 14 and release_height < 5.5)
        or (fb_ivb > 17 and 5.5 <= release_height <= 6.1)
        or (fb_ivb > 19 and release_height > 6.1)
    ):
        return "High"
    return "Low"
