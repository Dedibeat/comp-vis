"""Shared scene/manifest identifiers; the original 25 small scenes stay unchanged."""
SURFACES = ("oak", "linen", "slate", "marble", "terrazzo")


def surface(tier, index):
    if tier == "small" and index >= 25:
        return SURFACES[(index - 25) % len(SURFACES)]
    return None
