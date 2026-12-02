"""Synthetic configuration checks for explicit study-area exclusions."""

import pytest

from amr_hub_abm.exceptions import InvalidDefinitionError
from amr_hub_abm.study_scope import StudyScope


def test_scope_defaults_to_no_exclusions() -> None:
    """An existing configuration retains every room by default."""
    assert not StudyScope.from_config({}).excludes("B08XY777")


@pytest.mark.parametrize(
    "source",
    [
        None,
        [],
        "B08XY777",
        {"exclude_rooms": []},
        {"excluded_room_codes": "B08XY777"},
        {"excluded_room_codes": [None]},
        {"excluded_room_codes": [""]},
        {"excluded_room_prefixes": ["*"]},
        {"excluded_room_codes": [" B08XY777"]},
    ],
)
def test_scope_rejects_malformed_exclusions(source: object) -> None:
    """Typos and invalid values must not silently disable study filtering."""
    with pytest.raises(InvalidDefinitionError, match="scope"):
        StudyScope.from_config({"study_scope": source})


@pytest.mark.parametrize(
    ("code", "excluded"),
    [
        ("b08xy777A", True),
        ("B08DL001", True),
        ("B08XY777", False),
        ("B08XY777B", False),
        ("B09DL001", False),
        (None, False),
    ],
)
def test_scope_matches_only_explicit_codes_and_prefixes(
    code: object, *, excluded: bool
) -> None:
    """Suffixes remain distinct and prefix matching is case-insensitive."""
    scope = StudyScope.from_config(
        {
            "study_scope": {
                "excluded_room_codes": ["B08XY777a"],
                "excluded_room_prefixes": ["B08DL"],
            }
        }
    )
    assert scope.excludes(code) is excluded
    assert StudyScope(("B08XY777A",), ("B08DL",)).excludes(code) is excluded
