"""Explicit study-area exclusions without removing contextual geometry."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from amr_hub_abm.exceptions import InvalidDefinitionError

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class StudyScope:
    """Case-insensitive exclusions of canonical room codes and their prefixes."""

    excluded_room_codes: tuple[str, ...] = ()
    excluded_room_prefixes: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config_data: Mapping[str, object]) -> StudyScope:
        """Read optional exclusions, rejecting malformed or misspelled settings."""
        if "study_scope" not in config_data:
            return cls()
        source = config_data["study_scope"]
        fields = {"excluded_room_codes", "excluded_room_prefixes"}
        if not isinstance(source, dict) or set(source).difference(fields):
            msg = "'study_scope' must be a mapping of excluded_room_codes/prefixes."
            raise InvalidDefinitionError(msg)
        return cls(
            excluded_room_codes=_codes(source.get("excluded_room_codes", [])),
            excluded_room_prefixes=_codes(source.get("excluded_room_prefixes", [])),
        )

    def excludes(self, room_code: object) -> bool:
        """Return whether a known canonical code matches an explicit exclusion."""
        if not isinstance(room_code, str):
            return False
        code = room_code.casefold()
        return code in tuple(
            value.casefold() for value in self.excluded_room_codes
        ) or code.startswith(
            tuple(value.casefold() for value in self.excluded_room_prefixes)
        )


def _codes(value: object) -> tuple[str, ...]:
    """Validate a YAML list without accepting blank, wildcard or path values."""
    if not isinstance(value, list) or any(
        not isinstance(code, str) or re.fullmatch(r"[A-Za-z0-9_]+", code) is None
        for code in value
    ):
        msg = "Study-scope exclusions must be lists of non-empty room-code strings."
        raise InvalidDefinitionError(msg)
    return tuple(dict.fromkeys(code.casefold() for code in value))
