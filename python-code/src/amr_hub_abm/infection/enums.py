"""Module defining enumerations for pathogen and drug types."""

from enum import IntEnum


class PathogenName(IntEnum):
    """Enumeration of possible pathogen names."""

    OTHER = 0  # other/generic/unknown
    E_COLI = 1  # Escherichia coli
    K_PNEUMONIAE = 2  # Klebsiella pneumoniae
    S_CAPITIS = 3  # Staphylococcus capitis


class DrugName(IntEnum):
    """Enumeration of possible drug names."""

    OTHER = 0  # other/generic/unknown
    AMX = 1  # amoxicillin (vs E. coli, K. pneumoniae)
    AMP = 2  # ampicillin (vs E. coli, S. capitis)
    IPM_CIL = 3  # imipenem/cilastatin (vs K. pneumoniae)
