"""Periodic-table facts used by the parser and the featurizer.

The model supports the 86 elements from hydrogen (Z=1) to radon (Z=86): exactly the
element columns of the training data, in atomic-number order.
"""

from __future__ import annotations

# Elements H (Z=1) .. Rn (Z=86), in atomic-number order.
ELEMENTS: tuple[str, ...] = (
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
)  # fmt: skip

# Real elements heavier than radon. They are valid chemistry but outside the range the
# model was trained on, so the parser reports them separately from typos.
ELEMENTS_BEYOND_RN: frozenset[str] = frozenset((
    "Fr", "Ra",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
))  # fmt: skip

ATOMIC_NUMBER: dict[str, int] = {symbol: z for z, symbol in enumerate(ELEMENTS, start=1)}

# Last atomic number of each period (row) of the periodic table.
_PERIOD_ENDS = (2, 10, 18, 36, 54, 86)


def period(z: int) -> int:
    """Periodic-table row (1-6) of the element with atomic number z."""
    if not 1 <= z <= 86:
        raise ValueError(f"atomic number {z} is outside the supported range 1-86")
    return next(row for row, last in enumerate(_PERIOD_ENDS, start=1) if z <= last)


def group(z: int) -> int:
    """IUPAC group (column, 1-18). Lanthanides (La-Lu) are placed in group 3."""
    if not 1 <= z <= 86:
        raise ValueError(f"atomic number {z} is outside the supported range 1-86")
    if z == 1:
        return 1
    if z == 2:
        return 18
    row = period(z)
    position = z - _PERIOD_ENDS[row - 2]  # 1-based position within the row
    if row in (2, 3):  # 8-element rows: groups 1-2, then 13-18
        return position if position <= 2 else position + 10
    if row in (4, 5):  # 18-element rows map one-to-one
        return position
    # Row 6: Cs, Ba, then the 15 lanthanides in group 3, then Hf (group 4) .. Rn (group 18)
    if position <= 2:
        return position
    if z <= 71:
        return 3
    return z - 68
