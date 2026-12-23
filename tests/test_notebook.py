"""Guards for notebook.ipynb, the document peer reviewers read first.

These checks read the saved notebook file (no code is executed), so they are fast.
They catch the two classic notebook mistakes before they reach GitHub:
an error output left in a cell, and cells that were run out of order (outputs that a
fresh top-to-bottom run might not reproduce). `make notebook` re-runs it cleanly.
"""

from __future__ import annotations

import json

import pytest

from superconductor_tc.config import PROJECT_ROOT

NOTEBOOK = PROJECT_ROOT / "notebook.ipynb"


@pytest.fixture(scope="module")
def code_cells() -> list[dict]:
    if not NOTEBOOK.exists():
        pytest.skip("notebook.ipynb not found")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_no_cell_has_an_error_output(code_cells):
    errors = [
        f"cell {i}: {output.get('ename')}: {output.get('evalue')}"
        for i, cell in enumerate(code_cells, start=1)
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    assert not errors, "Notebook has error outputs; run `make notebook`.\n" + "\n".join(errors)


def test_cells_were_run_top_to_bottom_in_one_session(code_cells):
    counts = [cell.get("execution_count") for cell in code_cells]
    assert None not in counts, "Some code cells were never run; run `make notebook`."
    assert counts == list(range(1, len(counts) + 1)), (
        f"Cells were run out of order (execution counts {counts[:8]}...); run `make notebook`."
    )
