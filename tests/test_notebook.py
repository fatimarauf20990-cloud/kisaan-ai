import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_colab_notebook as B  # noqa: E402

NB = ROOT / "notebooks" / "kisaan_ai_colab.ipynb"


def test_notebook_valid():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)


def test_notebook_up_to_date():
    assert NB.read_text(encoding="utf-8") == B.render(), "run: python tools/build_colab_notebook.py"


def test_embedded_files_match_source():
    nb = nbformat.read(NB, as_version=4)
    written = {}
    for c in nb.cells:
        if c.cell_type == "code" and c.source.startswith("%%writefile "):
            head, _, body = c.source.partition("\n")
            written[Path(head.split(maxsplit=1)[1]).name] = body
    expected = {p.name for p in (ROOT / "src" / "kisaan").glob("*.py")} | {"disease_info.json"}
    assert set(written) == expected
    for name, body in written.items():
        assert body == (ROOT / "src" / "kisaan" / name).read_text(encoding="utf-8"), name


def test_pipeline_cells_fail_loudly():
    nb = nbformat.read(NB, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code" and not c.source.startswith("%%writefile")]
    assert not any(line.startswith("!python") for src in code for line in src.splitlines())
    setup = next(s for s in code if "def run(" in s)
    assert "check=True" in setup and "capture_output" not in setup.split("def run(")[1]
    assert 'os.environ.get("PYTHONPATH"' in setup
    assert any("keras.__version__" in s for s in code)
    assert any('run("kisaan.train"' in s for s in code)
