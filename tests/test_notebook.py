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


def test_download_cell_tries_drive_before_url():
    nb = nbformat.read(NB, as_version=4)
    src = next(c.source for c in nb.cells if c.cell_type == "code" and "def download(" in c.source)
    assert "drive.mount" in src
    assert '"/content/drive/MyDrive/plantcity_originals_test.zip"' in src
    assert src.index("shutil.copy(DRIVE_ZIP") < src.index("download(URL, DEST)")
    assert src.index("drive.mount") < src.index("download(URL, DEST)")
    compile(src, "download_cell", "exec")


# --- behavioural tests: run the download cell with stubs ---------------------------------------------------
import re  # noqa: E402
import types  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
import zipfile  # noqa: E402

import pytest  # noqa: E402


def _download_src():
    nb = nbformat.read(NB, as_version=4)
    return next(c.source for c in nb.cells if c.cell_type == "code" and "def download(" in c.source)


def _make_zip(path, n=1):
    with zipfile.ZipFile(path, "w") as z:
        for i in range(n):
            z.writestr(f"img{i}.jpg", b"x")


@pytest.fixture
def cell_env(tmp_path, monkeypatch):
    """Returns run(mount_raises=False, drive_zip=None) -> (calls, error) executing the real cell in tmp_path."""
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    drive_path = tmp_path / "drive_copy.zip"

    def run(mount_raises=False, make_drive=None):
        if make_drive:
            make_drive(drive_path)

        def mount(_):
            if mount_raises:
                raise RuntimeError("user denied")

        google = types.ModuleType("google")
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=mount)
        google.colab = colab
        monkeypatch.setitem(sys.modules, "google", google)
        monkeypatch.setitem(sys.modules, "google.colab", colab)
        src = _download_src()
        src = re.sub(r"(?m)^DRIVE_ZIP = .*$", lambda m: f"DRIVE_ZIP = {str(drive_path)!r}", src)
        src = re.sub(r"(?m)^EXPECTED_IMAGES = .*$", "EXPECTED_IMAGES = 1", src)
        ns = {}
        err = None
        try:
            exec(compile(src, "download_cell", "exec"), ns)
        except RuntimeError as e:
            err = e
        return calls, err

    return run, tmp_path


def test_download_cell_valid_drive_zip_skips_network(cell_env):
    run, tmp = cell_env
    calls, err = run(make_drive=lambda p: _make_zip(p, 1))
    assert err is None and calls == []
    assert (tmp / "data/raw/plantcity_originals_test.zip").exists()


def test_download_cell_mount_failure_falls_through(cell_env):
    run, tmp = cell_env
    calls, err = run(mount_raises=True)
    assert len(calls) == 1  # 403 fails fast: no retries
    assert err is not None and "My Drive" in str(err)
    assert not (tmp / "data/raw/plantcity_originals_test.zip").exists()


def test_download_cell_bad_drive_zip_removed(cell_env):
    run, tmp = cell_env
    calls, err = run(make_drive=lambda p: p.write_bytes(b"not a zip"))
    assert len(calls) == 1
    assert err is not None and "My Drive" in str(err)
    assert not (tmp / "data/raw/plantcity_originals_test.zip").exists()


def test_download_cell_truncated_zip_is_not_ok(cell_env):
    run, tmp = cell_env

    def make(p):
        _make_zip(p, 1)
        p.write_bytes(p.read_bytes()[:-10])  # truncated central directory

    calls, err = run(make_drive=make)
    assert err is not None and len(calls) == 1
