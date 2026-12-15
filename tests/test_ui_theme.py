import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import ui_style as T


def test_bar_width_clamped():
    assert "width:100.0%" in T.bar_html("x", 7.5)
    assert "width:0.0%" in T.bar_html("x", -3)
    assert "width:0.0%" in T.bar_html("x", float("nan"))
    assert "width:45.0%" in T.bar_html("x", 0.45)


def test_dynamic_text_escaped():
    evil = '<script>alert(1)</script>'
    for html in (T.bar_html(evil, 0.5), T.badge_html("healthy", evil),
                 T.result_card_html(evil, "healthy", evil, crop=evil, confidence=0.9),
                 T.card_html(evil, evil, evil), T.metrics_html([(evil, evil)]),
                 T.hero_html(evil, evil), T.matches_card_html(evil, [dict(name=evil, probability=0.1, prevention=[evil])])):
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


def test_unknown_badge_kind_falls_back():
    assert 'class="k-badge uncertain"' in T.badge_html('x" onload="y', "t")


def test_result_card_unknown_kind_falls_back():
    html = T.result_card_html("L", 'x" onload="y', "badge")
    assert "onload" not in html.split("k-result")[1].split(">")[0]
    assert 'k-result uncertain"' in html
    assert 'k-result healthy"' in T.result_card_html("L", "healthy", "b")
