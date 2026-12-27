"""The app's styles must beat Gradio's in any loading order: on Spaces, Gradio's own load last."""
import re

from ai_news import ui

STRONG = ".gradio-container.gradio-container .contain "


def test_rules_get_a_stronger_copy():
    out = ui.outrank_gradio(".a, .b:not(.c, .d) { color:red; }")
    assert out.endswith("\n.a, .b:not(.c, .d) { color:red; }")  # after its copy, never before
    assert f"{STRONG}.a, {STRONG}.b:not(.c, .d) {{ color:red; }}" in out


def test_media_rules_stay_inside_their_media_query():
    css = "@media (max-width: 9px) { .a { top:0; } .b { top:1px; } }\n.c { top:2px; }"
    copy = ui.outrank_gradio(css).removesuffix(css)
    media, rest = copy.split("\n}\n", 1)
    assert media.startswith("@media (max-width: 9px)")
    assert f"{STRONG}.a {{ top:0; }}" in media and f"{STRONG}.b {{ top:1px; }}" in media
    assert f"{STRONG}.c {{ top:2px; }}" in rest and STRONG + ".a" not in rest


def test_variables_and_keyframes_are_not_copied():
    css = (':root { --x:1; }\n.dark { --x:2; }\nhtml[data-nv-theme="mono"], html[data-nv-theme="mono"] .dark { --x:3; }\n'
           "@keyframes grow { from { top:0; } to { top:1px; } }\n/* .gone { top:0; } */")
    assert ui.outrank_gradio(css).strip() == css


def test_page_wide_rules_only_win_a_tie():
    assert "html body .gradio-container a { color:red; }\n" in ui.outrank_gradio(".gradio-container a { color:red; }")


def test_the_page_uses_the_stronger_copies():
    for sel in (".nv-item a.t", ".nv-masthead h1", ".nv-map-reset", ".nv-refs ol"):
        assert STRONG + sel in ui.CSS, sel
    assert ui.CSS.count("{") == ui.CSS.count("}")
    assert not re.search(r"\.contain (:root|html|\.dark)", ui.CSS.split(STRONG, 1)[1])


def test_theme_corner_sizes_and_code_font_are_restated():
    line = ui.theme_vars_css(ui.theme())
    assert ui.CSS.endswith(line) and line.startswith("html:root { ")
    assert "--radius-sm:2px;" in line and "--font-mono:ui-monospace, monospace;" in line
    assert "radius-size" not in line
