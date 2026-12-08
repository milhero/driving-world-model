from tools.style_check import find_violations


def rules(text, kind="markdown"):
    return [v.rule for v in find_violations(text, kind)]


def test_em_dash_is_rejected():
    assert rules("a \N{EM DASH} b") == ["R1"]


def test_spaced_en_dash_is_rejected_but_ranges_pass():
    assert rules("a \N{EN DASH} b") == ["R2"]
    assert rules("pages 3\N{EN DASH}5") == []


def test_emoji_and_banned_phrase():
    assert rules("done \U0001F680") == ["R3"]
    assert rules("We leverage a model.") == ["R4"]  # style: ignore
    assert rules("We LEVERAGE a model.") == ["R4"]  # style: ignore


def test_first_person_only_in_markdown_prose():
    assert rules("I trained the model.") == ["R5"]
    assert rules("That is my result.") == ["R5"]
    assert rules("Use `I` as the identity.") == []
    assert rules("x = I + 1", kind="code") == []
    assert rules("Text\n```\nI = 1\n```\nMore text") == []
    assert rules("The I/O layer and the PID controller.") == []


def test_clean_text_passes():
    assert rules("The model is trained on 400 episodes.") == []


def test_violation_reports_line_and_excerpt():
    (v,) = find_violations("fine\nbad \N{EM DASH} line\n", "code")
    assert v.line == 2 and v.rule == "R1" and "bad" in v.excerpt


def test_ignore_marker_skips_a_line():
    assert rules("a \N{EM DASH} b  <!-- style: ignore -->") == []


def test_more_first_person_forms_are_rejected():
    assert rules("Later I'll train it.") == ["R5"]
    assert rules("Later I\N{RIGHT SINGLE QUOTATION MARK}ll train it.") == ["R5"]
    assert rules("It surprised me.") == ["R5"]
    assert rules("The work was done by myself.") == ["R5"]
    assert rules("The time is measured.") == []


def test_stars_and_flags_count_as_emoji():
    assert rules("great \N{WHITE MEDIUM STAR}") == ["R3"]
    assert rules("made in \U0001F1E9\U0001F1EA") == ["R3"]


def test_a_fence_is_only_closed_by_its_own_marker():
    text = "```\n~~~\nI = 1\n```\nI wrote this.\n"
    assert [(v.line, v.rule) for v in find_violations(text, "markdown")] == [(5, "R5")]
