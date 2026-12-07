"""UI behaviour tests using Streamlit's AppTest (runs the real app.py)."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

import config
from components.overview import _sex_distribution_data
from modules.validation import build_flags
from tests.conftest import make_df


@pytest.fixture
def app(monkeypatch):
    """App with the bundled sample enabled, so audit behaviour can be tested without a file picker."""
    if not config.DEFAULT_DATA_PATH.exists():
        pytest.skip("sample data missing")
    monkeypatch.setattr(config, "AUTOLOAD_SAMPLE", True)
    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=90)
    return at.run()


def test_app_starts_empty_and_waits_for_an_upload():
    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=90).run()
    assert not at.exception
    assert config.AUTOLOAD_SAMPLE is False
    assert at.session_state["dataset"] is None
    assert any("No dataset loaded yet" in i.value for i in at.info)
    assert "Records" not in [m.label for m in at.metric]
    assert not [b for b in at.button if b.label == "Run audit"]  # no audit controls without data


def _labels(at):
    return [m.label for m in at.metric]


def test_all_three_tabs_render_without_errors(app):
    assert not app.exception
    assert [t.label for t in app.tabs] == config.TAB_LABELS
    assert app.selectbox(key="ctl_comparison").options == ["Group", "Sex", "Age bands"]
    assert any(
        "Upload a CSV with the columns: patient_id, group, sex, age, severity, label, score"
        in element.value
        for element in app.markdown
    )


def test_overview_shows_real_counts(app):
    values = {m.label: m.value for m in app.metric}
    assert values["Records"] == "1,600" and values["Columns"] == "7" and values["Source"] == "Bundled sample"
    assert any(e.label == "Understanding the Dataset" for e in app.expander)


def test_sex_chart_counts_observed_categories_not_fixed_labels():
    df = make_df([
        {"sex": "Female"}, {"sex": "F"}, {"sex": "Male"}, {"sex": "M"},
        {"sex": "Other"}, {"sex": None},
    ])
    labels, values = _sex_distribution_data(build_flags(df))
    assert labels == ["Female", "Male", "Other"]
    assert values == [2, 2, 1]


def test_no_results_before_first_audit(app):
    assert any("No audit has been run yet" in i.value for i in app.info)
    assert "Records analyzed" not in _labels(app)
    assert app.session_state["audit_result"] is None


def test_run_audit_then_threshold_change_makes_it_stale(app):
    app.button(key="run_audit").click().run()
    assert not app.exception
    assert app.session_state["audit_result"] is not None
    assert {"Records analyzed", "Accuracy", "Sensitivity", "Specificity"} <= set(_labels(app))
    assert {"Demographic parity gap", "Equal opportunity gap", "Equalized odds gap"} <= set(_labels(app))
    assert app.session_state["pdf_cache"] is not None
    first_id = app.session_state["audit_result"].audit_id

    app.slider(key="ctl_threshold").set_value(0.30).run()
    assert any("Audit needs updating" in w.value for w in app.warning)
    assert "Records analyzed" not in _labels(app)          # stale results are hidden
    assert not [d for d in app.get("download_button") if not d.proto.disabled]  # PDF export disabled
    assert app.session_state["audit_result"].audit_id == first_id  # unchanged until re-run

    app.button(key="run_audit").click().run()
    assert not any("Audit needs updating" in w.value for w in app.warning)
    assert app.session_state["audit_result"].settings.threshold == 0.30
    assert app.session_state["audit_result"].audit_id != first_id
    assert [d for d in app.get("download_button") if not d.proto.disabled]  # enabled again


def test_comparison_change_invalidates_and_rerun_updates_table(app):
    app.button(key="run_audit").click().run()
    app.selectbox(key="ctl_comparison").select("Sex").run()
    assert any("Audit needs updating" in w.value for w in app.warning)
    app.button(key="run_audit").click().run()
    names = [str(n) for t in app.table for n in t.value.index]
    assert "Female" in names and "Male" in names


@pytest.mark.parametrize(
    ("comparison", "expected_limitation"),
    [
        ("Sex", "Sex categories reflect the recorded values in this dataset"),
        ("Age bands", "Age bands are analytical categories defined by the selected age boundaries"),
    ],
)
def test_audit_report_limitations_match_comparison(app, comparison, expected_limitation):
    app.selectbox(key="ctl_comparison").select(comparison).run()
    app.button(key="run_audit").click().run()

    report_text = "\n".join(element.value for element in app.markdown)
    assert expected_limitation in report_text
    assert "Group values are treated as the categories recorded in the dataset." not in report_text


def test_invalid_age_boundaries_are_reported_and_block_run(app):
    app.selectbox(key="ctl_comparison").select("Age bands").run()
    app.text_input(key="age_starts_text").set_value("abc").run()
    assert any("whole numbers" in e.value for e in app.error)
    app.button(key="run_audit").click().run()
    assert app.session_state["audit_result"] is None


def test_report_tab_blocked_until_audit_exists(app):
    assert any("No completed audit yet" in i.value for i in app.info)
    app.button(key="run_audit").click().run()
    assert any("Audit status: current" in s.value for s in app.success)


def test_navigation_button_switches_tab(app):
    app.button(key="go_audit").click().run()
    assert app.session_state[config.TAB_KEY] == config.TAB_AUDIT


def _upload_script():
    import streamlit as st
    from components import state

    class FakeUpload:
        def __init__(self, name, raw):
            self.name, self._raw = name, raw

        def getvalue(self):
            return self._raw

    state.init_state()
    good = b"patient_id,group,sex,age,severity,label,score\nP1,Group A,F,30,0.1,1,0.9\nP2,Group B,M,40,0.2,0,0.1\n"
    bad = b"patient_id,group,sex,age\nP1,Group A,F,30\n"  # no label / score columns
    state.sync_dataset(FakeUpload("mine.csv", good))
    st.session_state["after_good"] = (st.session_state.dataset.filename, st.session_state.dataset.n_rows,
                                      st.session_state.validation.can_audit)
    state.sync_dataset(FakeUpload("bad.csv", bad))
    st.session_state["after_bad"] = (st.session_state.dataset.filename, st.session_state.validation.can_audit,
                                     list(st.session_state.validation.missing_required))
    state.sync_dataset(FakeUpload("empty.csv", b""))
    st.session_state["after_empty"] = (st.session_state.dataset, st.session_state.load_error)
    state.sync_dataset(FakeUpload("mine.csv", good))
    st.session_state["audit_result"] = "pretend-audit"
    state.sync_dataset(None)  # uploader cleared: the app forgets the data and the audit
    st.session_state["after_clear"] = (st.session_state.dataset, st.session_state.audit_result)


def test_upload_flow_replaces_dataset_and_clears_audit():
    at = AppTest.from_function(_upload_script, default_timeout=60).run()
    assert not at.exception
    assert at.session_state["after_good"] == ("mine.csv", 2, True)
    assert at.session_state["after_bad"] == ("bad.csv", False, ["label", "score"])
    dataset, error = at.session_state["after_empty"]
    assert dataset is None and "empty" in error.lower()
    assert at.session_state["after_clear"] == (None, None)
