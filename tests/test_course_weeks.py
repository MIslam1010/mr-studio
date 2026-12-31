"""Course weeks of SBEG 461 (mrstudio.course_weeks): the data, and the buttons of the Lessons page's weeks view."""
from __future__ import annotations

import os
import re
import time

import pytest

from mrstudio import course_weeks as CW
from mrstudio import kmap_links as kl
from mrstudio import problems as P

BOOK_SECTIONS = [f"8.{k}" for k in range(1, 11)] + [f"9.{k}" for k in range(1, 6)] + [f"10.{k}" for k in range(1, 10)]
#: MR sections of every week, as in the course's weekly schedule
SCHEDULE = {1: "3.5 4.3 5.5 8.1.1", 2: "8.1.2 8.1.3 8.1.4", 3: "8.2 8.3", 4: "8.4 8.5", 5: "8.6 8.7", 6: "8.8 8.9",
            7: "9.1 9.2 9.3", 8: "8.1 8.2 8.3 8.4 8.5 8.6 8.7 8.8 8.9", 9: "9.4", 10: "10.1 10.2",
            11: "10.3 10.4 10.5", 12: "10.6 10.7 10.8", 13: "", 14: "8.10 9.5 10.9"}


# ----------------------------------------------------------------------------- data
def test_weeks_follow_the_schedule():
    assert [w.number for w in CW.WEEKS] == list(range(1, 15))
    assert {w.number: " ".join(w.section_numbers) for w in CW.WEEKS} == SCHEDULE
    for w in CW.WEEKS:
        assert w.title and w.label.startswith(f"Week {w.number} ")
        assert w.sections or w.note, w.number               # a week without sections says so


@pytest.mark.parametrize("sec", BOOK_SECTIONS)
def test_every_section_of_chapters_8_to_10_has_a_week(sec):
    assert CW.weeks_for_section(sec)


def test_every_section_is_used_and_lookups_work():
    assert {n for w in CW.WEEKS for n in w.section_numbers} == set(CW.SECTIONS)
    assert CW.weeks_for_section("8.1") == [1, 2, 8] and CW.weeks_for_section("9.4") == [9]
    assert CW.weeks_for_section("10.1") == [10] and CW.weeks_for_section("12.1") == []
    assert CW.get_week(9).section_numbers == ("9.4",)
    with pytest.raises(KeyError):
        CW.get_week(15)


@pytest.mark.parametrize("sec", list(CW.SECTIONS))
def test_section_targets_exist(sec):
    import importlib
    from mrstudio.gui.app import TABS
    from mrstudio.robots import ROBOTS
    s = CW.SECTIONS[sec]
    mods = {c: m for m, c in TABS}
    assert s.tabs and s.tabs[0].tab == kl.tab_for_section(sec)[0]      # the same tab as the Knowledge Map
    assert len({t.tab for t in s.tabs}) == len(s.tabs)
    for t in s.tabs:
        assert t.tab in mods
        if t.robot is not None:
            assert t.robot in ROBOTS
            assert getattr(importlib.import_module(mods[t.tab]), t.tab).uses_serial_robot
    chapter = sec.split(".")[0]
    for p in s.practice:
        assert p.topic in P.TOPICS and p.difficulty in P.DIFFICULTIES
        assert f"(Ch. {chapter})" in P.TOPICS[p.topic]["title"]        # a generator of the section's chapter
        assert P.generate(p.topic, 1, p.difficulty).statement


def test_practice_difficulty_fits_the_section():
    def text(sec):
        return " ".join(P.generate(p.topic, 1, p.difficulty).statement for p in CW.SECTIONS[sec].practice)
    assert "mass matrix" in text("8.1.3")
    assert "recursive Newton–Euler" in text("8.3")
    assert "gear ratios" in text("8.9")
    assert "minimum motion time" in text("9.2")


def test_page_has_no_dates_or_assessment_material():
    text = " ".join(CW.week_html(w) for w in CW.WEEKS)
    months = "January February March April May June July August September October November December".split()
    assert not re.search(r"\b20\d\d\b|\b(" + "|".join(months) + r")\b", text)
    assert not re.search(r"question bank|answer key|model [A-F]\b|\bmarks?\b", text, re.I)


# ----------------------------------------------------------------------------- panel and main window
@pytest.fixture(scope="module")
def win(qapp, tmp_path_factory):
    old = os.environ.get("MRSTUDIO_SETTINGS")
    os.environ["MRSTUDIO_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "s.ini")
    from mrstudio.gui.app import MainWindow
    from mrstudio.gui.base import AppContext
    w = MainWindow(AppContext("Planar 2R arm"))
    w.persist = False
    w.resize(1400, 900)
    w.show()
    qapp.processEvents()
    yield w
    w.close()
    qapp.processEvents()
    if old is None:
        del os.environ["MRSTUDIO_SETTINGS"]
    else:
        os.environ["MRSTUDIO_SETTINGS"] = old


def _wait(qapp, s=0.05):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < s:
        qapp.processEvents()


def _open_weeks(win, qapp):
    """Practice tab > Lessons page > Course weeks; returns (practice tab, weeks panel)."""
    i = win.page_index("PracticeTab")
    win.tabs.setCurrentIndex(i)
    tab = win.pages[i]
    tab.side.setCurrentIndex(1)
    tab.lessons_panel.view_box.setCurrentIndex(1)
    _wait(qapp)
    return tab, tab.lessons_panel.weeks_panel


def test_view_switch_and_navigation(win, qapp):
    tab, wp = _open_weeks(win, qapp)
    lp = tab.lessons_panel
    assert wp.isVisible() and not lp.lessons_page.isVisible()
    assert wp.week_box.count() == 14
    wp.select_week(1)
    assert not wp.prev_btn.isEnabled() and wp.next_btn.isEnabled()
    for w in CW.WEEKS:
        assert wp.week == w and f"Week {w.number}:" in tab.statement.content()
        assert [(n, link) for n, link, _b in wp.links] == [
            (s.number, link) for s in w.sections for link in (*s.tabs, *s.practice)]
        wp.next_btn.click()
    assert not wp.next_btn.isEnabled()
    assert tab.problem is None and not tab.reveal_btn.isEnabled()
    lp.view_box.setCurrentIndex(0)                     # back to the guided lessons
    assert lp.lessons_page.isVisible() and not wp.isVisible() and "Step" in tab.statement.content()


def test_view_and_week_are_remembered(qapp, tmp_path):
    from PySide6 import QtCore
    from mrstudio.gui.tabs.lessons_panel import LessonsPanel

    class Host:
        html = ""

        def show_html(self, statement_html, solution_html=None):
            self.html = statement_html

        def set_status(self, text):
            pass

    def panel():
        h = Host()
        return h, LessonsPanel(h, settings=QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))

    _h, p = panel()
    assert not p.shows_weeks()
    p.view_box.setCurrentIndex(1)
    p.weeks_panel.select_week(9)
    h2, p2 = panel()
    assert p2.shows_weeks() and p2.weeks_panel.week.number == 9 and "Week 9:" in h2.html
    p2._settings.setValue("lessons/week", "x")         # a damaged settings file
    assert panel()[1].weeks_panel.week.number == 1


def test_every_tab_button_opens_its_tab(win, qapp):
    seen = set()
    for w in CW.WEEKS:
        _tab, wp = _open_weeks(win, qapp)
        wp.select_week(w.number)
        for k, (_n, link, _b) in enumerate(list(wp.links)):
            if not isinstance(link, CW.TabLink) or link in seen:
                continue
            seen.add(link)
            wp.links[k][2].click()
            page = win.pages[win.tabs.currentIndex()]
            assert type(page).__name__ == link.tab
            if link.robot:
                assert win.ctx.robot.name == link.robot
            if link.preset:
                assert page.preset_box.currentText() == link.preset
            _open_weeks(win, qapp)
    assert seen == {t for s in CW.SECTIONS.values() for t in s.tabs}


def test_every_practice_button_opens_its_problem(win, qapp):
    seen = set()
    for w in CW.WEEKS:
        tab, wp = _open_weeks(win, qapp)
        wp.select_week(w.number)
        for k, (_n, link, _b) in enumerate(list(wp.links)):
            if not isinstance(link, CW.Practice):
                continue
            seen.add(link)
            seed = tab.seed.value()
            wp.links[k][2].click()
            assert tab.side.currentIndex() == 0 and tab.reveal_btn.isEnabled()
            assert (tab.problem.topic, tab.problem.difficulty, tab.problem.seed) == (link.topic, link.difficulty, seed)
            assert (tab.topic_key(), tab.difficulty()) == (link.topic, link.difficulty)
            assert link.topic in tab.info_lbl.text()
            _open_weeks(win, qapp)
    assert seen == {p for s in CW.SECTIONS.values() for p in s.practice}


def test_buttons_fit_the_control_column(win, qapp):
    """No horizontal scroll bar in the left column and no cut week title, in any week."""
    from PySide6 import QtWidgets
    from mrstudio.gui import theme
    theme.apply(qapp, False)            # the app's own font size, whatever ran before
    tab, wp = _open_weeks(win, qapp)
    _wait(qapp)
    area = tab.side.widget(1)
    assert isinstance(area, QtWidgets.QScrollArea)
    for w in CW.WEEKS:
        wp.select_week(w.number)
        _wait(qapp)
        assert area.horizontalScrollBar().maximum() == 0, w.number
        opt = QtWidgets.QStyleOptionComboBox()
        wp.week_box.initStyleOption(opt)
        field = wp.week_box.style().subControlRect(QtWidgets.QStyle.CC_ComboBox, opt,
                                                   QtWidgets.QStyle.SC_ComboBoxEditField, wp.week_box)
        assert wp.week_box.fontMetrics().horizontalAdvance(w.label) <= field.width(), w.label
