"""Course weeks view of the Practice tab's Lessons page: the weeks of SBEG 461 (``mrstudio.course_weeks``) with
buttons that open the matching tabs and practice problems.

``CourseWeeksPanel(host)`` talks to the Practice tab through ``PracticeHost`` (``show_html``, ``set_status``) and
two signals, which the Practice tab connects.  The last week opened is stored in ``QSettings`` (``lessons/week``).
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ... import course_weeks as CW
from ...problems import DIFFICULTIES, TOPICS
from ..widgets import button, group, hbox, value_label


def tab_long_name(cls_name: str) -> str:
    try:
        from ..app import TAB_LONG_NAMES
        return TAB_LONG_NAMES.get(cls_name, cls_name)
    except Exception:       # pragma: no cover - app module unavailable
        return cls_name


def _muted(text: str) -> QtWidgets.QLabel:
    lbl = value_label(text)
    lbl.setObjectName("muted")
    return lbl


class CourseWeeksPanel(QtWidgets.QWidget):
    #: (tab class name, robot name or "", preset key or "")
    request_target = QtCore.Signal(str, str, str)
    #: (topic key of ``problems.TOPICS``, difficulty)
    request_practice = QtCore.Signal(str, int)

    def __init__(self, host, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.host = host
        self._settings = settings
        self.week: CW.Week = CW.WEEKS[0]
        #: buttons of the week shown: (section number, TabLink | Practice, button)
        self.links: list[tuple[str, object, QtWidgets.QPushButton]] = []
        self._body: QtWidgets.QWidget | None = None

        self.week_box = QtWidgets.QComboBox()
        for w in CW.WEEKS:
            self.week_box.addItem(w.label, w.number)
            self.week_box.setItemData(self.week_box.count() - 1, w.label, QtCore.Qt.ToolTipRole)
        self.week_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.week_box.setMinimumContentsLength(14)
        self.prev_btn = button("◂ Week", lambda: self._step(-1), tooltip="Previous week")
        self.next_btn = button("Week ▸", lambda: self._step(1), tooltip="Next week")
        self.info_lbl = _muted("")

        self._lay = QtWidgets.QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.addWidget(group("Course week", self.week_box, hbox(self.prev_btn, self.next_btn), self.info_lbl))
        self._lay.addStretch(1)

        try:
            last = int(self._settings.value("lessons/week", 1))
        except (TypeError, ValueError):
            last = 1
        self.week_box.setCurrentIndex(max(self.week_box.findData(last), 0))
        self._fill()
        self.week_box.currentIndexChanged.connect(self._week_selected)

    # ------------------------------------------------------------------ navigation
    def select_week(self, number: int):
        i = self.week_box.findData(number)
        if i < 0:
            raise KeyError(number)
        self.week_box.setCurrentIndex(i)

    def _step(self, d: int):
        self.week_box.setCurrentIndex(max(0, min(self.week_box.currentIndex() + d, self.week_box.count() - 1)))

    def _week_selected(self, _i: int):
        self._settings.setValue("lessons/week", self.week_box.currentData())
        self._fill()
        self.refresh()

    def refresh(self):
        """Show the overview of the week in the statement pane (also when the Lessons page is shown again)."""
        self.host.show_html(CW.week_html(self.week, tab_long_name), "")
        self.host.set_status(f"{CW.COURSE}: {self.week.label}")

    # ------------------------------------------------------------------ buttons of the week
    def _fill(self):
        self.week = w = CW.get_week(self.week_box.currentData())
        i = self.week_box.currentIndex()
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(i < self.week_box.count() - 1)
        self.info_lbl.setText("\n".join(t for t in (f"MR {w.pages}" if w.pages else "", w.note) if t))

        self.links = []
        body = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        for s in w.sections:
            title = QtWidgets.QLabel(s.title)
            title.setWordWrap(True)
            rows: list[QtWidgets.QWidget] = [title]
            for t in s.tabs:
                rows.append(self._tab_button(s, t))
            for p in s.practice:
                rows.append(self._practice_button(s, p))
            if s.note:
                rows.append(_muted(s.note))
            lay.addWidget(group(f"MR {s.number}", *rows))
        if self._body is not None:
            self._lay.removeWidget(self._body)
            self._body.hide()
            self._body.deleteLater()
        self._body = body
        self._lay.insertWidget(1, body)

    def _tab_button(self, s: CW.Section, t: CW.TabLink) -> QtWidgets.QPushButton:
        name = tab_long_name(t.tab)
        # "&" would become a keyboard mnemonic ("Trajectory & control")
        b = button(f"Open {name} ▸".replace("&", "&&"),
                   lambda _=False: self.request_target.emit(t.tab, t.robot or "", t.preset or ""),
                   tooltip=f"Open the {name} tab" + (f" with the robot {t.robot}" if t.robot else ""))
        self.links.append((s.number, t, b))
        return b

    def _practice_button(self, s: CW.Section, p: CW.Practice) -> QtWidgets.QPushButton:
        b = button(f"Practise: {p.label}".replace("&", "&&"),
                   lambda _=False: self.request_practice.emit(p.topic, p.difficulty),
                   tooltip=f"Open a problem on the Problems page: {TOPICS[p.topic]['title']}, "
                           f"difficulty {DIFFICULTIES[p.difficulty]}")
        self.links.append((s.number, p, b))
        return b
