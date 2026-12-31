"""Week-by-week guide to MR Studio for the 14-week course SBEG 461 on Modern Robotics Chapters 8-10.

Pure data and lookups (no Qt): every :class:`Week` names its Modern Robotics sections, and every
:class:`Section` says which tabs show it and which practice generators (``problems.TOPICS``) train it. The
"Course weeks" view of the Practice tab's Lessons page (``gui/tabs/course_weeks_panel.py``) turns them into
buttons.

* The first tab of a section comes from the Knowledge Map table ``kmap_links.SECTION_TABS``, so the map and this
  page open the same tab; ``extra`` adds a second one where that helps.
* A section without a matching generator has an empty ``practice``: the page then shows only its tabs.
* ``note`` says what to look for in the tab, or that the tab does not cover the method itself.

Section titles and printed pages are those of the updated first edition (2019) of Modern Robotics.
"""
from __future__ import annotations

import html
from dataclasses import dataclass

from .kmap_links import P2R, tab_for_section

COURSE = "SBEG 461"
COURSE_TITLE = "SBEG 461 · Chapters 8–10 in 14 weeks"


@dataclass(frozen=True)
class TabLink:
    """A tab class name (as in ``gui.app.TABS``) with an optional robot and preset."""
    tab: str
    robot: str | None = None
    preset: str | None = None


@dataclass(frozen=True)
class Practice:
    """A generator of ``problems.TOPICS`` at the difficulty whose question fits the section."""
    topic: str
    difficulty: int
    label: str                       # short button text


@dataclass(frozen=True)
class Section:
    number: str                      # Modern Robotics section, e.g. "8.1.2"
    title: str
    practice: tuple[Practice, ...] = ()
    note: str = ""
    extra: tuple[TabLink, ...] = ()  # tabs besides the one of kmap_links.SECTION_TABS
    robot: str | None = None         # replaces the default robot of SECTION_TABS

    @property
    def tabs(self) -> tuple[TabLink, ...]:
        hit = tab_for_section(self.number)
        if hit is None:              # pragma: no cover - the tests check every section
            return self.extra
        tab, robot, preset = hit
        return (TabLink(tab, self.robot or robot, preset),) + self.extra


@dataclass(frozen=True)
class Week:
    number: int
    title: str
    section_numbers: tuple[str, ...]
    pages: str = ""                  # sections with printed pages, for the reading line
    note: str = ""

    @property
    def sections(self) -> tuple[Section, ...]:
        return tuple(SECTIONS[n] for n in self.section_numbers)

    @property
    def label(self) -> str:
        return f"Week {self.number} · {self.title}"


# ------------------------------------------------------------------------------------------------
# practice generators, one entry per question type
# ------------------------------------------------------------------------------------------------
_ROTATION = Practice("rotation", 2, "Rotations: exp and log")
_FK = Practice("fk", 2, "PoE forward kinematics")
_JACOBIAN = Practice("jacobian", 2, "Jacobian, singularities")
_STATICS = Practice("statics", 2, "Statics τ = JᵀF")
_MASS_MATRIX = Practice("dynamics", 1, "2R arm: M, c and g")
_LAGRANGE = Practice("dynamics", 2, "2R arm: joint torques")
_RNEA = Practice("dynamics", 3, "2R arm: Newton–Euler")
_INERTIA = Practice("inertia", 2, "Rigid-body inertia")
_FORWARD = Practice("fwd_dynamics", 2, "2R forward dynamics")
_TASK = Practice("task_space", 2, "Task-space mass matrix")
_GEARED = Practice("task_space", 3, "Reflected rotor inertia")
_CONSTRAINED = Practice("constrained", 2, "Constrained dynamics")
_SCALING = Practice("trajectory", 2, "Quintic time scaling")
_LIMITS = Practice("trajectory", 3, "Fastest move within limits")

_PLANNING = TabLink("PlanningTab", P2R)

SECTIONS: dict[str, Section] = {s.number: s for s in (
    # revision of SBEG 361
    Section("3.5", "Rigid-Body Motions: Summary", (_ROTATION,)),
    Section("4.3", "Forward Kinematics: Summary", (_FK,)),
    Section("5.5", "Velocity Kinematics and Statics: Summary", (_JACOBIAN, _STATICS)),
    # Chapter 8
    Section("8.1.1", "Basic Concepts and Motivating Examples", (_LAGRANGE,)),
    Section("8.1.2", "General Formulation", (_MASS_MATRIX,)),
    Section("8.1.3", "Understanding the Mass Matrix", (_MASS_MATRIX,),
            note="Open the tab's Mass matrix page to see M(θ) change with the pose."),
    Section("8.1.4", "Lagrangian Dynamics vs. Newton–Euler Dynamics", (_RNEA,)),
    Section("8.1", "Lagrangian Formulation", (_MASS_MATRIX, _LAGRANGE)),
    Section("8.2", "Dynamics of a Single Rigid Body", (_INERTIA,)),
    Section("8.3", "Newton–Euler Inverse Dynamics", (_RNEA,)),
    Section("8.4", "Dynamic Equations in Closed Form", (_LAGRANGE,)),
    Section("8.5", "Forward Dynamics of Open Chains", (_FORWARD,)),
    Section("8.6", "Dynamics in the Task Space", (_TASK,)),
    Section("8.7", "Constrained Dynamics", (_CONSTRAINED,)),
    Section("8.8", "Robot Dynamics in the URDF", robot="KUKA iiwa 7 (7R, URDF)",
            note="This robot is read from a URDF file, with its link masses and inertias."),
    Section("8.9", "Actuation, Gearing, and Friction", (_GEARED,), extra=(TabLink("DynamicsTab", P2R),),
            note="For joint friction, set the viscous damping b of the simulation in the Dynamics tab."),
    Section("8.10", "Dynamics of Open Chains: Summary",
            (_INERTIA, _LAGRANGE, _FORWARD, _TASK, _CONSTRAINED)),
    # Chapter 9
    Section("9.1", "Definitions"),
    Section("9.2", "Point-to-Point Trajectories", (_SCALING, _LIMITS)),
    Section("9.3", "Polynomial Via Point Trajectories", extra=(_PLANNING,),
            note="The app has no via-point polynomials. The Planning tab times a path with corners; compare "
                 "it with and without “Rest at via points”."),
    Section("9.4", "Time-Optimal Time Scaling",
            note="Choose “Time-optimal (TOPP-RA)” as the reference in the tab."),
    Section("9.5", "Trajectory Generation: Summary", (_SCALING, _LIMITS)),
    # Chapter 10
    Section("10.1", "Overview of Motion Planning"),
    Section("10.2", "Foundations", note="C-space obstacles, and graph search with A* and Dijkstra."),
    Section("10.3", "Complete Path Planners",
            note="The tab has no complete planner; use it to see the free C-space that a roadmap must cover."),
    Section("10.4", "Grid Methods", note="Choose A* or Dijkstra and change the grid resolution."),
    Section("10.5", "Sampling Methods", note="Choose RRT, RRT* or PRM."),
    Section("10.6", "Virtual Potential Fields",
            note="The tab has no potential-field planner; use it to see the obstacles in C-space."),
    Section("10.7", "Nonlinear Optimization",
            note="The tab has no optimisation-based planner; use it to compare path lengths."),
    Section("10.8", "Smoothing", note="Turn shortcut smoothing on and off and compare the paths."),
    Section("10.9", "Motion Planning: Summary"),
)}

WEEKS: tuple[Week, ...] = (
    Week(1, "Revision of SBEG 361, Lagrangian", ("3.5", "4.3", "5.5", "8.1.1"),
         "3.5, 4.3, 5.5; 8.1.1 (269–275)"),
    Week(2, "Mass matrix, Coriolis, properties", ("8.1.2", "8.1.3", "8.1.4"), "8.1.2–8.1.4 (275–280)"),
    Week(3, "Single rigid body, Newton–Euler", ("8.2", "8.3"), "8.2, 8.3 (281–293)"),
    Week(4, "Closed form, forward dynamics", ("8.4", "8.5"), "8.4, 8.5 (293–298)"),
    Week(5, "Task space, constraints", ("8.6", "8.7"), "8.6, 8.7 (298–305)"),
    Week(6, "URDF, motors, gearing, friction", ("8.8", "8.9"), "8.8, 8.9 (305–316)"),
    Week(7, "Point-to-point, via points", ("9.1", "9.2", "9.3"), "9.1–9.3 (327–338)"),
    Week(8, "Midterm, revision of Chapter 8",
         ("8.1", "8.2", "8.3", "8.4", "8.5", "8.6", "8.7", "8.8", "8.9"), "8.1–8.9 (269–316)",
         "No new sections: revise Chapter 8."),
    Week(9, "Time-optimal time scaling", ("9.4",), "9.4 (338–347)"),
    Week(10, "C-space obstacles, graph search", ("10.1", "10.2"), "10.1, 10.2 (355–370)"),
    Week(11, "Complete planners, grids, sampling", ("10.3", "10.4", "10.5"), "10.3–10.5 (370–388)"),
    Week(12, "Potential fields to smoothing", ("10.6", "10.7", "10.8"), "10.6–10.8 (388–396)"),
    Week(13, "Lab exam, project demonstrations", (), "", "No new sections this week."),
    Week(14, "Revision of Chapters 8–10", ("8.10", "9.5", "10.9"), "8.10, 9.5, 10.9",
         "No new sections: revise the three chapters from their summaries."),
)


# ------------------------------------------------------------------------------------------------
# lookups
# ------------------------------------------------------------------------------------------------
def get_week(number: int) -> Week:
    for w in WEEKS:
        if w.number == number:
            return w
    raise KeyError(number)


def weeks_for_section(number: str) -> list[int]:
    """Weeks that treat an MR section or one of its subsections (``"8.1"`` -> [1, 2, 8])."""
    return [w.number for w in WEEKS
            if any(n == number or n.startswith(number + ".") for n in w.section_numbers)]


def week_html(week: Week, tab_name=lambda cls_name: cls_name) -> str:
    """Overview of a week for the statement pane; ``tab_name`` turns a tab class name into its shown name."""
    out = [f"<h2>Week {week.number}: {html.escape(week.title)}</h2>",
           f"<p style='color:gray'>{html.escape(COURSE_TITLE)}. The guided lessons use the week numbers of another "
           f"{COURSE} schedule.</p>"]
    if week.pages:
        out.append(f"<p><b>Reading:</b> Modern Robotics {html.escape(week.pages)}</p>")
    if week.note:
        out.append(f"<p>{html.escape(week.note)}</p>")
    for s in week.sections:
        out.append(f"<h3>{s.number} {html.escape(s.title)}</h3>")
        tabs = "; ".join(html.escape(tab_name(t.tab)) + (f" with {html.escape(t.robot)}" if t.robot else "")
                         for t in s.tabs)
        practice = ", ".join(html.escape(p.label) for p in s.practice) or "no generator for this section"
        out.append(f"<p><b>See it in:</b> {tabs}<br><b>Practice:</b> {practice}</p>")
        if s.note:
            out.append(f"<p>{html.escape(s.note)}</p>")
    return "".join(out)
