"""The study's trials: state, clock, points and the files they leave (main.py draws the Study tab and moves the arm).

A trial (notes: protocol section 8):
    READY     the experimenter sets code, condition, layout and trial; the arm is in the start pose
    TEACHING  from Start (F5) the clock runs; the participant saves points (F1), deletes the last (F2), tests (F3)
    TESTING   the program replays from the start pose at 100 %; the clock keeps running
    JUDGING   the program has ended (the arm goes back to where it was): the experimenter says Success (F8) or Fail (F9)
    DONE      a successful test: T_teach = active time when that test's program ended
    TIMEOUT   the active time reached the limit: T_teach = the limit
    STOPPED   the experimenter stopped the trial (F9 twice while teaching), for a fault that is not the participant's
Pause (F6) and Resume (F7) stop the clock while the experimenter resets the board; they are only allowed while teaching
or judging. Active time = time since Start minus the pauses.

Files, in folder (kept out of git, codes only, never names):
    events_<code>.csv    one row per event: log clock, active time, event, the trial, points, detail
    programs_<code>.csv  every tested program: point 0 is the start pose, then the participant's points
A pose is (joint 1-4 deg from the arm zero, turret deg, gripper %) as sent to the Teensy.
"""
import csv
import os
import re

CODE_RE = re.compile(r"^[PX]\d{2}$")  # P01... for participants, X01... for the pilot
READY, TEACHING, TESTING, JUDGING, DONE, TIMEOUT, STOPPED = (
    "READY", "TEACHING", "TESTING", "JUDGING", "DONE", "TIMEOUT", "STOPPED")
RUNNING = (TEACHING, TESTING, JUDGING)
OVER = (DONE, TIMEOUT, STOPPED)
EVENT_FIELDS = ["t_log_s", "active_s", "event", "code", "cond", "layout", "trial", "points", "detail"]
PROGRAM_FIELDS = ["code", "cond", "layout", "trial", "test", "point", "j1", "j2", "j3", "j4", "turret", "grip"]
TRIALS = 3


def pose_text(p):
    return " ".join("%.2f" % v for v in p)


class Study:
    def __init__(self, folder, clock, mark=None):
        """clock(): seconds on the session log's clock; mark(event, **info): a '#' line in the session log."""
        self.folder, self.clock, self.mark = folder, clock, mark or (lambda *a, **k: None)
        self.code, self.cond, self.layout, self.trial = "", "J", "L1", 1
        self.limit = 480.0
        self.new_trial()

    def new_trial(self):
        self.state = READY
        self.points, self.start_pose = [], None
        self.start_t = self.pause_t = None
        self.paused = 0.0           # seconds of pauses so far
        self.end_active = None      # active time frozen when the trial is over
        self.tests = self.failed = self.deleted = 0
        self.test_end = None        # active time when the last test's program ended
        self.t_teach = None

    # ---------- clock ----------

    def active(self, now=None):
        if self.start_t is None:
            return 0.0
        if self.end_active is not None:
            return self.end_active
        now = self.clock() if now is None else now
        return (self.pause_t if self.pause_t is not None else now) - self.start_t - self.paused

    def tick(self):
        """Call often: ends the trial at the limit. True when it just timed out."""
        if self.state in RUNNING and self.pause_t is None and self.active() >= self.limit:
            self.t_teach = self.limit
            self.finish(TIMEOUT, "limit=%g" % self.limit)
            return True
        return False

    # ---------- the experimenter ----------

    def setup(self, code=None, cond=None, layout=None, trial=None):
        if self.state != READY:
            return "Only between trials"
        if code is not None:
            self.code = code.upper()
        if cond in ("J", "M"):
            self.cond = cond
        if layout in ("L1", "L2"):
            self.layout = layout
        if trial is not None:
            self.trial = max(1, min(TRIALS, trial))
        return None

    def start(self, start_pose, detail=""):
        if self.state != READY:
            return "Start only from READY"
        if not CODE_RE.match(self.code):
            return "Participant code first: P01... (pilot X01...), never a name"
        self.start_pose, self.start_t = tuple(start_pose), self.clock()
        self.state = TEACHING
        self.event("start", "start_pose=%s %s" % (pose_text(start_pose), detail))
        return None

    def pause(self):
        if self.state not in (TEACHING, JUDGING) or self.pause_t is not None:
            return "Pause only while teaching or judging"
        self.pause_t = self.clock()
        self.event("pause")
        return None

    def resume(self):
        if self.pause_t is None:
            return "Not paused"
        self.paused += self.clock() - self.pause_t
        self.pause_t = None
        self.event("resume")
        return None

    def success(self):
        if self.state != JUDGING:
            return "Success only after a test"
        if self.pause_t is not None:
            self.resume()
        self.t_teach = self.test_end
        self.finish(DONE, "t_teach=%.2f" % self.t_teach)
        return None

    def fail_test(self):
        if self.state != JUDGING:
            return "Fail only after a test"
        self.failed += 1
        self.state = TEACHING
        self.event("test_fail", "test=%d" % self.tests)
        return None

    def stop(self, why="experimenter"):
        if self.state not in RUNNING:
            return "No trial running"
        if self.pause_t is not None:
            self.resume()
        self.finish(STOPPED, why)
        return None

    def next_trial(self):
        if self.state not in OVER:
            return "The trial is not over"
        repeat = self.state == STOPPED  # a fault that is not the participant's: the same trial again (protocol 8)
        if not repeat and self.trial < TRIALS:
            self.trial += 1
        self.new_trial()
        self.event("ready", "repeat" if repeat else "")
        return None

    def finish(self, state, detail=""):
        self.end_active = self.active()
        self.state = state
        self.event({DONE: "success", TIMEOUT: "timeout", STOPPED: "stop"}[state], detail)

    # ---------- the participant ----------

    def save_point(self, pose):
        if self.state != TEACHING or self.pause_t is not None:
            return "Points only while teaching"
        if len(self.points) >= 63:  # the Teensy keeps 64 with the start pose
            return "Program full"
        self.points.append(tuple(pose))
        self.event("point", pose_text(pose))
        return None

    def delete_point(self):
        if self.state != TEACHING or self.pause_t is not None:
            return "Delete only while teaching"
        if not self.points:
            return "No point to delete"
        self.points.pop()
        self.deleted += 1
        self.event("delete")
        return None

    def begin_test(self):
        """The program to replay (start pose first), or an error string."""
        if self.state != TEACHING or self.pause_t is not None:
            return "Test only while teaching"
        if not self.points:
            return "Save a point first"
        self.tests += 1
        self.state = TESTING
        program = [self.start_pose] + self.points
        self.event("test_start", "test=%d" % self.tests)
        self.write_program(program)
        return program

    def test_ended(self, detail=""):
        """The program's replay finished: the experimenter judges it."""
        if self.state != TESTING:
            return
        self.test_end = self.active()
        self.state = JUDGING
        self.event("test_end", "test=%d %s" % (self.tests, detail))

    def test_error(self, why):
        """The test could not run (link, jam): back to teaching, not counted as a failed test."""
        if self.state != TESTING:
            return
        self.tests -= 1
        self.state = TEACHING
        self.event("test_error", why)

    # ---------- files ----------

    def path(self, kind):
        return os.path.join(self.folder, "%s_%s.csv" % (kind, self.code))

    def append(self, kind, fields, row):
        os.makedirs(self.folder, exist_ok=True)
        p = self.path(kind)
        new = not os.path.exists(p)
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(fields)
            w.writerow(row)

    def event(self, name, detail=""):
        t = self.clock()
        row = ["%.3f" % t, "%.3f" % self.active(t), name, self.code, self.cond, self.layout, self.trial,
               len(self.points), detail.strip()]
        if CODE_RE.match(self.code):
            self.append("events", EVENT_FIELDS, row)
        self.mark("study", what=name, code=self.code, cond=self.cond, layout=self.layout, trial=self.trial,
                  points=len(self.points), active="%.3f" % self.active(t))

    def write_program(self, program):
        for i, p in enumerate(program):
            self.append("programs", PROGRAM_FIELDS, [self.code, self.cond, self.layout, self.trial, self.tests, i]
                        + ["%.2f" % v for v in p])
