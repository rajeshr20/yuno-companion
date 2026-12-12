"""Debug helper: feed real reminder data to the rule parser and show its decision."""

from __future__ import annotations

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from companion.action_manager import ActionManager  # noqa: E402
from companion.database import Database  # noqa: E402
from companion.intent import RuleIntentParser  # noqa: E402

db = Database("data/debug.db")
am = ActionManager(db, execution_delay_s=60)
am.create_reminder("dbg", "call Rahul", "18:00", "req-1")
active = am.active_reminders("dbg")
print("ACTIVE:", active)

parser = RuleIntentParser()
for text in [
    "Actually, make that 7 PM",
    "make that 7 PM",
    "Actually make that 7pm",
    "actually, make that 7pm",
]:
    print(repr(text), "->", parser.parse(text, active))
