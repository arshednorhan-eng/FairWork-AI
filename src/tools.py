import json
import os
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from threading import RLock
from uuid import uuid4

STRING = {"type": "string", "minLength": 1}


# סכמה לאובייקט: מגדירה שדות מותרים ושדות חובה.
def schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


# סכמה לרשימה: מגדירה איזה סוג ערך מותר בכל פריט.
def array(items):
    return {"type": "array", "items": items}


# סכמה למיפוי: מגדירה את סוג הערכים במילון.
def mapping(values):
    return {"type": "object", "additionalProperties": values}


INTEGER = {"type": "integer", "minimum": 0}
NULLABLE_HOURS = {"type": ["integer", "null"], "minimum": 0}
NULLABLE_RATIO = {"type": ["number", "null"], "minimum": 0}
TASK = schema(id=STRING, owner=STRING, hours=INTEGER, due=INTEGER, forecast=INTEGER,
              skill=STRING, depends=array(STRING), description={"type": "string"})
MEMBER_AVAILABILITY = schema(skills=array(STRING), hours=NULLABLE_HOURS)
LOAD = schema(remaining=INTEGER, available=NULLABLE_HOURS, ratio=NULLABLE_RATIO,
              status={"enum": ["missing", "no_capacity", "known"]})
PROPOSAL = schema(proposal_id=STRING, project=STRING, task_id=STRING,
                  revision=INTEGER, before_max=NULLABLE_RATIO, after_max=NULLABLE_RATIO,
                  **{"from": STRING, "to": STRING})


# חוזה כלי: מתאר את הקלט ואת פלט ההצלחה או השגיאה.
def contract(description, inputs, data):
    return {"description": description, "input_schema": inputs, "output_schema": {
        "oneOf": [
            schema(ok={"const": True}, data=data),
            schema(ok={"const": False}, error=schema(code=STRING, message=STRING,
                                                      retryable={"type": "boolean"}))
        ]
    }}


CONTRACTS = {
    "getTasks": contract("Read project tasks", schema(project=STRING),
                         schema(tasks=array(TASK))),
    "checkAvailability": contract("Read member skills and availability through a deadline",
                                  schema(project=STRING, due={"type": "integer", "minimum": 1}),
                                  schema(members=mapping(MEMBER_AVAILABILITY), missing=array(STRING))),
    "analyzeWorkload": contract("Calculate workload and identify delivery risks",
                                schema(project=STRING, due={"type": "integer", "minimum": 1}),
                                schema(loads=mapping(LOAD), delayed=array(STRING), at_risk=array(STRING))),
    "suggestReallocation": contract("Rank feasible recipients for a single delayed task",
                                    schema(project=STRING, task_id=STRING),
                                    schema(alternatives=array(PROPOSAL), best=array(PROPOSAL), excluded=mapping(STRING))),
    "saveApprovedPlan": contract("Commit the exact proposal approved by a manager",
                                 schema(project=STRING, proposal_id=STRING),
                                 schema(task_id=STRING, owner=STRING, revision={"type": "integer"}))
}


class ToolError(Exception):
    # שגיאת כלי: שומרת קוד, הודעה וסימון אם אפשר לנסות שוב.
    def __init__(self, code, message, retryable=False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


# אימות קלט: בודק ששמות השדות והערכים מתאימים לסכמה.
def validate(spec, args):
    if not isinstance(args, dict) or set(args) != set(spec["required"]):
        raise ToolError("invalid_input", "Incorrect argument names")
    for key, rule in spec["properties"].items():
        value = args[key]
        if rule["type"] == "string" and isinstance(value, str) and value.strip():
            continue
        if rule["type"] == "integer" and type(value) is int and value >= rule["minimum"]:
            continue
        raise ToolError("invalid_input", f"Invalid {key}")


# שעות עבודה: סוכם משימות עד היעד ויכול לדמות העברה למועמד.
def workload(project, due, task_id=None, destination=None):
    hours = dict.fromkeys(project["members"], 0)
    for task in project["tasks"]:
        if task["due"] <= due:
            owner = destination if task["id"] == task_id else task["owner"]
            hours[owner] += task["hours"]
    return hours


# עומס מרבי: מחשב את יחס העומס הגבוה ביותר ומתחשב בזמינות חסרה או אפסית.
def max_load(hours, availability):
    ratios = []
    for member, remaining in hours.items():
        capacity = availability[member]
        if capacity is None or (capacity == 0 and remaining):
            return float("inf")
        ratios.append(Fraction(remaining, capacity) if capacity else Fraction(0))
    return max(ratios, default=Fraction(0))


class Tools:
    # אתחול כלים: שומר את נתיב הפרויקט, הכשלים המדומים ומגבלת הזמן.
    def __init__(self, path, failures=None, timeout=2):
        self.path = Path(path)
        self.failures = {} if failures is None else failures
        self.timeout = timeout
        self.lock = RLock()

    # קריאת נתונים: טוען את תוכן קובץ הפרויקט.
    def read(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    # אימות משימות: בודק מזהים, אחראים, שעות, מועדים ותלויות.
    @staticmethod
    def validate_tasks(project):
        tasks = project["tasks"]
        identifiers = {task["id"] for task in tasks}
        if len(identifiers) != len(tasks):
            raise ToolError("invalid_data", "Task identifiers must be unique")
        for task in tasks:
            valid = (
                task["owner"] in project["members"]
                and all(type(task[key]) is int and task[key] >= 0
                        for key in ("hours", "due", "forecast"))
                and task["due"] > 0
                and isinstance(task["depends"], list)
                and set(task["depends"]) <= identifiers - {task["id"]}
            )
            if not valid:
                raise ToolError("invalid_data", "Task owner, hours, dates or dependencies are invalid")

    # שמירה בטוחה: כותב לקובץ זמני ורק אז מחליף את קובץ הפרויקט.
    def write(self, project, deadline):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                         delete=False) as output:
            temporary = Path(output.name)
        try:
            with temporary.open("w", encoding="utf-8") as output:
                json.dump(project, output, ensure_ascii=False, indent=2, allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            self.check_time(deadline)
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    # מגבלת זמן: עוצר את פעולת הכלי אם המועד המרבי עבר.
    @staticmethod
    def check_time(deadline):
        if time.monotonic() >= deadline:
            raise ToolError("timeout", "Operation timed out", True)

    # הפעלת כלי: מאמת קלט והרשאות, קורא לכלי ומחזיר תוצאה מובנית.
    def dispatch(self, name, args, state):
        deadline = time.monotonic() + self.timeout
        try:
            validate(CONTRACTS[name]["input_schema"], args)
            if args["project"] != state.project:
                raise ToolError("forbidden", "Project is outside this session")
            if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
                raise ToolError("timeout", "Project store is busy", True)
            try:
                project = self.read()
                if project["id"] != state.project or state.actor not in project["members"]:
                    raise ToolError("forbidden", "Project access denied")
                self.validate_tasks(project)
                if name == "saveApprovedPlan":
                    self.check_approval(project, args["proposal_id"], state)
                if self.failures.get(name, 0):
                    self.failures[name] -= 1
                    raise ToolError("temporary_io", "Simulated transient failure", True)
                self.check_time(deadline)
                if name == "saveApprovedPlan":
                    result = self.save(project, args["proposal_id"], state, deadline)
                else:
                    result = getattr(self, name)(project, args, state)
                    self.check_time(deadline)
                return {"ok": True, "data": result}
            finally:
                self.lock.release()
        except ToolError as error:
            code, message, retry = error.code, str(error), error.retryable
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            code, message, retry = "invalid_data", "Unknown tool or invalid project data", False
        except OSError:
            code, message, retry = "temporary_io", "Local storage error", True
        return {"ok": False, "error": {"code": code, "message": message, "retryable": retry}}

    # ניסיון חוזר באבן דרך 1: מריץ כלי מחדש בכשל זמני בכפוף לתקציב.
    def call(self, name, args, state):
        for attempt in (1, 2):
            if state.calls >= 10:
                return {"ok": False, "error": {"code": "budget", "message": "Call limit",
                                              "retryable": False}}
            state.calls += 1
            response = self.dispatch(name, args, state)
            state.trace.append({"tool": name, "attempt": attempt, "input": args,
                                "observation": response})
            if response["ok"] or not response["error"]["retryable"]:
                break
        return response

    # טעינת משימות: מחזיר את המשימות בפרויקט.
    def getTasks(self, project, args, state):
        return {"tasks": project["tasks"]}

    # בדיקת זמינות: מחזיר מיומנויות ושעות זמינות עד יום היעד.
    def checkAvailability(self, project, args, state):
        due = str(args["due"])
        members = {key: {"skills": person["skills"],
                         "hours": person["availability"].get(due)}
                   for key, person in project["members"].items()}
        for person in members.values():
            hours = person["hours"]
            if hours is not None and (type(hours) is not int or hours < 0):
                raise ToolError("invalid_data", "Availability must be a nonnegative integer")
        return {"members": members, "missing": [key for key in members if members[key]["hours"] is None]}

    # ניתוח עומס: מחשב יחסי עומס ומזהה עיכובים ותלויות בסיכון.
    def analyzeWorkload(self, project, args, state):
        due = args["due"]
        members = self.checkAvailability(project, args, state)["members"]
        hours = workload(project, due)
        loads = {}
        for member, remaining in hours.items():
            capacity = members[member]["hours"]
            loads[member] = {"remaining": remaining, "available": capacity,
                             "ratio": remaining / capacity if capacity else None,
                             "status": "missing" if capacity is None else
                             "no_capacity" if not capacity else "known"}
        delayed = [task["id"] for task in project["tasks"] if task["forecast"] > task["due"]]
        at_risk = self.dependents(project, delayed)
        return {"loads": loads, "delayed": delayed, "at_risk": sorted(at_risk)}

    # תלויות: מוצא משימות המושפעות ישירות או בעקיפין ממשימות נתונות.
    @staticmethod
    def dependents(project, task_ids):
        affected = set()
        pending = set(task_ids)
        while pending:
            dependent = {task["id"] for task in project["tasks"]
                         if pending.intersection(task["depends"])}
            pending = dependent - affected
            affected.update(pending)
        return affected

    # הצעת העברה: מסנן מועמדים לפי מיומנות, זמינות ותלויות ומדרג חלופות.
    def suggestReallocation(self, project, args, state):
        task = next((item for item in project["tasks"] if item["id"] == args["task_id"]), None)
        if task is None:
            raise ToolError("invalid_input", "Unknown task")
        empty = {"alternatives": [], "best": [], "excluded": {}}
        if task["forecast"] <= task["due"]:
            return empty
        dependent_ids = self.dependents(project, [task["id"]])
        predecessor_ids = set(task["depends"])
        if (task["id"] in dependent_ids or any(
            (other["id"] in predecessor_ids and other["forecast"] > 0)
            or (other["id"] in dependent_ids and other["due"] <= task["due"])
            for other in project["tasks"]
        )):
            return {**empty, "excluded": {"dependencies": "safe completion order not established"}}
        due = task["due"]
        people = self.checkAvailability(project, {"due": due}, state)["members"]
        availability = {member: person["hours"] for member, person in people.items()}
        before = max_load(workload(project, due), availability)
        options, excluded = [], {}
        for recipient, details in people.items():
            if recipient == task["owner"]:
                continue
            if task["skill"] not in details["skills"]:
                excluded[recipient] = "skill"
                continue
            if details["hours"] is None:
                excluded[recipient] = "missing_availability"
                continue
            horizons = sorted({item["due"] for item in project["tasks"] if item["due"] >= due})
            for horizon in horizons:
                capacity = self.checkAvailability(project, {"due": horizon}, state)["members"][recipient]["hours"]
                assigned = workload(project, horizon, task["id"], recipient)[recipient]
                if capacity is None or assigned > capacity:
                    excluded[recipient] = "missing_availability" if capacity is None else "capacity"
                    break
            if recipient in excluded:
                continue
            after = max_load(workload(project, due, task["id"], recipient), availability)
            options.append((after, recipient))
        alternatives = []
        scores = sorted(options)
        for after, recipient in scores:
            proposal = {"proposal_id": uuid4().hex, "project": project["id"],
                        "task_id": task["id"], "from": task["owner"], "to": recipient,
                        "revision": project["revision"],
                        "before_max": float(before) if before != float("inf") else None,
                        "after_max": float(after) if after != float("inf") else None}
            state.proposals[proposal["proposal_id"]] = proposal
            alternatives.append(proposal)
        best = [proposal for (after, _), proposal in zip(scores, alternatives) if after == scores[0][0]]
        return {"alternatives": alternatives, "best": best, "excluded": excluded}

    # אישור מנהל: בודק תפקיד, מזהה הצעה וגרסת פרויקט לפני שמירה.
    def check_approval(self, project, proposal_id, state):
        if project["members"][state.actor]["role"] != "manager":
            raise ToolError("forbidden", "Only a manager can approve")
        if state.approval != proposal_id or proposal_id not in state.proposals:
            raise ToolError("approval_required", "Exact proposal approval required")
        proposal = state.proposals[proposal_id]
        if proposal["project"] != project["id"] or proposal["revision"] != project["revision"]:
            raise ToolError("stale_proposal", "Project changed after proposal creation")
        return proposal

    # שמירת העברה: מעדכן את האחראי, מעלה את מספר הגרסה וכותב לקובץ.
    def save(self, project, proposal_id, state, deadline):
        proposal = self.check_approval(project, proposal_id, state)
        task = next(item for item in project["tasks"] if item["id"] == proposal["task_id"])
        task["owner"] = proposal["to"]
        task["forecast"] = task["due"]
        project["revision"] += 1
        self.write(project, deadline)
        state.approval = None
        state.proposals.clear()
        return {"task_id": task["id"], "owner": task["owner"], "revision": project["revision"]}
