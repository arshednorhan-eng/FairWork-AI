"""LangGraph orchestration for FairWork AI."""
from operator import add
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agent import MockModel
from src.state import Conversation
from src.tools import Tools


class FairWorkState(TypedDict, total=False):
    project: str
    actor: str
    report: str
    task_id: str | None
    due: int
    budget: int
    steps: int
    attempt: int
    action: str
    route: str
    observation: dict
    missing_slots: dict
    clarification: dict
    availability: dict
    proposal: dict
    approval: str | None
    reason: str
    status: str
    result: dict
    events: Annotated[list[dict], add]


class GraphTools(Tools):
    """Overlay clarified availability for the current thread's read calls."""

    # מידע חסר: משלים זמינות שהתקבלה בשיחה ומרכז את מועדי הזמינות שעדיין חסרים.
    def checkAvailability(self, project, args, state):
        response = super().checkAvailability(project, args, state)
        for member, details in response["members"].items():
            hours = state.facts.get("availability", {}).get(member, {}).get(str(args["due"]))
            if details["hours"] is None and hours is not None:
                details["hours"] = hours
            if details["hours"] is None:
                state.facts.setdefault("missing_slots", {}).setdefault(member, []).append(args["due"])
        response["missing"] = [member for member, details in response["members"].items()
                               if details["hours"] is None]
        return response


# אתחול מצב: שומר את הדיווח, בודק את התקציב ומאפס את מונה הקריאות.
def start_state(report, *, actor="A", project="demo", budget=10):
    if type(budget) is not int or not 0 <= budget <= 10:
        raise ValueError("budget must be an integer between 0 and 10")
    return {"actor": actor, "project": project, "report": report, "budget": budget,
            "steps": 0, "attempt": 1, "action": "getTasks", "availability": {},
            "approval": None, "status": "running", "events": []}


# בניית הגרף: מחבר את הצמתים והקשתות ומגדיר שמירת מצב לפי שיחה.
def build_graph(tools, model=None, checkpointer=None):
    model = model or MockModel()

    # סיום: רושם את תוצאת הריצה ומנתב לצומת הסיום.
    def stop(status, **details):
        return {"status": status, "result": details, "route": "finish"}

    # תכנון כלי: מגדיר את הקריאה הבאה ומפנה לבדיקת התקציב.
    def plan(action, **fields):
        return {"action": action, "attempt": 1, "route": "gate", **fields}

    # התחלה: בוחר בטעינת המשימות כפעולה הראשונה.
    def begin(state):
        return plan("getTasks")

    # פענוח דיווח: מעביר למודל את הטקסט ואת רשימת המשימות ומקבל מזהה משימה.
    def interpret(state):
        tasks = state["observation"]["data"]["tasks"]
        context = {"project": state["project"], "tasks": [
            {"id": task["id"], "description": task["description"]} for task in tasks]}
        try:
            task_id = model.interpret(state["report"], context).get("task_id")
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            return stop("model_error")
        return select_task(state, task_id)

    # בחירת משימה: בודק שהמשימה קיימת ושיום הסיום הצפוי מאוחר מהיעד.
    def select_task(state, task_id):
        tasks = state["observation"]["data"]["tasks"]
        task = next((item for item in tasks if item["id"] == task_id), None)
        if task is None:
            return {"route": "clarify", "clarification": {
                "kind": "task_id", "allowed": [item["id"] for item in tasks],
                "question": "איזו משימה התעכבה?"}}
        if task["forecast"] <= task["due"]:
            return stop("on_time", task_id=task_id) | {"task_id": task_id}
        return plan("checkAvailability", task_id=task_id, due=task["due"],
                    events=[{"event": "task_selected", "task_id": task_id}])

    # תקציב צעדים: עוצר אם נוצלו כל הקריאות או מעביר להפעלת הכלי.
    def gate(state):
        if state["steps"] >= state["budget"]:
            return stop("step_limit", steps=state["steps"], next_tool=state["action"])
        return {"route": "execute_tool"}

    # הפעלת כלי: מכין את הקלט, קורא לכלי, סופר את הקריאה ושומר את התוצאה.
    def execute_tool(state):
        name = state["action"]
        args = {"project": state["project"]}
        conversation = Conversation(state["actor"], state["project"])
        conversation.facts["availability"] = state["availability"]
        if name in ("checkAvailability", "analyzeWorkload"):
            args["due"] = state["due"]
        elif name == "suggestReallocation":
            args["task_id"] = state["task_id"]
        elif name == "saveApprovedPlan":
            proposal = state["proposal"]
            identifier = proposal["proposal_id"]
            args["proposal_id"] = identifier
            conversation.proposals[identifier] = proposal
            conversation.approval = state["approval"]
        response = tools.dispatch(name, args, conversation)
        return {"observation": response, "missing_slots": conversation.facts.get("missing_slots", {}),
                "steps": state["steps"] + 1,
                "events": [{"event": "tool", "tool": name, "attempt": state["attempt"],
                            "input": args, "observation": response}]}

    # ניתוב לפי תוצאה: בוחר את הכלי הבא, הבהרה, ניסיון חוזר או סיום.
    def observe(state):
        reply = state["observation"]
        action = state["action"]
        if not reply["ok"]:
            error = reply["error"]
            if error["retryable"] and state["attempt"] == 1:
                return {"attempt": 2, "route": "gate"}
            return stop("tool_error", error=error)
        data = reply["data"]
        if action == "getTasks":
            return {"route": "interpret"}
        if action == "checkAvailability":
            return plan("analyzeWorkload")
        if action == "analyzeWorkload":
            return plan("suggestReallocation")
        if action == "saveApprovedPlan":
            return stop("saved", **data)
        if not data["best"]:
            missing = [member for member, reason in data["excluded"].items()
                       if reason == "missing_availability"]
            if missing:
                return {"route": "clarify", "clarification": {
                    "kind": "availability",
                    "requested": {member: sorted(set(state["missing_slots"][member]))
                                  for member in missing},
                    "question": "מהן שעות הזמינות של חברי הצוות?"}}
            return stop("no_alternative", excluded=data["excluded"])
        return {"proposal": data["best"][0], "route": "explain"}

    # עצירה להבהרה: מקבל את הנתון החסר, מאמת אותו וממשיך באותה שיחה.
    def clarify(state):
        request = state["clarification"]
        value = interrupt(request)
        if request["kind"] == "task_id":
            if not isinstance(value, str) or value not in request["allowed"]:
                return stop("invalid_clarification", field="task_id")
            return select_task(state, value)
        requested = request["requested"]
        if not isinstance(value, dict) or set(value) != set(requested):
            return stop("invalid_clarification", field="availability")
        available = {member: dict(days) for member, days in state["availability"].items()}
        for member, days in value.items():
            if (not isinstance(days, dict) or set(days) != {str(day) for day in requested[member]}
                    or any(type(hours) is not int or hours < 0 for hours in days.values())):
                return stop("invalid_clarification", field="availability")
            available.setdefault(member, {}).update(days)
        return plan("checkAvailability", availability=available,
                    events=[{"event": "clarified_availability", "values": value}])

    # נימוק להצעה: מבקש מהמודל הסבר ועובר לנימוק מדומה במקרה של תקלה.
    def explain(state):
        try:
            reason = model.explain(state["proposal"])
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            reason = MockModel().explain(state["proposal"])
        return {"reason": reason}

    # אישור מנהל: עוצר לקבלת החלטה על ההצעה ומנתב לשמירה אם האישור מתאים.
    def approve(state):
        identifier = state["proposal"]["proposal_id"]
        decision = interrupt({"kind": "approval", "proposal": state["proposal"],
                              "reason": state["reason"]})
        if not isinstance(decision, dict) or decision.get("proposal_id") != identifier:
            return stop("invalid_approval")
        if decision.get("approved") is False:
            return stop("rejected")
        if decision.get("approved") is not True:
            return stop("invalid_approval")
        return plan("saveApprovedPlan", approval=identifier,
                    events=[{"event": "approval_received", "proposal_id": identifier}])

    # סיום הגרף: מנקה את האישור ומוסיף ליומן אירוע סיום.
    def finish(state):
        return {"approval": None, "events": [{"event": "finished", "status": state["status"]}]}

    graph = StateGraph(FairWorkState)
    for node in (begin, interpret, gate, execute_tool, observe, clarify, explain, approve, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "begin")
    graph.add_edge("begin", "gate")
    graph.add_conditional_edges("interpret", lambda s: s["route"], ["gate", "clarify", "finish"])
    graph.add_conditional_edges("gate", lambda s: s["route"], ["execute_tool", "finish"])
    graph.add_edge("execute_tool", "observe")
    graph.add_conditional_edges("observe", lambda s: s["route"], ["interpret", "gate", "clarify", "explain", "finish"])
    graph.add_conditional_edges("clarify", lambda s: s["route"], ["gate", "finish"])
    graph.add_edge("explain", "approve")
    graph.add_conditional_edges("approve", lambda s: s["route"], ["gate", "finish"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
