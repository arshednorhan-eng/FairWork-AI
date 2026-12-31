"""Produce reproducible graph traces from synthetic fixtures."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from langgraph.types import Command

from src.agent import GeminiModel, MockModel
from src.graph import GraphTools, build_graph, start_state

ROOT = Path(__file__).resolve().parents[1]
REPORT = "משימה T1 צפויה להתעכב"


# מזהה שיחה: מגדיר thread_id ותקרת רקורסיה להרצת הגרף.
def config(thread_id):
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 64}


# נתוני הדגמה: יוצר עותק של הפרויקט ומסיר זמינות ל־B בתרחיש המידע החסר.
def fixture(path, missing=False):
    data = json.loads((ROOT / "data/project.json").read_text())
    if missing:
        data["members"]["B"]["availability"].pop("3")
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# עקבות הרצה: אוסף עדכוני צמתים ובקשות קלט לפי מזהה השיחה.
def stream(graph, value, settings):
    records = []
    thread_id = settings["configurable"]["thread_id"]
    for update in graph.stream(value, settings, stream_mode="updates"):
        for node, state in update.items():
            if node == "__interrupt__":
                records.append({"thread_id": thread_id, "node": "interrupt", "requests": [item.value for item in state]})
            else:
                records.append({"thread_id": thread_id, "node": node, "update": state})
    return records


# הרצת תרחיש: מפעיל את הגרף, מזין תשובות מוכנות ומחזיר תוצאה ועקבות.
def run_scenario(name, path, model):
    fixture(path, missing=name == "missing")
    tools = GraphTools(path, failures={"checkAvailability": 1} if name == "temporary_failure" else None)
    graph = build_graph(tools, model)
    settings = config(name)
    events = stream(graph, start_state(REPORT, budget=2 if name == "budget" else 10), settings)
    isolation = None
    if name == "missing":
        other = config("independent-thread")
        events.extend(stream(graph, start_state("משימה T2"), other))
        first = graph.get_state(settings)
        second = graph.get_state(other)
        isolation = {"paused_thread": name, "paused_next": list(first.next),
                     "other_thread": "independent-thread", "other_status": second.values["status"],
                     "other_task": second.values["task_id"]}
        events.extend(stream(graph, Command(resume={"B": {"3": 10}}), settings))
    snapshot = graph.get_state(settings)
    pending = snapshot.interrupts
    if pending and pending[0].value["kind"] == "approval":
        identifier = pending[0].value["proposal"]["proposal_id"]
        events.extend(stream(graph, Command(resume={"approved": True, "proposal_id": identifier}), settings))
    final = graph.get_state(settings).values
    expected = "step_limit" if name == "budget" else "saved"
    if final["status"] != expected:
        raise RuntimeError(f"{name}: expected {expected}, received {final['status']}")
    return {"scenario": name, "model": type(model).__name__, "thread_id": name,
            "trace": events, "isolation": isolation, "status": final["status"],
            "steps": final["steps"], "result": final["result"]}


# הרצת כל המסלולים: מדגים הצלחה, מידע חסר, כשל זמני ומיצוי תקציב.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-traces", action="store_true")
    args = parser.parse_args()
    model = GeminiModel() if os.getenv("GEMINI_API_KEY") else MockModel()
    with TemporaryDirectory() as directory:
        for name in ("success", "missing", "temporary_failure", "budget"):
            result = run_scenario(name, Path(directory) / "project.json", model)
            output = json.dumps(result, ensure_ascii=False, indent=2)
            print(output)
            if args.write_traces:
                target = ROOT / "docs/traces/milestone2"
                target.mkdir(parents=True, exist_ok=True)
                (target / f"{name}.json").write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
