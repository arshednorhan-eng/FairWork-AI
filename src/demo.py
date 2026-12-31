import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from src.agent import Agent, MockModel, GeminiModel
from src.state import Sessions
from src.tools import Tools

ROOT = Path(__file__).resolve().parents[1]


# שמירת עקבות: כותב את הנתונים לקובץ JSON.
def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


# הדגמת אבן דרך 1: מריצה את הסוכן הקודם ומציגה את תוצאותיו.
def demo(write_traces):
    mock = MockModel()
    model = GeminiModel() if os.getenv("GEMINI_API_KEY") else mock
    with TemporaryDirectory() as directory:
        path = Path(directory) / "project.json"
        for scenario, failures in [("normal", {}), ("transient", {"checkAvailability": 1})]:
            shutil.copy(ROOT / "data/project.json", path)
            session = Sessions().open(scenario, "A", "demo")
            agent = Agent(Tools(path, failures), model)
            result = agent.run(session, "משימה T1 צפויה להתעכב")
            trace = {"model": type(model).__name__, "result": result}
            if result["status"] == "awaiting_approval":
                trace["save"] = agent.decide(session, result["proposal"]["proposal_id"], True)
            trace["events"] = session.trace
            print(scenario, json.dumps(trace, ensure_ascii=False))
            if write_traces:
                write_json(ROOT / "docs/traces" / f"{scenario}.json", trace)

        question = "אפשר לבדוק אותה?"
        comparison = []
        for compact in (False, True):
            shutil.copy(ROOT / "data/project.json", path)
            agent = Agent(Tools(path), mock)
            session = Sessions().open("comparison", "A", "demo")
            session.history.append({"report": "הדוח מיועד למפגש יום שני"})
            agent.run(session, "משימה T1 צפויה להתעכב")
            context = session.context(compact)
            characters = len(json.dumps(context, ensure_ascii=False))
            answer = agent.run(session, question, compact)
            proposal = answer.get("proposal", {})
            comparison.append({"context": "compact" if compact else "full",
                               "characters": characters, "status": answer["status"],
                               "correct": (proposal.get("task_id"), proposal.get("to")) == ("T1", "B"),
                               "lost": "original wording and Monday meeting note" if compact else ""})
        print("comparison", json.dumps(comparison, ensure_ascii=False))
        if write_traces:
            write_json(ROOT / "docs/traces/context_comparison.json", comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-traces", action="store_true")
    demo(parser.parse_args().write_traces)
