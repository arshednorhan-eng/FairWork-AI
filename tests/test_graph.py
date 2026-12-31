from unittest.mock import patch

from langgraph.types import Command

from src.graph import GraphTools, build_graph, start_state
from src.graph_demo import REPORT, config, fixture, run_scenario


# מסלול הצלחה: בודק עצירה לאישור תקף ושמירה אחרי החידוש.
def test_success_waits_for_exact_approval_and_saves(tmp_path):
    path = tmp_path / "project.json"
    fixture(path)
    before = path.read_bytes()
    graph = build_graph(GraphTools(path))
    settings = config("success")
    graph.invoke(start_state(REPORT), settings)
    snapshot = graph.get_state(settings)
    assert snapshot.next == ("approve",)
    assert snapshot.interrupts[0].value["kind"] == "approval"
    assert path.read_bytes() == before
    identifier = snapshot.values["proposal"]["proposal_id"]
    final = graph.invoke(Command(resume={"approved": True, "proposal_id": identifier}), settings)
    assert final["result"] == {"task_id": "T1", "owner": "B", "revision": 1}
    assert path.read_bytes() != before
    assert final["status"] == "saved"
    assert [item["tool"] for item in final["events"] if item["event"] == "tool"] == [
        "getTasks", "checkAvailability", "analyzeWorkload", "suggestReallocation", "saveApprovedPlan"]


# מסלול מידע חסר: בודק עצירה, השלמה וחידוש באותה שיחה.
def test_missing_information_resumes_in_same_thread(tmp_path):
    path = tmp_path / "project.json"
    result = run_scenario("missing", path, None)
    assert result["status"] == "saved"
    assert result["isolation"] == {"paused_thread": "missing", "paused_next": ["clarify"],
                                   "other_thread": "independent-thread", "other_status": "on_time",
                                   "other_task": "T2"}
    interrupts = [event for event in result["trace"] if event["node"] == "interrupt"]
    assert [item["requests"][0]["kind"] for item in interrupts] == ["availability", "approval"]
    assert interrupts[0]["requests"][0]["requested"] == {"B": [3]}
    assert {event["thread_id"] for event in interrupts} == {"missing"}


# מסלול כשל זמני: בודק ניסיון חוזר אחד והמשך מוצלח.
def test_transient_failure_retries_once(tmp_path):
    result = run_scenario("temporary_failure", tmp_path / "project.json", None)
    calls = [entry["update"]["events"][0] for entry in result["trace"]
             if entry["node"] == "execute_tool" and entry["update"]["events"][0]["tool"] == "checkAvailability"]
    assert [(call["attempt"], call["observation"]["ok"]) for call in calls] == [(1, False), (2, True)]
    assert calls[0]["observation"]["error"]["retryable"]
    assert result["status"] == "saved"


# מסלול תקציב: בודק עצירה לפני הפעלת הכלי הבא.
def test_step_budget_stops_before_next_tool(tmp_path):
    path = tmp_path / "project.json"
    result = run_scenario("budget", path, None)
    assert result["status"] == "step_limit"
    assert result["result"] == {"steps": 2, "next_tool": "analyzeWorkload"}
    assert sum(record["node"] == "execute_tool" for record in result["trace"]) == 2
    assert GraphTools(path).read()["revision"] == 0


# כשל שמירה: בודק שבתי הקובץ המקורי נשמרים.
def test_failed_save_preserves_original_bytes(tmp_path):
    path = tmp_path / "project.json"
    fixture(path)
    before = path.read_bytes()
    graph = build_graph(GraphTools(path))
    settings = config("write_failure")
    pending = graph.invoke(start_state(REPORT), settings)
    identifier = pending["proposal"]["proposal_id"]
    with patch("src.tools.os.replace", side_effect=OSError("simulated write failure")):
        final = graph.invoke(Command(resume={"approved": True, "proposal_id": identifier}), settings)
    assert final["status"] == "tool_error"
    assert path.read_bytes() == before
    attempts = [event["attempt"] for event in final["events"] if event.get("tool") == "saveApprovedPlan"]
    assert attempts == [1, 2]


# אישור שגוי: בודק שהצעה אחרת אינה נשמרת.
def test_wrong_approval_does_not_save(tmp_path):
    path = tmp_path / "project.json"
    fixture(path)
    graph = build_graph(GraphTools(path))
    settings = config("wrong_approval")
    graph.invoke(start_state(REPORT), settings)
    final = graph.invoke(Command(resume={"approved": True, "proposal_id": "wrong"}), settings)
    assert final["status"] == "invalid_approval"
    assert GraphTools(path).read()["revision"] == 0
