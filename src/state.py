from dataclasses import dataclass, field


@dataclass
class Conversation:
    actor: str
    project: str
    history: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    proposals: dict = field(default_factory=dict)
    approval: str | None = None
    trace: list = field(default_factory=list)
    calls: int = 0

    # הקשר למודל: מחזיר הקשר מצומצם או היסטוריית שיחה מלאה.
    def context(self, compact):
        if compact:
            return {"project": self.project, "facts": self.facts}
        return {"project": self.project, "history": self.history}


class Sessions:
    # אתחול שיחות: יוצר מאגר למצבי שיחה.
    def __init__(self):
        self.items = {}

    # פתיחת שיחה: טוענת או יוצרת מצב לפי מזהה ובודקת התאמת שחקן ופרויקט.
    def open(self, identifier, actor, project):
        if identifier not in self.items:
            self.items[identifier] = Conversation(actor, project)
        session = self.items[identifier]
        if (session.actor, session.project) != (actor, project):
            raise PermissionError("session identity mismatch")
        return session
