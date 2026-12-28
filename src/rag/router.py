"""Deterministic 0ms query router: skips retrieval for pure greetings, thanks, and farewells."""

from __future__ import annotations

import re

_HEBREW_RE = re.compile(r"[\u0590-\u05ff]")

_GREETING_RE = re.compile(
    r"^(?:"
    r"hi|hello|hey|yo|sup|hiya|good\s+(?:morning|afternoon|evening)|"
    r"היי|הי|שלום|אהלן|מה\s+(?:קורה|נשמע|המצב|שלומך)|בוקר\s+טוב|ערב\s+טוב"
    r")[\s!?.🙏👋]*$",
    re.IGNORECASE,
)

_THANKS_RE = re.compile(
    r"^(?:"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|thx|ty|appreciate\s+it|"
    r"תודה(?:\s+רבה)?|תודה\s+לך|מעולה\s+תודה|אחלה\s+תודה"
    r")[\s!?.🙏]*$",
    re.IGNORECASE,
)

_FAREWELL_RE = re.compile(
    r"^(?:"
    r"bye|goodbye|see\s+you|take\s+care|"
    r"ביי|להתראות|יום\s+טוב|שבוע\s+טוב"
    r")[\s!?.👋]*$",
    re.IGNORECASE,
)


def route_query(question: str) -> str | None:
    """Return an instant reply for pure small-talk, or None when RAG retrieval is needed."""
    cleaned = question.strip()
    if not cleaned:
        return None

    is_he = bool(_HEBREW_RE.search(cleaned))

    if _GREETING_RE.match(cleaned):
        return (
            "היי! אני העוזר של מתן אלמליח. אפשר לשאול אותי על הניסיון שלו ב־AI ו־Frontend, "
            "פרויקטים, הסמכות, או המלצות."
            if is_he
            else "Hi! I'm Matan Elmaliach's portfolio assistant. Feel free to ask about his AI "
            "engineering work, frontend experience, skills, certifications, or recommendations."
        )

    if _THANKS_RE.match(cleaned):
        return (
            "בשמחה! אם יש לך עוד שאלות על הניסיון או הפרויקטים של מתן, אני כאן."
            if is_he
            else "You're welcome! Let me know if you have any other questions about Matan's "
            "experience or projects."
        )

    if _FAREWELL_RE.match(cleaned):
        return (
            "להתראות! אפשר תמיד ליצור קשר גם ישירות במייל matan2288@gmail.com."
            if is_he
            else "Goodbye! Feel free to reach out anytime at matan2288@gmail.com."
        )

    return None


def should_retrieve(question: str) -> bool:
    """Return True when the query should go through hybrid FAISS + BM25 retrieval."""
    return route_query(question) is None
