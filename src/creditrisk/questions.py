"""Local answers to analyst questions using only the current model result."""
from __future__ import annotations

import re

from .agent import ClientCase
from .config import BAND_LOW_MAX, BAND_MEDIUM_MAX


_SUBJECT = r"(?:this |the )?(?:client|applicant|application|case|borrower|score|risk|it)"
_WHY = re.compile(
    rf"why (?:is|was) {_SUBJECT} (?:at |rated |considered )?(?:(?:high|medium|low)(?: risk)?|risky)"
    r"|why (?:this |the )?(?:risk band|risk score|prediction|score)"
    r"|(?:what|which) (?:are the )?(?:main |top |key )?(?:drivers|factors|reasons)(?: drive (?:the |this )?risk)?"
    r"|what drives (?:the |this )?(?:risk|score|prediction)"
)
_BAND = re.compile(r"what is (?:this (?:application|client) s |the |its )?(?:risk band|risk score|default probability|probability of default)")
_DIRECTION = re.compile(
    r"(?:what|which)(?: factors| features| reasons)? (raise|raises|increase|increases|lower|lowers|reduce|reduces|decrease|decreases) (?:the |this )?risk"
)
_CHANGE = re.compile(
    r"what changed(?: in (?:the |this )?(?:scenario|score))?"
    r"|how (?:did|does) (?:the |this )?(?:risk |default )?(?:score|probability|estimate|risk) (?:change|compare)(?: to the original)?"
    r"|compare (?:the |this )?scenario (?:with|to) (?:the )?original"
)


def answer_question(question: str, case: ClientCase, original_probability: float) -> str:
    """Match supported questions in full; return a scoped reply on other wording."""
    words = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
    if _CHANGE.fullmatch(words):
        delta = (case.probability - original_probability) * 100
        return (
            f"The original probability was {original_probability:.1%}. "
            f"The current estimate is {case.percent}, a change of {delta:+.2f} percentage points."
        )

    score = f"The model estimates a {case.percent} default probability, in the {case.band} band."
    if _BAND.fullmatch(words):
        return (
            f"{score} Low is below {BAND_LOW_MAX:.0%}, medium runs from {BAND_LOW_MAX:.0%} "
            f"up to {BAND_MEDIUM_MAX:.0%}, and high begins at {BAND_MEDIUM_MAX:.0%}."
        )

    direction = _DIRECTION.fullmatch(words)
    if direction or _WHY.fullmatch(words):
        factors = sorted(case.reasons, key=lambda item: abs(item["shap"]), reverse=True)
        if direction:
            where = "up" if direction.group(1) in {"raise", "raises", "increase", "increases"} else "down"
            sign = 1 if where == "up" else -1
            factors = [reason for reason in factors if sign * reason["shap"] > 0]
            if not factors:
                return f"{score} None of the displayed SHAP factors pushed the estimate {where}."
        if not factors:
            return f"{score} No factor contributions are available for this application."
        lines = [score, "Largest matching SHAP contributions, in log-odds:"]
        for item in factors[:3]:
            lines.append(f"- {item['label']} = {item['value']} ({item['shap']:+.4f}).")
        return "\n".join(lines)

    return (
        "I can answer questions about the current risk band, its SHAP factors, or the change "
        "from the original application. Try “Which factors lower risk?” or “What changed?”"
    )
