"""The explanation agent.

Gemini gets ONLY tools that return the model score and SHAP reasons for the
current application (no ID, no raw record). The agent loop is written out
explicitly (Gemini REST API, function calling): the model asks for a tool, we
run it and send back the result, until it writes the final text (max 6 steps).
The checker compares explicit claims with the tool outputs. Clarity and
unsupported free-text claims require human review. Standard library only."""
from __future__ import annotations

import json
from decimal import Decimal
import http.client
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .labels import FEATURE_LABELS

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_STEPS = 6

OUTPUT_RULES = """Use ONLY facts returned by the tools. Do not invent features, values, causes or advice about
   the person's private life. If something is unknown, say it is unknown.
Write 4-7 short sentences in plain English: the default probability (as a percent with one
   decimal, exactly as the tool returns it) and risk band, then the main reasons in order of
   importance, each with its value and whether it increases or decreases risk.
   Use the reason labels exactly as the tool returns them.
Say that this is a model estimate to support, not replace, a human decision.
Never mention gender, ethnicity or other protected attributes."""

SYSTEM_PROMPT = (
    "You are a credit-risk assistant for a loan officer. First call get_risk_score and get_top_reasons. "
    "Use describe_feature if a feature name is unclear.\n" + OUTPUT_RULES
)

TOOL_DECLARATIONS = [
    {"name": "get_risk_score",
     "description": "Return the model's predicted default probability (percent) and risk band for the current application.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_top_reasons",
     "description": "Return the top-k SHAP reasons (label, value, shap, direction) for the current application.",
     "parameters": {"type": "object", "properties": {"k": {"type": "integer", "description": "number of reasons, 1-5"}}}},
    {"name": "describe_feature",
     "description": "Return a plain-language description of a feature label used in the reasons.",
     "parameters": {"type": "object", "properties": {"feature_label": {"type": "string"}},
                    "required": ["feature_label"]}},
]


@dataclass
class ClientCase:
    probability: float
    band: str
    reasons: list[dict] = field(default_factory=list)

    @property
    def percent(self) -> str:
        return f"{self.probability * 100:.1f}%"


def template_explanation(case: ClientCase) -> str:
    """Baseline: fixed template, no LLM."""
    lines = [f"Estimated default probability: {case.percent} ({case.band} risk)."]
    for r in case.reasons:
        lines.append(f"- {r['label']} = {r['value']} {r['direction']}.")
    lines.append("This is a model estimate to support, not replace, a human decision.")
    return "\n".join(lines)


def make_tools(case: ClientCase):
    """Tool functions the agent may call. They only see this one case."""

    def get_risk_score() -> dict:
        return {"default_probability_percent": round(case.probability * 100, 1), "risk_band": case.band}

    def get_top_reasons(k: int = 5) -> dict:
        k = max(1, min(int(k), len(case.reasons)))
        return {"reasons": [{x: r[x] for x in ("label", "value", "shap", "direction")} for r in case.reasons[:k]]}

    def describe_feature(feature_label: str) -> dict:
        for key, lab in FEATURE_LABELS.items():
            if feature_label.lower() in (lab.lower(), key.lower()):
                return {"feature": lab, "description": f"{lab} (dataset column {key}) from the Home Credit application data."}
        return {"feature": feature_label, "description": "unknown feature"}

    return [get_risk_score, get_top_reasons, describe_feature]


def http_post(url: str, payload: dict, api_key: str, retries: int = 5) -> dict:
    """POST JSON to Gemini; waits and retries on 429/503 (free-tier rate limits)."""
    data = json.dumps(payload).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": api_key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(15 * (attempt + 1))
                continue
            raise


def gemini_explanation(case: ClientCase, post=None, api_key: str | None = None,
                       model: str | None = None) -> tuple[str, list[str]]:
    """Agent loop. Returns (final text, list of tool calls made)."""
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not api_key and post is None:
        raise RuntimeError("GEMINI_API_KEY is not set (copy .env.example to .env)")
    post = post or http_post
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    url = API_URL.format(model=urllib.parse.quote(model, safe=""))
    tools = {f.__name__: f for f in make_tools(case)}
    contents = [{"role": "user", "parts": [{"text": "Explain the credit-risk result for the current loan application."}]}]
    trace: list[str] = []
    for _ in range(MAX_STEPS):
        resp = post(url, {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
            "tools": [{"functionDeclarations": TOOL_DECLARATIONS}],
            "generationConfig": {"temperature": 0.2},
        }, api_key)
        parts = resp["candidates"][0]["content"].get("parts", [])
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            return "".join(p.get("text", "") for p in parts).strip(), trace
        contents.append({"role": "model", "parts": parts})
        results = []
        for c in calls:
            fn = tools.get(c["name"])
            out = fn(**(c.get("args") or {})) if fn else {"error": f"unknown tool {c['name']}"}
            trace.append(c["name"])
            results.append({"functionResponse": {"name": c["name"], "response": out}})
        contents.append({"role": "user", "parts": results})
    raise RuntimeError("agent did not finish within MAX_STEPS")


def _local_post(path: str, payload: dict) -> dict:
    # A literal loopback address and HTTPConnection avoid HTTP proxies and redirects.
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=90)
    try:
        connection.request("POST", path, body=json.dumps(payload).encode(),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local Ollama returned HTTP {response.status}")
        content = response.read(2_000_001)
        if len(content) > 2_000_000:
            raise ValueError("Local Ollama response exceeds the size limit")
        return json.loads(content)
    finally:
        connection.close()


def ollama_explanation(case: ClientCase, model: str | None = None, post=None) -> str:
    """Use an already installed local model, supplying the same case facts as Gemini's tools."""
    model = model or os.getenv("OLLAMA_MODEL", "")
    if not model or "cloud" in model.lower():
        raise ValueError("Set OLLAMA_MODEL to an installed local model")
    post = post or _local_post
    metadata = post("/api/show", {"model": model})
    if metadata.get("remote_model") or metadata.get("remote_host") or not metadata.get("model_info"):
        raise ValueError("Could not confirm installed local model weights")
    score, reasons, _ = make_tools(case)
    payload = {
        "model": model, "stream": False, "options": {"temperature": 0, "num_predict": 384},
        "messages": [
            {"role": "system", "content": "Explain this model estimate using the supplied tool results.\n" + OUTPUT_RULES},
            {"role": "user", "content": json.dumps({"get_risk_score": score(), "get_top_reasons": reasons()})},
        ],
    }
    response = post("/api/chat", payload)
    answer = response["message"]["content"].strip()
    if not answer or not response.get("done"):
        raise ValueError("Local Ollama did not return a complete explanation")
    return answer


def explain(case: ClientCase, use_llm: bool = True, post=None, *, provider: str | None = None) -> tuple[str, str, list[str]]:
    """Return (text, source, tool_calls). Falls back to the template if the LLM is unavailable."""
    if use_llm:
        provider = provider or os.getenv("CREDITRISK_LLM_PROVIDER", "gemini")
        if provider not in {"gemini", "ollama"}:
            raise ValueError("Choose gemini or ollama as the explanation provider")
        try:
            if provider == "ollama":
                return ollama_explanation(case, post=post), "ollama", []
            text, trace = gemini_explanation(case, post=post)
            return text, "gemini", trace
        except Exception as e:  # network, quota, missing key
            return template_explanation(case) + f"\n(LLM unavailable: {type(e).__name__})", "template", []
    return template_explanation(case), "template", []


# Recognize explicitly named tool labels, matching a longer label before a nested one.
# "Loan amount" also appears inside "Goods price / loan amount".
def _label_pattern(labels):
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(s) for s in sorted(labels, key=len, reverse=True))
                      + r")(?!\w)", re.IGNORECASE)


_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_PERCENT = re.compile(r"(?<![\w.])([-+]?\d+(?:\.\d+)?)\s*%")
_BAND = re.compile(r"\b(low|medium|high)[ -]risk\b|\brisk band(?: is| of|:)?\s+(low|medium|high)\b", re.I)
_DIRECTION = re.compile(r"\b(increas(?:e|es|ed|ing)|rais(?:e|es|ed|ing)|"
                        r"decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|lower(?:s|ed|ing)?)\s+"
                        r"(?:the\s+)?(?:default\s+)?risk\b", re.I)
_NEGATION = re.compile(r"\b(?:no|not|never|doesn't|didn't|cannot|can't)\b", re.I)


def _numbers(text):
    return {Decimal(token.replace(",", "")) for token in _NUMBER.findall(text)}


def check_faithfulness(text: str, case: ClientCase, *, stored_probability_digits: int | None = None) -> dict:
    """Check explicit score, band, feature, value and direction claims in English.

    Fail clear contradictions; refer unresolved statements to a reader. A pass covers
    these mechanical checks only. Free-text assertions and clarity still need a rater.
    The optional precision identifies older CSV scores rounded before storage.
    """
    reasons = {r["label"].casefold(): r for r in case.reasons}
    labels = {s.casefold(): s for s in FEATURE_LABELS.values()}
    labels.update({key: reason["label"] for key, reason in reasons.items()})
    pattern = _label_pattern(labels.values())
    covered, unexpected = set(), set()
    wrong_directions, wrong_values, review = set(), set(), set()
    source_numbers = set()
    for reason in case.reasons:
        source_numbers.update(_numbers(str(reason["value"])))
        source_numbers.add(Decimal(str(reason["shap"])))

    expected_pct = Decimal(case.percent.rstrip("%"))
    percentages = set()
    unclear_probability = False
    bands = set()
    unclear_band = False
    unsupported_numbers = set()
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    for sentence in sentences:
        mentioned = {match.group().casefold() for match in pattern.finditer(sentence)}
        other_labels = mentioned.difference(reasons)
        if other_labels and _NEGATION.search(sentence):
            review.add("an unlisted feature occurs in a negated statement")
        else:
            unexpected.update(other_labels)
        covered.update(mentioned.intersection(reasons))
        prose = pattern.sub(" ", sentence)
        reported_pct = {Decimal(pct) for pct in _PERCENT.findall(prose)}
        if reported_pct and re.search(r"\b(?:probability|estimate[d]?)\b", prose, re.I):
            prose = _PERCENT.sub(" ", prose)
            if _NEGATION.search(prose):
                review.add("negated probability statement")
                unclear_probability = True
            else:
                percentages.update(reported_pct)
        sentence_bands = {next(part for part in match.groups() if part).lower()
                          for match in _BAND.finditer(prose)}
        if sentence_bands and _NEGATION.search(prose):
            review.add("negated risk band")
            unclear_band = True
        else:
            bands.update(sentence_bands)
        numbers = _numbers(prose)
        unsupported_numbers.update(numbers - source_numbers)
        known = mentioned.intersection(reasons)
        if not known:
            continue
        if len(known) > 1:
            review.add("multiple factors in one sentence; check which value and direction belongs to each")
            continue
        reason = reasons[next(iter(known))]
        name = reason["label"]
        value = str(reason["value"])
        # Categorical values such as "Single / not married" can contain a negation.
        direction_prose = re.sub(re.escape(value), " ", prose, flags=re.I)
        directions = {match.group(1).lower().startswith(("increas", "rais"))
                      for match in _DIRECTION.finditer(direction_prose)}
        shap = float(reason["shap"])
        expected_increase = reason["direction"] == "increases risk"
        if shap and (shap > 0) != expected_increase:
            review.add(f"saved SHAP sign and direction disagree for {name}")
        if _NEGATION.search(direction_prose) or len(directions) != 1:
            review.add(f"check direction for {name}")
        elif directions.pop() != expected_increase:
            wrong_directions.add(name)
        if _NUMBER.fullmatch(value):
            if Decimal(value.replace(",", "")) not in numbers:
                if numbers:
                    wrong_values.add(name)
                else:
                    review.add(f"check value for {name}")
        elif not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", sentence, re.I):
            review.add(f"check value for {name}")

    probability_ok = percentages == {expected_pct}
    precision_ambiguous = False
    if not probability_ok and len(percentages) == 1 and stored_probability_digits is not None:
        # A six-decimal saved score can straddle a one-decimal percentage boundary.
        half_unit = 0.5 * 10 ** -stored_probability_digits
        possible = {Decimal(f"{(case.probability + delta) * 100:.1f}") for delta in (-half_unit, half_unit)}
        precision_ambiguous = percentages.issubset(possible)
        if precision_ambiguous:
            review.add("saved probability has insufficient precision to resolve rounding")
    band_ok = bands == {case.band.lower()}
    top3 = [r["label"].casefold() for r in case.reasons[:3]]
    top3_required = min(2, len(top3))
    top3_covered = sum(label in covered for label in top3)
    band_failed = not band_ok and (bool(bands) or not unclear_band)
    score_failed = not probability_ok and not precision_ambiguous and (bool(percentages) or not unclear_probability)
    failure = score_failed or band_failed or bool(
        unexpected or wrong_directions or wrong_values or unsupported_numbers
    ) or not top3 or top3_covered < top3_required
    status = "fail" if failure else "review" if review else "pass"
    return {
        "status": status, "passed": status == "pass",
        "invented_features": sorted(labels[key] for key in unexpected),
        "reasons_covered": len(covered), "reasons_total": len(reasons),
        "top3_covered": top3_covered, "top3_required": top3_required,
        "probability_ok": probability_ok, "band_ok": band_ok,
        "direction_conflicts": sorted(wrong_directions), "value_conflicts": sorted(wrong_values),
        "unsupported_numbers": sorted(str(value) for value in unsupported_numbers),
        "review_reasons": sorted(review),
    }


def run_case(case: ClientCase, use_llm: bool, post=None) -> dict:
    """Explain one case and check it. Used by evaluate.py and scripts/run_agent_eval.py."""
    text, source, trace = explain(case, use_llm=use_llm, post=post)
    chk = check_faithfulness(text, case)
    return {
        "agent_text": text, "agent_source": source, "agent_tool_calls": " > ".join(trace),
        "auto_passed": chk["passed"], "auto_probability_ok": chk["probability_ok"],
        "auto_invented_features": ", ".join(chk["invented_features"]),
        "auto_reasons_covered": f"{chk['reasons_covered']}/{chk['reasons_total']}",
        "auto_checker_version": 2, "auto_status": chk["status"], "auto_band_ok": chk["band_ok"],
        "auto_top3_covered": chk["top3_covered"],
        "auto_direction_conflicts": ", ".join(chk["direction_conflicts"]),
        "auto_value_conflicts": ", ".join(chk["value_conflicts"]),
        "auto_unsupported_numbers": ", ".join(chk["unsupported_numbers"]),
        "auto_review_reasons": "; ".join(chk["review_reasons"]),
    }
