"""The explanation agent.

Gemini gets ONLY tools that return the model score and SHAP reasons for the
current application (no ID, no raw record). The agent loop is written out
explicitly (Gemini REST API, function calling): the model asks for a tool, we
run it and send back the result, until it writes the final text (max 6 steps).
A deterministic checker then flags any feature the text mentions that is not
one of the SHAP reasons ("invented facts"). `template_explanation` is the
no-LLM baseline. Standard library only."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .labels import FEATURE_LABELS

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_STEPS = 6

SYSTEM_PROMPT = """You are a credit-risk assistant for a loan officer.
Rules:
1. First call get_risk_score and get_top_reasons. Use describe_feature if a feature name is unclear.
2. Use ONLY facts returned by the tools. Do not invent features, values, causes or advice about
   the person's private life. If something is unknown, say it is unknown.
3. Write 4-7 short sentences in plain English: the default probability (as a percent with one
   decimal, exactly as the tool returns it) and risk band, then the main reasons in order of
   importance, each with its value and whether it increases or decreases risk.
   Use the reason labels exactly as the tool returns them.
4. Say that this is a model estimate to support, not replace, a human decision.
5. Never mention gender, ethnicity or other protected attributes."""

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
    url = API_URL.format(model=model)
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


def explain(case: ClientCase, use_llm: bool = True, post=None) -> tuple[str, str, list[str]]:
    """Return (text, source, tool_calls). Falls back to the template if the LLM is unavailable."""
    if use_llm:
        try:
            text, trace = gemini_explanation(case, post=post)
            return text, "gemini", trace
        except Exception as e:  # network, quota, missing key
            return template_explanation(case) + f"\n(LLM unavailable: {type(e).__name__})", "template", []
    return template_explanation(case), "template", []


_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def check_faithfulness(text: str, case: ClientCase) -> dict:
    """Automatic 'no invented facts' check.
    - invented_features: feature labels mentioned in text that are not SHAP reasons
    - probability_ok: the stated probability is within 0.5 pp of the model output
    """
    low = text.lower()
    reason_labels = {r["label"].lower() for r in case.reasons}
    mentioned = {lab for lab in FEATURE_LABELS.values() if lab.lower() in low}
    invented = sorted(m for m in mentioned if m.lower() not in reason_labels
                      and not any(m.lower() in rl for rl in reason_labels))
    covered = sorted(r["label"] for r in case.reasons if r["label"].lower() in low)
    pcts = [float(x) for x in _PCT.findall(text)]
    target = case.probability * 100
    prob_ok = any(abs(p - target) <= 0.5 for p in pcts)
    return {
        "invented_features": invented,
        "reasons_covered": len(covered),
        "reasons_total": len(case.reasons),
        "probability_ok": prob_ok,
        "passed": prob_ok and not invented,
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
    }
