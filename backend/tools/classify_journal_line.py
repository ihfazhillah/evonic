"""Bridge tool: classify one journal Log entry via the journal.log_classification Decision Profile.

This module performs no classification itself; the decision model reads the entry's meaning.
"""

PROFILE_KEY = "journal.log_classification"


def execute(agent, args: dict) -> dict:
    entry = (args.get("entry") or "").strip()
    if not entry:
        return {"error": "entry is required"}
    try:
        from models.db import db
        from backend.tools.lib.decision_runtime import DecisionRuntime, DecisionRuntimeError, RuntimeRequest
        profile = db.get_decision_profile(PROFILE_KEY)
        if not profile:
            return {"error": "profile_not_found"}
        req = RuntimeRequest(
            profile_key=PROFILE_KEY,
            profile_version=str(profile["policy_version"]),
            input_context={"journal_entry": entry},
            channel="agent_tool",
            rate_limit_key=PROFILE_KEY,
        )
        try:
            result = DecisionRuntime(db).invoke(req)
        except DecisionRuntimeError as exc:
            code = getattr(getattr(exc, "code", None), "value", str(exc))
            return {"error": code, "note": "Classify this entry manually."}
        if result.error:
            return {"error": result.error.code.value, "note": "Classify this entry manually."}
        fields = {f.key: f.value for f in result.fields}
        return {"category": fields.get("category"), "mode": profile["mode"]}
    except Exception as exc:
        return {"error": f"classification_failed: {type(exc).__name__}"}
