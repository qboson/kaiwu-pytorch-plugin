"""Pure structural audit of SA ledger JSONL rows.

The audit validates schema, sequence continuity, RUN/INTENT/RESULT links,
and result status fields without reading or mutating ledger state files.
"""
from __future__ import annotations

ROW_SCHEMA = "GPU_FORECASTING_SA_ATTEMPT_V2"
EVENT_RUN = "RUN"
EVENT_INTENT = "INTENT"
EVENT_RESULT = "RESULT"
VALID_EVENTS = (EVENT_RUN, EVENT_INTENT, EVENT_RESULT)
VALID_RESULT_STATUS = ("OK", "FAILED", "UNKNOWN_CONSERVATIVE")


def as_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def analyze_rows(rows: list[dict], *, contract_id: str, categories: dict) -> dict:
    """Pure JSONL structural audit; does not read state."""
    problems: list[str] = []
    runs: dict[str, dict] = {}
    intents: list[dict] = []
    results: list[dict] = []
    intent_by_id: dict[str, dict] = {}
    result_by_id: dict[str, dict] = {}
    for line_no, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            problems.append(f"Line {line_no} is not a JSON object")
            continue
        if row.get("schema") != ROW_SCHEMA:
            problems.append(f"Line {line_no} has invalid schema: {row.get('schema')!r}")
        if row.get("contract_id") != contract_id:
            problems.append(
                f"Line {line_no} contract_id {row.get('contract_id')!r} "
                f"does not match {contract_id!r}"
            )
        event = row.get("event")
        if event not in VALID_EVENTS:
            problems.append(f"Line {line_no} has invalid event type: {event!r}")
            continue
        if event == EVENT_RUN:
            run_id = row.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                problems.append(f"Line {line_no} RUN has invalid run_id")
                continue
            if run_id in runs:
                problems.append(f"Duplicate RUN record: {run_id}")
                continue
            if row.get("category") not in categories:
                problems.append(f"RUN {run_id} has invalid category: {row.get('category')!r}")
                continue
            planned = as_int(row.get("planned_calls"))
            if planned is None or planned <= 0:
                problems.append(f"RUN {run_id} has invalid planned_calls")
            runs[run_id] = row
            continue
        attempt_id = row.get("attempt_id")
        seq = as_int(row.get("seq"))
        run_id = row.get("run_id")
        category = row.get("category")
        if not isinstance(attempt_id, str) or not attempt_id:
            problems.append(f"Line {line_no} {event} has invalid attempt_id")
            continue
        if seq is None or seq < 1:
            problems.append(f"Line {line_no} {event} has invalid seq: {row.get('seq')!r}")
            continue
        if not isinstance(run_id, str) or not run_id:
            problems.append(f"Line {line_no} {event} has invalid run_id")
            continue
        if category not in categories:
            problems.append(f"Line {line_no} {event} has invalid category: {category!r}")
            continue
        if event == EVENT_INTENT:
            if attempt_id != f"ATT-{seq:06d}":
                problems.append(
                    f"INTENT attempt_id {attempt_id} does not match seq {seq}"
                )
            if attempt_id in intent_by_id:
                problems.append(f"Duplicate INTENT attempt_id: {attempt_id}")
                continue
            intents.append(row)
            intent_by_id[attempt_id] = row
        else:
            status = row.get("status")
            if status not in VALID_RESULT_STATUS:
                problems.append(f"RESULT {attempt_id} has invalid status: {status!r}")
            if attempt_id in result_by_id:
                problems.append(f"Duplicate RESULT attempt_id: {attempt_id}")
                continue
            results.append(row)
            result_by_id[attempt_id] = row

    expected = set(range(1, len(intents) + 1))
    seen = {int(r["seq"]) for r in intents}
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        problems.append(
            f"INTENT seq is not contiguous: missing {missing[:8]}, "
            f"extra/duplicate {extra[:8]}"
        )
    if len(intents) != len(intent_by_id):
        problems.append("INTENT attempt_id is not unique")
    for intent in intents:
        run = runs.get(str(intent["run_id"]))
        if run is None:
            problems.append(
                f"INTENT {intent['attempt_id']} references run "
                f"{intent['run_id']} with no RUN record"
            )
        elif run.get("category") != intent.get("category"):
            problems.append(
                f"INTENT {intent['attempt_id']} category does not match RUN "
                f"{intent['run_id']}"
            )
    for result in results:
        intent = intent_by_id.get(str(result["attempt_id"]))
        if intent is None:
            problems.append(f"Orphan RESULT: {result['attempt_id']} has no matching INTENT")
            continue
        for field in ("seq", "run_id", "category"):
            if result.get(field) != intent.get(field):
                problems.append(
                    f"RESULT {result['attempt_id']} field {field} "
                    f"{result.get(field)!r} does not match INTENT {intent.get(field)!r}"
                )
        if result.get("ok") not in (True, False, None):
            problems.append(f"RESULT {result['attempt_id']} has invalid ok field")
    unfinished = [i for i in intents if i["attempt_id"] not in result_by_id]
    for run_id, row in runs.items():
        planned = as_int(row.get("planned_calls"))
        attempts = sum(1 for i in intents if i["run_id"] == run_id)
        if planned is not None and attempts > planned:
            problems.append(
                f"run {run_id} has {attempts} INTENT rows, exceeding planned {planned}"
            )
    return {
        "problems": problems,
        "runs": runs,
        "intents": intents,
        "results": results,
        "intent_by_id": intent_by_id,
        "result_by_id": result_by_id,
        "unfinished": unfinished,
    }
