import ast
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qdiffusion"
    / "simple"
    / "simple_train_example.py"
)
MODULE = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
FUNCTION = next(
    node
    for node in MODULE.body
    if isinstance(node, ast.FunctionDef) and node.name == "select_records"
)
NAMESPACE = {}
exec(compile(ast.Module(body=[FUNCTION], type_ignores=[]), str(MODULE_PATH), "exec"), NAMESPACE)

WORKFLOW_HELPERS_PATH = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qdiffusion"
    / "dplm"
    / "workflows"
    / "workflow_helpers.py"
)
WORKFLOW_MODULE = ast.parse(WORKFLOW_HELPERS_PATH.read_text(encoding="utf-8"))
WORKFLOW_FUNCTION = next(
    node
    for node in WORKFLOW_MODULE.body
    if isinstance(node, ast.FunctionDef) and node.name == "select_records"
)
WORKFLOW_NAMESPACE = {}
exec(
    compile(
        ast.Module(body=[WORKFLOW_FUNCTION], type_ignores=[]),
        str(WORKFLOW_HELPERS_PATH),
        "exec",
    ),
    WORKFLOW_NAMESPACE,
)


def test_select_records_zero_limit_returns_no_records():
    records = [("first", "ABCDE"), ("second", "FGHIJ")]

    assert (
        NAMESPACE["select_records"](
            records, min_length=1, max_length=10, max_records=0
        )
        == []
    )


def test_workflow_select_records_nonpositive_limit_returns_no_records():
    records = [("first", "ABCDE"), ("second", "FGHIJ")]
    select_records = WORKFLOW_NAMESPACE["select_records"]

    for max_records in (0, -1):
        assert (
            select_records(
                records, min_length=1, max_length=10, max_records=max_records
            )
            == []
        )
