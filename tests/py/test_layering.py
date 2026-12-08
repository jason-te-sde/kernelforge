"""kernelforge.model is pure: it imports only a short list of modules and does no I/O."""

import ast
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2] / "python" / "kernelforge" / "model"
ALLOWED_TOP_LEVEL = {"__future__", "math", "dataclasses", "typing", "collections", "itertools"}
ALLOWED_KERNELFORGE = {"kernelforge.model", "kernelforge.problems", "kernelforge.schedule"}
ALLOWED_THIRD_PARTY = {"numpy", "scipy"}
FORBIDDEN_CALLS = {"open", "print", "input"}


def imported_modules(tree: ast.AST) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
    return names


def allowed(module: str) -> bool:
    top = module.split(".")[0]
    if top == "kernelforge":
        return any(module == a or module.startswith(a + ".") for a in ALLOWED_KERNELFORGE)
    if top == "collections":
        return module in {"collections", "collections.abc"}
    return top in ALLOWED_TOP_LEVEL | ALLOWED_THIRD_PARTY


def test_model_imports_only_allowed_modules_and_does_no_io():
    files = sorted(MODEL_DIR.glob("*.py"))
    assert files, f"no model sources under {MODEL_DIR}"
    problems: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for module in imported_modules(tree):
            if not allowed(module):
                problems.append(f"{path.name}: imports {module}")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in FORBIDDEN_CALLS
            ):
                problems.append(f"{path.name}:{node.lineno}: calls {node.func.id}()")
    assert not problems, "\n".join(problems)


def test_search_never_imports_codegen():
    search_dir = MODEL_DIR.parent / "search"
    files = sorted(search_dir.glob("*.py"))
    assert files, f"no search sources under {search_dir}"
    problems = [
        f"{path.name}: imports {module}"
        for path in files
        for module in imported_modules(ast.parse(path.read_text(encoding="utf-8")))
        if module == "kernelforge.codegen" or module.startswith("kernelforge.codegen.")
    ]
    assert not problems, "\n".join(problems)
