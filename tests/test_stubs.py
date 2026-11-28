from pathlib import Path
import ast
import re
import tempfile

CONFIG = {
    "packages": ["common", "train", "infer", "export", "tasks"]
}


def collect(path: Path) -> dict[str, ast.FunctionDef]:
    """Collect the functions and the methods of the top-level classes of a file.

    Args:
        path: python or stub file.

    Returns:
        Function nodes keyed by name, or by Class.name for methods.
    """
    found = {}

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node

        if isinstance(node, ast.ClassDef):
            found.update({f"{node.name}.{item.name}": item for item in node.body if isinstance(item, ast.FunctionDef)})

    return found


def parameters(node: ast.FunctionDef) -> tuple[list[tuple[str, str, bool]], list[ast.expr]]:
    """Describe the parameters of a function.

    Args:
        node: function to describe.

    Returns:
        (name, type, has a default) of each parameter followed by the return type, and the default values.
    """
    a = node.args
    positional = a.posonlyargs + a.args
    has_default = [False] * (len(positional) - len(a.defaults)) + [True] * len(a.defaults)
    params = [(p.arg, ast.unparse(p.annotation) if p.annotation else "", d) for p, d in zip(positional, has_default)]
    params += [(p.arg, ast.unparse(p.annotation) if p.annotation else "", d is not None) for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    params += [(f"{'*' if p is a.vararg else '**'}{p.arg}", "", False) for p in (a.vararg, a.kwarg) if p]
    params.append(("->", ast.unparse(node.returns) if node.returns else "", False))
    return params, a.defaults + [d for d in a.kw_defaults if d is not None]


def compare(stub_path: Path, source_path: Path) -> list[str]:
    """Check that a stub declares only what its source has, with the same signatures and docstrings.

    Args:
        stub_path: .pyi file.
        source_path: .py file of the stub.

    Returns:
        Problems found, empty when they match.
    """
    stub, source = collect(stub_path), collect(source_path)
    problems = []

    for name, node in stub.items():
        if name not in source:
            problems.append(f"{name}: not in {source_path.name}")
            continue

        stub_params, stub_defaults = parameters(node)

        if stub_params != parameters(source[name])[0]:
            problems.append(f"{name}: signature differs, stub {stub_params} / source {parameters(source[name])[0]}")

        if any(not (isinstance(d, ast.Constant) and d.value is Ellipsis) for d in stub_defaults):
            problems.append(f"{name}: a default in the stub is not ...")

        if (ast.get_docstring(node) or "") != (ast.get_docstring(source[name]) or ""):
            problems.append(f"{name}: docstring differs")

    return problems


def check_defaults(source_path: Path) -> tuple[int, list[str]]:
    """Check that the Args of every function state the defaults of its arguments.

    Args:
        source_path: .py file.

    Returns:
        Number of defaults checked and the problems found.
    """
    count, problems = 0, []

    for name, node in collect(source_path).items():
        # Backbone.train overrides torch's Module.train, whose argument is not ours to document
        if name.endswith(".train"):
            continue

        params, defaults = parameters(node)
        names = [p[0] for p in params if p[2]]
        doc = ast.get_docstring(node) or ""

        for arg, default in zip(names, defaults):
            value = ast.unparse(default).replace("'", '"')
            match = re.search(rf"^\s*{arg}:(.*)$", doc, re.MULTILINE)
            line = match.group(1) if match else ""
            count += 1

            # a None default is explained by what None means
            if f"Defaults to {value}." not in line and not (value == "None" and "None" in line):
                problems.append(f"{name}({arg}={value}): the Args say {line.strip()!r}")

    return count, problems


def main():
    """Check every .pyi against its .py and the defaults stated in the docstrings of every .py.

    Usage: uv run python -m tests.test_stubs
    """
    root = Path(__file__).resolve().parent.parent
    sources = sorted(path for package in CONFIG["packages"] if (root / package).exists() for path in (root / package).rglob("*.py"))
    failed = []

    # every stub against its source
    for source_path in sources:
        stub_path = source_path.with_suffix(".pyi")

        if stub_path.exists():
            problems = compare(stub_path, source_path)
            print(f"{'FAIL' if problems else 'ok  '} {stub_path.relative_to(root).as_posix()}: {len(collect(stub_path))} functions")
            failed += [f"{stub_path.name} {p}" for p in problems]

    # the defaults stated in every source
    total = 0

    for source_path in sources:
        count, problems = check_defaults(source_path)
        total += count
        failed += [f"{source_path.name} {p}" for p in problems]

    print(f"\n{total} defaults in {len(sources)} files")

    for problem in failed:
        print(f"FAIL {problem}")

    assert not failed

    # the checks catch a stub and a source that differ
    with tempfile.TemporaryDirectory() as tmp:
        stub_path, source_path = Path(tmp) / "bad.pyi", Path(tmp) / "bad.py"
        stub_path.write_text('def f(a: int, b: str = 2) -> int:\n    """Add."""\n    ...\n')
        source_path.write_text('def f(a: int, b: int = 1) -> int:\n    """Add two numbers.\n\n    Args:\n        a: first.\n        b: second.\n    """\n    return a + b\n')
        problems = compare(stub_path, source_path) + check_defaults(source_path)[1]

    print("\na stub and a source that differ:")

    for problem in problems:
        print(f"  {problem}")

    assert len(problems) == 4

    print("\nok")


if __name__ == "__main__":
    main()
