from engine.common.tree import Tree


def main():
    """Print a tree of two sections and check its branches and the alignment of the values.

    Usage: uv run python -m tests.engine.common.tree
    """
    tree = Tree("Title", [("first", [("a", "1"), ("long key", "2")]), ("second", [("b", "3")])])
    text = str(tree)
    print(text)

    expected = "\n".join([
        "Title",
        "",
        "├─ first",
        "│  ├─ a         1",
        "│  └─ long key  2",
        "└─ second",
        "   └─ b         3"
    ])
    assert text == expected

    print("\nok")


if __name__ == "__main__":
    main()
