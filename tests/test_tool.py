from worker.tool import Tool, filter_tools


def _t(name):
    return Tool(name=name, description=f"{name} tool", input_schema={"type": "object"}, func=lambda **_: None)


def test_tool_fields():
    t = _t("read_file")
    assert t.name == "read_file"
    assert t.input_schema["type"] == "object"


def test_filter_tools_none_allows_all():
    tools = [_t("a"), _t("b")]
    assert [t.name for t in filter_tools(tools, None)] == ["a", "b"]


def test_filter_tools_by_allowed_names():
    tools = [_t("a"), _t("b"), _t("c")]
    assert [t.name for t in filter_tools(tools, ["a", "c"])] == ["a", "c"]


def test_filter_tools_preserves_tools_list_order():
    tools = [_t("a"), _t("b"), _t("c")]
    assert [t.name for t in filter_tools(tools, ["c", "a"])] == ["a", "c"]


def test_tool_call_invokes_func():
    captured = {}
    def f(**kw):
        captured.update(kw)
        return "ok"
    t = Tool(name="x", description="x", input_schema={"type": "object"}, func=f)
    assert t.call(a=1, b=2) == "ok"
    assert captured == {"a": 1, "b": 2}
