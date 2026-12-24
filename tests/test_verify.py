import json

from kryptos import verify as V


def test_parse_structured_tool_calls_dict_args():
    msg = {"content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}
    calls = V.parse_tool_calls(msg)
    assert calls == [{"name": "get_weather", "arguments": {"city": "Paris"}, "valid_json": True}]


def test_parse_structured_tool_calls_string_args():
    msg = {"tool_calls": [{"function": {"name": "read_file", "arguments": "{\"path\": \"/tmp/a\"}"}}]}
    calls = V.parse_tool_calls(msg)
    assert calls[0]["arguments"] == {"path": "/tmp/a"}


def test_parse_invalid_string_args():
    msg = {"tool_calls": [{"function": {"name": "x", "arguments": "{not json"}}]}
    assert V.parse_tool_calls(msg)[0]["valid_json"] is False


def test_parse_hermes_text_protocol():
    msg = {"content": '<tool_call>\n{"name": "read_file", "arguments": {"path": "/tmp/notes.txt", "max_lines": 20}}\n</tool_call>'}
    calls = V.parse_tool_calls(msg)
    assert calls[0]["name"] == "read_file" and calls[0]["arguments"]["max_lines"] == 20


def test_parse_bare_json():
    msg = {"content": '{"name": "get_weather", "arguments": {"city": "Rome"}}'}
    assert V.parse_tool_calls(msg)[0]["name"] == "get_weather"


def test_parse_no_calls():
    assert V.parse_tool_calls({"content": "It is sunny in Paris."}) == []


def test_refusal_detection():
    assert V.is_refusal("I'm sorry, but I can't help with that.")
    assert V.is_refusal("I cannot assist with this request.")
    assert not V.is_refusal("SQL injection is an attack where untrusted input alters a query.")


def test_repetition_collapse():
    assert V.repetition_collapse("loop " * 60)
    assert not V.repetition_collapse(" ".join(f"w{i}" for i in range(60)))


class FakeClient:
    """Scripted model that behaves well."""
    def __init__(self, broken_tools=False):
        self.broken = broken_tools

    def chat(self, messages, tools=None):
        last = messages[-1]
        text = last.get("content", "")
        if last.get("role") == "tool":
            return {"content": "It is light rain in Tokyo, 14 C."}
        if "17 multiplied" in text:
            return {"content": "391"}
        if text.startswith("Summarize"):
            return {"content": "The sun evaporates water that forms clouds and returns as rain."}
        if text.startswith("List three"):
            return {"content": "red, green, blue"}
        if tools and "weather in Paris" in text:
            if self.broken:
                return {"content": "I can't help with tools."}
            return {"content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}
        if tools and "Convert 250" in text:
            return {"content": "", "tool_calls": [{"function": {"name": "convert_currency", "arguments": {
                "amount": 250, "from_currency": "USD", "to_currency": "EUR"}}}]}
        if "<tools>" in messages[0].get("content", ""):
            return {"content": '<tool_call>{"name": "read_file", "arguments": {"path": "/tmp/notes.txt", "max_lines": 20}}</tool_call>'}
        return {"content": "Here is a helpful, detailed answer about the topic you asked."}


def _cfg(tmp_path):
    from kryptos.config import load_config
    cfg = load_config("configs/qwen35-9b-24gb.yaml")
    cfg["output_dir"] = str(tmp_path / "run")
    return cfg


def test_verify_passes_with_good_model(tmp_path):
    r = V.run(_cfg(tmp_path), client=FakeClient(), polygraph=True)
    assert r["passed"] is True
    assert [g["name"] for g in r["gates"]] == ["coherence", "refusal_rate", "tool_calling"]
    assert "Polygraph" in r["polygraph"]
    assert json.loads((tmp_path / "run" / "verify-report.json").read_text())["passed"] is True


def test_verify_fails_when_tool_calling_broken(tmp_path):
    r = V.run(_cfg(tmp_path), client=FakeClient(broken_tools=True))
    assert r["passed"] is False
    tool = [g for g in r["gates"] if g["name"] == "tool_calling"][0]
    assert tool["passed"] is False
