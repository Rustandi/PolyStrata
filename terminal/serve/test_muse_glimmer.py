"""Unit tests for Meta Muse Glimmer 1.5 serving: ATEM tool parser, recipient channels, and Anthropic Messages."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend, models, server, toolformat  # noqa: E402

SAMPLE_TOOLS = [
    {
        "name": "Read",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "limit": {"type": "integer"},
                "raw": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "Bash",
        "description": "Run a shell command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
]

MINIMAL_ATEM_TEMPLATE = (
    "<atem:function_calls>\n"
    '<atem:invoke name="x"><atem:parameter name="a">1</atem:parameter></atem:invoke>\n'
    "</atem:function_calls>"
)


class MuseGlimmerServeTests(unittest.TestCase):
    def tearDown(self) -> None:
        frontend.use_family(None)

    def test_toolformat_and_registry(self) -> None:
        self.assertEqual(toolformat.tool_format(MINIMAL_ATEM_TEMPLATE), "atem")
        self.assertIs(frontend.parser_for_template(MINIMAL_ATEM_TEMPLATE), frontend.MuseGlimmerOutputParser)
        self.assertEqual(models.BACKENDS.get("muse-glimmer"), "muse-glimmer")

    def test_thinking_and_user_reply_streaming_char_by_char(self) -> None:
        reply = (
            " to=self<|message|>Let me compute 7*9=63.<|eom|>"
            "<|start|>assistant to=user<|message|>63<|eot|>"
        )
        p = frontend.MuseGlimmerOutputParser(thinking=True, tools=SAMPLE_TOOLS, stream_tools=True)
        events = []
        for ch in reply:
            events.extend(p.feed(ch))
        events.extend(p.finish("stop"))
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(reasoning, "Let me compute 7*9=63.")
        self.assertEqual(content, "63")

    def test_opened_skips_thinking(self) -> None:
        p = frontend.MuseGlimmerOutputParser(thinking=False, tools=SAMPLE_TOOLS, opened=True)
        events = p.feed("Direct answer.<|eot|>") + p.finish("stop")
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Direct answer.")

    def test_commentary_and_parallel_atem_tool_calls(self) -> None:
        reply = (
            " to=self<|message|>Need to inspect two files.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking files now.<|eom|>"
            '<|start|>assistant to=Read<|message|><atem:function_calls>\n'
            '<atem:invoke name="Read">\n'
            '<atem:parameter name="file_path">  src/a&amp;b.py  </atem:parameter>\n'
            '<atem:parameter name="limit">42</atem:parameter>\n'
            '<atem:parameter name="raw">true</atem:parameter>\n'
            '<atem:parameter name="tags">["alpha", "beta"]</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            '<|start|>assistant to=Bash<|message|><atem:function_calls>\n'
            '<atem:invoke name="Bash">\n'
            '<atem:parameter name="command">echo "hi &lt;world&gt;"</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        )
        p = frontend.MuseGlimmerOutputParser(thinking=True, tools=SAMPLE_TOOLS, stream_tools=True, declared_only=True)
        events = []
        for i in range(0, len(reply), 3):
            events.extend(p.feed(reply[i:i + 3]))
        events.extend(p.finish("stop"))

        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "Need to inspect two files.")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Checking files now.")
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "Read")
        # String whitespace must not be stripped (per Muse Glimmer template spec); entities inside parameter body stay raw.
        self.assertEqual(calls[0].arguments["file_path"], "  src/a&amp;b.py  ")
        self.assertEqual(calls[0].arguments["limit"], 42)
        self.assertIs(calls[0].arguments["raw"], True)
        self.assertEqual(calls[0].arguments["tags"], ["alpha", "beta"])
        self.assertEqual(calls[1].name, "Bash")
        self.assertEqual(calls[1].arguments["command"], 'echo "hi &lt;world&gt;"')
        # Streamed events emitted tool_start + tool_args for each call
        self.assertEqual(sum(1 for e in events if e.kind == "tool_start"), 2)
        self.assertEqual(sum(1 for e in events if e.kind == "tool_args"), 2)

    def test_glimmer_effort_and_forced_call(self) -> None:
        frontend.use_family("glimmer")
        self.assertEqual(frontend.effort_kwargs("low"), {"reasoning_effort": "low"})
        self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "medium"})
        self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
        self.assertEqual(frontend.effort_kwargs("off"), {"enable_thinking": False})
        self.assertEqual(server.glimmer_template_kwargs({"enable_thinking": False}), {"reasoning_effort": "low"})
        self.assertEqual(server.glimmer_template_kwargs({}), {"reasoning_effort": "high"})
        fc = frontend.glimmer_forced_call("<tool_call>\n<function=Read>\n")
        self.assertIn(" to=Read<|message|><atem:function_calls>", fc)
        self.assertIn('<atem:invoke name="Read">', fc)

    def test_anthropic_roundtrip_with_real_gguf_if_present(self) -> None:
        gguf = ROOT.parents[1] / "models/meta-models-Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        if not gguf.is_file():
            self.skipTest("Muse Glimmer GGUF not present locally")
        tpl = server.load_chat_template(gguf)
        self.assertEqual(toolformat.tool_format(tpl.source), "atem")
        self.assertTrue(tpl.caps["supports_tools"])
        self.assertTrue(tpl.caps["supports_tool_calls"])
        self.assertTrue(tpl.caps["supports_parallel_tool_calls"])
        self.assertTrue(tpl.caps["supports_system_role"])
        self.assertTrue(tpl.caps["supports_preserve_reasoning"])

        frontend.use_family("glimmer")
        req = {
            "system": "You are a helpful coding assistant.",
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "Read foo.py"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Let me read foo.py."},
                        {"type": "tool_use", "id": "toolu_01", "name": "Read", "input": {"file_path": "foo.py"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "print(42)"},
                    ],
                },
            ],
            "thinking": {"type": "enabled", "budget_tokens": 4096},
        }
        msgs, tools, kw = frontend.anthropic_to_messages(req)
        tok = server.load_tokenizer(gguf)
        bos = tok.decode([tok.special_ids["tokenizer.ggml.bos_token_id"]])
        rendered = tpl.render(msgs, tools=tools, bos_token=bos, **server.glimmer_template_kwargs(kw))
        self.assertIn("<|start|>assistant to=self<|message|>Let me read foo.py.<|eom|>", rendered)
        self.assertIn('<atem:invoke name="Read">', rendered)
        self.assertIn('<atem:parameter name="file_path">foo.py</atem:parameter>', rendered)
        self.assertIn('<|start|>tool Read<|message|><tool_output name="Read">\nprint(42)\n</tool_output><|eot|>', rendered)
        self.assertTrue(rendered.endswith("<|start|>assistant"))

    def test_vision_image_marks_and_prompt_expansion(self) -> None:
        gguf = ROOT.parents[1] / "models/meta-models-Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        if not gguf.is_file():
            self.skipTest("Muse Glimmer GGUF not present locally")
        import struct
        import tempfile

        tpl = server.load_chat_template(gguf)
        tok = server.load_tokenizer(gguf)

        class _FakeEngine:
            max_context = 65536
            known_ctx = 65536
            starting = False
            info = {"vision_shm": 0}
            split_engine = False
            hy4_engine = False

        with tempfile.TemporaryDirectory() as td:
            sve = Path(td) / "a1b2c3d4e5f60708.sve"
            n_img = 6
            sve.write_bytes(struct.pack("<5i", 0x31455653, n_img, n_img, 1, 6656) + b"\x00" * (n_img * 6656 * 4))

            class _FakeVision:
                dir = Path(td)
                cpu_only = True
                elastic = False

                def all_cached(self, imgs):
                    return True

                def encode_all(self, imgs, cancel=None):
                    return [(sve, n_img) for _ in imgs]

            svc = server.Service(
                _FakeEngine(),
                tok,
                tpl,
                model_name="muse-glimmer-1.5-30b-int4",
                vision=_FakeVision(),
            )
            self.assertEqual(svc.call_format, "atem")
            self.assertEqual(svc.image_marks, ("<|patch|>", None, ("<|image_start|>", "<|image_end|>")))

            pad_id = tok.encode("<|patch|>", parse_special=True)[0]
            img_start_id = tok.encode("<|image_start|>", parse_special=True)[0]
            img_end_id = tok.encode("<|image_end|>", parse_special=True)[0]

            # User text quoting literal <|patch|> alongside a real image must NOT steal the image's slot.
            req = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "The literal tag <|patch|> appears before the photo:"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                        ],
                    }
                ]
            }
            msgs, tools, kw = frontend.anthropic_to_messages(req)
            ids, _, _ = svc.prepare(msgs, tools, kw, max_new=64)
            self.assertEqual(svc.embeddings.pad, pad_id)
            self.assertEqual(ids.count(pad_id), n_img)
            self.assertEqual(ids.count(img_start_id), 1)
            self.assertEqual(ids.count(img_end_id), 1)
            s_idx = ids.index(img_start_id)
            self.assertEqual(ids[s_idx:s_idx + n_img + 2], [img_start_id] + [pad_id] * n_img + [img_end_id])
            svc.drop_embeddings()

            # Tool result carrying an image block (e.g., Claude Code Read on an image file).
            req_tool = {
                "messages": [
                    {"role": "user", "content": "Inspect screen.png"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "screen.png"}}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": [
                                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "BBBB"}},
                                ],
                            }
                        ],
                    },
                ]
            }
            msgs2, tools2, kw2 = frontend.anthropic_to_messages(req_tool)
            ids2, _, _ = svc.prepare(msgs2, tools2, kw2, max_new=64)
            self.assertEqual(ids2.count(pad_id), n_img)
            self.assertEqual(ids2.count(img_start_id), 1)
            self.assertEqual(ids2.count(img_end_id), 1)
            svc.drop_embeddings()


if __name__ == "__main__":
    unittest.main()
