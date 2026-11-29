"""Loaded only by vLLM processes started from scripts/serve_vllm.sh (via PYTHONPATH).

Caps consecutive whitespace in xgrammar JSON-schema grammars. With unlimited whitespace,
Qwen2.5-14B under greedy decoding sometimes emits thousands of whitespace tokens inside a
JSON object until Graphiti's max_tokens (16K for edge extraction) is exhausted, producing
truncated JSON. vLLM 0.33 does not expose xgrammar's `max_whitespace_cnt`, and its
`disable_any_whitespace` (fully compact JSON) measurably degraded extraction quality.
32 still allows normal pretty-printed indentation (newline + nested indent).
"""

import xgrammar

MAX_WHITESPACE_CNT = 32

_compile_json_schema = xgrammar.GrammarCompiler.compile_json_schema


def _compile_json_schema_capped(self, schema, **kwargs):
    kwargs.setdefault('max_whitespace_cnt', MAX_WHITESPACE_CNT)
    return _compile_json_schema(self, schema, **kwargs)


xgrammar.GrammarCompiler.compile_json_schema = _compile_json_schema_capped
