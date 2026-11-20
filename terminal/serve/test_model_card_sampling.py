"""serve/test_model_card_sampling.py - a request that sends no sampling gets the model card's, not greedy (mock engine).

Qwen's "Best Practices": thinking mode temperature 1.0 / top_p 0.95 / top_k 20, non-thinking 0.7 / 0.8 / 20 with
presence_penalty 1.5.  The request's own fields win, then the Chat settings shared with apps, then the config's
`sampling` block, then the card; temperature 0 asked for is still greedy.

    python -m unittest serve.test_model_card_sampling -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    asks_greedy,
    effective_phase_sets,
    model_card_sampling,
    phase_sampling_from_cfg,
    request_asks_sampling,
    serve,
)

ROOT = Path(__file__).resolve().parents[1]


class Recording(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ModelCardSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = Recording(cls.tok, "<think>\nhm\n</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.model_arch = "qwen4exp"
        self.svc.sampling_defaults = {}
        self.svc.shared = {}
        self.svc.config_effort = None

    def tearDown(self):
        self.svc.model_arch = None
        self.svc.has_mtp = False

    def keys(self, **body):
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **body}
        self.engine.sampling = {}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        return StrataEngine.sampling_keys(self.engine.sampling)

    def test_tables(self):
        self.assertEqual(model_card_sampling("qwen4exp", True), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(model_card_sampling("qwen4exp", False),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        self.assertEqual(model_card_sampling("qwen35moe", True)["presence_penalty"], 1.5)
        self.assertEqual(model_card_sampling("hy4flash", True), {"temperature": 0.9, "top_p": 1.0})
        self.assertEqual(model_card_sampling("hy4flash", False), {"temperature": 0.9, "top_p": 1.0})
        self.assertEqual(model_card_sampling(None, True), {})
        self.assertEqual(model_card_sampling("unknown", False), {})

    def test_thinking_default(self):
        k = self.keys()
        self.assertIn("temperature=1.0", k)
        self.assertIn("top_p=0.95", k)
        self.assertIn("top_k=20", k)
        self.assertNotIn("penalty_present", k)

    def test_non_thinking_default(self):
        k = self.keys(reasoning_effort="none")
        self.assertIn("temperature=0.7", k)
        self.assertIn("top_p=0.8", k)
        self.assertIn("penalty_present=1.5", k)

    def test_request_wins_and_zero_is_greedy(self):
        k = self.keys(temperature=0)
        self.assertNotIn("temperature", k)
        self.assertIn("top_k=20", k)
        k = self.keys(temperature=0.3, top_p=0.5)
        self.assertIn("temperature=0.3", k)
        self.assertIn("top_p=0.5", k)

    def test_config_block_and_shared_settings_win_over_the_card(self):
        self.svc.sampling_defaults = {"temperature": 0.6, "top_k": 40}
        k = self.keys()
        self.assertIn("temperature=0.6", k)
        self.assertIn("top_k=40", k)
        self.assertIn("top_p=0.95", k)
        self.svc.shared = {"temperature": 0.2}
        self.assertIn("temperature=0.2", self.keys())
        self.svc.sampling_defaults = {"temperature": 0}
        self.svc.shared = {}
        self.assertNotIn("temperature", self.keys())     # a config that asks for greedy gets it

    def test_greedy_gets_no_card_penalty(self):
        # temperature 0 asked for stays greedy: no card presence_penalty (it made the engine sample and kept Qwen3.6's
        # MTP drafts off on every temperature-0 request); a penalty the request or config asks for still applies
        k = self.keys(temperature=0, reasoning_effort="none")            # Flash-Next, not thinking: the card has 1.5
        self.assertNotIn("temperature", k)
        self.assertNotIn("penalty_present", k)
        self.svc.model_arch = "qwen35moe"                                # Qwen3.6: 1.5 in both thinking states
        self.assertNotIn("penalty_present", self.keys(temperature=0))
        self.assertNotIn("penalty_present", self.keys(temperature=0, reasoning_effort="none"))
        self.assertIn("penalty_present=1.2", self.keys(temperature=0, presence_penalty=1.2))
        self.assertIn("penalty_present=1.5", self.keys(temperature=0.3))   # not greedy: the card as before
        self.svc.sampling_defaults = {"temperature": 0}                 # a config that asks for greedy
        self.assertNotIn("penalty_present", self.keys())
        self.assertIn("penalty_present=1.5", self.keys(temperature=0.7))  # ... unless the request asks for more
        self.svc.sampling_defaults = {}
        self.svc.shared = {"temperature": 0}                             # the shared Chat settings
        self.assertNotIn("penalty_present", self.keys())

    def test_asks_greedy(self):
        self.assertTrue(asks_greedy({"temperature": 0}))
        self.assertTrue(asks_greedy({}, {"temperature": 0.0}))
        self.assertFalse(asks_greedy({"temperature": 0.5}, {"temperature": 0}))   # the first that says one wins
        self.assertFalse(asks_greedy({"temperature": None}, {}))
        self.assertFalse(asks_greedy())
        self.assertEqual(model_card_sampling("qwen35moe", True, greedy=True), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

    def test_no_family_no_defaults(self):
        self.svc.model_arch = None
        self.assertEqual(self.keys(), "")

    def test_mtp_defaults_to_greedy_when_no_sampling_specified(self):
        # Issue #3354: when MTP drafting is enabled and the request specifies no sampling parameters,
        # the request stays greedy so MTP drafts are not silently blocked by model-card defaults.
        self.svc.model_arch = "qwen35moe"
        self.svc.has_mtp = True
        k = self.keys()
        self.assertNotIn("temperature", k)
        self.assertNotIn("penalty_present", k)
        self.assertEqual(k, "")

    def test_mtp_explicit_sampling_respected(self):
        self.svc.model_arch = "qwen35moe"
        self.svc.has_mtp = True
        k = self.keys(temperature=0.8, top_p=0.9)
        self.assertIn("temperature=0.8", k)
        self.assertIn("top_p=0.9", k)

    def test_mtp_explicit_zero_stays_greedy(self):
        self.svc.model_arch = "qwen35moe"
        self.svc.has_mtp = True
        k = self.keys(temperature=0)
        self.assertNotIn("temperature", k)
        self.assertNotIn("penalty_present", k)

    def test_flash_next_keeps_the_card_with_mtp(self):
        # #7070: Flash-Next (Qwen3.8, Gyro) verifies the drafts of sampled requests, so a request that names no sampling keeps the card's
        # thinking sampling on an MTP / DFlash2 setup (0.2.20 and 0.2.21 sent it greedy).  Only Qwen3.6 (the #3354 case) stays greedy.
        self.svc.model_arch = "qwen4exp"
        self.svc.has_mtp = True
        k = self.keys(reasoning_effort="medium")
        for want in ("temperature=1.0", "top_p=0.95", "top_k=20"):
            self.assertIn(want, k)
        self.assertNotIn("penalty_present", k)
        self.assertIn("penalty_present=1.5", self.keys(reasoning_effort="none"))     # the instruct card, as before
        self.svc.has_mtp = False
        self.assertIn("temperature=1.0", self.keys(reasoning_effort="medium"))

    def test_mtp_greedy_default_table(self):
        from serve.server_parts.http_api import GREEDY_FOR_DRAFTS, mtp_greedy_default
        self.assertEqual(GREEDY_FOR_DRAFTS, frozenset({"qwen35moe"}))
        self.assertTrue(mtp_greedy_default("qwen35moe", True, {}, {}, {}))
        self.assertFalse(mtp_greedy_default("qwen35moe", False, {}, {}, {}))
        self.assertFalse(mtp_greedy_default("qwen35moe", True, {"temperature": 0.6}, {}, {}))
        self.assertFalse(mtp_greedy_default("qwen35moe", True, {}, {}, {"top_k": 20}))
        for arch in ("qwen4exp", "hy4flash", "deepseek41", None):
            self.assertFalse(mtp_greedy_default(arch, True, {}, {}, {}), arch)

    def test_request_asks_sampling(self):
        self.assertFalse(request_asks_sampling())
        self.assertFalse(request_asks_sampling({}))
        self.assertFalse(request_asks_sampling({"max_tokens": 100}))
        self.assertTrue(request_asks_sampling({"temperature": 0}))
        self.assertTrue(request_asks_sampling({"temperature": 0.7}))
        self.assertTrue(request_asks_sampling({"presence_penalty": 1.5}))
        self.assertTrue(request_asks_sampling({}, {"top_k": 20}))

    def test_props_publish_the_raw_card_sets(self):
        # the manager gateway reads these (manager/server.js cardSetsOf) so a gateway default never lands on a
        # field the card owns: /props must carry the raw two sets beside the merged params above them
        url = self.base + "/props?model=" + urllib.parse.quote(self.svc.model)   # _props answers for the served name (test_server.py:3875)
        with urllib.request.urlopen(url, timeout=10) as r:
            props = json.loads(r.read().decode())
        self.assertEqual(props["model_card_sampling"]["thinking"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(props["model_card_sampling"]["instruct"],
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        self.svc.model_arch = "unknown-family"                    # no card: both sets empty, the shape kept for the gateway
        with urllib.request.urlopen(url, timeout=10) as r:
            props = json.loads(r.read().decode())
        self.assertEqual(props["model_card_sampling"], {"thinking": {}, "instruct": {}})

    def test_props_reflect_the_phase_overrides(self):
        # the gateway guard must see the user's own per-phase fields too (a gateway default must not flatten them either)
        self.svc.phase_over = {"answer": {"min_p": 0.05}}
        try:
            with urllib.request.urlopen(self.base + "/props?model=" + urllib.parse.quote(self.svc.model), timeout=10) as r:
                props = json.loads(r.read().decode())
            self.assertEqual(props["model_card_sampling"]["instruct"]["min_p"], 0.05)
            self.assertEqual(props["model_card_sampling"]["thinking"]["temperature"], 1.0)   # untouched fields stay the card's
        finally:
            self.svc.phase_over = {}


class TwoPhaseEngine(MockEngine):
    """Thinks, closes the thinking, then answers; a prompt that ends the thinking answers at once.
    Records every pass's prompt and sampling."""
    THOUGHT = "Let me think. "
    ANSWER = "The answer is 4."

    def __init__(self, tok):
        super().__init__(tok, "", max_context=8192)
        self.passes = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.passes.append((list(ids), dict(sampling or {})))
        done = self.tok.decode(ids).endswith("</think>\n\n")
        text = self.ANSWER if done else self.THOUGHT + "</think>\n\n" + self.ANSWER
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class PhaseSampling(unittest.TestCase):
    """Opt-in: a thinking request uses the card's thinking set, then its answer set after </think>."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = TwoPhaseEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.svc.model_arch = "qwen4exp"
        self.svc.sampling_defaults = {}
        self.svc.shared = {}
        self.svc.config_effort = None

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, **body):
        body = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 200, **body}
        self.engine.passes.clear()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            self.last_response = json.loads(r.read().decode())
        reply = self.last_response["choices"][0]
        keys = [StrataEngine.sampling_keys(s) for _, s in self.engine.passes]
        prompts = [self.tok.decode(p) for p, _ in self.engine.passes]
        return reply, keys, prompts

    def test_off_by_default_one_pass(self):
        reply, keys, _ = self.request()
        self.assertEqual(len(keys), 1)
        self.assertIn("temperature=1.0", keys[0])
        self.assertNotIn("penalty_present", keys[0])
        self.assertEqual(reply["message"]["content"], TwoPhaseEngine.ANSWER)

    def test_on_two_passes_with_the_two_card_sets(self):
        self.svc.phase_sampling = True
        reply, keys, prompts = self.request()
        self.assertEqual(len(keys), 2)
        self.assertIn("temperature=1.0", keys[0])
        self.assertIn("top_p=0.95", keys[0])
        self.assertIn("temperature=0.7", keys[1])
        self.assertIn("top_p=0.8", keys[1])
        self.assertIn("penalty_present=1.5", keys[1])
        self.assertTrue(prompts[1].endswith("</think>\n\n"), prompts[1][-40:])
        self.assertEqual(reply["message"]["content"], TwoPhaseEngine.ANSWER)
        self.assertIn("Let me think", reply["message"]["reasoning_content"])

    def test_non_thinking_request_is_unchanged(self):
        self.svc.phase_sampling = True
        _, keys, _ = self.request(reasoning_effort="none")
        self.assertEqual(len(keys), 1)
        self.assertIn("temperature=0.7", keys[0])
        self.assertIn("penalty_present=1.5", keys[0])

    def test_request_fields_win_in_both_phases(self):
        self.svc.phase_sampling = True
        _, keys, _ = self.request(temperature=0.3, top_p=0.5)
        self.assertEqual(len(keys), 2)   # top_p and the answer's penalty still differ between the card's sets
        for k in keys:
            self.assertIn("temperature=0.3", k)
            self.assertIn("top_p=0.5", k)

    def test_shared_settings_that_fix_both_phases_skip_the_split(self):
        self.svc.phase_sampling = True
        self.svc.shared = {"temperature": 0.2, "top_p": 0.5, "presence_penalty": 1.5}
        _, keys, _ = self.request()
        self.assertEqual(len(keys), 1)
        self.assertIn("temperature=0.2", keys[0])

    def test_greedy_request_is_not_split(self):
        self.svc.phase_sampling = True
        _, keys, _ = self.request(temperature=0)
        self.assertEqual(len(keys), 1)
        self.assertNotIn("temperature", keys[0])

    def test_budget_continuation_uses_the_answer_set(self):
        self.svc.phase_sampling = True
        _, keys, _ = self.request(reasoning_budget_tokens=5)
        self.assertEqual(len(keys), 2)
        self.assertIn("temperature=1.0", keys[0])
        self.assertIn("temperature=0.7", keys[1])
        self.assertIn("penalty_present=1.5", keys[1])

    def test_unknown_family_keeps_the_request_sampling(self):
        self.svc.phase_sampling = True
        self.svc.model_arch = "unknown"
        _, keys, _ = self.request(temperature=0.3)
        self.assertEqual(len(keys), 1)
        self.assertIn("temperature=0.3", keys[0])

    def test_no_room_for_the_blank_line_does_not_exceed_max_tokens(self):
        self.svc.phase_sampling = True
        _, keys, _ = self.request(max_tokens=22)
        self.assertLessEqual(self.last_response["usage"]["completion_tokens"], 22)

    def test_a_token_carrying_the_close_tag_and_the_answer_is_not_replayed(self):
        tok = WholeTokenizer()
        engine = OneTokenEngine(tok)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.phase_sampling = True
        svc.model_arch = "qwen4exp"
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            body = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 200}
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                reply = json.loads(r.read().decode())["choices"][0]
            self.assertEqual(len(engine.passes), 1)
            self.assertEqual(reply["message"]["content"].count(TwoPhaseEngine.ANSWER), 1)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_object_form_overrides_both_phases(self):
        # the dict form: user fields replace the card's per phase; untouched fields stay the card's
        self.svc.phase_sampling = True
        self.svc.phase_over = {"thinking": {"temperature": 0.9}, "answer": {"temperature": 0.5, "presence_penalty": 0.3}}
        _, keys, _ = self.request()
        self.assertEqual(len(keys), 2)
        self.assertIn("temperature=0.9", keys[0])         # the reasoning uses the user's thinking temperature
        self.assertNotIn("penalty_present", keys[0])      # the card's thinking set has none and no override adds one
        self.assertIn("top_p=0.95", keys[0])              # untouched fields stay the card's
        self.assertIn("temperature=0.5", keys[1])         # the answer uses the user's answer set
        self.assertIn("penalty_present=0.3", keys[1])     # (sampling_keys' name for presence_penalty)
        self.assertIn("top_p=0.8", keys[1])

    def test_object_form_one_phase_only(self):
        self.svc.phase_sampling = True
        self.svc.phase_over = {"answer": {"temperature": 0.4}}
        _, keys, _ = self.request()
        self.assertEqual(len(keys), 2)
        self.assertIn("temperature=1.0", keys[0])         # thinking untouched: the card's set
        self.assertIn("temperature=0.4", keys[1])

    def test_object_form_without_a_card(self):
        # an unknown family has no card sets: the user's own fields make the split (both phases would be identical)
        self.svc.model_arch = None
        self.svc.phase_sampling = True
        self.svc.phase_over = {"answer": {"temperature": 0.4}}
        _, keys, _ = self.request()
        self.assertEqual(len(keys), 2)
        self.assertNotIn("temperature=0.4", keys[0])
        self.assertIn("temperature=0.4", keys[1])

    def test_object_form_request_still_wins(self):
        # the request's own field beats a per-phase override for that field (both phases); fields it does not fix
        # still split as usual
        self.svc.phase_sampling = True
        self.svc.phase_over = {"answer": {"temperature": 0.4}}
        _, keys, _ = self.request(temperature=0.3)
        self.assertEqual(len(keys), 2)
        self.assertIn("temperature=0.3", keys[0])
        self.assertIn("temperature=0.3", keys[1])         # not the override's 0.4: the request wins
        self.assertIn("penalty_present=1.5", keys[1])     # presence stays the card's answer value (the split lives)

    def test_object_form_inert_when_feature_off(self):
        # the overrides ride the feature: with phase_sampling off (the default) they must not touch the single pass
        self.svc.phase_over = {"thinking": {"presence_penalty": 1.5}, "answer": {"temperature": 0.4}}
        _, keys, _ = self.request()
        self.assertEqual(len(keys), 1)
        self.assertNotIn("penalty_present", keys[0])      # the card's thinking set has no penalty and no override adds one
        self.assertIn("temperature=1.0", keys[0])

    def test_object_form_inert_on_greedy(self):
        # a greedy request is left alone - the card strips its penalties there, an override must not add one back
        self.svc.phase_sampling = True
        self.svc.phase_over = {"thinking": {"presence_penalty": 1.5}}
        _, keys, _ = self.request(temperature=0)
        self.assertEqual(len(keys), 1)
        self.assertNotIn("penalty_present", keys[0])


class WholeTokenizer(ByteTokenizer):
    """One id per whole string: </think> and the answer arrive in a single token."""

    def __init__(self):
        super().__init__()
        self.strings, self.ids = [], {}

    def encode(self, text, parse_special=False, plain=()):
        if not text:
            return []
        if text not in self.ids:
            self.ids[text] = 512 + len(self.strings)
            self.strings.append(text)
        return [self.ids[text]]

    def decode(self, ids, errors="replace"):
        base = super().decode
        return "".join(self.strings[t - 512] if t >= 512 else base([t], errors=errors) for t in ids)


class OneTokenEngine(MockEngine):
    def __init__(self, tok):
        super().__init__(tok, "", max_context=8192)
        self.passes = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.passes.append(dict(sampling or {}))
        done = self.tok.decode(ids).endswith("</think>\n\n")
        text = TwoPhaseEngine.ANSWER if done else TwoPhaseEngine.THOUGHT + "</think>\n\n" + TwoPhaseEngine.ANSWER
        for t in self.tok.encode(text)[:max_new]:
            if cancel.is_set():
                return
            yield t

class PhaseSamplingCfg(unittest.TestCase):
    """The config reader for the dict form: enable, merge, and a typo'd value refuses to start (like the sampling block)."""

    def test_bool_forms(self):
        self.assertEqual(phase_sampling_from_cfg(True), (True, {}))
        self.assertEqual(phase_sampling_from_cfg(False), (False, {}))

    def test_object_form(self):
        on, over = phase_sampling_from_cfg({"thinking": {"temperature": 0.9}, "answer": {"temperature": 0.5}})
        self.assertTrue(on)
        self.assertEqual(over["thinking"], {"temperature": 0.9})
        self.assertEqual(over["answer"], {"temperature": 0.5})

    def test_object_form_aliases_and_ranges(self):
        # the phase fields validate through the sampling block's own reader: aliases fold, ranges refuse to start
        on, over = phase_sampling_from_cfg({"answer": {"repeat_penalty": 1.2, "penalty_last_n": 32}})
        self.assertTrue(on)
        self.assertEqual(over["answer"], {"repetition_penalty": 1.2, "penalty_last_n": 32})

    def test_unknown_key_ignored_bad_value_refused(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            on, over = phase_sampling_from_cfg({"thinking": {"nonsense": 1}})
        self.assertTrue(on)
        self.assertEqual(over["thinking"], {})
        self.assertIn("unknown key", buf.getvalue())
        for bad in ("yes", 1, "true", {}, [], {"answer": [1]},
                    {"thinking": {"temperature": "hot"}},      # type: the shared reader refuses
                    {"thinking": {"temperature": 0}},           # per-phase greedy is not a thing
                    {"thinking": {"temperature": -1}},
                    {"answer": {"top_k": 2.7}},                 # range/int-ness, like the sampling block
                    {"answer": {"seed": 0}}, {"answer": {"min_p": 5}}):
            with self.assertRaises(SystemExit, msg=repr(bad)):
                phase_sampling_from_cfg(bad)

    def test_effective_sets(self):
        sets = effective_phase_sets("qwen4exp")
        self.assertEqual(sets["thinking"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(sets["instruct"], {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        sets = effective_phase_sets("qwen4exp", {"answer": {"min_p": 0.05}})
        self.assertEqual(sets["instruct"]["min_p"], 0.05)                      # a user field the card lacks joins the set
        self.assertEqual(effective_phase_sets("nope", {"thinking": {"top_k": 5}}),
                         {"thinking": {"top_k": 5}, "instruct": {}})           # no card: the user's fields alone


if __name__ == "__main__":
    unittest.main()
