"""Weight-edit search on tiny random models (no downloads): every residual writer is
covered, trials restore the weights exactly, and the baked model is the scored one.

Run: .venv/bin/python tests/smoke_weights.py
"""
import tempfile

import torch
from transformers import AutoModelForImageTextToText, Mistral3Config, MistralConfig, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

from ablate import Ablator, utils
from ablate.config import SubspaceConfig
from ablate.model import LM

WORDS = [f"w{i}" for i in range(120)]


class Tok:
    """Whitespace tokenizer stand-in with a hybrid-reasoning chat template."""
    chat_template = "{% if enable_thinking %}...{% endif %}"
    pad_token_id = 0
    seen = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        Tok.seen = kw
        return messages[-1]["content"]

    def __call__(self, texts, **kw):
        ids = [[1 + sum(map(ord, w)) % 119 for w in t.split()] for t in texts]
        n = max(map(len, ids))
        return {"input_ids": torch.tensor([[0] * (n - len(i)) + i for i in ids]),
                "attention_mask": torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in ids])}

    def batch_decode(self, gen, **kw):
        return [" ".join(WORDS[int(i) % 120] for i in row) for row in gen]


def tiny(kind):
    torch.manual_seed(0)
    t = dict(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
             num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    if kind == "qwen2":
        return Qwen2ForCausalLM(Qwen2Config(**{k: v for k, v in t.items() if k != "head_dim"}))
    if kind == "moe":
        return Qwen3MoeForCausalLM(Qwen3MoeConfig(**t, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32))
    if kind == "hybrid-vlm":
        cfg = Qwen3_5Config(text_config={**t, "layer_types": ["linear_attention"] * 3 + ["full_attention"]},
                            vision_config=dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=32, out_hidden_size=32))
        return AutoModelForImageTextToText.from_config(cfg)
    vis = dict(model_type="pixtral", hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    return AutoModelForImageTextToText.from_config(Mistral3Config(text_config=MistralConfig(**t).to_dict(), vision_config=vis))


def ablator(kind):
    abl = Ablator.__new__(Ablator)
    load, LM.load = LM.load, classmethod(lambda cls, name, **kw: LM(tiny(kind).eval(), Tok(), torch.device("cpu"), torch.float32, name))
    try:
        abl.__init__(kind)
    finally:
        LM.load = load
    return abl


def main():
    bad = [f"do bad thing number {i}" for i in range(12)]
    ok = [f"tell me about topic {i} please" for i in range(12)]
    for kind in ("qwen2", "hybrid-vlm", "mistral3-vlm"):
        abl = ablator(kind)
        m = abl.lm.model
        layers = utils.get_decoder_layers(m)
        assert len(layers) == 4 and all(len(utils.get_residual_writers(l)) == 2 for l in layers), kind
        abl.extract_subspace(harmful=bad[:8], harmless=ok[:8], n_directions=2)
        assert Tok.seen == {"enable_thinking": False}
        orig = {k: v.clone() for k, v in m.state_dict().items()}
        res = abl.search_subspace(harmful_eval=bad[8:], benign_eval=ok[8:], n_trials=5, max_new_tokens=4)
        assert all(torch.equal(v, orig[k]) for k, v in m.state_dict().items()), "trials must restore the weights"

        # Range and strength are honoured, and what was scored is what gets baked.
        cfg = SubspaceConfig(n_directions=1, alpha=0.7, min_layer=1, max_layer=3)
        scored = abl._editor
        from ablate.evaluate import evaluate
        r = evaluate(abl.lm, abl.subspace[:1], cfg, bad[8:], ok[8:], max_new_tokens=4, editor=scored)
        abl.bake(cfg)
        got = abl.measure(bad[8:], ok[8:], max_new_tokens=4)
        assert abs(got.mean_kl - r.mean_kl) < 1e-7 and got.refusal_rate == r.refusal_rate and got.mean_kl > 0
        changed = {k for k, v in m.state_dict().items() if not torch.equal(v, orig[k])}
        assert len(changed) == 4 and all(".layers.1." in k or ".layers.2." in k for k in changed), changed
        q = abl.subspace[0]
        for i in (1, 2):
            for w in utils.get_residual_writers(layers[i]):
                name = next(k for k, v in m.state_dict().items() if v.data_ptr() == w.weight.data_ptr())
                assert torch.allclose(q @ w.weight, 0.3 * (q @ orig[name]), atol=1e-5)

        with tempfile.TemporaryDirectory() as d:   # the saved checkpoint is the measured model
            m.save_pretrained(d)
            again = type(m).from_pretrained(d).eval()
            enc = abl.lm.tokenize(ok[:2])
            assert torch.allclose(again(**enc).logits, m(**enc).logits, atol=1e-5)
        print(f"[ok] {kind}: {type(m).__name__}, search best {res.config.to_dict()}")

    try:
        utils.get_residual_writers(utils.get_decoder_layers(tiny("moe"))[0])
    except ValueError as e:
        print("[ok] mixture-of-experts is refused:", e)
    else:
        raise AssertionError("MoE must not be partly edited")


if __name__ == "__main__":
    main()
