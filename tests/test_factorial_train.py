"""CPU smoke test with a randomly initialized miniature Qwen. No pretrained weights."""

import itertools
import math

import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")
from experiments.factorial import design as d  # noqa: E402
from experiments.factorial import grades, train  # noqa: E402


def toy():
    torch.set_num_threads(1)
    torch.manual_seed(94201)
    config = tf.Qwen2Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
        tie_word_embeddings=True,
    )
    return tf.Qwen2ForCausalLM(config).eval().requires_grad_(False)


def test_logp_only_generated_tokens():
    net = toy()
    start = [1, 9, 4]
    outputs = [[3, 2], [4, 8, 2], [15, 9, 7, 2], [2]]
    actual = train.logps(net, start, outputs)
    for seq, observed in zip(outputs, actual, strict=True):
        sent = torch.tensor([start + seq])
        full = net(input_ids=sent, use_cache=False).logits[0].log_softmax(-1)
        target = sum(full[len(start) - 1 + j, word] for j, word in enumerate(seq))
        torch.testing.assert_close(observed, target, rtol=1e-5, atol=1e-6)


def test_objective_formula_and_ties():
    x = torch.tensor([-5.0, -4.0, -3.0], requires_grad=True)
    r = torch.tensor([-6.0, -4.0, -2.0], requires_grad=True)
    loss = train.objective("weighted", x, r, [1, 0.5, 0])
    assert loss.item() == pytest.approx((20 + 8 + 3) / 7)
    loss = train.objective("dpo", x, r, [1, 0, 0])
    assert loss.item() == pytest.approx(
        (math.log1p(math.exp(-d.BETA)) + math.log1p(math.exp(-2 * d.BETA))) / 2
    )
    loss.backward()
    assert x.grad[0] < 0 and x.grad[1] > 0 and x.grad[2] > 0 and r.grad is None
    x.grad = None
    no = train.objective("dpo", x, r, [1, 1, 1])
    no.backward()
    assert no.item() == 0 and torch.all(x.grad == 0)


def test_all_twelve_train_and_reset(tmp_path):
    from safetensors.torch import load_file

    net = toy()
    init = {n: v.clone() for n, v in net.named_parameters()}
    scores = {
        r: [grades.reward(r, i, j) for i, j in itertools.product(range(2), repeat=2)] * 2
        for r in d.RULES
    }
    groups = [([1, 15, b + 2], [[3 + i, 9 + b, 2] for i in range(8)], scores) for b in range(8)]
    refs = train.reference(net, groups)
    outputs = {}
    for s, (p, r) in itertools.product(d.SEEDS, d.CELLS):
        tensors, info = train.fit(net, groups, refs, s, p, r)
        assert info["steps"] == 2
        assert all(torch.equal(q, init[n]) for n, q in net.named_parameters())
        assert any(torch.count_nonzero(v) > 0 for k, v in tensors.items() if "lora_B." in k)
        path = tmp_path / str(len(outputs))
        train.export_adapter(path, tensors)
        copy = load_file(path / "adapter_model.safetensors")
        assert all(torch.equal(copy[k], v) for k, v in tensors.items())
        outputs[s, p, r] = d.file_hash(path / "adapter_model.safetensors")
    assert len(set(outputs.values())) == 12
    tensors, info = train.fit(net, groups, refs, d.SEEDS[0], *d.CELLS[0])
    train.export_adapter(tmp_path / "repeat", tensors)
    assert (
        d.file_hash(tmp_path / "repeat/adapter_model.safetensors")
        == outputs[(d.SEEDS[0], *d.CELLS[0])]
    )
