"""Review 12, option 1: the inference fast path of the SNN (batched projection + scripted LIF recurrence +
closed-form leaky readout) must reproduce the original per-step loop, and must not touch the training path."""
import importlib.util, sys
from pathlib import Path
import pytest, torch
import qspinn_core as Q

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str((ROOT / rel).parent))
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    M = importlib.util.module_from_spec(spec); sys.modules[name] = M; spec.loader.exec_module(M)
    return M


def _set_fast(module, on):
    for m in module.modules():
        if hasattr(m, "fast_infer"):
            m.fast_infer = on


@pytest.mark.parametrize("name,rel,cls", [("expC_train", "experiments/exp_C_multi_asset_binance/train.py", "SNNGate"),
                                          ("expB_train_fast", "experiments/exp_B_hybrid_fi2010/train.py", "SNNGate")])
def test_fast_gate_matches_loop(name, rel, cls):
    M = _load(name, rel); torch.manual_seed(0)
    gate = getattr(M, cls)(n_in=M.N_FEATURES).eval()
    B, T = 512, 20
    spikes = (torch.rand(B, T, 2 * M.N_FEATURES) < 0.3).float()
    dt = 0.2 + 2 * torch.rand(B, T)                       # irregular event times exercise the leak
    with torch.no_grad():
        _set_fast(gate, False); ref = gate(spikes, dt)
        _set_fast(gate, True); fast = gate(spikes, dt)
    s_ref = gate.lif1(spikes, dt)  # grad-enabled call goes through the loop (training path untouched)
    assert s_ref[0].requires_grad or not any(p.requires_grad for p in gate.parameters())
    with torch.no_grad():
        _set_fast(gate, False); l1_ref, _ = gate.lif1(spikes, dt)
        _set_fast(gate, True); l1_fast, _ = gate.lif1(spikes, dt)
    assert l1_ref.mean() > 0.01, "test inputs should make neurons fire"
    assert (l1_ref != l1_fast).float().mean() < 1e-3      # spikes identical up to rare threshold ties
    torch.testing.assert_close(fast[0], ref[0], atol=1e-4, rtol=1e-4)   # cheap logits
    torch.testing.assert_close(fast[3], ref[3], atol=1e-4, rtol=1e-4)   # gate logit


def test_leaky_readout_closed_form_is_exact():
    torch.manual_seed(1)
    fc = torch.nn.Linear(16, 3)
    s = (torch.rand(64, 20, 16) < 0.4).float()
    U = torch.zeros(64, 3)
    for t in range(20):
        U = 0.9 * U + fc(s[:, t])
    with torch.no_grad():
        torch.testing.assert_close(Q.leaky_readout_fast(fc, 0.9, s), U.detach(), atol=1e-5, rtol=1e-5)


def test_training_path_still_differentiable():
    M = _load("expC_train", "experiments/exp_C_multi_asset_binance/train.py"); torch.manual_seed(2)
    gate = M.SNNGate(n_in=M.N_FEATURES).train()
    spikes = (torch.rand(8, 20, 2 * M.N_FEATURES) < 0.3).float(); dt = torch.ones(8, 20)
    cheap, g, _, gl = gate(spikes, dt)
    (cheap.sum() + gl.sum()).backward()
    assert gate.lif1.fc.weight.grad is not None and torch.isfinite(gate.lif1.fc.weight.grad).all()
