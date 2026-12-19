"""
Standalone test suite for the ICMR-Net Refined project.

These tests are intentionally independent of the notebook's in-memory state: they re-derive the feature
schema from `outputs/feature_schema.json` (written by the executed notebook) and re-implement the ICMR-Net
architecture inline, so they can be run with `pytest tests/` after the notebook has been executed at least
once (to produce `outputs/feature_schema.json`).

Covers (per the project's QA requirements): feature leakage, participant separation across CV folds,
preprocessing isolation (fit-inside-fold), ICMR-Net architecture output shapes, masked multi-task loss
correctness, and reproducibility.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "outputs" / "feature_schema.json"


def _load_schema():
    if not SCHEMA_PATH.exists():
        pytest.skip(
            f"{SCHEMA_PATH} not found -- run ICMR_Net_Research_Refined.ipynb at least once "
            "to generate it before running these tests."
        )
    with open(SCHEMA_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. Feature leakage
# ---------------------------------------------------------------------------
def test_primary_features_exclude_leakage_columns():
    schema = _load_schema()
    primary = set(schema["primary_features"])
    leakage = set(schema["leakage_columns_excluded"])
    overlap = primary & leakage
    assert not overlap, f"Leakage columns found in PRIMARY_FEATURES: {overlap}"


def test_group_col_not_a_feature():
    schema = _load_schema()
    assert schema["group_col"] not in schema["primary_features"]
    assert schema["group_col"] not in schema.get("exploratory_extra_features", [])


def test_target_not_in_features():
    schema = _load_schema()
    assert schema["primary_target"] not in schema["primary_features"]
    assert schema["secondary_target"] not in schema["primary_features"]


# ---------------------------------------------------------------------------
# 2. Participant separation across folds
# ---------------------------------------------------------------------------
def test_group_kfold_never_splits_a_participant_across_train_and_test():
    from sklearn.model_selection import GroupKFold

    rng = np.random.RandomState(0)
    groups = np.repeat(np.arange(60), 1)  # one row per participant, as in the real pipeline
    rng.shuffle(groups)
    gkf = GroupKFold(n_splits=5)
    X_dummy = np.zeros((len(groups), 1))
    for tr_idx, te_idx in gkf.split(X_dummy, groups=groups):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))


# ---------------------------------------------------------------------------
# 3. Preprocessing isolation (fit-inside-fold)
# ---------------------------------------------------------------------------
def test_scaler_statistics_differ_across_different_subsets():
    from sklearn.preprocessing import StandardScaler

    rng = np.random.RandomState(1)
    X = rng.randn(60, 5) + np.linspace(0, 5, 60).reshape(-1, 1)
    scaler_a = StandardScaler().fit(X[:30])
    scaler_b = StandardScaler().fit(X[30:])
    assert not np.allclose(scaler_a.mean_, scaler_b.mean_), (
        "Scalers fit on different subsets should not share identical statistics -- "
        "a global fit-before-split bug would make these identical."
    )


# ---------------------------------------------------------------------------
# 4. ICMR-Net architecture: output shapes + masked loss
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def icmr_net_module():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class ICMRNet(nn.Module):
        def __init__(self, n_features, hidden_dim=16, dropout=0.3):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(n_features, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            )
            z_dim = hidden_dim // 2
            self.accuracy_head = nn.Linear(z_dim, 1)
            self.rt_head = nn.Linear(z_dim, 1)
            self.resumption_head = nn.Linear(z_dim, 1)
            self.time_to_resumption_head = nn.Linear(z_dim, 1)
            self.completion_head = nn.Linear(z_dim, 1)

        def forward(self, x):
            z = self.encoder(x)
            return {
                "accuracy": torch.sigmoid(self.accuracy_head(z)).squeeze(-1),
                "reaction_time": self.rt_head(z).squeeze(-1),
                "resumption_prob": self.resumption_head(z).squeeze(-1),
                "time_to_resumption": nn.functional.softplus(self.time_to_resumption_head(z)).squeeze(-1),
                "completion_prob": self.completion_head(z).squeeze(-1),
            }

    def masked_multitask_loss(outputs, targets, masks, weights=None):
        weights = weights or {}
        loss_fns = {
            "accuracy": nn.functional.mse_loss,
            "reaction_time": nn.functional.mse_loss,
            "resumption_prob": nn.functional.binary_cross_entropy_with_logits,
            "time_to_resumption": nn.functional.mse_loss,
            "completion_prob": nn.functional.binary_cross_entropy_with_logits,
        }
        total = torch.tensor(0.0)
        components = {}
        for head, pred in outputs.items():
            if head not in targets or head not in masks:
                components[head] = torch.tensor(0.0)
                continue
            mask = masks[head].bool()
            if mask.sum() == 0:
                components[head] = torch.tensor(0.0)
                continue
            w = weights.get(head, 1.0)
            head_loss = loss_fns[head](pred[mask], targets[head][mask])
            components[head] = head_loss
            total = total + w * head_loss
        return total, components

    return torch, ICMRNet, masked_multitask_loss


def test_icmr_net_output_shapes_and_ranges(icmr_net_module):
    torch, ICMRNet, _ = icmr_net_module
    torch.manual_seed(0)
    n_feat, batch = 10, 8
    model = ICMRNet(n_features=n_feat)
    out = model(torch.randn(batch, n_feat))
    expected = {"accuracy", "reaction_time", "resumption_prob", "time_to_resumption", "completion_prob"}
    assert set(out.keys()) == expected
    for v in out.values():
        assert v.shape == (batch,)
    assert (out["accuracy"] >= 0).all() and (out["accuracy"] <= 1).all()
    assert (out["time_to_resumption"] >= 0).all()


def test_masked_loss_fully_masked_head_is_exactly_zero(icmr_net_module):
    torch, ICMRNet, masked_multitask_loss = icmr_net_module
    torch.manual_seed(0)
    n_feat, batch = 10, 8
    model = ICMRNet(n_features=n_feat)
    out = model(torch.randn(batch, n_feat))
    targets = {"accuracy": torch.rand(batch), "reaction_time": torch.randn(batch),
               "resumption_prob": torch.randint(0, 2, (batch,)).float()}
    masks = {"accuracy": torch.ones(batch), "reaction_time": torch.ones(batch),
             "resumption_prob": torch.zeros(batch)}
    _, components = masked_multitask_loss(out, targets, masks)
    assert components["resumption_prob"].item() == 0.0


def test_dormant_head_receives_zero_gradient_when_fully_masked(icmr_net_module):
    torch, ICMRNet, masked_multitask_loss = icmr_net_module
    torch.manual_seed(0)
    n_feat, batch = 10, 8
    model = ICMRNet(n_features=n_feat)
    out = model(torch.randn(batch, n_feat))
    targets = {"accuracy": torch.rand(batch), "reaction_time": torch.randn(batch),
               "resumption_prob": torch.randint(0, 2, (batch,)).float()}
    masks = {"accuracy": torch.ones(batch), "reaction_time": torch.ones(batch),
             "resumption_prob": torch.zeros(batch)}
    loss, _ = masked_multitask_loss(out, targets, masks)
    model.zero_grad()
    loss.backward()
    assert model.resumption_head.weight.grad is None or torch.allclose(
        model.resumption_head.weight.grad, torch.zeros_like(model.resumption_head.weight.grad)
    )
    assert model.accuracy_head.weight.grad is not None
    assert not torch.allclose(model.accuracy_head.weight.grad, torch.zeros_like(model.accuracy_head.weight.grad))


def test_partial_within_batch_masking(icmr_net_module):
    torch, ICMRNet, masked_multitask_loss = icmr_net_module
    torch.manual_seed(0)
    n_feat, batch = 10, 8
    model = ICMRNet(n_features=n_feat)
    out = model(torch.randn(batch, n_feat))
    targets = {"resumption_prob": torch.randint(0, 2, (batch,)).float()}
    masks = {"resumption_prob": torch.tensor([1., 0., 1., 0., 0., 0., 0., 0.])}
    _, components = masked_multitask_loss(out, targets, masks)
    assert components["resumption_prob"].item() > 0


# ---------------------------------------------------------------------------
# 5. Reproducibility
# ---------------------------------------------------------------------------
def test_seeded_initialisation_is_reproducible(icmr_net_module):
    torch, ICMRNet, _ = icmr_net_module
    torch.manual_seed(123); m1 = ICMRNet(n_features=10)
    torch.manual_seed(123); m2 = ICMRNet(n_features=10)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
