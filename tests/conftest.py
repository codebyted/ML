import numpy as np
import pandas as pd
import pytest

import main as nids


def make_flows(n=600, seed=0) -> pd.DataFrame:
    """Synthetic NSL-KDD-style flows: attacks are easy to tell apart."""
    rng = np.random.default_rng(seed)
    attack = rng.random(n) < 0.4
    return pd.DataFrame({
        "duration": rng.integers(0, 100, n),
        "protocol_type": np.where(attack, rng.choice(["tcp", "icmp"], n), rng.choice(["tcp", "udp"], n)),
        "service": rng.choice(["http", "ftp", "smtp", "private"], n),
        "flag": np.where(attack, "S0", "SF"),
        "src_bytes": np.where(attack, rng.integers(0, 50, n), rng.integers(200, 5000, n)),
        "dst_bytes": rng.integers(0, 5000, n),
        "count": np.where(attack, rng.integers(100, 500, n), rng.integers(1, 20, n)),
        "serror_rate": np.where(attack, rng.uniform(0.8, 1, n), rng.uniform(0, 0.1, n)),
        "label": np.where(attack, rng.choice(["neptune", "portsweep", "guess_passwd"], n), "normal"),
    })


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path, monkeypatch):
    # save_artifacts writes a run log; keep it out of the repository
    monkeypatch.setattr(nids, "TRAINING_LOGS_DIR", tmp_path / "training_logs")
    (tmp_path / "training_logs").mkdir()


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    csv = tmp_path_factory.mktemp("data") / "flows.csv"
    make_flows().to_csv(csv, index=False)
    return nids.run_full_pipeline(
        "CUSTOM_CSV", custom_path=csv, custom_label_col="label",
        custom_normal_values=["normal"], top_k_features=10,
        model_params={"n_estimators": 50},
    )
