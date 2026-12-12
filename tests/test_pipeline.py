import main as nids
from conftest import make_flows


def test_model_learns_the_synthetic_attacks(trained):
    assert trained["eval_results"]["metrics"]["F1-score"] > 0.95


def test_categorical_features_are_encoded(trained):
    assert any(name.startswith("cat__") for name in trained["encoded_feature_names"])


def test_raw_test_labels_line_up_with_x_test(trained):
    raw = trained["raw_label_test"]
    assert len(raw) == len(trained["X_test"])
    assert ((raw != "normal").astype(int).to_numpy() == trained["y_test"].to_numpy()).all()


def test_unlabeled_attacks_are_not_described_as_normal_traffic(trained):
    flows = make_flows(n=200, seed=1).drop(columns=["label"])

    out = nids.predict_network_flow(flows, trained["artifacts"])

    attacks = out[out["prediction"] == 1]
    assert len(attacks) > 0
    assert set(attacks["attack_family"]) == {"Unknown"}
    assert not attacks["severity"].eq("none").any()
    assert (attacks["severity"] == attacks["risk_level"].str.lower()).all()


def test_labeled_files_explain_the_attack_type(trained):
    flows = make_flows(n=200, seed=2)

    out = nids.predict_network_flow(flows, trained["artifacts"])

    neptune = out[(out["label"] == "neptune") & (out["prediction"] == 1)]
    assert len(neptune) > 0
    assert set(neptune["attack_family"]) == {"DoS"}


def test_attack_lookup_handles_empty_and_garbled_labels():
    assert nids.get_attack_info("")["family"] == "Unknown"
    assert nids.get_attack_info("normal.")["family"] == "Normal"
    assert nids.get_attack_info("Web Attack � Brute Force")["family"] == "Web Attack"
    assert nids.get_attack_info("DoS Hulk")["family"] == "DoS"


def test_artifacts_round_trip(trained, tmp_path):
    nids.save_artifacts(trained["artifacts"], artifact_dir=tmp_path / "artifacts")
    loaded = nids.load_artifacts(tmp_path / "artifacts")

    flows = make_flows(n=50, seed=3)
    first = nids.predict_network_flow(flows, trained["artifacts"])["prediction"]
    second = nids.predict_network_flow(flows, loaded)["prediction"]
    assert (first == second).all()
