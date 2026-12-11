"""Tests for the installable ``convexdp`` library (lib/convexdp)."""
import warnings

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import convexdp
from convexdp import (
    CDP,
    DisconnectedGraphWarning,
    UnidentifiedProjectionError,
    UnidentifiedProjectionWarning,
    cdp_project,
    evaluate_projection,
    subspace_distance,
)
from convexdp.datasets import BENCHMARKS, make_annulus, make_benchmark, make_two_rooms


@pytest.fixture(scope="module")
def rooms():
    return make_two_rooms(400, random_state=0)


def test_matches_paper_implementation():
    from src.cdp.benchmarks import cloud
    from src.cdp.cdp import exact_cdp
    from src.cdp.variants import variant

    _, X, _ = cloud("two_room_layout", 300, 7)
    ref = exact_cdp(X)
    model = CDP(tau=0.1, tau_scale="absolute").fit(X)
    assert np.allclose(model.detour_operator_, ref["S"], atol=1e-15)
    assert model.n_detour_pairs_ == ref["n_admissible"]
    assert subspace_distance(model.components_, ref["Vq"].T) < 1e-6
    trunc = variant(X, "Truncated-pair CDP")
    model = CDP(tau=0.1, tau_scale="absolute", truncation_quantile=0.5).fit(X)
    assert np.allclose(model.detour_operator_, trunc["S"], atol=1e-15)


def test_fit_transform_shapes_and_attributes(rooms):
    model = CDP(n_components=3)
    Y = model.fit_transform(rooms)
    assert Y.shape == (400, 3)
    assert model.components_.shape == (3, rooms.shape[1])
    assert np.allclose(model.components_ @ model.components_.T, np.eye(3), atol=1e-10)
    assert np.all(np.diff(model.eigenvalues_) <= 0)
    assert model.identification_ == "identified"
    assert 0 < model.explained_detour_ratio_.sum() <= 1 + 1e-12
    assert model.n_graph_components_ == 1
    assert model.n_detour_pairs_ <= model.n_candidate_pairs_
    assert np.allclose(Y.mean(axis=0), 0, atol=1e-12)
    assert list(model.get_feature_names_out()) == ["cdp0", "cdp1", "cdp2"]


def test_cdp_finds_the_plane_of_the_obstacle(rooms):
    model = CDP().fit(rooms)
    # The geometry lives in the first two coordinates; the rest is noise.
    plane = np.eye(rooms.shape[1])[:2]
    assert subspace_distance(model.components_, plane) < 0.15


def test_scale_and_translation_invariance(rooms):
    a = CDP().fit(rooms)
    b = CDP().fit(7.5 * rooms + 3.0)
    assert np.allclose(a.components_, b.components_, atol=1e-8)
    assert np.isclose(b.tau_, 7.5 * a.tau_)
    c = CDP().fit(rooms + 1e8)
    assert np.isclose(c.tau_, a.tau_, rtol=1e-6)
    assert subspace_distance(a.components_, c.components_) < 1e-6


def test_deterministic_signs_and_function_api(rooms):
    assert np.array_equal(CDP().fit(rooms).components_, CDP().fit(rooms).components_)
    assert np.allclose(cdp_project(rooms), CDP().fit_transform(rooms))


def test_inverse_transform_is_projection(rooms):
    model = CDP().fit(rooms)
    back = model.inverse_transform(model.transform(rooms))
    assert np.allclose(model.transform(back), model.transform(rooms))


def test_landmark_approximates_exact(rooms):
    exact = CDP().fit(rooms)
    approx = CDP(geodesic="landmark", n_landmarks=60, random_state=0).fit(rooms)
    assert approx.landmarks_.shape == (60,)
    assert subspace_distance(exact.components_, approx.components_) < 0.1
    again = CDP(geodesic="landmark", n_landmarks=60, random_state=0).fit(rooms)
    assert np.array_equal(approx.components_, again.components_)


@pytest.mark.parametrize("reliability", ["density", "mutual"])
def test_reliability_weighting(rooms, reliability):
    model = CDP(reliability=reliability).fit(rooms)
    assert model.identification_ == "identified"
    plain = CDP().fit(rooms)
    assert np.trace(model.detour_operator_) <= np.trace(plain.detour_operator_) + 1e-15


def test_reliability_array_validation(rooms):
    CDP(reliability=np.ones(len(rooms))).fit(rooms)
    with pytest.raises(ValueError, match="reliability"):
        CDP(reliability=np.ones(3)).fit(rooms)
    with pytest.raises(ValueError, match="reliability"):
        CDP(reliability=np.full(len(rooms), 2.0)).fit(rooms)


def test_store_pairs(rooms):
    model = CDP(store_pairs=True).fit(rooms)
    pairs = model.pairs_
    assert len(pairs) == model.n_candidate_pairs_
    assert np.all(pairs.i < pairs.j)
    assert np.all(pairs.euclidean <= model.tau_ + 1e-12)
    adm = pairs.admissible()
    assert len(adm) == model.n_detour_pairs_
    assert np.all(adm.detour_ratio >= 1)
    assert CDP().fit(rooms).pairs_ is None


def _line(n=50):
    t = np.linspace(0, 1, n)
    return np.column_stack([t, 2 * t, -t]) + 1e-9 * np.arange(3)


def test_unidentified_modes():
    X = _line()
    with pytest.raises(UnidentifiedProjectionError) as info:
        CDP(n_components=2).fit(X)
    assert info.value.status in {"zero_operator", "rank_below_q"}
    with pytest.warns(UnidentifiedProjectionWarning):
        model = CDP(on_unidentified="warn").fit(X)
    assert np.all(np.isfinite(model.components_))
    model = CDP(on_unidentified="nan").fit(X)
    assert np.all(np.isnan(model.transform(X)))


def test_disconnected_graph():
    rs = np.random.RandomState(0)
    X = np.vstack([rs.normal(size=(30, 3)), rs.normal(size=(30, 3)) + 100])
    with pytest.warns(DisconnectedGraphWarning):
        CDP(n_neighbors=5, on_unidentified="nan").fit(X)
    with pytest.raises(ValueError, match="connected components"):
        CDP(n_neighbors=5, on_disconnected="raise").fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DisconnectedGraphWarning)
        CDP(n_neighbors=5, on_disconnected="ignore", on_unidentified="nan").fit(X)


@pytest.mark.parametrize(
    "params",
    [
        dict(n_components=0),
        dict(n_components=11),
        dict(n_neighbors=0),
        dict(tau=-1.0),
        dict(tau=float("nan")),
        dict(tau_scale="relative"),
        dict(geodesic="fast"),
        dict(truncation_quantile=1.5),
        dict(on_unidentified="ignore"),
        dict(reliability="unknown"),
    ],
)
def test_invalid_parameters(rooms, params):
    with pytest.raises(ValueError):
        CDP(**params).fit(rooms)


def test_input_validation(rooms):
    with pytest.raises(ValueError):
        CDP().fit(rooms[:1])
    bad = rooms.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        CDP().fit(bad)
    model = CDP().fit(rooms)
    with pytest.raises(ValueError):
        model.transform(rooms[:, :5])


def test_pipeline_and_clone(rooms):
    from sklearn.base import clone

    pipe = make_pipeline(StandardScaler(), CDP(n_components=2))
    assert pipe.fit_transform(rooms[:, :3]).shape == (400, 2)
    model = clone(CDP(n_neighbors=9, tau=0.2))
    assert model.get_params()["n_neighbors"] == 9


def test_duplicates_are_handled():
    X = make_two_rooms(300, random_state=1)
    X = np.vstack([X, X[:20]])
    model = CDP().fit(X)
    assert model.identification_ == "identified"


@pytest.mark.parametrize("name", BENCHMARKS)
def test_datasets(name):
    X, shape = make_benchmark(name, 300, n_features=6, random_state=3, return_shape=True)
    assert X.shape == (300, 6)
    assert np.allclose(X[:, : shape.shape[1]], shape)
    assert np.allclose(shape.mean(axis=0), 0)
    assert np.array_equal(X, make_benchmark(name, 300, n_features=6, random_state=3))
    with pytest.raises(ValueError):
        make_benchmark(name, 10, n_features=1)


def test_metrics(rooms):
    A = np.eye(5)[:2]
    assert subspace_distance(A, A[::-1] * -1) < 1e-12
    assert np.isclose(subspace_distance(A, np.eye(5)[2:4]), 1.0)
    Y = CDP().fit_transform(rooms)
    scores = evaluate_projection(rooms, Y, n_pairs=3000, random_state=0)
    assert set(scores) == {"shortcut_rate", "detour_error", "graph_stress", "trustworthiness", "n_detour_pairs"}
    assert 0 <= scores["trustworthiness"] <= 1
    noise = evaluate_projection(rooms, PCA(2).fit_transform(rooms[:, 2:]), n_pairs=3000, random_state=0)
    assert scores["graph_stress"] < noise["graph_stress"]


def test_cli(tmp_path, rooms):
    from convexdp.cli import main

    src = tmp_path / "in.csv"
    np.savetxt(src, rooms, delimiter=",", header="a,b,c,d,e,f,g,h,i,j", comments="")
    out, comp = tmp_path / "out.csv", tmp_path / "comp.csv"
    assert main([str(src), "-o", str(out), "--skip-header", "--components", str(comp)]) == 0
    Y = np.loadtxt(out, delimiter=",", skiprows=1)
    assert np.allclose(Y, CDP().fit_transform(rooms))
    assert np.loadtxt(comp, delimiter=",").shape == (2, 10)
    assert main([str(src), "--skip-header", "-k", "20"]) == 1
    assert main([str(src)]) == 1  # header line without --skip-header
    assert main([str(tmp_path / "missing.csv")]) == 1


def test_version():
    assert isinstance(convexdp.__version__, str)


def test_scikit_learn_estimator_checks():
    import sklearn
    from sklearn.utils.estimator_checks import check_estimator

    if tuple(int(p) for p in sklearn.__version__.split(".")[:2]) < (1, 6):
        pytest.skip("on_fail=None needs scikit-learn >= 1.6")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = check_estimator(
            CDP(on_unidentified="warn", on_disconnected="ignore"), on_fail=None
        )
    failed = [r["check_name"] for r in results if r["status"] == "failed"]
    assert not failed, failed
