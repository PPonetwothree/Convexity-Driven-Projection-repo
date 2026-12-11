"""Tests for the 0.2.0 analysis, tuning, scale and extension features."""
import warnings

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

import convexdp
from convexdp import (
    CDP,
    CDPWarning,
    DetourOutlierDetector,
    KernelCDP,
    MiniBatchCDP,
    SparseCDP,
    SupervisedCDP,
    UnidentifiedProjectionError,
    bootstrap_stability,
    compare_methods,
    detour_scorer,
    neighbors_sweep,
    parameter_sweep,
    subspace_distance,
    tau_sweep,
)
from convexdp.datasets import make_annulus, make_two_rooms


@pytest.fixture(scope="module")
def rooms():
    return make_two_rooms(400, random_state=0)


@pytest.fixture(scope="module")
def fitted(rooms):
    return CDP().fit(rooms)


# ------------------------------------------------------------ interpretation
def test_feature_importances_and_loadings(rooms, fitted):
    imp = fitted.feature_importances_
    assert imp.shape == (rooms.shape[1],)
    assert np.all(imp >= 0) and imp.sum() == pytest.approx(1.0)
    assert imp[:2].sum() > 0.9  # the floor-plan coordinates carry the detours
    L = fitted.loadings_
    assert L.shape == (rooms.shape[1], 2)
    assert np.allclose(L, fitted.components_.T * np.sqrt(fitted.eigenvalues_))


def test_loadings_frame_uses_column_names(rooms):
    pd = pytest.importorskip("pandas")
    cols = ["x", "y"] + [f"n{i}" for i in range(8)]
    model = CDP().fit(pd.DataFrame(rooms, columns=cols))
    df = model.loadings_frame()
    assert list(df.index) == cols
    assert list(df.columns) == ["cdp0", "cdp1", "importance"]
    assert np.allclose(df["importance"], model.feature_importances_)


def test_float_n_components_keeps_share_of_signal(rooms):
    model = CDP(0.95, on_unidentified="warn").fit(rooms)
    q = model.n_components_
    ratios = model.all_eigenvalues_ / model.all_eigenvalues_.sum()
    assert ratios[:q].sum() >= 0.95 - 1e-12
    assert ratios[: q - 1].sum() < 0.95
    assert model.components_.shape == (q, rooms.shape[1])
    assert model.transform(rooms).shape == (len(rooms), q)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -0.2])
def test_float_n_components_validation(rooms, bad):
    with pytest.raises(ValueError):
        CDP(bad).fit(rooms)


# ------------------------------------------------------------- tau = "auto"
def test_tau_auto_single_value_grid_matches_fixed_tau(rooms, fitted):
    auto = CDP(tau="auto", tau_grid=[0.1]).fit(rooms)
    assert auto.tau_ == pytest.approx(fitted.tau_)
    assert np.allclose(auto.detour_operator_, fitted.detour_operator_, atol=1e-15)
    assert subspace_distance(auto.components_, fitted.components_) < 1e-6


def test_tau_auto_selects_a_stable_value(rooms):
    model = CDP(tau="auto", store_pairs=True).fit(rooms)
    path = model.tau_path_
    assert set(path) >= {"tau", "tau_absolute", "n_detour_pairs", "relative_eigengap",
                         "identified", "change_to_next", "selected"}
    assert model.tau_ == pytest.approx(path["tau_absolute"][path["selected"]])
    assert model.identification_ == "identified"
    assert np.all(model.pairs_.euclidean <= model.tau_ + 1e-12)
    assert model.n_candidate_pairs_ == len(model.pairs_)
    # Same answer as a plain fit at the chosen tau.
    fixed = CDP(tau=float(path["tau"][path["selected"]])).fit(rooms)
    assert subspace_distance(model.components_, fixed.components_) < 1e-6


def test_tau_auto_sorts_the_grid(rooms):
    a = CDP(tau="auto", tau_grid=[0.25, 0.05, 0.1, 0.075, 0.15, 0.2]).fit(rooms)
    b = CDP(tau="auto", tau_grid=[0.05, 0.075, 0.1, 0.15, 0.2, 0.25]).fit(rooms)
    assert np.all(np.diff(a.tau_path_["tau"]) > 0)
    assert a.tau_ == b.tau_


def test_tau_validation(rooms):
    with pytest.raises(ValueError):
        CDP(tau="best").fit(rooms)
    with pytest.raises(ValueError):
        CDP(tau="auto", tau_grid=[]).fit(rooms)
    with pytest.raises(ValueError):
        CDP(tau="auto", tau_grid=[0.1, -1]).fit(rooms)


# -------------------------------------------------- preprocessing and pandas
def test_standardize_is_invariant_to_column_scales(rooms):
    # Only the floor-plan columns: standardising pure-noise columns inflates them.
    rooms = rooms[:, :2]
    scales = np.array([0.5, 20.0])
    a = CDP(standardize=True).fit(rooms)
    b = CDP(standardize=True).fit(rooms * scales)
    assert subspace_distance(a.components_, b.components_) < 1e-6
    assert np.allclose(np.abs(a.transform(rooms)), np.abs(b.transform(rooms * scales)), atol=1e-6)
    Y = b.transform(rooms * scales)
    back = b.inverse_transform(Y)
    assert np.allclose(b.transform(back), Y, atol=1e-8)


def test_missing_values(rooms):
    X = rooms.copy()
    X[5, 3] = np.nan
    X[17, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        CDP().fit(X)
    for how in ("mean", "median"):
        model = CDP(missing=how).fit(X)
        stat = np.nanmean if how == "mean" else np.nanmedian
        assert np.allclose(model.fill_values_, stat(X, axis=0))
        Y = model.transform(X)
        assert np.all(np.isfinite(Y))
    X[0, 0] = np.inf
    with pytest.raises(ValueError):
        CDP(missing="mean").fit(X)
    with pytest.raises(ValueError, match="only missing"):
        Z = rooms.copy()
        Z[:, 4] = np.nan
        CDP(missing="mean").fit(Z)


def test_pandas_in_and_out(rooms):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(rooms.copy(), columns=[f"c{i}" for i in range(rooms.shape[1])])
    df.iloc[3, 2] = np.nan
    out = CDP(missing="mean").set_output(transform="pandas").fit_transform(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["cdp0", "cdp1"]
    assert list(out.index) == list(df.index)


def test_parallel_shortest_paths_are_identical(rooms, fitted):
    par = CDP(n_jobs=2).fit(rooms)
    assert np.array_equal(par.detour_operator_, fitted.detour_operator_)


# ---------------------------------------------------------------- analysis
def test_compare_methods(rooms):
    res = compare_methods(rooms, ["cdp", "pca", "tsne"], random_state=0, n_pairs=4000)
    assert set(res.scores) == {"cdp", "pca", "tsne"}
    for name, s in res.scores.items():
        assert res.embeddings[name].shape == (len(rooms), 2)
        assert {"shortcut_rate", "detour_error", "trustworthiness", "fit_seconds"} <= set(s)
    assert res.best("detour_error") in res.scores
    assert "cdp" in repr(res)
    with pytest.warns(CDPWarning):
        res = compare_methods(rooms, {"mine": PCA(2), "bad": "nonsense"}, n_pairs=2000)
    assert "mine" in res.scores and "bad" in res.errors
    with pytest.raises(ValueError):
        compare_methods(rooms, ["nonsense"], on_error="raise")


def test_compare_methods_umap_when_installed(rooms):
    pytest.importorskip("umap")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_methods(rooms[:200], ["umap"], n_pairs=2000)
    assert "umap" in res.scores


def test_sweeps(rooms):
    res = tau_sweep(rooms, [0.02, 0.1, 0.2], evaluate=True, evaluate_kwargs={"n_pairs": 2000})
    t = res.table
    assert t["value"] == [0.02, 0.1, 0.2]
    assert t["identification"][0] != "identified"
    assert t["identification"][1:] == ["identified", "identified"]
    assert np.isnan(t["change_from_previous"][1]) and np.isfinite(t["change_from_previous"][2])
    assert "score_detour_error" in t
    assert res.best() in (0.1, 0.2)
    assert res.best("relative_eigengap") in (0.1, 0.2)
    assert res.best("score_detour_error") in (0.1, 0.2)
    nb = neighbors_sweep(rooms, [8, 15])
    assert nb.param == "n_neighbors" and len(nb.components) == 2
    ps = parameter_sweep(rooms, "truncation_quantile", [None, 0.5], estimator=CDP(n_components=1))
    assert ps.components[0].shape == (1, rooms.shape[1])


def test_bootstrap_stability(rooms):
    res = bootstrap_stability(rooms, n_resamples=4, random_state=0)
    assert res.distances.shape == (4,)
    assert res.axis_angles.shape == (4, 2)
    assert res.n_unidentified == 0
    assert res.summary()["max"] < 0.3
    assert "StabilityResult" in repr(res)
    with pytest.raises(ValueError):
        bootstrap_stability(rooms, sample_fraction=0)


def test_scoring_and_grid_search(rooms, fitted):
    s = fitted.score(rooms)
    assert s == pytest.approx(detour_scorer()(fitted, rooms))
    assert s <= 0
    assert detour_scorer("trustworthiness")(fitted, rooms) > 0
    with pytest.raises(ValueError):
        detour_scorer("accuracy")
    X = make_two_rooms(800, random_state=3)
    search = GridSearchCV(CDP(), {"tau": [0.1, 0.2]}, cv=2, error_score="raise").fit(X)
    assert search.best_params_["tau"] in (0.1, 0.2)
    scores = cross_val_score(make_pipeline(CDP()), X, cv=2, scoring=detour_scorer())
    assert np.all(np.isfinite(scores))


# ---------------------------------------------------------------- plotting
def test_plots(rooms, fitted):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from convexdp import plotting

    plotting.plot_projection(fitted, rooms, show_detours=True, n_pairs=10)
    plotting.plot_projection(fitted.transform(rooms), c=rooms[:, 0])
    plotting.plot_detours(fitted, rooms, n_pairs=10, space="input")
    plotting.plot_scree(fitted)
    plotting.plot_loadings(fitted)
    tau_sweep(rooms, [0.05, 0.1]).plot()
    compare_methods(rooms, ["cdp", "pca"], n_pairs=1000).plot()
    plotting.plot_stability(bootstrap_stability(rooms, n_resamples=2, random_state=0))
    pairs = plotting.strongest_pairs(fitted, rooms, 5)
    assert len(pairs) == 5 and np.all(np.diff(pairs.weight) <= 0)
    with pytest.raises(ValueError):
        plotting.plot_detours(fitted, rooms, space="sideways")
    plt.close("all")


# ------------------------------------------------------------- persistence
def test_save_and_load(tmp_path, rooms, fitted, monkeypatch):
    path = tmp_path / "m.joblib"
    fitted.save(path)
    loaded = convexdp.load(path)
    assert np.array_equal(loaded.transform(rooms), fitted.transform(rooms))
    assert loaded.graph_ is not None
    convexdp.save(fitted, tmp_path / "small.joblib", compact=True)
    small = convexdp.load(tmp_path / "small.joblib")
    assert small.graph_ is None and fitted.graph_ is not None
    assert np.array_equal(small.transform(rooms), fitted.transform(rooms))
    import convexdp.persistence as P

    real = P._versions
    monkeypatch.setattr(P, "_versions", lambda: {**real(), "convexdp": "9.9.9"})
    with pytest.warns(CDPWarning, match="9.9.9"):
        convexdp.load(path)


# ---------------------------------------------------------------- minibatch
def test_minibatch_close_to_full_fit():
    X = make_two_rooms(1500, random_state=1)
    full = CDP().fit(X)
    mb = MiniBatchCDP(batch_size=500, random_state=0).fit(X)
    assert mb.n_batches_seen_ == 3 and mb.n_samples_seen_ == 1500
    assert subspace_distance(full.components_, mb.components_) < 0.05
    assert np.allclose(mb.mean_, X.mean(axis=0))
    assert mb.transform(X).shape == (1500, 2)


def test_partial_fit_matches_fit_on_same_batches():
    X = make_two_rooms(900, random_state=2)
    a = MiniBatchCDP(batch_size=300, shuffle=False, random_state=0).fit(X)
    b = MiniBatchCDP(random_state=0)
    for s in range(0, 900, 300):
        b.partial_fit(X[s : s + 300])
    # fit() draws one extra seed from the same stream only for landmarks,
    # which exact geodesics do not use.
    assert np.allclose(a.detour_operator_, b.detour_operator_)
    assert b.n_batches_seen_ == 3


def test_minibatch_restrictions(rooms):
    with pytest.raises(ValueError):
        MiniBatchCDP(tau="auto").fit(rooms)
    with pytest.raises(ValueError):
        MiniBatchCDP(0.5).fit(rooms)
    with pytest.raises(ValueError):
        MiniBatchCDP().partial_fit(rooms[:1])
    m = MiniBatchCDP()
    with pytest.raises(UnidentifiedProjectionError):
        m.partial_fit(np.c_[np.linspace(0, 1, 20), np.zeros(20)])
    assert m.n_batches_seen_ == 1  # the batch was kept


# --------------------------------------------------------------- variants
def test_kernel_cdp():
    X = make_annulus(400, random_state=0)
    model = KernelCDP(n_kernel_features=60, random_state=0).fit(X)
    assert model.components_.shape == (2, 60)
    Y = model.transform(X)
    assert Y.shape == (400, 2) and np.all(np.isfinite(Y))
    assert model.transform(X[:5]).shape == (5, 2)
    with pytest.raises(NotImplementedError):
        model.inverse_transform(Y)
    assert not hasattr(model, "feature_importances_")
    with pytest.raises(ValueError):
        KernelCDP(n_kernel_features=0).fit(X)


def test_sparse_cdp(rooms, fitted):
    model = SparseCDP(n_nonzero=2).fit(rooms)
    assert np.all(np.count_nonzero(model.components_, axis=1) <= 2)
    assert np.allclose(np.linalg.norm(model.components_, axis=1), 1)
    assert np.all(model.eigenvalues_ <= fitted.all_eigenvalues_[:2] + 1e-12)
    assert model.identification_ == "identified" and np.isnan(model.eigengap_)
    assert model.all_eigenvalues_.shape == (rooms.shape[1],)
    dense = SparseCDP(n_nonzero=rooms.shape[1]).fit(rooms)
    assert subspace_distance(dense.components_, fitted.components_) < 1e-6
    assert SparseCDP().fit(rooms).components_.shape == (2, rooms.shape[1])


def test_supervised_cdp(rooms, fitted):
    zero = SupervisedCDP(label_penalty=0).fit(rooms, np.zeros(len(rooms)))
    assert np.allclose(zero.detour_operator_, fitted.detour_operator_)
    rs = np.random.RandomState(0)
    X = rs.randn(600, 5)
    y = (X[:, 4] > 0).astype(int)
    X[:, 4] *= 0.3
    model = SupervisedCDP(n_components=1, label_penalty=1.0).fit(X, y)
    assert abs(model.components_[0, 4]) > 0.9
    with pytest.raises(UnidentifiedProjectionError):
        CDP(n_components=1).fit(X)  # no detours without the labels
    semi = np.where(rs.rand(600) < 0.5, y, -1)
    SupervisedCDP(n_components=1).fit(X, semi)
    with pytest.raises(ValueError):
        SupervisedCDP().fit(X)
    with pytest.raises(ValueError):
        SupervisedCDP(label_penalty=-1).fit(X, y)


# ---------------------------------------------------------------- outliers
def test_detour_outlier_detector():
    X = make_annulus(800, random_state=0)[:, :2]
    det = DetourOutlierDetector(novelty=True).fit(X)
    hole, inside, far = det.outlier_score(np.array([[0.0, 0.0], X[0], [3.0, 3.0]]))
    assert hole > 0.5 and far > 0.5 and inside < 0.5
    assert list(det.predict(np.array([[0.0, 0.0], X[0]]))) == [-1, 1]
    assert det.decision_function(np.array([[0.0, 0.0]]))[0] < 0
    assert not hasattr(det, "fit_predict")
    labels = DetourOutlierDetector(contamination=0.05).fit_predict(X)
    assert abs(np.mean(labels == -1) - 0.05) < 0.02
    assert not hasattr(DetourOutlierDetector(), "predict")
    for method in ("detour", "distance"):
        s = DetourOutlierDetector(method=method, novelty=True).fit(X).outlier_score(np.array([[0.0, 0.0]]))
        assert 0 <= s[0] <= 1
    with pytest.raises(ValueError):
        DetourOutlierDetector(method="nope").fit(X)


# --------------------------------------------------------------------- CLI
def test_cli_new_options(tmp_path, rooms):
    from convexdp.cli import main

    X = rooms[:, :2].copy()
    X[2, 1] = np.nan
    src = tmp_path / "in.csv"
    np.savetxt(src, X, delimiter=",")
    out = tmp_path / "out.csv"
    model = tmp_path / "m.joblib"
    assert main([str(src), "-o", str(out), "--tau", "auto", "--missing", "mean",
                 "--standardize", "--save-model", str(model)]) == 0
    assert np.loadtxt(out, delimiter=",", skiprows=1).shape == (len(X), 2)
    assert convexdp.load(model).tau == "auto"
    with pytest.raises(SystemExit):
        main([str(src), "--tau", "big"])
    # A single column with gaps keeps one row per line.
    one = tmp_path / "one.csv"
    one.write_text("x\n" + "\n".join(["1.0", "", "nan"] + [str(v) for v in rooms[:50, 0]]) + "\n")
    from convexdp.cli import _read_with_missing

    col = _read_with_missing(str(one), ",", True)
    assert col.shape == (52, 1) and np.isnan(col[1, 0])


@pytest.mark.parametrize(
    "est",
    [
        MiniBatchCDP(on_unidentified="warn", on_disconnected="ignore"),
        KernelCDP(n_kernel_features=20, on_unidentified="warn", on_disconnected="ignore"),
        SparseCDP(on_unidentified="warn", on_disconnected="ignore"),
        CDP(tau="auto", standardize=True, missing="mean", on_unidentified="warn", on_disconnected="ignore"),
        DetourOutlierDetector(),
        DetourOutlierDetector(novelty=True),
    ],
    ids=lambda e: type(e).__name__,
)
def test_scikit_learn_checks_for_new_estimators(est):
    from sklearn.utils.estimator_checks import check_estimator

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = check_estimator(est, on_fail=None)
    failed = [r["check_name"] for r in results if r["status"] == "failed"]
    assert not failed, failed
