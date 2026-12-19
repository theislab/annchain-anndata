import itertools
import subprocess
import sys
from typing import Any

import anndata as ad
import dask.array as da
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr
from annchain_core import Chain, InputPaths, OutputPath, Plan, PlanError, step
from anndata.acc import AdRef
from zarrs import ZarrsCodecPipeline

from annchain import HANDLER, add_materialized, concat, select, select_fields, sort
from annchain import load as load_step
from annchain import write as write_step


def load(source="cells", **params):
    return {"step": "anndata:load", "inputs": {"source": source}, **params}


def write(target, fields, obj="adata"):
    return {
        "step": "anndata:write",
        "inputs": {"adata": obj},
        "target": str(target),
        "fields": fields,
    }


@step("tests:add_picked", reads={"adata": [["obs", "drug"]]}, writes={"adata": ["out"]})
def add_picked(adata: ad.AnnData, *, out: AdRef):
    """Whether each cell's drug is d0, as ``out``."""
    adata[out] = (adata.obs["drug"] == "d0").to_numpy()


def mask(out="picked", obj="adata"):
    return {"step": "tests:add_picked", "inputs": {"adata": obj}, "out": ["obs", out]}


READERS = itertools.count()


def reader():
    """A step reading X, recording what it got."""
    seen = []

    @step(f"tests:reads_x_{next(READERS)}", reads={"adata": [("layers", None)]})
    def reads_x(adata: ad.AnnData):
        seen.append(adata.X)

    return {"step": reads_x, "inputs": {"adata": "adata"}}, seen


def test_load_reads_only_the_fields_asked_for(base, adata):
    loaded = Plan(
        {"cells": InputPaths(base)}, [load(fields=[("layers", None), ["obs", "drug"]])], returns={"adata": None}
    ).run()["adata"]
    assert list(loaded.obs) == ["drug"] and loaded.obs_names.equals(adata.obs_names)
    np.testing.assert_array_equal(loaded.X.toarray(), adata.X.toarray())


def test_a_wide_obs_loads_without_fragmenting(adata, tmp_path):
    wide = pd.DataFrame({f"c{i}": np.full(adata.n_obs, i) for i in range(120)}, index=adata.obs_names)
    adata.obs = pd.concat([adata.obs, wide], axis=1)
    adata.write_zarr(path := tmp_path / "wide.zarr")
    assert list(
        Plan({"cells": InputPaths(path)}, [load(fields=[["obs"]])], returns={"adata": None}).run()["adata"].obs
    ) == list(adata.obs)


@pytest.mark.parametrize(
    ("mode", "cls"),
    [
        ({}, sp.csr_matrix),
        ({"lazy": [("layers", None)]}, da.Array),
        ({"backed": [("layers", None)]}, ad.abc.CSRDataset),
        ({"backed": [("layers", None)], "dense": True}, zarr.Array),
    ],
)
def test_each_field_is_read_eagerly_lazily_or_backed(base, mode, cls):
    if mode.pop("dense", False):
        a = ad.read_zarr(base)
        a.X = a.X.toarray()
        a.write_zarr(base := base.parent / "dense.zarr")
    read, seen = reader()
    Plan({"cells": InputPaths(base)}, [load(fields=[("layers", None)], **mode), read]).run()
    assert isinstance(seen[0], cls)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"fields": [["obs", "drug"]], "lazy": [["obs", "drug"]]},
            r"only arrays \(X, layers, obsm, varm, obsp, varp\) can be read lazy",
        ),
        (
            {"fields": [("layers", None)], "lazy": [["obsm"]]},
            "lazy names .* not among the fields loaded",
        ),
        (
            {"fields": [("layers", None)], "lazy": [("layers", None)], "backed": [("layers", None)]},
            "both lazy and backed",
        ),
        ({"lazy": [[]]}, r"not an AnnData field: \[\]"),
        ({"lazy": None}, r"lazy is a list of fields, got None"),
        ({"fields": [["obsm", "pca"]]}, r"reads \['\[obsm, pca\]'\] of 'cells', which no input"),
        ({"fields": ["X"]}, "fields are JSON lists"),
    ],
)
def test_impossible_loads_are_refused(base, params, message):
    with pytest.raises(PlanError, match=message):
        Plan({"cells": InputPaths(base)}, [load(**params)]).check()


def test_an_h5ad_is_read_into_memory_only(adata, tmp_path):
    adata.write_h5ad(path := tmp_path / "cells.h5ad")
    assert (
        Plan({"cells": InputPaths(path)}, [load(fields=[("layers", None)])], returns={"adata": None})
        .run()["adata"]
        .shape
        == adata.shape
    )
    with pytest.raises(
        ValueError,
        match=r"\[layers, null\] is encoded as csr_matrix in an h5ad file; only arrays in zarr stores can be read backed",
    ):
        Plan({"cells": InputPaths(path)}, [load(fields=[("layers", None)], backed=[("layers", None)])]).run()


@pytest.fixture
def store(base, tmp_path):
    """A store of the obs column ``picked``, beside ``base``."""
    steps = [load(fields=[["obs", "drug"]]), mask(), write(out := tmp_path / "picked.zarr", [["obs", "picked"]])]
    Plan({"cells": InputPaths(base)}, steps).run()
    return out


def test_a_written_store_is_read_after_its_base(base, store):
    assert set(ad.read_zarr(store).obs) == {"picked"}
    loaded = Plan(
        {"cells": InputPaths([base, store])},
        [load(fields=[["obs", "picked"], ("layers", None)])],
        returns={"adata": None},
    ).run()["adata"]
    assert loaded.obs["picked"].sum() == 20
    with pytest.raises(PlanError, match="is in both"):
        Plan({"cells": InputPaths([base, store, store])}, [load()]).check()


def test_a_store_gives_its_dataframes_columns_and_uns_to_the_base(base, adata, tmp_path):
    store = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    store.obsm["meta"] = pd.DataFrame({"x": np.arange(adata.n_obs)}, index=adata.obs_names)
    store.var["flag"] = np.arange(adata.n_vars) % 2 == 0
    store.uns["table"] = pd.DataFrame({"y": [1, 2, 3]}, index=["a", "b", "c"])
    store.write_zarr(path := tmp_path / "store.zarr")
    fields = [["obsm", "meta"], ["var", "flag"], ["uns", "table"], ["obs", "drug"]]
    loaded = Plan({"cells": InputPaths([base, path])}, [load(fields=fields)], returns={"adata": None}).run()["adata"]
    pd.testing.assert_index_equal(loaded.obs_names, adata.obs_names)
    pd.testing.assert_frame_equal(loaded.obsm["meta"], store.obsm["meta"])
    pd.testing.assert_series_equal(loaded.var["flag"], store.var["flag"])
    pd.testing.assert_frame_equal(loaded.uns["table"], store.uns["table"])  # not aligned to an axis: as written
    pd.testing.assert_series_equal(loaded.obs["drug"], ad.read_zarr(base).obs["drug"])  # as anndata reads it


def test_a_load_lists_a_store_once_to_check_and_once_to_run(base, store, monkeypatch):
    opened, open_group = [], zarr.open_group
    monkeypatch.setattr(zarr, "open_group", lambda path, **kw: opened.append(path) or open_group(path, **kw))
    Plan({"cells": InputPaths([base, store])}, [load(fields=[["obs", "picked"]])]).run()
    assert opened.count(store) == 3  # listed when checked and when run, then read


def test_a_store_combines_only_with_its_base(store, tmp_path, make):
    other = make()[:10].copy()
    other.write_zarr(other_base := tmp_path / "other.zarr")
    with pytest.raises(PlanError, match=r"picked.zarr has 220 obs and 6 var; its base .*other.zarr has 10 and 6"):
        Plan({"cells": InputPaths([other_base, store])}, [load()]).check()


def test_stores_are_checked_by_shape_only(store, tmp_path, make):
    make()[::-1].copy().write_zarr(reversed_base := tmp_path / "reversed.zarr")
    both = {"cells": InputPaths([reversed_base, store])}
    assert (
        Plan(both, [load(fields=[["obs", "picked"]])], returns={"adata": None}).run()["adata"].n_obs == 220
    )  # same shape: not refused
    with pytest.raises(PlanError, match=r"takes no parameter \['check_names'\]"):
        Plan(both, [load(fields=[["obs", "picked"]], check_names=True)]).check()


def test_a_chain_reads_what_an_earlier_plan_writes(base, tmp_path):
    store = tmp_path / "picked.zarr"
    chain = Chain(
        {
            "pick": {
                "inputs": {"cells": str(base)},
                "steps": [
                    load(fields=[["obs", "drug"]]),
                    mask(),
                    write(store, [["obs", "picked"]]),
                ],
            },
            "use": {
                "inputs": {"cells": [str(base), str(store)]},
                "steps": [
                    load(fields=[["obs", "picked"]]),
                    mask("again"),
                    write(tmp_path / "x.zarr", [["obs", "again"]]),
                ],
            },
        }
    )
    with pytest.raises(PlanError, match=r"plan 'use': step 2 .*reads \['\[obs, drug\]'\]"):
        chain.check()
    chain.plans["use"].steps[0].params["fields"] = [["obs", "picked"], ["obs", "drug"]]
    assert chain.run() == ["pick", "use"]


def test_a_whole_object_with_raw_is_refused(adata, tmp_path):
    adata.raw = adata
    adata.write_zarr(path := tmp_path / "raw.zarr")
    with pytest.raises(PlanError, match="AnnData.raw"):
        Plan({"cells": InputPaths(path)}, [load()]).check()


def test_a_lazy_field_is_written_as_it_is_computed(base, adata, tmp_path):
    Plan(
        {"cells": InputPaths(base)},
        [
            load(fields=[("layers", None)], lazy=[("layers", None)]),
            write(out := tmp_path / "out.zarr", [("layers", None)]),
        ],
    ).run()
    np.testing.assert_array_equal(ad.read_zarr(out).X.toarray(), adata.X.toarray())


@pytest.mark.parametrize(
    ("name", "write", "read"), [("cells.zarr", "write_zarr", ad.read_zarr), ("cells.h5ad", "write_h5ad", ad.read_h5ad)]
)
def test_a_load_names_the_index_as_anndata_does(adata, tmp_path, name, write, read):
    adata.obs.index.name = "cell"
    getattr(adata, write)(path := tmp_path / name)
    loaded, expected = load_step(InputPaths(path), fields=[("layers", None)]), read(path)
    assert [loaded.obs.index.name, loaded.var.index.name] == [expected.obs.index.name, expected.var.index.name]


@pytest.mark.parametrize(
    ("dense", "mode"),
    [(False, {}), (False, {"lazy": [("layers", None)]}), (False, {"backed": [("layers", None)]})]
    + [(True, {"lazy": [("layers", None)]}), (True, {"backed": [("layers", None)]})],
    ids=["memory", "lazy", "backed", "dense-lazy", "dense-backed"],
)
def test_a_materialized_field_is_a_writeable_copy_in_memory(adata, tmp_path, dense, mode):
    if dense:
        adata.X = adata.X.toarray()
    adata.write_zarr(path := tmp_path / "x.zarr")
    loaded = load_step(InputPaths(path), fields=[("layers", None)], **mode)
    add_materialized(loaded, use=("layers", None), out=["layers", "m"])
    m = loaded.layers["m"]
    (m.data if sp.issparse(m) else m)[...] *= 2
    np.testing.assert_array_equal(sp.csr_matrix(m).toarray(), sp.csr_matrix(adata.X).toarray() * 2)


def test_a_dense_backed_h5ad_layer_is_materialized(adata, tmp_path):
    with h5py.File(tmp_path / "x.h5", "w") as f:
        adata.layers["h"] = f.create_dataset("h", data=adata.X.toarray())
        add_materialized(adata, use=("layers", "h"), out=["layers", "m"])
    np.testing.assert_array_equal(adata.layers["m"], adata.X.toarray())


def test_select_fields_keeps_what_keep_names_but_drop_does_not(adata):
    adata.obsm["pca"] = np.zeros((adata.n_obs, 2))
    adata.obsm["umap"] = np.zeros((adata.n_obs, 2))
    out = select_fields(adata, keep=[("layers", None), ["obsm"]], drop=[["obsm", "umap"]])
    assert set(HANDLER.fields(out)) == {("layers", None), ("obsm", "pca")}
    assert list(out.obs_names) == list(adata.obs_names)
    assert np.shares_memory(out.obsm["pca"], adata.obsm["pca"])
    assert set(HANDLER.fields(select_fields(adata))) == set(HANDLER.fields(adata))


def test_select_fields_keeps_only_the_fields_kept(base):
    pick = {"step": "anndata:select_fields", "inputs": {"adata": "adata"}, "drop": [("layers", None)]}
    out = Plan({"cells": InputPaths(base)}, [load(), pick], returns={"selected": None}).run()["selected"]
    assert set(HANDLER.fields(out)) == {("obs", "drug"), ("var", "shared")}


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"keep": [["obs"]], "drop": [("layers", None)]}, r"drop names \['\[layers, null\]'\], which keep does not"),
        ({"drop": None}, r"drop is a list of fields, got None"),
    ],
)
def test_select_fields_refuses_to_drop_what_it_does_not_keep(base, params, message):
    pick = {"step": "anndata:select_fields", "inputs": {"adata": "adata"}, **params}
    with pytest.raises(PlanError, match=message):
        Plan({"cells": InputPaths(base)}, [load(), pick]).check()


def test_select_renames_then_reorders_by_the_new_names(adata):
    out = select(adata, axis="var", names=["m3", "CD41", "m1"], rename={"m0": "CD41", "m2": "x"})
    assert list(out.var_names) == ["m3", "CD41", "m1"]
    assert adata.n_vars == 6  # the input is untouched
    np.testing.assert_array_equal(out.X.toarray()[:, 1], adata.X.toarray()[:, 0])
    assert list(select(adata, axis="var", mask=["var", "shared"]).var_names) == [
        "m0",
        "m1",
        "m3",
        "m5",
    ]
    assert list(select(adata, axis="var", rename={"m0": "CD41"}).var_names) == ["CD41", *adata.var_names[1:]]


@pytest.mark.filterwarnings("ignore:Variable names are not unique")
def test_rename_keeps_names_that_already_repeat_and_refuses_new_repeats(adata):
    adata.var_names = ["m0", "m0", *adata.var_names[2:]]
    assert list(select(adata, axis="var", rename={"m2": "CD41"}).var_names[:3]) == ["m0", "m0", "CD41"]
    with pytest.raises(ValueError, match=r"rename makes var names repeat: \['m0'\]"):
        select(adata, axis="var", rename={"m2": "m0"})


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_a_mask_selects_by_position_when_names_repeat(adata):
    adata.obs_names = ["c"] * adata.n_obs
    adata.obs["first"] = np.arange(adata.n_obs) < 3
    assert select(adata, mask=["obs", "first"]).n_obs == 3


def test_a_step_cannot_change_what_it_read(adata):
    @step("tests:scale_in_place", reads={"adata": [("layers", None)]})
    def scale_in_place(adata: ad.AnnData):
        x: Any = adata.X
        x.data *= 2

    before = adata.X.copy()
    with pytest.raises(ValueError, match="read-only"):
        scale_in_place(adata)
    assert (adata.X != before).nnz == 0


def test_a_step_cannot_change_an_obs_column_it_read(adata):
    @step("tests:shift_in_place", reads={"adata": [("obs", "dose")]})
    def shift_in_place(adata: ad.AnnData):
        obs: Any = adata.obs
        obs.loc[adata.obs_names[0], "dose"] = -1.0

    adata.obs["dose"] = np.arange(adata.n_obs, dtype=float)
    with pytest.raises(ValueError, match="replaced"):
        shift_in_place(adata)
    assert adata.obs["dose"].iloc[0] == 0.0


def test_a_step_gets_the_obs_columns_it_reads_shared_not_copied(adata):
    adata.obs["dose"] = np.arange(adata.n_obs, dtype=float)
    given = HANDLER.select(adata, [("obs", "dose")])
    assert np.shares_memory(given.obs["dose"].to_numpy(), adata.obs["dose"].to_numpy())


def test_a_step_cannot_write_into_an_array_in_uns_it_read(adata):
    @step("tests:zero_in_place", reads={"adata": [("uns", "fit")]})
    def zero_in_place(adata: ad.AnnData):
        adata.uns["fit"]["mean"][:] = 0

    adata.uns["fit"] = {"mean": np.ones(3), "note": ["a"]}
    with pytest.raises(ValueError, match="read-only"):
        zero_in_place(adata)
    assert (adata.uns["fit"]["mean"] == 1).all()


def test_a_step_gets_what_is_in_uns_shared_not_copied(adata):
    frames = [pd.DataFrame({"x": np.arange(3.0)}), pd.DataFrame({"y": np.arange(3.0)})]
    adata.uns["frames"], adata.uns["fit"] = frames, {"mean": np.ones(3)}
    given = HANDLER.select(adata, [("uns", "frames"), ("uns", "fit")])
    assert given.uns["frames"] is not frames  # the step's own list
    assert np.shares_memory(given.uns["frames"][0]["x"].to_numpy(), frames[0]["x"].to_numpy())
    assert np.shares_memory(given.uns["fit"]["mean"], adata.uns["fit"]["mean"])


def test_concat_takes_a_dict_of_anndata(make):
    joined = concat({"a": make()[:30].copy(), "b": make()[30:50].copy()}, label="donor", index_unique="-")
    assert joined.obs["donor"].value_counts().to_dict() == {"a": 30, "b": 20}


def test_a_collection_reads_a_field_of_every_member(make):
    @step("tests:count_each", reads={"parts": [["obs", "x"]]})
    def count_each(parts: dict[str, ad.AnnData]): ...

    a = make()[:30].copy()
    a.obs["x"] = 1
    with pytest.raises(PlanError, match=r"reads \['\[obs, x\]'\] of 'parts\[b\]'"):
        count_each({"a": a, "b": make()[30:50].copy()})
    with pytest.raises(PlanError, match="'adata' is of type dict; the step takes anndata:anndata"):
        select({"a": a}, names=["c0"])


def test_sort_is_stable():
    adata = ad.AnnData(obs={"g": [2, 1, 2, 1]}, var={"v": [0]}, X=np.arange(4.0)[:, None])
    adata.obs_names = ["a", "b", "c", "d"]
    assert list(sort(adata, by=[["obs", "g"]]).obs_names) == ["b", "d", "a", "c"]


def test_concat_keeps_what_every_member_has(make):
    a, b = make()[:30].copy(), make()[30:50].copy()
    for m in (a, b):
        m.varm["loadings"] = np.arange(12.0).reshape(6, 2)
        m.uns["kept"] = "same"
    b.uns["dropped"] = "b only"
    joined = concat({"a": a, "b": b})
    assert list(joined.var["shared"]) == list(a.var["shared"])
    np.testing.assert_array_equal(joined.varm["loadings"], a.varm["loadings"])
    assert dict(joined.uns) == {"kept": "same"}


@pytest.mark.parametrize("name", ["out.h5ad", "out.h5"])
def test_a_write_to_an_h5ad_target_is_refused(base, tmp_path, name):
    with pytest.raises(PlanError, match="is a zarr store, not"):
        Plan(
            {"cells": InputPaths(base)}, [load(fields=[("layers", None)]), write(tmp_path / name, [("layers", None)])]
        ).check()


def test_concat_refuses_repeated_obs_names_unless_made_unique(make):
    parts = {"a": make()[:30].copy(), "b": make()[:30].copy()}
    with pytest.raises(ValueError, match=r"obs names repeat across parts, e.g. \['c0'.*index_unique"):
        concat(parts)
    assert concat(parts, index_unique="-").obs_names.is_unique


def test_concat_takes_in_memory_and_lazy_members_not_backed_ones(base):
    def part(**mode):
        return load_step(InputPaths(base), fields=[("layers", None)], **mode)

    lazy = {"a": part(lazy=[("layers", None)]), "b": part(lazy=[("layers", None)])}
    assert isinstance(concat(lazy, index_unique="-").X, da.Array)
    with pytest.raises(TypeError, match=r"\['\[a, layers, null\]'\] are backed"):
        concat({"a": part(backed=[("layers", None)]), "b": part()}, index_unique="-")
    frames = {"a": part(), "b": part()}
    for m in frames.values():
        m.obsm["df"] = pd.DataFrame({"x": range(m.n_obs)}, index=m.obs_names)
    assert concat(frames, index_unique="-").obsm["df"].shape == (440, 1)


def test_loading_and_writing_need_no_extra(tmp_path):
    code = f"""
import sys
sys.modules["scanpy"] = sys.modules["sklearn"] = sys.modules["squidpy"] = None
import anndata as ad, numpy as np, annchain
annchain.write(ad.AnnData(np.ones((2, 2))), target={str(tmp_path / "a.zarr")!r})
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_written_store_holds_only_what_anndata_writes(adata, tmp_path):
    write_step(adata, target=(store := tmp_path / "s.zarr"), fields=[("layers", None)])
    adata.write_zarr(plain := tmp_path / "plain.zarr")
    assert dict(zarr.open_group(store, mode="r").attrs) == dict(zarr.open_group(plain, mode="r").attrs)


def test_a_string_column_is_written_as_it_is(adata, tmp_path):
    write_step(adata, target=(store := tmp_path / "s.zarr"), fields=[["obs", "drug"]])
    assert ad.read_zarr(store).obs["drug"].tolist() == adata.obs["drug"].tolist()


def test_the_write_never_replaces_an_existing_path(adata, tmp_path):
    (store := tmp_path / "taken.zarr").mkdir()
    (store / "theirs").write_text("x")
    with pytest.raises(FileExistsError):
        write_step.fn(adata, target=OutputPath(store))
    assert [p.name for p in store.iterdir()] == ["theirs"]


def test_a_sort_with_a_mask_that_keeps_nothing_raises(adata):
    adata.obs["keep"] = False
    with pytest.raises(ValueError, match="nothing selected along obs"):
        sort(adata, by=[["obs", "drug"]], mask=["obs", "keep"])


def test_sort_with_a_mask_is_select_then_sort(adata):
    adata.obs["keep"] = np.arange(adata.n_obs) % 3 != 0
    expected = sort(select(adata, mask=["obs", "keep"]), by=[["obs", "drug"]])
    got = sort(adata, by=[["obs", "drug"]], mask=["obs", "keep"])
    assert (got.obs_names == expected.obs_names).all() and (got.X != expected.X).nnz == 0


def test_sort_of_no_cells_is_empty(adata):
    assert sort(adata[:0].copy(), by=[["obs", "drug"]]).n_obs == 0


@pytest.mark.parametrize(("target", "cls"), [(False, sp.csr_matrix), (True, ad.abc.CSRDataset)])
def test_a_sort_is_in_memory_or_backed_from_its_target(base, tmp_path, target, cls):
    read, seen = reader()
    sort_ = {"step": "anndata:sort", "inputs": {"adata": "adata"}, "by": [["obs", "drug"]]}
    sort_ |= {"target": str(tmp_path / "s.zarr")} if target else {}
    Plan(
        {"cells": InputPaths(base)}, [load(backed=[("layers", None)]), sort_, read | {"inputs": {"adata": "sorted"}}]
    ).run()
    assert isinstance(seen[0], cls)


@pytest.mark.parametrize(
    ("step", "params"),
    [
        ("anndata:add_mask", {"use": ["layers", None], "out": ["obs", "e"]}),
        ("anndata:sort", {"by": [["obs", "split"], ["obs", "sample"]], "target": "s.zarr"}),
    ],
)
def test_a_backed_csc_matrix_is_refused(tmp_path, make_tissue, step, params):
    adata = make_tissue()
    adata.X = adata.X.tocsc()
    adata.write_zarr(tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [["layers", None]]},
        {"step": step, "inputs": {"adata": "adata"}, **params},
    ]
    with pytest.raises(TypeError, match=r"\[layers, null\] is backed, a \w*CSCDataset"):
        Plan({"t": InputPaths(tmp_path / "t.zarr")}, steps).run()


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_a_backed_sparse_field_is_opened_under_zarrs_reading_nothing(tmp_path, make_tissue, reads, fmt):
    """Its arrays are opened at load, so a later step's reads go through zarrs whichever step reads it first."""
    adata = make_tissue()
    adata.X = adata.X.asformat(fmt)
    adata.write_zarr(store := tmp_path / "t.zarr")
    reads.clear()
    x = load_step(InputPaths(store), fields=[["layers", None]], backed=[["layers", None]]).X
    assert [n for p, n in reads if p in ("X/data", "X/indices")] == [0, 0]
    for part in (x._indices, x._data):  # anndata has no public accessor for them; indptr is a numpy array
        assert isinstance(part.async_array.codec_pipeline, ZarrsCodecPipeline)


def _chain(source: str, target=None, **load) -> list[dict]:
    """Drop empty cells, sort: in memory, or streamed into ``target`` in blocks of 4 KiB (many, the last one short)."""
    mask = {"use": ["layers", None], "out": ["obs", "expressed"], "block_rows": 97}
    return [
        {"step": "anndata:load", "inputs": {"source": source}, **load},
        {"step": "anndata:add_mask", "inputs": {"adata": "adata"}, **mask},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": [["obs", "split"], ["obs", "sample"]],
            "mask": ["obs", "expressed"],
            "target": target,
            "budget": "4 KiB",
        },
    ]


def test_a_sort_into_a_target_writes_what_the_in_memory_sort_makes(tmp_path, make_tissue, reads):
    adata = make_tissue()
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["meta"] = pd.DataFrame({"depth": np.arange(adata.n_obs)}, index=adata.obs_names)
    adata.varm["pca"] = np.arange(adata.n_vars * 2.0).reshape(-1, 2)
    adata.uns["note"] = "kept"
    adata.uns["features"] = np.arange(3.0)  # an array outside X, layers and obsm stays in memory
    adata.obsp["graph"] = sp.random(adata.n_obs, adata.n_obs, density=0.01, format="csr", random_state=0)
    adata.write_zarr(store := tmp_path / "t.zarr")
    memory = Plan({"t": InputPaths(store)}, _chain("t"), returns={"sorted": None}).run()["sorted"]
    target = tmp_path / "sorted.zarr"
    reads.clear()
    streamed = Plan(
        {"t": InputPaths(store)},
        _chain("t", str(target), backed=[["layers", None], ["layers", "counts"]]),
        returns={"sorted": None},
    ).run()["sorted"]
    assert isinstance(streamed.X, ad.abc.CSRDataset)
    for path in ("X/data", "layers/counts/data"):  # a block at a time, never all of it
        assert 0 < max(n for p, n in reads if p == path) < adata.X.nnz
    assert (streamed.obs_names == memory.obs_names).all()
    pd.testing.assert_frame_equal(streamed.obs, memory.obs, check_index_type=False)
    assert (streamed.X.to_memory() != memory.X).nnz == 0
    assert (streamed.layers["counts"].to_memory() != memory.layers["counts"]).nnz == 0
    np.testing.assert_array_equal(streamed.obsm["spatial"][...], memory.obsm["spatial"])
    np.testing.assert_array_equal(streamed.obsm["meta"]["depth"], memory.obsm["meta"]["depth"])
    np.testing.assert_array_equal(streamed.varm["pca"][...], adata.varm["pca"])
    assert streamed.uns["note"] == "kept"
    np.testing.assert_array_equal(streamed.uns["features"], adata.uns["features"])
    graph = streamed.obsp["graph"].to_memory()
    assert graph.nnz > 0 and (graph != memory.obsp["graph"]).nnz == 0
    keys = memory.obs["split"].astype(str) + "/" + memory.obs["sample"].astype(str)
    assert (keys != keys.shift()).sum() == keys.nunique()  # each (split, sample) is one run of rows
    assert memory.obs["expressed"].all() and memory.n_obs == (np.diff(adata.X.indptr) > 0).sum()


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ({"lazy": [["layers", None]]}, r"\[layers, null\] is lazy, a dask array"),
        ({"backed": [["obsp", "g"]]}, r"\[obsp, g\] is backed, a \w*CSRDataset"),
    ],
    ids=["lazy-X", "backed-obsp"],
)
def test_a_sort_into_a_target_refuses_lazy_fields_and_backed_obsp(tmp_path, make_tissue, mode, message):
    adata = make_tissue()
    adata.obsp["g"] = sp.random(adata.n_obs, adata.n_obs, density=0.01, format="csr", random_state=0)
    adata.write_zarr(store := tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, **mode},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": [["obs", "split"], ["obs", "sample"]],
            "target": str(tmp_path / "s.zarr"),
        },
    ]
    with pytest.raises(TypeError, match=message):
        Plan({"t": InputPaths(store)}, steps).run()
    assert not (tmp_path / "s.zarr").exists()


def test_a_sort_into_a_target_streams_a_dense_backed_array(tmp_path, make_tissue, reads):
    adata = make_tissue()
    adata.X = adata.X.toarray()
    adata.write_zarr(tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [["layers", None]]},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": [["obs", "split"], ["obs", "sample"]],
            "target": str(tmp_path / "s.zarr"),
            "budget": f"{97 * adata.n_vars * adata.X.dtype.itemsize} B",
        },
    ]
    reads.clear()
    streamed = Plan({"t": InputPaths(tmp_path / "t.zarr")}, steps, returns={"sorted": None}).run()["sorted"]
    assert max(n for p, n in reads if p == "X") == 97 * adata.n_vars  # blocks of 97 rows, as the budget allows
    expected = sort(adata, by=[["obs", "split"], ["obs", "sample"]])
    np.testing.assert_array_equal(streamed.X[...], expected.X)
    assert (streamed.obs_names == expected.obs_names).all()
