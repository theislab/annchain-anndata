"""AnnData as an annchain type: its fields are :mod:`anndata.acc` accessors, selected without copying arrays.

A plan names a field by its JSON list (``["obsm", "pca"]``, ``["layers", null]`` for X, ``["obsm"]`` for every obsm
field); a step gets its accessor (``A.obsm["pca"]``, ``A.X``, ``A.obsm``).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain_core import register_type
from annchain_core.fields.utils import field_is_under_any, format_field
from anndata.acc import A, AdRef, DFAcc, MapAcc, RefAcc
from fast_array_utils import types as fau

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."

ARRAY_ENCODINGS = ("array", "csr_matrix", "csc_matrix")
"""The encodings of arrays: what a load can read lazy or backed."""
ARRAY_SLOTS = SLOTS[2:-1]
WHOLE = {getattr(A, slot): (slot,) for slot in SLOTS}
"""A whole slot's accessor and its path: ``A.obsm`` is ``("obsm",)``, every obsm field."""


def checked(field: list | tuple) -> tuple:
    """``field``, a JSON list, as a tuple path; raise unless it is ``[slot]`` or ``[slot, key]``."""
    field = tuple(field)
    if (
        not 1 <= len(field) <= 2
        or field[0] not in SLOTS
        or (len(field) == 2 and field != ("layers", None) and not (isinstance(field[1], str) and field[1]))
    ):
        raise ValueError(
            f"not an AnnData field: {list(field)}; [slot, key], slot one of {SLOTS}, key a name or null for X"
        )
    return field


def path(field: AdRef | RefAcc | MapAcc) -> tuple:
    """The tuple path of an accessor: ``A.obsm["pca"]`` is ``("obsm", "pca")``, ``A.X`` is ``("layers", None)``."""
    if isinstance(field, MapAcc | DFAcc) and field in WHOLE:
        return WHOLE[field]
    try:
        json = A.to_json(field)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"not an AnnData field: {field!r}") from None
    if json[0] == "uns" and len(json) == 2 and isinstance(json[1], list):  # A.uns["k"] is [uns, [k]]
        json = ["uns", *json[1]]
    return checked(json)


def accessor(field: tuple) -> AdRef | RefAcc | MapAcc:
    """The accessor of a tuple path: ``("obsm", "pca")`` is ``A.obsm["pca"]``, ``("obsm",)`` is ``A.obsm``."""
    if field == ("layers", None):
        return A.X
    return getattr(A, field[0])[field[1]] if len(field) == 2 else getattr(A, field[0])


def is_backed(x: Any) -> bool:
    """Whether ``x`` is an array left on disk: a zarr array or an AnnData sparse dataset."""
    return isinstance(x, fau.ZarrArray | fau.CSDataset)


def kind(x: Any) -> str:
    """What ``x`` is, for a message: a dask array and a zarr array are both called ``Array``."""
    if isinstance(x, fau.DaskArray):
        return f"lazy, a dask array of {type(x._meta).__name__} blocks"
    return f"backed, a {type(x).__name__}" if is_backed(x) else f"a {type(x).__name__}"


def in_memory(x: object, name: str, field: AdRef | RefAcc) -> np.ndarray | fau.CSBase:
    """``x``, the element of parameter ``name``, ``field``, if it is a numpy array or a SciPy sparse matrix; else raise."""
    if not isinstance(x, np.ndarray | fau.CSBase):
        raise TypeError(
            f"{name} {format_field(path(field))} is {kind(x)}; this step takes it in memory "
            "(read it with anndata:add_materialized)"
        )
    return x


def check_positive_int(name: str, value: Any) -> None:
    """Raise unless ``value``, parameter ``name``, is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value <= 0:
        raise ValueError(f"{name} is a positive integer, got {value!r}")


def field_in(name: str, field: AdRef | RefAcc | MapAcc | None, slots: tuple[str, ...] = SLOTS) -> None:
    """Raise unless ``field``, parameter ``name``, if given, is one field, ``[slot, key]``, of one of ``slots``."""
    if field is not None and (len(p := path(field)) != 2 or p[0] not in slots):
        of = "" if slots == SLOTS else f" of {' or '.join(slots)}"
        raise ValueError(f"{name} is one field{of}, [slot, key]; got {list(p)}")


def check_out_fits_use(use: AdRef | RefAcc, out: AdRef | RefAcc) -> None:
    """Raise unless a result of the shape of ``use`` fits where ``out`` is."""
    use_path, out_path = path(use), path(out)
    fits = {"obsm": ("layers", "obsm", "obsp"), "varm": ("varm", "varp")}.get(out_path[0], (out_path[0],))
    if use_path[0] not in fits:
        raise ValueError(f"out in {out_path[0]} needs use in {' or '.join(fits)}, so it fits; got {list(use_path)}")


def mask(adata: ad.AnnData, field: AdRef) -> np.ndarray:
    """A boolean field as a numpy array; anything else is refused rather than cast."""
    values = np.asarray(adata[field])
    if values.dtype != bool:
        raise TypeError(
            f"{format_field(path(field))} is a mask, so boolean; it is {values.dtype} (make one with anndata:add_mask)"
        )
    return values


def _read_only(value: Any) -> Any:
    """``value`` shared, not copied: an array read-only, a frame by copy-on-write, a dict or list rebuilt around it.

    Under pandas' copy-on-write a step's change to a shared frame copies what it changes and stays its own. A dict or
    list is a new one holding its contents shared the same way, so adding to it or replacing an entry stays the
    step's own too.
    """
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    elif isinstance(value, fau.CSBase):
        shared = copy.copy(value)  # the same arrays, index dtypes included, and the same cached flags
        shared.data, shared.indices, shared.indptr = (_read_only(a) for a in (value.data, value.indices, value.indptr))
        value = shared
    elif isinstance(value, pd.DataFrame | pd.Series):
        value = value.copy(deep=False)
    elif isinstance(value, dict):
        value = {k: _read_only(v) for k, v in value.items()}
    elif isinstance(value, list):
        value = [_read_only(v) for v in value]
    return value


class AnnDataFieldHandler:
    """The :class:`annchain_core.fields.FieldHandler` of AnnData: steps get :mod:`anndata.acc` accessors."""

    field_types = (AdRef, RefAcc, MapAcc)

    def parse(self, field: Any) -> AdRef | RefAcc | MapAcc:
        if isinstance(field, self.field_types):
            path(field)  # refuses what is not a field or a slot, such as A.obsm["pca"][:, 0]
            return field
        if not isinstance(field, list | tuple):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X, or A.X; got {field!r}")
        return accessor(checked(field))

    def path(self, field: AdRef | RefAcc | MapAcc) -> tuple:
        return path(field)

    def fields(self, adata: ad.AnnData) -> dict[tuple, Any]:
        out: dict[tuple, Any] = {
            (df, c): getattr(adata, df)[c] for df in ("obs", "var") for c in getattr(adata, df).columns
        }
        for slot in SLOTS[2:]:
            out |= {(slot, k): v for k, v in getattr(adata, slot).items()}
        return out

    def select(self, adata: ad.AnnData, fields: Iterable[tuple] | None) -> ad.AnnData:
        if fields is None and adata.raw is not None:
            raise ValueError(RAW_ERROR)
        wanted = lambda f: fields is None or field_is_under_any(f, fields)
        fields = None if fields is None else list(fields)

        def frame(df: str) -> pd.DataFrame:  # columns at once: one by one fragments a wide frame; shared, as above
            return getattr(adata, df)[[c for c in getattr(adata, df).columns if wanted((df, c))]]

        out = ad.AnnData(obs=frame("obs"), var=frame("var"))
        for f, value in self.fields(adata).items():
            if f[0] not in ("obs", "var") and wanted(f):
                self.put(out, f, _read_only(value))
        return out

    def put(self, adata: ad.AnnData, field: tuple | AdRef | RefAcc, element: Any) -> None:
        adata[self.parse(field)] = element  # type: ignore[index]


HANDLER = AnnDataFieldHandler()
"""The one way to add a field to an AnnData."""
register_type(ad.AnnData, name="anndata:anndata", handler=HANDLER)
