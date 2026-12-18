from pathlib import Path

import numpy as np
import pytest
from biotite.structure import AtomArray

from atomworks.io import atom_array_to_file, parse
from atomworks.io.tools.inference import components_to_atom_array
from atomworks.io.transforms.atom_array import add_iid_annotations
from atomworks.io.utils.io_utils import CIFWriteConfig


@pytest.fixture
def chain() -> AtomArray:
    return components_to_atom_array([{"seq": "AAA", "chain_id": "A", "chain_type": "polypeptide(L)"}])


def test_default_cif_roundtrip(chain: AtomArray, tmp_path: Path):
    path = tmp_path / "chain.cif"
    atom_array_to_file(chain, path)

    restored = parse(path)["assemblies"]["1"][0]
    assert set(restored.chain_id) == {"A"}
    assert set(restored.chain_iid) == set(chain.chain_iid)


def test_cif_without_transformations(chain: AtomArray, tmp_path: Path):
    for name in ("transformation_id", "chain_iid", "pn_unit_iid", "molecule_iid"):
        chain.del_annotation(name)
    path = tmp_path / "plain.cif"
    atom_array_to_file(chain, path)

    restored = parse(path)["asym_unit"][0]
    assert "chain_iid" not in restored.get_annotation_categories()


def test_cif_roundtrip_preserves_chain_instances(chain: AtomArray, tmp_path: Path):
    copy = chain.copy()
    copy.transformation_id = np.full(copy.array_length(), "2")
    assembly = add_iid_annotations(chain + copy)
    path = tmp_path / "assembly.cif"
    atom_array_to_file(assembly, path, config=CIFWriteConfig(chain_disambiguation="transformation_id"))

    restored = parse(path)["assemblies"]["1"][0]
    assert set(restored.chain_iid) == {"A_1", "A_2"}
    for iid in ("A_1", "A_2"):
        instance = restored[restored.chain_iid == iid]
        assert instance.res_id[instance.atom_name == "CA"].tolist() == [1, 2, 3]
    i, j, _ = restored.bonds.as_array().T
    assert i.size > 0
    assert np.array_equal(restored.chain_iid[i], restored.chain_iid[j])
