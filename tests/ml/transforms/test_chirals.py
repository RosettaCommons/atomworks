import biotite.structure as struc
import pytest

from atomworks.io.tools.rdkit import atom_array_to_rdkit, smiles_to_rdkit
from atomworks.ml.transforms.af3_reference_molecule import GetAF3ReferenceMoleculeFeatures
from atomworks.ml.transforms.base import Compose
from atomworks.ml.transforms.chirals import (
    AddAF3ChiralFeatures,
)
from atomworks.ml.transforms.filters import RemoveHydrogens
from atomworks.ml.transforms.rdkit_utils import GetRDKitChiralCenters, get_chiral_centers
from atomworks.ml.utils.testing import cached_parse


def test_nap_stable_chiral_count():
    # NAP has eight stable carbon stereocenters; phosphate sites PA and PN are excluded.
    atom_array = cached_parse("5ocm")["atom_array"]
    nap = atom_array[(atom_array.res_name == "NAP") & (atom_array.chain_id == "G")]
    rdmol = atom_array_to_rdkit(nap, hydrogen_policy="remove")

    # From SMILES
    rdmol_smiles = smiles_to_rdkit(
        "c1cc(c[n+](c1)[C@H]2[C@@H]([C@@H]([C@H](O2)CO[P@@](=O)([O-])O[P@](=O)(O)OC[C@@H]3[C@H]([C@H]([C@@H](O3)n4cnc5c4ncnc5N)OP(=O)(O)O)O)O)O)C(=O)N"
    )
    for mol in (rdmol, rdmol_smiles):
        centers = get_chiral_centers(mol, tetrahedral_only=True)
        assert len(centers) == 8
        assert all(mol.GetAtomWithIdx(center["chiral_center_idx"]).GetAtomicNum() == 6 for center in centers)


TEST_CASES_RDKIT = [
    {"pdb_id": "5ocm", "expected_chiral_feats_shape": (1782, 5), "expected_positive_chirals": 1176},
    {"pdb_id": "6lyz", "expected_chiral_feats_shape": (390, 5), "expected_positive_chirals": 260},
]


@pytest.mark.parametrize("test_case", TEST_CASES_RDKIT)
def test_rdkit_chiral_featurization(test_case: dict):
    pdb_id = test_case["pdb_id"]
    data = cached_parse(pdb_id, hydrogen_policy="remove")

    pipe = Compose(
        [
            GetAF3ReferenceMoleculeFeatures(),
            GetRDKitChiralCenters(),
            AddAF3ChiralFeatures(),
        ],
        track_rng_state=False,
    )

    data = pipe(data)

    assert data["feats"]["chiral_feats"].shape == test_case["expected_chiral_feats_shape"]
    assert (data["feats"]["chiral_feats"][:, -1] > 0).sum() == test_case["expected_positive_chirals"]


def test_take_first_chiral_subordering():
    # EW6 is a small molecule with a chiral center bonded to four non-hydrogen atoms
    residue = struc.info.residue("EW6", allow_missing_coord=True)
    data = {"atom_array": residue}
    pipe = Compose(
        [
            RemoveHydrogens(),
            GetAF3ReferenceMoleculeFeatures(),
            GetRDKitChiralCenters(),
            # Take only the first tetrahedral side (so all chiral centers should have the same number of features)
            AddAF3ChiralFeatures(take_first_chiral_subordering=True),
        ],
        track_rng_state=False,
    )
    data = pipe(data)

    assert data["feats"]["chiral_feats"].shape == (4, 5)


if __name__ == "__main__":
    pytest.main(["-v", __file__])
