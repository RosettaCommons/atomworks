import biotite.structure as struc
import numpy as np
import pytest
import torch
from rdkit import Chem

from atomworks.io.tools.rdkit import (
    atom_array_to_rdkit,
    smiles_to_rdkit,
)
from atomworks.ml.transforms.rdkit_utils import (
    find_automorphisms_with_rdkit,
)
from atomworks.ml.transforms.symmetry import apply_automorphs

TEST_CASES = [
    {
        "smiles": "c1ccccc1",
        "expected_automorphisms": 12,
    },
    {
        "smiles": "c1c(O)cccc1(O)",
        "expected_automorphisms": 2,
    },
    {
        "smiles": "COCO",
        "expected_automorphisms": 1,
    },
    {
        # fullerene C60
        "smiles": "c12c3c4c5c1c1c6c7c2c2c8c3c3c9c4c4c%10c5c5c1c1c6c6c%11c7c2c2c7c8c3c3c8c9c4c4c9c%10c5c5c1c1c6c6c%11c2c2c7c3c3c8c4c4c9c5c1c1c6c2c3c41",
        "expected_automorphisms": 120,
    },
]


@pytest.mark.parametrize("case", TEST_CASES)
def test_find_automorphisms(case):
    smiles = case["smiles"]
    expected = case["expected_automorphisms"]
    mol = smiles_to_rdkit(smiles, generate_conformers=False)
    automorphisms = find_automorphisms_with_rdkit(mol)
    assert len(automorphisms) == expected, f"Failed for SMILES: {smiles}"


@pytest.mark.parametrize("case", TEST_CASES)
def test_create_automorph_permutations(case):
    smiles = case["smiles"]
    mol = smiles_to_rdkit(smiles, generate_conformers=False)
    automorphisms = torch.as_tensor(find_automorphisms_with_rdkit(mol))
    assert automorphisms.shape == (len(automorphisms), mol.GetNumAtoms(), 2)

    # Coord-like data (1 extra dim)
    data = torch.arange(mol.GetNumAtoms()).view(-1, 1).repeat(1, 3)
    data_automorphs = apply_automorphs(data, automorphisms)
    assert data_automorphs.shape == (len(automorphisms), mol.GetNumAtoms(), 3)
    for automorph, data_automorph in zip(automorphisms, data_automorphs, strict=False):
        assert automorph.shape == (mol.GetNumAtoms(), 2)
        assert data_automorph.shape == (mol.GetNumAtoms(), 3)
        assert torch.equal(data_automorph, automorph[:, 1].unsqueeze(-1).expand(mol.GetNumAtoms(), 3))

    # Mask-like data (no extra dim)
    data = torch.arange(mol.GetNumAtoms())
    data_automorphs = apply_automorphs(data, automorphisms)
    assert data_automorphs.shape == (len(automorphisms), mol.GetNumAtoms())
    for automorph, data_automorph in zip(automorphisms, data_automorphs, strict=False):
        assert automorph.shape == (mol.GetNumAtoms(), 2)
        assert data_automorph.shape == (mol.GetNumAtoms(),)
        assert torch.allclose(data_automorph, automorph[:, 1])


@pytest.mark.parametrize("case", TEST_CASES)
def manual_test_create_automorph(case):
    mol = smiles_to_rdkit("c1c(O)cccc1(O)", generate_conformers=False)
    automorphisms = torch.as_tensor(find_automorphisms_with_rdkit(mol))

    assert torch.equal(
        automorphisms,
        torch.tensor(
            [
                [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6], [7, 7]],
                [[0, 0], [1, 6], [2, 7], [3, 5], [4, 4], [5, 3], [6, 1], [7, 2]],
            ]
        ),
    )

    data = torch.arange(8).view(-1, 1).repeat(1, 3)
    data_automorphs = apply_automorphs(data, automorphisms)

    assert torch.equal(
        data_automorphs,
        torch.tensor(
            [
                [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5], [6, 6, 6], [7, 7, 7]],
                [[0, 0, 0], [6, 6, 6], [7, 7, 7], [5, 5, 5], [4, 4, 4], [3, 3, 3], [1, 1, 1], [2, 2, 2]],
            ]
        ),
    )


@pytest.mark.parametrize(
    ("res_name", "expected_automorphisms"),
    [
        ("ALA", 1),
        ("GLY", 1),
        ("PRO", 1),
        ("VAL", 2),
        ("TYR", 2),
        ("PHE", 2),
        ("R2R", 1000),
        ("BUF", 1),
        ("NAG", 1),
        ("17F", 1),
        ("1I6", 4),
    ],
)
def test_find_automorphisms_from_ccd(res_name: str, expected_automorphisms: int):
    template = struc.info.residue(res_name)
    heavy = template[template.element != "H"]

    mol = atom_array_to_rdkit(heavy, hydrogen_policy="remove")
    autos_heavy = find_automorphisms_with_rdkit(mol)
    autos_full = find_automorphisms_with_rdkit(atom_array_to_rdkit(template, hydrogen_policy="remove"))

    assert np.array_equal(autos_heavy, autos_full)
    n_atoms = len(heavy)
    assert autos_heavy.shape == (expected_automorphisms, n_atoms, 2)
    assert len(np.unique(autos_heavy[:, :, 1], axis=0)) == expected_automorphisms
    identity = np.arange(n_atoms)
    bonds = Chem.GetAdjacencyMatrix(mol, useBO=True)
    charges = np.array([atom.GetFormalCharge() for atom in mol.GetAtoms()])
    for perm in autos_heavy:
        assert np.array_equal(perm[:, 0], identity)
        assert np.array_equal(np.sort(perm[:, 1]), identity)
        assert np.array_equal(heavy.element[perm[:, 1]], heavy.element)
        assert np.array_equal(charges[perm[:, 1]], charges)
        assert np.array_equal(bonds[np.ix_(perm[:, 1], perm[:, 1])], bonds)
    if expected_automorphisms < 1000:
        assert any(np.array_equal(perm[:, 1], identity) for perm in autos_heavy)


if __name__ == "__main__":
    pytest.main([__file__])
