"""Stable phosphorus stereochemistry must reach annotations and model features."""

import biotite.structure as struc
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from atomworks.ml.transforms.af3_reference_molecule import GetAF3ReferenceMoleculeFeatures
from atomworks.ml.transforms.base import Compose
from atomworks.ml.transforms.chirals import AddAF3ChiralFeatures
from atomworks.ml.transforms.filters import RemoveHydrogens
from atomworks.ml.transforms.rdkit_utils import GetRDKitChiralCenters, get_chiral_centers
from atomworks.ml.utils.annotator import ensure_annotations


@pytest.mark.parametrize("explicit_hydrogens", [True, False])
@pytest.mark.parametrize("reorder_atoms", [True, False])
@pytest.mark.parametrize(
    ("ccd_code", "expected_centers"),
    [
        ("WG6", {"C02": "S", "C14": "R", "C15": "R", "C16": "R", "C17": "R", "P10": "S"}),
        ("NAP", {"C1B": "R", "C2B": "R", "C3B": "R", "C4B": "R", "C1D": "R", "C2D": "R", "C3D": "S", "C4D": "R"}),
        ("C2S", {"C1'": "R", "C3'": "S", "C4'": "R"}),  # Equivalent terminal sulfurs exclude P.
    ],
)
def test_phosphorus_chirality_reaches_model_features(ccd_code, expected_centers, explicit_hydrogens, reorder_atoms):
    atoms = struc.info.residue(ccd_code)
    if not explicit_hydrogens:
        atoms = atoms[atoms.element != "H"]
    if reorder_atoms:
        atoms = atoms[::-1]

    ensure_annotations(atoms, "chiral_type")
    assert set(atoms.atom_name[atoms.chiral_type != 0]) == expected_centers.keys()

    pipeline = Compose(
        [RemoveHydrogens(), GetAF3ReferenceMoleculeFeatures(), GetRDKitChiralCenters(), AddAF3ChiralFeatures()],
        track_rng_state=False,
    )
    result = pipeline({"atom_array": atoms})
    mol = result["rdkit"][ccd_code]
    Chem.AssignCIPLabels(mol)
    centers = {
        center["chiral_center_atom_name"]: mol.GetAtomWithIdx(center["chiral_center_idx"]).GetProp("_CIPCode")
        for center in result["chiral_centers"][ccd_code]
    }
    assert centers == expected_centers

    atoms = result["atom_array"]
    indices = result["feats"]["chiral_centers"].numpy()
    assert set(atoms.atom_name[indices[:, 0]]) == expected_centers.keys()
    angles = struc.dihedral(*(atoms.coord[indices[:, i]] for i in range(4)))
    np.testing.assert_array_equal(np.sign(result["feats"]["chiral_center_dihedral_angles"].numpy()), np.sign(angles))


@pytest.mark.parametrize("smiles,expected", [("CO[P@](=S)(O)OCC", "R"), ("CO[P@@](=S)(O)OCC", "S")])
@pytest.mark.parametrize("explicit_hydrogens", [True, False])
def test_distinct_terminal_oxygen_and_sulfur_preserve_phosphorus_chirality(smiles, expected, explicit_hydrogens):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=9) == 0
    if not explicit_hydrogens:
        mol = Chem.RemoveHs(mol)

    [center] = get_chiral_centers(mol)
    Chem.AssignCIPLabels(mol)
    atom = mol.GetAtomWithIdx(center["chiral_center_idx"])
    assert atom.GetAtomicNum() == 15
    assert atom.GetProp("_CIPCode") == expected


def test_metal_coordination_does_not_make_phosphate_stereogenic():
    atoms = struc.info.residue("2I2")
    ensure_annotations(atoms, "chiral_type")
    assert not atoms.chiral_type[atoms.element == "P"].any()

    pipeline = Compose(
        [RemoveHydrogens(), GetAF3ReferenceMoleculeFeatures(), GetRDKitChiralCenters(), AddAF3ChiralFeatures()],
        track_rng_state=False,
    )
    result = pipeline({"atom_array": atoms})
    assert result["chiral_centers"]["2I2"] == []
    assert result["feats"]["chiral_centers"].shape == (0, 4)
