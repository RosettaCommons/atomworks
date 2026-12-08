Release notes
=============

AtomWorks 3.1.2
-------------------

The ``dev`` extra restores Ruff 0.8.3 and its established source formatting.
Executable Python syntax is unchanged. The Open Babel removal, chemistry
fixes, and installation changes described below remain in effect.

AtomWorks 3.1.1
-------------------

This release uses RDKit for chemistry and preserves stable phosphorus
stereocenters in annotations and AF3 features. Python 3.12 or newer and
``biotite==2.0.0`` remain required.

Chemistry and API migration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open Babel is no longer an install dependency or supported backend. The
``openbabel`` extra and ``atomworks.ml.transforms.openbabel_utils`` module are
removed. Code importing that module must migrate to the RDKit APIs below.
Existing ``backend="rdkit"`` calls to the SMILES and SDF inference helpers
continue to work.

.. list-table:: Replacements for removed utilities
   :header-rows: 1
   :widths: 40 60

   * - Operation
     - RDKit API
   * - AtomArray conversion and SMILES parsing
     - ``atom_array_to_rdkit``, ``atom_array_from_rdkit``, and ``smiles_to_rdkit``
       in :mod:`atomworks.io.tools.rdkit`
   * - Chirality and stereochemistry
     - ``get_chiral_centers``, ``get_stereochemistry``, and ``GetRDKitChiralCenters``
       in :mod:`atomworks.ml.transforms.rdkit_utils`
   * - Molecule creation transform
     - ``AddRDKitMoleculesForAtomizedMolecules`` in
       :mod:`atomworks.ml.transforms.rdkit_utils`
   * - Molecular automorphisms
     - ``find_automorphisms_with_rdkit`` in
       :mod:`atomworks.ml.transforms.rdkit_utils`

These APIs use RDKit molecule objects and their own return schemas; they are
not drop-in aliases for the removed utilities. See :doc:`io/tools/rdkit` and
:doc:`ml/transforms` before migrating direct calls.

The chirality correction retains ester-substituted phosphorus centers such
as sofosbuvir's WG6/P10. Phosphate and dithiophosphate centers with equivalent
terminal oxygen or sulfur atoms remain excluded, including metal-bound
phosphates. NAP retains eight stable carbon stereocenters. This is an
intentional feature change for affected ligands; reprocess externally saved
features if they were generated with the old assignments. Parser caches
include the AtomWorks version and therefore use new entries after upgrading.

Installation changes
~~~~~~~~~~~~~~~~~~~~

* ``atomworks[ase]`` installs ASE conversion support. Install
  ``atomworks[ml,ase-db]`` for ``AseDBDataset`` and ``.aselmdb`` files.
* ``atomworks[dev]`` installs ML, CLI, test, and lint dependencies. Add
  ``notebooks`` for a Jupyter kernel and molecular viewers, or ``viz`` for
  viewers alone. For example: ``pip install "atomworks[dev,notebooks]"``.
* Build the documentation with ``pip install -e ".[docs,ase]"`` followed by
  ``make -C docs html``. There is no separate documentation requirements file.

All extras extend the same package. Security minimums remain in place, even
when a package is also required transitively. See :doc:`dependencies` for
license scope and optional external programs.
