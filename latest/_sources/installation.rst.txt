Installation
============

AtomWorks can be installed in several ways, depending on your workflow and environment. Below are the recommended methods:

0. Prerequisites
-----------------

Before installing AtomWorks, ensure you have Python 3.12 or higher.

Choose the installation that fits your workflow:

1. Installing via pip (recommended)
-----------------------------------
This is the easiest way to get started with AtomWorks.

.. code-block:: bash

   pip install atomworks               # IO library
   pip install "atomworks[ml]"          # IO + ML library
   pip install "atomworks[ml,cli]"  # IO + ML + command-line tools

.. _optional-integrations:

.. dropdown:: Optional integrations and developer tools

   Add integrations only when needed: ``s3`` (S3 access), ``hf`` (Hugging Face),
   ``ase`` (ASE conversion), ``ase-db`` (ASE/LMDB datasets),
   ``posebusters`` (structure validation), or ``catcif`` (CIF archives).
   For example: ``pip install "atomworks[ml,s3]"``.

   Use ``atomworks[cli]`` for CLI tools without ML, ``atomworks[dev]`` for
   ML, CLI, visualization tests, and test/lint tools, or ``atomworks[docs]``
   for documentation tools. Install ``atomworks[viz]`` for molecular viewers,
   or ``atomworks[notebooks]`` for the viewers and a Jupyter kernel.
   Specialized integrations remain opt-in. See :doc:`dependencies` for the
   complete extras and license guide.

Development installation
------------------------
For development, use a virtual environment:

.. code-block:: bash

   git clone --branch production https://github.com/RosettaCommons/atomworks.git
   cd atomworks
   python -m venv .venv
   source .venv/bin/activate
   make install  # installs the dev extra


Running the test suite
----------------------

Public CI runs on GitHub-hosted machines using a versioned bundle containing the
shared fixtures and the PDB subset. To use the same inputs locally:

.. code-block:: bash

   mkdir -p tests/data
   curl --fail --location --retry 3 https://github.com/RosettaCommons/atomworks/releases/download/test-data-3.0.0/atomworks-test-data-3.0.0.tar.gz | tar --skip-old-files -xz -C tests/data
   pip install -e ".[dev,ase-db]"
   pytest tests -n 2 --dist=worksteal -m "not benchmark and not slow and not requires_digs and not requires_pymol_remote and not requires_x3dna"

The bundle includes its public-source provenance. Tests use Biotite's bundled CCD;
a full PDB/CCD mirror is not required. Infrastructure-dependent tests remain excluded.
Run the slow tests separately with one worker when needed to limit memory use.

Setting up PDB/CCD mirrors
--------------------------

For production use or training on the full PDB, you'll want complete mirrors rather than the test subset. See :doc:`mirrors` for detailed instructions on:

* Setting up a full PDB mirror (~100 GB)
* Setting up a CCD mirror (~2 GB)
* Configuring environment variables for production use

Building the documentation
--------------------------

The documentation dependencies are declared in ``pyproject.toml``:

.. code-block:: bash

   uv pip install -e ".[docs,ase]"
   make -C docs html

ASE is included here so autodoc can import the optional conversion API.
The build treats warnings as errors and executes the offline protonation example.

Migrating to AtomWorks 3.x
------------------------------

For changes and compatibility guidance, see the `short migration guide <migration/migration-short.html>`_ or the `detailed migration guide <migration/migration-long.html>`_.

For the 3.1.1 dependency and chemistry changes, see :doc:`release_notes`.
