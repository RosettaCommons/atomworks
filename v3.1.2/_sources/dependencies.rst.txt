Dependencies and licenses
=========================

Install only the extras needed for your workflow. The base package supports
structure I/O and chemistry without PyTorch, pandas, notebook kernels, or
database drivers. All extras extend the same AtomWorks package.

.. list-table:: Installation choices
   :header-rows: 1
   :widths: 25 75

   * - Installation
     - Capability
   * - ``atomworks``
     - Structure parsing, writing, annotations, and RDKit chemistry
   * - ``atomworks[ml]``
     - PyTorch transforms, datasets, pandas/PyArrow tables, and Numba MSA processing
   * - ``atomworks[cli]``
     - ``aw`` and ``atomworks`` commands; add ``ml`` for ML preprocessing commands
   * - ``atomworks[ase]``
     - ASE ``Atoms`` conversion and file formats
   * - ``atomworks[ml,ase-db]``
     - ASE database datasets, including LMDB and SQL backend dependencies
   * - ``atomworks[viz]``
     - py3Dmol and the PyMOL remote client; the PyMOL application is separate
   * - ``atomworks[notebooks]``
     - Molecular viewers and a Jupyter kernel
   * - ``atomworks[dev]``
     - ML, CLI, test/lint tools, and py3Dmol for visualization tests
   * - ``atomworks[docs]``
     - Sphinx, API/CLI documentation dependencies, and example rendering
   * - ``atomworks[s3]``, ``atomworks[hf]``
     - S3 access or Hugging Face access
   * - ``atomworks[posebusters]``, ``atomworks[catcif]``
     - Structure validation or concatenated CIF archives

For development with notebooks, install ``atomworks[dev,notebooks]``.
For the full documented API build, install ``atomworks[docs,ase]``.
For raw ``LmdbDataset`` files without ASE, install ``atomworks[ml]`` and ``lmdb``.

The developer extra pins Ruff 0.8.3 to retain the established development
formatting standard. Ruff is MIT-licensed. Its older license file includes
an ambiguous GPL attribution; the upstream
`licensing clarification <https://github.com/astral-sh/ruff/pull/20222>`_
distinguishes independently implemented rule compatibility from reused
source code.

Why some dependencies remain required
-------------------------------------

NumPy, SciPy, Biotite, RDKit, NetworkX, jaxtyping, and Zstandard are used by
the core parser, chemistry, annotations, graph operations, or compression.
Biotite is pinned to 2.0.0 because AtomWorks patches version-specific internals.
Biotite itself requires ``biotraj``; removing that dependency would require a
supported upstream packaging change, not simply omitting it from an install.

Some requirements also set security minimums for transitive packages. These
include Pillow, requests, urllib3, idna, and certifi. Removing those declarations
would not eliminate the packages from the resolved environment, and would
allow older versions. The same principle applies to Pygments in CLI/docs,
Tornado in notebooks, and cryptography in ASE database backends.

License scope
-------------

AtomWorks is distributed under BSD-3-Clause. Its vendored xyz2mol code is MIT
licensed and its vendored Dimorphite-DL code is Apache-2.0 licensed; their
license files are included in the package.

Open Babel and ``openbabel-wheel`` are absent from the 3.1.1 package and its
declared extras. RDKit provides the supported chemistry implementation.
Migration notes and original scientific provenance can still mention the
removed backend; those references do not install or execute it.

The dependency stack is **not exclusively permissively licensed**:

* ``biotraj`` is LGPL-2.1-or-later and is required by Biotite.
* The optional ASE and ASE database backends are LGPL-2.1-or-later.
  The database extra also installs psycopg2 under LGPL with its linking exception.
* NumPy and SciPy binary wheels can bundle GCC runtime libraries under
  GPL-3.0-or-later with the GCC Runtime Library Exception. SciPy wheels can
  also include LGPL ``libquadmath``. Contents depend on platform and wheel.
* certifi uses MPL-2.0. Other bundled components and optional packages retain
  their own license and attribution requirements.

These cases are distinct from an unexcepted GPL/AGPL library dependency.
Top-level package metadata is not sufficient to audit a binary environment:
inspect the installed wheel's license files and bundled libraries as well.
For example, Docutils metadata mentions GPL for an Emacs helper that is not
included in the audited wheel; its Python math renderer was relicensed under BSD.

Optional external programs
--------------------------

Local MSA generation and filtering can invoke separately installed executables.
`HH-suite <https://github.com/soedinglab/hh-suite/blob/master/LICENSE>`_ is
GPL-3.0 licensed; current
`MMseqs2 <https://github.com/soedinglab/MMseqs2/blob/master/LICENSE.md>`_ is MIT
licensed. Check the license of the exact version you install. AtomWorks does
not include these executables in its wheel or install them through its extras.
Environments that exclude GPL software must avoid local HH-suite tools and
use a suitable alternative, precomputed MSAs, or an appropriate remote service.
Other external programs, including DSSP, HBPLUS, and X3DNA, have their own terms.

For a reproducible audit, record Python/platform, the selected extras, resolved
versions, and wheel hashes. Recheck licenses when upgrading dependencies or
using a different binary distribution; an audit of one resolution does not
cover every future version allowed by the dependency ranges.
