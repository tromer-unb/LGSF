# LGSF — Lie-Group Structural Fingerprint

This repository contains the minimal code and data required to reproduce the structural similarity analysis presented in Figure 4 of the paper **“Lie-Group Structural Fingerprints for Symmetry-Aware Comparison of Crystalline Materials.”**

## Repository contents

```text
LGSF/
├── README.md
├── descriptor.py
├── descriptors_general_lie_symmetry.csv
├── similarity.py
└── structures/
    ├── 1_graphene_unit_cell.cif
    ├── 2_graphene_supercell.cif
    └── 3_graphene_supercell_vacancy.cif
```

- `descriptor.py`: extracts the Lie-Group Structural Fingerprint (LGSF) from CIF files.
- `descriptors_general_lie_symmetry.csv`: precomputed descriptor table for the three structures used in Figure 4.
- `similarity.py`: calculates the weighted pairwise similarity matrix and generates the similarity heatmap.
- `structures/`: contains the graphene unit cell, pristine graphene supercell, and vacancy-containing graphene supercell used in Figure 4.

## Method overview

The LGSF combines conventional crystallographic quantities with numerical features obtained from crystallographic symmetry operations, including:

- lattice parameters, angles, volume, and site density;
- space-group number;
- numbers of proper and improper symmetry operations;
- traces and determinants of symmetry-operation matrices;
- fractional translation norms;
- SO(3) rotation angles;
- Lie-algebra norms;
- eigenvalue statistics;
- normalized angle, trace, and determinant histograms.

For the Figure 4 comparison, the structures are processed in canonical mode using primitive-cell parsing. Pairwise similarity is calculated from a weighted normalized L1 distance in descriptor space.

## Requirements

- Python 3
- NumPy
- pandas
- Matplotlib
- pymatgen
- spglib

Install the required packages with:

```bash
pip install numpy pandas matplotlib pymatgen spglib
```

## Reproducing the descriptor table

Place the three CIF files inside the `structures/` directory.

In `descriptor.py`, keep:

```python
STRUCTURES_DIR = "structures"
OUTPUT_CSV = "descriptors_general_lie_symmetry.csv"
PRIMITIVE = True
```

Then run:

```bash
python descriptor.py
```

This command creates:

```text
descriptors_general_lie_symmetry.csv
```

The CSV already included in this repository is the precomputed output for the three Figure 4 structures.

## Reproducing the similarity analysis

Run:

```bash
python similarity.py
```

The script reads:

```text
descriptors_general_lie_symmetry.csv
```

and creates the directory:

```text
similarity_results/
```

with the following generated files:

```text
pairwise_similarity_matrix.csv
pairwise_similarity_long.csv
similarity_heatmap.svg
similarity_heatmap.png
```

## Figure 4 systems

The comparison includes:

1. a graphene unit cell;
2. an equivalent pristine graphene supercell;
3. a vacancy-containing graphene supercell.

Under the preprocessing and normalization used in the paper, the unit cell and pristine supercell receive identical canonical LGSF representations, while the vacancy-containing structure is distinguished by the descriptor.

## Important note

The reported similarity values depend on the selected structures, descriptor components, primitive-cell preprocessing, feature normalization, and feature weights. A similarity of 100% indicates identical normalized LGSF vectors under this workflow; it is not, by itself, a general proof of crystallographic equivalence.

## Citation

If you use this code, please cite:

> Raphael Matozo Tromer, Alysson Martins Almeida Silva, Santosh K. Tiwari, and Luiz Antonio Ribeiro Junior.  
> *Lie-Group Structural Fingerprints for Symmetry-Aware Comparison of Crystalline Materials.*

Publication details and DOI will be added when available.

## License

MIT Licence
