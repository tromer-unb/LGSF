import os
import re
import glob
import warnings
import numpy as np
import pandas as pd

from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


# =============================================================================
# USER CONFIGURATION
# =============================================================================

# Folder containing the input CIF files.
STRUCTURES_DIR = "structures"

# Output file containing the numerical descriptors.
OUTPUT_CSV = "descriptors_general_lie_symmetry.csv"

# Output file containing structures that failed during processing.
ERRORS_CSV = "descriptor_errors.csv"

# -------------------------------------------------------------------------
# Primitive-cell control
# -------------------------------------------------------------------------
# primitive=True:
#     Recommended for canonical structure comparison.
#     Useful when you want the descriptor to identify equivalent structures
#     even if one CIF is written as a supercell and another as a primitive cell.
#
# primitive=False:
#     Recommended for defect/supercell studies.
#     Useful when you want to preserve the input supercell and detect symmetry
#     breaking caused by vacancies, substitutions, distortions, or ordered defects.
#
PRIMITIVE = True

# -------------------------------------------------------------------------
# Symmetry tolerance
# -------------------------------------------------------------------------
# symprec controls how strictly pymatgen identifies symmetry-equivalent sites.
#
# Smaller values:
#     More strict symmetry detection.
#     Useful for relaxed or high-precision structures.
#
# Larger values:
#     More tolerant symmetry detection.
#     Useful for slightly distorted or noisy structures.
#
# Suggested sensitivity tests:
#     1e-2, 1e-3, 1e-4
#
SYMPREC = 1e-3

# -------------------------------------------------------------------------
# Angle tolerance
# -------------------------------------------------------------------------
# Tolerance, in degrees, used by pymatgen when identifying lattice symmetries.
#
ANGLE_TOLERANCE = 5

# -------------------------------------------------------------------------
# Numerical tolerance used internally to classify proper/improper operations.
# -------------------------------------------------------------------------
TOL = 1e-8


# =============================================================================
# FILE NAME UTILITIES
# =============================================================================

def natural_numeric_sort_key(path):
    """
    Sort CIF files in a natural numerical order whenever possible.

    Examples
    --------
    1.cif, 2.cif, 10.cif

    If the filename is not purely numerical, the function tries to extract
    the first number from the name. If no number is found, the file is sorted
    alphabetically after the numerical cases.
    """
    filename = os.path.basename(path)
    name, _ = os.path.splitext(filename)

    if name.isdigit():
        return (0, int(name))

    numbers = re.findall(r"\d+", name)

    if numbers:
        return (1, int(numbers[0]), name)

    return (2, name)


def extract_numeric_file_index(path):
    """
    Extract a numerical index from the CIF filename.

    Examples
    --------
    1.cif           -> 1
    25.cif          -> 25
    graphene.cif    -> -1
    supercell_10.cif -> 10

    This numerical index is only an identifier. It should usually be removed
    before machine-learning training or distance-based similarity analysis.
    """
    filename = os.path.basename(path)
    name, _ = os.path.splitext(filename)

    if name.isdigit():
        return float(int(name))

    numbers = re.findall(r"\d+", name)

    if numbers:
        return float(int(numbers[0]))

    return -1.0


# =============================================================================
# LIE / SO(3) UTILITIES
# =============================================================================

def rotation_angle_from_trace(R):
    """
    Compute the rotation angle theta for a proper rotation matrix in SO(3).

    For a proper 3D rotation matrix R:

        trace(R) = 1 + 2 cos(theta)

    Therefore:

        theta = arccos((trace(R) - 1) / 2)

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix.

    Returns
    -------
    float
        Rotation angle in radians.
    """
    tr = np.trace(R)
    cos_theta = (tr - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    return float(np.arccos(cos_theta))


def lie_frobenius_norm_from_angle(theta):
    """
    Compute the Frobenius norm of the Lie algebra generator associated with
    a proper 3D rotation.

    For a rotation angle theta:

        ||A||_F = sqrt(2) * theta

    where A is the skew-symmetric generator in the Lie algebra so(3).

    Parameters
    ----------
    theta : float
        Rotation angle in radians.

    Returns
    -------
    float
        Frobenius norm of the Lie algebra generator.
    """
    return float(np.sqrt(2.0) * theta)


# =============================================================================
# NUMERICAL SUMMARY UTILITIES
# =============================================================================

def summarize_array(values):
    """
    Compute fixed numerical statistics for a list of values.

    NaN values are ignored.

    Returned statistics
    -------------------
    mean
    std
    min
    max
    unique_count

    The unique count is computed after rounding values to 8 decimal places,
    which improves robustness against small floating-point noise.
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "unique_count": 0.0,
        }

    rounded_values = np.round(values, 8)

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "unique_count": float(len(np.unique(rounded_values))),
    }


def fixed_histogram(values, bins, normalize=True):
    """
    Compute a fixed-size histogram.

    This is useful for machine learning because every structure receives
    the same number of histogram features.

    Parameters
    ----------
    values : list or array-like
        Numerical values to be histogrammed.

    bins : array-like
        Fixed bin edges.

    normalize : bool
        If True, the histogram is normalized so that the sum is 1.

    Returns
    -------
    np.ndarray
        Histogram values.
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    hist, _ = np.histogram(values, bins=bins)
    hist = hist.astype(float)

    if normalize and hist.sum() > 0:
        hist = hist / hist.sum()

    return hist


# =============================================================================
# SYMMETRY OPERATION FEATURES
# =============================================================================

def extract_symmetry_features(op, tol=1e-8):
    """
    Extract numerical features from one crystallographic symmetry operation.

    A symmetry operation has the form:

        x -> R x + t

    where:

        R is the rotational or roto-reflective part;
        t is the fractional translation vector.

    This function extracts matrix invariants and Lie/SO(3)-based quantities.

    Parameters
    ----------
    op : pymatgen symmetry operation
        Symmetry operation returned by SpacegroupAnalyzer.

    tol : float
        Numerical tolerance used to classify proper operations.

    Returns
    -------
    dict
        Numerical features for this symmetry operation.
    """
    R = np.array(op.rotation_matrix, dtype=float)
    t = np.array(op.translation_vector, dtype=float)

    tr = float(np.trace(R))
    det = float(np.linalg.det(R))
    t_norm = float(np.linalg.norm(t))

    eigvals = np.linalg.eigvals(R)
    eig_real_mean = float(np.mean(np.real(eigvals)))
    eig_imag_abs_mean = float(np.mean(np.abs(np.imag(eigvals))))

    # Proper operations have det(R) > 0.
    # Improper operations include reflections, inversions, rotoinversions, etc.
    is_proper = det > 0.0 + tol

    if is_proper:
        angle = rotation_angle_from_trace(R)
        lie_norm = lie_frobenius_norm_from_angle(angle)
    else:
        angle = np.nan
        lie_norm = np.nan

    return {
        "trace": tr,
        "det": det,
        "translation_norm": t_norm,
        "lie_norm_SO3": lie_norm,
        "rotation_angle_SO3": angle,
        "eig_real_mean": eig_real_mean,
        "eig_imag_abs_mean": eig_imag_abs_mean,
        "is_proper": bool(is_proper),
    }


# =============================================================================
# MAIN DESCRIPTOR BUILDER
# =============================================================================

def build_general_lie_symmetry_descriptor_from_cif(
    cif_path,
    calculation_order,
    primitive=True,
    symprec=1e-3,
    angle_tolerance=5,
    tol=1e-8,
):
    """
    Build a general numerical Lie-symmetry descriptor from a CIF file.

    This descriptor is designed to be general for periodic crystalline
    structures. It is not restricted to 2D systems or carbon-based systems.

    The descriptor includes:

        1. Basic cell geometry:
            - number of sites
            - lattice parameters a, b, c
            - lattice angles alpha, beta, gamma
            - unit-cell volume
            - site density = number of sites / volume

        2. Space-group information:
            - space group number

        3. Global symmetry-operation statistics:
            - number of symmetry operations
            - number of proper operations
            - number of improper operations
            - fraction of proper operations

        4. Matrix and Lie/SO(3) statistics:
            - trace statistics
            - determinant statistics
            - fractional translation norm statistics
            - SO(3) rotation-angle statistics
            - Lie-generator Frobenius norm statistics
            - eigenvalue-based statistics

        5. Fixed histograms:
            - rotation-angle histogram
            - trace histogram
            - determinant histogram

    Notes
    -----
    This version intentionally removes 2D-specific features such as:

        - area_ab
        - density_2d_like

    so that the descriptor is more appropriate for general 3D and 2D
    crystalline systems.

    Parameters
    ----------
    cif_path : str
        Path to the CIF file.

    calculation_order : int
        Numerical order in which the file is processed.

    primitive : bool
        If True, parse the structure as primitive when possible.
        If False, preserve the input cell.

    symprec : float
        Symmetry tolerance used by SpacegroupAnalyzer.

    angle_tolerance : float
        Angle tolerance in degrees used by SpacegroupAnalyzer.

    tol : float
        Numerical tolerance for classifying proper/improper operations.

    Returns
    -------
    dict
        Fixed-length numerical descriptor.
    """

    parser = CifParser(cif_path)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        struct = parser.parse_structures(primitive=primitive)[0]

    analyzer = SpacegroupAnalyzer(
        struct,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )

    sym_ops = analyzer.get_symmetry_operations()

    raw_features = [
        extract_symmetry_features(op, tol=tol)
        for op in sym_ops
    ]

    traces = [f["trace"] for f in raw_features]
    dets = [f["det"] for f in raw_features]
    translation_norms = [f["translation_norm"] for f in raw_features]
    lie_norms = [f["lie_norm_SO3"] for f in raw_features]
    rotation_angles = [f["rotation_angle_SO3"] for f in raw_features]
    eig_real_means = [f["eig_real_mean"] for f in raw_features]
    eig_imag_abs_means = [f["eig_imag_abs_mean"] for f in raw_features]

    num_ops = len(raw_features)
    num_proper = sum(f["is_proper"] for f in raw_features)
    num_improper = num_ops - num_proper

    lattice = struct.lattice

    a, b, c = lattice.abc
    alpha, beta, gamma = lattice.angles
    volume = lattice.volume

    num_sites = len(struct)

    # General 3D site density.
    # This is a structural density based on the number of sites in the cell.
    # It is intentionally named "site_density" rather than "atomic_density"
    # because CIF files may contain different conventions or partial occupancies.
    site_density = float(num_sites / volume) if volume > 0 else 0.0

    trace_stats = summarize_array(traces)
    det_stats = summarize_array(dets)
    translation_stats = summarize_array(translation_norms)
    lie_stats = summarize_array(lie_norms)
    angle_stats = summarize_array(rotation_angles)
    eig_real_stats = summarize_array(eig_real_means)
    eig_imag_stats = summarize_array(eig_imag_abs_means)

    # Fixed bins for SO(3) rotation angles.
    # Angles are in radians and lie between 0 and pi.
    angle_bins = np.array([
        -1e-8,
        1e-6,
        np.pi / 6,
        np.pi / 3,
        np.pi / 2,
        2 * np.pi / 3,
        5 * np.pi / 6,
        np.pi + 1e-8,
    ])

    # Fixed bins for traces of 3x3 rotation/reflection matrices.
    trace_bins = np.array([
        -3.5,
        -2.5,
        -1.5,
        -0.5,
        0.5,
        1.5,
        2.5,
        3.5,
    ])

    # Fixed bins for determinants.
    # Usually det(R) is close to -1 or +1 for crystallographic operations.
    det_bins = np.array([
        -1.5,
        -0.5,
        0.5,
        1.5,
    ])

    angle_hist = fixed_histogram(rotation_angles, angle_bins, normalize=True)
    trace_hist = fixed_histogram(traces, trace_bins, normalize=True)
    det_hist = fixed_histogram(dets, det_bins, normalize=True)

    feature_dict = {}

    # ---------------------------------------------------------------------
    # Numerical identifiers
    # ---------------------------------------------------------------------
    # These are useful for tracking structures, but should usually be removed
    # before machine-learning training or similarity calculations.
    feature_dict["calculation_order"] = float(calculation_order)
    feature_dict["file_index"] = extract_numeric_file_index(cif_path)

    # ---------------------------------------------------------------------
    # General structural features
    # ---------------------------------------------------------------------
    feature_dict["num_sites"] = float(num_sites)
    feature_dict["a"] = float(a)
    feature_dict["b"] = float(b)
    feature_dict["c"] = float(c)
    feature_dict["alpha"] = float(alpha)
    feature_dict["beta"] = float(beta)
    feature_dict["gamma"] = float(gamma)
    feature_dict["volume"] = float(volume)
    feature_dict["site_density"] = float(site_density)

    # ---------------------------------------------------------------------
    # Space group encoded as a number
    # ---------------------------------------------------------------------
    # This avoids non-numerical labels such as "Fd-3m", "P6/mmm", etc.
    feature_dict["space_group_number"] = float(analyzer.get_space_group_number())

    # ---------------------------------------------------------------------
    # Global symmetry-operation counts
    # ---------------------------------------------------------------------
    feature_dict["num_symmetry_operations"] = float(num_ops)
    feature_dict["num_proper_operations_SO3"] = float(num_proper)
    feature_dict["num_improper_operations"] = float(num_improper)
    feature_dict["fraction_proper_operations"] = (
        float(num_proper / num_ops) if num_ops > 0 else 0.0
    )

    # ---------------------------------------------------------------------
    # Fixed statistical summaries
    # ---------------------------------------------------------------------
    for prefix, stats in [
        ("trace", trace_stats),
        ("det", det_stats),
        ("translation_norm", translation_stats),
        ("lie_norm_SO3", lie_stats),
        ("rotation_angle_SO3", angle_stats),
        ("eig_real_mean", eig_real_stats),
        ("eig_imag_abs_mean", eig_imag_stats),
    ]:
        for key, value in stats.items():
            feature_dict[f"{prefix}_{key}"] = float(value)

    # ---------------------------------------------------------------------
    # Fixed histograms
    # ---------------------------------------------------------------------
    for i, value in enumerate(angle_hist):
        feature_dict[f"angle_hist_bin_{i}"] = float(value)

    for i, value in enumerate(trace_hist):
        feature_dict[f"trace_hist_bin_{i}"] = float(value)

    for i, value in enumerate(det_hist):
        feature_dict[f"det_hist_bin_{i}"] = float(value)

    return feature_dict


# =============================================================================
# FOLDER PROCESSING
# =============================================================================

def process_structures_folder_general_lie_symmetry(
    structures_dir="structures",
    output_csv="descriptors_general_lie_symmetry.csv",
    errors_csv="descriptor_errors.csv",
    primitive=True,
    symprec=1e-3,
    angle_tolerance=5,
    tol=1e-8,
):
    """
    Process all CIF files in a folder and save the descriptors to a CSV file.

    Parameters
    ----------
    structures_dir : str
        Folder containing CIF files.

    output_csv : str
        Output CSV file for successful descriptor calculations.

    errors_csv : str
        Output CSV file for structures that failed.

    primitive : bool
        If True, use primitive structures when parsing CIFs.
        If False, preserve input cells.

    symprec : float
        Symmetry tolerance used by SpacegroupAnalyzer.

    angle_tolerance : float
        Angle tolerance in degrees used by SpacegroupAnalyzer.

    tol : float
        Numerical tolerance for classifying proper/improper operations.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing all successfully computed descriptors.
    """

    cif_files = glob.glob(os.path.join(structures_dir, "*.cif"))
    cif_files = sorted(cif_files, key=natural_numeric_sort_key)

    if len(cif_files) == 0:
        raise FileNotFoundError(
            f"No .cif files found in folder: {structures_dir}"
        )

    rows = []
    errors = []

    print("\n===== PROCESSING STRUCTURES =====\n")
    print(f"Input folder: {structures_dir}")
    print(f"Number of CIF files found: {len(cif_files)}")
    print(f"Primitive mode: {primitive}")
    print(f"Symmetry tolerance: {symprec}")
    print(f"Angle tolerance: {angle_tolerance}\n")

    for idx, cif_path in enumerate(cif_files, start=1):
        filename = os.path.basename(cif_path)
        print(f"[{idx}/{len(cif_files)}] {filename}")

        try:
            descriptor = build_general_lie_symmetry_descriptor_from_cif(
                cif_path=cif_path,
                calculation_order=idx,
                primitive=primitive,
                symprec=symprec,
                angle_tolerance=angle_tolerance,
                tol=tol,
            )

            rows.append(descriptor)

        except Exception as exc:
            print(f"  ERROR: {exc}")

            errors.append({
                "calculation_order": float(idx),
                "file_index": extract_numeric_file_index(cif_path),
                "error_code": 1.0,
            })

    if len(rows) == 0:
        raise RuntimeError("No descriptor was successfully computed.")

    df = pd.DataFrame(rows)

    # Ensure all descriptor columns are numerical.
    df = df.apply(pd.to_numeric, errors="coerce")

    # Replace remaining NaN values by 0.0.
    # This keeps the output fully numerical and ML-ready.
    df = df.fillna(0.0)

    df.to_csv(output_csv, index=False)

    print("\n===== FINISHED =====\n")
    print(f"Numerical descriptors saved to: {output_csv}")
    print(f"Successfully processed structures: {len(rows)}")
    print(f"Number of numerical features: {df.shape[1]}")

    if len(errors) > 0:
        df_errors = pd.DataFrame(errors)
        df_errors = df_errors.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        df_errors.to_csv(errors_csv, index=False)

        print(f"Structures with errors: {len(errors)}")
        print(f"Errors saved to: {errors_csv}")

    return df


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":

    df = process_structures_folder_general_lie_symmetry(
        structures_dir=STRUCTURES_DIR,
        output_csv=OUTPUT_CSV,
        errors_csv=ERRORS_CSV,
        primitive=PRIMITIVE,
        symprec=SYMPREC,
        angle_tolerance=ANGLE_TOLERANCE,
        tol=TOL,
    )

    print("\nFirst rows:\n")
    print(df.head())
