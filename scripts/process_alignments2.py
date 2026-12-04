from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skbio
from common import parse_config
from scipy.stats import entropy as calc_entropy
from scipy.stats import zscore
from sklearn.metrics import silhouette_samples
from tqdm import tqdm


@dataclass
class Config:
    input_metadata: Path

    input_18s_ref_fasta: Path
    input_18s_otu_fasta: Path
    input_18s_outgroup_fasta: Path

    input_28s_ref_fasta: Path

    input_coi_ref_prot_fasta: Path
    input_coi_otu_prot_fasta: Path
    input_coi_ref_trimmed_fasta: Path
    input_coi_otu_trimmed_fasta: Path

    clustering_dist: float

    entropy_pseudocount: float
    entropy_min_seqs: int
    entropy_min_genera: int

    min_otu_info_fraction: float

    dist_outlier_min: float
    dist_outlier_margin: float

    family_outlier_margin: float
    genus_outlier_margin: float

    rep_score_ref_weight: float
    rep_score_otu_weight: float
    rep_score_sil_weight: float

    output_fasta_all: Path
    output_fasta_18s: Path
    output_metadata_all: Path
    output_metadata_rep: Path
    output_partition: Path
    output_outgroup: Path
    output_querydir: Path


def plot_coverage(
    coverage_ref: np.ndarray,
    coverage_18s_otu: np.ndarray,
    coverage_coi_otu: np.ndarray,
    genus_gainratio: np.ndarray,
    gene_start_idx: np.ndarray,
    outfile: str,
):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, sharey=True)  # type: ignore

    x = np.arange(coverage_ref.shape[0])

    coverage_ref = coverage_ref.copy()
    coverage_ref[coverage_ref == 0.0] = np.nan

    coverage_18s_otu = coverage_18s_otu.copy()
    coverage_18s_otu[coverage_18s_otu == 0.0] = np.nan

    coverage_coi_otu = coverage_coi_otu.copy()
    coverage_coi_otu[coverage_coi_otu == 0.0] = np.nan

    ax1.scatter(x, coverage_ref, alpha=0.8, s=2.0, label="NCBI Refs")
    ax1.scatter(x, coverage_18s_otu, alpha=0.8, s=2.0, label="18S OTUs")
    ax1.scatter(x, coverage_coi_otu, alpha=0.8, s=2.0, label="COI OTUs")

    ax2.scatter(x, genus_gainratio, alpha=0.8, s=2.0, label="Genus Gainratio")

    for boundry, label_left, label_right in zip(gene_start_idx, ("18S", "28S"), ("28S", "COI")):
        for ax in (ax1, ax2):
            ax.axvline(boundry, c="black", linewidth=0.5)
            ax.text(
                boundry,
                0.99,
                label_right,
                color="black",
                ha="left",
                va="top",
                rotation=-90,
                transform=ax.get_xaxis_transform(),
                size=9,
            )
            ax.text(
                boundry,
                0.99,
                label_left,
                color="black",
                ha="right",
                va="top",
                rotation=90,
                transform=ax.get_xaxis_transform(),
                size=9,
            )

    ax1.set_title("Column Coverage")
    ax1.set_ylabel("Coverage Proportion")
    ax1.legend()

    ax2.set_title("Genus Split Gain Ratio")
    ax2.set_xlabel("Alignment Columns")
    ax2.set_ylabel("Gain Ratio")

    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_infogain_std(infogain: np.ndarray, std: np.ndarray, outfile: str):
    x = infogain.flatten()
    y = std.flatten()

    mask = x > y

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x[mask], y[mask], alpha=0.3, s=6.0)
    ax.scatter(x[~mask], y[~mask], alpha=0.3, s=6.0)

    ax.set_title("Column Infogain VS Genus Entropy Standard Deviation")
    ax.set_xlabel("Infogain (bits)")
    ax.set_ylabel("Genus Entropy Std")

    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_infogain_boxplots(infogain: np.ndarray, gene_start_idx: np.ndarray, outfile: str):
    if infogain.ndim == 1:
        infogain = infogain[None,]

    infogain_18s, infogain_28s, infogain_coi = np.split(infogain, gene_start_idx, axis=1)
    infogain_coi1, infogain_coi2, infogain_coi3 = (
        infogain_coi[:, 0::3],
        infogain_coi[:, 1::3],
        infogain_coi[:, 2::3],
    )

    data = [infogain_18s, infogain_28s, infogain_coi1, infogain_coi2, infogain_coi3]
    data = [array[~np.isnan(array)].flatten() for array in data]

    fig, ax = plt.subplots(figsize=(8, 5))
    bplot = ax.boxplot(
        data,
        tick_labels=["18S", "28S", "COI 1st", "COI 2nd", "COI 3rd"],
        patch_artist=True,  # Enables filling boxes with color
        boxprops={"alpha": 0.7},
        medianprops={"color": "black", "linewidth": 1},
        flierprops={"marker": "o", "alpha": 0.3, "markersize": 4},  # Outliers
    )

    for patch, color in zip(
        bplot["boxes"], ["coral", "skyblue", "lightgreen", "lightgreen", "lightgreen"]
    ):
        patch.set_facecolor(color)

    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def load_alignments(fasta_paths: list[Path], constructor: type[skbio.DNA | skbio.Protein]):
    num_seqs = 0
    for fasta_path in fasta_paths:
        with open(fasta_path, "r") as f:
            num_seqs += sum(1 for line in f if line.startswith(">"))

    print(f"Files: {len(fasta_paths)}, Total sequences: {num_seqs}")

    alignment_length = None
    msa_ids = []
    fasta_start_idx = []

    i = 0
    for fasta_path in fasta_paths:
        if i > 0:
            fasta_start_idx.append(i)
        for seq in tqdm(
            skbio.read(fasta_path, format="fasta", constructor=constructor), desc=str(fasta_path)
        ):
            if alignment_length is None:
                alignment_length = len(seq)
                msa = np.empty((num_seqs, alignment_length), dtype=np.uint8)
            else:
                if len(seq) != alignment_length:
                    raise RuntimeError("Inconsistent alignment lengths")
            msa[i] = seq.values.view(np.uint8)
            msa_ids.append(seq.metadata["id"])

            i += 1

    return np.array(fasta_start_idx), np.array(msa_ids), msa


def remove_all_gap_columns(msa: np.ndarray):
    allgap_mask = np.all(msa == ord("-"), axis=0)
    print(f"Removed {allgap_mask.sum()} all-gap columns, {(~allgap_mask).sum()} columns left")

    return msa[:, ~allgap_mask]


def remove_otu_outliers(msa_ids: np.ndarray, msa: np.ndarray, frame_margin=3):
    nongap_mask = msa != ord("-")
    first_col = np.argmax(nongap_mask, axis=1)
    median_first_col = np.median(first_col)

    last_col = np.argmax(nongap_mask[:, ::-1], axis=1)
    median_last_col = np.median(last_col)

    valid = (np.abs(first_col - median_first_col) <= frame_margin) & (
        np.abs(last_col - median_last_col) <= frame_margin
    )

    msa_ids[~valid] = ""
    msa[~valid] = ord("-")

    print(f"Removed {(~valid).sum()} OTU outliers, {valid.sum()} OTUs left")


def protein_to_dna_alignment(msa_ids: np.ndarray, msa: np.ndarray, fasta_paths: list[Path]):
    nongap_mask = msa != ord("-")
    nuc_msa = np.full((msa.shape[0], msa.shape[1] * 3), ord("-"), dtype=np.uint8)
    id_to_row = {id: i for i, id in enumerate(msa_ids) if id != ""}

    for fasta_path in fasta_paths:
        for seq in tqdm(
            skbio.read(fasta_path, format="fasta", constructor=skbio.DNA), desc=str(fasta_path)
        ):
            row = id_to_row.get(seq.metadata["id"])
            if row is None:
                continue

            insert_mask = np.repeat(nongap_mask[row], 3)
            if len(seq) != insert_mask.sum():
                raise RuntimeError("DNA sequence not 3 times the length of protein sequence")

            nuc_msa[row, insert_mask] = seq.degap().values.view(np.uint8)

    return nuc_msa


def join_alignments(
    matched_accessions: pd.DataFrame,
    msa_ids_18s: np.ndarray,
    msa_18s: np.ndarray,
    msa_ids_28s: np.ndarray,
    msa_28s: np.ndarray,
    msa_ids_coi: np.ndarray,
    msa_coi: np.ndarray,
):
    msa_18s_length, msa_28s_length, msa_coi_length = (
        msa_18s.shape[1],
        msa_28s.shape[1],
        msa_coi.shape[1],
    )
    msa_joined_length = msa_18s_length + msa_28s_length + msa_coi_length
    msa_joined = np.full((len(matched_accessions), msa_joined_length), ord("-"), dtype=np.uint8)

    gene_start_idx = np.array([msa_18s_length, msa_18s_length + msa_28s_length])
    for gene, msa_ids, msa, msa_insert in zip(
        ("18S", "28S", "COI"),
        (msa_ids_18s, msa_ids_28s, msa_ids_coi),
        (msa_18s, msa_28s, msa_coi),
        np.split(msa_joined, gene_start_idx, axis=1),
    ):
        insert_series = matched_accessions[gene].dropna()
        insert_idx = insert_series.index.to_numpy()
        insert_ids = insert_series.to_list()

        id_to_row = {id: i for i, id in enumerate(msa_ids) if id != ""}
        msa_insert[insert_idx] = msa[[id_to_row[id] for id in insert_ids]]

    return msa_joined, gene_start_idx


def main() -> None:
    # Load snakemake or argparse arguments
    snakemake = globals().get("snakemake", None)
    cfg = parse_config(Config, snakemake)

    # Load 18S alignment
    print("\nLoading 18S alignments...")
    fasta_start_idx_18s, msa_ids_18s, msa_18s = load_alignments(
        [cfg.input_18s_ref_fasta, cfg.input_18s_otu_fasta, cfg.input_18s_outgroup_fasta], skbio.DNA
    )
    msa_18s = remove_all_gap_columns(msa_18s)
    msa_ref_18s, msa_otu_18s, msa_out_18s = np.split(msa_18s, fasta_start_idx_18s, axis=0)

    msa_ids_ref_18s, msa_ids_otu_18s, msa_ids_out_18s = np.split(
        msa_ids_18s, fasta_start_idx_18s, axis=0
    )
    remove_otu_outliers(msa_ids_otu_18s, msa_otu_18s)

    msa_18s = remove_all_gap_columns(msa_18s)
    msa_ref_18s, msa_otu_18s, msa_out_18s = np.split(msa_18s, fasta_start_idx_18s, axis=0)

    # Load 28S alignment
    print("\nLoading 28S alignment...")
    _, msa_ids_ref_28s, msa_ref_28s = load_alignments([cfg.input_28s_ref_fasta], skbio.DNA)
    msa_ref_28s = remove_all_gap_columns(msa_ref_28s)

    # Load COI alignment
    print("\nLoading COI alignment...")
    fasta_start_idx_coi, msa_ids_coi, msa_coi = load_alignments(
        [cfg.input_coi_ref_prot_fasta, cfg.input_coi_otu_prot_fasta], skbio.Protein
    )
    msa_coi = remove_all_gap_columns(msa_coi)
    msa_ref_coi, msa_otu_coi = np.split(msa_coi, fasta_start_idx_coi, axis=0)

    msa_ids_ref_coi, msa_ids_otu_coi = np.split(msa_ids_coi, fasta_start_idx_coi, axis=0)
    remove_otu_outliers(msa_ids_otu_coi, msa_otu_coi)

    msa_coi = remove_all_gap_columns(msa_coi)
    msa_coi = protein_to_dna_alignment(
        msa_ids_coi,
        msa_coi,
        [cfg.input_coi_ref_trimmed_fasta, cfg.input_coi_otu_trimmed_fasta],
    )
    msa_ref_coi, msa_otu_coi = np.split(msa_coi, fasta_start_idx_coi, axis=0)

    # Load metadata table
    print("\nLoading Reference sequence metadata table...")
    df = pd.read_csv(cfg.input_metadata)

    # Normalize voucher names
    print("Normalizing voucher names")
    voucher_trans = str.maketrans({" ": "", "-": "", "_": ""})
    df["voucher_norm"] = df.apply(
        lambda row: (
            row.fillna("")
            .voucher.lower()
            .removesuffix("18s")
            .removesuffix("28s")
            .removesuffix("coi")
            .translate(voucher_trans)
            .removesuffix(row.worms_name.lower().translate(voucher_trans))
        ),
        axis=1,
    )

    # Set missing voucher names to accession
    no_voucher = df.voucher_norm == ""
    df.loc[no_voucher, "voucher_norm"] = df.loc[no_voucher, "accession"]

    # Pivot the table by shared voucher
    print("Combine records with shared voucher")
    pivot_df = df.pivot_table(
        index=[
            "worms_class",
            "worms_order",
            "worms_family",
            "worms_genus",
            "worms_name",
            "worms_rank",
            "trait_genus",
            "trait_family",
            "voucher_norm",
        ],
        columns="query_gene",
        values=["accession", "length"],
        aggfunc="first",
        sort=False,
    ).reset_index()

    # Column for the total length after matching genes to vouchers
    pivot_df["total_length"] = pivot_df.length.fillna(0).sum(axis=1)  # type: ignore

    # Sort dataframe by taxonomy and total length, useful for greedy clustering later
    print("Sort records by total length")
    pivot_df = pivot_df.sort_values(
        [
            "worms_class",
            "worms_order",
            "worms_family",
            "worms_genus",
            "total_length",
        ],
        ascending=[True, True, True, True, False],
    ).reset_index(drop=True)

    # Give each record a unique name based on accessions for each gene
    newick_compat = str.maketrans({" ": "_", "(": "", ")": "", ":": ""})
    pivot_df["name"] = pivot_df.apply(
        lambda row: (
            row.worms_genus
            + "_"
            + "_".join([f"{gene}-{row.accession[gene]!s}" for gene in ["18S", "28S", "COI"]])
        ).str.translate(newick_compat),
        axis=1,
    )

    # Construct multi-gene alignment
    print("\nConstruct muti-gene alignment...")
    msa_joined, gene_start_idx = join_alignments(
        pivot_df.accession,  # type: ignore
        msa_ids_ref_18s,
        msa_ref_18s,
        msa_ids_ref_28s,
        msa_ref_28s,
        msa_ids_ref_coi,
        msa_ref_coi,
    )

    # Find non-degenerate characters
    bases = ("A", "C", "G", "T")
    nondegen_mask = np.isin(msa_joined, [ord(b) for b in bases])

    # Find genus boundry indices
    genus_col = pivot_df.worms_genus.to_numpy()
    genus_start_idx = np.flatnonzero(genus_col[:-1] != genus_col[1:]) + 1

    # Greedy prefer longest p-distance clustering
    print("Genus Greedy Proportion Distance Clustering...")
    keep = np.ones(len(pivot_df), dtype=bool)
    for msa_genus, nondegen_genus, keep_genus in tqdm(
        zip(
            np.split(msa_joined, genus_start_idx, axis=0),
            np.split(nondegen_mask, genus_start_idx, axis=0),
            np.split(keep, genus_start_idx, axis=0),
        ),
        total=genus_start_idx.shape[0] + 1,
    ):
        for i in range(msa_genus.shape[0] - 1):
            if not keep_genus[i]:
                continue

            shared_nondegen = nondegen_genus[i] & nondegen_genus[i + 1 :]
            mismatches = (msa_genus[i] != msa_genus[i + 1 :]) & shared_nondegen

            num = np.sum(mismatches, axis=1)
            den = np.sum(shared_nondegen, axis=1)

            with np.errstate(invalid="ignore"):
                p_dist = np.where(den > 0, num / den, np.nan)

            keep_genus[i + 1 :] &= np.isnan(p_dist) | (p_dist > cfg.clustering_dist)

    # Filter out redundant sequences
    pivot_df = pivot_df[keep].reset_index(drop=True)
    msa_joined = msa_joined[keep]
    nondegen_mask = nondegen_mask[keep]

    # Find genus boundry indices
    genus_col = pivot_df.worms_genus.to_numpy()
    genus_start_idx = np.flatnonzero(genus_col[:-1] != genus_col[1:]) + 1

    # Initialize arrays for genus nucleotide probabilities and entropies
    genus_probs = np.full((genus_start_idx.shape[0] + 1, len(bases), msa_joined.shape[1]), np.nan)
    genus_entropy = np.full((genus_start_idx.shape[0] + 1, msa_joined.shape[1]), np.nan)

    # Pseudocount parameter for Laplace smoothing
    alpha = cfg.entropy_pseudocount

    # Minimum number of sequences covering a column in a genus
    min_seqs = cfg.entropy_min_seqs

    # Loop over genera, calculate their nucleotide probabilities and entropies
    print("\nCalculating Genus Site Probabilities + Entropy...")
    for msa_genus, probs, entropy in tqdm(
        zip(
            np.split(msa_joined, genus_start_idx, axis=0),
            genus_probs,
            genus_entropy,
        ),
        total=genus_start_idx.shape[0] + 1,
    ):
        base_counts = np.vstack([np.sum(msa_genus == ord(b), axis=0) for b in bases]) + alpha
        base_total = np.sum(base_counts, axis=0)
        base_total_mask = base_total >= min_seqs + alpha * len(bases)

        probs[:, base_total_mask] = base_counts[:, base_total_mask] / base_total[base_total_mask]

        entropy[base_total_mask] = calc_entropy(probs[:, base_total_mask], base=2, axis=0)

    # Initialize arrays for global entropies, genus infogain and genus entropy standard deviation
    global_entropy = np.full(msa_joined.shape[1], np.nan)
    genus_infogain = np.full(msa_joined.shape[1], np.nan)
    genus_entropy_std = np.full(msa_joined.shape[1], np.nan)

    # Minimum number of genera covering a column for infogain calculation
    min_genera = cfg.entropy_min_genera

    # Calculate the global entropy, genus infogain and genus entropy standard deviation
    print("\nCalculating Global Entropy, Genus Infogain and Genus Gainratio...")
    num_genera = np.sum(~np.isnan(genus_entropy), axis=0)
    num_genera_mask = num_genera >= min_genera

    global_probs = np.nanmean(genus_probs[:, :, num_genera_mask], axis=0)
    global_entropy[num_genera_mask] = calc_entropy(global_probs, base=2, axis=0)  # type: ignore

    genus_infogain[num_genera_mask] = np.clip(
        global_entropy[num_genera_mask] - np.nanmean(genus_entropy[:, num_genera_mask], axis=0),
        a_min=0.0,
        a_max=2.0,
    )

    genus_entropy_std[num_genera_mask] = np.nanstd(genus_entropy[:, num_genera_mask], axis=0)

    # Plot class entropy grouped by gene
    plot_infogain_boxplots(global_entropy, gene_start_idx, "global_entropy_boxplot.png")

    # Plot class to genus infogain against genus entropy standard deviation
    plot_infogain_std(genus_infogain, genus_entropy_std, "genus_infogain_std_comp.png")

    # Discard columns where the genus entropy standard deviation is higher than the infogain
    infogain_mask = genus_infogain > genus_entropy_std
    genus_infogain[~infogain_mask] = np.nan

    # Plot the class to genus infogain
    plot_infogain_boxplots(genus_infogain, gene_start_idx, "genus_infogain_boxplot.png")

    # Calculate gain ratio by dividing infogain by class entropy
    genus_gainratio = genus_infogain.copy()
    genus_gainratio[infogain_mask] /= global_entropy[infogain_mask]

    # Plot the class to genus gainratio
    plot_infogain_boxplots(genus_gainratio, gene_start_idx, "genus_gainratio_boxplot.png")

    # Calculate the coverage profiles for the reference and otu alignments
    print("\nCalcualting Coverage Profiles...")
    coverage_ref = np.sum(nondegen_mask, axis=0) / nondegen_mask.shape[0]
    coverage_otu_18s, coverage_otu_coi = np.zeros_like(coverage_ref), np.zeros_like(coverage_ref)
    coverage_otu_18s[: gene_start_idx[0]] = (
        np.sum(np.isin(msa_otu_18s, [ord(b) for b in bases]), axis=0) / msa_otu_18s.shape[0]
    )
    coverage_otu_coi[gene_start_idx[1] :] = (
        np.sum(np.isin(msa_otu_coi, [ord(b) for b in bases]), axis=0) / msa_otu_coi.shape[0]
    )

    # Plot column coverage and genus gainratio
    plot_coverage(
        coverage_ref,
        coverage_otu_18s,
        coverage_otu_coi,
        genus_gainratio,
        gene_start_idx,
        "column_coverage.png",
    )

    # Calculate the shared summed information for all pairs
    print("\nCalculating Average Shared Information...")
    genus_gainratio_zeroed = np.nan_to_num(genus_gainratio)

    ref_info = np.sum(genus_gainratio_zeroed * coverage_ref)
    otu_18s_info = np.sum(genus_gainratio_zeroed * coverage_otu_18s)
    otu_coi_info = np.sum(genus_gainratio_zeroed * coverage_otu_coi)

    msa_info = nondegen_mask * np.nan_to_num(genus_gainratio)

    pivot_df["ref_info_fraction"] = np.sum(msa_info * coverage_ref, axis=1) / ref_info
    pivot_df["otu_18s_info_fraction"] = np.sum(msa_info * coverage_otu_18s, axis=1) / otu_18s_info
    pivot_df["otu_coi_info_fraction"] = np.sum(msa_info * coverage_otu_coi, axis=1) / otu_coi_info

    # Genus representative records should have high information overlap with the 18S OTU region
    high_otu_18s_info = pivot_df.otu_18s_info_fraction > 0.6
    pivot_df = pivot_df[high_otu_18s_info].reset_index(drop=True)
    msa_joined = msa_joined[high_otu_18s_info]
    nondegen_mask = nondegen_mask[high_otu_18s_info]

    # Caluclate p-distance on the 18S OTU region between all surviving references
    print("\nCalculating 18S OTU Region Pairwise Proportion Distance...")
    n_seq = msa_joined.shape[0]
    p_dist = np.zeros((n_seq, n_seq))

    weighted_mask = nondegen_mask * coverage_otu_18s
    denom_full = weighted_mask @ nondegen_mask.T

    for i in tqdm(range(n_seq - 1)):
        shared_nondegen = nondegen_mask[i] & nondegen_mask[i + 1 :]
        mismatches = (msa_joined[i] != msa_joined[i + 1 :]) & shared_nondegen

        num = np.sum(mismatches * coverage_otu_18s, axis=1)
        den = denom_full[i, i + 1 :]

        with np.errstate(invalid="ignore"):
            p_dist[i, i + 1 :] = np.where(den > 0, num / den, np.nan)

    p_dist += p_dist.T

    # Calculate z scores for the median distance to all references, and mark outliers
    pivot_df["dist_zscore"] = np.asarray(zscore(np.median(p_dist, axis=0)))
    genus_dist_median = pivot_df.groupby("worms_genus").dist_zscore.transform("median")
    pivot_df["dist_outlier"] = (genus_dist_median > cfg.dist_outlier_min) | (
        pivot_df.dist_zscore > (genus_dist_median + cfg.dist_outlier_margin)
    )

    # Calculate silhouette scores at the family level, and mark outliers
    family_size = pivot_df.groupby(["worms_family", "dist_outlier"]).worms_family.transform("size")
    family_mask = (~pivot_df.dist_outlier & (family_size > 2)).to_numpy()
    family_col = pivot_df[family_mask].worms_family.to_numpy()
    pivot_df.loc[family_mask, "sil_family"] = np.asarray(
        silhouette_samples(
            p_dist[np.ix_(family_mask, family_mask)],
            family_col,
            metric="precomputed",
        )
    )
    pivot_df["family_outlier"] = (
        pivot_df.sil_family
        < pivot_df.groupby("worms_genus").sil_family.transform("median") - cfg.family_outlier_margin
    )
    genus_size = pivot_df.groupby(["worms_genus", "dist_outlier"]).worms_genus.transform("size")
    genus_mask = ~pivot_df.dist_outlier & (genus_size < 3)
    pivot_df.loc[genus_mask, "family_outlier"] = (
        pivot_df.sil_family
        < pivot_df.groupby("worms_family").sil_family.transform("median")
        - cfg.family_outlier_margin
    )[genus_mask].to_numpy()

    # Calculate silhouette scores at the genus level, and mark outliers
    genus_size = pivot_df.groupby(
        ["worms_genus", "dist_outlier", "family_outlier"]
    ).worms_genus.transform("size")
    genus_mask = (~pivot_df.dist_outlier & ~pivot_df.family_outlier & (genus_size > 2)).to_numpy()
    genus_col = pivot_df[genus_mask].worms_genus.to_numpy()
    pivot_df.loc[genus_mask, "sil_genus"] = np.asarray(
        silhouette_samples(
            p_dist[np.ix_(genus_mask, genus_mask)],
            genus_col,
            metric="precomputed",
        )
    )
    pivot_df["genus_outlier"] = (
        pivot_df.sil_genus
        < pivot_df.groupby("worms_genus").sil_genus.transform("median") - cfg.genus_outlier_margin
    )
    pivot_df["outlier"] = pivot_df.dist_outlier | pivot_df.family_outlier | pivot_df.genus_outlier

    pivot_df["rep_score"] = (
        (pivot_df.ref_info_fraction * cfg.rep_score_ref_weight)
        + (pivot_df.otu_18s_info_fraction * cfg.rep_score_otu_weight)
        + (pivot_df.sil_genus.fillna(pivot_df.sil_family).fillna(0) * cfg.rep_score_sil_weight)
    )

    pivot_df["context_record"] = (
        ~pivot_df.outlier
        & pivot_df.trait_family
        & ~pivot_df.trait_genus
        & (pivot_df.ref_info_fraction > 0.45)
        & (
            pivot_df.index
            == pivot_df.groupby(["worms_genus", "outlier"]).rep_score.transform("idxmax")
        )
        & genus_size
    )

    pivot_df["high_ref_info"] = (
        ~pivot_df.outlier & pivot_df.trait_genus
        # & (
        #    (
        #        pivot_df.trait_genus
        #        & (
        #            (pivot_df.ref_info_fraction > 0.45)
        #            | (
        #                pivot_df.ref_info_fraction
        #                > pivot_df.groupby(["worms_genus", "outlier"]).ref_info_fraction.transform(
        #                    "max"
        #                )
        #                - 0.1
        #            )
        #        )
        #    )
        #    | ~pivot_df.trait_genus & (pivot_df.ref_info_fraction > 0.45)
        # )
    )

    keep = pivot_df.high_ref_info.to_numpy()
    consumed = np.zeros(keep.shape[0], dtype=int)
    consumed[keep] = 1
    closest_genus = np.full(keep.shape[0], None, dtype=object)
    while True:
        p_dist_keep = p_dist[np.ix_(keep, keep)]
        np.fill_diagonal(p_dist_keep, np.nan)
        first_closest_idx = np.nanargmin(p_dist_keep, axis=0)
        first_closest_dist = np.nanmin(p_dist_keep, axis=0)
        np.put_along_axis(
            p_dist_keep, first_closest_idx[None, :], first_closest_dist + 0.01, axis=0
        )
        second_closest_idx = np.nanargmin(p_dist_keep, axis=0)

        genus_col = pivot_df[keep].worms_genus.to_numpy()
        rep_score_col = pivot_df[keep].rep_score.to_numpy()

        absorbed_by = np.full(p_dist_keep.shape[0], -1, dtype=int)
        for closest_idx in [second_closest_idx, first_closest_idx]:
            closest_genus_match = genus_col == genus_col[closest_idx]
            closest_rep_score = rep_score_col[closest_idx]

            discard = closest_genus_match & (closest_rep_score > rep_score_col)
            absorbed_by[discard] = closest_idx[discard]

            discard_closest = closest_genus_match & (closest_rep_score < rep_score_col)
            discard_closest_idx = closest_idx[discard_closest]
            absorbed_by[discard_closest_idx] = np.flatnonzero(discard_closest)

        discard = absorbed_by != -1

        if not np.any(discard):
            break

        keep_consumed = consumed[keep]
        for idx, add in zip(absorbed_by[discard], keep_consumed[discard]):
            keep_consumed[idx] += add
        keep_consumed[discard] = 0
        closest_genus[keep] = genus_col[closest_idx]
        consumed[keep] = keep_consumed
        keep[keep] = ~discard

    pivot_df["consumed"] = consumed
    pivot_df["closest_genus"] = closest_genus
    pivot_df["genus_rep"] = keep | pivot_df.context_record.to_numpy()

    # Aggregate a weighted representative score based on info coverage and genus/family silhouette
    # pivot_df["rep_score"] = (
    #    (pivot_df.ref_info_fraction * cfg.rep_score_ref_weight)
    #    + (pivot_df.otu_18s_info_fraction * cfg.rep_score_otu_weight)
    #    + (pivot_df.sil_genus.fillna(pivot_df.sil_family).fillna(0) * cfg.rep_score_sil_weight)
    # )
    # pivot_df.loc[
    #    pivot_df.outlier | ~pivot_df.trait_family | (~pivot_df.trait_genus & (genus_size < 3)),
    #    "rep_score",
    # ] = np.nan

    # Choose a single representative sequence per genus
    # pivot_df["genus_rep"] = pivot_df.index == pivot_df.groupby("worms_genus").rep_score.transform(
    #    "idxmax"
    # )

    # Save genus representatives metadata
    pivot_df.to_csv(cfg.output_metadata_all, index=False)

    # Save genus representatives alignment
    rep_df = pivot_df[pivot_df.genus_rep]
    rep_df.to_csv(cfg.output_metadata_rep, index=False)
    msa_rep = msa_joined[rep_df.index.to_numpy()]
    rep_seq_records = [skbio.DNA(row) for row in msa_rep]

    msa_out = np.full((msa_out_18s.shape[0], msa_rep.shape[1]), ord("-"), dtype=np.uint8)
    msa_out[:, : gene_start_idx[0]] = msa_out_18s
    out_seq_records = [skbio.DNA(row) for row in msa_out]

    with open(cfg.output_fasta_all, "w") as f:
        f.writelines(f">{name}\n{seq}\n" for name, seq in zip(rep_df.name, rep_seq_records))
        f.writelines(f">{name}\n{seq}\n" for name, seq in zip(msa_ids_out_18s, out_seq_records))

    with open(cfg.output_fasta_18s, "w") as f:
        f.writelines(
            f">{name}\n{seq[: gene_start_idx[0]]}\n"
            for name, seq in zip(rep_df.name, rep_seq_records)
        )
        f.writelines(
            f">{name}\n{seq[: gene_start_idx[0]]}\n"
            for name, seq in zip(msa_ids_out_18s, out_seq_records)
        )

    # Save alignment partition file for RAxML-NG
    with open(cfg.output_partition, "w") as f:
        f.write(f"DNA, 18S = {1}-{gene_start_idx[0]}\n")
        f.write(f"DNA, 28S = {gene_start_idx[0] + 1}-{gene_start_idx[1]}\n")
        f.write(
            f"DNA, COI_12 = {gene_start_idx[1] + 1}-{msa_joined.shape[1]}\\3, {gene_start_idx[1] + 2}-{msa_joined.shape[1]}\\3\n"
        )
        f.write(f"DNA, COI_3 = {gene_start_idx[1] + 3}-{msa_joined.shape[1]}\\3\n")

    # Save outgroup names
    with open(cfg.output_outgroup, "w") as f:
        f.write(",".join(msa_ids_out_18s))

    # Save similated OTU queries for non outlier references
    querydir = Path(cfg.output_querydir)
    querydir.mkdir(exist_ok=True)

    for genus in rep_df[rep_df.trait_genus].worms_genus.unique():
        genus_df = pivot_df[(pivot_df.worms_genus == genus) & ~pivot_df.outlier]
        msa_genus = msa_joined[genus_df.index.to_numpy()].copy()
        msa_genus[:, coverage_otu_18s == 0] = ord("-")
        genus_seq_records = [skbio.DNA(row) for row in msa_genus]

        with open(querydir / f"{genus}.fasta", "w") as f:
            f.writelines(f">{name}\n{seq}\n" for name, seq in zip(genus_df.name, genus_seq_records))

    # Report number of surviving genera
    print(f"\nNum Surviving Records: {len(rep_df)}")
    print(f"Num Surviving Genera: {rep_df.worms_genus.nunique()}")
    print(f"Of Which Trait Genera: {rep_df[rep_df.trait_genus].worms_genus.nunique()}")


if __name__ == "__main__":
    main()
