from pathlib import Path

configfile: "config.yaml"

DATA_DIR = Path(config["project"]["data_dir"])

RAW_DATA_DIR = DATA_DIR / "raw"
PROJECT_DATA_DIR = RAW_DATA_DIR / "Project_data_Nematode_traits"
SILVA_DATA_DIR = RAW_DATA_DIR / "SILVA"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELTEST_DATA_DIR = PROCESSED_DATA_DIR / "modeltest"
RAXML_DATA_DIR = PROCESSED_DATA_DIR / "raxml"
PASTML_DATA_DIR = PROCESSED_DATA_DIR / "pastml"
PEM_DATA_DIR = PROCESSED_DATA_DIR / "pem"

OUTPUT_DIR = Path(config["project"]["output_dir"])
LOG_DIR = Path(config["project"]["log_dir"])

SEED = config["project"]["seed"]

# --------------------------------
# 18S Pipeline
# --------------------------------

# NEW METHOD

rule process_trait_data:
    input:
        input_trait_data = PROJECT_DATA_DIR / "MarNemaFunDiv_nematodes_traits (1).xlsx",
    params:
        worms_cache = PROCESSED_DATA_DIR / "WoRMS_cache.pkl"
    output:
        output_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
    script:
        "scripts/process_traits.py"

rule download_ncbi_data:
    input:
        input_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
    params:
        worms_cache = PROCESSED_DATA_DIR / "WoRMS_cache.pkl",
        entrez_cache = PROCESSED_DATA_DIR / "Entrez_cache.pkl"
    output:
        output_metadata = PROCESSED_DATA_DIR / "NCBI_metadata.csv",
        output_18S_fasta = PROCESSED_DATA_DIR / "NCBI_18S.fasta",
        output_28S_fasta = PROCESSED_DATA_DIR / "NCBI_28S.fasta",
        output_COI_prot_template_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_template.fasta",
        output_COI_prot_fragment_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_fragment.fasta",
        output_COI_trimmed_fasta = PROCESSED_DATA_DIR / "NCBI_COI_trimmed.fasta"
    script:
        "scripts/download_ncbi.py"

rule align_18s_references:
    input:
        input_arb = SILVA_DATA_DIR / "SILVA_144_SSURef_NR99_opt.arb",
        input_fasta = PROCESSED_DATA_DIR / "NCBI_18S.fasta"
    output:
        output_fasta = PROCESSED_DATA_DIR / "NCBI_18S_aligned.fasta"
    shell:
        "sina -i {input.input_fasta} -r {input.input_arb} -o {output.output_fasta} --fasta-write-dna"

rule align_28s_references:
    input:
        input_arb = SILVA_DATA_DIR / "SILVA_138.2_LSURef_NR99_03_07_24_opt.arb",
        input_fasta = PROCESSED_DATA_DIR / "NCBI_28S.fasta"
    output:
        output_fasta = PROCESSED_DATA_DIR / "NCBI_28S_aligned.fasta"
    shell:
        "sina -i {input.input_fasta} -r {input.input_arb} -o {output.output_fasta} --fasta-write-dna"

rule align_coi_references:
    input:
        input_template_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_template.fasta",
        input_fragment_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_fragment.fasta"
    output:
        output_template_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_template_aligned.fasta",
        output_all_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_aligned.fasta"
    shell:
        """
        mafft --localpair --maxiterate 1000 --preservecase {input.input_template_fasta} > {output.output_template_fasta}
        mafft --localpair --addfragments {input.input_fragment_fasta} --preservecase {output.output_template_fasta} > {output.output_all_fasta}
        """

rule create_18s_otus_fasta:
    input:
        input_otus = PROJECT_DATA_DIR / "Metabarcoding_data" / "18S_metabarcoding" /"18S_Metabarcoding_OTU_table_Indonesia.xlsx"
    output:
        output_fasta = PROCESSED_DATA_DIR / "OTUs_18S.fasta"
    script:
        "scripts/preprocess_otus.py"

rule align_18s_otus:
     input:
         input_arb = SILVA_DATA_DIR / "SILVA_144_SSURef_NR99_opt.arb",
         input_fasta = PROCESSED_DATA_DIR / "OTUs_18S.fasta"
     output:
         output_fasta = PROCESSED_DATA_DIR / "OTUs_18S_aligned.fasta"
     shell:
         "sina -i {input.input_fasta} -r {input.input_arb} -o {output.output_fasta} --fasta-write-dna"

rule build_coi_blast_db:
    input:
        input_template_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_template.fasta",
        input_fragment_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_fragment.fasta"
    params:
        prefix=PROCESSED_DATA_DIR / "NCBI_COI_blastdb"
    output:
        output_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot.fasta",
        output_pdb = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pdb",
        output_phr = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.phr",
        output_pin = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pin",
        output_pjs = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pjs",
        output_pot = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pot",
        output_psq = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.psq",
        output_ptf = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.ptf",
        output_pto = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pto",
    shell:
        """
        cat {input.input_template_fasta} {input.input_fragment_fasta} > {output.output_fasta}
        makeblastdb -in {output.output_fasta} -dbtype prot -out {params.prefix}
        """

rule create_coi_otus_fasta:
    input:
        input_otus = PROJECT_DATA_DIR / "Metabarcoding_data" / "COI_metabarcoding" / "COI_group_OTU_table_filtered_minSample_10000_minOTU_2_relative_0p001pct.xlsx"
    output:
        output_fasta = PROCESSED_DATA_DIR / "OTUs_COI_raw.fasta"
    script:
        "scripts/preprocess_otus.py"

rule blastx_coi_otus:
    input:
        input_fasta = PROCESSED_DATA_DIR / "OTUs_COI_raw.fasta",
        input_pdb = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pdb",
        input_phr = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.phr",
        input_pin = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pin",
        input_pjs = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pjs",
        input_pot = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pot",
        input_psq = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.psq",
        input_ptf = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.ptf",
        input_pto = PROCESSED_DATA_DIR / "NCBI_COI_blastdb.pto",
    params:
        blast_db = PROCESSED_DATA_DIR / "NCBI_COI_blastdb"
    output:
        output_results = PROCESSED_DATA_DIR / "OTUs_COI_blastx.tsv"
    shell:
        """
        blastx -query {input.input_fasta} -db {params.blast_db} -query_gencode 5 \
            -evalue 1e-5 -max_target_seqs 10 -max_hsps 1 \
            -num_threads 8 \
            -outfmt '6 qseqid sseqid qframe qstart qend length pident evalue bitscore' \
            -out {output.output_results}
        """

rule translate_coi_otus:
    input:
        input_fasta = PROCESSED_DATA_DIR / "OTUs_COI_raw.fasta",
        input_blastx_results = PROCESSED_DATA_DIR / "OTUs_COI_blastx.tsv"
    params:
        min_query_coverage=0.9,
        frame_ambiguity_fraction=0.9,
    output:
        output_protein_fasta = PROCESSED_DATA_DIR / "OTUs_COI_prot.fasta",
        output_trimmed_fasta = PROCESSED_DATA_DIR / "OTUs_COI_trimmed.fasta",
    script:
        "scripts/translate_coi_otus.py"

rule align_coi_otus:
    input:
        input_ref_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_aligned.fasta",
        input_otu_fasta = PROCESSED_DATA_DIR / "OTUs_COI_prot.fasta",
    output:
        output_fasta = PROCESSED_DATA_DIR / "OTUs_prot_aligned.fasta"
    shell:
        """
        mafft --6merpair --addfragments {input.input_otu_fasta} --preservecase {input.input_ref_fasta} > all.fasta
        seqkit seq -n -i {input.input_otu_fasta} > otu_ids.txt
        seqkit grep -f otu_ids.txt all.fasta > {output.output_fasta}
        seqkit grep -v -f otu_ids.txt all.fasta > {input.input_ref_fasta}
        rm all.fasta otu_ids.txt
        """

rule create_outgroup_fasta:
    input:
        input_fasta = SILVA_DATA_DIR /  "Outgroup_18S.fasta"
    output:
        output_fasta = PROCESSED_DATA_DIR / "Outgroup_18S.fasta"
    script:
        "scripts/preprocess_silva.py"

rule process_alignments:
    input:
        input_metadata = PROCESSED_DATA_DIR / "NCBI_metadata.csv",
        input_18s_ref_fasta = PROCESSED_DATA_DIR / "NCBI_18S_aligned.fasta",
        input_18s_otu_fasta = PROCESSED_DATA_DIR / "OTUs_18S_aligned.fasta",
        input_18s_outgroup_fasta = PROCESSED_DATA_DIR /  "Outgroup_18S.fasta",
        input_28s_ref_fasta = PROCESSED_DATA_DIR / "NCBI_28S_aligned.fasta",
        input_coi_ref_prot_fasta = PROCESSED_DATA_DIR / "NCBI_COI_prot_aligned.fasta",
        input_coi_otu_prot_fasta = PROCESSED_DATA_DIR / "OTUs_prot_aligned.fasta",
        input_coi_ref_trimmed_fasta = PROCESSED_DATA_DIR / "NCBI_COI_trimmed.fasta",
        input_coi_otu_trimmed_fasta = PROCESSED_DATA_DIR / "OTUs_COI_trimmed.fasta"
    params:
        clustering_dist = 0.01,
        entropy_pseudocount = 0.05,
        entropy_min_seqs = 3,
        entropy_min_genera = 5,
        min_otu_info_fraction = 0.6,
        min_ref_info_fraction = 0.2,
        dist_outlier_min = 0.9,
        dist_outlier_margin = 0.5,
        family_outlier_margin = 0.5,
        genus_outlier_margin = 0.5,
        rep_score_ref_weight = 1.0,
        rep_score_otu_weight = 0.5,
        rep_score_sil_weight = 0.5,
        context_ref_info_fraction = 0.5,
        closest_dist_margin = 0.01
    output:
        output_fasta_all = PROCESSED_DATA_DIR / "Filtered_alignment.fasta",
        output_fasta_18s = PROCESSED_DATA_DIR / "Filtered_alignment_18S.fasta",
        output_metadata_all = PROCESSED_DATA_DIR / "Filtered_metadata_all.csv",
        output_metadata_rep = PROCESSED_DATA_DIR / "Filtered_metadata_rep.csv",
        output_partition = PROCESSED_DATA_DIR / "Filtered_alignment.partition",
        output_outgroup = PROCESSED_DATA_DIR / "Filtered_alignment.outgroup",
        output_querydir = directory(PROCESSED_DATA_DIR / "placement_queries")
    script:
        "scripts/process_alignments2.py"

rule select_partition_model:
    input:
        input_fasta = PROCESSED_DATA_DIR / "Filtered_alignment.fasta",
        input_partition = PROCESSED_DATA_DIR / "Filtered_alignment.partition"
    params:
        modeltest_dir = MODELTEST_DATA_DIR,
        prefix = MODELTEST_DATA_DIR / "Modeltest"
    output:
        output_bic_partition = MODELTEST_DATA_DIR / "Modeltest.part.bic"
    shell:
        """
        mkdir -p {params.modeltest_dir}
        modeltest-ng -i {input.input_fasta} -q {input.input_partition} -o {params.prefix} -r {SEED} -p 8
        """

rule create_tree:
    input:
        input_fasta_all = PROCESSED_DATA_DIR / "Filtered_alignment.fasta",
        input_fasta_18s = PROCESSED_DATA_DIR / "Filtered_alignment_18S.fasta",
        input_bic_partition = MODELTEST_DATA_DIR / "Modeltest.part.bic",
        input_outgroup = PROCESSED_DATA_DIR / "Filtered_alignment.outgroup"
    params:
        raxml_dir = RAXML_DATA_DIR,
        prefix_all = RAXML_DATA_DIR  / "Tree_all",
        prefix_18s = RAXML_DATA_DIR / "Tree_18S",
        pars_trees = 500,
        rand_trees = 500,
        bs_trees = 1000
    output:
        out_best_tree_all = RAXML_DATA_DIR / "Tree_all.raxml.bestTree",
        out_best_tree_18s = RAXML_DATA_DIR / "Tree_18S.raxml.bestTree"
    shell:
        """
        mkdir -p {params.raxml_dir}
        head -n 1 {input.input_bic_partition} > {input.input_bic_partition}.18S
        raxml-ng --all --msa {input.input_fasta_all} --model {input.input_bic_partition} --prefix {params.prefix_all} --seed {SEED} --tree pars{{{params.pars_trees}}},rand{{{params.rand_trees}}} --outgroup $(cat {input.input_outgroup}) --bs-trees {params.bs_trees}
        raxml-ng --all --msa {input.input_fasta_18s} --model {input.input_bic_partition}.18S --prefix {params.prefix_18s} --seed {SEED} --tree pars{{{params.pars_trees}}},rand{{{params.rand_trees}}} --outgroup $(cat {input.input_outgroup}) --bs-trees {params.bs_trees}
        """

rule run_pem_prototype:
    input:
        input_tree = RAXML_DATA_DIR / "Tree_all.raxml.bestTree",
        input_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
    params:
        trait_column = "body_shape",
        n_trials = 500,
        seed = SEED
    output:
        output_sweep = PEM_DATA_DIR / "trophic_group_sweep.csv",
        output_predictions = PEM_DATA_DIR / "trophic_group_predictions.csv",
        output_summary = PEM_DATA_DIR / "trophic_group_summary.csv",
        output_plot = PEM_DATA_DIR / "trophic_group_results.png"
    script:
        "scripts/pem_test.py"

rule run_pem_nested_loo:
    input:
        input_tree = RAXML_DATA_DIR / "Tree_all.raxml.bestTree",
        input_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
    params:
        trait_column = "all",
        k_folds = 5,
        repeats = 5,
        n_trials = 100,
        seed = SEED
    output:
        output_sweep = PEM_DATA_DIR / "nested_loo_trials.csv",
        output_predictions = PEM_DATA_DIR / "nested_loo_predictions.csv",
        output_summary = PEM_DATA_DIR / "nested_loo_summary.csv",
        output_plot = PEM_DATA_DIR / "nested_loo_results.png"
    script:
        "scripts/pem_nested_loo.py"

rule run_pem_nested_logloss:
    input:
        input_tree = RAXML_DATA_DIR / "Tree_all.raxml.bestTree",
        input_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
    params:
        trait_column = "trophic_group",
        n_trials = 100,
        seed = SEED
    threads: 64
    output:
        output_sweep = PEM_DATA_DIR / "nested_trials.csv",
        output_predictions = PEM_DATA_DIR / "nested_predictions.csv",
        output_summary = PEM_DATA_DIR / "nested_summary.csv",
        output_plot = PEM_DATA_DIR / "nested_results.png"
    script:
        "scripts/pem_nested_logloss_parallel.py"


# OLD METHOD

# rule create_18s_ncbi_fasta:
#     input:
#         input_fasta = RAW_18S_NCBI_DATA_DIR / "MarNemaFunDiv_18S_sequences_combined.fasta"
#     output:
#         output_fasta = PROCESSED_18S_DATA_DIR / "NCBI_18S.fasta"
#     script:
#         "scripts/preprocess_ncbi.py"

# rule create_18s_silva_fasta:
#     input:
#         input_fasta = RAW_18S_SILVA_DATA_DIR / "SILVA_Nematodes_SQ70_AQ70.fasta"
#     output:
#         output_fasta = PROCESSED_18S_DATA_DIR / "SILVA_18S.fasta"
#     script:
#         "scripts/preprocess_silva.py"

# rule create_18s_outgroup_fasta:
#     input:
#         input_fasta = RAW_18S_SILVA_DATA_DIR / "outgroups.fasta"
#     output:
#         output_fasta = PROCESSED_18S_DATA_DIR / "Outgroups_18S.fasta"
#     script:
#         "scripts/preprocess_silva.py"

# rule create_and_cluster_18s_ref_fasta:
#     input:
#         input_ncbi_fasta = PROCESSED_18S_DATA_DIR / "NCBI_18S.fasta",
#         input_silva_fasta = PROCESSED_18S_DATA_DIR / "SILVA_18S.fasta"
#     params:
#         id = 0.99
#     output:
#         output_ref_fasta = PROCESSED_18S_DATA_DIR / "Ref_18S.fasta",
#         output_ref_uc = PROCESSED_18S_DATA_DIR / "Ref_18S.uc"
#     shell:
#         """
#         cat {input.input_ncbi_fasta} {input.input_silva_fasta} > {output.output_ref_fasta}
#         vsearch --cluster_fast {output.output_ref_fasta} -id {params.id} -uc {output.output_ref_uc} --strand both
#         """

# rule create_18s_otus_alignment:
#     input:
#         input_arb = RAW_18S_SILVA_DATA_DIR / "SILVA_144_SSURef_NR99_opt.arb",
#         input_fasta = PROCESSED_18S_DATA_DIR / "OTUs_18S.fasta"
#     output:
#         output_fasta = PROCESSED_18S_DATA_DIR / "OTUs_18S_aligned.fasta"
#     shell:
#         "sina -i {input.input_fasta} -r {input.input_arb} -o {output.output_fasta} --turn"

# rule create_18s_ref_alignment:
#     input:
#         input_arb = RAW_18S_SILVA_DATA_DIR / "SILVA_144_SSURef_NR99_opt.arb",
#         input_fasta = PROCESSED_18S_DATA_DIR / "Ref_18S.fasta"
#     output:
#         output_fasta = PROCESSED_18S_DATA_DIR / "Ref_18S_aligned.fasta"
#     shell:
#         "sina -i {input.input_fasta} -r {input.input_arb} -o {output.output_fasta} --turn"

# rule process_18s_alignments:
#     input:
#         input_ref_fasta = PROCESSED_18S_DATA_DIR / "Ref_18S_aligned.fasta",
#         input_ref_uc = PROCESSED_18S_DATA_DIR / "Ref_18S.uc",
#         input_otu_fasta = PROCESSED_18S_DATA_DIR / "OTUs_18S_aligned.fasta",
#         input_out_fasta = PROCESSED_18S_DATA_DIR / "Outgroups_18S.fasta",
#     params:
#         worms_cache = PROCESSED_DATA_DIR / "WoRMS_cache.pkl"
#     output:
#         output_parquet = PROCESSED_18S_DATA_DIR / "Sequence_store.parquet"
#     script:
#         "scripts/process_sequences.py"

# rule process_trait_data:
#     input:
#         input_trait_data = RAW_TRAIT_DATA_DIR / "MarNemaFunDiv_nematodes_traits (1).xlsx",
#     params:
#         worms_cache = PROCESSED_DATA_DIR / "WoRMS_cache.pkl"
#     output:
#         output_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
#     script:
#         "scripts/process_traits.py"

# rule filter_18s_sequences:
#     input:
#         input_parquet = PROCESSED_18S_DATA_DIR / "Sequence_store.parquet",
#         input_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv"
#     params:
#         min_length = 400,
#         max_ambiguity = 0.01,
#         otu_coverage = 0.7,
#         genus_length_frac = 0.6,
#         dist_model = "tn93",
#         model_gamma = 0.4,
#         max_z_score = 3,
#         prune_min_dist = 0.05,
#         family_silhouette_margin = 0.3,
#     output:
#         output_fasta = PROCESSED_18S_DATA_DIR / "Filtered_18S_aligned.fasta",
#         output_outgroup = PROCESSED_18S_DATA_DIR / "Filtered_18S_aligned.outgroup",
#         output_genus_cov = PROCESSED_18S_DATA_DIR / "Filtered_18s_genus_coverage.csv",
#         output_ref_stats = PROCESSED_18S_DATA_DIR / "Filtered_18s_ref_stats.csv"
#     script:
#         "scripts/filter_sequences.py"

# rule create_18s_tree:
#     input:
#         input_fasta = PROCESSED_18S_DATA_DIR / "Filtered_18S_aligned.fasta",
#         input_outgroup = PROCESSED_18S_DATA_DIR / "Filtered_18S_aligned.outgroup"
#     params:
#         model = "GTR+G",
#         raxml_dir = RAXML_DATA_DIR,
#         prefix_final = RAXML_DATA_DIR  / "Tree_18S",
#         pars_trees = 50,
#         rand_trees = 50
#     output:
#         out_best_tree = RAXML_DATA_DIR / "Tree_18S.raxml.support"
#     shell:
#         """
#         mkdir -p {params.raxml_dir}
#         raxml-ng --all --model {params.model} --msa {input.input_fasta} --prefix {params.prefix_final} --seed {SEED} --outgroup $(cat {input.input_outgroup}) --tree pars{{{params.pars_trees}}},rand{{{params.rand_trees}}}
#         """

# rule run_18s_pastml:
#     input:
#         input_trait_data = PROCESSED_DATA_DIR / "Trait_data.csv",
#         input_ml_tree = RAXML_DATA_DIR / "Final_tree_18S.raxml.support",
#         input_bootstrap_trees = RAXML_DATA_DIR / "Final_tree_18S.raxml.bootstraps"
#     params:
#         output_acr_dir = PASTML_DATA_DIR
#     output:
#         output_tree = PASTML_DATA_DIR / "Final_tree_18S_annotated.nwk",
#         output_tree_support = PASTML_DATA_DIR / "Final_tree_18S_support.csv"
#     script:
#         "scripts/run_pastml.py"

# # --------------------------------
# # COI Pipeline
# # --------------------------------

# rule create_coi_otus_fasta:
#     input:
#         input_otus = RAW_COI_METABARCODING_DATA_DIR / "COI_group_OTU_table_filtered_minSample_10000_minOTU_2_relative_0p001pct.xlsx"
#     output:
#         output_fasta = PROCESSED_COI_DATA_DIR / "OTUs_COI.fasta"
#     script:
#         "scripts/preprocess_otus.py"

# rule create_coi_ncbi_fasta:
#     input:
#         input_fasta = RAW_COI_NCBI_DATA_DIR / "MarNemaFunDiv_mitochondrial_COI_sequences_combined.fasta"
#     output:
#         output_template_fasta = PROCESSED_COI_DATA_DIR / "NCBI_COI_Template.fasta",
#         output_fragments_fasta = PROCESSED_COI_DATA_DIR / "NCBI_COI_Fragments.fasta"
#     script:
#         "scripts/preprocess_coi.py"

# rule create_coi_ref_alignment:
#     input:
#         input_template_fasta = PROCESSED_COI_DATA_DIR / "NCBI_COI_Template.fasta",
#         input_fragments_fasta = PROCESSED_COI_DATA_DIR / "NCBI_COI_Fragments.fasta"
#     output:
#         output_fasta = PROCESSED_COI_DATA_DIR / "Ref_COI_aligned.fasta"
#     shell:
#         "mafft --auto --preservecase --adjustdirection --addfragments {input.input_fragments_fasta} {input.input_template_fasta} > {output.output_fasta}"

# rule create_and_cluster_coi_ref_fasta:
#     input:
#         input_fasta = PROCESSED_COI_DATA_DIR / "NCBI_COI_Fragments.fasta"
#     params:
#         id = 0.99
#     output:
#         output_ref_uc = PROCESSED_COI_DATA_DIR / "Ref_COI.uc"
#     shell:
#         "vsearch --cluster_fast {input.input_fasta} -id {params.id} -uc {output.output_ref_uc} --strand both"
    
# rule create_coi_otus_alignment:
#     input:
#         input_ref_fasta = PROCESSED_COI_DATA_DIR / "Ref_COI_aligned.fasta",
#         input_otus_fasta = PROCESSED_COI_DATA_DIR / "OTUs_COI.fasta"
#     output:
#         output_fasta = PROCESSED_COI_DATA_DIR / "OTUs_COI_aligned.fasta"
#     shell:
#         """
#         mafft --auto --preservecase --adjustdirection --keeplength --addfragments {input.input_otus_fasta} {input.input_ref_fasta} > {output.output_fasta}
#         sed -i -n '/^>OTU/,$p' {output.output_fasta}
#         """

# rule process_coi_alignments:
#     input:
#         input_ref_fasta = PROCESSED_COI_DATA_DIR / "Ref_COI_aligned.fasta",
#         input_ref_uc = PROCESSED_COI_DATA_DIR / "Ref_COI.uc",
#         input_otu_fasta = PROCESSED_COI_DATA_DIR / "OTUs_COI_aligned.fasta",
#     params:
#         worms_cache = PROCESSED_DATA_DIR / "WoRMS_cache.pkl"
#     output:
#         output_parquet = PROCESSED_DATA_DIR / "COI_Sequence_store.parquet"
#     script:
#         "scripts/process_sequences.py"