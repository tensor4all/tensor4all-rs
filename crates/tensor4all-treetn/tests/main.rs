//! Integration tests for `tensor4all-treetn` in one target.
//! Each former test target is a module, so test names keep the file name as
//! their prefix (filter with `<file>::`). Files that install process-global
//! state stay separate `[[test]]` targets in `Cargo.toml`.

mod ad_treetn;
mod basic;
mod batch_parallelism;
mod bug_swap_values;
mod cached_evaluator_determinism;
mod chain_compression_report;
mod chain_cores;
mod context_adoption;
mod cuda_component_transfer;
mod cuda_pending_download;
mod cuda_src_contraction;
mod cuda_tree_contraction;
mod deterministic_order;
mod dmrg;
mod enrichment_step;
mod f7_zipup_context;
mod fit_from_initial_on_session;
mod fit_residual_check;
mod fit_shared_bonds;
mod fit_sum;
mod gse;
mod heavy_pairwise_sum;
mod issue1635_src_apply_norm;
mod issue192_regression;
mod issue695_zipup_max_rank;
mod linsolve;
mod linsolve_local_solver;
mod linsolve_mpo_xb;
mod linsolve_one_site;
mod operator_mappings;
mod operator_placement;
mod ops;
mod random_rng_stream;
mod randomized_factorization;
mod real_imag_part;
mod repro_swap_truncation;
mod session_cached_evaluator;
mod session_factorization;
mod session_linsolve;
mod session_swap_restructure;
#[cfg(feature = "simplett-bridge")]
mod simplett_bridge;
mod site_free_nodes;
mod src_context_seam;
mod src_dropped_columns;
mod src_error_check;
mod src_fixed_rank_bounds;
mod src_one_sided_outputs;
mod src_stopping;
mod src_sum;
mod swap_test;
mod tdvp;
mod tensor_like;
mod treetn_operation_error;
mod truncate_validation;
mod truncation_report;
mod unfuse;
mod vector_space;
