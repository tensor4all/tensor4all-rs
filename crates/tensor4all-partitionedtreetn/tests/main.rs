//! Integration tests for `tensor4all-partitionedtreetn` in one target.
//! Each former test target is a module, so test names keep the file name as
//! their prefix (filter with `<file>::`). Files that install process-global
//! state stay separate `[[test]]` targets in `Cargo.toml`.

mod adaptive_common;

mod adaptive_cache_candidates;
mod adaptive_contraction_baseline;
mod adaptive_contraction_overlap;
mod adaptive_interpolation;
mod adaptive_interpolation_engines;
mod adaptive_l2;
mod adaptive_l2_diagnostics;
mod adaptive_l2_treetci;
mod adaptive_lanes;
mod adaptive_m2_golden;
mod adaptive_patch_size;
mod adaptive_rounding_calibration;
mod builder;
mod certified_disjoint_replace_selected;
mod coverage;
mod coverage_deep_graded;
mod dense_restrict_coverage;
mod derived_regions;
mod group_sum;
mod groups;
mod heavy_adaptive_l2_corner_miss;
mod heavy_project_first_add;
mod lanes_add;
mod lanes_builder;
mod lanes_conj_norms;
mod lanes_contract;
mod lanes_evaluate;
mod lanes_inner;
mod lanes_linsolve;
mod lanes_lpt_scheduling;
mod lanes_map;
mod lanes_refine_restrict;
mod lanes_scale_axpby;
mod lanes_swap_restructure;
mod lanes_truncate;
mod map;
mod materialize;
mod materialize_dense;
mod merge_refine_level_pool;
mod merge_refine_unsplit;
mod operator_state_network;
mod output_region_contract;
mod partitioned_tree_tn;
mod patch_order_determinism;
mod patching;
mod project_first_add;
mod real_imag_part;
mod reconstruction;
mod restrict;
mod solver;
mod subdomain_tree_tn;
mod subset_operator_certified;
mod subset_operator_exact;
mod subset_operator_isometric;
mod subset_operator_isometric_measured;
mod sum_engine;
mod summaries;
mod truncate_budget_sites;
mod uniform_max_parallel_merges;
mod uniform_merge_budget_sites;
mod uniform_merge_refine;
