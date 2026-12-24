//! Common options for linsolve algorithms.

use super::LocalSolver;
use crate::{ApplyOptions, TruncationOptions};
use tensor4all_core::{AnyScalar, SvdTruncationPolicy};

/// How `square_linsolve` and `partitioned_linsolve` check the linear system
/// `(a₀ + a₁ A) x = b` after the sweeps.
///
/// Defaults to [`ResidualCheck::Full`] with [`ApplyOptions::naive()`], which
/// applies the operator without truncation. Use [`ResidualCheck::Off`] to skip
/// post-sweep residual evaluation when `convergence_tol` is `None`, or
/// [`ResidualCheck::Full`] with a truncated [`ApplyOptions`] (such as
/// [`ApplyOptions::zipup()`]) to bound the transient bond dimension and memory
/// of residual checks.
///
/// [`ResidualCheck::RandomProbe`] is a cheaper alternative that never forms
/// `A x`: it draws a small-rank random tensor train `z` on the solution's site
/// indices and estimates the residual through the scalar overlap
/// `|⟨(a₀ + a₁ A)x, z⟩ - ⟨b, z⟩| / |⟨b, z⟩|`. Applications of the adjoint keep
/// the largest intermediate at roughly `probe_rank × operator_bond`. The probe
/// itself never forms `A x`; if
/// [`LinsolveOptions::convergence_tol`] is also set, the per-sweep early-stop
/// check still computes the full residual.
///
/// # Random probes are estimates, not bounds
///
/// A single random projection can miss a residual that is nearly orthogonal to
/// `z`, and a tiny `|⟨b, z⟩|` amplifies roundoff. With probability one a few
/// independent samples detect any fixed nonzero residual, but the reported
/// value is not an upper bound on the true relative residual. Use
/// [`ResidualCheck::Full`] when a certified norm is required.
///
/// # Fit contractions and sum fits
///
/// [`FitOptions::residual_check`](crate::FitOptions::residual_check) and
/// [`ContractionOptions::residual_check`](crate::contraction::ContractionOptions::residual_check)
/// take the same setting for a Fit contraction `C ≈ A B` and for
/// [`fit_sum`](crate::fit_sum) `C ≈ Σᵢ Tᵢ`. There the estimator is
/// `|⟨z, C⟩ - ⟨z, target⟩| / |⟨z, target⟩|`, with `z` drawn on `C`'s site
/// indices and `target = A B` or `Σᵢ Tᵢ`, never formed. Only `Off` (their
/// default) and `RandomProbe` are accepted; `Full` is refused. Choose `tol`
/// above the error the truncation allows, since a fit cut by its bond cap has
/// a nonzero residual by construction; and as above, a failed check is a
/// reason to look at the result, not a proof that it is wrong.
///
/// On session/lanes paths (`square_linsolve_on_session`,
/// `partitioned_linsolve_on_lanes`), only methods supported by
/// `apply_linear_operator_on_session` (`naive`, `zipup`, `src`) are accepted
/// for [`ResidualCheck::Full`]. A random probe always applies the adjoint
/// naively. The `center` field of `ApplyOptions<()>` is unused; residual
/// evaluation uses the default contraction centre.
///
/// # Examples
/// ```
/// use tensor4all_treetn::{ApplyOptions, LinsolveOptions, ResidualCheck};
///
/// let off = LinsolveOptions::default().with_residual_check(ResidualCheck::Off);
/// assert!(!off.residual_check.is_enabled());
///
/// let trunc = LinsolveOptions::default()
///     .with_residual_check(ResidualCheck::full(ApplyOptions::zipup().with_max_bond_dim(16)));
/// assert!(trunc.residual_check.is_enabled());
///
/// let probe = ResidualCheck::random_probe(2, 8, 42, 1.0e-8);
/// assert!(probe.is_enabled());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum ResidualCheck {
    /// Do not compute a post-sweep residual.
    ///
    /// If [`LinsolveOptions::convergence_tol`] is `Some`, per-sweep residuals
    /// are still evaluated (using [`ApplyOptions::naive()`]) because early
    /// stopping depends on them.
    Off,
    /// Compute the full true residual using the given operator application options.
    Full {
        /// Operator application options for forming `A x` during residual evaluation.
        apply: ApplyOptions<()>,
    },
    /// Estimate the residual with independent random low-rank tensor trains.
    ///
    /// For each sample a random tensor train `z` with bond dimension
    /// [`rank`](Self::RandomProbe::rank) is drawn from a reproducible RNG
    /// seeded with [`seed`](Self::RandomProbe::seed). The estimator is
    ///
    /// ```text
    /// |⟨x, (a₀ + a₁ A)† z⟩ - ⟨b, z⟩| / |⟨b, z⟩|,
    /// ```
    ///
    /// evaluated without forming `A x`. The bonds of the adjoint train `A† z`
    /// stay at about `rank × operator_bond`, independent of the solution bond
    /// dimension; the overlap environments built while evaluating the
    /// estimator also carry a leg of the solution bond dimension.
    /// Samples are i.i.d.; the maximum over [`samples`](Self::RandomProbe::samples)
    /// is reported as the residual, and a value at or above
    /// [`tol`](Self::RandomProbe::tol) marks the solve as not converged.
    /// If [`LinsolveOptions::convergence_tol`] is also set, the per-sweep
    /// early-stop test still uses the full residual, but the post-sweep probe
    /// overwrites both the reported `residual` and `converged`, so a solve that
    /// early-stopped can still be reported as not converged.
    ///
    /// This is an estimator, not a bound: see the enum-level documentation.
    RandomProbe {
        /// Bond dimension of each random probe tensor train. Must be at least 1.
        rank: usize,
        /// Number of independent random probes. Must be at least 1.
        samples: usize,
        /// Seed of the ChaCha8 RNG used to draw the probes.
        ///
        /// Equal seeds reproduce the same probes for the same network, whatever
        /// its index ids. The probe node and edge order is fixed by each node
        /// name's `Debug` string, and each node's site indices take the order
        /// of the node tensor's legs, so the guarantee does not extend across
        /// versions that change node names' `Debug` representation.
        seed: u64,
        /// A probe ratio at or above this value means "not converged".
        /// Must be finite and nonnegative.
        tol: f64,
    },
}

impl Default for ResidualCheck {
    fn default() -> Self {
        Self::Full {
            apply: ApplyOptions::naive(),
        }
    }
}

impl ResidualCheck {
    /// Create a [`ResidualCheck::Full`] configuration with the given application options.
    pub fn full(apply: ApplyOptions<()>) -> Self {
        Self::Full { apply }
    }

    /// Create a [`ResidualCheck::RandomProbe`] configuration.
    ///
    /// # Arguments
    /// * `rank` - Bond dimension of the random probe tensor trains (at least 1).
    /// * `samples` - Number of independent probes (at least 1).
    /// * `seed` - RNG seed; equal seeds reproduce the same probes.
    /// * `tol` - Probe ratio at or above which the solve is not converged.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ResidualCheck;
    /// let check = ResidualCheck::random_probe(2, 4, 7, 1.0e-8);
    /// assert!(matches!(check, ResidualCheck::RandomProbe { samples: 4, .. }));
    /// ```
    pub fn random_probe(rank: usize, samples: usize, seed: u64, tol: f64) -> Self {
        Self::RandomProbe {
            rank,
            samples,
            seed,
            tol,
        }
    }

    /// Return `true` when post-sweep residual evaluation is enabled.
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Return `true` when the full, certified residual is requested.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::{ApplyOptions, ResidualCheck};
    /// assert!(ResidualCheck::full(ApplyOptions::naive()).is_full());
    /// assert!(!ResidualCheck::Off.is_full());
    /// ```
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full { .. })
    }

    /// Return `true` when the random-probe estimator is requested.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ResidualCheck;
    /// assert!(ResidualCheck::random_probe(1, 1, 0, 1.0e-8).is_random_probe());
    /// assert!(!ResidualCheck::Off.is_random_probe());
    /// ```
    pub fn is_random_probe(&self) -> bool {
        matches!(self, Self::RandomProbe { .. })
    }

    /// Validate the [`ResidualCheck::RandomProbe`] parameters.
    ///
    /// The other variants have no parameters to validate.
    ///
    /// # Errors
    ///
    /// Returns [`ResidualCheckError`] for invalid probe parameters: a zero
    /// `rank`, a zero `samples`, or a `tol` that is negative or not finite.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::{ApplyOptions, ResidualCheck, ResidualCheckError};
    /// assert!(ResidualCheck::random_probe(2, 4, 7, 1.0e-8).validate().is_ok());
    /// assert!(ResidualCheck::full(ApplyOptions::naive()).validate().is_ok());
    /// assert_eq!(
    ///     ResidualCheck::random_probe(0, 4, 7, 1.0e-8).validate(),
    ///     Err(ResidualCheckError::ZeroRank)
    /// );
    /// ```
    pub fn validate(&self) -> Result<(), ResidualCheckError> {
        if let Self::RandomProbe {
            rank, samples, tol, ..
        } = self
        {
            if *rank < 1 {
                return Err(ResidualCheckError::ZeroRank);
            }
            if *samples < 1 {
                return Err(ResidualCheckError::ZeroSamples);
            }
            if !(tol.is_finite() && *tol >= 0.0) {
                return Err(ResidualCheckError::InvalidTol { tol: *tol });
            }
        }
        Ok(())
    }
}

/// Invalid [`ResidualCheck::RandomProbe`] parameters, returned by
/// [`ResidualCheck::validate`].
///
/// # Examples
/// ```
/// use tensor4all_treetn::ResidualCheckError;
/// assert!(ResidualCheckError::ZeroSamples.to_string().contains("samples"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ResidualCheckError {
    /// `rank` was zero.
    #[error("ResidualCheck::RandomProbe rank must be at least 1")]
    ZeroRank,
    /// `samples` was zero.
    #[error("ResidualCheck::RandomProbe samples must be at least 1")]
    ZeroSamples,
    /// `tol` was negative or not finite.
    #[error("ResidualCheck::RandomProbe tol must be finite and nonnegative, got {tol}")]
    InvalidTol {
        /// The rejected tolerance.
        tol: f64,
    },
}

/// Residual tolerance convention for local GMRES solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GmresToleranceMode {
    /// Stop when `||b - A*x|| / ||b|| < gmres_tol`.
    Relative,
    /// Stop when `||b - A*x|| < gmres_tol`.
    Absolute,
}

/// Residual-based bond enrichment for one-site ALS.
///
/// After each one-site solve on an edge `(src, dst)`, the two-site projected
/// residual `b - (a₀ + a₁ A) x` on `{src, dst}` is formed. Its component
/// outside the current `src` bond space is factorized by SVD, and up to
/// [`max_added`](Self::max_added) of its leading left singular vectors are
/// appended to the `src`–`dst` bond. The `dst` tensor receives zero
/// coefficients along the new directions, so the represented state is
/// unchanged by enrichment; the following local solve at `dst` uses them.
///
/// This lets one-site ALS reach solutions whose ranks exceed those of the
/// initial guess, at the cost of one two-site operator application, one SVD
/// of the residual and one QR of the enlarged basis per step. The SVD applies
/// [`cutoff`](Self::cutoff) as its own explicit policy, so the global default
/// SVD truncation policy does not affect which directions are added.
///
/// # Supported residual range
///
/// The residual is rescaled by one exact power of two that takes its largest
/// entry modulus into `[1, 2)` before it is projected and factorized, so that
/// `||b_local||`, the overlaps and the singular values stay finite, and SVD
/// backends (which rescale large or small matrices internally) see it
/// unscaled. Every entry must be finite (a complex entry may have a modulus
/// above `f64::MAX` if its parts are finite). With `e(x) = floor(log2 |x|)`,
/// the rescaling keeps every nonzero entry a normal `f64`, which SVD backends
/// need to resolve it (faer flushes subnormal singular values to zero),
/// exactly when `e(largest) - e(smallest nonzero) <= `
/// [`MAX_RESIDUAL_SPREAD`](Self::MAX_RESIDUAL_SPREAD) (1022 binary orders of
/// magnitude). The smallest modulus is read exactly for a real entry and as
/// a lower bound within a few ulps for a complex one (`hypot` rounds), so a
/// complex entry just above a power of two may count one order more; the
/// check never admits an entry that the shift would make subnormal. A wider
/// residual is refused with a
/// [`ResidualEnrichmentRangeError`] naming the spread, the shift and the
/// entry that would be lost, instead of silently dropping that direction,
/// unless the cutoff makes the loss irrelevant: when `cutoff * ||b_local||`
/// exceeds `sqrt(len) * 2^(e(largest) - MAX_RESIDUAL_SPREAD)` (`len` the
/// number of residual entries), no direction built from the lost entries
/// could pass the cutoff anyway. A zero cutoff is therefore refused outside
/// the range, and inside it keeps every direction whose computed singular
/// value is positive. The range only bounds what the rescaling loses: the
/// SVD itself resolves singular values to about `f64::EPSILON` times the
/// largest one, so a smaller direction is found only when the residual's
/// structure isolates it (for example a coordinate direction), and
/// otherwise depends on the SVD backend.
///
/// Two-site MALS ([`LinsolveOptions::nsite`] `= 2`) adapts ranks by itself
/// and does not accept enrichment.
///
/// Enriched bonds are never truncated, so the final state can carry
/// directions with small or zero coefficients. Truncate the result afterwards
/// when a compact representation is needed.
///
/// # Examples
/// ```
/// use tensor4all_treetn::{LinsolveOptions, ResidualEnrichment};
/// let enrichment = ResidualEnrichment::default().with_max_bond_dim(16);
/// let options = LinsolveOptions::new(4).with_nsite(1).with_enrichment(enrichment);
/// let enrichment = options.enrichment.unwrap();
/// assert_eq!(enrichment.max_added, 4);
/// assert_eq!(enrichment.cutoff, 1e-12);
/// assert_eq!(enrichment.max_bond_dim, Some(16));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualEnrichment {
    /// Maximum number of directions added to one bond per step. Must be at
    /// least 1. Default: `4`. Larger values grow ranks in fewer sweeps but
    /// enlarge every later local problem.
    pub max_added: usize,
    /// Residual directions whose singular value is at most
    /// `cutoff * ||b_local||` are not added, where `b_local` is the two-site
    /// projected right-hand side. Must be finite and nonnegative.
    /// Default: `1e-12`, which only discards numerically zero directions.
    pub cutoff: f64,
    /// Bond dimension beyond which enrichment never grows a bond. `None` (the default)
    /// limits a bond only by the dimension of the space on the `src` side.
    /// Bonds already larger than this value are left unchanged.
    pub max_bond_dim: Option<usize>,
}

impl Default for ResidualEnrichment {
    fn default() -> Self {
        Self {
            max_added: 4,
            cutoff: 1e-12,
            max_bond_dim: None,
        }
    }
}

impl ResidualEnrichment {
    /// Largest supported spread `floor(log2 |largest|) - floor(log2
    /// |smallest nonzero|)` of the two-site residual entries; see
    /// [Supported residual range](Self#supported-residual-range). The largest
    /// entry is rescaled into `[1, 2)` and `2^-1022` is the smallest normal
    /// `f64`.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ResidualEnrichment;
    /// assert_eq!(ResidualEnrichment::MAX_RESIDUAL_SPREAD, 1022);
    /// ```
    pub const MAX_RESIDUAL_SPREAD: i32 = 1022;

    /// Set the maximum number of directions added to one bond per step.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ResidualEnrichment;
    /// assert_eq!(ResidualEnrichment::default().with_max_added(2).max_added, 2);
    /// ```
    pub fn with_max_added(mut self, max_added: usize) -> Self {
        self.max_added = max_added;
        self
    }

    /// Set the singular-value cutoff relative to the two-site local RHS norm.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ResidualEnrichment;
    /// assert_eq!(ResidualEnrichment::default().with_cutoff(1e-8).cutoff, 1e-8);
    /// ```
    pub fn with_cutoff(mut self, cutoff: f64) -> Self {
        self.cutoff = cutoff;
        self
    }

    /// Set the bond dimension beyond which enrichment never grows a bond.
    ///
    /// Bonds already larger than `max_bond_dim` are left unchanged, not truncated.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::ResidualEnrichment;
    /// assert_eq!(ResidualEnrichment::default().with_max_bond_dim(8).max_bond_dim, Some(8));
    /// ```
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = Some(max_bond_dim);
        self
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.max_added >= 1,
            "ResidualEnrichment::max_added must be at least 1"
        );
        anyhow::ensure!(
            self.cutoff.is_finite() && self.cutoff >= 0.0,
            "ResidualEnrichment::cutoff must be finite and nonnegative, got {}",
            self.cutoff
        );
        anyhow::ensure!(
            self.max_bond_dim != Some(0),
            "ResidualEnrichment::max_bond_dim must be at least 1"
        );
        Ok(())
    }
}

/// Options for one-site ALS or two-site MALS linear solves.
///
/// Two-site updates can adapt bond dimensions. One-site updates keep the
/// initial bond spaces unless [`ResidualEnrichment`] is enabled.
///
/// Each local solver's settings have exactly one owner: GMRES is configured by
/// the `gmres_*` fields, CG and BiCGSTAB by the options inside
/// [`LocalSolver::Cg`] and [`LocalSolver::BiCgStab`]. Neither is a view of the
/// other. Because the `gmres_*` fields would have no effect with another
/// solver, [`Self::validate_local_solver`] rejects changed `gmres_*` values
/// when CG or BiCGSTAB is selected. Invalid options are always errors; no value
/// is clamped.
///
/// # Examples
/// ```
/// use tensor4all_treetn::LinsolveOptions;
/// let options = LinsolveOptions::new(3).with_nsite(1);
/// assert_eq!(options.nsite, 1);
/// assert_eq!(options.nfullsweeps, 3);
/// ```
#[derive(Debug, Clone)]
pub struct LinsolveOptions {
    /// Number of full sweeps to perform.
    ///
    /// A full sweep visits each edge twice (forward and backward) using an Euler tour.
    pub nfullsweeps: usize,
    /// Number of tensors optimized at once: `1` for ALS, `2` for MALS (default).
    ///
    /// One-site ALS grows bonds only with [`Self::enrichment`]. Exact QR may
    /// remove structurally redundant dimensions. Use two-site updates or
    /// enrichment when the required ranks are unknown.
    pub nsite: usize,
    /// Residual-based bond enrichment for one-site ALS. Default: `None`.
    ///
    /// Valid only with `nsite = 1`.
    pub enrichment: Option<ResidualEnrichment>,
    /// Truncation options for two-site factorization.
    ///
    /// Explicit bond caps or SVD policies are invalid with `nsite = 1`.
    pub truncation: TruncationOptions,
    /// Local Krylov solver; GMRES by default. CG requires the effective
    /// operator `a0 I + a1 A` to be Hermitian positive-definite.
    pub local_solver: LocalSolver,
    /// Tolerance for GMRES convergence; must be finite and positive, because a
    /// GMRES solve stops when its residual is strictly below this value.
    ///
    /// The `gmres_*` fields configure [`LocalSolver::Gmres`] only. With any other
    /// local solver they must keep their default values; a changed value is
    /// rejected by [`crate::square_linsolve`] instead of being ignored.
    pub gmres_tol: f64,
    /// Residual tolerance convention for GMRES convergence.
    pub gmres_tolerance_mode: GmresToleranceMode,
    /// Maximum number of GMRES restart cycles per local solve.
    ///
    /// This matches KrylovKit's `maxiter` convention. The maximum number of
    /// operator expansion steps is roughly `gmres_max_restarts * gmres_restart_dim`.
    pub gmres_max_restarts: usize,
    /// GMRES restart cycle length.
    pub gmres_restart_dim: usize,
    /// Coefficient a₀ in (a₀ + a₁ * A) * x = b.
    pub a0: AnyScalar,
    /// Coefficient a₁ in (a₀ + a₁ * A) * x = b.
    pub a1: AnyScalar,
    /// Convergence tolerance for early termination.
    ///
    /// If `Some(tol)`, stop when the relative residual is below `tol`. With
    /// [`ResidualCheck::RandomProbe`], the early-stop test still uses the full
    /// residual, but the post-sweep probe overwrites the reported `residual`
    /// and `converged`.
    pub convergence_tol: Option<f64>,
    /// How to compute the true residual (per-sweep under `convergence_tol` and
    /// after the final sweep).
    ///
    /// Defaults to [`ResidualCheck::Full`] with [`ApplyOptions::naive()`].
    /// Setting [`ResidualCheck::Off`] skips the extra post-sweep operator
    /// application when `convergence_tol` is `None`. Setting
    /// [`ResidualCheck::RandomProbe`] replaces the post-sweep residual with a
    /// randomized estimate that never forms `A x`.
    pub residual_check: ResidualCheck,
}

pub(crate) const DEFAULT_GMRES_TOL: f64 = 1e-10;
pub(crate) const DEFAULT_GMRES_MAX_RESTARTS: usize = 100;
pub(crate) const DEFAULT_GMRES_RESTART_DIM: usize = 30;

impl Default for LinsolveOptions {
    fn default() -> Self {
        Self {
            nfullsweeps: 5,
            nsite: 2,
            enrichment: None,
            truncation: TruncationOptions::default(),
            local_solver: LocalSolver::default(),
            gmres_tol: DEFAULT_GMRES_TOL,
            gmres_tolerance_mode: GmresToleranceMode::Relative,
            gmres_max_restarts: DEFAULT_GMRES_MAX_RESTARTS,
            gmres_restart_dim: DEFAULT_GMRES_RESTART_DIM,
            a0: AnyScalar::new_real(0.0),
            a1: AnyScalar::new_real(1.0),
            convergence_tol: None,
            residual_check: ResidualCheck::default(),
        }
    }
}

impl LinsolveOptions {
    /// Create new options with specified number of full sweeps.
    pub fn new(nfullsweeps: usize) -> Self {
        Self {
            nfullsweeps,
            ..Default::default()
        }
    }

    /// Set number of full sweeps.
    pub fn with_nfullsweeps(mut self, nfullsweeps: usize) -> Self {
        self.nfullsweeps = nfullsweeps;
        self
    }

    /// Choose one-site ALS (`1`) or two-site MALS (`2`, the default).
    ///
    /// One-site ALS uses the initial bond spaces without SVD truncation; it can
    /// fail to converge if those spaces are too small, unless
    /// [`Self::with_enrichment`] lets it grow them. QR can
    /// remove structurally redundant dimensions. Invalid values and one-site
    /// truncation controls are rejected by [`crate::square_linsolve`].
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::LinsolveOptions;
    /// assert_eq!(LinsolveOptions::default().with_nsite(1).nsite, 1);
    /// ```
    pub fn with_nsite(mut self, nsite: usize) -> Self {
        self.nsite = nsite;
        self
    }

    /// Enable residual-based bond enrichment for one-site ALS.
    ///
    /// Requires `nsite = 1`; [`crate::square_linsolve`] rejects enrichment
    /// with two-site updates.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treetn::{LinsolveOptions, ResidualEnrichment};
    /// let options = LinsolveOptions::new(2)
    ///     .with_nsite(1)
    ///     .with_enrichment(ResidualEnrichment::default());
    /// assert_eq!(options.enrichment, Some(ResidualEnrichment::default()));
    /// ```
    pub fn with_enrichment(mut self, enrichment: ResidualEnrichment) -> Self {
        self.enrichment = Some(enrichment);
        self
    }

    pub(crate) fn validate_convergence_tol(&self) -> anyhow::Result<()> {
        if let Some(tol) = self.convergence_tol {
            anyhow::ensure!(
                tol.is_finite() && tol >= 0.0,
                "LinsolveOptions::convergence_tol must be finite and nonnegative, got {tol}"
            );
        }
        Ok(())
    }

    pub(crate) fn validate_update_mode(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            matches!(self.nsite, 1 | 2),
            "linsolve supports nsite=1 or nsite=2, got nsite={}",
            self.nsite
        );
        anyhow::ensure!(
            self.nsite != 1
                || (self.truncation.max_bond_dim().is_none()
                    && self.truncation.svd_policy().is_none()),
            "one-site ALS does not truncate bonds; use nsite=2 for max_bond_dim or svd_policy"
        );
        if let Some(enrichment) = &self.enrichment {
            anyhow::ensure!(
                self.nsite == 1,
                "residual enrichment applies only to one-site ALS (nsite=1); \
                 two-site MALS adapts bond dimensions by itself"
            );
            enrichment.validate()?;
        }
        Ok(())
    }

    /// Set truncation options.
    pub fn with_truncation(mut self, truncation: TruncationOptions) -> Self {
        self.truncation = truncation;
        self
    }

    /// Set maximum bond dimension.
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.truncation = self.truncation.with_max_bond_dim(max_bond_dim);
        self
    }

    /// Set the SVD truncation policy used by TreeTN truncation steps.
    pub fn with_svd_policy(mut self, policy: SvdTruncationPolicy) -> Self {
        self.truncation = self.truncation.with_svd_policy(policy);
        self
    }

    /// Select the local solver and its native options; GMRES is the default.
    ///
    /// CG requires a Hermitian positive-definite effective operator; BiCGSTAB
    /// and GMRES accept general systems. Native CG/BiCGSTAB options determine
    /// tolerances and budgets. The `gmres_*` settings apply only to GMRES. With
    /// CG or BiCGSTAB a `gmres_*` setting would have no effect, so it must keep
    /// its default: a changed value, set before or after this call, makes
    /// [`Self::validate_local_solver`] and [`crate::square_linsolve`] fail.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::krylov::{BiCgStabOptions, CgOptions};
    /// use tensor4all_treetn::{LinsolveOptions, LocalSolver};
    /// let options = LinsolveOptions::new(3)
    ///     .with_local_solver(LocalSolver::BiCgStab(BiCgStabOptions::default()));
    /// assert!(matches!(options.local_solver, LocalSolver::BiCgStab(_)));
    ///
    /// // A GMRES tolerance cannot apply to CG, so it is rejected, not ignored.
    /// let mixed = LinsolveOptions::new(2)
    ///     .with_gmres_tol(1e-12)
    ///     .with_local_solver(LocalSolver::Cg(CgOptions::default()));
    /// let error = mixed.validate_local_solver().unwrap_err();
    /// assert!(format!("{error:?}").contains("gmres_tol configures LocalSolver::Gmres only"));
    /// ```
    pub fn with_local_solver(mut self, local_solver: LocalSolver) -> Self {
        self.local_solver = local_solver;
        self
    }

    /// Set GMRES tolerance.
    pub fn with_gmres_tol(mut self, tol: f64) -> Self {
        self.gmres_tol = tol;
        self
    }

    /// Set the residual tolerance convention for GMRES.
    pub fn with_gmres_tolerance_mode(mut self, mode: GmresToleranceMode) -> Self {
        self.gmres_tolerance_mode = mode;
        self
    }

    /// Use relative residual convergence for GMRES.
    pub fn with_gmres_relative_tolerance(mut self) -> Self {
        self.gmres_tolerance_mode = GmresToleranceMode::Relative;
        self
    }

    /// Use absolute residual convergence for GMRES.
    pub fn with_gmres_absolute_tolerance(mut self) -> Self {
        self.gmres_tolerance_mode = GmresToleranceMode::Absolute;
        self
    }

    /// Set maximum number of GMRES restart cycles.
    ///
    /// This follows KrylovKit's `maxiter` convention.
    pub fn with_gmres_max_restarts(mut self, max_restarts: usize) -> Self {
        self.gmres_max_restarts = max_restarts;
        self
    }

    /// Set GMRES restart cycle length.
    pub fn with_gmres_restart_dim(mut self, dim: usize) -> Self {
        self.gmres_restart_dim = dim;
        self
    }

    /// Set coefficients a₀ and a₁.
    pub fn with_coefficients<A0, A1>(mut self, a0: A0, a1: A1) -> Self
    where
        A0: Into<AnyScalar>,
        A1: Into<AnyScalar>,
    {
        self.a0 = a0.into();
        self.a1 = a1.into();
        self
    }

    /// Set convergence tolerance for early termination.
    ///
    /// The sweep stops once the relative true residual is below `tol`, which
    /// must be finite and nonnegative; [`crate::square_linsolve`] rejects other
    /// values.
    pub fn with_convergence_tol(mut self, tol: f64) -> Self {
        self.convergence_tol = Some(tol);
        self
    }

    /// Configure how `square_linsolve` evaluates the true residual.
    ///
    /// Use [`ResidualCheck::Off`] when the caller only needs the swept solution
    /// and wants to avoid the extra post-solve operator application (a residual
    /// is still evaluated if `convergence_tol` is enabled). Use
    /// [`ResidualCheck::full`] with a truncated [`ApplyOptions`] to bound memory
    /// during residual checks. Use [`ResidualCheck::random_probe`] when even a
    /// truncated `A x` is too expensive; the resulting ratio is an estimate,
    /// not a bound, and its tolerance marks the result as converged or not.
    pub fn with_residual_check(mut self, residual_check: ResidualCheck) -> Self {
        self.residual_check = residual_check;
        self
    }
}

#[cfg(test)]
mod tests;

/// Residual enrichment refused a two-site residual whose entries span more
/// binary orders of magnitude than one power-of-two rescaling can keep as
/// normal `f64` values; see
/// [Supported residual range](ResidualEnrichment#supported-residual-range).
///
/// A one-site ALS sweep with [`ResidualEnrichment`] returns it in the error's
/// source chain (find it with `anyhow::Error::chain` and `downcast_ref`).
/// Rescale the problem, or use a cutoff large enough that the entries which
/// would be lost cannot matter.
///
/// # Examples
/// ```
/// use tensor4all_treetn::{ResidualEnrichment, ResidualEnrichmentRangeError};
/// let error = ResidualEnrichmentRangeError {
///     largest: f64::MAX,
///     smallest: f64::from_bits(1),
///     spread: 2097,
///     max_spread: ResidualEnrichment::MAX_RESIDUAL_SPREAD,
///     shift: -1023,
/// };
/// assert!(error.spread > error.max_spread);
/// assert!(error.to_string().contains("2097"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error(
    "residual enrichment: the residual entries span {spread} binary orders of magnitude \
     (largest modulus {largest:e}, smallest nonzero {smallest:e}), more than the \
     supported {max_spread}; rescaling by 2^{shift} would lose the entry of modulus {smallest:e}"
)]
pub struct ResidualEnrichmentRangeError {
    /// Largest entry modulus of the residual (infinite when a complex entry's
    /// finite parts give a modulus above `f64::MAX`).
    pub largest: f64,
    /// Smallest nonzero entry modulus of the residual: the entry that would
    /// be lost (for a complex entry, a lower bound within a few ulps).
    pub smallest: f64,
    /// `floor(log2 largest) - floor(log2 smallest)`.
    pub spread: i32,
    /// The supported spread, [`ResidualEnrichment::MAX_RESIDUAL_SPREAD`].
    pub max_spread: i32,
    /// Exponent `k` of the rescaling factor `2^k` that would have been used.
    pub shift: i32,
}
