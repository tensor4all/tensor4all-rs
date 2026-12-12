//! Private growth workspace for the triangular factors of [`super::IncrementalQr`].
//!
//! `R` and `R^{-†}` grow in both dimensions on every full-rank append. In a
//! compact column-major [`Matrix`] a row-count change moves every column, so
//! the old representation re-allocated and copied the whole factor on each
//! append (O(final_size²) total copies over an adaptive SRC sweep, #696).
//!
//! [`GrowthMatrix`] stores the factor column-major with a leading dimension
//! `ld >= nrows`. Rows `nrows..ld` of every stored column are kept zero, so
//! adding rows only bumps `nrows` while the capacity lasts, and adding columns
//! appends to the end of the flat buffer. When the rows outgrow `ld`, the
//! buffer is re-laid out once with a geometrically larger `ld`, which keeps the
//! total relayout cost linear in the final factor size.
//!
//! The workspace is private to the incremental QR state: public accessors
//! compact it back into a [`Matrix`] on demand, and backend products read the
//! padded block in place through [`crate::matrix::mat_mul_strided_rhs_in`].

use anyhow::anyhow;
use num_traits::Zero;

use crate::backend::BackendLinalgError;
use crate::matrix::Matrix;

/// Column-major matrix with spare row capacity (leading dimension `ld`).
#[derive(Debug, Clone)]
pub(super) struct GrowthMatrix<T> {
    /// `ncols` columns of `ld` values each; rows `nrows..ld` are zero.
    data: Vec<T>,
    ld: usize,
    nrows: usize,
    ncols: usize,
}

impl<T> GrowthMatrix<T>
where
    T: Copy + Zero,
{
    /// Adopt a compact matrix without copying (`ld == nrows`).
    pub(super) fn from_matrix(matrix: Matrix<T>) -> Self {
        let nrows = matrix.nrows();
        let ncols = matrix.ncols();
        Self {
            data: matrix.into_col_major_vec(),
            ld: nrows,
            nrows,
            ncols,
        }
    }

    pub(super) fn nrows(&self) -> usize {
        self.nrows
    }

    pub(super) fn ncols(&self) -> usize {
        self.ncols
    }

    /// Leading dimension of the padded column-major buffer.
    pub(super) fn ld(&self) -> usize {
        self.ld
    }

    /// The padded column-major buffer (`ncols` columns of `ld` values).
    pub(super) fn as_padded_slice(&self) -> &[T] {
        &self.data
    }

    #[cfg(test)]
    pub(super) fn get(&self, row: usize, column: usize) -> T {
        debug_assert!(row < self.nrows && column < self.ncols);
        self.data[row + self.ld * column]
    }

    pub(super) fn set(&mut self, row: usize, column: usize, value: T) {
        debug_assert!(row < self.nrows && column < self.ncols);
        self.data[row + self.ld * column] = value;
    }

    /// Copy the logical `nrows x ncols` block into a compact [`Matrix`].
    pub(super) fn to_matrix(&self) -> Matrix<T> {
        let len = self.nrows * self.ncols;
        let data = if self.ld == self.nrows {
            self.data[..len].to_vec()
        } else {
            let mut data = Vec::with_capacity(len);
            for column in self.data.chunks_exact(self.ld).take(self.ncols) {
                data.extend_from_slice(&column[..self.nrows]);
            }
            data
        };
        Matrix::from_col_major_vec(self.nrows, self.ncols, data)
    }

    /// Grow the logical row count to `rows`; the new rows read as zero in every
    /// existing column.
    pub(super) fn grow_rows(&mut self, rows: usize) -> Result<(), BackendLinalgError> {
        debug_assert!(rows >= self.nrows);
        if rows > self.ld {
            let ld = rows.max(self.ld.saturating_mul(2));
            let len = ld
                .checked_mul(self.ncols)
                .ok_or_else(|| anyhow!("incremental QR workspace size overflows usize"))?;
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|error| anyhow!("incremental QR workspace allocation failed: {error}"))?;
            for column in self.data.chunks_exact(self.ld.max(1)).take(self.ncols) {
                data.extend_from_slice(&column[..self.nrows]);
                data.resize(data.len() + (ld - self.nrows), T::zero());
            }
            if self.ld == 0 {
                data.resize(len, T::zero());
            }
            self.data = data;
            self.ld = ld;
        }
        self.nrows = rows;
        Ok(())
    }

    /// Append `count` zero columns and return the index of the first one.
    pub(super) fn push_zero_columns(&mut self, count: usize) -> Result<usize, BackendLinalgError> {
        let first = self.ncols;
        let ncols = first
            .checked_add(count)
            .ok_or_else(|| anyhow!("incremental QR workspace column count overflows usize"))?;
        let len = self
            .ld
            .checked_mul(ncols)
            .ok_or_else(|| anyhow!("incremental QR workspace size overflows usize"))?;
        self.data
            .try_reserve(len.saturating_sub(self.data.len()))
            .map_err(|error| anyhow!("incremental QR workspace allocation failed: {error}"))?;
        self.data.resize(len, T::zero());
        self.ncols = ncols;
        Ok(first)
    }
}

#[cfg(test)]
mod tests;
