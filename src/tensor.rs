use crate::error::{NyrakError, Result};

/// Contiguous row-major FP32 tensor with checked shape metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    /// Creates a new tensor from owned data and shape, checking element count.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        let expected = checked_numel(&shape)?;
        if data.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "Tensor::from_vec",
                expected: format!("{expected} elements for shape {shape:?}"),
                got: format!("{} elements", data.len()),
            });
        }
        Ok(Self { data, shape })
    }

    /// Creates a zero-initialized tensor with the given shape.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let numel = checked_numel(&shape)?;
        Ok(Self {
            data: vec![0.0; numel],
            shape,
        })
    }

    /// Returns the tensor dimensions.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the number of dimensions.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Returns total element count.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if the tensor holds zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns an immutable contiguous slice of backing elements.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Returns a mutable contiguous slice of backing elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Borrows this tensor as an immutable `TensorView`.
    #[inline]
    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            data: &self.data,
            shape: &self.shape,
        }
    }

    /// Borrows this tensor as a mutable `TensorViewMut`.
    #[inline]
    pub fn view_mut(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: &mut self.data,
            shape: &self.shape,
        }
    }

    /// Consumes the tensor and returns its backing `Vec<f32>`.
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }
}

/// Zero-copy immutable view over contiguous row-major FP32 data.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub data: &'a [f32],
    pub shape: &'a [usize],
}

impl<'a> TensorView<'a> {
    pub fn new(data: &'a [f32], shape: &'a [usize]) -> Result<Self> {
        let expected = checked_numel(shape)?;
        if data.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "TensorView::new",
                expected: format!("{expected} elements for shape {shape:?}"),
                got: format!("{} elements", data.len()),
            });
        }
        Ok(Self { data, shape })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns row `idx` of a 2D view `[rows, cols]`.
    pub fn row(&self, idx: usize) -> Result<&'a [f32]> {
        if self.shape.len() != 2 {
            return Err(NyrakError::ShapeMismatch {
                context: "TensorView::row",
                expected: "2D tensor".to_string(),
                got: format!("{}D tensor {:?}", self.shape.len(), self.shape),
            });
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        if idx >= rows {
            return Err(NyrakError::OutOfBounds {
                context: "TensorView::row",
                index: idx,
                len: rows,
            });
        }
        let start = idx * cols;
        Ok(&self.data[start..start + cols])
    }
}

/// Zero-copy mutable view over contiguous row-major FP32 data.
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    pub data: &'a mut [f32],
    pub shape: &'a [usize],
}

impl<'a> TensorViewMut<'a> {
    pub fn new(data: &'a mut [f32], shape: &'a [usize]) -> Result<Self> {
        let expected = checked_numel(shape)?;
        if data.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "TensorViewMut::new",
                expected: format!("{expected} elements for shape {shape:?}"),
                got: format!("{} elements", data.len()),
            });
        }
        Ok(Self { data, shape })
    }
}

/// Computes the product of dimensions with overflow checking.
pub fn checked_numel(shape: &[usize]) -> Result<usize> {
    let mut total = 1usize;
    for &dim in shape {
        total = total.checked_mul(dim).ok_or_else(|| NyrakError::InvalidData {
            context: "checked_numel",
            message: format!("dimension overflow for shape {shape:?}"),
        })?;
    }
    Ok(total)
}
