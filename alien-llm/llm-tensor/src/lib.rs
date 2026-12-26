// llm-tensor crate - Pure Rust tensor engine

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub device: Device,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(numel, data.len(), "data length mismatch");
        Self { shape, data, device: Device::Cpu }
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self { shape, data: vec![0.0; numel], device: Device::Cpu }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self { shape, data: vec![1.0; numel], device: Device::Cpu }
    }

    pub fn numel(&self) -> usize { self.data.len() }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        let numel: usize = new_shape.iter().product();
        assert_eq!(numel, self.numel());
        Self { shape: new_shape, data: self.data.clone(), device: self.device }
    }

    pub fn transpose(&self) -> Self {
        assert_eq!(self.shape.len(), 2, "transpose requires 2D");
        let (m, n) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                out[j * m + i] = self.data[i * n + j];
            }
        }
        Self { shape: vec![n, m], data: out, device: self.device }
    }

    pub fn add(&self, other: &Tensor) -> Self {
        let (a, b) = broadcast(self, other);
        let data = a.data.iter().zip(b.data.iter()).map(|(x, y)| x + y).collect();
        Self { shape: a.shape, data, device: Device::Cpu }
    }

    pub fn sub(&self, other: &Tensor) -> Self {
        let (a, b) = broadcast(self, other);
        let data = a.data.iter().zip(b.data.iter()).map(|(x, y)| x - y).collect();
        Self { shape: a.shape, data, device: Device::Cpu }
    }

    pub fn mul(&self, other: &Tensor) -> Self {
        let (a, b) = broadcast(self, other);
        let data = a.data.iter().zip(b.data.iter()).map(|(x, y)| x * y).collect();
        Self { shape: a.shape, data, device: Device::Cpu }
    }

    pub fn div(&self, other: &Tensor) -> Self {
        let (a, b) = broadcast(self, other);
        let data = a.data.iter().zip(b.data.iter()).map(|(x, y)| x / y).collect();
        Self { shape: a.shape, data, device: Device::Cpu }
    }

    pub fn matmul(&self, other: &Tensor) -> Self {
        assert_eq!(self.shape.len(), 2);
        assert_eq!(other.shape.len(), 2);
        assert_eq!(self.shape[1], other.shape[0]);
        let (m, k) = (self.shape[0], self.shape[1]);
        let n = other.shape[1];
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for l in 0..k {
                    acc += self.data[i * k + l] * other.data[l * n + j];
                }
                out[i * n + j] = acc;
            }
        }
        Self { shape: vec![m, n], data: out, device: Device::Cpu }
    }

    pub fn relu(&self) -> Self {
        Self { shape: self.shape.clone(), data: self.data.iter().map(|&x| x.max(0.0)).collect(), device: self.device }
    }

    pub fn sin(&self) -> Self {
        Self { shape: self.shape.clone(), data: self.data.iter().map(|&x| x.sin()).collect(), device: self.device }
    }

    pub fn cos(&self) -> Self {
        Self { shape: self.shape.clone(), data: self.data.iter().map(|&x| x.cos()).collect(), device: self.device }
    }

    pub fn softmax(&self, axis: usize) -> Self {
        // supports last axis for 2D
        assert_eq!(axis, self.shape.len() - 1, "only last axis supported");
        let last = *self.shape.last().unwrap();
        let rows = self.numel() / last;
        let mut out = vec![0.0f32; self.numel()];
        for r in 0..rows {
            let base = r * last;
            let slice = &self.data[base..base + last];
            let maxv = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = slice.iter().map(|&x| (x - maxv).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (i, e) in exps.iter().enumerate() {
                out[base + i] = e / sum;
            }
        }
        Self { shape: self.shape.clone(), data: out, device: self.device }
    }

    pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }
}

fn broadcast(a: &Tensor, b: &Tensor) -> (Tensor, Tensor) {
    // simple: require same shape or scalar broadcast
    if a.shape == b.shape {
        return (a.clone(), b.clone());
    }
    // broadcast b to a if b is scalar
    if b.numel() == 1 {
        let data = vec![b.data[0]; a.numel()];
        return (a.clone(), Tensor { shape: a.shape.clone(), data, device: b.device });
    }
    if a.numel() == 1 {
        let data = vec![a.data[0]; b.numel()];
        return (Tensor { shape: b.shape.clone(), data, device: a.device }, b.clone());
    }
    panic!("incompatible shapes {:?} vs {:?}", a.shape, b.shape);
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, data={:?})", self.shape, self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basic() {
        let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let b = Tensor::ones(vec![2, 2]);
        let c = a.add(&b);
        assert_eq!(c.data, vec![2.0, 3.0, 4.0, 5.0]);
    }
    #[test]
    fn matmul() {
        let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let b = Tensor::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
        let c = a.matmul(&b);
        assert_eq!(c.data, vec![19.0, 22.0, 43.0, 50.0]);
    }
    #[test]
    fn softmax() {
        let a = Tensor::new(vec![1, 3], vec![1.0, 2.0, 3.0]);
        let s = a.softmax(1);
        let sum: f32 = s.data.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}
