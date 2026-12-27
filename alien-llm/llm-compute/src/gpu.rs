// GPU backend abstraction (Pure Rust foundation)
// Provides backend interfaces, memory management, CPU fallback, CUDA/Metal backend stubs,
// and a distributed data-parallel simulation.

use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Metal,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendKind::Cpu => write!(f, "cpu"),
            BackendKind::Cuda => write!(f, "cuda"),
            BackendKind::Metal => write!(f, "metal"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ComputeError {
    Unavailable(String),
    InvalidInput(String),
    OutOfMemory(String),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComputeError::Unavailable(s) => write!(f, "backend unavailable: {s}"),
            ComputeError::InvalidInput(s) => write!(f, "invalid input: {s}"),
            ComputeError::OutOfMemory(s) => write!(f, "out of memory: {s}"),
        }
    }
}
impl std::error::Error for ComputeError {}

pub type Result<T> = std::result::Result<T, ComputeError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferId(pub u64);

#[derive(Clone, Debug)]
pub struct DeviceBuffer {
    pub id: BufferId,
    pub len: usize,
    pub bytes: usize,
}

/// Simple GPU-style memory manager (buffer pool / allocator simulation).
#[derive(Clone, Debug)]
pub struct MemoryManager {
    next_id: u64,
    pub capacity_bytes: usize,
    pub used_bytes: usize,
    buffers: BTreeMap<BufferId, Vec<f32>>,
    free_pool: BTreeMap<usize, Vec<Vec<f32>>>, // by len
}

impl MemoryManager {
    pub fn new(capacity_bytes: usize) -> Self {
        Self { next_id: 1, capacity_bytes, used_bytes: 0, buffers: BTreeMap::new(), free_pool: BTreeMap::new() }
    }

    pub fn alloc(&mut self, len: usize) -> Result<BufferId> {
        let bytes = len.saturating_mul(std::mem::size_of::<f32>());
        if self.used_bytes + bytes > self.capacity_bytes {
            return Err(ComputeError::OutOfMemory(format!("need {} bytes, have {} free", bytes, self.capacity_bytes - self.used_bytes)));
        }
        let data = if let Some(pool) = self.free_pool.get_mut(&len) {
            pool.pop().unwrap_or_else(|| vec![0.0; len])
        } else {
            vec![0.0; len]
        };
        let id = BufferId(self.next_id);
        self.next_id += 1;
        self.used_bytes += bytes;
        self.buffers.insert(id, data);
        Ok(id)
    }

    pub fn free(&mut self, id: BufferId) -> Result<()> {
        let buf = self.buffers.remove(&id).ok_or_else(|| ComputeError::InvalidInput("unknown buffer".into()))?;
        let bytes = buf.len().saturating_mul(std::mem::size_of::<f32>());
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
        self.free_pool.entry(buf.len()).or_default().push(buf);
        Ok(())
    }

    pub fn write(&mut self, id: BufferId, data: &[f32]) -> Result<()> {
        let buf = self.buffers.get_mut(&id).ok_or_else(|| ComputeError::InvalidInput("unknown buffer".into()))?;
        if buf.len() != data.len() { return Err(ComputeError::InvalidInput("size mismatch".into())); }
        buf.copy_from_slice(data);
        Ok(())
    }

    pub fn read(&self, id: BufferId) -> Result<Vec<f32>> {
        let buf = self.buffers.get(&id).ok_or_else(|| ComputeError::InvalidInput("unknown buffer".into()))?;
        Ok(buf.clone())
    }

    pub fn stats(&self) -> (usize, usize, usize) {
        (self.capacity_bytes, self.used_bytes, self.buffers.len())
    }
}

pub trait ComputeBackend {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>>;
}

/// CPU backend (real implementation).
#[derive(Clone, Debug, Default)]
pub struct CpuBackend;
impl ComputeBackend for CpuBackend {
    fn kind(&self) -> BackendKind { BackendKind::Cpu }
    fn name(&self) -> &'static str { "cpu" }
    fn is_available(&self) -> bool { true }
    fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        if a.len() != m*k || b.len() != k*n { return Err(ComputeError::InvalidInput("matmul shape mismatch".into())); }
        let mut out = vec![0.0f32; m*n];
        for i in 0..m {
            for p in 0..k {
                let av = a[i*k + p];
                for j in 0..n {
                    out[i*n + j] += av * b[p*n + j];
                }
            }
        }
        Ok(out)
    }
}

/// CUDA backend stub (interface/foundation; real CUDA execution requires platform driver bindings).
#[derive(Clone, Debug, Default)]
pub struct CudaBackend;
impl ComputeBackend for CudaBackend {
    fn kind(&self) -> BackendKind { BackendKind::Cuda }
    fn name(&self) -> &'static str { "cuda" }
    fn is_available(&self) -> bool { cfg!(feature = "cuda") && false } // feature gate exists; real CUDA runtime binding not wired
    fn matmul(&self, _a: &[f32], _b: &[f32], _m: usize, _k: usize, _n: usize) -> Result<Vec<f32>> {
        Err(ComputeError::Unavailable("CUDA runtime not available in this pure-Rust build".into()))
    }
}

/// Metal backend stub (interface/foundation; real Metal execution requires macOS platform bindings).
#[derive(Clone, Debug, Default)]
pub struct MetalBackend;
impl ComputeBackend for MetalBackend {
    fn kind(&self) -> BackendKind { BackendKind::Metal }
    fn name(&self) -> &'static str { "metal" }
    fn is_available(&self) -> bool { cfg!(feature = "metal") && false } // feature gate exists; real Metal runtime binding not wired
    fn matmul(&self, _a: &[f32], _b: &[f32], _m: usize, _k: usize, _n: usize) -> Result<Vec<f32>> {
        Err(ComputeError::Unavailable("Metal runtime not available in this pure-Rust build".into()))
    }
}

/// Select best available backend (CUDA > Metal > CPU).
pub fn select_backend(preferred: Option<BackendKind>) -> Box<dyn ComputeBackend> {
    let cuda = CudaBackend::default();
    let metal = MetalBackend::default();
    let cpu = CpuBackend::default();
    if let Some(p) = preferred {
        return match p {
            BackendKind::Cuda if cuda.is_available() => Box::new(cuda),
            BackendKind::Metal if metal.is_available() => Box::new(metal),
            _ => Box::new(cpu),
        };
    }
    if cuda.is_available() { return Box::new(cuda); }
    if metal.is_available() { return Box::new(metal); }
    Box::new(cpu)
}

/// Distributed data-parallel foundation: gradient bucket for all-reduce.
#[derive(Clone, Debug)]
pub struct GradientBucket {
    pub grads: Vec<f32>,
}

impl GradientBucket {
    pub fn new(size: usize) -> Self { Self { grads: vec![0.0; size] } }
    pub fn add(&mut self, other: &[f32]) {
        assert_eq!(self.grads.len(), other.len());
        for (g, o) in self.grads.iter_mut().zip(other.iter()) { *g += *o; }
    }
}

/// Simulated synchronous all-reduce (sum then average) across workers.
pub fn all_reduce_average(buckets: &mut [GradientBucket]) {
    if buckets.is_empty() { return; }
    let n = buckets.len();
    let len = buckets[0].grads.len();
    let mut sum = vec![0.0f32; len];
    for b in buckets.iter() {
        for i in 0..len { sum[i] += b.grads[i]; }
    }
    for v in &mut sum { *v /= n as f32; }
    for b in buckets.iter_mut() {
        b.grads.copy_from_slice(&sum);
    }
}

/// Performance helper: reusable scratch buffer to avoid repeated allocations.
#[derive(Clone, Debug, Default)]
pub struct ScratchPool {
    pool: Vec<Vec<f32>>,
}
impl ScratchPool {
    pub fn new() -> Self { Self { pool: Vec::new() } }
    pub fn take(&mut self, len: usize) -> Vec<f32> {
        if let Some(pos) = self.pool.iter().position(|v| v.len() == len) {
            return self.pool.swap_remove(pos);
        }
        vec![0.0; len]
    }
    pub fn give_back(&mut self, mut buf: Vec<f32>) {
        buf.fill(0.0);
        self.pool.push(buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_backend_matmul_and_selection() {
        let backend = select_backend(None);
        assert_eq!(backend.kind(), BackendKind::Cpu);
        let a = vec![1.0,2.0,3.0,4.0];
        let b = vec![5.0,6.0,7.0,8.0];
        let c = backend.matmul(&a, &b, 2, 2, 2).unwrap();
        assert_eq!(c, vec![19.0,22.0,43.0,50.0]);
    }

    #[test]
    fn cuda_metal_stubs_report_unavailable() {
        let cuda = CudaBackend::default();
        let metal = MetalBackend::default();
        assert!(!cuda.is_available());
        assert!(!metal.is_available());
        assert!(cuda.matmul(&[1.0], &[1.0], 1,1,1).is_err());
        assert!(metal.matmul(&[1.0], &[1.0], 1,1,1).is_err());
    }

    #[test]
    fn memory_manager_alloc_free_reuse() {
        let mut mm = MemoryManager::new(1024);
        let id = mm.alloc(16).unwrap();
        mm.write(id, &[1.0; 16]).unwrap();
        assert_eq!(mm.read(id).unwrap()[0], 1.0);
        mm.free(id).unwrap();
        let id2 = mm.alloc(16).unwrap(); // reuse
        assert!(mm.read(id2).unwrap().iter().all(|&v| v == 0.0 || v == 1.0));
        let (_cap, _used, active) = mm.stats();
        assert_eq!(active, 1);
    }

    #[test]
    fn tcp_transport_all_reduce_average() {
        let addr = "127.0.0.1:34567";
        let grad_len = 3;
        let coordinator = thread::spawn(move || run_tcp_all_reduce_coordinator(addr, 2, grad_len).unwrap());
        // give listener time
        std::thread::sleep(std::time::Duration::from_millis(50));
        let mut h1 = thread::spawn(move || {
            let mut t = TcpWorkerTransport::connect("127.0.0.1:34567").unwrap();
            let mut b = GradientBucket { grads: vec![1.0,2.0,3.0] };
            t.all_reduce_average(&mut b).unwrap();
            b.grads
        });
        let mut h2 = thread::spawn(move || {
            let mut t = TcpWorkerTransport::connect("127.0.0.1:34567").unwrap();
            let mut b = GradientBucket { grads: vec![3.0,4.0,5.0] };
            t.all_reduce_average(&mut b).unwrap();
            b.grads
        });
        let g1 = h1.join().unwrap();
        let g2 = h2.join().unwrap();
        coordinator.join().unwrap();
        assert_eq!(g1, vec![2.0,3.0,4.0]);
        assert_eq!(g2, vec![2.0,3.0,4.0]);
    }
    #[test]
    fn distributed_all_reduce_average() {
        let mut b1 = GradientBucket { grads: vec![1.0, 2.0, 3.0] };
        let mut b2 = GradientBucket { grads: vec![3.0, 4.0, 5.0] };
        all_reduce_average(&mut [b1.clone(), b2.clone()]);
        // test function with mutable slice
        let mut buckets = vec![b1, b2];
        all_reduce_average(&mut buckets);
        assert_eq!(buckets[0].grads, vec![2.0, 3.0, 4.0]);
        assert_eq!(buckets[1].grads, vec![2.0, 3.0, 4.0]);
    }
}

// --- Distributed training transport (N6) ---
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

pub trait GradientTransport {
    fn all_reduce_average(&mut self, bucket: &mut GradientBucket) -> Result<()>;
}

/// TCP coordinator performs synchronous all-reduce for N workers.
pub fn run_tcp_all_reduce_coordinator(addr: &str, workers: usize, grad_len: usize) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let mut streams: Vec<TcpStream> = Vec::new();
    while streams.len() < workers {
        let (s, _) = listener.accept()?;
        streams.push(s);
    }
    // gather
    let mut sum = vec![0.0f32; grad_len];
    for s in &mut streams {
        let mut buf = vec![0u8; grad_len * 4];
        s.read_exact(&mut buf)?;
        for i in 0..grad_len {
            let mut bytes=[0u8;4]; bytes.copy_from_slice(&buf[i*4..i*4+4]);
            sum[i] += f32::from_le_bytes(bytes);
        }
    }
    for v in &mut sum { *v /= workers as f32; }
    // broadcast
    let mut out = vec![0u8; grad_len*4];
    for i in 0..grad_len { out[i*4..i*4+4].copy_from_slice(&sum[i].to_le_bytes()); }
    for s in &mut streams { s.write_all(&out)?; s.flush()?; }
    Ok(())
}

pub struct TcpWorkerTransport {
    stream: TcpStream,
}
impl TcpWorkerTransport {
    pub fn connect(addr: &str) -> std::io::Result<Self> { Ok(Self { stream: TcpStream::connect(addr)? }) }
}
impl GradientTransport for TcpWorkerTransport {
    fn all_reduce_average(&mut self, bucket: &mut GradientBucket) -> Result<()> {
        let mut out = vec![0u8; bucket.grads.len()*4];
        for (i,v) in bucket.grads.iter().enumerate() { out[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); }
        self.stream.write_all(&out).map_err(|e| ComputeError::InvalidInput(e.to_string()))?;
        self.stream.flush().map_err(|e| ComputeError::InvalidInput(e.to_string()))?;
        let mut buf = vec![0u8; bucket.grads.len()*4];
        self.stream.read_exact(&mut buf).map_err(|e| ComputeError::InvalidInput(e.to_string()))?;
        for i in 0..bucket.grads.len() { let mut b=[0u8;4]; b.copy_from_slice(&buf[i*4..i*4+4]); bucket.grads[i]=f32::from_le_bytes(b); }
        Ok(())
    }
}
