// llm-autograd crate - tape-based automatic differentiation (Pure Rust)

use llm_tensor::Tensor;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone)]
pub struct Var {
    pub data: Tensor,
    pub grad: Rc<RefCell<Option<Tensor>>>,
    pub node: Option<Rc<Node>>,
}

#[derive(Clone)]
pub enum Op {
    Add,
    Sub,
    Mul,
    MatMul,
    Relu,
    Sin,
    Cos,
    Exp,
    Log,
    Scale(f32),
    SumAll,
}

pub struct Node {
    pub op: Op,
    pub inputs: Vec<Var>,
    pub output: Var,
}

impl Var {
    pub fn leaf(t: Tensor) -> Self {
        Self { data: t, grad: Rc::new(RefCell::new(None)), node: None }
    }

    pub fn zero_grad(&self) { *self.grad.borrow_mut() = None; }

    pub fn accum_grad(&self, g: Tensor) {
        let mut slot = self.grad.borrow_mut();
        match &*slot {
            Some(existing) => *slot = Some(existing.add(&g)),
            None => *slot = Some(g),
        }
    }

    pub fn grad(&self) -> Option<Tensor> { self.grad.borrow().clone() }

    // ops
    pub fn add(&self, other: &Var) -> Var {
        record(Op::Add, vec![self.clone(), other.clone()], self.data.add(&other.data))
    }
    pub fn sub(&self, other: &Var) -> Var {
        record(Op::Sub, vec![self.clone(), other.clone()], self.data.sub(&other.data))
    }
    pub fn mul(&self, other: &Var) -> Var {
        record(Op::Mul, vec![self.clone(), other.clone()], self.data.mul(&other.data))
    }
    pub fn matmul(&self, other: &Var) -> Var {
        record(Op::MatMul, vec![self.clone(), other.clone()], self.data.matmul(&other.data))
    }
    pub fn relu(&self) -> Var {
        record(Op::Relu, vec![self.clone()], self.data.relu())
    }
    pub fn sin(&self) -> Var {
        record(Op::Sin, vec![self.clone()], self.data.sin())
    }
    pub fn cos(&self) -> Var {
        record(Op::Cos, vec![self.clone()], self.data.cos())
    }
    pub fn exp(&self) -> Var {
        let out = Tensor::new(self.data.shape.clone(), self.data.data.iter().map(|&x| x.exp()).collect());
        record(Op::Exp, vec![self.clone()], out)
    }
    pub fn log(&self) -> Var {
        let out = Tensor::new(self.data.shape.clone(), self.data.data.iter().map(|&x| (x.max(1e-12)).ln()).collect());
        record(Op::Log, vec![self.clone()], out)
    }
    pub fn scale(&self, s: f32) -> Var {
        let out = Tensor::new(self.data.shape.clone(), self.data.data.iter().map(|&x| x * s).collect());
        record(Op::Scale(s), vec![self.clone()], out)
    }
    /// Sum all elements into a scalar [1]
    pub fn sum_all(&self) -> Var {
        let s: f32 = self.data.data.iter().sum();
        record(Op::SumAll, vec![self.clone()], Tensor::new(vec![1], vec![s]))
    }

    pub fn backward(&self) {
        self.backward_with_grad(Tensor::ones(self.data.shape.clone()));
    }

    pub fn backward_with_grad(&self, grad: Tensor) {
        self.accum_grad(grad);
        backward_node(self.node.clone());
    }
}

fn record(op: Op, inputs: Vec<Var>, out_data: Tensor) -> Var {
    let out = Var { data: out_data, grad: Rc::new(RefCell::new(None)), node: None };
    let node = Rc::new(Node { op, inputs, output: out.clone() });
    let mut v = out;
    v.node = Some(node.clone());
    v
}

fn backward_node(node: Option<Rc<Node>>) {
    let node = match node { Some(n) => n, None => return };
    let out_grad = match node.output.grad.borrow().clone() {
        Some(g) => g,
        None => return,
    };
    match node.op.clone() {
        Op::Add => {
            node.inputs[0].accum_grad(out_grad.clone());
            node.inputs[1].accum_grad(out_grad.clone());
        }
        Op::Sub => {
            node.inputs[0].accum_grad(out_grad.clone());
            node.inputs[1].accum_grad(scale_t(&out_grad, -1.0));
        }
        Op::Mul => {
            node.inputs[0].accum_grad(node.inputs[1].data.clone().mul(&out_grad));
            node.inputs[1].accum_grad(node.inputs[0].data.clone().mul(&out_grad));
        }
        Op::MatMul => {
            let a = &node.inputs[0].data;
            let b = &node.inputs[1].data;
            let dc = &out_grad;
            let ga = dc.matmul(&b.transpose());
            let gb = a.transpose().matmul(dc);
            node.inputs[0].accum_grad(ga);
            node.inputs[1].accum_grad(gb);
        }
        Op::Relu => {
            let mask: Vec<f32> = node.inputs[0].data.data.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
            let m = Tensor::new(node.inputs[0].data.shape.clone(), mask);
            node.inputs[0].accum_grad(m.mul(&out_grad));
        }
        Op::Sin => {
            node.inputs[0].accum_grad(node.inputs[0].data.clone().cos().mul(&out_grad));
        }
        Op::Cos => {
            let g = node.inputs[0].data.clone().sin().mul(&out_grad);
            node.inputs[0].accum_grad(scale_t(&g, -1.0));
        }
        Op::Exp => {
            // d/dx exp(x) = exp(x)
            node.inputs[0].accum_grad(node.output.data.clone().mul(&out_grad));
        }
        Op::Log => {
            // d/dx log(x) = 1/x
            let inv: Vec<f32> = node.inputs[0].data.data.iter().map(|&x| 1.0 / x.max(1e-12)).collect();
            let inv_t = Tensor::new(node.inputs[0].data.shape.clone(), inv);
            node.inputs[0].accum_grad(inv_t.mul(&out_grad));
        }
        Op::Scale(s) => {
            node.inputs[0].accum_grad(scale_t(&out_grad, s));
        }
        Op::SumAll => {
            // broadcast scalar grad to input shape
            let g = out_grad.data.get(0).copied().unwrap_or(1.0);
            let t = Tensor::new(node.inputs[0].data.shape.clone(), vec![g; node.inputs[0].data.numel()]);
            node.inputs[0].accum_grad(t);
        }
    }
    for inp in &node.inputs {
        backward_node(inp.node.clone());
    }
}

fn scale_t(t: &Tensor, s: f32) -> Tensor {
    Tensor::new(t.shape.clone(), t.data.iter().map(|&x| x * s).collect())
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grad_add() {
        let x = Var::leaf(Tensor::new(vec![2], vec![1.0, 2.0]));
        let y = Var::leaf(Tensor::new(vec![2], vec![3.0, 4.0]));
        let z = x.add(&y);
        z.backward();
        assert_eq!(x.grad().unwrap().data, vec![1.0, 1.0]);
        assert_eq!(y.grad().unwrap().data, vec![1.0, 1.0]);
    }
    #[test]
    fn grad_mul() {
        let x = Var::leaf(Tensor::new(vec![1], vec![2.0]));
        let y = Var::leaf(Tensor::new(vec![1], vec![3.0]));
        let z = x.mul(&y);
        z.backward();
        assert_eq!(x.grad().unwrap().data, vec![3.0]);
        assert_eq!(y.grad().unwrap().data, vec![2.0]);
    }
    #[test]
    fn grad_matmul() {
        let a = Var::leaf(Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
        let b = Var::leaf(Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]));
        let c = a.matmul(&b);
        c.backward();
        assert!(a.grad().is_some());
    }
    #[test]
    fn grad_exp_log_scale() {
        let x = Var::leaf(Tensor::new(vec![2], vec![0.0, 1.0]));
        let y = x.exp().log().scale(2.0).sum_all();
        y.backward();
        let g = x.grad().unwrap();
        // d/dx 2*log(exp(x)) = 2
        assert!((g.data[0] - 2.0).abs() < 1e-4);
        assert!((g.data[1] - 2.0).abs() < 1e-4);
    }
}
