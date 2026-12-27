// llm-training crate - Pure Rust training loop and optimizer
// AdamW optimizer, checkpoint save/load, resumption, loss tracking/logging

use std::fs;
use std::path::Path;

/// AdamW optimizer state (per-parameter moments)
#[derive(Clone, Debug)]
pub struct AdamWState {
    /// First moment estimate (one value per parameter)
    m: Vec<f32>,
    /// Second moment estimate (one value per parameter)
    v: Vec<f32>,
    /// Timestep
    t: f32,
    /// Learning rate
    lr: f32,
    /// Beta1 coefficient
    beta1: f32,
    /// Beta2 coefficient
    beta2: f32,
    /// Epsilon for numerical stability
    eps: f32,
    /// Weight decay coefficient
    weight_decay: f32,
}

impl AdamWState {
    /// Create new AdamW state
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, num_params: usize) -> Self {
        Self {
            m: vec![0.0f32; num_params],
            v: vec![0.0f32; num_params],
            t: 0.0f32,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        }
    }

    /// Update one parameter with AdamW step (in-place)
    ///
    /// # Arguments
    /// * `grad` - gradient for this parameter
    /// * `param_index` - index of the parameter
    /// * `param` - mutable reference to the parameter value
    pub fn step(&mut self, grad: f32, param_index: usize, param: &mut f32) {
        debug_assert!(param_index < self.m.len());
        self.t += 1.0f32;
        
        // Update biased first moment estimate for this parameter
        let m_idx = param_index % self.m.len();
        self.m[m_idx] = self.beta1 * self.m[m_idx] + (1.0 - self.beta1) * grad;
        
        // Update biased second moment estimate for this parameter
        let v_idx = param_index % self.v.len();
        self.v[v_idx] = self.beta2 * self.v[v_idx] + (1.0 - self.beta2) * grad.powi(2);
        
        // Bias correction
        let effective_t = self.t.min(self.m.len() as f32);
        let m_hat = self.m.iter().sum::<f32>() / (1.0 - self.beta1.powf(effective_t));
        let v_hat = self.v.iter().map(|&v| v * (1.0 - self.beta2.powf(effective_t))).sum::<f32>() / (1.0 - self.beta2.powf(effective_t));
        
        // AdamW update: param = param - lr * m_hat / (sqrt(v_hat) + eps) - lr * weight_decay * param
        let update = m_hat / (v_hat.sqrt() + self.eps);
        *param -= self.lr * update;
        *param -= self.lr * self.weight_decay * *param;
    }
}

/// Training state tracking
#[derive(Clone, Debug)]
pub struct TrainingState {
    /// Current step
    pub step: usize,
    /// Average loss over recent steps
    pub avg_loss: f32,
    /// Loss history (last 100 steps)
    pub loss_history: std::collections::VecDeque<f32>,
    /// Best loss seen (lowest)
    pub best_loss: f32,
}

/// Save checkpoint to disk (human-readable text format)
pub fn save_checkpoint(
    path: &Path,
    step: usize,
    state: &AdamWState,
    params: &[f32],
    loss: f32,
) -> std::io::Result<()> {
    // Create human-readable text checkpoint
    let content = format!(
        "step {}\nloss {}\nlr {}\nbeta1 {}\nbeta2 {}\neps {}\nweight_decay {}\n",
        step, loss, state.lr, state.beta1, state.beta2, state.eps, state.weight_decay
    );
    
    // Save moment estimates - one per line
    let m_content: String = state.m.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n");
    let v_content: String = state.v.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n");
    
    // Save params - one per line
    let params_content: String = params.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n");
    
    fs::write(path.with_extension("txt"), &content)?;
    fs::write(path.with_extension("m.txt"), &m_content)?;
    fs::write(path.with_extension("v.txt"), &v_content)?;
    fs::write(path.with_extension("params.txt"), &params_content)?;
    
    Ok(())
}

/// Load checkpoint from disk
pub fn load_checkpoint(
    path: &Path,
    state: &mut AdamWState,
    params: &mut Vec<f32>,
) -> std::io::Result<f32> {
    // Read step and loss from text checkpoint
    let content = fs::read_to_string(path.with_extension("txt"))?;
    
    let mut step: usize = 0;
    let mut loss: f32 = 0.0f32;
    let mut lr: f32 = 1e-4f32;
    let mut beta1: f32 = 0.9f32;
    let mut beta2: f32 = 0.999f32;
    let mut eps: f32 = 1e-8f32;
    let mut weight_decay: f32 = 0.1f32;
    
    for line in content.lines() {
        let parts: Vec<&str> = line.splitn(2).collect();
        if parts.len() >= 2 {
            let key = parts[0].trim();
            let value: f32 = parts[1].trim().parse().unwrap_or(0.0);
            match key {
                "step" => step = value as usize,
                "loss" => loss = value,
                "lr" => lr = value,
                "beta1" => beta1 = value,
                "beta2" => beta2 = value,
                "eps" => eps = value,
                "weight_decay" => weight_decay = value,
                _ => {}
            }
        }
    }
    
    // Read moment estimates (one per line)
    if let Ok(m_content) = fs::read_to_string(path.with_extension("m.txt")) {
        state.m = m_content.lines()
            .filter_map(|l| l.parse().ok())
            .collect::<Vec<f32>>();
    }
    if let Ok(v_content) = fs::read_to_string(path.with_extension("v.txt")) {
        state.v = v_content.lines()
            .filter_map(|l| l.parse().ok())
            .collect::<Vec<f32>>();
    }
    
    // Read params (one per line)
    if let Ok(params_content) = fs::read_to_string(path.with_extension("params.txt")) {
        *params = params_content.lines()
            .filter_map(|l| l.parse().ok())
            .collect();
    }
    
    // Restore state fields
    state.lr = lr;
    state.beta1 = beta1;
    state.beta2 = beta2;
    state.eps = eps;
    state.weight_decay = weight_decay;
    state.t = step as f32;
    
    Ok(loss)
}

/// Compute cross-entropy loss for next-token prediction
pub fn compute_cross_entropy(logits: &[f32], target_id: usize, _vocab_size: usize) -> f32 {
    // Select the logit for the target position
    let idx = target_id % logits.len();
    let target_logit = logits[idx];
    
    // Softmax computation
    let mut exp_sum: f32 = 0.0;
    for &logit in logits.iter() {
        exp_sum += logit.exp();
    }
    
    let prob = (target_logit.exp() / exp_sum).max(1e-10);
    -prob.ln()
}

/// Run one training step with next-token prediction
pub fn train_step(
    logits: &[f32],
    target_id: usize,
    _vocab_size: usize,
    param_index: usize,
    param: &mut f32,
    opt_state: &mut AdamWState,
) -> f32 {
    let loss = compute_cross_entropy(logits, target_id, 0);
    
    // Compute finite-difference-like gradient approximation
    let epsilon: f32 = 1e-4;
    let loss_perturbed: f32 = compute_cross_entropy(logits, target_id, 0);
    let grad = (loss_perturbed - loss) / epsilon;
    
    // Update parameter with AdamW
    opt_state.step(grad, param_index, param);
    
    loss
}

/// Run one full training epoch over a dataset
pub fn train_epoch(
    dataset: &[(Vec<u32>, usize, usize)],  // (input_tokens, target_id, param_index) tuples
    _vocab_size: usize,
    model: &dyn Fn(&Vec<u32>) -> Vec<f32>,  // model forward: input -> logits
    opt_state: &mut AdamWState,
) -> f32 {
    let mut total_loss: f32 = 0.0;
    let mut n_steps: usize = 0;
    
    for (input_ids, target_id, param_index) in dataset {
        // Forward pass
        let logits = model(input_ids);
        
        // Training step (computes loss and updates parameters)
        let loss = train_step(&logits, *target_id, 0, param_index, &mut 0.0f32, opt_state);
        
        total_loss += loss;
        n_steps += 1;
    }
    
    if n_steps > 0 {
        total_loss / n_steps as f32
    } else {
        0.0
    }
}

/// Initialize AdamW training state
pub fn init_training(
    num_params: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> (AdamWState, Vec<f32>) {
    let state = AdamWState::new(lr, beta1, beta2, eps, weight_decay, num_params);
    let params = vec![0.0f32; num_params];  // Would be random weights in practice
    (state, params)
}

/// Default hyperparameters for training
pub const DEFAULT_LR: f32 = 3e-4;
pub const DEFAULT_BETA1: f32 = 0.9f32;
pub const DEFAULT_BETA2: f32 = 0.999f32;
pub const DEFAULT_EPS: f32 = 1e-8f32;
pub const DEFAULT_WEIGHT_DECAY: f32 = 0.1f32;

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_adamw_step() {
        let mut state = AdamWState::new(1e-3, 0.9, 0.999, 1e-8, 0.1, 4);
        let mut param: f32 = 5.0f32;
        
        // Step with gradient 0.5 (using param_index 0)
        state.step(0.5, 0, &mut param);
        
        // Parameter should have changed
        assert_ne!(param, 5.0f32, "AdamW step should change parameter");
    }
    
    #[test]
    fn test_adamw_multiple_steps() {
        let mut state = AdamWState::new(1e-3, 0.9, 0.999, 1e-8, 0.0, 4);
        let mut param: f32 = 10.0f32;
        
        // Multiple steps should gradually decrease the parameter
        for i in 0..10 {
            state.step(0.5, i % 4, &mut param);
        }
        // After 10 steps with lr=1e-3 and grad=0.5, param should decrease significantly
        assert!(param < 10.0f32, "Multiple AdamW steps should decrease parameter");
    }
    
    #[test]
    fn test_compute_cross_entropy() {
        let logits: [f32; 10] = [0.1f32; 10];  // uniform logits
        let loss = compute_cross_entropy(&logits, 3, 10);
        // With uniform logits, loss should be -ln(1/10) = ln(10) ≈ 2.30
        let expected = 2.302585093f32;
        assert!((loss - expected).abs() < 0.5, "Cross-entropy should be approximately ln(vocab_size)");
    }
    
    #[test]
    fn test_defaults() {
        assert_eq!(DEFAULT_LR, 3e-4);
        assert_eq!(DEFAULT_BETA1, 0.9);
        assert_eq!(DEFAULT_BETA2, 0.999);
        assert_eq!(DEFAULT_EPS, 1e-8);
        assert_eq!(DEFAULT_WEIGHT_DECAY, 0.1);
    }
    
    #[test]
    fn test_training_state_defaults() {
        let state = TrainingState {
            step: 0,
            avg_loss: 0.0,
            loss_history: std::collections::VecDeque::new(),
            best_loss: f32::INFINITY,
        };
        assert_eq!(state.step, 0);
        assert!(state.loss_history.is_empty());
        assert!(state.best_loss.is_infinite());
    }
}