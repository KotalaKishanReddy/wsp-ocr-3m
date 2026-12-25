use crate::tensor::{
    max_pool_2x2, read_f32_slice, softmax, write_f32_slice, Conv2d, Linear,
};
use crate::{class_to_char, IMG_SIZE, NUM_CLASSES};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"WSPOCR01";

/// 3,007,583-parameter Weight-Space Programmed OCR Convolutional Neural Network.
///
/// Architecture:
///   Input:  1 x 32 x 32
///   Conv1:  1 -> 64 (5x5, pad=2) + ReLU       [1,664 params]
///   Conv2:  64 -> 128 (3x3, pad=1) + ReLU     [73,856 params]
///   Pool1:  MaxPool2d(2x2) -> 128 x 16 x 16
///   Conv3:  128 -> 256 (3x3, pad=1) + ReLU    [295,168 params]
///   Pool2:  MaxPool2d(2x2) -> 256 x 8 x 8 = 16,384
///   FC4:    Linear(16384 -> 160) + ReLU       [2,621,600 params]
///   FC5:    Linear(160 -> 95)                 [15,295 params]
///   Total:  3,007,583 parameters
#[derive(Clone, Debug)]
pub struct OcrNet {
    pub conv1: Conv2d,
    pub conv2: Conv2d,
    pub conv3: Conv2d,
    pub fc4: Linear,
    pub fc5: Linear,
}

impl OcrNet {
    pub fn new_empty() -> Self {
        Self {
            conv1: Conv2d::new(1, 64, 5, 2),
            conv2: Conv2d::new(64, 128, 3, 1),
            conv3: Conv2d::new(128, 256, 3, 1),
            fc4: Linear::new(16384, 160),
            fc5: Linear::new(160, NUM_CLASSES),
        }
    }

    pub fn param_count(&self) -> usize {
        self.conv1.param_count()
            + self.conv2.param_count()
            + self.conv3.param_count()
            + self.fc4.param_count()
            + self.fc5.param_count()
    }

    /// Forward pass through Conv1 -> Conv2 -> Pool1 -> Conv3 -> Pool2 (returns 16,384-D tensor).
    pub fn forward_conv_features(&self, input_32x32: &[f32]) -> Vec<f32> {
        debug_assert_eq!(input_32x32.len(), IMG_SIZE * IMG_SIZE);
        let x1 = self.conv1.forward_relu(input_32x32, 32, 32);
        let x2 = self.conv2.forward_relu(&x1, 32, 32);
        let p1 = max_pool_2x2(&x2, 128, 32, 32);
        let x3 = self.conv3.forward_relu(&p1, 16, 16);
        max_pool_2x2(&x3, 256, 16, 16)
    }

    /// Full forward pass returning raw logits over 95 ASCII classes.
    pub fn forward_logits(&self, input_32x32: &[f32]) -> Vec<f32> {
        let feat = self.forward_conv_features(input_32x32);
        let h4 = self.fc4.forward(&feat, true);
        self.fc5.forward(&h4, false)
    }

    /// Predict top-k (char, probability) pairs.
    pub fn predict_topk(&self, input_32x32: &[f32], k: usize) -> Vec<(char, f32)> {
        let logits = self.forward_logits(input_32x32);
        let probs = softmax(&logits);
        let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed
            .into_iter()
            .take(k)
            .map(|(idx, p)| (class_to_char(idx), p))
            .collect()
    }

    /// Save raw weights to a compact binary `.wsp` file.
    pub fn save_weights<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC)?;
        let total = self.param_count() as u64;
        w.write_all(&total.to_le_bytes())?;

        for layer_w in [
            &self.conv1.weight,
            &self.conv1.bias,
            &self.conv2.weight,
            &self.conv2.bias,
            &self.conv3.weight,
            &self.conv3.bias,
            &self.fc4.weight,
            &self.fc4.bias,
            &self.fc5.weight,
            &self.fc5.bias,
        ] {
            write_f32_slice(&mut w, layer_w)?;
        }
        w.flush()
    }

    /// Load raw weights from `.wsp` file.
    pub fn load_weights<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid WSPOCR01 magic header",
            ));
        }
        let mut total_buf = [0u8; 8];
        r.read_exact(&mut total_buf)?;
        let total = u64::from_le_bytes(total_buf) as usize;

        let mut net = Self::new_empty();
        if total != net.param_count() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Parameter count mismatch: file={total}, expected={}", net.param_count()),
            ));
        }

        net.conv1.weight = read_f32_slice(&mut r, net.conv1.weight.len())?;
        net.conv1.bias = read_f32_slice(&mut r, net.conv1.bias.len())?;
        net.conv2.weight = read_f32_slice(&mut r, net.conv2.weight.len())?;
        net.conv2.bias = read_f32_slice(&mut r, net.conv2.bias.len())?;
        net.conv3.weight = read_f32_slice(&mut r, net.conv3.weight.len())?;
        net.conv3.bias = read_f32_slice(&mut r, net.conv3.bias.len())?;
        net.fc4.weight = read_f32_slice(&mut r, net.fc4.weight.len())?;
        net.fc4.bias = read_f32_slice(&mut r, net.fc4.bias.len())?;
        net.fc5.weight = read_f32_slice(&mut r, net.fc5.weight.len())?;
        net.fc5.bias = read_f32_slice(&mut r, net.fc5.bias.len())?;
        Ok(net)
    }
}
