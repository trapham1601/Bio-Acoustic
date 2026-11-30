use crate::{
    config::{DepthConfig, InferenceConfig},
    detector::Bounds,
    inference::{Letterbox, load_session, model_dimensions},
};
use anyhow::{Result, ensure};
use image::{RgbImage, imageops::FilterType};
use ort::{session::Session, value::Tensor};

pub struct RelativeDepth {
    session: Session,
    pub provider: &'static str,
    pub width: u32,
    pub height: u32,
    near_is_large: bool,
}

pub struct DepthMap {
    pub width: usize,
    pub height: usize,
    pub closeness: Vec<f32>,
}

impl RelativeDepth {
    pub fn open(cfg: &DepthConfig, inference: &InferenceConfig) -> Result<Self> {
        ensure!(
            cfg.backend == "onnx_v2" && cfg.model_family == "depth_anything_v2_small",
            "cần bản xuất ONNX Depth Anything V2 Small"
        );
        let (session, provider) = load_session(&cfg.model, inference, cfg.cpu_threads)?;
        let (width, height) = model_dimensions(&session, cfg.input_width, cfg.input_height, 518)?;
        ensure!(
            width.is_multiple_of(14) && height.is_multiple_of(14),
            "kích thước đầu vào DINOv2 phải chia hết cho 14"
        );
        Ok(Self {
            session,
            provider,
            width,
            height,
            near_is_large: cfg.near_is_large,
        })
    }

    pub fn infer(&mut self, frame: &RgbImage) -> Result<DepthMap> {
        self.infer_with_options(frame, None)
    }

    pub(crate) fn infer_with_options(
        &mut self,
        frame: &RgbImage,
        options: Option<&ort::session::RunOptions>,
    ) -> Result<DepthMap> {
        let (sw, sh) = frame.dimensions();
        let geo = Letterbox::fit(sw, sh, self.width, self.height)?;
        let input = depth_input(frame, self.width, self.height, geo)?;
        let output = match options {
            Some(run) => self.session.run_with_options(ort::inputs![input], run)?,
            None => self.session.run(ort::inputs![input])?,
        };
        let (shape, values) = output[0].try_extract_tensor::<f32>()?;
        let spatial: Vec<i64> = shape.iter().copied().filter(|&n| n != 1).collect();
        ensure!(
            spatial.len() == 2
                && spatial.iter().all(|&n| (1..=2048).contains(&n))
                && values.iter().all(|value| value.is_finite()),
            "Đầu ra độ sâu không hợp lệ {shape:?}"
        );
        let (raw_w, raw_h) = (spatial[1] as usize, spatial[0] as usize);
        ensure!(
            values.len() == raw_w * raw_h,
            "kích thước đầu ra độ sâu khác với hình dạng đã khai báo"
        );
        let network = if raw_w == self.width as usize && raw_h == self.height as usize {
            values.to_vec()
        } else {
            cubic_resize(
                values,
                raw_w,
                raw_h,
                self.width as usize,
                self.height as usize,
            )
        };
        let crop: Vec<f32> = (geo.y..geo.y + geo.h)
            .flat_map(|y| {
                let start = (y * self.width + geo.x) as usize;
                network[start..start + geo.w as usize].iter().copied()
            })
            .collect();
        let mut closeness = cubic_resize(
            &crop,
            geo.w as usize,
            geo.h as usize,
            sw as usize,
            sh as usize,
        );
        normalize_relative(&mut closeness, self.near_is_large)?;
        Ok(DepthMap {
            width: sw as usize,
            height: sh as usize,
            closeness,
        })
    }
}

impl DepthMap {
    pub fn object_closeness(&self, bounds: Bounds) -> Option<f32> {
        if self.width == 0
            || self.height == 0
            || self.closeness.len() != self.width * self.height
            || !bounds.iter().all(|v| v.is_finite())
            || bounds[2] <= bounds[0]
            || bounds[3] <= bounds[1]
        {
            return None;
        }
        let [x0, y0, x1, y1] = bounds;
        let (w, h) = (self.width as f32, self.height as f32);
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let (dx, dy) = (
            ((x1 - x0) * 0.20).max(1.0 / w),
            ((y1 - y0) * 0.20).max(1.0 / h),
        );
        let x = (((cx - dx) * w) as usize).min(self.width);
        let y = (((cy - dy) * h) as usize).min(self.height);
        let right = ((((cx + dx) * w).ceil()) as usize).min(self.width);
        let bottom = ((((cy + dy) * h).ceil()) as usize).min(self.height);
        if right <= x || bottom <= y {
            return None;
        }
        let mut values: Vec<f32> = (y..bottom)
            .flat_map(|row| {
                self.closeness[row * self.width + x..row * self.width + right]
                    .iter()
                    .copied()
            })
            .filter(|value| value.is_finite())
            .collect();
        if values.is_empty() {
            None
        } else {
            Some(percentile(&mut values, 0.50))
        }
    }
}

fn depth_input(frame: &RgbImage, width: u32, height: u32, geo: Letterbox) -> Result<Tensor<f32>> {
    let resized = image::imageops::resize(frame, geo.w, geo.h, FilterType::CatmullRom);
    let area = width as usize * height as usize;
    let means = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    let mut planes = vec![0.0_f32; area * 3];
    for channel in 0..3 {
        planes[channel * area..(channel + 1) * area].fill(-means[channel] / std[channel]);
    }
    for (x, y, pixel) in resized.enumerate_pixels() {
        let dest = ((y + geo.y) * width + x + geo.x) as usize;
        for channel in 0..3 {
            planes[channel * area + dest] =
                (f32::from(pixel[channel]) / 255.0 - means[channel]) / std[channel];
        }
    }
    Ok(Tensor::from_array((
        [1_usize, 3, height as usize, width as usize],
        planes,
    ))?)
}

fn cubic_resize(
    source: &[f32],
    width: usize,
    height: usize,
    dest_w: usize,
    dest_h: usize,
) -> Vec<f32> {
    fn coefficients(source: usize, target: usize) -> Vec<[(usize, f32); 4]> {
        let kernel = |t: f32| {
            let a = -0.75;
            let t = t.abs();
            if t <= 1.0 {
                ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
            } else if t < 2.0 {
                ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a
            } else {
                0.0
            }
        };
        (0..target)
            .map(|out| {
                let pixel = (out as f32 + 0.5) * source as f32 / target as f32 - 0.5;
                let start = pixel.floor() as isize - 1;
                std::array::from_fn(|i| {
                    let index = start + i as isize;
                    (
                        index.clamp(0, source as isize - 1) as usize,
                        kernel(pixel - index as f32),
                    )
                })
            })
            .collect()
    }
    if width == dest_w && height == dest_h {
        return source.to_vec();
    }
    let x = coefficients(width, dest_w);
    let y = coefficients(height, dest_h);
    let intermediate: Vec<f32> = source
        .chunks_exact(width)
        .flat_map(|row| {
            x.iter().map(|neighbors| {
                neighbors
                    .iter()
                    .map(|&(column, weight)| row[column] * weight)
                    .sum()
            })
        })
        .collect();
    y.iter()
        .flat_map(|neighbors| {
            let intermediate = &intermediate;
            (0..dest_w).map(move |column| {
                neighbors
                    .iter()
                    .map(|&(row, weight)| intermediate[row * dest_w + column] * weight)
                    .sum()
            })
        })
        .collect()
}

fn normalize_relative(data: &mut [f32], near_is_large: bool) -> Result<()> {
    ensure!(
        !data.is_empty() && data.iter().all(|value| value.is_finite()),
        "bản đồ độ sâu tương đối không hợp lệ"
    );
    let mut scratch = data.to_vec();
    let low = percentile(&mut scratch, 0.05);
    let high = percentile(&mut scratch, 0.95);
    ensure!(
        high > low + 1e-7,
        "bản đồ độ sâu không có thứ tự không gian hữu ích"
    );
    for value in data {
        let clamped = ((*value - low) / (high - low)).clamp(0.0, 1.0);
        *value = if near_is_large {
            clamped
        } else {
            1.0 - clamped
        };
    }
    Ok(())
}

fn percentile(data: &mut [f32], p: f32) -> f32 {
    let position = p * (data.len() - 1) as f32;
    let rank = position as usize;
    let (_, low, remaining) = data.select_nth_unstable_by(rank, f32::total_cmp);
    if remaining.is_empty() || position == rank as f32 {
        *low
    } else {
        let high = *remaining
            .iter()
            .min_by(|a, b| a.total_cmp(b))
            .expect("remaining samples");
        *low + (position - rank as f32) * (high - *low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_depth_is_rejected_and_direction_is_encoded() {
        assert!(normalize_relative(&mut [2.0; 5], true).is_err());
        let mut data = [9.0, 4.0, 1.0, 2.0];
        normalize_relative(&mut data, false).unwrap();
        assert_eq!((data[0], data[2]), (0.0, 1.0));
    }
}
