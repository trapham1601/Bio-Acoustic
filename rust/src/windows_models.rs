//! Suy luận CUDA gốc cho các mô hình YOLO26 phát hiện vật thể/độ sâu và YOLOE có prompt đã xuất.
use crate::{
    config::InferenceConfig,
    detector::{Bounds, bbox_iou, detector_input},
    inference::{Letterbox, load_session},
    semantic::{normalized_label, walkway_mask},
};
use anyhow::{Context, Result, bail, ensure};
use image::RgbImage;
use ort::{session::Session, value::ValueType};
use serde::Serialize;
use std::{fs, path::Path, time::Instant};

struct Vision {
    session: Session,
    provider: &'static str,
    width: u32,
    height: u32,
}

impl Vision {
    fn open(path: &Path, inference: &InferenceConfig, outputs: usize) -> Result<Self> {
        let (session, provider) = load_session(path, inference, None)?;
        ensure!(session.inputs.len() == 1 && session.outputs.len() == outputs, "chữ ký mô hình ONNX không đúng dự kiến");
        let ValueType::Tensor { shape, ty, .. } = &session.inputs[0].input_type else {
            bail!("cần đầu vào dạng tensor");
        };
        ensure!(*ty == ort::tensor::TensorElementType::Float32 && shape.len() == 4 && shape[0] == 1
                && shape[1] == 3 && (1..=2048).contains(&shape[2]) && (1..=2048).contains(&shape[3]),
                "cần đầu vào float32 NCHW cố định với batch bằng 1");
        let width = shape[3] as u32;
        let height = shape[2] as u32;
        Ok(Self { session, provider, width, height })
    }
}

#[derive(Serialize)]
pub struct Region {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    pub box_xyxy: Bounds,
    pub mask_fraction_of_image: f32,
    pub walkway_direction: Option<&'static str>,
    pub walkway_occupancy: Option<f32>,
}

#[derive(Serialize)]
pub struct Segmentation {
    pub provider: &'static str,
    pub inference_ms: f64,
    pub regions: Vec<Region>,
}

pub struct Segmenter {
    model: Vision,
    names: Vec<String>,
}

#[derive(Clone, Copy)]
struct Candidate {
    index: usize,
    class: usize,
    score: f32,
    network_box: Bounds,
    source_box: Bounds,
}

impl Segmenter {
    pub(crate) fn provider(&self) -> &'static str { self.model.provider }

    pub fn open(model: &Path, labels: &Path, inference: &InferenceConfig) -> Result<Self> {
        let names: Vec<String> = serde_json::from_slice(&fs::read(labels)?)?;
        ensure!(!names.is_empty() && names.len() <= 1000, "danh sách lớp không hợp lệ");
        Ok(Self { model: Vision::open(model, inference, 2)?, names })
    }

    pub fn infer(&mut self, image: &RgbImage, confidence: f32, iou: f32) -> Result<Segmentation> {
        self.infer_live(image, confidence, iou, true, None)
    }

    pub(crate) fn infer_live(&mut self, image: &RgbImage, confidence: f32, iou: f32,
                             compute_masks: bool, run: Option<&ort::session::RunOptions>) -> Result<Segmentation> {
        ensure!((0.0..=1.0).contains(&confidence) && (0.0..=1.0).contains(&iou), "confidence hoặc IoU không hợp lệ");
        let model = &mut self.model;
        let geometry = Letterbox::fit(image.width(), image.height(), model.width, model.height)?;
        let pixels = detector_input(image, model.width, model.height, geometry)?;
        let before = Instant::now();
        let outputs = match run {
            Some(options) => model.session.run_with_options(ort::inputs![pixels], options)?,
            None => model.session.run(ort::inputs![pixels])?,
        };
        let inference_ms = before.elapsed().as_secs_f64() * 1000.0;
        let (out_shape, prediction) = outputs[0].try_extract_tensor::<f32>()?;
        let (proto_shape, proto) = outputs[1].try_extract_tensor::<f32>()?;
        ensure!(out_shape.len() == 3 && out_shape[0] == 1 && out_shape[2] > 0
                && proto_shape.len() == 4 && proto_shape[0] == 1, "bố cục đầu ra phân đoạn không đúng dự kiến");
        let channels = proto_shape[1] as usize;
        let mask_h = proto_shape[2] as usize;
        let mask_w = proto_shape[3] as usize;
        ensure!(channels == 32 && (1..=512).contains(&mask_h) && (1..=512).contains(&mask_w)
                && out_shape[1] as usize == 4 + self.names.len() + channels,
                "các trục phân đoạn hoặc số lớp không khớp với nhãn");
        let anchors = out_shape[2] as usize;
        ensure!(anchors <= 100_000 && prediction.len() == (4 + self.names.len() + channels) * anchors
                && proto.len() == channels * mask_h * mask_w, "bộ nhớ phân đoạn không đúng dự kiến");
        let mut candidates = Vec::new();
        for index in 0..anchors {
            let top = (0..self.names.len()).map(|class| (class, prediction[(4 + class) * anchors + index]))
                .filter(|(_, score)| score.is_finite())
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((class, score)) = top.filter(|&(_, score)| score >= confidence) else { continue };
            let [x,y,w,h] = std::array::from_fn(|column| prediction[column * anchors + index]);
            if ![x,y,w,h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 { continue; }
            let net = [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0];
            let x01 = |x: f32| ((x - geometry.x as f32) / geometry.w as f32).clamp(0.0, 1.0);
            let y01 = |y: f32| ((y - geometry.y as f32) / geometry.h as f32).clamp(0.0, 1.0);
            let source = [x01(net[0]), y01(net[1]), x01(net[2]), y01(net[3])];
            if source[0] < source[2] && source[1] < source[3] {
                candidates.push(Candidate { index, class, score, network_box: net, source_box: source });
            }
        }
        candidates.sort_by(|a,b| b.score.total_cmp(&a.score));
        let mut selected: Vec<Candidate> = Vec::with_capacity(100);
        for candidate in candidates {
            if selected.iter().any(|other| candidate.class == other.class &&
                                   bbox_iou(candidate.source_box, other.source_box) > iou) {
                continue;
            }
            selected.push(candidate);
            if selected.len() == 100 { break; }
        }
        let coeff_start = 4 + self.names.len();
        let mask_size = mask_h * mask_w;
        let scale_x = mask_w as f32 / model.width as f32;
        let scale_y = mask_h as f32 / model.height as f32;
        let left = (geometry.x as f32 * scale_x).ceil() as usize;
        let top = (geometry.y as f32 * scale_y).ceil() as usize;
        let right = ((geometry.x + geometry.w) as f32 * scale_x).ceil() as usize;
        let bottom = ((geometry.y + geometry.h) as f32 * scale_y).ceil() as usize;
        ensure!(right > left && bottom > top && right <= mask_w && bottom <= mask_h, "vùng cắt mặt nạ không hợp lệ");
        let crop_width = right - left;
        let crop_height = bottom - top;
        let visible = (crop_width * crop_height) as f32;
        let regions = selected.into_iter().map(|candidate| {
            let [a,b,c,d] = candidate.network_box;
            let x0 = (a.max(geometry.x as f32) * scale_x).ceil().clamp(0.0, mask_w as f32) as usize;
            let y0 = (b.max(geometry.y as f32) * scale_y).ceil().clamp(0.0, mask_h as f32) as usize;
            let x1 = (c.min((geometry.x + geometry.w) as f32) * scale_x).ceil().clamp(0.0, mask_w as f32) as usize;
            let y1 = (d.min((geometry.y + geometry.h) as f32) * scale_y).ceil().clamp(0.0, mask_h as f32) as usize;
            let coeff: Vec<_> = (0..channels).map(|channel| prediction[(coeff_start+channel)*anchors+candidate.index]).collect();
            let mut area = 0;
            let label = normalized_label(&self.names[candidate.class]);
            let mut mask = if compute_masks { vec![0u8; crop_width * crop_height] } else { Vec::new() };
            if compute_masks {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let pixel = y * mask_w + x;
                        let dot = coeff.iter().enumerate().map(|(k,c)| c * proto[k*mask_size + pixel]).sum::<f32>();
                        if dot > 0.0 && (left..right).contains(&x) && (top..bottom).contains(&y) {
                            area += 1;
                            mask[(y - top) * crop_width + x - left] = 1;
                        }
                    }
                }
            }
            let hint = walkway_mask(label, candidate.score, &mask, crop_width, crop_height);
            Region { class_id: candidate.class, class_name: label.to_owned(), confidence: candidate.score,
                box_xyxy: candidate.source_box, mask_fraction_of_image: (area as f32 / visible).min(1.0),
                walkway_direction: hint.map(|(direction, _)| direction.label()),
                walkway_occupancy: hint.map(|(_, fraction)| fraction) }
        }).collect();
        Ok(Segmentation { provider: model.provider, inference_ms, regions })
    }
}

#[derive(Serialize)]
pub struct DepthEstimate {
    pub provider: &'static str,
    pub inference_ms: f64,
    pub crop_width: u32,
    pub crop_height: u32,
    pub valid_fraction: f64,
    pub median_m_estimated_unverified: f32,
    pub calibrated_distance_m: Option<f32>,
}

pub(crate) struct MetricDepth(Vision);

pub(crate) struct MetricFrame {
    pub width: usize,
    pub height: usize,
    pub meters: Vec<f32>,
    pub inference_ms: f64,
    pub valid_fraction: f64,
}

impl MetricDepth {
    pub fn open(path: &Path, inference: &InferenceConfig) -> Result<Self> {
        Ok(Self(Vision::open(path, inference, 1)?))
    }
    pub fn provider(&self) -> &'static str { self.0.provider }

    pub fn infer(&mut self, image: &RgbImage,
                 run: Option<&ort::session::RunOptions>) -> Result<MetricFrame> {
        let model = &mut self.0;
        let geometry = Letterbox::fit(image.width(), image.height(), model.width, model.height)?;
        let pixels = detector_input(image, model.width, model.height, geometry)?;
        let before = Instant::now();
        let outputs = match run {
            Some(options) => model.session.run_with_options(ort::inputs![pixels], options)?,
            None => model.session.run(ort::inputs![pixels])?,
        };
        let inference_ms = before.elapsed().as_secs_f64() * 1000.0;
        let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
        ensure!(shape.as_ref() == [1, 1, model.height as i64, model.width as i64],
                "bố cục đầu ra độ sâu theo mét không đúng dự kiến");
        let mut meters = Vec::with_capacity((geometry.w * geometry.h) as usize);
        for row in geometry.y..geometry.y + geometry.h {
            let start = (row * model.width + geometry.x) as usize;
            let crop = values.get(start..start + geometry.w as usize).context("vùng lưu độ sâu không hợp lệ")?;
            meters.extend(crop.iter().map(|value| {
                if value.is_finite() && *value > 0.0 { *value } else { f32::NAN }
            }));
        }
        let valid_fraction = meters.iter().filter(|value| value.is_finite()).count() as f64 / meters.len() as f64;
        ensure!(valid_fraction >= 0.5, "chưa đến một nửa dự đoán độ sâu hợp lệ");
        Ok(MetricFrame { width: geometry.w as usize, height: geometry.h as usize, meters,
                         inference_ms, valid_fraction })
    }
}

pub fn estimate_depth(path: &Path, image: &RgbImage, inference: &InferenceConfig) -> Result<DepthEstimate> {
    let mut model = MetricDepth::open(path, inference)?;
    let frame = model.infer(image, None)?;
    let mut valid: Vec<f32> = frame.meters.into_iter().filter(|v| v.is_finite()).collect();
    let middle = valid.len()/2;
    let (_, median, _) = valid.select_nth_unstable_by(middle, |a,b| a.total_cmp(b));
    Ok(DepthEstimate { provider:model.provider(), inference_ms:frame.inference_ms,
                       crop_width:frame.width as u32, crop_height:frame.height as u32,
                       valid_fraction:frame.valid_fraction, median_m_estimated_unverified:*median,
                       calibrated_distance_m:None })
}
