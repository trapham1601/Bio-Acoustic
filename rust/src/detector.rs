use crate::{
    config::{DetectorConfig, InferenceConfig},
    inference::{Letterbox, load_session, model_dimensions},
};
use anyhow::{Result, ensure};
use image::RgbImage;
use ort::{session::Session, value::Tensor};
use std::{collections::HashSet, fs, path::Path};
use serde::Serialize;

pub const COCO_LABELS: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

pub type Bounds = [f32; 4];

#[derive(Clone, Debug, Serialize)]
pub struct Detection {
    pub class_id: i32,
    pub class_name: &'static str,
    pub confidence: f32,
    pub box_xyxy: Bounds,
}

pub struct YoloV8 {
    session: Session,
    pub provider: &'static str,
    pub width: u32,
    pub height: u32,
    confidence: f32,
    iou: f32,
    labels: Vec<&'static str>,
}

impl YoloV8 {
    pub fn open(cfg: &DetectorConfig, inference: &InferenceConfig) -> Result<Self> {
        ensure!(cfg.backend == "yolov8_onnx", "cần bản xuất YOLOv8 ONNX");
        let (session, provider) = load_session(&cfg.model, inference, cfg.cpu_threads)?;
        let (width, height) = model_dimensions(&session, cfg.input_width, cfg.input_height, 640)?;
        let labels = detector_labels(&cfg.model)?;
        Ok(Self {
            session,
            provider,
            width,
            height,
            confidence: cfg.confidence,
            iou: cfg.iou,
            labels,
        })
    }

    pub fn detect(&mut self, frame: &RgbImage) -> Result<Vec<Detection>> {
        self.detect_with_options(frame, None)
    }

    pub(crate) fn detect_with_options(
        &mut self,
        frame: &RgbImage,
        options: Option<&ort::session::RunOptions>,
    ) -> Result<Vec<Detection>> {
        let (sw, sh) = frame.dimensions();
        let geometry = Letterbox::fit(sw, sh, self.width, self.height)?;
        let input = detector_input(frame, self.width, self.height, geometry)?;
        let values = match options {
            Some(run) => self.session.run_with_options(ort::inputs![input], run)?,
            None => self.session.run(ort::inputs![input])?,
        };
        let (shape, values) = values[0].try_extract_tensor::<f32>()?;
        decode(shape, values, geometry, (sw, sh), self.confidence, self.iou, &self.labels)
    }
}

fn detector_labels(model: &Path) -> Result<Vec<&'static str>> {
    let sidecar = model.with_extension("labels.json");
    if !sidecar.is_file() {
        return Ok(COCO_LABELS.to_vec());
    }
    let raw: Vec<String> = serde_json::from_slice(&fs::read(&sidecar)?)?;
    ensure!(!raw.is_empty(), "tệp nhãn phụ của bộ nhận diện đang rỗng: {}", sidecar.display());
    let mut unique = HashSet::with_capacity(raw.len());
    ensure!(
        raw.iter().all(|name| !name.trim().is_empty() && unique.insert(name.clone())),
        "nhãn của bộ nhận diện không được để trống và phải là duy nhất: {}",
        sidecar.display()
    );
    Ok(raw
        .into_iter()
        .map(|name| Box::leak(name.into_boxed_str()) as &'static str)
        .collect())
}

pub(crate) fn detector_input(
    frame: &RgbImage,
    width: u32,
    height: u32,
    geo: Letterbox,
) -> Result<Tensor<f32>> {
    // INTER_LINEAR của OpenCV dùng phép lấy mẫu song tuyến tính theo tâm pixel.
    let horizontal = linear_samples(frame.width(), geo.w);
    let vertical = linear_samples(frame.height(), geo.h);
    let area = width as usize * height as usize;
    let mut planes = vec![114.0 / 255.0; 3 * area];
    for (row, &(a, b, wy)) in vertical.iter().enumerate() {
        for (col, &(l, r, wx)) in horizontal.iter().enumerate() {
            let pixels = [
                frame.get_pixel(l, a),
                frame.get_pixel(r, a),
                frame.get_pixel(l, b),
                frame.get_pixel(r, b),
            ];
            let dst = (geo.y as usize + row) * width as usize + geo.x as usize + col;
            for channel in 0..3 {
                let top =
                    f32::from(pixels[0][channel]) * (1.0 - wx) + f32::from(pixels[1][channel]) * wx;
                let bottom =
                    f32::from(pixels[2][channel]) * (1.0 - wx) + f32::from(pixels[3][channel]) * wx;
                planes[channel * area + dst] = (top * (1.0 - wy) + bottom * wy).round() / 255.0;
            }
        }
    }
    Ok(Tensor::from_array((
        [1_usize, 3, height as usize, width as usize],
        planes,
    ))?)
}

fn linear_samples(source: u32, target: u32) -> Vec<(u32, u32, f32)> {
    (0..target)
        .map(|to| {
            let position = ((to as f32 + 0.5) * source as f32 / target as f32 - 0.5)
                .clamp(0.0, (source - 1) as f32);
            let first = position.floor() as u32;
            (first, (first + 1).min(source - 1), position - first as f32)
        })
        .collect()
}

pub fn bbox_iou(a: Bounds, b: Bounds) -> f32 {
    let overlap =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |v: Bounds| (v[2] - v[0]).max(0.0) * (v[3] - v[1]).max(0.0);
    let union = area(a) + area(b) - overlap;
    if union > 0.0 { overlap / union } else { 0.0 }
}

#[derive(Clone, Copy)]
struct Candidate {
    cid: usize,
    score: f32,
    second: f32,
    bounds: Bounds,
}

fn decode(
    shape: &[i64],
    values: &[f32],
    geo: Letterbox,
    source: (u32, u32),
    confidence: f32,
    iou: f32,
    labels: &[&'static str],
) -> Result<Vec<Detection>> {
    let shape = if shape.len() == 3 && shape[0] == 1 {
        &shape[1..]
    } else {
        shape
    };
    let columns = labels.len() + 4;
    ensure!(
        shape.len() == 2 && shape[0] > 0 && shape[1] > 0,
        "Cần ma trận đầu ra YOLO, nhận được {shape:?}"
    );
    let transposed = shape[0] == columns as i64 && shape[1] != columns as i64;
    let rows = if transposed { shape[1] } else { shape[0] } as usize;
    ensure!(
        (transposed || shape[1] == columns as i64)
            && rows.checked_mul(columns) == Some(values.len()),
        "Đầu ra YOLO không tương thích {shape:?}"
    );
    let at = |row: usize, col: usize| {
        values[if transposed {
            col * rows + row
        } else {
            row * columns + col
        }]
    };
    let (sw, sh) = (source.0 as f32, source.1 as f32);
    let normalize =
        |v: f32, offset: u32, size: f32| ((v - offset as f32) / geo.scale / size).clamp(0.0, 1.0);

    let mut candidates = Vec::new();
    for row in 0..rows {
        let (mut best, mut second, mut cid) = (0.0_f32, 0.0_f32, 0);
        for index in 0..labels.len() {
            let score = at(row, index + 4);
            ensure!(
                (0.0..=1.0).contains(&score),
                "Độ tin cậy của bộ nhận diện không hợp lệ: {score}"
            );
            if score > best {
                (best, second, cid) = (score, best, index);
            } else if score > second {
                second = score;
            }
        }
        if best < confidence {
            continue;
        }
        let [cx, cy, w, h] = [at(row, 0), at(row, 1), at(row, 2), at(row, 3)];
        ensure!(
            [cx, cy, w, h].iter().all(|value| value.is_finite()),
            "hình học khung giới hạn không hợp lệ"
        );
        let bounds = [
            normalize(cx - w / 2.0, geo.x, sw),
            normalize(cy - h / 2.0, geo.y, sh),
            normalize(cx + w / 2.0, geo.x, sw),
            normalize(cy + h / 2.0, geo.y, sh),
        ];
        if bounds[2] > bounds[0] && bounds[3] > bounds[1] {
            candidates.push(Candidate {
                cid,
                score: best,
                second,
                bounds,
            });
        }
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for item in candidates {
        if kept
            .iter()
            .all(|other| item.cid != other.cid || bbox_iou(item.bounds, other.bounds) <= iou)
        {
            kept.push(item);
        }
    }
    Ok(kept
        .into_iter()
        .map(|item| {
            let label = labels[item.cid];
            let animal = matches!(
                label,
                "dog" | "cat" | "bird" | "horse" | "sheep" | "cow" | "bear" | "elephant"
            );
            let margin = item.score - item.second;
            let trusted = margin >= 0.10 && (!animal || (item.score >= 0.80 && margin >= 0.20));
            Detection {
                class_id: if trusted { item.cid as i32 } else { -1 },
                class_name: if trusted {
                    label
                } else {
                    "vật thể chưa xác định"
                },
                confidence: item.score,
                box_xyxy: item.bounds,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_is_class_aware_and_ambiguous_labels_are_not_confident() {
        let mut rows = [0.0; 84 * 3];
        for row in rows.chunks_exact_mut(84) {
            row[..4].copy_from_slice(&[320.0, 240.0, 100.0, 120.0]);
        }
        rows[4 + 39] = 0.90;
        rows[84 + 4 + 39] = 0.70;
        rows[168 + 4 + 16] = 0.82;
        rows[168 + 4 + 15] = 0.77;
        let geo = Letterbox::fit(1280, 720, 640, 480).unwrap();
        let result = decode(&[3, 84], &rows, geo, (1280, 720), 0.5, 0.45, &COCO_LABELS).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].class_name, "bottle");
        assert_eq!(result[1].class_name, "vật thể chưa xác định");
    }
}
