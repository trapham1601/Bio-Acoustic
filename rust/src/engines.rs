//! Native model selection for the existing Pi profile and exported Windows P10 models.
use crate::{
    config::Profile,
    depth::{DepthMap, RelativeDepth},
    detector::{COCO_LABELS, Detection, YoloV8},
    windows_models::{MetricDepth, Region, Segmenter},
};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use ort::session::RunOptions;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 65536];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 { break; }
        hash.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn compatible_prompt_extension<'a>(receipt: &'a Value, active_hash: &str) -> Option<&'a Value> {
    let base_hash = receipt["prompts_sha256"].as_str()?;
    receipt["prompt_bundle_extensions"].as_array()?.iter().find(|extension| {
        let Some(base_count) = extension["base_prompt_count"].as_u64() else { return false; };
        let Some(bundle_count) = extension["bundle_prompt_count"].as_u64() else { return false; };
        let Some(appended) = extension["appended_prompts"].as_array() else { return false; };
        let Some(prefix_hash) = extension["prefix_embeddings_sha256"].as_str() else { return false; };
        extension["sha256"].as_str() == Some(active_hash)
            && extension["base_sha256"].as_str() == Some(base_hash)
            && !appended.is_empty()
            && appended.iter().all(Value::is_string)
            && prefix_hash.len() == 64
            && prefix_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            && u64::try_from(appended.len()).ok()
                .and_then(|extra| base_count.checked_add(extra)) == Some(bundle_count)
    })
}

fn prompt_hash_matches(receipt: &Value, active_hash: &str) -> bool {
    receipt["prompts_sha256"].as_str() == Some(active_hash)
        || compatible_prompt_extension(receipt, active_hash).is_some()
}

pub fn validate(profile: &Profile, exports: Option<&Path>) -> Result<()> {
    let Some(exports) = exports else { return profile.ensure_vision_supported(); };
    ensure!(cfg!(windows), "Windows P10 exports require a Windows CUDA runtime");
    ensure!(profile.detector.backend == "ultralytics" && profile.inference.require_cuda
            && profile.depth.enabled && profile.depth.backend == "yolo26_metric",
            "Windows exports are supported for the balanced P10 CUDA profile");
    let root = profile.detector.model.parent().context("P10 model directory")?;
    let source_manifest: Value = serde_json::from_reader(File::open(exports.join("windows_exports_result.json"))?)?;
    for (name, source, labels) in [
        ("yolo26m-seg", &profile.detector.model, true),
        ("yolo26s-depth", &profile.depth.model, false),
        ("yoloe-26s-seg", &root.join("yoloe-26s-seg.pt"), true),
    ] {
        let receipt = &source_manifest["models"][name];
        ensure!(receipt["export"] == "PASS"
                && receipt["pt_sha256"].as_str() == Some(sha256(source)?.as_str())
                && receipt["onnx_sha256"].as_str() == Some(sha256(&exports.join(format!("{name}.onnx")))?.as_str()),
                "ONNX receipt does not match {name}");
        if labels {
            ensure!(exports.join(format!("{name}.labels.json")).is_file(), "missing labels for {name}");
        }
    }
    ensure!(profile.surfaces.get("enabled").and_then(Value::as_bool) == Some(true),
            "the P10 profile requires its semantic model");
    let surface = profile.surfaces.get("model").and_then(Value::as_str).context("missing YOLOE model")?;
    let prompts = profile.surfaces.get("prompt_embeddings").and_then(Value::as_str).context("missing prompts")?;
    ensure!(Path::new(surface).file_name().and_then(|s| s.to_str()) == Some("yoloe-26s-seg.pt")
            && Path::new(prompts).file_name().and_then(|s| s.to_str()) == Some("p10_balanced_prompts.npz"),
            "the prompted model does not match the balanced P10 exports");
    let yoloe_receipt = &source_manifest["models"]["yoloe-26s-seg"];
    let active_prompt_hash = sha256(&root.join("p10_balanced_prompts.npz"))?;
    ensure!(prompt_hash_matches(yoloe_receipt, &active_prompt_hash), "prompt embedding hash mismatch");

    let exported_labels: Vec<String> = serde_json::from_reader(
        File::open(exports.join("yoloe-26s-seg.labels.json"))?
    )?;
    let receipt_labels: Vec<String> = serde_json::from_value(yoloe_receipt["prompt_names"].clone())
        .context("missing YOLOE export prompt names")?;
    ensure!(exported_labels == receipt_labels, "YOLOE labels do not match the export receipt");
    let balanced_manifest: Value = serde_json::from_reader(File::open(root.join("p10_balanced_manifest.json"))?)?;
    let base_prompts: Vec<String> = serde_json::from_value(balanced_manifest["prompts"].clone())
        .context("missing balanced base prompts")?;
    ensure!(exported_labels == base_prompts, "YOLOE labels do not match the balanced base prompts");
    if let Some(extension) = compatible_prompt_extension(yoloe_receipt, &active_prompt_hash) {
        ensure!(exported_labels.len() as u64 == extension["base_prompt_count"].as_u64().unwrap_or_default(),
                "YOLOE static export prompt count does not match its verified base");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{compatible_prompt_extension, prompt_hash_matches};
    use serde_json::json;

    #[test]
    fn accepts_exact_export_prompt_pack() {
        let receipt = json!({"prompts_sha256":"base"});
        assert!(prompt_hash_matches(&receipt, "base"));
        assert!(compatible_prompt_extension(&receipt, "base").is_none());
    }

    #[test]
    fn accepts_only_receipted_append_only_prompt_pack() {
        let receipt = json!({"prompts_sha256":"base","prompt_bundle_extensions":[{
            "sha256":"extended","base_sha256":"base","base_prompt_count":17,"bundle_prompt_count":21,
            "appended_prompts":["doorbell","electric kettle","vacuum cleaner","washing machine"],
            "prefix_embeddings_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        }]});
        assert!(prompt_hash_matches(&receipt, "extended"));
        assert!(!prompt_hash_matches(&receipt, "unlisted"));
    }

    #[test]
    fn rejects_extension_with_wrong_base_or_count() {
        let wrong_base = json!({"prompts_sha256":"base","prompt_bundle_extensions":[{
            "sha256":"extended","base_sha256":"other","base_prompt_count":17,"bundle_prompt_count":21,
            "appended_prompts":["doorbell","electric kettle","vacuum cleaner","washing machine"],
            "prefix_embeddings_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        }]});
        let wrong_count = json!({"prompts_sha256":"base","prompt_bundle_extensions":[{
            "sha256":"extended","base_sha256":"base","base_prompt_count":17,"bundle_prompt_count":20,
            "appended_prompts":["doorbell","electric kettle","vacuum cleaner","washing machine"],
            "prefix_embeddings_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        }]});
        assert!(!prompt_hash_matches(&wrong_base, "extended"));
        assert!(!prompt_hash_matches(&wrong_count, "extended"));
    }
}

pub enum Detector {
    V8(Box<YoloV8>),
    V26(Box<Segmenter>, f32),
}
impl Detector {
    pub fn provider(&self) -> &'static str {
        match self {
            Self::V8(model) => model.provider,
            Self::V26(model, _) => model.provider(),
        }
    }
    pub fn detect(&mut self, frame: &RgbImage, run: Option<&RunOptions>) -> Result<Vec<Detection>> {
        match self {
            Self::V8(model) => model.detect_with_options(frame, run),
            Self::V26(model, confidence) => {
                let output = model.infer_live(frame, *confidence, 0.5, false, run)?;
                let detections = output.regions.into_iter().map(|item| {
                    let label = *COCO_LABELS.get(item.class_id).context("P10 class index outside COCO")?;
                    ensure!(label == item.class_name, "P10 labels differ from the detector contract");
                    let uncertain = matches!(label, "dog" | "cat" | "bird" | "horse" | "sheep" | "cow" | "bear" | "elephant")
                        && item.confidence < 0.8;
                    Ok(Detection { class_id: if uncertain { -1 } else { item.class_id as i32 },
                                   class_name: if uncertain { "unidentified object" } else { label },
                                   confidence: item.confidence, box_xyxy: item.box_xyxy })
                }).collect::<Result<_>>()?;
                Ok(detections)
            }
        }
    }
}

pub struct DepthOutput {
    pub map: DepthMap,
    pub estimated_meters: Option<DepthMap>,
}
pub struct Depth {
    relative: Option<RelativeDepth>,
    metric: Option<MetricDepth>,
}
impl Depth {
    pub fn provider(&self) -> &'static str {
        if let Some(model) = &self.relative { model.provider }
        else { self.metric.as_ref().expect("one depth model").provider() }
    }
    pub fn infer(&mut self, frame: &RgbImage, run: Option<&RunOptions>) -> Result<DepthOutput> {
        if let Some(model) = &mut self.relative {
            return Ok(DepthOutput { map: model.infer_with_options(frame, run)?, estimated_meters: None });
        }
        let frame = self.metric.as_mut().expect("one depth model").infer(frame, run)?;
        let closeness = frame.meters.iter().map(|value| ((15.0 - value) / 14.5).clamp(0.0, 1.0)).collect();
        let map = DepthMap { width: frame.width, height: frame.height, closeness };
        let meter_map = DepthMap { width: frame.width, height: frame.height, closeness: frame.meters };
        Ok(DepthOutput { map, estimated_meters: Some(meter_map) })
    }
}

pub struct Semantics {
    model: Segmenter,
    pub update_hz: f64,
}
impl Semantics {
    pub fn provider(&self) -> &'static str { self.model.provider() }
    pub fn infer(&mut self, frame: &RgbImage, run: Option<&RunOptions>) -> Result<Vec<Region>> {
        Ok(self.model.infer_live(frame, 0.3, 0.5, true, run)?.regions)
    }
}

pub struct Engines {
    pub detector: Detector,
    pub depth: Option<Depth>,
    pub semantics: Option<Semantics>,
}

impl Engines {
    /// Open models only after profile validation and ONNX Runtime initialization.
    pub fn open(profile: &Profile, windows: Option<&Path>) -> Result<Self> {
        let inference = &profile.inference;
        if let Some(out) = windows {
            let open_segment = |name: &str| {
                Segmenter::open(&out.join(format!("{name}.onnx")),
                                &out.join(format!("{name}.labels.json")), inference)
            };
            let update_hz = profile.surfaces.get("update_hz").and_then(Value::as_f64).unwrap_or(1.2);
            ensure!(update_hz.is_finite() && update_hz > 0.0, "invalid YOLOE update rate");
            return Ok(Self {
                detector: Detector::V26(open_segment("yolo26m-seg")?.into(), profile.detector.confidence),
                depth: Some(Depth { relative: None, metric: Some(MetricDepth::open(&out.join("yolo26s-depth.onnx"), inference)?) }),
                semantics: Some(Semantics { model: open_segment("yoloe-26s-seg")?, update_hz }),
            });
        }
        Ok(Self {
            detector: Detector::V8(YoloV8::open(&profile.detector, inference)?.into()),
            depth: profile.depth.enabled.then(|| RelativeDepth::open(&profile.depth, inference)
                .map(|model| Depth { relative: Some(model), metric: None })).transpose()?,
            semantics: None,
        })
    }
}
