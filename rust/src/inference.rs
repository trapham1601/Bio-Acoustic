use crate::config::InferenceConfig;
use anyhow::{Context, Result, bail, ensure};
use ort::{
    execution_providers::CUDAExecutionProvider,
    session::{Session, builder::GraphOptimizationLevel},
    tensor::TensorElementType,
    value::ValueType,
};
use std::path::Path;

pub fn initialize(path: &Path) -> Result<()> {
    let path = path
        .canonicalize()
        .with_context(|| format!("Tìm thư viện ONNX Runtime gốc {}", path.display()))?;
    ensure!(
        path.is_file(),
        "Đường dẫn ONNX Runtime phải trỏ tới một tệp thư viện gốc"
    );
    ort::init_from(path.to_string_lossy())
        .with_name("bioacoustic-rust")
        .commit()?;
    Ok(())
}

pub(crate) fn load_session(
    path: &Path,
    cfg: &InferenceConfig,
    cpu_threads: Option<usize>,
) -> Result<(Session, &'static str)> {
    let preferred: Vec<&str> = if cfg.require_cuda {
        vec!["CUDAExecutionProvider"]
    } else if cfg.provider_preference.is_empty() {
        vec!["CPUExecutionProvider"]
    } else {
        cfg.provider_preference.iter().map(String::as_str).collect()
    };
    let mut failures = Vec::new();
    for provider in preferred {
        let result = match provider {
            "CPUExecutionProvider" => {
                let mut builder = Session::builder()?
                    .with_parallel_execution(false)?
                    .with_config_entry("session.intra_op.allow_spinning", "0")?;
                if let Some(threads) = cpu_threads {
                    builder = builder.with_intra_threads(threads)?;
                }
                builder
                    .commit_from_file(path)
                    .map(|session| (session, "CPUExecutionProvider"))
            }
            "CUDAExecutionProvider" if cpu_threads.is_none() => Session::builder()?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_execution_providers([CUDAExecutionProvider::default()
                    .build()
                    .error_on_failure()])
                .and_then(|builder| builder.commit_from_file(path))
                .map(|session| (session, "CUDAExecutionProvider")),
            _ => {
                failures.push(format!(
                    "{provider}: không được hỗ trợ với cấu hình hiện tại"
                ));
                continue;
            }
        };
        match result {
            Ok(session) => {
                for message in failures {
                    eprintln!("Bộ thực thi ONNX không khả dụng: {message}");
                }
                return Ok(session);
            }
            Err(error) => failures.push(format!("{provider}: {error}")),
        }
    }
    bail!("Mở mô hình {}: {}", path.display(), failures.join("; "))
}

pub(crate) fn model_dimensions(
    session: &Session,
    configured_width: u32,
    configured_height: u32,
    default: u32,
) -> Result<(u32, u32)> {
    ensure!(
        session.inputs.len() == 1 && session.outputs.len() == 1,
        "Mô hình ONNX cần đúng một đầu vào và một đầu ra"
    );
    let ValueType::Tensor { ty, shape, .. } = &session.inputs[0].input_type else {
        bail!("Cần đầu vào tensor ONNX");
    };
    ensure!(
        *ty == TensorElementType::Float32
            && shape.len() == 4
            && (shape[0] == 1 || shape[0] < 0)
            && (shape[1] == 3 || shape[1] < 0),
        "Cần tensor float32 NCHW với batch 1 và ba kênh"
    );
    fn choose(configured: u32, model: i64, default: u32) -> Result<u32> {
        if model > 0 {
            let model: u32 = model.try_into()?;
            ensure!(
                configured == 0 || configured == model,
                "Kích thước đã cấu hình {configured} không khớp chiều ONNX cố định {model}"
            );
            Ok(model)
        } else if configured != 0 {
            Ok(configured)
        } else {
            Ok(default)
        }
    }
    let width = choose(configured_width, shape[3], default)?;
    let height = choose(configured_height, shape[2], default)?;
    ensure!(
        width > 0 && height > 0 && width <= 2048 && height <= 2048,
        "Kích thước mô hình {width}x{height} không được hỗ trợ"
    );
    Ok((width, height))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Letterbox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub scale: f32,
}

impl Letterbox {
    pub fn fit(source_w: u32, source_h: u32, width: u32, height: u32) -> Result<Self> {
        ensure!(source_w > 0 && source_h > 0, "Khung hình đầu vào rỗng");
        let scale = (width as f32 / source_w as f32).min(height as f32 / source_h as f32);
        let w = ((source_w as f32 * scale).round() as u32).clamp(1, width);
        let h = ((source_h as f32 * scale).round() as u32).clamp(1, height);
        Ok(Self {
            x: (width - w) / 2,
            y: (height - h) / 2,
            w,
            h,
            scale,
        })
    }
}
