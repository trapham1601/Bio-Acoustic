//! Xem trực tiếp khung nguồn và kết quả tương ứng, không mở thêm camera.

use anyhow::{Context, Result};
use image::RgbImage;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone)]
pub(crate) struct Overlay {
    pub bounds: [f32; 4],
    pub text: String,
}

pub(crate) struct Capture {
    pub image: Option<Arc<RgbImage>>,
    pub epoch: u64,
    pub at: Instant,
    pub fps: Option<f64>,
    pub status: &'static str,
}

pub(crate) struct ResultFrame {
    pub image: Arc<RgbImage>,
    pub epoch: u64,
    pub at: Instant,
    pub detector_ms: f64,
    pub detector_fps: f64,
    pub objects: Vec<Overlay>,
}

#[derive(Default)]
struct ViewState {
    camera: Option<Capture>,
    result: Option<ResultFrame>,
    hazard: String,
}

#[derive(Default)]
struct Snapshot {
    image: Option<Arc<RgbImage>>,
    objects: Vec<Overlay>,
    camera_fps: Option<f64>,
    detector_fps: Option<f64>,
    detector_ms: Option<f64>,
    status: String,
    hazard: String,
}

impl ViewState {
    fn snapshot(&self, now: Instant) -> Snapshot {
        let Some(camera) = &self.camera else {
            return Snapshot {
                status: "Đang tải mô hình và mở camera…".into(),
                ..Snapshot::default()
            };
        };
        let camera_fresh = camera.status == "READY"
            && now.saturating_duration_since(camera.at) <= Duration::from_millis(1200);
        let result = self.result.as_ref().filter(|result| {
            camera_fresh
                && result.epoch == camera.epoch
                && now.saturating_duration_since(result.at) <= Duration::from_millis(750)
        });
        let status = if !camera_fresh {
            match camera.status {
                "CAMERA_DARK" => "Camera đang tối hoặc không có nguồn hình.",
                "FRAME_SIZE_MISMATCH" => "Kích thước camera không đúng cấu hình.",
                _ => "Tín hiệu camera gián đoạn.",
            }
        } else if result.is_none() {
            "Đang chờ kết quả nhận diện mới; đã ẩn khung cũ."
        } else {
            "Camera trực tiếp · khung vật thể theo ảnh suy luận"
        };
        Snapshot {
            image: if camera_fresh {
                result
                    .map(|result| result.image.clone())
                    .or_else(|| camera.image.clone())
            } else {
                None
            },
            objects: result
                .map(|result| result.objects.clone())
                .unwrap_or_default(),
            camera_fps: camera.fps,
            detector_fps: result.map(|result| result.detector_fps),
            detector_ms: result.map(|result| result.detector_ms),
            status: status.into(),
            hazard: if camera_fresh {
                self.hazard.clone()
            } else {
                String::new()
            },
        }
    }
}

#[derive(Clone)]
pub struct PreviewHandle {
    state: Arc<Mutex<ViewState>>,
    pub(crate) stop: Arc<AtomicBool>,
}

impl PreviewHandle {
    pub(crate) fn camera(&self, camera: Capture) {
        if let Ok(mut state) = self.state.lock() {
            state.camera = Some(camera);
        }
    }
    pub(crate) fn result(&self, result: ResultFrame) {
        if let Ok(mut state) = self.state.lock() {
            state.result = Some(result);
        }
    }
    pub(crate) fn hazard(&self, status: &str, direction: &str, label: &str, corridor: bool) {
        let place = match direction {
            "FRONT" => "phía trước",
            "LEFT" => "bên trái",
            "RIGHT" => "bên phải",
            _ => "gần camera",
        };
        let name = match label {
            "wall" => "tường",
            "corner of wall" => "góc tường",
            "door" => "cửa",
            "glass door" => "cửa kính",
            "staircase" => "cầu thang",
            "step" => "bậc thềm",
            "pole" => "cột",
            "bollard" => "trụ chắn",
            _ => crate::narration::name_vi(label).unwrap_or("vật cản"),
        };
        let text = if status == "POSSIBLE_OBSTRUCTION" {
            format!("CẢNH BÁO: Có thể có {name} {place}.")
        } else if status == "PERCEPTION_UNAVAILABLE" {
            "Nhận diện đang gián đoạn. Chưa xác nhận được vật cản.".into()
        } else if corridor {
            "Hai bên có thể có tường; lối đi có thể hẹp.".into()
        } else {
            "Chưa xác nhận lối đi an toàn. Khoảng cách chưa hiệu chuẩn.".into()
        };
        if let Ok(mut state) = self.state.lock() {
            state.hazard = text;
        }
    }
}

pub struct Preview {
    handle: PreviewHandle,
    worker: Option<thread::JoinHandle<Result<()>>>,
}

impl Preview {
    pub fn open() -> Result<Self> {
        #[cfg(not(windows))]
        anyhow::bail!(
            "Cửa sổ xem trực tiếp Rust hiện hỗ trợ Windows; hãy bỏ --preview khi chạy không có màn hình."
        );
        #[cfg(windows)]
        {
            let handle = PreviewHandle {
                state: Arc::new(Mutex::new(ViewState::default())),
                stop: Arc::new(AtomicBool::new(false)),
            };
            let window_handle = handle.clone();
            let (ready, receive) = std::sync::mpsc::sync_channel(1);
            let worker = thread::Builder::new()
                .name("camera-preview".into())
                .spawn(move || native::run(window_handle, ready))?;
            if let Err(error) = receive
                .recv_timeout(Duration::from_secs(5))
                .context("Không nhận được cửa sổ camera")?
            {
                handle.stop.store(true, Ordering::Relaxed);
                let _ = worker.join();
                anyhow::bail!(error);
            }
            Ok(Self {
                handle,
                worker: Some(worker),
            })
        }
    }
    pub fn handle(&self) -> PreviewHandle {
        self.handle.clone()
    }
    pub fn is_closed(&self) -> bool {
        self.handle.stop.load(Ordering::Relaxed)
    }
}

impl Drop for Preview {
    fn drop(&mut self) {
        self.handle.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

type Area = (i32, i32, i32, i32);
fn fit_rect(width: i32, height: i32, source_width: u32, source_height: u32) -> Area {
    if width <= 0 || height <= 0 || source_width == 0 || source_height == 0 {
        return (0, 0, 0, 0);
    }
    let scale = (width as f64 / source_width as f64).min(height as f64 / source_height as f64);
    let w = (source_width as f64 * scale).round() as i32;
    let h = (source_height as f64 * scale).round() as i32;
    ((width - w) / 2, (height - h) / 2, w, h)
}

fn box_rect(bounds: [f32; 4], (x, y, w, h): Area) -> Option<Area> {
    if !bounds.iter().all(|v| v.is_finite()) || w <= 0 || h <= 0 {
        return None;
    }
    let [a, b, c, d] = bounds.map(|v| v.clamp(0.0, 1.0));
    if a >= c || b >= d {
        return None;
    }
    Some((
        x + (a * w as f32).round() as i32,
        y + (b * h as f32).round() as i32,
        x + (c * w as f32).round() as i32,
        y + (d * h as f32).round() as i32,
    ))
}

#[cfg(windows)]
mod native {
    use super::*;
    use std::{
        mem::{size_of, zeroed},
        ptr::{null, null_mut},
        sync::mpsc::SyncSender,
    };
    use windows_sys::Win32::{
        Foundation::*, Graphics::Gdi::*, System::LibraryLoader::GetModuleHandleW,
        UI::WindowsAndMessaging::*,
    };

    const HEADER: i32 = 104;
    const FOOTER: i32 = 40;
    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    struct Canvas {
        dc: HDC,
        bitmap: HBITMAP,
        old: HGDIOBJ,
        width: i32,
        height: i32,
    }
    impl Canvas {
        unsafe fn new(screen: HDC, width: i32, height: i32) -> Option<Self> {
            unsafe {
                let dc = CreateCompatibleDC(screen);
                if dc.is_null() {
                    return None;
                }
                let bitmap = CreateCompatibleBitmap(screen, width, height);
                if bitmap.is_null() {
                    DeleteDC(dc);
                    return None;
                }
                let old = SelectObject(dc, bitmap);
                Some(Self {
                    dc,
                    bitmap,
                    old,
                    width,
                    height,
                })
            }
        }
    }
    impl Drop for Canvas {
        fn drop(&mut self) {
            unsafe {
                SelectObject(self.dc, self.old);
                DeleteObject(self.bitmap);
                DeleteDC(self.dc);
            }
        }
    }
    struct Window {
        handle: PreviewHandle,
        canvas: Option<Canvas>,
        font: HFONT,
    }
    impl Drop for Window {
        fn drop(&mut self) {
            self.canvas.take();
            unsafe {
                DeleteObject(self.font);
            }
        }
    }

    pub(super) fn run(
        handle: PreviewHandle,
        ready: SyncSender<std::result::Result<(), String>>,
    ) -> Result<()> {
        let result = unsafe { open_window(handle.clone(), &ready) };
        if let Err(error) = &result {
            let _ = ready.try_send(Err(format!("Không mở được cửa sổ camera: {error:#}")));
        }
        handle.stop.store(true, Ordering::Relaxed);
        result
    }

    unsafe fn open_window(
        handle: PreviewHandle,
        ready: &SyncSender<std::result::Result<(), String>>,
    ) -> Result<()> {
        unsafe {
            let instance = GetModuleHandleW(null());
            let class = wide("BioAcousticRustPreview");
            let mut wc: WNDCLASSW = zeroed();
            wc.lpfnWndProc = Some(window_proc);
            wc.hInstance = instance;
            wc.lpszClassName = class.as_ptr();
            wc.hCursor = LoadCursorW(null_mut(), IDC_ARROW);
            anyhow::ensure!(
                RegisterClassW(&wc) != 0 || GetLastError() == 1410,
                "Đăng ký cửa sổ: {}",
                std::io::Error::last_os_error()
            );
            let face = wide("Segoe UI");
            let mut window = Box::new(Window {
                handle,
                canvas: None,
                font: CreateFontW(
                    -20,
                    0,
                    0,
                    0,
                    400,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET as u32,
                    0,
                    0,
                    CLEARTYPE_QUALITY as u32,
                    0,
                    face.as_ptr(),
                ),
            });
            let title = wide("BIO-ACOUSTIC Rust — Xem trực tiếp camera");
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                60,
                50,
                1280,
                860,
                null_mut(),
                null_mut(),
                instance,
                (&mut *window as *mut Window).cast(),
            );
            anyhow::ensure!(
                !hwnd.is_null(),
                "Tạo cửa sổ: {}",
                std::io::Error::last_os_error()
            );
            if SetTimer(hwnd, 1, 33, None) == 0 {
                DestroyWindow(hwnd);
                anyhow::bail!("Không khởi tạo được nhịp hiển thị camera");
            }
            ShowWindow(hwnd, SW_SHOWNORMAL);
            // Lần đầu có thể nhận SW_HIDE từ trình mở ẩn cửa sổ dòng lệnh.
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            let _ = ready.send(Ok(()));
            println!(
                "{}",
                serde_json::json!({"event":"preview_opened","backend":"WIN32_GDI","camera_shared":true})
            );
            let mut message: MSG = zeroed();
            loop {
                let state = GetMessageW(&mut message, null_mut(), 0, 0);
                if state <= 0 {
                    break;
                }
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            if IsWindow(hwnd) != 0 {
                DestroyWindow(hwnd);
            }
            println!("{}", serde_json::json!({"event":"preview_closed"}));
            Ok(())
        }
    }

    unsafe extern "system" fn window_proc(
        hwnd: HWND,
        message: u32,
        w: WPARAM,
        l: LPARAM,
    ) -> LRESULT {
        unsafe {
            if message == WM_NCCREATE {
                let create = &*(l as *const CREATESTRUCTW);
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, create.lpCreateParams as isize);
            }
            let pointer = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut Window;
            if !pointer.is_null() {
                let window = &mut *pointer;
                match message {
                    WM_TIMER => {
                        if window.handle.stop.load(Ordering::Relaxed) {
                            DestroyWindow(hwnd);
                        } else {
                            InvalidateRect(hwnd, null(), 0);
                        }
                        return 0;
                    }
                    WM_CLOSE => {
                        window.handle.stop.store(true, Ordering::Relaxed);
                        DestroyWindow(hwnd);
                        return 0;
                    }
                    WM_KEYDOWN if w == 27 || w == 81 => {
                        SendMessageW(hwnd, WM_CLOSE, 0, 0);
                        return 0;
                    }
                    WM_ERASEBKGND => return 1,
                    WM_PAINT => {
                        let mut ps: PAINTSTRUCT = zeroed();
                        let dc = BeginPaint(hwnd, &mut ps);
                        paint(hwnd, dc, window);
                        EndPaint(hwnd, &ps);
                        return 0;
                    }
                    WM_DESTROY => {
                        PostQuitMessage(0);
                        return 0;
                    }
                    _ => {}
                }
            }
            DefWindowProcW(hwnd, message, w, l)
        }
    }

    unsafe fn text(dc: HDC, value: &str, mut rect: RECT, color: u32) {
        unsafe {
            SetTextColor(dc, color);
            let value = wide(value);
            DrawTextW(
                dc,
                value.as_ptr(),
                (value.len() - 1) as i32,
                &mut rect,
                DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX,
            );
        }
    }
    unsafe fn fill(dc: HDC, rect: RECT, color: u32) {
        unsafe {
            let brush = CreateSolidBrush(color);
            FillRect(dc, &rect, brush);
            DeleteObject(brush);
        }
    }

    unsafe fn paint(hwnd: HWND, screen: HDC, window: &mut Window) {
        unsafe {
            let mut rect: RECT = zeroed();
            GetClientRect(hwnd, &mut rect);
            let (width, height) = (rect.right, rect.bottom);
            if width < 1 || height < 1 {
                return;
            }
            if window
                .canvas
                .as_ref()
                .is_none_or(|c| (c.width, c.height) != (width, height))
            {
                window.canvas = Canvas::new(screen, width, height);
            }
            let Some(canvas) = &window.canvas else {
                return;
            };
            let dc = canvas.dc;
            let snapshot = window
                .handle
                .state
                .lock()
                .ok()
                .map(|s| s.snapshot(Instant::now()))
                .unwrap_or_default();
            fill(dc, rect, 0x001b1612);
            let old_font = SelectObject(dc, window.font);
            SetBkMode(dc, TRANSPARENT as i32);
            let rate = |n: Option<f64>| n.map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into());
            let line = format!(
                "Máy quay {} FPS   |   Nhận diện {} FPS (trung bình phiên)   |   Suy luận {} ms",
                rate(snapshot.camera_fps),
                rate(snapshot.detector_fps),
                rate(snapshot.detector_ms)
            );
            text(
                dc,
                &line,
                RECT {
                    left: 16,
                    top: 4,
                    right: width - 16,
                    bottom: 36,
                },
                0x00ffffff,
            );
            text(
                dc,
                &snapshot.status,
                RECT {
                    left: 16,
                    top: 36,
                    right: width - 16,
                    bottom: 66,
                },
                0x00e5d4be,
            );
            text(
                dc,
                &snapshot.hazard,
                RECT {
                    left: 16,
                    top: 66,
                    right: width - 16,
                    bottom: 100,
                },
                0x0078dfff,
            );
            if let Some(image) = snapshot.image {
                let (x, y, w, h) = fit_rect(
                    width,
                    (height - HEADER - FOOTER).max(0),
                    image.width(),
                    image.height(),
                );
                let area = (x, y + HEADER, w, h);
                let mut pixels = Vec::with_capacity(image.as_raw().len() / 3 * 4);
                for rgb in image.as_raw().chunks_exact(3) {
                    pixels.extend_from_slice(&[rgb[2], rgb[1], rgb[0], 0]);
                }
                let mut info: BITMAPINFO = zeroed();
                info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
                info.bmiHeader.biWidth = image.width() as i32;
                info.bmiHeader.biHeight = -(image.height() as i32);
                info.bmiHeader.biPlanes = 1;
                info.bmiHeader.biBitCount = 32;
                info.bmiHeader.biCompression = BI_RGB;
                StretchDIBits(
                    dc,
                    area.0,
                    area.1,
                    w,
                    h,
                    0,
                    0,
                    image.width() as i32,
                    image.height() as i32,
                    pixels.as_ptr().cast(),
                    &info,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                );
                let pen = CreatePen(PS_SOLID, 2, 0x007cfa59);
                let old_pen = SelectObject(dc, pen);
                let old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
                for overlay in snapshot.objects {
                    if let Some((left, top, right, bottom)) = box_rect(overlay.bounds, area) {
                        Rectangle(dc, left, top, right, bottom);
                        let label = RECT {
                            left,
                            top: (top - 28).max(HEADER),
                            right: (left + (overlay.text.chars().count() as i32 * 11 + 18))
                                .min(width),
                            bottom: (top - 28).max(HEADER) + 28,
                        };
                        fill(dc, label, 0x00231b14);
                        text(dc, &overlay.text, label, 0x00ffffff);
                    }
                }
                SelectObject(dc, old_pen);
                SelectObject(dc, old_brush);
                DeleteObject(pen);
            } else {
                text(
                    dc,
                    &snapshot.status,
                    RECT {
                        left: 24,
                        top: HEADER,
                        right: width - 24,
                        bottom: height - FOOTER,
                    },
                    0x00ffffff,
                );
            }
            text(
                dc,
                "Q / Esc hoặc đóng cửa sổ để dừng. Khoảng cách là ước lượng chưa kiểm chứng.",
                RECT {
                    left: 16,
                    top: height - FOOTER,
                    right: width - 16,
                    bottom: height,
                },
                0x00e5d4be,
            );
            SelectObject(dc, old_font);
            BitBlt(screen, 0, 0, width, height, dc, 0, 0, SRCCOPY);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };

    #[test]
    fn image_and_boxes_keep_their_geometry_when_the_window_resizes() {
        let area = fit_rect(800, 600, 1280, 720);
        assert_eq!(area, (0, 75, 800, 450));
        assert_eq!(
            box_rect([-0.2, 0.1, 1.2, 0.9], area),
            Some((0, 120, 800, 480))
        );
        assert!(box_rect([f32::NAN, 0.0, 1.0, 1.0], area).is_none());
        assert!(box_rect([0.8, 0.0, 0.2, 1.0], area).is_none());
    }

    #[test]
    fn stale_or_previous_camera_results_never_draw_boxes_on_the_live_image() {
        let now = Instant::now();
        let image = Arc::new(RgbImage::new(4, 4));
        let mut state = ViewState::default();
        state.camera = Some(Capture {
            image: Some(image.clone()),
            epoch: 2,
            at: now,
            fps: Some(30.0),
            status: "READY",
        });
        state.result = Some(ResultFrame {
            image: image.clone(),
            epoch: 1,
            at: now,
            detector_ms: 40.0,
            detector_fps: 25.0,
            objects: vec![Overlay {
                bounds: [0.0, 0.0, 1.0, 1.0],
                text: "người".into(),
            }],
        });
        assert!(state.snapshot(now).objects.is_empty());
        state.result.as_mut().unwrap().epoch = 2;
        assert_eq!(state.snapshot(now).objects.len(), 1);
        assert!(
            state
                .snapshot(now + Duration::from_millis(751))
                .objects
                .is_empty()
        );
        state.camera.as_mut().unwrap().status = "CAMERA_DARK";
        assert!(state.snapshot(now).image.is_none());
        assert!(state.snapshot(now).objects.is_empty());
    }
}
