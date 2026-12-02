//! Tên vật thể tiếng Việt và nhịp đọc được dùng chung trong chương trình Rust gốc.

use std::collections::{HashMap, HashSet};

/// Tên đã Việt hóa cho các nhãn được dùng trong cả hai hồ sơ bộ nhận diện.
pub fn name_vi(label: &str) -> Option<&'static str> {
    Some(match label {
        "person" => "người",
        "car" => "ô tô",
        "bus" => "xe buýt",
        "truck" => "xe tải",
        "motorcycle" => "xe máy",
        "bicycle" => "xe đạp",
        "dog" => "chó",
        "cat" => "mèo",
        "chair" => "ghế",
        "traffic light" => "đèn giao thông",
        "bench" => "ghế dài",
        "train" => "tàu hỏa",
        "bird" => "chim",
        "stop sign" => "biển dừng",
        "laptop" => "máy tính",
        "bottle" => "chai",
        "cup" => "cốc",
        "backpack" => "ba lô",
        "suitcase" => "va li",
        "handbag" => "túi xách",
        "dining table" => "bàn ăn",
        "table" => "bàn",
        "couch" => "ghế sô pha",
        "bed" => "giường",
        "potted plant" => "chậu cây",
        "toilet" => "bồn cầu",
        "tv" => "ti vi",
        "refrigerator" => "tủ lạnh",
        "sink" => "bồn rửa",
        "fire hydrant" => "trụ cứu hỏa",
        "parking meter" => "đồng hồ đỗ xe",
        "fan" => "quạt",
        "shoe rack" => "kệ giày",
        "cabinet" => "tủ",
        "shelf" => "kệ",
        "microwave" => "lò vi sóng",
        "oven" => "lò nướng",
        "toaster" => "máy nướng bánh",
        "cell phone" => "điện thoại",
        "remote" => "điều khiển",
        "keyboard" => "bàn phím",
        "mouse" => "chuột máy tính",
        "book" => "sách",
        "clock" => "đồng hồ",
        "vase" => "lọ hoa",
        "scissors" => "kéo",
        "teddy bear" => "gấu bông",
        "hair drier" => "máy sấy tóc",
        "toothbrush" => "bàn chải",
        "wine glass" => "ly rượu",
        "fork" => "nĩa",
        "knife" => "dao",
        "spoon" => "thìa",
        "bowl" => "bát",
        "umbrella" => "ô",
        "tie" => "cà vạt",
        "boat" => "thuyền",
        "airplane" => "máy bay",
        "horse" => "ngựa",
        "sheep" => "cừu",
        "cow" => "bò",
        "elephant" => "voi",
        "bear" => "gấu",
        "zebra" => "ngựa vằn",
        "giraffe" => "hươu cao cổ",
        "frisbee" => "đĩa bay",
        "skis" => "ván trượt tuyết",
        "snowboard" => "ván trượt tuyết",
        "sports ball" => "quả bóng",
        "kite" => "diều",
        "baseball bat" => "gậy bóng chày",
        "baseball glove" => "găng bóng chày",
        "skateboard" => "ván trượt",
        "surfboard" => "ván lướt sóng",
        "tennis racket" => "vợt tennis",
        "banana" => "chuối",
        "apple" => "táo",
        "sandwich" => "bánh mì kẹp",
        "orange" => "cam",
        "broccoli" => "bông cải xanh",
        "carrot" => "cà rốt",
        "hot dog" => "bánh mì xúc xích",
        "pizza" => "bánh pizza",
        "donut" => "bánh vòng",
        "cake" => "bánh ngọt",
        "vật thể chưa xác định" => "vật thể chưa xác định",
        _ => return None,
    })
}

fn sentence(name: &str) -> String {
    let mut characters = name.chars();
    match characters.next() {
        Some(first) => format!("{}{}.", first.to_uppercase(), characters.as_str()),
        None => String::new(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DistanceBand {
    Near,
    Mid,
    Far,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageFootprint {
    Small,
    Medium,
    Large,
}

#[derive(Clone, Copy, Debug)]
pub struct SpeechObservation<'a> {
    pub track_id: u64,
    pub class_name: &'a str,
    pub confidence: f32,
    pub azimuth_deg: f32,
    pub last_seen_ns: u64,
    pub distance_band: DistanceBand,
    pub relative_depth: Option<f32>,
    pub footprint: Option<ImageFootprint>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Direction {
    Left,
    Front,
    Right,
}

impl Direction {
    fn from_azimuth(degrees: f32) -> Self {
        if degrees < -12.0 {
            Self::Left
        } else if degrees > 12.0 {
            Self::Right
        } else {
            Self::Front
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Left => "bên trái",
            Self::Front => "phía trước",
            Self::Right => "bên phải",
        }
    }
}

/// Mô tả quan sát tương đối. Chỉ riêng khung bao không cho biết khoảng cách.
pub fn description(object: &SpeechObservation<'_>) -> String {
    let label = name_vi(object.class_name).unwrap_or(object.class_name);
    let direction = Direction::from_azimuth(object.azimuth_deg).description();
    let distance = if object.relative_depth.is_some_and(f32::is_finite) {
        match object.distance_band {
            DistanceBand::Near => "có vẻ gần",
            DistanceBand::Mid => "ở khoảng trung gian",
            DistanceBand::Far => "có vẻ xa",
            DistanceBand::Unknown => "chưa rõ khoảng cách",
        }
    } else {
        "chưa xác định được khoảng cách"
    };
    let footprint = match object.footprint {
        Some(ImageFootprint::Small) => ", chiếm vùng nhỏ trong hình",
        Some(ImageFootprint::Medium) => ", chiếm vùng vừa trong hình",
        Some(ImageFootprint::Large) => ", chiếm vùng lớn trong hình",
        None => "",
    };
    format!("{label}, {direction}, {distance}{footprint}")
}

#[derive(Debug, Eq, PartialEq)]
struct DescriptionSignature {
    class_name: String,
    distance_band: DistanceBand,
    direction: Direction,
    footprint: Option<ImageFootprint>,
}

/// Đọc thông báo khi quan sát thay đổi và nhắc lại vật thể còn trong tầm nhìn.
#[derive(Debug)]
pub struct AnnouncementPolicy {
    seen: HashMap<u64, (DescriptionSignature, f64)>,
    repeat_seconds: [f64; 4],
}

impl Default for AnnouncementPolicy {
    fn default() -> Self {
        Self::new(6.0, 11.0, 18.0)
    }
}

impl AnnouncementPolicy {
    pub fn new(near_repeat_s: f64, mid_repeat_s: f64, far_repeat_s: f64) -> Self {
        Self {
            seen: HashMap::new(),
            repeat_seconds: [near_repeat_s, mid_repeat_s, far_repeat_s, 11.0],
        }
    }

    pub fn candidates(&mut self, objects: &[SpeechObservation<'_>], now_s: f64) -> Vec<(u64, String)> {
        let visible: HashSet<_> = objects.iter().map(|object| object.track_id).collect();
        self.seen.retain(|track_id, _| visible.contains(track_id));

        fn priority(band: DistanceBand) -> usize {
            match band {
                DistanceBand::Near => 0,
                DistanceBand::Mid => 1,
                DistanceBand::Far => 2,
                DistanceBand::Unknown => 3,
            }
        }

        let mut ordered: Vec<_> = objects.iter().collect();
        ordered.sort_by(|left, right| {
            priority(left.distance_band)
                .cmp(&priority(right.distance_band))
                .then_with(|| right.confidence.total_cmp(&left.confidence))
        });

        let mut result = Vec::new();
        for object in ordered.into_iter().take(3) {
            let signature = DescriptionSignature {
                class_name: object.class_name.to_owned(),
                distance_band: object.distance_band,
                direction: Direction::from_azimuth(object.azimuth_deg),
                footprint: object.footprint,
            };
            let delay = self.repeat_seconds[priority(object.distance_band)];
            if self.seen.get(&object.track_id).is_none_or(|(old, spoken_s)| {
                old != &signature || now_s - spoken_s >= delay
            }) {
                result.push((object.track_id, description(object)));
                self.seen.insert(object.track_id, (signature, now_s));
            }
        }
        result
    }
}

#[derive(Debug)]
struct IdentityPresence {
    first_sample_ns: u64,
    opened_at_s: f64,
    last_seen_at_s: f64,
    announced: bool,
}

#[derive(Clone, Copy, Debug)]
struct VisibleIdentity {
    last_seen_ns: u64,
    azimuth_deg: f32,
    confidence: f32,
}

/// Bên gọi chỉ đánh dấu tên sau khi chấp nhận đưa thông báo vào hàng đợi đọc.
#[derive(Debug)]
pub struct ObjectSpeechPolicy {
    stable_ns: u64,
    interval_s: f64,
    rearm_s: f64,
    fresh_s: f64,
    presence: HashMap<String, IdentityPresence>,
    visible: HashMap<String, VisibleIdentity>,
    last_announced_at_s: f64,
}

impl Default for ObjectSpeechPolicy {
    fn default() -> Self {
        Self::new(180_000_000, 3.0, 4.0, 4.5)
    }
}

impl ObjectSpeechPolicy {
    pub fn new(stable_ns: u64, interval_s: f64, rearm_s: f64, fresh_s: f64) -> Self {
        Self {
            stable_ns,
            interval_s,
            rearm_s,
            fresh_s,
            presence: HashMap::new(),
            visible: HashMap::new(),
            last_announced_at_s: f64::NEG_INFINITY,
        }
    }

    pub fn observe(&mut self, objects: &[SpeechObservation<'_>], now_s: f64) {
        self.presence.retain(|_, state| now_s - state.last_seen_at_s < self.rearm_s);
        self.visible.clear();
        for object in objects {
            let label = object.class_name;
            if label == "vật thể chưa xác định" || name_vi(label).is_none() {
                continue;
            }
            if self.visible.get(label).is_none_or(|best| object.confidence > best.confidence) {
                self.visible.insert(label.to_owned(), VisibleIdentity {
                    last_seen_ns: object.last_seen_ns,
                    azimuth_deg: object.azimuth_deg,
                    confidence: object.confidence,
                });
            }
        }

        for (label, object) in &self.visible {
            let state = self.presence.entry(label.clone()).or_insert(IdentityPresence {
                first_sample_ns: object.last_seen_ns,
                opened_at_s: now_s,
                last_seen_at_s: now_s,
                announced: false,
            });
            if !state.announced && now_s - state.last_seen_at_s > 0.35 {
                state.first_sample_ns = object.last_seen_ns;
                state.opened_at_s = now_s;
            }
            state.last_seen_at_s = now_s;
        }
    }

    pub fn candidate(&self, now_s: f64) -> Option<(&str, String)> {
        if now_s - self.last_announced_at_s < self.interval_s {
            return None;
        }
        let (label, _, _) = self.visible.iter()
            .filter_map(|(label, object)| {
                let state = self.presence.get(label)?;
                let delta = object.last_seen_ns.saturating_sub(state.first_sample_ns);
                (!state.announced && now_s - state.opened_at_s <= self.fresh_s
                    && delta > 0 && delta >= self.stable_ns)
                    .then_some((label, state, object))
            })
            .min_by(|(left_label, left_state, left), (right_label, right_state, right)| {
                right_state.opened_at_s.total_cmp(&left_state.opened_at_s)
                    .then_with(|| left.azimuth_deg.abs().total_cmp(&right.azimuth_deg.abs()))
                    .then_with(|| right.confidence.total_cmp(&left.confidence))
                    .then_with(|| left_label.cmp(right_label))
            })?;
        Some((label, sentence(name_vi(label)?)))
    }

    pub fn mark_announced(&mut self, label: &str, now_s: f64) -> bool {
        let Some(state) = self.presence.get_mut(label) else {
            return false;
        };
        state.announced = true;
        self.last_announced_at_s = now_s;
        true
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HazardObservation<'a> {
    /// Trạng thái nhận biết hiện tại, ví dụ POSSIBLE_OBSTRUCTION.
    pub status: &'a str,
    /// FRONT, LEFT hoặc RIGHT biểu thị hướng của quan sát đã định vị.
    pub direction: &'a str,
    pub label: &'a str,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum AlertKey {
    Unavailable,
    DepthUnavailable,
    Obstruction(String, String),
}

/// Yêu cầu bằng chứng ổn định và áp dụng chung thời gian chờ giữa các cảnh báo.
#[derive(Debug)]
pub struct AlertSpeechPolicy {
    pub front_only: bool,
    cooldown_s: f64,
    repeat_s: f64,
    stable_s: f64,
    pending: Option<(AlertKey, f64)>,
    last_announced_at_s: f64,
    last_by_key: HashMap<AlertKey, f64>,
}

impl Default for AlertSpeechPolicy {
    fn default() -> Self {
        Self::new(25.0, 90.0, 1.5)
    }
}

impl AlertSpeechPolicy {
    pub fn new(cooldown_s: f64, repeat_s: f64, stable_s: f64) -> Self {
        Self {
            front_only: false,
            cooldown_s,
            repeat_s,
            stable_s,
            pending: None,
            last_announced_at_s: f64::NEG_INFINITY,
            last_by_key: HashMap::new(),
        }
    }

    pub fn candidate(
        &mut self,
        hazard: HazardObservation<'_>,
        health: &str,
        now_s: f64,
    ) -> Option<String> {
        if self.front_only && (hazard.status != "POSSIBLE_OBSTRUCTION" || hazard.direction != "FRONT"
            || matches!(health, "BOOT" | "CAMERA_MISSING" | "CAMERA_DARK" | "CAMERA_SLOW")) {
            self.pending = None;
            return None;
        }
        let health = if self.front_only { "READY" } else { health };
        let warning = match health {
            "BOOT" => None,
            "DEPTH_STALE" => Some((
                AlertKey::DepthUnavailable,
                "Tín hiệu khoảng cách gián đoạn.".to_owned(),
            )),
            "CAMERA_MISSING" | "CAMERA_DARK" | "CAMERA_SLOW" | "DETECTOR_STALE" => {
                Some((AlertKey::Unavailable, "Tín hiệu nhận diện gián đoạn.".to_owned()))
            }
            _ if hazard.status == "PERCEPTION_UNAVAILABLE" => {
                Some((AlertKey::Unavailable, "Tín hiệu nhận diện gián đoạn.".to_owned()))
            }
            _ if hazard.status == "POSSIBLE_OBSTRUCTION" => {
                let place = match hazard.direction {
                    "FRONT" => Direction::Front.description(),
                    "LEFT" => Direction::Left.description(),
                    "RIGHT" => Direction::Right.description(),
                    _ => "gần máy quay",
                };
                let kind = match hazard.label {
                    "wall" => "tường",
                    "corner of wall" => "góc tường",
                    "door" => "cửa",
                    "glass door" => "cửa kính",
                    "staircase" => "cầu thang",
                    "step" => "bậc thềm",
                    "pole" => "cột",
                    "bollard" => "trụ chắn",
                    other => name_vi(other).unwrap_or("vật cản"),
                };
                Some((
                    AlertKey::Obstruction(hazard.direction.to_owned(), kind.to_owned()),
                    format!("Có thể có {kind} {place}."),
                ))
            }
            _ => None,
        };
        let Some((key, text)) = warning else {
            self.pending = None;
            return None;
        };
        let since_s = match &self.pending {
            Some((active, started_s)) if active == &key => *started_s,
            _ => {
                self.pending = Some((key.clone(), now_s));
                now_s
            }
        };
        let hold_s = match key {
            AlertKey::Unavailable | AlertKey::DepthUnavailable => self.stable_s.max(3.0),
            AlertKey::Obstruction(..) => self.stable_s,
        };
        let last_warning_s = self.last_by_key.get(&key).copied().unwrap_or(f64::NEG_INFINITY);
        if now_s - since_s < hold_s
            || now_s - self.last_announced_at_s < self.cooldown_s
            || now_s - last_warning_s < self.repeat_s
        {
            return None;
        }
        self.last_announced_at_s = now_s;
        self.last_by_key.insert(key, now_s);
        Some(text)
    }
}

/// Thông báo thưa về hành lang, có xác nhận theo thời gian và dung sai ngắt quãng ngắn.
#[derive(Debug)]
pub struct CorridorSpeechPolicy {
    stable_s: f64,
    repeat_s: f64,
    dropout_s: f64,
    first_seen_s: Option<f64>,
    last_seen_s: Option<f64>,
    last_spoken_s: f64,
}

impl CorridorSpeechPolicy {
    pub fn new(stable_s: f64, repeat_s: f64, dropout_s: f64) -> Self {
        Self { stable_s, repeat_s, dropout_s, first_seen_s: None,
            last_seen_s: None, last_spoken_s: f64::NEG_INFINITY }
    }

    pub fn candidate(&mut self, present: bool, now_s: f64, semantic_walls: bool) -> Option<String> {
        if present {
            self.first_seen_s.get_or_insert(now_s);
            self.last_seen_s=Some(now_s);
        } else if self.last_seen_s.is_none_or(|last| now_s-last>self.dropout_s) {
            self.first_seen_s=None;
            self.last_seen_s=None;
            self.last_spoken_s=f64::NEG_INFINITY;
            return None;
        }
        let first=self.first_seen_s?;
        if now_s-first<self.stable_s || now_s-self.last_spoken_s<self.repeat_s {
            return None;
        }
        self.last_spoken_s=now_s;
        let sides=if semantic_walls {"Hai bên có vẻ là tường"}
            else {"Hai bên có vẻ có bề mặt gần"};
        Some(format!("{sides}; lối đi có thể hẹp. Chưa đo được bề rộng, hãy đi chậm và kiểm tra bằng gậy."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(label: &str, seconds: f64) -> SpeechObservation<'_> {
        SpeechObservation {
            track_id: 1,
            class_name: label,
            confidence: 0.94,
            azimuth_deg: -18.0,
            last_seen_ns: (seconds * 1_000_000_000.0).round() as u64,
            distance_band: DistanceBand::Near,
            relative_depth: None,
            footprint: Some(ImageFootprint::Large),
        }
    }

    #[test]
    fn static_identity_is_confirmed_only_on_distinct_samples_and_rearms() {
        let mut policy = ObjectSpeechPolicy::default();
        let bottle = object("bottle", 1.0);
        policy.observe(&[bottle], 1.0);
        policy.observe(&[bottle], 1.2);
        assert_eq!(policy.candidate(1.2), None);
        policy.observe(&[object("bottle", 1.22)], 1.22);
        assert_eq!(policy.candidate(1.22), Some(("bottle", "Chai.".into())));
        assert!(policy.mark_announced("bottle", 1.22));
        policy.observe(&[object("bottle", 4.0)], 4.0);
        assert_eq!(policy.candidate(4.22), None);
        policy.observe(&[], 8.0);
        policy.observe(&[object("bottle", 9.0)], 9.0);
        policy.observe(&[object("bottle", 9.2)], 9.2);
        assert_eq!(policy.candidate(9.2), Some(("bottle", "Chai.".into())));
    }

    #[test]
    fn prolonged_dropout_restarts_confirmation() {
        let mut policy = ObjectSpeechPolicy::default();
        policy.observe(&[object("refrigerator", 1.0)], 1.0);
        policy.observe(&[object("refrigerator", 1.5)], 1.5);
        assert_eq!(policy.candidate(1.5), None);
        policy.observe(&[object("refrigerator", 1.75)], 1.75);
        assert_eq!(policy.candidate(1.75), Some(("refrigerator", "Tủ lạnh.".into())));
    }

    #[test]
    fn description_does_not_treat_image_footprint_as_distance() {
        let bottle = object("bottle", 1.0);
        let mut policy = AnnouncementPolicy::default();
        assert_eq!(policy.candidates(&[bottle], 1.0), vec![
            (1, "chai, bên trái, chưa xác định được khoảng cách, chiếm vùng lớn trong hình".into()),
        ]);
        assert!(policy.candidates(&[bottle], 2.0).is_empty());
    }

    #[test]
    fn front_only_mode_suppresses_sides_and_fault_speech_but_keeps_front_warnings() {
        for (status, direction, health) in [
            ("POSSIBLE_OBSTRUCTION", "LEFT", "READY"),
            ("POSSIBLE_OBSTRUCTION", "RIGHT", "READY"),
            ("POSSIBLE_OBSTRUCTION", "UNKNOWN", "READY"),
            ("PERCEPTION_UNAVAILABLE", "UNKNOWN", "CAMERA_MISSING"),
            ("UNCERTAIN", "UNKNOWN", "DEPTH_STALE"),
            ("POSSIBLE_OBSTRUCTION", "FRONT", "CAMERA_DARK"),
        ] {
            let mut policy = AlertSpeechPolicy::default();
            policy.front_only = true;
            let hazard = HazardObservation { status, direction, label: "wall" };
            assert!(policy.candidate(hazard, health, 0.0).is_none());
            assert!(policy.candidate(hazard, health, 60.0).is_none());
        }
        for label in ["wall", "corner of wall", "chair"] {
            let mut policy = AlertSpeechPolicy::default();
            policy.front_only = true;
            let hazard = HazardObservation { status: "POSSIBLE_OBSTRUCTION", direction: "FRONT", label };
            assert!(policy.candidate(hazard, "DEPTH_STALE", 0.0).is_none());
            assert!(policy.candidate(hazard, "DEPTH_STALE", 2.0).is_some());
            assert!(policy.candidate(hazard, "READY", 2.1).is_none());
        }
    }

    #[test]
    fn warning_waits_and_observes_shared_cooldown() {
        let mut policy = AlertSpeechPolicy::default();
        let obscured = HazardObservation { status: "PERCEPTION_UNAVAILABLE", direction: "", label: "" };
        let wall = HazardObservation { status: "POSSIBLE_OBSTRUCTION", direction: "FRONT", label: "wall" };
        assert_eq!(policy.candidate(obscured, "BOOT", 0.0), None);
        assert_eq!(policy.candidate(obscured, "DEPTH_STALE", 1.0), None);
        assert_eq!(policy.candidate(obscured, "DEPTH_STALE", 3.9), None);
        assert_eq!(policy.candidate(obscured, "DEPTH_STALE", 4.0).as_deref(),
                   Some("Tín hiệu khoảng cách gián đoạn."));
        assert_eq!(policy.candidate(wall, "READY", 5.0), None);
        assert_eq!(policy.candidate(wall, "READY", 6.5), None);
        assert_eq!(policy.candidate(wall, "READY", 29.0).as_deref(),
                   Some("Có thể có tường phía trước."));
    }
}
