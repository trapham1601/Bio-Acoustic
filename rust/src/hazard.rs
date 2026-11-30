//! Quan sát thận trọng theo thời gian các bề mặt dày đặc trên dữ liệu độ sâu tương đối chưa hiệu chuẩn.
use std::time::Duration;

use crate::depth::DepthMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Front,
    Left,
    Right,
}

impl Direction {
    pub fn label(self) -> &'static str {
        match self {
            Self::Front => "FRONT",
            Self::Left => "LEFT",
            Self::Right => "RIGHT",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathObservation {
    Unknown,
    NoIndication(f32),
    Possible {
        direction: Direction,
        near_fraction: f32,
    },
}

/// Kiểm tra vùng trên/giữa để giảm ảnh hưởng của sàn gần. Tỷ lệ và giá trị mô hình
/// là dấu hiệu tương đối, không thể xác nhận lối đi thông thoáng, nhãn tường hay khoảng cách mét.
pub fn observe_depth(map: &DepthMap) -> PathObservation {
    if map.width < 24
        || map.height < 24
        || map.width.checked_mul(map.height) != Some(map.closeness.len())
    {
        return PathObservation::Unknown;
    }

    let mut valid = Vec::with_capacity(map.closeness.len());
    for &depth in &map.closeness {
        if !depth.is_finite() {
            continue;
        }
        if !(-1e-5..=1.0 + 1e-5).contains(&depth) {
            return PathObservation::Unknown;
        }
        valid.push(depth);
    }
    if (valid.len() as f64) < map.closeness.len() as f64 * 0.85 {
        return PathObservation::Unknown;
    }
    if percentile(&mut valid, 0.95) - percentile(&mut valid, 0.05) < 0.1 {
        return PathObservation::Unknown;
    }

    let row_min = map.height * 24 / 100;
    let row_max = map.height * 64 / 100;
    let mut largest = None::<f32>;
    for (direction, left, right) in [
        (Direction::Front, 39, 61),
        (Direction::Left, 16, 39),
        (Direction::Right, 61, 84),
    ] {
        let x0 = map.width * left / 100;
        let x1 = map.width * right / 100;
        let mut finite = 0;
        let mut near = 0;
        for row in row_min..row_max {
            for &depth in &map.closeness[row * map.width + x0..row * map.width + x1] {
                if depth.is_finite() {
                    finite += 1;
                    near += usize::from(depth >= 0.72);
                }
            }
        }
        if finite == 0 || (finite as f64) < ((row_max - row_min) * (x1 - x0)) as f64 * 0.85 {
            continue;
        }
        let fraction = near as f32 / finite as f32;
        if fraction >= 0.58 {
            return PathObservation::Possible {
                direction,
                near_fraction: fraction,
            };
        }
        largest = Some(largest.map_or(fraction, |previous| previous.max(fraction)));
    }
    largest.map_or(PathObservation::Unknown, PathObservation::NoIndication)
}

/// Dấu hiệu độ sâu từ máy quay: hai mặt bên bao quanh vùng giữa ở xa hơn.
/// Độ sâu tương đối không có đơn vị, không thể xác nhận khoảng trống hay bề rộng.
pub fn corridor_candidate(map: &DepthMap, orientation_rate_dps: Option<f64>) -> bool {
    if map.width < 32
        || map.height < 32
        || map.width.checked_mul(map.height) != Some(map.closeness.len())
        || orientation_rate_dps.is_some_and(|rate| !rate.is_finite() || rate > 18.0)
    {
        return false;
    }
    let valid: Vec<_> = map.closeness.iter().copied().filter(|value| value.is_finite()).collect();
    if valid.len() < map.closeness.len() * 85 / 100
        || valid.iter().any(|value| !(0.0..=1.0).contains(value))
    {
        return false;
    }
    let mut ordered = valid;
    if percentile(&mut ordered, 0.95) - percentile(&mut ordered, 0.05) < 0.1 {
        return false;
    }
    let median = |x0: f32, x1: f32, y0: f32, y1: f32| -> Option<f32> {
        let xa = (map.width as f32 * x0) as usize;
        let xb = (map.width as f32 * x1) as usize;
        let ya = (map.height as f32 * y0) as usize;
        let yb = (map.height as f32 * y1) as usize;
        let mut values = Vec::with_capacity((xb.saturating_sub(xa)) * (yb.saturating_sub(ya)));
        for row in ya..yb {
            values.extend(map.closeness[row * map.width + xa..row * map.width + xb]
                .iter().copied().filter(|value| value.is_finite()));
        }
        (values.len() >= 8).then(|| percentile(&mut values, 0.5))
    };
    let mut supported = 0;
    for (top, bottom) in [(0.27, 0.39), (0.40, 0.52), (0.53, 0.65)] {
        let Some(left) = median(0.08, 0.36, top, bottom) else { continue };
        let Some(center) = median(0.40, 0.60, top, bottom) else { continue };
        let Some(right) = median(0.64, 0.92, top, bottom) else { continue };
        if left - center >= 0.08 && right - center >= 0.08
            && left >= 0.58 && right >= 0.58 && center < 0.92
        {
            supported += 1;
        }
    }
    supported >= 2
}

fn percentile(values: &mut [f32], quantile: f64) -> f32 {
    let position = (values.len() - 1) as f64 * quantile;
    let rank = position.floor() as usize;
    let (_, lower, above) = values.select_nth_unstable_by(rank, f32::total_cmp);
    let upper = above
        .iter()
        .min_by(|a, b| a.total_cmp(b))
        .copied()
        .unwrap_or(*lower);
    *lower + (upper - *lower) * (position - rank as f64) as f32
}

#[derive(Clone, Copy, Debug)]
pub struct RelativeSample {
    pub sequence: u64,
    pub camera_epoch: u64,
    pub captured_at: Duration,
    pub observation: PathObservation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HazardState {
    CameraUnavailable,
    DepthUnavailable,
    Uncertain,
    Possible(Direction),
    RecentHold(Direction),
}

impl HazardState {
    pub fn status(self) -> &'static str {
        match self {
            Self::CameraUnavailable | Self::DepthUnavailable => "PERCEPTION_UNAVAILABLE",
            Self::Uncertain => "UNCERTAIN",
            Self::Possible(_) | Self::RecentHold(_) => "POSSIBLE_OBSTRUCTION",
        }
    }

    pub fn direction(self) -> &'static str {
        match self {
            Self::Possible(direction) | Self::RecentHold(direction) => direction.label(),
            _ => "UNKNOWN",
        }
    }

    pub fn source(self) -> &'static str {
        match self {
            Self::CameraUnavailable => "CAMERA",
            Self::DepthUnavailable => "MODELS_STALE",
            Self::Uncertain => "UNPROVEN_FREE_SPACE",
            Self::Possible(_) => "RELATIVE_DEPTH_UNCALIBRATED",
            Self::RecentHold(_) => "RECENT_UNVERIFIED_HOLD",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Possible(_) | Self::RecentHold(_) => "surface",
            _ => "unknown",
        }
    }
}

pub struct HazardMonitor {
    depth_age_limit: Duration,
    epoch: Option<u64>,
    last_camera_failure_at: Option<Duration>,
    last_sample: Option<u64>,
    pending: Option<(Direction, Duration)>,
    current: HazardState,
    last_confirmed: Option<(Direction, Duration)>,
}

impl HazardMonitor {
    pub fn new(depth_age_limit: Duration) -> Self {
        Self {
            depth_age_limit,
            epoch: None,
            last_camera_failure_at: None,
            last_sample: None,
            pending: None,
            current: HazardState::CameraUnavailable,
            last_confirmed: None,
        }
    }

    fn clear(&mut self) {
        self.last_sample = None;
        self.pending = None;
        self.last_confirmed = None;
        self.current = HazardState::Uncertain;
    }

    pub fn update(
        &mut self,
        now: Duration,
        camera_epoch: Option<u64>,
        relative: Option<RelativeSample>,
    ) -> HazardState {
        if self.epoch != camera_epoch {
            self.clear();
            self.epoch = camera_epoch;
        }
        let Some(epoch) = camera_epoch else {
            self.clear();
            self.last_camera_failure_at = Some(now);
            return HazardState::CameraUnavailable;
        };
        let Some(sample) = relative.filter(|p| {
            p.camera_epoch == epoch
                && self
                    .last_camera_failure_at
                    .is_none_or(|failure| p.captured_at > failure)
                && now
                    .checked_sub(p.captured_at)
                    .is_some_and(|age| age <= self.depth_age_limit)
        }) else {
            self.clear();
            return HazardState::DepthUnavailable;
        };
        if self.last_sample.is_none_or(|seq| seq < sample.sequence) {
            self.last_sample = Some(sample.sequence);
            self.current = match sample.observation {
                PathObservation::Possible { direction, .. } => {
                    let confirmed = self.pending.is_some_and(|(prior, captured_at)| {
                        prior == direction
                            && sample
                                .captured_at
                                .checked_sub(captured_at)
                                .is_some_and(|gap| !gap.is_zero() && gap <= self.depth_age_limit)
                    });
                    self.pending = Some((direction, sample.captured_at));
                    if confirmed {
                        self.last_confirmed = Some((direction, sample.captured_at));
                        HazardState::Possible(direction)
                    } else {
                        HazardState::Uncertain
                    }
                }
                _ => {
                    self.pending = None;
                    HazardState::Uncertain
                }
            };
        }
        if self.current == HazardState::Uncertain
            && let Some((direction, captured_at)) = self.last_confirmed
            && now.saturating_sub(captured_at) <= Duration::from_secs(2)
        {
            return HazardState::RecentHold(direction);
        }
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(left: usize, right: usize, top: usize, bottom: usize) -> DepthMap {
        let mut closeness = vec![0.0; 100 * 100];
        for y in top..bottom {
            for x in left..right {
                closeness[y * 100 + x] = 0.9;
            }
        }
        DepthMap {
            width: 100,
            height: 100,
            closeness,
        }
    }

    fn at(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    fn sample(seq: u64, ms: u64, observation: PathObservation) -> RelativeSample {
        RelativeSample {
            sequence: seq,
            camera_epoch: 7,
            captured_at: at(ms),
            observation,
        }
    }

    fn left() -> PathObservation {
        PathObservation::Possible {
            direction: Direction::Left,
            near_fraction: 0.9,
        }
    }

    #[test]
    fn checks_center_before_side_and_excludes_floor() {
        assert_eq!(
            observe_depth(&map(16, 61, 24, 64)),
            PathObservation::Possible {
                direction: Direction::Front,
                near_fraction: 1.0
            }
        );
        assert_eq!(
            observe_depth(&map(61, 84, 24, 64)),
            PathObservation::Possible {
                direction: Direction::Right,
                near_fraction: 1.0
            }
        );
        assert_eq!(
            observe_depth(&map(0, 100, 75, 100)),
            PathObservation::NoIndication(0.0)
        );
    }

    #[test]
    fn flat_out_of_range_and_invalid_maps_remain_unknown() {
        assert_eq!(
            observe_depth(&map(0, 100, 0, 100)),
            PathObservation::Unknown
        );
        let mut invalid = map(16, 61, 24, 64);
        invalid.closeness[12] = 2.0;
        assert_eq!(observe_depth(&invalid), PathObservation::Unknown);
        invalid.closeness.fill(f32::NAN);
        assert_eq!(observe_depth(&invalid), PathObservation::Unknown);
    }

    #[test]
    fn needs_distinct_fresh_depth_samples_after_each_camera_fault() {
        let mut monitor = HazardMonitor::new(at(1200));
        let a = sample(1, 100, left());
        assert_eq!(
            monitor.update(at(100), Some(7), Some(a)),
            HazardState::Uncertain
        );
        assert_eq!(
            monitor.update(at(400), Some(7), Some(a)),
            HazardState::Uncertain
        );
        let b = sample(2, 500, left());
        assert_eq!(
            monitor.update(at(500), Some(7), Some(b)),
            HazardState::Possible(Direction::Left)
        );
        let c = sample(3, 600, PathObservation::NoIndication(0.0));
        assert_eq!(
            monitor.update(at(600), Some(7), Some(c)),
            HazardState::RecentHold(Direction::Left)
        );
        assert_eq!(
            monitor.update(at(650), None, Some(c)),
            HazardState::CameraUnavailable
        );
        assert_eq!(
            monitor.update(at(670), Some(7), Some(c)),
            HazardState::DepthUnavailable
        );
        assert_eq!(
            monitor.update(at(700), Some(8), Some(b)),
            HazardState::DepthUnavailable
        );
        let mut recovered = sample(4, 800, left());
        recovered.camera_epoch = 8;
        assert_eq!(
            monitor.update(at(800), Some(8), Some(recovered)),
            HazardState::Uncertain
        );
    }

    #[test]
    fn replaying_the_same_result_cannot_extend_hold_or_freshness() {
        let mut monitor = HazardMonitor::new(at(1200));
        monitor.update(at(100), Some(7), Some(sample(1, 100, left())));
        monitor.update(at(200), Some(7), Some(sample(2, 200, left())));
        for ms in [500, 800, 1100, 1400, 1700, 2000] {
            assert_eq!(
                monitor.update(
                    at(ms),
                    Some(7),
                    Some(sample(ms, ms, PathObservation::Unknown))
                ),
                HazardState::RecentHold(Direction::Left)
            );
        }
        let sample = sample(2201, 2201, PathObservation::NoIndication(0.0));
        assert_eq!(
            monitor.update(at(2201), Some(7), Some(sample)),
            HazardState::Uncertain
        );
        assert_eq!(
            monitor.update(at(3402), Some(7), Some(sample)),
            HazardState::DepthUnavailable
        );
    }
}
