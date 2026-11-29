//! Obstacle hints from uncalibrated YOLOE masks and estimated-depth regions.
use crate::{depth::DepthMap, hazard::{Direction, PathObservation}};

pub fn normalized_label(label: &str) -> &str {
    if label == "electric fan" { "fan" } else { label }
}

pub fn cue_label(label: &str) -> Option<&'static str> {
    Some(match normalized_label(label) {
        "wall" => "wall", "corner of wall" => "corner of wall", "door" => "door",
        "glass door" => "glass door", "staircase" => "staircase", "step" => "step",
        "pole" => "pole", "bollard" => "bollard", "backpack" => "backpack",
        "chair" => "chair", "table" => "table", "bicycle" => "bicycle",
        "vehicle" => "vehicle", "fan" => "fan", "shoe rack" => "shoe rack",
        "person" => "person", "dog" => "dog",
        _ => return None,
    })
}

pub fn obstacle_name(label: &str) -> Option<&'static str> {
    cue_label(label).filter(|name| !matches!(*name, "person" | "dog"))
}

pub fn walkway_mask(label: &str, confidence: f32, mask: &[u8], width: usize, height: usize)
    -> Option<(Direction, f32)>
{
    obstacle_name(label)?;
    if !confidence.is_finite() || confidence < 0.42 || width.min(height) < 24
        || width.checked_mul(height) != Some(mask.len()) {
        return None;
    }
    let y0 = height * 24 / 100;
    let y1 = height * 85 / 100;
    let x0 = width * 8 / 100;
    let x1 = width * 92 / 100;
    let left = width * 37 / 100;
    let right = width * 63 / 100;
    let (mut head, mut sides) = (0, [0, 0]);
    let mut tallest = 0;
    for x in x0..x1 {
        let column = (y0..y1).filter(|&y| mask[y * width + x] != 0).count();
        tallest = tallest.max(column);
        match x {
            x if x < left => sides[0] += column,
            x if x >= right => sides[1] += column,
            _ => head += column,
        }
    }
    let occupied = head + sides[0] + sides[1];
    let density = occupied as f32 / ((y1 - y0) * (x1 - x0)) as f32;
    let thin = matches!(label, "corner of wall" | "pole" | "bollard");
    if density < 0.06 && (!thin || density < 0.012 || (tallest as f32) < 0.35 * (y1-y0) as f32) {
        return None;
    }
    let front = head as f32 >= 0.55 * occupied as f32
        || (head as f32 >= 0.30 * occupied as f32 && head as f32 >= 0.06 * ((y1-y0)*(right-left)) as f32);
    let direction = if front { Direction::Front }
        else if sides[0] >= sides[1] { Direction::Left } else { Direction::Right };
    Some((direction, density))
}

pub fn metric_hypothesis(estimates: &DepthMap) -> PathObservation {
    if estimates.width.min(estimates.height) < 24
        || estimates.width.checked_mul(estimates.height) != Some(estimates.closeness.len()) {
        return PathObservation::Unknown;
    }
    let top = estimates.height * 30 / 100;
    let bottom = estimates.height * 64 / 100;
    let mut max = None::<f32>;
    for (direction, x0, x1) in [(Direction::Front, 37, 63), (Direction::Left, 12, 37), (Direction::Right, 63, 88)] {
        let left = estimates.width * x0 / 100;
        let right = estimates.width * x1 / 100;
        let mut valid = 0;
        let mut near = 0;
        for y in top..bottom {
            for sample in &estimates.closeness[y * estimates.width + left..y * estimates.width + right] {
                if sample.is_finite() && *sample > 0.1 {
                    valid += 1;
                    near += usize::from(*sample < 1.5);
                }
            }
        }
        if (valid as f32) < 0.8 * ((bottom-top)*(right-left)) as f32 { continue; }
        let fraction = near as f32 / valid as f32;
        if fraction >= 0.55 {
            return PathObservation::Possible { direction, near_fraction: fraction };
        }
        max = Some(max.map_or(fraction, |old| old.max(fraction)));
    }
    max.map_or(PathObservation::Unknown, PathObservation::NoIndication)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_and_narrow_corner_qualify_only_in_the_walking_field() {
        let mut mask = vec![0; 10000];
        for y in 30..70 {
            for x in 38..62 { mask[y * 100 + x] = 1; }
        }
        assert_eq!(walkway_mask("wall", 0.8, &mask, 100, 100).unwrap().0, Direction::Front);
        assert!(walkway_mask("wall", 0.3, &mask, 100, 100).is_none());
        assert!(walkway_mask("person", 0.9, &mask, 100, 100).is_none());
        mask.fill(0);
        for y in 30..75 {
            for x in 14..16 { mask[y * 100 + x] = 1; }
        }
        assert!(walkway_mask("wall", 0.8, &mask, 100, 100).is_none());
        assert_eq!(walkway_mask("corner of wall", 0.8, &mask, 100, 100).unwrap().0, Direction::Left);
    }

    #[test]
    fn flat_near_metric_surface_is_unverified_and_missing_data_is_unknown() {
        let mut meters = DepthMap { width: 100, height: 100, closeness: vec![1.0;10000] };
        assert!(matches!(metric_hypothesis(&meters), PathObservation::Possible { direction: Direction::Front, .. }));
        meters.closeness.fill(f32::NAN);
        assert_eq!(metric_hypothesis(&meters), PathObservation::Unknown);
    }
}
