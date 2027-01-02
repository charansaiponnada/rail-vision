//! Project Gaussians into a picture and blend them from front to back.
//!
//! The picture is cut into bands of rows that are drawn in parallel. Each Gaussian is approximated by
//! a flat ellipse in the picture and sorted by the depth of its centre, so large Gaussians that cross
//! each other can be drawn in the wrong order.
//!
//! The details follow the renderer inside Brush 0.3, because a splat only looks right when it is drawn
//! the way it was trained.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const BAND_ROWS: usize = 16;
/// Nothing closer than this is drawn. Scene units.
const NEAR: f32 = 0.01;
/// A Gaussian ends where it becomes fainter than one step of an 8-bit picture.
const FAINTEST: f32 = 1.0 / 255.0;
/// How far outside the picture, as a share of its size, the stretching of Gaussians still grows.
/// Without a limit, one beside the camera would smear across the whole picture.
const OUTSIDE: f32 = 0.15;
/// Blur in square pixels that keeps Gaussians thinner than a pixel visible.
const PIXEL_BLUR: f32 = 0.3;
/// A pixel this close to opaque is finished.
const FINISHED: f32 = 1e-4;

pub struct Splat {
    pub position: [f32; 3],
    pub colour: [f32; 3],
    pub sigma: [f32; 3],
    /// Quaternion w, x, y, z. Does not need unit length.
    pub rotation: [f32; 4],
    pub opacity: f32,
}

pub struct Camera {
    focal: [f32; 2],
    centre: [f32; 2],
    rotation: [[f32; 3]; 3],
    translation: [f32; 3],
}

pub struct Image {
    pub rgb: Vec<u8>,
    pub depth: Vec<f32>,
}

/// A Gaussian as it appears in the picture.
struct Ellipse {
    centre: [f32; 2],
    /// Inverse covariance: xx, xy, yy.
    shape: [f32; 3],
    half_size: [f32; 2],
    depth: f32,
    colour: [f32; 3],
    opacity: f32,
}

#[derive(Clone, Copy)]
struct Pixel {
    colour: [f32; 3],
    depth: f32,
    transparency: f32,
}

impl Camera {
    pub fn parse(line: &str) -> Result<Self, String> {
        let values = line
            .split_whitespace()
            .map(|word| {
                word.parse::<f32>()
                    .map_err(|_| format!("not a number: {word}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let [fx, fy, cx, cy, qw, qx, qy, qz, tx, ty, tz] = values[..] else {
            return Err(format!(
                "expected 11 numbers per camera, got {}",
                values.len()
            ));
        };
        Ok(Camera {
            focal: [fx, fy],
            centre: [cx, cy],
            rotation: matrix([qw, qx, qy, qz]),
            translation: [tx, ty, tz],
        })
    }
}

pub fn render(splats: &[Splat], camera: &Camera, width: usize, height: usize) -> Image {
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    let mut ellipses: Vec<Ellipse> = thread::scope(|scope| {
        let workers: Vec<_> = splats
            .chunks(splats.len().div_ceil(threads).max(1))
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .filter_map(|s| project(s, camera, width, height))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    ellipses.sort_unstable_by(|a, b| a.depth.total_cmp(&b.depth));

    let band_count = height.div_ceil(BAND_ROWS);
    let mut bands: Vec<Vec<u32>> = vec![Vec::new(); band_count];
    for (i, e) in ellipses.iter().enumerate() {
        let first = (e.centre[1] - e.half_size[1]).max(0.0) as usize / BAND_ROWS;
        let last = (e.centre[1] + e.half_size[1]).max(0.0) as usize / BAND_ROWS;
        for band in &mut bands[first..=last.min(band_count - 1)] {
            band.push(i as u32);
        }
    }

    let next = AtomicUsize::new(0);
    let mut drawn: Vec<(usize, Vec<Pixel>)> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let band = next.fetch_add(1, Ordering::Relaxed);
                        if band >= band_count {
                            return done;
                        }
                        let top = band * BAND_ROWS;
                        let rows = BAND_ROWS.min(height - top);
                        let members = bands[band].iter().map(|&i| &ellipses[i as usize]);
                        done.push((band, draw_band(members, top, rows, width)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    drawn.sort_unstable_by_key(|(band, _)| *band);

    let mut image = Image {
        rgb: Vec::new(),
        depth: Vec::new(),
    };
    for pixel in drawn.into_iter().flat_map(|(_, pixels)| pixels) {
        image.rgb.extend(pixel.colour.map(|c| (c * 255.0) as u8));
        let covered = 1.0 - pixel.transparency;
        image.depth.push(if covered > 0.5 {
            pixel.depth / covered
        } else {
            f32::INFINITY
        });
    }
    image
}

fn project(splat: &Splat, camera: &Camera, width: usize, height: usize) -> Option<Ellipse> {
    let r = &camera.rotation;
    let p = splat.position;
    let seen: [f32; 3] = std::array::from_fn(|i| {
        r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + camera.translation[i]
    });
    let [x, y, z] = seen;
    if z < NEAR || splat.opacity <= FAINTEST {
        return None;
    }
    let [fx, fy] = camera.focal;
    let centre = [fx * x / z + camera.centre[0], fy * y / z + camera.centre[1]];

    let limited = |slope: f32, size: usize, axis: usize| {
        let edge = |share: f32| (share * size as f32 - camera.centre[axis]) / camera.focal[axis];
        slope.clamp(edge(-OUTSIDE), edge(1.0 + OUTSIDE))
    };
    let (slope_x, slope_y) = (limited(x / z, width, 0), limited(y / z, height, 1));

    // Each column is one axis of the Gaussian, one standard deviation long, seen in the picture.
    let own = matrix(splat.rotation);
    let mut covariance = [PIXEL_BLUR, 0.0, PIXEL_BLUR];
    for axis in 0..3 {
        let arm: [f32; 3] = std::array::from_fn(|i| {
            splat.sigma[axis] * (0..3).map(|k| r[i][k] * own[k][axis]).sum::<f32>()
        });
        let across = fx * (arm[0] - slope_x * arm[2]) / z;
        let down = fy * (arm[1] - slope_y * arm[2]) / z;
        covariance[0] += across * across;
        covariance[1] += across * down;
        covariance[2] += down * down;
    }
    let [xx, xy, yy] = covariance;
    let determinant = xx * yy - xy * xy;
    let reach_squared = 2.0 * (splat.opacity / FAINTEST).ln();
    let half_size = [(reach_squared * xx).sqrt(), (reach_squared * yy).sqrt()];
    let visible = determinant > 0.0
        && determinant.is_finite()
        && centre[0] + half_size[0] >= 0.0
        && centre[1] + half_size[1] >= 0.0
        && centre[0] - half_size[0] < width as f32
        && centre[1] - half_size[1] < height as f32;
    visible.then(|| Ellipse {
        centre,
        shape: [yy / determinant, -xy / determinant, xx / determinant],
        half_size,
        depth: z,
        colour: splat.colour,
        opacity: splat.opacity,
    })
}

/// Draw one band of rows. The ellipses must come nearest first.
fn draw_band<'a>(
    ellipses: impl Iterator<Item = &'a Ellipse>,
    top: usize,
    rows: usize,
    width: usize,
) -> Vec<Pixel> {
    let empty = Pixel {
        colour: [0.0; 3],
        depth: 0.0,
        transparency: 1.0,
    };
    let mut pixels = vec![empty; rows * width];
    for e in ellipses {
        let (left, right) = span(e.centre[0], e.half_size[0], 0, width);
        let (upper, lower) = span(e.centre[1], e.half_size[1], top, top + rows);
        for row in upper..lower {
            let dy = row as f32 + 0.5 - e.centre[1];
            for column in left..right {
                let pixel = &mut pixels[(row - top) * width + column];
                if pixel.transparency < FINISHED {
                    continue;
                }
                let dx = column as f32 + 0.5 - e.centre[0];
                let spread =
                    e.shape[0] * dx * dx + 2.0 * e.shape[1] * dx * dy + e.shape[2] * dy * dy;
                let alpha = (e.opacity * (-0.5 * spread).exp()).min(0.999);
                if alpha < FAINTEST {
                    continue;
                }
                let weight = alpha * pixel.transparency;
                for (sum, colour) in pixel.colour.iter_mut().zip(e.colour) {
                    *sum += weight * colour;
                }
                pixel.depth += weight * e.depth;
                pixel.transparency *= 1.0 - alpha;
            }
        }
    }
    pixels
}

/// Return the pixels from `low` up to `high` that lie within `reach` of `centre`.
fn span(centre: f32, reach: f32, low: usize, high: usize) -> (usize, usize) {
    let start = (centre - reach).floor().max(low as f32) as usize;
    let end = (centre + reach).ceil().clamp(low as f32, high as f32) as usize;
    (start, end)
}

fn matrix([w, x, y, z]: [f32; 4]) -> [[f32; 3]; 3] {
    let s = 2.0 / (w * w + x * x + y * y + z * z);
    [
        [
            1.0 - s * (y * y + z * z),
            s * (x * y - z * w),
            s * (x * z + y * w),
        ],
        [
            s * (x * y + z * w),
            1.0 - s * (x * x + z * z),
            s * (y * z - x * w),
        ],
        [
            s * (x * z - y * w),
            s * (y * z + x * w),
            1.0 - s * (x * x + y * y),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(position: [f32; 3], colour: [f32; 3], opacity: f32) -> Splat {
        Splat {
            position,
            colour,
            sigma: [0.5; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            opacity,
        }
    }

    fn camera() -> Camera {
        Camera::parse("100 100 50.5 40.5 1 0 0 0 0 0 0").unwrap()
    }

    #[test]
    fn nearer_splat_covers_the_one_behind_whatever_the_file_order() {
        let red = || ball([0.0, 0.0, 5.0], [1.0, 0.0, 0.0], 1.0);
        let blue = || ball([0.0, 0.0, 9.0], [0.0, 0.0, 1.0], 1.0);
        for splats in [[red(), blue()], [blue(), red()]] {
            let image = render(&splats, &camera(), 100, 80);
            let middle = 40 * 100 + 50;
            assert!(image.rgb[middle * 3] >= 254 && image.rgb[middle * 3 + 2] == 0);
            assert!((image.depth[middle] - 5.0).abs() < 0.01);
        }
    }

    #[test]
    fn splat_lands_where_the_camera_should_see_it() {
        // 1 to the right and 0.5 down at a distance of 5 is 20 and 10 pixels from the centre.
        let image = render(
            &[ball([1.0, 0.5, 5.0], [0.0, 1.0, 0.0], 0.9)],
            &camera(),
            100,
            80,
        );
        let brightest = (0..8000).max_by_key(|i| image.rgb[i * 3 + 1]).unwrap();
        assert_eq!((brightest % 100, brightest / 100), (70, 50));
    }

    #[test]
    fn stretched_splat_follows_its_rotation() {
        // Long along x, then turned 90 degrees about the viewing axis, so it stands upright.
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let mut splat = ball([0.0, 0.0, 5.0], [1.0; 3], 1.0);
        splat.sigma = [1.0, 0.05, 0.05];
        splat.rotation = [half, 0.0, 0.0, half];
        let image = render(&[splat], &camera(), 100, 80);
        let red = |column: usize, row: usize| image.rgb[(row * 100 + column) * 3];
        assert!(red(50, 60) > 100 && red(70, 40) == 0);
    }

    #[test]
    fn empty_places_have_no_depth() {
        let image = render(&[ball([0.0, 0.0, -5.0], [1.0; 3], 1.0)], &camera(), 100, 80);
        assert!(image.depth.iter().all(|d| d.is_infinite()));
    }
}
