//! Render a Gaussian splat file along a list of camera positions, on the CPU.
//!
//!     splat_render scene.ply cameras.txt width height > frames.raw
//!
//! Each line of `cameras.txt` is one pinhole camera: `fx fy cx cy qw qx qy qz tx ty tz`. Lengths are
//! in pixels and in the units of the scene. The rotation and translation take scene points into the
//! camera (x right, y down, z forward), which is the convention of COLMAP.
//!
//! For each camera the program writes the picture (height x width x 3 bytes, RGB) and then the depth
//! along the camera axis (height x width little-endian 32-bit floats). Depth is infinite where the
//! scene is less than half opaque.
//!
//! Only the constant colour term is used, so train with spherical harmonics of degree 0.

mod ply;
mod render;

use std::io::{self, BufWriter, Write};
use std::{env, error::Error, fs};

use render::{render, Camera};

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let [scene, cameras, width, height] = arguments.as_slice() else {
        return Err("usage: splat_render scene.ply cameras.txt width height > frames.raw".into());
    };
    let (width, height) = (width.parse()?, height.parse()?);
    let splats = ply::read(&fs::read(scene)?)?;
    let cameras = fs::read_to_string(cameras)?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(Camera::parse)
        .collect::<Result<Vec<_>, _>>()?;

    let mut output = BufWriter::new(io::stdout().lock());
    for camera in &cameras {
        let image = render(&splats, camera, width, height);
        output.write_all(&image.rgb)?;
        for depth in &image.depth {
            output.write_all(&depth.to_le_bytes())?;
        }
    }
    output.flush()?;
    Ok(())
}
