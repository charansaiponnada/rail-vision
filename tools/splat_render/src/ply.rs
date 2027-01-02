//! Read the binary splat layout of the original 3D Gaussian splatting code.

use crate::render::Splat;

/// Constant spherical harmonic, which splat files use to store plain colour.
const SH_CONSTANT: f32 = 0.282_094_79;

pub fn read(bytes: &[u8]) -> Result<Vec<Splat>, String> {
    const END: &[u8] = b"end_header\n";
    let body = bytes
        .windows(END.len())
        .position(|window| window == END)
        .ok_or("not a PLY file: no end_header line")?
        + END.len();
    let header = std::str::from_utf8(&bytes[..body]).map_err(|e| e.to_string())?;

    let mut count = 0;
    let mut names = Vec::new();
    for line in header.lines() {
        match line.split_whitespace().collect::<Vec<_>>()[..] {
            ["format", format, _] if format != "binary_little_endian" => {
                return Err(format!("unsupported PLY format {format}"));
            }
            ["element", "vertex", number] => {
                count = number.parse().map_err(|_| "bad vertex count")?
            }
            ["element", other, _] => return Err(format!("unexpected PLY element {other}")),
            ["property", "float", name] => names.push(name),
            ["property", ..] => return Err(format!("unsupported PLY property: {line}")),
            _ => {}
        }
    }
    let stride = names.len() * 4;
    if stride == 0 || bytes.len() - body < count * stride {
        return Err("the PLY file is shorter than its header says".into());
    }
    let column = |name: &str| {
        names
            .iter()
            .position(|n| *n == name)
            .ok_or(format!("the PLY file has no {name} column"))
    };
    let columns = |names: [&str; 3]| -> Result<[usize; 3], String> {
        Ok([column(names[0])?, column(names[1])?, column(names[2])?])
    };
    let position = columns(["x", "y", "z"])?;
    let colour = columns(["f_dc_0", "f_dc_1", "f_dc_2"])?;
    let scale = columns(["scale_0", "scale_1", "scale_2"])?;
    let turn = columns(["rot_1", "rot_2", "rot_3"])?;
    let (turn_w, opacity) = (column("rot_0")?, column("opacity")?);

    Ok(bytes[body..body + count * stride]
        .chunks_exact(stride)
        .map(|row| {
            let value = |i: usize| f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
            Splat {
                position: position.map(value),
                colour: colour.map(|i| (0.5 + SH_CONSTANT * value(i)).max(0.0)),
                sigma: scale.map(|i| value(i).exp()),
                rotation: [
                    value(turn_w),
                    value(turn[0]),
                    value(turn[1]),
                    value(turn[2]),
                ],
                opacity: 1.0 / (1.0 + (-value(opacity)).exp()),
            }
        })
        .collect())
}
