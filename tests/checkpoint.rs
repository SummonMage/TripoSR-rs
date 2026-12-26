use anyhow::Result;
use std::path::PathBuf;

#[test]
#[ignore = "requires TRIPOSR_WEIGHTS directory and TRIPOSR_IMAGE fixture"]
fn official_checkpoint() -> Result<()> {
    let weights = PathBuf::from(std::env::var("TRIPOSR_WEIGHTS")?);
    let image = PathBuf::from(std::env::var("TRIPOSR_IMAGE")?);
    let scene = triposr::reconstruct(&weights, &image)?;
    let points: Vec<_> = (0..32usize.pow(3))
        .map(|i| [i % 32, i / 32 % 32, i / 1024].map(|v| (v as f32 / 15.5 - 1.) * triposr::RADIUS))
        .collect();
    let samples = scene.query(&points)?;
    let inside = samples.iter().filter(|s| s.density > 25.).count();
    eprintln!("{inside}/{} samples above the surface threshold", points.len());
    assert!(inside > 0 && inside < points.len());
    assert!(samples.iter().flat_map(|s| s.color).all(|v| (0. ..=1.).contains(&v)));
    Ok(())
}
