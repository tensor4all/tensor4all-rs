fn normalize_lane(values: &[f64], scale: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(values.len());
    for &value in values {
        let scaled = value * scale + 1.0;
        if scaled.abs() > 1.0e-12 {
            out.push(scaled);
        }
    }
    out
}

pub fn added_a() -> u32 {
    11
}
