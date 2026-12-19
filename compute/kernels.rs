// Browser compute kernel. No allocator, dependencies or JS bridge per pixel.
#[no_mangle]
pub extern "C" fn ripple_step(a: *const f32, b: *mut f32, w: usize, h: usize, damping: f32) {
    if w < 3 || h < 3 || w > 1024 || h > 1024 || !damping.is_finite() { return; }
    // Caller supplies two distinct, valid w*h buffers in linear memory.
    unsafe {
        let a = core::slice::from_raw_parts(a, w*h);
        let b = core::slice::from_raw_parts_mut(b, w*h);
        for y in 1..h-1 {
            for x in 1..w-1 {
                let k = y*w+x;
                b[k] = ((a[k-1]+a[k+1]+a[k-w]+a[k+w])*0.5-b[k])*damping;
            }
        }
    }
}
#[no_mangle]
pub extern "C" fn rgba_from_rgb_planar(src: *const f32, dst: *mut u8, n: usize) {
    if n > 4096*4096 { return; }
    unsafe {
        let src = core::slice::from_raw_parts(src, n*3);
        let dst = core::slice::from_raw_parts_mut(dst, n*4);
        for i in 0..n {
            for c in 0..3 { dst[4*i+c] = (src[c*n+i].clamp(0.0,1.0)*255.0).round() as u8; }
            dst[4*i+3]=255;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn ripple_center() {
        let a=[0.,2.,0.,2.,0.,2.,0.,2.,0.]; let mut b=[0.;9];
        ripple_step(a.as_ptr(),b.as_mut_ptr(),3,3,0.5);
        assert_eq!(b[4],2.);
    }
    #[test] fn pixels() {
        let a=[1.,0.,0.5];let mut b=[0;4];
        rgba_from_rgb_planar(a.as_ptr(),b.as_mut_ptr(),1);
        assert_eq!(b,[255,0,128,255]);
    }
}
