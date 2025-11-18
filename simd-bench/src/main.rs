#![allow(non_snake_case)]
#![feature(portable_simd)]

use std::time::Instant;
use std::arch::x86_64::*;

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = _mm256_setzero_ps();
    for i in (0..a.len()).step_by(8) {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let prod = _mm256_mul_ps(va, vb);
        sum = _mm256_add_ps(sum, prod);
    }

    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), sum);
    tmp.iter().sum::<f32>()
}

fn main() {
    let n = 10_000_000;
    let a = vec![1.0; n];
    let b = vec![1.0; n];

    // Scalar
    let t1 = Instant::now();
    let res1 = dot_scalar(&a, &b);
    println!("scalar: {}, {:?}ms", res1, t1.elapsed().as_millis());

    // SIMD
    if is_x86_feature_detected!("avx2") {
        let t2 = Instant::now();
        let res2 = unsafe { dot_avx(&a, &b) };
        println!("avx2: {}, {:?}ms", res2, t2.elapsed().as_millis());
    } else {
        println!("AVX2 not supported on this CPU");
    }
}
