//! Microbenchmarks of the quantized matmuls on the CPU that a decoding step uses.
//!
//! The weights are synthetic (fixed seed) with the shapes of Qwen3-4B. Only
//! candle's public API is used, so the figures include the same repacking, the
//! same thread pool and the same barriers a real stage sees. `GB/s` is the
//! effective bandwidth: compact bytes of the weights divided by the median of
//! one call. It is the definition of the ~22 GB/s figure for Q4_K.
//!
//! ```text
//! cargo run --release -p iamule-model --example cpu_kernels -- --only q4k --rows 1,5,16
//! ```

use std::env;
use std::time::{Duration, Instant};

use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};

const ALL_ROWS: &[usize] = &[1, 2, 5, 16, 17, 64, 512];

struct Case {
    name: &'static str,
    dtype: GgmlDType,
    n: usize,
    k: usize,
    /// A small quantized tensor repeated up to `n` rows, for the huge head.
    seed_rows: usize,
}

fn cases() -> Vec<Case> {
    let case = |name, dtype, n, k| Case {
        name,
        dtype,
        n,
        k,
        seed_rows: n,
    };
    vec![
        case("q4k attn_q", GgmlDType::Q4K, 4096, 2560),
        case("q4k attn_k", GgmlDType::Q4K, 1024, 2560),
        case("q4k attn_v", GgmlDType::Q4K, 1024, 2560),
        case("q4k attn_output", GgmlDType::Q4K, 2560, 4096),
        case("q4k ffn_gate", GgmlDType::Q4K, 9728, 2560),
        case("q4k ffn_up", GgmlDType::Q4K, 9728, 2560),
        case("q4k ffn_down", GgmlDType::Q4K, 2560, 9728),
        case("q6k ffn_down", GgmlDType::Q6K, 2560, 9728),
        case("q6k attn_v", GgmlDType::Q6K, 1024, 2560),
        Case {
            name: "q6k head",
            dtype: GgmlDType::Q6K,
            n: 151_936,
            k: 2560,
            seed_rows: 128,
        },
    ]
}

/// A deterministic value in `(-1, 1)`: no dependencies, just for a benchmark.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

fn weights(c: &Case) -> QTensor {
    let dev = Device::Cpu;
    let seed = values(c.seed_rows * c.k, c.n as u64 + c.k as u64);
    let small = Tensor::from_vec(seed, (c.seed_rows, c.k), &dev).unwrap();
    let q = QTensor::quantize(&small, c.dtype).unwrap();
    if c.seed_rows == c.n {
        return q;
    }
    let bytes = q.data().unwrap();
    let repeated = bytes.repeat(c.n / c.seed_rows);
    qtensor_from_ggml(c.dtype, &repeated, vec![c.n, c.k], &dev).unwrap()
}

fn percent(sorted: &[Duration], q: usize) -> Duration {
    let i = (sorted.len() * q / 100).min(sorted.len() - 1);
    sorted[i]
}

fn median(sorted: &[Duration]) -> Duration {
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2
    } else {
        sorted[mid]
    }
}

fn cpu_name() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            if let Some(line) = info.lines().find(|l| l.starts_with("model name")) {
                return line.split_once(':').unwrap().1.trim().to_string();
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = std::process::Command::new("reg")
            .args([
                "query",
                r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                "/v",
                "ProcessorNameString",
            ])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().find(|l| l.contains("ProcessorNameString")) {
                return line
                    .split_whitespace()
                    .skip(2)
                    .collect::<Vec<_>>()
                    .join(" ");
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

/// Copy of `level()` from `vendor/candle-core/src/quantized/repack_x86.rs`, which is
/// `pub(crate)` and cannot be imported: keep the two the same.
fn x86_level() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let force_avx2 = env::var("MISTRALRS_FORCE_AVX2").as_deref() == Ok("1");
        let force_vnni = env::var("MISTRALRS_FORCE_AVXVNNI").as_deref() == Ok("1");
        if !force_avx2
            && !force_vnni
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return "avx512-vnni";
        }
        if !force_avx2
            && (force_vnni || std::arch::is_x86_feature_detected!("avxvnni"))
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return "avx-vnni";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "avx2";
        }
        "portable"
    }
    #[cfg(not(target_arch = "x86_64"))]
    "portable"
}

struct Args {
    only: String,
    rows: Vec<usize>,
    reps: Option<usize>,
}

fn args() -> Args {
    let mut only = String::new();
    let mut rows = ALL_ROWS.to_vec();
    let mut reps = None;
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--only" => only = it.next().expect("--only needs a name"),
            "--rows" => {
                rows = it
                    .next()
                    .expect("--rows needs a list")
                    .split(',')
                    .map(|s| s.trim().parse().expect("invalid number of rows"))
                    .collect();
            }
            "--reps" => reps = Some(it.next().expect("--reps needs a number").parse().unwrap()),
            other => panic!("unknown argument {other}"),
        }
    }
    Args { only, rows, reps }
}

fn main() {
    let args = args();
    println!("# Quantized matmuls on the CPU\n");
    println!("- CPU: {}", cpu_name());
    println!("- x86 level: {}", x86_level());
    for var in [
        "MISTRALRS_FORCE_AVX2",
        "MISTRALRS_FORCE_AVXVNNI",
        "CANDLE_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ] {
        println!(
            "- `{var}`: {}",
            env::var(var).unwrap_or_else(|_| "(unset)".into())
        );
    }
    println!("\n| Case | m | ms (median) | p10 (ms) | effective GB/s |");
    println!("|---|---:|---:|---:|---:|");

    for c in cases() {
        if !c.name.contains(&args.only) {
            continue;
        }
        let w = weights(&c);
        let matmul = QMatMul::from_qtensor(w).unwrap();
        let compact_bytes = c.n * c.k / c.dtype.block_size() * c.dtype.type_size();
        for &m in &args.rows {
            let x = Tensor::from_vec(values(m * c.k, 7), (m, c.k), &Device::Cpu).unwrap();
            for _ in 0..3 {
                matmul.forward(&x).unwrap();
            }
            let reps = args.reps.unwrap_or(if m <= 16 { 200 } else { 20 });
            let mut times: Vec<Duration> = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                let out = matmul.forward(&x).unwrap();
                times.push(t0.elapsed());
                // The result is kept so the optimizer does not skip the call.
                std::hint::black_box(out);
            }
            times.sort_unstable();
            let ms = median(&times).as_secs_f64() * 1e3;
            let p10 = percent(&times, 10).as_secs_f64() * 1e3;
            let gbs = compact_bytes as f64 / (median(&times).as_secs_f64() * 1e9);
            println!(
                "| {} | {} | {:.3} | {:.3} | {:.1} |",
                c.name, m, ms, p10, gbs
            );
        }
    }
}
