use std::env;
use std::fs;
use std::io::Read;

use flate2::read::GzDecoder;
use rand::seq::SliceRandom;
use serde::Deserialize;

const DIMS: usize = 14;
const NUM_CLUSTERS: usize = 4096;
const QUANT_SCALE: f32 = 10000.0;
const KMEANS_ITERATIONS: usize = 15;

#[derive(Deserialize)]
struct Reference {
    vector: Vec<f64>,
    label: String,
}

fn main() {
    let resources_dir = env::var("RESOURCES_DIR").unwrap_or_else(|_| "./resources".to_string());
    let output_path = env::var("OUTPUT_PATH").unwrap_or_else(|_| "./index.bin".to_string());

    eprintln!("=== IVF Index Builder (Rust) ===");
    eprintln!("Resources: {}", resources_dir);
    eprintln!("Output: {}", output_path);
    eprintln!("Clusters: {}, Scale: {}, K-means iterations: {}", NUM_CLUSTERS, QUANT_SCALE as u32, KMEANS_ITERATIONS);

    // Step 1: Decompress and parse references
    eprintln!("\nStep 1: Decompressing references.json.gz...");
    let gz_path = format!("{}/references.json.gz", resources_dir);
    let gz_data = fs::read(&gz_path).expect("Failed to read references.json.gz");
    let mut decoder = GzDecoder::new(&gz_data[..]);
    let mut json_str = String::new();
    decoder.read_to_string(&mut json_str).expect("Failed to decompress");
    eprintln!("  Decompressed: {:.1} MB", json_str.len() as f64 / 1024.0 / 1024.0);

    eprintln!("Step 2: Parsing JSON...");
    let references: Vec<Reference> = serde_json::from_str(&json_str).expect("Failed to parse JSON");
    let n = references.len();
    eprintln!("  Parsed {} reference vectors", n);
    drop(json_str); // free memory

    // Step 3: Extract vectors and labels
    eprintln!("Step 3: Extracting vectors and labels...");
    let mut vectors = vec![0.0f32; n * DIMS];
    let mut labels = vec![0u8; n];

    for (i, r) in references.iter().enumerate() {
        for d in 0..DIMS {
            vectors[i * DIMS + d] = r.vector[d] as f32;
        }
        labels[i] = if r.label == "fraud" { 1 } else { 0 };
    }
    eprintln!("  Vectors: {:.1} MB", (vectors.len() * 4) as f64 / 1024.0 / 1024.0);
    drop(references);

    // Step 4: K-means clustering
    eprintln!("\nStep 4: K-means clustering ({} clusters, {} iterations)...", NUM_CLUSTERS, KMEANS_ITERATIONS);
    let start = std::time::Instant::now();

    let mut centroids = vec![0.0f32; NUM_CLUSTERS * DIMS];
    let mut assignments = vec![0u16; n];

    // Initialize centroids via random sampling
    eprintln!("  Initializing centroids (random sample)...");
    {
        let mut rng = rand::thread_rng();
        let mut indices: Vec<usize> = (0..n).collect();
        indices.partial_shuffle(&mut rng, NUM_CLUSTERS);
        for c in 0..NUM_CLUSTERS {
            let src = indices[c] * DIMS;
            let dst = c * DIMS;
            centroids[dst..dst + DIMS].copy_from_slice(&vectors[src..src + DIMS]);
        }
    }
    eprintln!("  {} centroids initialized", NUM_CLUSTERS);

    // K-means iterations
    eprintln!("  Running iterations...");
    let mut cluster_sizes = vec![0u32; NUM_CLUSTERS];
    let mut cluster_sums = vec![0.0f64; NUM_CLUSTERS * DIMS];

    for iter in 0..KMEANS_ITERATIONS {
        let iter_start = std::time::Instant::now();

        // Assignment step with early exit
        let mut changed = 0u64;
        for i in 0..n {
            let ib = i * DIMS;
            let mut best_dist = f32::MAX;
            let mut best_cluster = 0u16;

            for c in 0..NUM_CLUSTERS {
                let cb = c * DIMS;
                // First 8 dims with early exit
                let mut partial = 0.0f32;
                for d in 0..8 {
                    let diff = vectors[ib + d] - centroids[cb + d];
                    partial += diff * diff;
                }
                if partial >= best_dist { continue; }

                // Remaining 6 dims
                let mut dist = partial;
                for d in 8..DIMS {
                    let diff = vectors[ib + d] - centroids[cb + d];
                    dist += diff * diff;
                }
                if dist < best_dist {
                    best_dist = dist;
                    best_cluster = c as u16;
                }
            }

            if assignments[i] != best_cluster {
                assignments[i] = best_cluster;
                changed += 1;
            }
        }

        // Update step
        cluster_sizes.fill(0);
        cluster_sums.fill(0.0);

        for i in 0..n {
            let c = assignments[i] as usize;
            cluster_sizes[c] += 1;
            let ib = i * DIMS;
            let cb = c * DIMS;
            for d in 0..DIMS {
                cluster_sums[cb + d] += vectors[ib + d] as f64;
            }
        }

        for c in 0..NUM_CLUSTERS {
            let size = cluster_sizes[c];
            if size == 0 { continue; }
            let cb = c * DIMS;
            for d in 0..DIMS {
                centroids[cb + d] = (cluster_sums[cb + d] / size as f64) as f32;
            }
        }

        let iter_time = iter_start.elapsed();
        let pct = (changed as f64 / n as f64) * 100.0;
        eprintln!("  Iteration {}/{}: {} changes ({:.2}%) ({:.1}s)",
            iter + 1, KMEANS_ITERATIONS, changed, pct, iter_time.as_secs_f64());

        if changed == 0 || (changed as f64) < (n as f64 * 0.0005) {
            eprintln!("  Converged!");
            break;
        }
    }

    eprintln!("  K-means completed in {:.1}s", start.elapsed().as_secs_f64());

    // Log cluster size stats
    let min_size = *cluster_sizes.iter().min().unwrap();
    let max_size = *cluster_sizes.iter().max().unwrap();
    eprintln!("  Cluster sizes: min={}, max={}, avg={}", min_size, max_size, n / NUM_CLUSTERS);

    // Step 5: Reorder vectors by cluster
    eprintln!("\nStep 5: Building inverted lists...");
    let mut cluster_offsets = vec![0u32; NUM_CLUSTERS + 1];
    for c in 0..NUM_CLUSTERS {
        cluster_offsets[c + 1] = cluster_offsets[c] + cluster_sizes[c];
    }

    let mut ordered_vectors = vec![0.0f32; n * DIMS];
    let mut ordered_labels = vec![0u8; n];
    let mut write_pos: Vec<u32> = cluster_offsets[..NUM_CLUSTERS].to_vec();

    for i in 0..n {
        let c = assignments[i] as usize;
        let pos = write_pos[c] as usize;
        write_pos[c] += 1;
        let src = i * DIMS;
        let dst = pos * DIMS;
        ordered_vectors[dst..dst + DIMS].copy_from_slice(&vectors[src..src + DIMS]);
        ordered_labels[pos] = labels[i];
    }

    // Step 6: Quantize to int16 and compute bounding boxes
    eprintln!("\nStep 6: Quantizing to int16 (scale={}) + computing bounding boxes...", QUANT_SCALE as u32);

    let mut quantized = vec![0i16; n * DIMS];
    for i in 0..n {
        let base = i * DIMS;
        for d in 0..DIMS {
            let scaled = (ordered_vectors[base + d] * QUANT_SCALE).round() as i32;
            quantized[base + d] = scaled.clamp(-32768, 32767) as i16;
        }
    }

    let mut bbox_min = vec![i16::MAX; NUM_CLUSTERS * DIMS];
    let mut bbox_max = vec![i16::MIN; NUM_CLUSTERS * DIMS];

    for c in 0..NUM_CLUSTERS {
        let st = cluster_offsets[c] as usize;
        let en = cluster_offsets[c + 1] as usize;
        let cb = c * DIMS;
        if st == en {
            for d in 0..DIMS {
                bbox_min[cb + d] = 0;
                bbox_max[cb + d] = 0;
            }
            continue;
        }
        for i in st..en {
            let vb = i * DIMS;
            for d in 0..DIMS {
                let v = quantized[vb + d];
                if v < bbox_min[cb + d] { bbox_min[cb + d] = v; }
                if v > bbox_max[cb + d] { bbox_max[cb + d] = v; }
            }
        }
    }

    // Step 7: Serialize
    eprintln!("\nStep 7: Writing index.bin...");
    let header_size = 4 * 4;
    let centroids_size = NUM_CLUSTERS * DIMS * 4;
    let bbox_size = NUM_CLUSTERS * DIMS * 2;
    let offsets_size = (NUM_CLUSTERS + 1) * 4;
    let vectors_size = n * DIMS * 2;
    let labels_size = n;
    let total = header_size + centroids_size + bbox_size * 2 + offsets_size + vectors_size + labels_size;
    eprintln!("  Total file size: {:.1} MB", total as f64 / 1024.0 / 1024.0);

    let mut buf = Vec::with_capacity(total);

    // Header
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    buf.extend_from_slice(&(NUM_CLUSTERS as u32).to_le_bytes());
    buf.extend_from_slice(&(DIMS as u32).to_le_bytes());
    buf.extend_from_slice(&(QUANT_SCALE as u32).to_le_bytes());

    // Centroids (float32)
    for v in &centroids {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // Bbox min (int16)
    for v in &bbox_min {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // Bbox max (int16)
    for v in &bbox_max {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // Offsets (uint32)
    for v in &cluster_offsets {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // Quantized vectors (int16)
    for v in &quantized {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // Labels (uint8)
    buf.extend_from_slice(&ordered_labels);

    fs::write(&output_path, &buf).expect("Failed to write index.bin");
    eprintln!("  Written to {}", output_path);
    eprintln!("\n=== Done! ===");
}
