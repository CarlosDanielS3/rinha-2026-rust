use std::fs;

const DIMS: usize = 14;
const K: usize = 5;
const QUANT_SCALE: f32 = 10000.0;

pub struct IvfIndex {
    nc: usize,
    _nv: usize,
    centroids: Vec<f32>,     // nc × 16 (padded for SIMD alignment)
    bbox_min: Vec<i16>,      // nc × DIMS
    bbox_max: Vec<i16>,      // nc × DIMS
    offsets: Vec<u32>,       // nc + 1
    vectors: Vec<i16>,       // nv × DIMS
    labels: Vec<u8>,         // nv
}

impl IvfIndex {
    pub fn from_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let data = fs::read(path)?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let mut off = 0usize;

        let nv = read_u32(buf, &mut off) as usize;
        let nc = read_u32(buf, &mut off) as usize;
        let _dims = read_u32(buf, &mut off); // 14
        let _scale = read_u32(buf, &mut off); // 10000

        // Centroids: nc × DIMS × f32, pad to 16 per cluster for SIMD
        let mut centroids = vec![0.0f32; nc * 16];
        for c in 0..nc {
            for d in 0..DIMS {
                centroids[c * 16 + d] = read_f32(buf, &mut off);
            }
            centroids[c * 16 + 14] = 0.0;
            centroids[c * 16 + 15] = 0.0;
        }

        // Bbox min: nc × DIMS × i16
        let mut bbox_min = vec![0i16; nc * DIMS];
        for i in 0..(nc * DIMS) {
            bbox_min[i] = read_i16(buf, &mut off);
        }

        // Bbox max: nc × DIMS × i16
        let mut bbox_max = vec![0i16; nc * DIMS];
        for i in 0..(nc * DIMS) {
            bbox_max[i] = read_i16(buf, &mut off);
        }

        // Offsets: (nc + 1) × u32
        let mut offsets = vec![0u32; nc + 1];
        for i in 0..=nc {
            offsets[i] = read_u32(buf, &mut off);
        }

        // Vectors: nv × DIMS × i16
        let vec_count = nv * DIMS;
        let mut vectors = vec![0i16; vec_count];
        for i in 0..vec_count {
            vectors[i] = read_i16(buf, &mut off);
        }

        // Labels: nv × u8
        let labels = buf[off..off + nv].to_vec();

        eprintln!("  Native IVF: {} vectors, {} clusters (nprobe=1 + bbox_repair)", nv, nc);

        Ok(IvfIndex { nc, _nv: nv, centroids, bbox_min, bbox_max, offsets, vectors, labels })
    }

    #[inline]
    pub fn search(&self, query: &[f32; 14]) -> i32 {
        // Step 1: Find nearest centroid
        let mut best_dist = f32::MAX;
        let mut best_cluster = 0usize;

        for c in 0..self.nc {
            let base = c * 16;
            let mut dist = 0.0f32;
            // Unrolled 14-dim L2
            for d in 0..DIMS {
                let diff = query[d] - self.centroids[base + d];
                dist += diff * diff;
            }
            if dist < best_dist {
                best_dist = dist;
                best_cluster = c;
            }
        }

        // Step 2: Quantize query to int16
        let mut qi = [0i16; DIMS];
        for d in 0..DIMS {
            let r = (query[d] * QUANT_SCALE).round() as i32;
            qi[d] = r.clamp(-32768, 32767) as i16;
        }

        // Step 3: Scan nearest cluster
        let mut heap_dist = [u64::MAX; K];
        let mut heap_label = [0u8; K];
        let mut heap_size = 0usize;
        let mut tau = u64::MAX;

        self.scan_cluster(best_cluster, &qi, &mut heap_dist, &mut heap_label, &mut heap_size, &mut tau);

        // Step 4: Bbox repair
        for c in 0..self.nc {
            if c == best_cluster { continue; }
            if self.offsets[c] == self.offsets[c + 1] { continue; }
            if self.bbox_lower_bound(c, &qi, tau) <= tau {
                self.scan_cluster(c, &qi, &mut heap_dist, &mut heap_label, &mut heap_size, &mut tau);
            }
        }

        // Sum top-K labels
        let mut sum = 0i32;
        for i in 0..K {
            sum += heap_label[i] as i32;
        }
        sum
    }

    #[inline]
    fn bbox_lower_bound(&self, cluster: usize, qi: &[i16; DIMS], stop_after: u64) -> u64 {
        let base = cluster * DIMS;
        let mut sum = 0u64;
        for d in 0..DIMS {
            let target = qi[d] as i32;
            let bmin = self.bbox_min[base + d] as i32;
            let bmax = self.bbox_max[base + d] as i32;
            let delta = if target < bmin {
                target - bmin
            } else if target > bmax {
                target - bmax
            } else {
                0
            };
            sum += (delta * delta) as u64;
            if sum > stop_after {
                return sum;
            }
        }
        sum
    }

    #[inline]
    fn scan_cluster(
        &self,
        cid: usize,
        qi: &[i16; DIMS],
        hd: &mut [u64; K],
        hl: &mut [u8; K],
        hsz: &mut usize,
        tau: &mut u64,
    ) {
        let st = self.offsets[cid] as usize;
        let en = self.offsets[cid + 1] as usize;

        for i in st..en {
            let vbase = i * DIMS;

            // Early exit: compute first 8 dims
            let mut partial = 0u64;
            for d in 0..8 {
                let diff = qi[d] as i32 - self.vectors[vbase + d] as i32;
                partial += (diff * diff) as u64;
            }
            if *hsz == K && partial > *tau {
                continue;
            }

            // Remaining 6 dims
            let mut dist = partial;
            for d in 8..DIMS {
                let diff = qi[d] as i32 - self.vectors[vbase + d] as i32;
                dist += (diff * diff) as u64;
            }

            if *hsz < K {
                hd[*hsz] = dist;
                hl[*hsz] = self.labels[i];
                *hsz += 1;
                if *hsz == K {
                    Self::build_heap(hd, hl);
                    *tau = hd[0];
                }
            } else if dist < *tau {
                hd[0] = dist;
                hl[0] = self.labels[i];
                Self::sift_down(hd, hl);
                *tau = hd[0];
            }
        }
    }

    #[inline]
    fn sift_down(hd: &mut [u64; K], hl: &mut [u8; K]) {
        let mut i = 0;
        loop {
            let mut largest = i;
            let l = 2 * i + 1;
            let r = l + 1;
            if l < K && hd[l] > hd[largest] { largest = l; }
            if r < K && hd[r] > hd[largest] { largest = r; }
            if largest == i { return; }
            hd.swap(i, largest);
            hl.swap(i, largest);
            i = largest;
        }
    }

    #[inline]
    fn build_heap(hd: &mut [u64; K], hl: &mut [u8; K]) {
        // For K=5, parent nodes are at indices 1 and 0
        // Sift down from the last parent
        for i in (0..K / 2).rev() {
            let mut pos = i;
            loop {
                let mut largest = pos;
                let l = 2 * pos + 1;
                let r = l + 1;
                if l < K && hd[l] > hd[largest] { largest = l; }
                if r < K && hd[r] > hd[largest] { largest = r; }
                if largest == pos { break; }
                hd.swap(pos, largest);
                hl.swap(pos, largest);
                pos = largest;
            }
        }
    }
}

#[inline(always)]
fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    v
}

#[inline(always)]
fn read_f32(buf: &[u8], off: &mut usize) -> f32 {
    let v = f32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    v
}

#[inline(always)]
fn read_i16(buf: &[u8], off: &mut usize) -> i16 {
    let v = i16::from_le_bytes([buf[*off], buf[*off + 1]]);
    *off += 2;
    v
}
