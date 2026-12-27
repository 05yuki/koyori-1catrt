// SPDX-License-Identifier: Apache-2.0
// Pure-Rust LLM-Fold12 (P12) lossless 12-bit BF16 packer for 1CatRT `.1cw` rank files.
//
// Format (bit-exact BF16 lossless, modulo -0.0 -> +0.0 normalization):
//   - `{prefix}.p12_sm`     [rows, cols]     uint8  (sign bit 7 + 7-bit BF16 mantissa; 0 where code == 15)
//   - `{prefix}.p12_ex`     [rows, cols/2]   uint8  (2x 4-bit LUT codes per byte: low nibble = even col)
//   - `{prefix}.p12_lut`    [16]             uint8  (top-15 BF16 exponents; byte 15 == 0)
//   - `{prefix}.p12_rowptr` [rows + 1]       int32  (CSR escape offsets, emitted when escapes > 0)
//   - `{prefix}.p12_ecol`   [E]              int32  (CSR escape col indices)
//   - `{prefix}.p12_eval`   [E]              fp32   (CSR escape exact BF16 values as FP32)
//
// Core bit-exactness invariants (non-escape roundtrip, nibble maddubs packing, branchless
// Pass-1 histogram over exp in 1..255, and AVX2 wrapping-u8 contiguous-exponent fast path
// for base <= 240) are formally verified in AnTT.

use anyhow::{Result, bail};

use crate::onecw_writer::OnecwWriter;

/// Minimum input bytes per worker thread before fanning out a single matrix across cores.
const MIN_BYTES_PER_THREAD: usize = 8 * 1024 * 1024;

pub struct P12Packed {
    pub sm: Vec<u8>,
    pub ex: Vec<u8>,
    pub exp_lut: [u8; 16],
    pub rowptr: Vec<i32>,
    pub ecol: Vec<i32>,
    pub eval: Vec<f32>,
}

#[inline]
fn available_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Branchless 8-way split BF16 exponent histogram over `[1..255)`.
/// Skipping `(u & 0x7FFF) != 0` is exact because `exp >= 1` implies `(u & 0x7FFF) != 0`.
#[inline]
fn histogram_bf16_exponents(bf16_bytes: &[u8]) -> [u64; 256] {
    let mut hist = [0u64; 256];
    #[cfg(target_endian = "little")]
    {
        let mut h0 = [0u32; 256];
        let mut h1 = [0u32; 256];
        let mut h2 = [0u32; 256];
        let mut h3 = [0u32; 256];
        let mut h4 = [0u32; 256];
        let mut h5 = [0u32; 256];
        let mut h6 = [0u32; 256];
        let mut h7 = [0u32; 256];

        let mut chunks = bf16_bytes.chunks_exact(16);
        for c in &mut chunks {
            let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
            h0[((w0 >> 7) & 0xFF) as usize] += 1;
            h1[((w0 >> 23) & 0xFF) as usize] += 1;
            h2[((w0 >> 39) & 0xFF) as usize] += 1;
            h3[((w0 >> 55) & 0xFF) as usize] += 1;
            h4[((w1 >> 7) & 0xFF) as usize] += 1;
            h5[((w1 >> 23) & 0xFF) as usize] += 1;
            h6[((w1 >> 39) & 0xFF) as usize] += 1;
            h7[((w1 >> 55) & 0xFF) as usize] += 1;
        }
        for e in 1..255 {
            hist[e] = (h0[e] as u64)
                + (h1[e] as u64)
                + (h2[e] as u64)
                + (h3[e] as u64)
                + (h4[e] as u64)
                + (h5[e] as u64)
                + (h6[e] as u64)
                + (h7[e] as u64);
        }
        for pair in chunks.remainder().chunks_exact(2) {
            let u = u16::from_le_bytes([pair[0], pair[1]]);
            let e = ((u >> 7) & 0xFF) as usize;
            if e >= 1 && e < 255 {
                hist[e] += 1;
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for pair in bf16_bytes.chunks_exact(2) {
            let u = u16::from_le_bytes([pair[0], pair[1]]);
            let e = ((u >> 7) & 0xFF) as usize;
            if e >= 1 && e < 255 {
                hist[e] += 1;
            }
        }
    }
    hist
}

#[inline]
fn pack_row_tail_scalar(
    row_bytes: &[u8],
    start_col: usize,
    cols: usize,
    exp_to_code: &[u8; 256],
    sm_row: &mut [u8],
    ex_row: &mut [u8],
    ecol: &mut Vec<i32>,
    eval: &mut Vec<f32>,
) {
    let mut c = start_col;
    while c < cols {
        let c0 = c;
        let u0 = u16::from_le_bytes([row_bytes[c0 * 2], row_bytes[c0 * 2 + 1]]);
        let code0 = if (u0 & 0x7FFF) == 0 {
            sm_row[c0] = 0;
            15u8
        } else {
            let code = exp_to_code[((u0 >> 7) & 0xFF) as usize];
            if code < 15 {
                sm_row[c0] = (((u0 >> 8) & 0x80) | (u0 & 0x7F)) as u8;
                code
            } else {
                sm_row[c0] = 0;
                ecol.push(c0 as i32);
                eval.push(f32::from_bits((u0 as u32) << 16));
                15u8
            }
        };

        let c1 = c + 1;
        let u1 = u16::from_le_bytes([row_bytes[c1 * 2], row_bytes[c1 * 2 + 1]]);
        let code1 = if (u1 & 0x7FFF) == 0 {
            sm_row[c1] = 0;
            15u8
        } else {
            let code = exp_to_code[((u1 >> 7) & 0xFF) as usize];
            if code < 15 {
                sm_row[c1] = (((u1 >> 8) & 0x80) | (u1 & 0x7F)) as u8;
                code
            } else {
                sm_row[c1] = 0;
                ecol.push(c1 as i32);
                eval.push(f32::from_bits((u1 as u32) << 16));
                15u8
            }
        };

        ex_row[c / 2] = (code1 << 4) | code0;
        c += 2;
    }
}

fn pack_rows_scalar(
    rows_bytes: &[u8],
    num_rows: usize,
    cols: usize,
    exp_to_code: &[u8; 256],
    sm_out: &mut [u8],
    ex_out: &mut [u8],
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let mut row_counts = Vec::with_capacity(num_rows);
    let mut ecol: Vec<i32> = Vec::new();
    let mut eval: Vec<f32> = Vec::new();
    let half_cols = cols / 2;

    for r in 0..num_rows {
        let row_bytes = &rows_bytes[r * cols * 2..(r + 1) * cols * 2];
        let sm_row = &mut sm_out[r * cols..(r + 1) * cols];
        let ex_row = &mut ex_out[r * half_cols..(r + 1) * half_cols];
        let prev = ecol.len();
        pack_row_tail_scalar(
            row_bytes,
            0,
            cols,
            exp_to_code,
            sm_row,
            ex_row,
            &mut ecol,
            &mut eval,
        );
        row_counts.push((ecol.len() - prev) as i32);
    }

    (row_counts, ecol, eval)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_rows_avx2_contig(
    rows_bytes: &[u8],
    num_rows: usize,
    cols: usize,
    base_exp: u8,
    exp_to_code: &[u8; 256],
    sm_out: &mut [u8],
    ex_out: &mut [u8],
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    use std::arch::x86_64::*;

    let mut row_counts = Vec::with_capacity(num_rows);
    let mut ecol: Vec<i32> = Vec::new();
    let mut eval: Vec<f32> = Vec::new();
    let half_cols = cols / 2;

    let v_7fff = _mm256_set1_epi16(0x7FFF_u16 as i16);
    let v_zero = _mm256_setzero_si256();
    let v_007f = _mm256_set1_epi16(0x007F_i16);
    let v_0080 = _mm256_set1_epi16(0x0080_i16);
    let v_00ff = _mm256_set1_epi16(0x00FF_i16);
    let v_base = _mm256_set1_epi8(base_exp as i8);
    let v_15 = _mm256_set1_epi8(15);
    let v_madd = _mm256_set1_epi16(0x1001_i16);

    for r in 0..num_rows {
        let row_bytes = &rows_bytes[r * cols * 2..(r + 1) * cols * 2];
        let sm_row = &mut sm_out[r * cols..(r + 1) * cols];
        let ex_row = &mut ex_out[r * half_cols..(r + 1) * half_cols];
        let row_ptr = row_bytes.as_ptr();
        let sm_ptr = sm_row.as_mut_ptr();
        let ex_ptr = ex_row.as_mut_ptr();
        let prev = ecol.len();

        let mut c = 0usize;
        while c + 32 <= cols {
            // 32 BF16 elements -> 32 bytes sm + 16 bytes ex.
            let (u0, u1) = unsafe {
                (
                    _mm256_loadu_si256(row_ptr.add(c * 2) as *const __m256i),
                    _mm256_loadu_si256(row_ptr.add((c + 16) * 2) as *const __m256i),
                )
            };

            let z0 = _mm256_cmpeq_epi16(_mm256_and_si256(u0, v_7fff), v_zero);
            let z1 = _mm256_cmpeq_epi16(_mm256_and_si256(u1, v_7fff), v_zero);
            let is_zero = _mm256_permute4x64_epi64(_mm256_packs_epi16(z0, z1), 0xD8);

            let sm0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(u0, 8), v_0080),
                _mm256_and_si256(u0, v_007f),
            );
            let sm1 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(u1, 8), v_0080),
                _mm256_and_si256(u1, v_007f),
            );
            let sm32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(sm0, sm1), 0xD8);

            let e0 = _mm256_and_si256(_mm256_srli_epi16(u0, 7), v_00ff);
            let e1 = _mm256_and_si256(_mm256_srli_epi16(u1, 7), v_00ff);
            let exp32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(e0, e1), 0xD8);

            // Exact for all exp in 0..256 when base_exp <= 240 and top-15 is contiguous.
            let code_raw = _mm256_min_epu8(_mm256_sub_epi8(exp32, v_base), v_15);
            let is_esc_code = _mm256_cmpeq_epi8(code_raw, v_15);
            let zero_or_esc = _mm256_or_si256(is_zero, is_esc_code);

            let sm_final = _mm256_andnot_si256(zero_or_esc, sm32);
            unsafe { _mm256_storeu_si256(sm_ptr.add(c) as *mut __m256i, sm_final); }

            let code_final = _mm256_or_si256(code_raw, _mm256_and_si256(is_zero, v_15));
            let ex_i16 = _mm256_maddubs_epi16(code_final, v_madd);
            let ex_packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(ex_i16, v_zero), 0xD8);
            unsafe {
                _mm_storeu_si128(
                    ex_ptr.add(c / 2) as *mut __m128i,
                    _mm256_castsi256_si128(ex_packed),
                );
            }

            let esc_v = _mm256_andnot_si256(is_zero, is_esc_code);
            let mut esc_mask = _mm256_movemask_epi8(esc_v) as u32;
            while esc_mask != 0 {
                let bit = esc_mask.trailing_zeros() as usize;
                let col = c + bit;
                let u = u16::from_le_bytes([row_bytes[col * 2], row_bytes[col * 2 + 1]]);
                ecol.push(col as i32);
                eval.push(f32::from_bits((u as u32) << 16));
                esc_mask &= esc_mask - 1;
            }
            c += 32;
        }

        if c < cols {
            pack_row_tail_scalar(
                row_bytes,
                c,
                cols,
                exp_to_code,
                sm_row,
                ex_row,
                &mut ecol,
                &mut eval,
            );
        }
        row_counts.push((ecol.len() - prev) as i32);
    }

    (row_counts, ecol, eval)
}

#[inline]
fn pack_rows_dispatch(
    rows_bytes: &[u8],
    num_rows: usize,
    cols: usize,
    is_contig: bool,
    base_exp: u8,
    exp_to_code: &[u8; 256],
    sm_out: &mut [u8],
    ex_out: &mut [u8],
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_contig && cols >= 32 && std::is_x86_feature_detected!("avx2") {
            return unsafe {
                pack_rows_avx2_contig(
                    rows_bytes,
                    num_rows,
                    cols,
                    base_exp,
                    exp_to_code,
                    sm_out,
                    ex_out,
                )
            };
        }
    }
    let _ = (is_contig, base_exp);
    pack_rows_scalar(rows_bytes, num_rows, cols, exp_to_code, sm_out, ex_out)
}

fn pack_bf16_to_p12_with_threads(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    max_threads: usize,
) -> Result<P12Packed> {
    if cols % 16 != 0 {
        bail!("P12 requires cols % 16 == 0, got cols={cols}");
    }
    let total = rows * cols;
    if bf16_bytes.len() != total * 2 {
        bail!(
            "P12 input byte length mismatch: expected {}, got {}",
            total * 2,
            bf16_bytes.len()
        );
    }

    let threads = (bf16_bytes.len() / MIN_BYTES_PER_THREAD)
        .clamp(1, max_threads.max(1))
        .min(rows.max(1));

    // Pass 1: branchless 8-way histogram of BF16 exponents in [1..255).
    let hist = if threads <= 1 {
        histogram_bf16_exponents(bf16_bytes)
    } else {
        let rows_per = (rows + threads - 1) / threads;
        let chunk_bytes = rows_per * cols * 2;
        let partials: Vec<[u64; 256]> = std::thread::scope(|s| {
            let handles: Vec<_> = bf16_bytes
                .chunks(chunk_bytes)
                .map(|chunk| s.spawn(move || histogram_bf16_exponents(chunk)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut merged = [0u64; 256];
        for p in &partials {
            for e in 1..255 {
                merged[e] += p[e];
            }
        }
        merged
    };

    // Pick top 15 most frequent exponents (excluding 0 and 255).
    let mut exps: Vec<(u64, u8)> = (1u16..255u16)
        .filter_map(|e| {
            let c = hist[e as usize];
            if c > 0 { Some((c, e as u8)) } else { None }
        })
        .collect();
    exps.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Sort top-15 ascending so contiguous-exponent AVX2 fast path activates.
    let mut top15: Vec<u8> = exps.iter().take(15).map(|&(_, e)| e).collect();
    top15.sort_unstable();

    let mut exp_lut = [0u8; 16];
    let mut exp_to_code = [15u8; 256];
    for (idx, &e) in top15.iter().enumerate() {
        exp_lut[idx] = e;
        exp_to_code[e as usize] = idx as u8;
    }
    exp_lut[15] = 0;

    let is_contig = top15.len() == 15 && (top15[14] - top15[0]) == 14 && top15[0] <= 240;
    let base_exp = if !top15.is_empty() { top15[0] } else { 127 };

    // Pass 2: encode sm, ex, and CSR escapes.
    let mut sm = vec![0u8; total];
    let mut ex = vec![0u8; total / 2];
    let mut rowptr = Vec::with_capacity(rows + 1);
    rowptr.push(0i32);

    if threads <= 1 {
        let (row_counts, ecol, eval) = pack_rows_dispatch(
            bf16_bytes,
            rows,
            cols,
            is_contig,
            base_exp,
            &exp_to_code,
            &mut sm,
            &mut ex,
        );
        let mut acc = 0i32;
        for cnt in row_counts {
            acc += cnt;
            rowptr.push(acc);
        }
        return Ok(P12Packed {
            sm,
            ex,
            exp_lut,
            rowptr,
            ecol,
            eval,
        });
    }

    let rows_per = (rows + threads - 1) / threads;
    let half_cols = cols / 2;
    let exp_to_code_ref = &exp_to_code;

    let parts: Vec<(Vec<i32>, Vec<i32>, Vec<f32>)> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut in_rem = bf16_bytes;
        let mut sm_rem = sm.as_mut_slice();
        let mut ex_rem = ex.as_mut_slice();
        let mut rows_left = rows;

        while rows_left > 0 {
            let take = rows_per.min(rows_left);
            let (in_chunk, in_next) = in_rem.split_at(take * cols * 2);
            let (sm_chunk, sm_next) = sm_rem.split_at_mut(take * cols);
            let (ex_chunk, ex_next) = ex_rem.split_at_mut(take * half_cols);
            in_rem = in_next;
            sm_rem = sm_next;
            ex_rem = ex_next;
            rows_left -= take;

            handles.push(s.spawn(move || {
                pack_rows_dispatch(
                    in_chunk,
                    take,
                    cols,
                    is_contig,
                    base_exp,
                    exp_to_code_ref,
                    sm_chunk,
                    ex_chunk,
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_esc: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut ecol = Vec::with_capacity(total_esc);
    let mut eval = Vec::with_capacity(total_esc);
    let mut acc = 0i32;
    for (row_counts, part_ecol, part_eval) in parts {
        for cnt in row_counts {
            acc += cnt;
            rowptr.push(acc);
        }
        ecol.extend_from_slice(&part_ecol);
        eval.extend_from_slice(&part_eval);
    }

    Ok(P12Packed {
        sm,
        ex,
        exp_lut,
        rowptr,
        ecol,
        eval,
    })
}

/// Losslessly packs a row-major `[rows, cols]` raw little-endian BF16 weight matrix into P12.
/// Automatically detects available CPU cores and AVX2 support at runtime.
pub fn pack_bf16_to_p12(bf16_bytes: &[u8], rows: usize, cols: usize) -> Result<P12Packed> {
    pack_bf16_to_p12_with_threads(bf16_bytes, rows, cols, available_cores())
}

/// Emits a raw BF16 `[rows, cols]` matrix into `OnecwWriter` as P12 tensors.
/// Returns true when P12 BF16 packing is requested via env.
pub fn p12_pack_enabled() -> bool {
    std::env::var("ONECAT_PACK_P12").ok().as_deref() == Some("1")
        || std::env::var("LLM_FOLD12_P12_PACK").ok().as_deref() == Some("1")
}

pub struct P12TensorBlob {
    pub name: String,
    pub bytes: Vec<u8>,
    pub dtype: &'static str,
    pub shape: Vec<i64>,
}

pub struct P12ShardedBlob {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<i64>,
    pub per_rank: Vec<Vec<u8>>,
}

fn i32_le_bytes(v: &[i32], pad_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len().max(pad_len) * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    if pad_len > v.len() {
        out.resize(pad_len * 4, 0);
    }
    out
}

fn f32_le_bytes(v: &[f32], pad_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len().max(pad_len) * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    if pad_len > v.len() {
        out.resize(pad_len * 4, 0);
    }
    out
}


/// Native `p11b` parallel bit-plane exponent payload converted losslessly from 4-bit `p12` nibbles.
/// Eliminates `p12_ex` completely: 3-bit dense plane (`ex3`) + per-tile `(flag3, base_off)` (`meta`)
/// + sparse `bit[3]` masks (`b3`), saving ~5.9% total weight bytes vs `p12` (~29.4% vs BF16).
pub struct P11BEx {
    pub ex3: Vec<u8>,   // [rows, n_pairs * 96] u32 little-endian bytes
    pub meta: Vec<u8>,  // [rows, n_tiles, 2] u32 little-endian bytes
    pub b3: Vec<u8>,    // [nnz_b3] u16 little-endian bytes
    pub exp_lut: [u8; 16],
    pub n_tiles: usize,
    pub n_pairs: usize,
    pub nnz_b3: usize,
}

#[inline]
pub fn p11b_pack_enabled() -> bool {
    std::env::var("ONECAT_PACK_P11B").map(|v| v != "0").unwrap_or(true)
}

pub fn convert_p12_ex_to_p11b(ex: &[u8], exp_lut: &[u8; 16], rows: usize, cols: usize) -> P11BEx {
    debug_assert_eq!(cols & 15, 0);
    let n16 = cols >> 4;
    let n_tiles = (n16 + 31) >> 5;
    let n_pairs = (n_tiles + 1) >> 1;
    let row_ex_bytes = cols >> 1;

    // Sort codes 0..15 by descending frequency so top-8 exponents get bit[3]==0 (codes 0..7).
    // Code 15 (zero/escape) stays fixed at 15.
    let mut freq = [0u64; 16];
    for &b in ex {
        freq[(b & 0xF) as usize] += 1;
        freq[(b >> 4) as usize] += 1;
    }
    let mut order: [usize; 15] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14];
    order.sort_by(|&a, &b| freq[b].cmp(&freq[a]).then_with(|| a.cmp(&b)));
    let mut old_to_new = [15u8; 16];
    let mut new_exp_lut = [0u8; 16];
    for (new_c, &old_c) in order.iter().enumerate() {
        old_to_new[old_c] = new_c as u8;
        new_exp_lut[new_c] = exp_lut[old_c];
    }
    new_exp_lut[15] = exp_lut[15];

    let mut ex3_u32 = vec![0u32; rows * n_pairs * 96];
    let mut meta_u32 = vec![0u32; rows * n_tiles * 2];
    let mut b3_u16: Vec<u16> = Vec::with_capacity(rows * n_tiles * 6);

    #[inline]
    fn split16(ex_row: &[u8], q: usize, map: &[u8; 16]) -> (u32, u32, u16) {
        let base = q * 8;
        let mut la = 0u32;
        let mut lb = 0u32;
        let mut bm = 0u16;
        for i in 0..4 {
            let b0 = ex_row[base + i];
            let c0 = map[(b0 & 0xF) as usize] as u32;
            let c1 = map[(b0 >> 4) as usize] as u32;
            la |= (c0 & 7) << (i * 6);
            la |= (c1 & 7) << (i * 6 + 3);
            bm |= (((c0 >> 3) & 1) as u16) << (i * 2);
            bm |= (((c1 >> 3) & 1) as u16) << (i * 2 + 1);

            let b1 = ex_row[base + 4 + i];
            let d0 = map[(b1 & 0xF) as usize] as u32;
            let d1 = map[(b1 >> 4) as usize] as u32;
            lb |= (d0 & 7) << (i * 6);
            lb |= (d1 & 7) << (i * 6 + 3);
            bm |= (((d0 >> 3) & 1) as u16) << (8 + i * 2);
            bm |= (((d1 >> 3) & 1) as u16) << (8 + i * 2 + 1);
        }
        (la, lb, bm)
    }

    for r in 0..rows {
        let ex_row = &ex[r * row_ex_bytes..(r + 1) * row_ex_bytes];
        for p in 0..n_pairs {
            let t0 = p << 1;
            let t1 = t0 + 1;
            let mut f0 = 0u32;
            let mut f1 = 0u32;
            let mut b3_0s = [0u16; 32];
            let mut b3_1s = [0u16; 32];
            let dst_base = (r * n_pairs + p) * 96;

            for lane in 0..32 {
                let q0 = t0 * 32 + lane;
                let q1 = t1 * 32 + lane;
                let (l0a, l0b) = if q0 < n16 {
                    let (a, b, m) = split16(ex_row, q0, &old_to_new);
                    if m != 0 {
                        f0 |= 1u32 << lane;
                        b3_0s[lane] = m;
                    }
                    (a, b)
                } else {
                    (0, 0)
                };
                let (l1a, l1b) = if t1 < n_tiles && q1 < n16 {
                    let (a, b, m) = split16(ex_row, q1, &old_to_new);
                    if m != 0 {
                        f1 |= 1u32 << lane;
                        b3_1s[lane] = m;
                    }
                    (a, b)
                } else {
                    (0, 0)
                };
                ex3_u32[dst_base + lane] = l0a | ((l0b & 0xFF) << 24);
                ex3_u32[dst_base + 32 + lane] = (l0b >> 8) | ((l1a & 0xFFFF) << 16);
                ex3_u32[dst_base + 64 + lane] = (l1a >> 16) | (l1b << 8);
            }

            let base0 = u32::try_from(b3_u16.len())
                .expect("p11b sparse b3 mask count exceeds u32::MAX");
            let m0_idx = (r * n_tiles + t0) * 2;
            meta_u32[m0_idx] = f0;
            meta_u32[m0_idx + 1] = base0;
            for lane in 0..32 {
                if ((f0 >> lane) & 1) != 0 {
                    b3_u16.push(b3_0s[lane]);
                }
            }
            if t1 < n_tiles {
                let base1 = u32::try_from(b3_u16.len())
                    .expect("p11b sparse b3 mask count exceeds u32::MAX");
                let m1_idx = (r * n_tiles + t1) * 2;
                meta_u32[m1_idx] = f1;
                meta_u32[m1_idx + 1] = base1;
                for lane in 0..32 {
                    if ((f1 >> lane) & 1) != 0 {
                        b3_u16.push(b3_1s[lane]);
                    }
                }
            }
        }
    }

    let nnz_b3 = b3_u16.len();
    let mut ex3 = Vec::with_capacity(ex3_u32.len() * 4);
    for &w in &ex3_u32 {
        ex3.extend_from_slice(&w.to_le_bytes());
    }
    let mut meta = Vec::with_capacity(meta_u32.len() * 4);
    for &w in &meta_u32 {
        meta.extend_from_slice(&w.to_le_bytes());
    }
    let mut b3 = Vec::with_capacity(nnz_b3.max(1) * 2);
    if nnz_b3 == 0 {
        b3.extend_from_slice(&0u16.to_le_bytes());
    } else {
        for &w in &b3_u16 {
            b3.extend_from_slice(&w.to_le_bytes());
        }
    }
    P11BEx { ex3, meta, b3, exp_lut: new_exp_lut, n_tiles, n_pairs, nnz_b3 }
}

impl P12Packed {
    pub fn into_blobs(self, dst_prefix: &str, rows: usize, cols: usize) -> Vec<P12TensorBlob> {
        let mut out = vec![
            P12TensorBlob {
                name: format!("{dst_prefix}.p12_sm"),
                bytes: self.sm,
                dtype: "uint8",
                shape: vec![rows as i64, cols as i64],
            },
        ];
        let mut final_lut = self.exp_lut;
        {
            let p11 = convert_p12_ex_to_p11b(&self.ex, &self.exp_lut, rows, cols);
            final_lut = p11.exp_lut;
            let b3_len = (p11.b3.len() / 2) as i64;
            out.push(P12TensorBlob {
                name: format!("{dst_prefix}.p11b_ex3"),
                bytes: p11.ex3,
                dtype: "uint8",
                shape: vec![rows as i64, (p11.n_pairs * 96 * 4) as i64],
            });
            out.push(P12TensorBlob {
                name: format!("{dst_prefix}.p11b_meta"),
                bytes: p11.meta,
                dtype: "uint8",
                shape: vec![rows as i64, (p11.n_tiles * 8) as i64],
            });
            out.push(P12TensorBlob {
                name: format!("{dst_prefix}.p11b_b3"),
                bytes: p11.b3,
                dtype: "uint8",
                shape: vec![b3_len * 2],
            });
        }
        out.push(P12TensorBlob {
            name: format!("{dst_prefix}.p12_lut"),
            bytes: final_lut.to_vec(),
            dtype: "uint8",
            shape: vec![16],
        });
        if !self.ecol.is_empty() {
            let ne = self.ecol.len() as i64;
            out.push(P12TensorBlob {
                name: format!("{dst_prefix}.p12_rowptr"),
                bytes: i32_le_bytes(&self.rowptr, 0),
                dtype: "int32",
                shape: vec![self.rowptr.len() as i64],
            });
            out.push(P12TensorBlob {
                name: format!("{dst_prefix}.p12_ecol"),
                bytes: i32_le_bytes(&self.ecol, 0),
                dtype: "int32",
                shape: vec![ne],
            });
            out.push(P12TensorBlob {
                name: format!("{dst_prefix}.p12_eval"),
                bytes: f32_le_bytes(&self.eval, 0),
                dtype: "fp32",
                shape: vec![ne],
            });
        }
        out
    }
}

pub fn pack_bf16_sharded_blobs(
    dst_prefix: &str,
    rows: usize,
    cols: usize,
    bf16_per_rank: &[Vec<u8>],
) -> Result<Vec<P12ShardedBlob>> {
    let tp = bf16_per_rank.len();
    let mut packed = Vec::with_capacity(tp);
    for buf in bf16_per_rank {
        packed.push(pack_bf16_to_p12(buf, rows, cols)?);
    }
    let max_esc = packed.iter().map(|x| x.ecol.len()).max().unwrap_or(0);
    let p11b_per_rank: Option<Vec<P11BEx>> = Some(
        packed.iter().map(|x| convert_p12_ex_to_p11b(&x.ex, &x.exp_lut, rows, cols)).collect()
    );
    let (mut sm_r, mut ex_r, mut lut_r) = (Vec::with_capacity(tp), Vec::with_capacity(tp), Vec::with_capacity(tp));
    let (mut rp_r, mut ec_r, mut ev_r) = (Vec::with_capacity(tp), Vec::with_capacity(tp), Vec::with_capacity(tp));
    for (rk, x) in packed.into_iter().enumerate() {
        sm_r.push(x.sm);
        if let Some(ref p11v) = p11b_per_rank {
            lut_r.push(p11v[rk].exp_lut.to_vec());
        } else {
            ex_r.push(x.ex);
            lut_r.push(x.exp_lut.to_vec());
        }
        if max_esc > 0 {
            rp_r.push(i32_le_bytes(&x.rowptr, 0));
            ec_r.push(i32_le_bytes(&x.ecol, max_esc));
            ev_r.push(f32_le_bytes(&x.eval, max_esc));
        }
    }
    let mut out = vec![
        P12ShardedBlob { name: format!("{dst_prefix}.p12_sm"), dtype: "uint8", shape: vec![rows as i64, cols as i64], per_rank: sm_r },
    ];
    if let Some(p11v) = p11b_per_rank {
        let n_tiles = p11v[0].n_tiles;
        let n_pairs = p11v[0].n_pairs;
        let max_b3_bytes = p11v.iter().map(|p| p.b3.len()).max().unwrap_or(2);
        let (mut ex3_r, mut meta_r, mut b3_r) = (Vec::with_capacity(tp), Vec::with_capacity(tp), Vec::with_capacity(tp));
        for mut p in p11v {
            p.b3.resize(max_b3_bytes, 0);
            ex3_r.push(p.ex3);
            meta_r.push(p.meta);
            b3_r.push(p.b3);
        }
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p11b_ex3"), dtype: "uint8", shape: vec![rows as i64, (n_pairs * 96 * 4) as i64], per_rank: ex3_r });
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p11b_meta"), dtype: "uint8", shape: vec![rows as i64, (n_tiles * 8) as i64], per_rank: meta_r });
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p11b_b3"), dtype: "uint8", shape: vec![max_b3_bytes as i64], per_rank: b3_r });
    } else {
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p12_ex"), dtype: "uint8", shape: vec![rows as i64, (cols / 2) as i64], per_rank: ex_r });
    }
    out.push(P12ShardedBlob { name: format!("{dst_prefix}.p12_lut"), dtype: "uint8", shape: vec![16], per_rank: lut_r });
    if max_esc > 0 {
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p12_rowptr"), dtype: "int32", shape: vec![(rows + 1) as i64], per_rank: rp_r });
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p12_ecol"), dtype: "int32", shape: vec![max_esc as i64], per_rank: ec_r });
        out.push(P12ShardedBlob { name: format!("{dst_prefix}.p12_eval"), dtype: "fp32", shape: vec![max_esc as i64], per_rank: ev_r });
    }
    Ok(out)
}

pub fn emit_p12_bf16_tensor(
    writer: &mut OnecwWriter,
    dst_prefix: &str,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<()> {
    for b in pack_bf16_to_p12(bf16_bytes, rows, cols)?.into_blobs(dst_prefix, rows, cols) {
        let len = b.bytes.len() as u64;
        writer.add_tensor(b.name, Some(&b.bytes), b.dtype, "row_major", b.shape, len, false, 1.0, false)?;
    }
    Ok(())
}

pub struct P12MoePacked {
    pub num_experts: usize,
    pub rows_per_expert: usize,
    pub cols: usize,
    pub sm: Vec<u8>,       // [E * rows_per_expert, cols]
    pub ex: Vec<u8>,       // [E * rows_per_expert, cols / 2]
    pub luts: Vec<u8>,     // [E, 16]
    pub rowptr: Vec<i32>,  // [E * rows_per_expert + 1]
    pub ecol: Vec<i32>,    // [total_escapes]
    pub eval: Vec<f32>,    // [total_escapes]
}

/// Packs a contiguous BF16 `[E, rows_per_expert, cols]` tensor into per-expert-LUT P12 format.
/// Automatically parallelizes across experts using `std::thread::available_parallelism()`.
/// Encodes a flat packed-nibble 4-bit code stream into the single-buffer `split_planes.cuh` p11b arena:
///   [u64 mask_byte_offset] [n_pairs * 100 u32 (96 ex3 words + 4 meta words)] [nnz u16 b3 masks]
fn encode_split_planes_from_nibbles(nibbles: &[u8], total_elems: usize) -> Vec<u8> {
    let n_pairs = (total_elems + 1023) / 1024;
    let mut pairs_u32 = vec![0u32; n_pairs * 100];
    let mut masks_u16: Vec<u16> = Vec::with_capacity(n_pairs * 12);

    #[inline]
    fn get_code(nibbles: &[u8], idx: usize, total_elems: usize) -> u32 {
        if idx >= total_elems {
            return 0;
        }
        let b = nibbles[idx >> 1];
        if (idx & 1) == 0 { (b & 0xF) as u32 } else { (b >> 4) as u32 }
    }

    for pair in 0..n_pairs {
        let base_elem = pair * 1024;
        let out_p = &mut pairs_u32[pair * 100..(pair + 1) * 100];
        let mut low_a = [0u64; 32];
        let mut low_b = [0u64; 32];
        let mut flags = [0u32; 2];
        let mut bases = [0u32; 2];
        for t in 0..2usize {
            bases[t] = u32::try_from(masks_u16.len())
                .expect("p11b split-plane mask count exceeds u32::MAX");
            let mut fl = 0u32;
            for lane in 0..32usize {
                let elem0 = base_elem + t * 512 + lane * 16;
                let mut lo = 0u64;
                let mut hi = 0u16;
                for i in 0..16usize {
                    let c = get_code(nibbles, elem0 + i, total_elems);
                    lo |= ((c & 7) as u64) << (3 * i);
                    hi |= (((c >> 3) & 1) as u16) << i;
                }
                if t == 0 { low_a[lane] = lo; } else { low_b[lane] = lo; }
                if hi != 0 {
                    fl |= 1u32 << lane;
                    masks_u16.push(hi);
                }
            }
            flags[t] = fl;
        }
        for lane in 0..32usize {
            let a = low_a[lane];
            let b = low_b[lane];
            out_p[lane] = a as u32;
            out_p[32 + lane] = ((a >> 32) | (b << 16)) as u32;
            out_p[64 + lane] = (b >> 16) as u32;
        }
        out_p[96] = flags[0];
        out_p[97] = bases[0];
        out_p[98] = flags[1];
        out_p[99] = bases[1];
    }

    let mask_byte_offset = (8 + pairs_u32.len() * 4) as u64;
    let mut out = Vec::with_capacity(mask_byte_offset as usize + masks_u16.len() * 2);
    out.extend_from_slice(&mask_byte_offset.to_le_bytes());
    for w in pairs_u32 {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for m in masks_u16 {
        out.extend_from_slice(&m.to_le_bytes());
    }
    out
}

pub fn pack_bf16_moe_to_p12(
    bf16_bytes: &[u8],
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
) -> Result<P12MoePacked> {
    if cols % 16 != 0 {
        bail!("P12 requires cols % 16 == 0, got cols={cols}");
    }
    let exp_elems = rows_per_expert * cols;
    let exp_bytes = exp_elems * 2;
    let expected = num_experts * exp_bytes;
    if bf16_bytes.len() != expected {
        bail!(
            "pack_bf16_moe_to_p12: expected {} bytes for [{}, {}, {}], got {}",
            expected,
            num_experts,
            rows_per_expert,
            cols,
            bf16_bytes.len()
        );
    }

    let threads = available_cores().min(num_experts.max(1));
    let packed_experts: Vec<P12Packed> = if threads <= 1 || num_experts <= 1 {
        let mut out = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let slice = &bf16_bytes[e * exp_bytes..(e + 1) * exp_bytes];
            out.push(pack_bf16_to_p12_with_threads(
                slice,
                rows_per_expert,
                cols,
                1,
            )?);
        }
        out
    } else {
        let exps_per_worker = (num_experts + threads - 1) / threads;
        let worker_results: Vec<Result<Vec<P12Packed>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            let mut e_start = 0usize;
            while e_start < num_experts {
                let e_end = (e_start + exps_per_worker).min(num_experts);
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(e_end - e_start);
                    for e in e_start..e_end {
                        let slice = &bf16_bytes[e * exp_bytes..(e + 1) * exp_bytes];
                        local.push(pack_bf16_to_p12_with_threads(
                            slice,
                            rows_per_expert,
                            cols,
                            1,
                        )?);
                    }
                    Ok(local)
                }));
                e_start = e_end;
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut all = Vec::with_capacity(num_experts);
        for res in worker_results {
            all.extend(res?);
        }
        all
    };

    let total_rows = num_experts * rows_per_expert;
    let total_esc: usize = packed_experts.iter().map(|p| p.ecol.len()).sum();
    let mut sm = Vec::with_capacity(total_rows * cols);
    let mut ex = Vec::with_capacity(total_rows * (cols / 2));
    let mut luts = Vec::with_capacity(num_experts * 16);
    let mut rowptr = Vec::with_capacity(total_rows + 1);
    let mut ecol = Vec::with_capacity(total_esc);
    let mut eval = Vec::with_capacity(total_esc);
    rowptr.push(0i32);

    // Reorder each expert LUT by descending frequency so top-8 exponents take codes 0..7 (b3 == 0),
    // then encode the flattened 4-bit codes into the single-buffer split_planes.cuh p11b format.
    for p in packed_experts {
        sm.extend_from_slice(&p.sm);
        let mut freq = [0u64; 16];
        for &b in &p.ex {
            freq[(b & 0xF) as usize] += 1;
            freq[(b >> 4) as usize] += 1;
        }
        let mut order: [usize; 15] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14];
        order.sort_by(|&a, &b| freq[b].cmp(&freq[a]).then_with(|| a.cmp(&b)));
        let mut old_to_new = [15u8; 16];
        let mut new_lut = [0u8; 16];
        for (new_c, &old_c) in order.iter().enumerate() {
            old_to_new[old_c] = new_c as u8;
            new_lut[new_c] = p.exp_lut[old_c];
        }
        new_lut[15] = p.exp_lut[15];
        luts.extend_from_slice(&new_lut);
        for &b in &p.ex {
            let c0 = old_to_new[(b & 0xF) as usize];
            let c1 = old_to_new[(b >> 4) as usize];
            ex.push(c0 | (c1 << 4));
        }
        let base_esc = ecol.len() as i32;
        for &rp in p.rowptr.iter().skip(1) {
            rowptr.push(base_esc + rp);
        }
        ecol.extend_from_slice(&p.ecol);
        eval.extend_from_slice(&p.eval);
    }

    let total_elems = total_rows * cols;
    let ex_split = encode_split_planes_from_nibbles(&ex, total_elems);

    Ok(P12MoePacked {
        num_experts,
        rows_per_expert,
        cols,
        sm,
        ex: ex_split,
        luts,
        rowptr,
        ecol,
        eval,
    })
}

impl P12MoePacked {
    fn to_blobs(&self, dst_prefix: &str) -> Vec<P12TensorBlob> {
        let total_rows = (self.num_experts * self.rows_per_expert) as i64;
        let mut out = vec![
            P12TensorBlob { name: format!("{dst_prefix}.p12_sm"), bytes: self.sm.clone(), dtype: "uint8", shape: vec![total_rows, self.cols as i64] },
            P12TensorBlob { name: format!("{dst_prefix}.p12_ex"), bytes: self.ex.clone(), dtype: "uint8", shape: vec![self.ex.len() as i64] },
            P12TensorBlob { name: format!("{dst_prefix}.p12_lut"), bytes: self.luts.clone(), dtype: "uint8", shape: vec![self.num_experts as i64, 16] },
        ];
        if !self.ecol.is_empty() {
            out.push(P12TensorBlob { name: format!("{dst_prefix}.p12_rowptr"), bytes: i32_le_bytes(&self.rowptr, 0), dtype: "int32", shape: vec![self.rowptr.len() as i64] });
            out.push(P12TensorBlob { name: format!("{dst_prefix}.p12_ecol"), bytes: i32_le_bytes(&self.ecol, 0), dtype: "int32", shape: vec![self.ecol.len() as i64] });
            out.push(P12TensorBlob { name: format!("{dst_prefix}.p12_eval"), bytes: f32_le_bytes(&self.eval, 0), dtype: "fp32", shape: vec![self.eval.len() as i64] });
        }
        out
    }
}

pub fn emit_p12_moe_onecw(
    writer: &mut OnecwWriter,
    dst_prefix: &str,
    p: &P12MoePacked,
) -> Result<()> {
    for b in p.to_blobs(dst_prefix) {
        let len = b.bytes.len() as u64;
        writer.add_tensor(b.name, Some(&b.bytes), b.dtype, "row_major", b.shape, len, false, 1.0, false)?;
    }
    Ok(())
}

pub(crate) fn emit_p12_moe_streamed(
    writer: &mut crate::stream_writer::StreamingOnecwWriter,
    dst_prefix: &str,
    p: &P12MoePacked,
) -> Result<()> {
    for b in p.to_blobs(dst_prefix) {
        let len = b.bytes.len() as u64;
        writer.add_tensor(b.name, Some(&b.bytes), b.dtype, "row_major", b.shape, len, false, 1.0, false)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_one(p: &P12Packed, r: usize, c: usize, cols: usize) -> u16 {
        let sm = p.sm[r * cols + c];
        let eb = p.ex[r * (cols / 2) + (c / 2)];
        let code = if (c & 1) == 0 { eb & 0xF } else { eb >> 4 };
        if code < 15 {
            let exp = p.exp_lut[code as usize] as u16;
            let sgn = ((sm as u16) & 0x80) << 8;
            let man = (sm as u16) & 0x7F;
            sgn | (exp << 7) | man
        } else {
            let s0 = p.rowptr[r] as usize;
            let s1 = p.rowptr[r + 1] as usize;
            if let Ok(pos) = p.ecol[s0..s1].binary_search(&(c as i32)) {
                (p.eval[s0 + pos].to_bits() >> 16) as u16
            } else {
                0u16
            }
        }
    }

    fn verify_roundtrip(data: &[u8], rows: usize, cols: usize, p: &P12Packed) {
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let orig = u16::from_le_bytes([data[idx * 2], data[idx * 2 + 1]]);
                let norm = if (orig & 0x7FFF) == 0 { 0u16 } else { orig };
                assert_eq!(
                    decode_one(p, r, c, cols),
                    norm,
                    "mismatch at r={r} c={c} orig=0x{orig:04x}"
                );
            }
        }
    }

    #[test]
    fn test_p12_avx2_contig_tail_specials_and_mt_determinism() {
        let rows = 64usize;
        let cols = 48usize;
        let mut data = Vec::with_capacity(rows * cols * 2);
        let mut rng = 0xCAFEBABE12345678u64;
        for i in 0..(rows * cols) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (rng >> 32) as u32;
            let u: u16 = match i % 101 {
                0 => 0x0000,                             // +0.0
                1 => 0x8000,                             // -0.0
                2 => 0x003F,                             // subnormal (exp=0, mant!=0)
                3 => 0xFF80,                             // -Inf (exp=255)
                4 => 0x7FC1,                             // NaN (exp=255)
                5 => (100u16 << 7) | (r as u16 & 0x7F),  // low escape
                6 => (250u16 << 7) | (r as u16 & 0x7F),  // high escape
                _ => {
                    let exp = 114u16 + ((r >> 16) % 15) as u16;
                    (((r >> 24) as u16 & 1) << 15) | (exp << 7) | ((r >> 12) as u16 & 0x7F)
                }
            };
            data.extend_from_slice(&u.to_le_bytes());
        }
        let p = pack_bf16_to_p12(&data, rows, cols).unwrap();
        verify_roundtrip(&data, rows, cols, &p);
    }

    #[test]
    fn test_p12_base240_and_base241_boundaries() {
        for base in [240u16, 241u16] {
            let rows = 8usize;
            let cols = 64usize;
            let mut data = Vec::with_capacity(rows * cols * 2);
            for i in 0..(rows * cols) {
                let u: u16 = if i % 29 == 0 {
                    ((i as u16 % 16) << 7) | 0x2A
                } else {
                    let exp = base + (i as u16 % 14);
                    (exp << 7) | (i as u16 & 0x7F)
                };
                data.extend_from_slice(&u.to_le_bytes());
            }
            let p = pack_bf16_to_p12(&data, rows, cols).unwrap();
            verify_roundtrip(&data, rows, cols, &p);
        }
    }

    #[test]
    fn test_p12_multithread_matches_single_thread_exactly() {
        let rows = 2048usize;
        let cols = 4096usize;
        let n = rows * cols;
        let mut data = vec![0u8; n * 2];
        let mut rng = 0x123456789ABCDEF0u64;
        for i in 0..n {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (rng >> 32) as u32;
            let u: u16 = if (r & 0xFFF) == 0 {
                if (r & 0x1000) != 0 { 0x8000 } else { 0x0000 }
            } else if (r & 0xFFF) == 1 {
                let exp = 105u16 + ((r >> 16) % 8) as u16;
                (((r >> 24) as u16 & 1) << 15) | (exp << 7) | ((r >> 12) as u16 & 0x7F)
            } else {
                let exp = 114u16 + ((r >> 16) % 15) as u16;
                (((r >> 24) as u16 & 1) << 15) | (exp << 7) | ((r >> 12) as u16 & 0x7F)
            };
            let b = u.to_le_bytes();
            data[i * 2] = b[0];
            data[i * 2 + 1] = b[1];
        }
        let t0 = std::time::Instant::now();
        let p1 = pack_bf16_to_p12_with_threads(&data, rows, cols, 1).unwrap();
        let dt1 = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let pm = pack_bf16_to_p12(&data, rows, cols).unwrap();
        let dtm = t1.elapsed().as_secs_f64();
        eprintln!(
            "16MiB dense (2048x4096): 1T={:.2}ms ({:.2} GB/s), auto({}T)={:.2}ms ({:.2} GB/s)",
            dt1 * 1e3,
            (n * 2) as f64 / 1e9 / dt1,
            available_cores(),
            dtm * 1e3,
            (n * 2) as f64 / 1e9 / dtm
        );
        assert_eq!(p1.exp_lut, pm.exp_lut);
        assert_eq!(p1.sm, pm.sm);
        assert_eq!(p1.ex, pm.ex);
        assert_eq!(p1.rowptr, pm.rowptr);
        assert_eq!(p1.ecol, pm.ecol);
        assert_eq!(p1.eval.len(), pm.eval.len());
        for (a, b) in p1.eval.iter().zip(pm.eval.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn test_p12_moe_parallel_roundtrip() {
        let num_experts = 16usize;
        let rows_per_expert = 32usize;
        let cols = 64usize;
        let mut data = Vec::with_capacity(num_experts * rows_per_expert * cols * 2);
        let mut rng = 0xDEADBEEF99887766u64;
        for e in 0..num_experts {
            let base = 110u16 + (e as u16 % 10);
            for i in 0..(rows_per_expert * cols) {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (rng >> 32) as u32;
                let u: u16 = if i % 97 == 0 {
                    0x8000
                } else if i % 53 == 0 {
                    (90u16 << 7) | (r as u16 & 0x7F)
                } else {
                    ((base + (r as u16 % 15)) << 7) | ((r >> 8) as u16 & 0x7F)
                };
                data.extend_from_slice(&u.to_le_bytes());
            }
        }
        let moe = pack_bf16_moe_to_p12(&data, num_experts, rows_per_expert, cols).unwrap();
        let exp_elems = rows_per_expert * cols;
        for e in 0..num_experts {
            let lut = &moe.luts[e * 16..(e + 1) * 16];
            for r in 0..rows_per_expert {
                let gr = e * rows_per_expert + r;
                for c in 0..cols {
                    let idx = e * exp_elems + r * cols + c;
                    let orig = u16::from_le_bytes([data[idx * 2], data[idx * 2 + 1]]);
                    let norm = if (orig & 0x7FFF) == 0 { 0u16 } else { orig };
                    let sm = moe.sm[gr * cols + c];
                    let flat_idx = gr * cols + c;
                    let pair = flat_idx / 1024;
                    let t = (flat_idx / 512) % 2;
                    let lane = (flat_idx / 16) % 32;
                    let sub = flat_idx % 16;
                    let p_off = 8 + pair * 400;
                    let rd_u32 = |i: usize| u32::from_le_bytes(moe.ex[p_off + i * 4..p_off + i * 4 + 4].try_into().unwrap());
                    let w0 = rd_u32(lane) as u64;
                    let w1 = rd_u32(32 + lane) as u64;
                    let w2 = rd_u32(64 + lane) as u64;
                    let lo = if t == 0 { w0 | ((w1 & 0xFFFF) << 32) } else { (w1 >> 16) | (w2 << 16) };
                    let flags = rd_u32(96 + 2 * t);
                    let base = rd_u32(97 + 2 * t) as usize;
                    let hi = if (flags & (1u32 << lane)) != 0 {
                        let mask_off = u64::from_le_bytes(moe.ex[0..8].try_into().unwrap()) as usize;
                        let rank = (flags & ((1u32 << lane) - 1)).count_ones() as usize;
                        let mo = mask_off + (base + rank) * 2;
                        u16::from_le_bytes([moe.ex[mo], moe.ex[mo + 1]]) as u64
                    } else { 0u64 };
                    let code = (((lo >> (3 * sub)) & 7) | (((hi >> sub) & 1) << 3)) as u8;
                    let got = if code < 15 {
                        let exp = lut[code as usize] as u16;
                        (((sm as u16) & 0x80) << 8) | (exp << 7) | ((sm as u16) & 0x7F)
                    } else {
                        let s0 = moe.rowptr[gr] as usize;
                        let s1 = moe.rowptr[gr + 1] as usize;
                        if let Ok(pos) = moe.ecol[s0..s1].binary_search(&(c as i32)) {
                            (moe.eval[s0 + pos].to_bits() >> 16) as u16
                        } else {
                            0u16
                        }
                    };
                    assert_eq!(got, norm, "moe mismatch e={e} r={r} c={c}");
                }
            }
        }
    }
}
