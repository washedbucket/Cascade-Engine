//! Video for models that only see pictures. Instead of handing over frame after frame, the watcher reads the clip
//! the way an editor skims it:
//!
//! 1. **Keyframes first.** The container already marks which frames start a group of pictures; those decode on
//!    their own, so the scan decodes keyframes (in parallel) and only enters a group when the clip needs more
//!    detail than its keyframes give. Nothing between two scan points is decoded.
//! 2. **Shots.** Neighbouring scan frames are compared by colour histogram and a small grey thumbnail; a jump well
//!    above the clip's own usual change starts a new shot.
//! 3. **Best frames.** Each shot gets frames in proportion to its length (sub-linearly, so long static shots do not
//!    crowd out short busy ones); in each slot the sharpest frame wins, and a frame that looks like one already
//!    taken (a cut back to the same shot) is left out.
//! 4. **Storyboards.** The frames go into sheets of tiles with each tile's time burned in, so a model reads many
//!    moments from a few pictures, with an index of the shots and, when speech is found, a timed transcript cut at
//!    pauses rather than at fixed lengths.
//! 5. **Zoom.** When a model needs a closer look it asks for a span, and only the groups of pictures covering that
//!    span are decoded, densely.

use anyhow::{Context, Result, bail};
use image::RgbImage;
use rayon::prelude::*;
use rmf::videodec::Codec;
use rust_media_framework as rmf;
use serde::Serialize;

pub const MAX_BYTES: usize = 2 << 30;
const MAX_SCAN: usize = 360;
const TILE_WIDTH: u32 = 384;
const COLUMNS: usize = 4;
const ANALYSIS_WIDTH: u32 = 384;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Frames the model gets at most.
    pub frames: usize,
    /// Tiles in one sheet (4 columns).
    pub per_sheet: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { frames: 32, per_sheet: 16 }
    }
}

struct Packet {
    data: Vec<u8>,
    time: f64,
    key: bool,
}

struct Stream {
    codec: Codec,
    config: Vec<u8>,
    fps: f64,
    /// Decode order.
    packets: Vec<Packet>,
    duration: f64,
}

/// A frame the scan decoded, shrunk for comparing and for tiles.
pub struct Seen {
    pub time: f64,
    pub image: RgbImage,
    histogram: [f32; 64],
    thumb: Vec<f32>,
    sharpness: f32,
    hash: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Shot {
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Serialize)]
pub struct Sheet {
    #[serde(skip)]
    pub jpeg: Vec<u8>,
    pub from: f64,
    pub to: f64,
    pub tiles: Vec<f64>,
}

pub struct Watched {
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    pub codec: &'static str,
    pub shots: Vec<Shot>,
    /// The chosen frames, in time order.
    pub frames: Vec<Seen>,
    pub sheets: Vec<Sheet>,
    /// Frames decoded, out of the coded frames in the file.
    pub decoded: usize,
    pub coded: usize,
}

fn h26x_key(codec: Codec, config: &[u8], packet: &[u8]) -> bool {
    let types: Vec<u8> = if config.is_empty() {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 3 < packet.len() {
            if packet[i] == 0 && packet[i + 1] == 0 && packet[i + 2] == 1 {
                out.push(packet[i + 3]);
                i += 3;
            }
            i += 1;
        }
        out
    } else {
        let size = if codec == Codec::H264 {
            (config.get(4).copied().unwrap_or(3) & 3) as usize + 1
        } else {
            (config.get(21).copied().unwrap_or(3) & 3) as usize + 1
        };
        let mut out = Vec::new();
        let mut at = 0;
        while at + size < packet.len() {
            let n = packet[at..at + size].iter().fold(0usize, |a, b| a << 8 | *b as usize);
            if let Some(b) = packet.get(at + size) {
                out.push(*b);
            }
            at += size + n;
        }
        out
    };
    types.iter().any(|b| if codec == Codec::H264 { b & 0x1f == 5 } else { (16..=21).contains(&((b >> 1) & 0x3f)) })
}

fn codec_of_mp4(format: &str) -> Result<Codec> {
    Ok(match format {
        "avc1" | "avc3" => Codec::H264,
        "hvc1" | "hev1" => Codec::Hevc,
        "vp09" => Codec::Vp9,
        "vp08" => Codec::Vp8,
        "av01" => Codec::Av1,
        other => bail!("{other} video is not supported"),
    })
}

fn open(data: &[u8], extension: Option<&str>) -> Result<Stream> {
    if data.len() > 12 && &data[4..8] == b"ftyp" {
        let mut cursor = std::io::Cursor::new(data);
        let movie = rmf::mp4::read(&mut cursor).context("the MP4 could not be read")?;
        let track = movie.video().context("this file has no video track")?;
        let codec = codec_of_mp4(&track.format)?;
        let mut samples = track.samples.clone();
        samples.sort_by_key(|s| s.dts);
        let first = samples.iter().map(|s| s.pts).min().unwrap_or(0);
        let packets = samples
            .iter()
            .map(|s| {
                Ok(Packet {
                    data: rmf::mp4::sample_bytes(&mut cursor, s)?,
                    time: track.seconds(s.pts - first),
                    key: s.key,
                })
            })
            .collect::<std::result::Result<Vec<_>, rmf::core::MediaError>>()?;
        let duration = track.duration_seconds().max(packets.iter().map(|p| p.time).fold(0.0, f64::max));
        let fps = if duration > 0.0 { packets.len() as f64 / duration } else { 30.0 };
        let config = if matches!(codec, Codec::H264 | Codec::Hevc) { track.description.clone() } else { Vec::new() };
        return Ok(Stream { codec, config, fps, packets, duration });
    }
    if data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        let m = rmf::mkv::read(data).context("the Matroska/WebM file could not be read")?;
        let t = m.tracks.iter().find(|t| t.kind == rmf::mkv::Kind::Video).context("this file has no video track")?;
        let codec = match t.codec.as_str() {
            "V_AV1" => Codec::Av1,
            "V_VP9" => Codec::Vp9,
            "V_VP8" => Codec::Vp8,
            "V_MPEG4/ISO/AVC" => Codec::H264,
            "V_MPEGH/ISO/HEVC" => Codec::Hevc,
            other => bail!("Matroska video codec {other} is not supported"),
        };
        let frames: Vec<&rmf::mkv::Frame> =
            m.frames.iter().filter(|f| f.track == t.number && !f.data.is_empty()).collect();
        let first = frames.iter().map(|f| f.time).min().unwrap_or(0);
        let packets: Vec<Packet> = frames
            .iter()
            .map(|f| Packet { data: f.data.clone(), time: (f.time - first) as f64 / 1e9, key: f.keyframe })
            .collect();
        let fps = if t.default_duration > 0 { 1e9 / t.default_duration as f64 } else { 30.0 };
        let duration = packets.iter().map(|p| p.time).fold(0.0, f64::max) + 1.0 / fps;
        let config = if matches!(codec, Codec::H264 | Codec::Hevc) { t.private.clone() } else { Vec::new() };
        return Ok(Stream { codec, config, fps, packets, duration });
    }
    let track = rmf::videodec::demux(data, extension)?;
    let fps = if track.fps > 0.0 { track.fps } else { 30.0 };
    let packets: Vec<Packet> = track
        .packets
        .iter()
        .enumerate()
        .map(|(i, p)| Packet {
            key: i == 0 || matches!(track.codec, Codec::H264 | Codec::Hevc) && h26x_key(track.codec, &track.config, p),
            data: p.clone(),
            time: i as f64 / fps,
        })
        .collect();
    let duration = packets.len() as f64 / fps;
    Ok(Stream { codec: track.codec, config: track.config, fps, packets, duration })
}

/// Decodes packets `from..=to` (decode order, `from` a keyframe) and returns the frames with their times.
fn decode(stream: &Stream, from: usize, to: usize) -> Vec<(f64, rmf::core::VideoFrame)> {
    let track = rmf::videodec::Track {
        codec: stream.codec,
        config: stream.config.clone(),
        fps: stream.fps,
        packets: stream.packets[from..=to].iter().map(|p| p.data.clone()).collect(),
    };
    let Ok(frames) = rmf::videodec::decode_track(&track) else { return Vec::new() };
    let mut times: Vec<f64> = stream.packets[from..=to].iter().map(|p| p.time).collect();
    times.sort_by(f64::total_cmp);
    times.into_iter().zip(frames).collect()
}

fn shrink(frame: &rmf::core::VideoFrame, width: u32) -> Option<RgbImage> {
    let width = width.min(frame.width).max(16) & !1;
    let height = ((frame.height as u64 * width as u64 / frame.width.max(1) as u64) as u32).max(2) & !1;
    let small = rmf::scale::scale(frame, width, height, rmf::scale::Filter::Area).ok()?;
    let matrix = if frame.height >= 720 { rmf::scale::Matrix::Bt709 } else { rmf::scale::Matrix::Bt601 };
    let rgb = rmf::scale::to_rgb(&small, matrix, rmf::scale::Range::Limited).ok()?;
    RgbImage::from_raw(width, height, rgb)
}

fn seen(time: f64, image: RgbImage) -> Seen {
    let mut histogram = [0f32; 64];
    for p in image.pixels() {
        histogram[(p[0] as usize >> 6) * 16 + (p[1] as usize >> 6) * 4 + (p[2] as usize >> 6)] += 1.0;
    }
    let total = (image.width() * image.height()).max(1) as f32;
    histogram.iter_mut().for_each(|h| *h /= total);
    let gray = image::imageops::grayscale(&image);
    let thumb_img = image::imageops::resize(&gray, 32, 18, image::imageops::FilterType::Triangle);
    let thumb: Vec<f32> = thumb_img.pixels().map(|p| p[0] as f32).collect();
    let hash_img = image::imageops::resize(&gray, 9, 8, image::imageops::FilterType::Triangle);
    let mut hash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            hash = hash << 1 | (hash_img.get_pixel(x, y)[0] > hash_img.get_pixel(x + 1, y)[0]) as u64;
        }
    }
    // Sharpness: variance of the Laplacian.
    let (w, h) = gray.dimensions();
    let (mut sum, mut sq, mut n) = (0f64, 0f64, 0f64);
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let c = gray.get_pixel(x, y)[0] as f64 * 4.0;
            let l = c
                - gray.get_pixel(x - 1, y)[0] as f64
                - gray.get_pixel(x + 1, y)[0] as f64
                - gray.get_pixel(x, y - 1)[0] as f64
                - gray.get_pixel(x, y + 1)[0] as f64;
            sum += l;
            sq += l * l;
            n += 1.0;
        }
    }
    let sharpness = if n > 0.0 { (sq / n - (sum / n).powi(2)) as f32 } else { 0.0 };
    Seen { time, image, histogram, thumb, sharpness, hash }
}

fn distance(a: &Seen, b: &Seen) -> f32 {
    let hist: f32 = a.histogram.iter().zip(&b.histogram).map(|(x, y)| (x - y).abs()).sum::<f32>() / 2.0;
    let luma: f32 =
        a.thumb.iter().zip(&b.thumb).map(|(x, y)| (x - y).abs()).sum::<f32>() / (a.thumb.len().max(1) as f32 * 255.0);
    0.5 * hist + 0.5 * (luma * 3.0).min(1.0)
}

/// The scan: keyframes, plus points inside long groups of pictures when the clip needs finer steps.
fn scan(stream: &Stream) -> Vec<Seen> {
    let keys: Vec<usize> = stream.packets.iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
    let keys = if keys.is_empty() { vec![0] } else { keys };
    let step = (stream.duration / 120.0).clamp(0.5, 10.0);
    // Each group: its keyframe index, the last packet index, and the times wanted inside it.
    let mut groups: Vec<(usize, usize, Vec<f64>)> = Vec::new();
    for (g, &k) in keys.iter().enumerate() {
        let end = keys.get(g + 1).map(|n| n - 1).unwrap_or(stream.packets.len() - 1);
        let start_t = stream.packets[k].time;
        let end_t = keys.get(g + 1).map(|n| stream.packets[*n].time).unwrap_or(stream.duration);
        let mut wanted = vec![start_t];
        let mut t = start_t + step;
        while t < end_t - step / 2.0 {
            wanted.push(t);
            t += step;
        }
        groups.push((k, end, wanted));
    }
    // Keep the scan within bounds by thinning groups evenly.
    let total: usize = groups.iter().map(|g| g.2.len()).sum();
    if total > MAX_SCAN {
        let keep = MAX_SCAN as f64 / total as f64;
        let mut budget = 0.0;
        for g in &mut groups {
            budget += g.2.len() as f64 * keep;
            let take = (budget.floor() as usize).min(g.2.len());
            budget -= take as f64;
            g.2.truncate(take);
        }
        groups.retain(|g| !g.2.is_empty());
    }
    let mut seen: Vec<Seen> = groups
        .par_iter()
        .flat_map_iter(|(k, end, wanted)| {
            let last_t = wanted.iter().copied().fold(f64::MIN, f64::max);
            // Decode no further than the packet shown at the last wanted time (plus a few for reordering).
            let mut stop = *k;
            for i in *k..=*end {
                if stream.packets[i].time <= last_t + 1e-6 {
                    stop = i;
                }
            }
            let stop = (stop + if wanted.len() > 1 { 3 } else { 0 }).min(*end);
            let frames = decode(stream, *k, stop);
            wanted
                .iter()
                .filter_map(|t| {
                    frames
                        .iter()
                        .min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()))
                        .and_then(|(time, f)| shrink(f, ANALYSIS_WIDTH).map(|img| seen(*time, img)))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    seen.sort_by(|a, b| a.time.total_cmp(&b.time));
    seen.dedup_by(|a, b| (a.time - b.time).abs() < 1e-3);
    seen
}

/// Shot boundaries: a change well above the clip's typical change between scan points.
fn shots(seen: &[Seen], duration: f64) -> Vec<(usize, usize)> {
    if seen.is_empty() {
        return Vec::new();
    }
    let changes: Vec<f32> = seen.windows(2).map(|w| distance(&w[0], &w[1])).collect();
    let mut sorted = changes.clone();
    sorted.sort_by(f32::total_cmp);
    let typical = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    let threshold = (typical * 3.0 + 0.08).max(0.18);
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in changes.iter().enumerate() {
        if *c > threshold && seen[i + 1].time - seen[start].time >= (duration / 400.0).min(0.4) {
            out.push((start, i));
            start = i + 1;
        }
    }
    out.push((start, seen.len() - 1));
    out
}

fn choose(seen: Vec<Seen>, cuts: &[(usize, usize)], duration: f64, budget: usize) -> (Vec<Shot>, Vec<Seen>) {
    let end_of = |s: usize| cuts.get(s + 1).map(|c| seen[c.0].time).unwrap_or(duration);
    let shots: Vec<Shot> = cuts
        .iter()
        .enumerate()
        .map(|(s, c)| Shot { start: if s == 0 { 0.0 } else { seen[c.0].time }, end: end_of(s) })
        .collect();
    let weights: Vec<f64> = shots.iter().map(|s| (s.end - s.start).max(0.1).powf(0.6)).collect();
    let sum: f64 = weights.iter().sum();
    // Slots per shot: at least one for as many shots as fit, the rest by weight.
    let mut slots = vec![0usize; shots.len()];
    let mut order: Vec<usize> = (0..shots.len()).collect();
    order.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]));
    for &s in order.iter().take(budget) {
        slots[s] = 1;
    }
    let mut left = budget.saturating_sub(slots.iter().sum());
    while left > 0 {
        let best = (0..shots.len())
            .filter(|s| slots[*s] > 0 && slots[*s] < cuts[*s].1 - cuts[*s].0 + 1)
            .max_by(|a, b| (weights[*a] / sum / slots[*a] as f64).total_cmp(&(weights[*b] / sum / slots[*b] as f64)));
        let Some(best) = best else { break };
        slots[best] += 1;
        left -= 1;
    }
    let mut picked: Vec<usize> = Vec::new();
    for (s, &(a, b)) in cuts.iter().enumerate() {
        let n = slots[s];
        for k in 0..n {
            let lo = a + (b - a + 1) * k / n;
            let hi = (a + (b - a + 1) * (k + 1) / n).max(lo + 1) - 1;
            let best = (lo..=hi.min(b)).max_by(|x, y| seen[*x].sharpness.total_cmp(&seen[*y].sharpness)).unwrap_or(lo);
            // A cut back to a shot already shown adds nothing new.
            let same = |p: &usize| {
                (seen[*p].hash ^ seen[best].hash).count_ones() <= 6 && distance(&seen[*p], &seen[best]) < 0.1
            };
            if !picked.iter().any(same) {
                picked.push(best);
            }
        }
    }
    picked.sort();
    let mut keep: Vec<Option<Seen>> = seen.into_iter().map(Some).collect();
    (shots, picked.into_iter().filter_map(|i| keep[i].take()).collect())
}

pub fn clock(t: f64) -> String {
    let t = t.max(0.0).round() as u64;
    let (h, m, s) = (t / 3600, t / 60 % 60, t % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m:02}:{s:02}") }
}

/// A 5×7 bitmap font for the burned-in times.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        ':' => [0, 12, 12, 0, 12, 12, 0],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        _ => [0; 7],
    }
}

fn label(img: &mut RgbImage, x: u32, y: u32, text: &str) {
    let scale = 3;
    let width = text.chars().count() as u32 * 6 * scale + 2 * scale;
    let height = 9 * scale;
    let y = y.saturating_sub(height);
    for dy in 0..height {
        for dx in 0..width {
            if let Some(p) = img.get_pixel_mut_checked(x + dx, y + dy) {
                p.0 = p.0.map(|v| (v as u32 * 25 / 100) as u8);
            }
        }
    }
    for (i, c) in text.chars().enumerate() {
        let rows = glyph(c);
        for (r, bits) in rows.iter().enumerate() {
            for col in 0..5 {
                if bits >> (4 - col) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            if let Some(p) = img.get_pixel_mut_checked(
                                x + scale + (i as u32 * 6 + col) * scale + sx,
                                y + scale + r as u32 * scale + sy,
                            ) {
                                p.0 = [255, 255, 255];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Lays frames into sheets of tiles (4 across), each with its time in the lower-left corner.
pub fn sheets(frames: &[(f64, &RgbImage)], per_sheet: usize, aspect: f64) -> Result<Vec<Sheet>> {
    let tile_h = ((TILE_WIDTH as f64 / aspect.max(0.2)).round() as u32).clamp(144, 512);
    let mut out = Vec::new();
    for part in frames.chunks(per_sheet.max(1)) {
        let cols = COLUMNS.min(part.len()) as u32;
        let rows = part.len().div_ceil(COLUMNS) as u32;
        let mut sheet = RgbImage::new(TILE_WIDTH * cols, tile_h * rows);
        for (i, (time, img)) in part.iter().enumerate() {
            let (x, y) = ((i % COLUMNS) as u32 * TILE_WIDTH, (i / COLUMNS) as u32 * tile_h);
            let fit = (TILE_WIDTH as f64 / img.width() as f64).min(tile_h as f64 / img.height() as f64);
            let (w, h) = (((img.width() as f64 * fit) as u32).max(1), ((img.height() as f64 * fit) as u32).max(1));
            let tile = image::imageops::resize(*img, w, h, image::imageops::FilterType::Triangle);
            image::imageops::overlay(
                &mut sheet,
                &tile,
                (x + (TILE_WIDTH - w) / 2) as i64,
                (y + (tile_h - h) / 2) as i64,
            );
            label(&mut sheet, x + 6, y + tile_h - 6, &clock(*time));
            for dx in 0..TILE_WIDTH {
                if let Some(p) = sheet.get_pixel_mut_checked(x + dx, y) {
                    p.0 = [60, 60, 60];
                }
            }
        }
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 85).encode_image(&sheet)?;
        out.push(Sheet {
            jpeg,
            from: part[0].0,
            to: part[part.len() - 1].0,
            tiles: part.iter().map(|f| f.0).collect(),
        });
    }
    Ok(out)
}

/// Watches a video file's bytes. `extension` helps with raw streams (".h264", ".hevc", ".obu").
pub fn watch(data: &[u8], extension: Option<&str>, options: Options) -> Result<Watched> {
    if data.len() > MAX_BYTES {
        bail!("the video is larger than {} GiB", MAX_BYTES >> 30);
    }
    let stream = open(data, extension)?;
    if stream.packets.is_empty() {
        bail!("the video has no frames");
    }
    let seen = scan(&stream);
    let decoded = seen.len();
    let first = seen.first().context("no frame of the video could be decoded")?;
    let (width, height) = first.image.dimensions();
    let aspect = width as f64 / height.max(1) as f64;
    let cuts = shots(&seen, stream.duration);
    let (shots, frames) = choose(seen, &cuts, stream.duration, options.frames.max(1));
    let refs: Vec<(f64, &RgbImage)> = frames.iter().map(|f| (f.time, &f.image)).collect();
    let sheets = sheets(&refs, options.per_sheet, aspect)?;
    Ok(Watched {
        duration: stream.duration,
        width,
        height,
        codec: stream.codec.name(),
        shots,
        frames,
        sheets,
        decoded,
        coded: stream.packets.len(),
    })
}

/// Dense frames of `from..to` seconds: only the groups of pictures covering the span are decoded.
pub fn zoom(data: &[u8], extension: Option<&str>, from: f64, to: f64, count: usize) -> Result<Sheet> {
    let stream = open(data, extension)?;
    let (from, to) = (from.max(0.0), to.min(stream.duration).max(from + 0.1));
    let keys: Vec<usize> = stream.packets.iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
    let start = keys.iter().rev().find(|k| stream.packets[**k].time <= from + 1e-6).copied().unwrap_or(0);
    let end = (0..stream.packets.len()).filter(|i| stream.packets[*i].time <= to).max().unwrap_or(start).max(start);
    // Groups inside the span decode side by side.
    let starts: Vec<usize> = keys.iter().copied().filter(|k| *k > start && *k <= end).collect();
    let mut bounds = vec![start];
    bounds.extend(starts);
    let ranges: Vec<(usize, usize)> = bounds
        .iter()
        .enumerate()
        .map(|(i, b)| (*b, bounds.get(i + 1).map(|n| n - 1).unwrap_or((end + 3).min(stream.packets.len() - 1))))
        .collect();
    let mut frames: Vec<(f64, rmf::core::VideoFrame)> =
        ranges.par_iter().flat_map_iter(|(a, b)| decode(&stream, *a, *b)).collect();
    frames.sort_by(|a, b| a.0.total_cmp(&b.0));
    frames.retain(|f| f.0 >= from - 1e-6 && f.0 <= to + 1e-6);
    if frames.is_empty() {
        bail!("no frame between {} and {} could be decoded", clock(from), clock(to));
    }
    let count = count.clamp(1, 32).min(frames.len());
    let picked: Vec<(f64, RgbImage)> = (0..count)
        .filter_map(|i| {
            let (t, f) = &frames[i * frames.len() / count];
            shrink(f, TILE_WIDTH * 2).map(|img| (*t, img))
        })
        .collect();
    let aspect = picked.first().map(|p| p.1.width() as f64 / p.1.height().max(1) as f64).unwrap_or(16.0 / 9.0);
    let refs: Vec<(f64, &RgbImage)> = picked.iter().map(|(t, i)| (*t, i)).collect();
    sheets(&refs, 32, aspect)?.into_iter().next().context("no sheet was made")
}

/// The note that goes with the sheets: what the clip is, where each sheet and shot falls, how to ask for more.
pub fn index(name: &str, watched: &Watched, transcript: &[Line]) -> String {
    let mut out = format!(
        "Video: {name}, {} long, {}×{} ({}). {} shot{} found; {} frames chosen by Cascade's video watcher.\n",
        clock(watched.duration),
        watched.width,
        watched.height,
        watched.codec,
        watched.shots.len(),
        if watched.shots.len() == 1 { "" } else { "s" },
        watched.frames.len()
    );
    for (i, s) in watched.sheets.iter().enumerate() {
        out.push_str(&format!("Sheet {}: {} tiles from {} to {}.\n", i + 1, s.tiles.len(), clock(s.from), clock(s.to)));
    }
    let shots: Vec<String> = watched
        .shots
        .iter()
        .enumerate()
        .map(|(i, s)| format!("#{} {}–{}", i + 1, clock(s.start), clock(s.end)))
        .collect();
    out.push_str(&format!("Shots: {}.\n", shots.join(", ")));
    out.push_str("Each tile is one frame, its time in the lower-left corner; read left to right, top to bottom. Answer with times as [mm:ss]. For a closer look at a span, write a line with only ZOOM mm:ss-mm:ss.\n");
    if transcript.is_empty() {
        out.push_str("No speech was transcribed.");
    } else {
        out.push_str("Transcript:\n");
        for l in transcript {
            out.push_str(&format!("[{}] {}\n", clock(l.start), l.text));
        }
    }
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct Line {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Speech spans of 16 kHz mono audio: 30 ms frames above the noise floor, joined across short pauses and cut at
/// the quietest moment when longer than `longest` seconds.
pub fn speech(samples: &[f32], rate: u32, longest: f64) -> Vec<(usize, usize)> {
    let frame = (rate as usize * 30 / 1000).max(1);
    let energy: Vec<f32> =
        samples.chunks(frame).map(|c| c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32).collect();
    if energy.is_empty() {
        return Vec::new();
    }
    let mut sorted = energy.clone();
    sorted.sort_by(f32::total_cmp);
    let floor = sorted[sorted.len() / 5];
    let threshold = (floor * 4.0).max(1e-5);
    // 0.6 s of quiet ends a span
    let gap = 20;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut start = None;
    let mut quiet = 0;
    for (i, e) in energy.iter().enumerate() {
        if *e > threshold {
            start.get_or_insert(i);
            quiet = 0;
        } else if let Some(s) = start {
            quiet += 1;
            if quiet > gap {
                spans.push((s, i - quiet));
                start = None;
            }
        }
    }
    if let Some(s) = start {
        spans.push((s, energy.len() - 1));
    }
    let most = (longest * 1000.0 / 30.0) as usize;
    let mut out = Vec::new();
    for (mut a, b) in spans {
        while b - a > most {
            let window = a + most / 2..a + most;
            let cut = window.clone().min_by(|x, y| energy[*x].total_cmp(&energy[*y])).unwrap_or(a + most);
            out.push((a, cut));
            a = cut + 1;
        }
        if b > a + 8 {
            out.push((a, b));
        }
    }
    out.into_iter().map(|(a, b)| (a * frame, ((b + 1) * frame).min(samples.len()))).collect()
}

fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    let data = (samples.len() * 2) as u32;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// The clip's speech as timed lines: speech is cut at pauses into spans of up to 28 seconds, and `transcribe` turns
/// each span (a 16 kHz mono WAV file) into text. Empty when the clip has no sound or nothing can transcribe.
pub async fn transcript_with<F, Fut>(data: Vec<u8>, extension: Option<String>, transcribe: F) -> Vec<Line>
where
    F: Fn(Vec<u8>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<String>>,
{
    let audio = tokio::task::spawn_blocking(move || -> Option<Vec<f32>> {
        let decoded = rmf::audiodec::decode(data, extension.as_deref()).ok()?;
        let channels = decoded.channels.max(1) as usize;
        let mono: Vec<f32> =
            decoded.samples.chunks(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
        Some(rmf::dsp::resample(&mono, 1, decoded.sample_rate, 16000))
    })
    .await
    .ok()
    .flatten();
    let Some(audio) = audio else { return Vec::new() };
    let spans = speech(&audio, 16000, 28.0);
    let mut lines = Vec::new();
    for chunk in spans.chunks(3) {
        let jobs = chunk.iter().map(|(a, b)| {
            let clip = wav(&audio[*a..*b], 16000);
            transcribe(clip)
        });
        for ((a, b), text) in chunk.iter().zip(futures_util::future::join_all(jobs).await) {
            match text {
                Ok(text) if !text.trim().is_empty() => lines.push(Line {
                    start: *a as f64 / 16000.0,
                    end: *b as f64 / 16000.0,
                    text: text.trim().to_string(),
                }),
                Ok(_) => {}
                Err(_) if lines.is_empty() => return Vec::new(),
                Err(_) => {}
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_shots_from_keyframes_and_zooms_into_a_span() {
        // Three scenes of two seconds at 12 fps, with a keyframe every 12 frames: a red, a moving green and a blue one.
        let (w, h) = (64u32, 48u32);
        let frame = |r: u8, g: u8, b: u8, shift: u32| {
            let mut y = vec![0u8; (w * h) as usize];
            for (i, v) in y.iter_mut().enumerate() {
                let x = (i as u32 % w + shift) % w;
                *v = ((0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) as u32 * 219 / 255 + 16 + (x / 8) * 2)
                    as u8;
            }
            let u = ((-0.169 * r as f32 - 0.331 * g as f32 + 0.5 * b as f32) * 224.0 / 255.0 + 128.0) as u8;
            let v = ((0.5 * r as f32 - 0.419 * g as f32 - 0.081 * b as f32) * 224.0 / 255.0 + 128.0) as u8;
            let mut data = y;
            data.extend(std::iter::repeat_n(u, (w * h / 4) as usize));
            data.extend(std::iter::repeat_n(v, (w * h / 4) as usize));
            rmf::core::VideoFrame { width: w, height: h, format: rmf::core::PixelFormat::Yuv420P, data, stride: w }
        };
        let mut frames = Vec::new();
        for i in 0..72u32 {
            frames.push(match i / 24 {
                0 => frame(220, 30, 30, 0),
                1 => frame(30, 200, 40, i * 2),
                _ => frame(30, 40, 220, 0),
            });
        }
        let options = rmf::av1::EncodeOptions { speed: 10, keyframe_interval: 12, ..Default::default() };
        let webm = rmf::av1::encode(&frames, 12, 1, options).unwrap().to_webm(None).unwrap();
        let watched = watch(&webm, None, Options { frames: 8, per_sheet: 16 }).unwrap();
        assert_eq!(watched.shots.len(), 3, "shots: {:?}", watched.shots);
        assert!(
            (watched.shots[1].start - 2.0).abs() < 0.6 && (watched.shots[2].start - 4.0).abs() < 0.6,
            "{:?}",
            watched.shots
        );
        assert!(watched.decoded < watched.coded, "decoded {} of {}", watched.decoded, watched.coded);
        assert_eq!(watched.sheets.len(), 1);
        let colors: Vec<[u8; 3]> =
            watched.frames.iter().map(|f| f.image.get_pixel(f.image.width() / 2, f.image.height() / 2).0).collect();
        assert!(
            colors.iter().any(|c| c[0] > 150) && colors.iter().any(|c| c[1] > 150) && colors.iter().any(|c| c[2] > 150),
            "{colors:?}"
        );
        let close = zoom(&webm, None, 2.0, 3.0, 8).unwrap();
        assert!(close.tiles.len() >= 6 && close.tiles.iter().all(|t| (1.99..=3.01).contains(t)), "{:?}", close.tiles);
        let spans = speech(
            &[vec![0.0; 16000], (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect(), vec![0.0; 16000]].concat(),
            16000,
            28.0,
        );
        assert_eq!(spans.len(), 1);
        assert!(
            (spans[0].0 as f64 / 16000.0 - 1.0).abs() < 0.1 && (spans[0].1 as f64 / 16000.0 - 2.0).abs() < 0.1,
            "{spans:?}"
        );
    }
}
