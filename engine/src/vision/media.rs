//! Pictures and videos for vision models: bounded decoding, frame picking and preprocessing to the encoder's size.

use super::{Projector, VisionConfig};
use anyhow::{Context, Result, bail, ensure};
use image::codecs::gif::GifDecoder;
use image::codecs::png::PngDecoder;
use image::codecs::webp::WebPDecoder;
use image::imageops::FilterType;
use image::{AnimationDecoder, DynamicImage, ImageDecoder, ImageFormat, RgbImage};
use std::io::Cursor;
use std::path::Path;

pub const MAX_FILE_BYTES: u64 = 256 << 20;
pub const MAX_DIMENSION: u32 = 16_384;
pub const MAX_DECODE_BYTES: u64 = 512 << 20;
pub const MAX_FRAMES: usize = 64;
pub const MAX_SCANNED_FRAMES: usize = 20_000;
const DUPLICATE_DIFFERENCE: f32 = 1.5;
const THUMBNAIL: u32 = 16;
const LLAVA_PAD: [u8; 3] = [122, 116, 104];

pub struct Frame {
    pub image: RgbImage,
    pub timestamp_ms: u64,
}

pub struct Media {
    pub frames: Vec<Frame>,
    pub video: bool,
    pub source_frames: usize,
    pub skipped_duplicates: usize,
}

fn limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DIMENSION);
    limits.max_image_height = Some(MAX_DIMENSION);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    limits
}

fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    let metadata = std::fs::metadata(path).with_context(|| format!("cannot read {}", path.display()))?;
    ensure!(metadata.is_file(), "{} is not a regular file", path.display());
    ensure!(
        metadata.len() <= MAX_FILE_BYTES,
        "{} is larger than the {} MiB media limit",
        path.display(),
        MAX_FILE_BYTES >> 20
    );
    Ok(std::fs::read(path)?)
}

fn sniff(bytes: &[u8]) -> Result<ImageFormat> {
    let format = image::guess_format(bytes).context("the file is not a recognized image")?;
    match format {
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::Gif | ImageFormat::WebP => Ok(format),
        other => bail!("{other:?} images are not accepted; use PNG, JPEG, GIF or WebP"),
    }
}

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    let format = sniff(bytes)?;
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(limits());
    Ok(reader.decode().context("the image could not be decoded")?.to_rgb8())
}

pub fn load(path: &Path, frames: usize) -> Result<Media> {
    let frames = frames.clamp(1, MAX_FRAMES);
    if path.is_dir() {
        return load_directory(path, frames);
    }
    let extension = path.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
    if matches!(extension.as_str(), "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v") {
        return load_container(path, frames);
    }
    let bytes = read_bounded(path)?;
    let format = sniff(&bytes)?;
    let animated = match format {
        ImageFormat::Gif => true,
        ImageFormat::WebP => WebPDecoder::new(Cursor::new(&bytes)).map(|d| d.has_animation()).unwrap_or(false),
        ImageFormat::Png => PngDecoder::new(Cursor::new(&bytes)).and_then(|d| d.is_apng()).unwrap_or(false),
        _ => false,
    };
    if !animated {
        return Ok(Media {
            frames: vec![Frame { image: decode_image(&bytes)?, timestamp_ms: 0 }],
            video: false,
            source_frames: 1,
            skipped_duplicates: 0,
        });
    }
    let (timestamps, total) = scan_animation(&bytes, format)?;
    let wanted = pick(total, frames);
    let mut kept = Vec::with_capacity(wanted.len());
    let mut next = 0;
    for (index, frame) in animation(&bytes, format)?.enumerate() {
        if next >= wanted.len() {
            break;
        }
        let frame = frame.context("an animation frame could not be decoded")?;
        if index == wanted[next] {
            kept.push(Frame {
                image: DynamicImage::ImageRgba8(frame.into_buffer()).to_rgb8(),
                timestamp_ms: timestamps[index],
            });
            next += 1;
        }
    }
    let (frames, skipped) = drop_duplicates(kept);
    Ok(Media { frames, video: true, source_frames: total, skipped_duplicates: skipped })
}

fn animation<'a>(bytes: &'a [u8], format: ImageFormat) -> Result<image::Frames<'a>> {
    Ok(match format {
        ImageFormat::Gif => {
            let mut decoder = GifDecoder::new(Cursor::new(bytes))?;
            decoder.set_limits(limits())?;
            decoder.into_frames()
        }
        ImageFormat::WebP => {
            let mut decoder = WebPDecoder::new(Cursor::new(bytes))?;
            decoder.set_limits(limits())?;
            decoder.into_frames()
        }
        ImageFormat::Png => {
            let mut decoder = PngDecoder::new(Cursor::new(bytes))?;
            decoder.set_limits(limits())?;
            decoder.apng()?.into_frames()
        }
        other => bail!("{other:?} has no animation frames"),
    })
}

fn scan_animation(bytes: &[u8], format: ImageFormat) -> Result<(Vec<u64>, usize)> {
    let mut timestamps = Vec::new();
    let mut clock = 0u64;
    for frame in animation(bytes, format)? {
        ensure!(timestamps.len() < MAX_SCANNED_FRAMES, "the animation has more than {MAX_SCANNED_FRAMES} frames");
        let frame = frame.context("an animation frame could not be decoded")?;
        timestamps.push(clock);
        let (numerator, denominator) = frame.delay().numer_denom_ms();
        clock = clock.saturating_add(u64::from(numerator) / u64::from(denominator.max(1)));
    }
    ensure!(!timestamps.is_empty(), "the animation has no frames");
    let total = timestamps.len();
    Ok((timestamps, total))
}

pub fn pick(total: usize, wanted: usize) -> Vec<usize> {
    if total <= wanted {
        return (0..total).collect();
    }
    let mut picked: Vec<usize> = (0..wanted)
        .map(|slot| ((slot as f64 + 0.5) * total as f64 / wanted as f64) as usize)
        .map(|index| index.min(total - 1))
        .collect();
    picked.dedup();
    picked
}

fn load_directory(path: &Path, frames: usize) -> Result<Media> {
    let mut files: Vec<_> = std::fs::read_dir(path)?
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| matches!(x.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp" | "gif"))
        })
        .collect();
    ensure!(!files.is_empty(), "{} holds no PNG, JPEG, WebP or GIF frames", path.display());
    ensure!(files.len() <= MAX_SCANNED_FRAMES, "{} holds more than {MAX_SCANNED_FRAMES} frames", path.display());
    files.sort();
    let total = files.len();
    let mut kept = Vec::new();
    for index in pick(total, frames) {
        let image = decode_image(&read_bounded(&files[index])?)?;
        kept.push(Frame { image, timestamp_ms: 0 });
    }
    let (frames, skipped) = drop_duplicates(kept);
    Ok(Media { frames, video: true, source_frames: total, skipped_duplicates: skipped })
}

/// Video files go through Cascade's own watcher (`watch.rs`): pure-Rust demuxing and decoding, keyframes first,
/// one frame per shot or more for long shots, so no outside decoder parses untrusted video.
fn load_container(path: &Path, frames: usize) -> Result<Media> {
    let size = std::fs::metadata(path)?.len();
    ensure!(size <= MAX_FILE_BYTES * 8, "{} is larger than the video limit", path.display());
    let bytes = std::fs::read(path)?;
    let extension = path.extension().and_then(|x| x.to_str()).map(str::to_string);
    let watched = super::watch::watch(&bytes, extension.as_deref(), super::watch::Options { frames, per_sheet: 16 })?;
    let coded = watched.coded;
    let kept: Vec<Frame> =
        watched.frames.into_iter().map(|f| Frame { image: f.image, timestamp_ms: (f.time * 1000.0) as u64 }).collect();
    ensure!(!kept.is_empty(), "no frame of the video could be decoded");
    let (frames, skipped) = drop_duplicates(kept);
    Ok(Media { frames, video: true, source_frames: coded, skipped_duplicates: skipped })
}

pub fn split_png_stream(stream: &[u8]) -> Result<Vec<&[u8]>> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    let mut images = Vec::new();
    let mut cursor = 0;
    while cursor < stream.len() {
        ensure!(stream[cursor..].starts_with(SIGNATURE), "the frame stream is not a sequence of PNG images");
        let mut offset = cursor + SIGNATURE.len();
        loop {
            ensure!(offset + 12 <= stream.len(), "the frame stream ends inside a PNG chunk");
            let length = u32::from_be_bytes(stream[offset..offset + 4].try_into()?) as usize;
            let kind = &stream[offset + 4..offset + 8];
            let end =
                offset.checked_add(12).and_then(|x| x.checked_add(length)).context("PNG chunk length overflows")?;
            ensure!(end <= stream.len(), "a PNG chunk runs past the end of the frame stream");
            offset = end;
            if kind == b"IEND" {
                break;
            }
        }
        images.push(&stream[cursor..offset]);
        ensure!(images.len() <= MAX_FRAMES, "the frame stream holds more than {MAX_FRAMES} images");
        cursor = offset;
    }
    Ok(images)
}

fn thumbnail(image: &RgbImage) -> Vec<f32> {
    image::imageops::resize(image, THUMBNAIL, THUMBNAIL, FilterType::Triangle)
        .pixels()
        .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
        .collect()
}

fn drop_duplicates(frames: Vec<Frame>) -> (Vec<Frame>, usize) {
    let mut kept: Vec<Frame> = Vec::with_capacity(frames.len());
    let mut last: Option<Vec<f32>> = None;
    let mut skipped = 0;
    for frame in frames {
        let print = thumbnail(&frame.image);
        if let Some(previous) = &last {
            let difference = previous.iter().zip(&print).map(|(a, b)| (a - b).abs()).sum::<f32>() / print.len() as f32;
            if difference < DUPLICATE_DIFFERENCE {
                skipped += 1;
                continue;
            }
        }
        last = Some(print);
        kept.push(frame);
    }
    (kept, skipped)
}

pub fn preprocess(image: &RgbImage, config: &VisionConfig) -> Vec<f32> {
    let size = config.image_size as u32;
    let resized = match config.projector {
        Projector::Mlp => {
            let side = image.width().max(image.height());
            let mut canvas = RgbImage::from_pixel(side, side, image::Rgb(LLAVA_PAD));
            image::imageops::overlay(
                &mut canvas,
                image,
                i64::from((side - image.width()) / 2),
                i64::from((side - image.height()) / 2),
            );
            image::imageops::resize(&canvas, size, size, FilterType::CatmullRom)
        }
        Projector::Idefics3 => image::imageops::resize(image, size, size, FilterType::Lanczos3),
        Projector::InternVl => image::imageops::resize(image, size, size, FilterType::CatmullRom),
    };
    let plane = (size * size) as usize;
    let mut out = vec![0.0f32; 3 * plane];
    for (index, pixel) in resized.pixels().enumerate() {
        for channel in 0..3 {
            out[channel * plane + index] = (pixel[channel] as f32 / 255.0 - config.mean[channel]) / config.std[channel];
        }
    }
    out
}
