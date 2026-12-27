//! First-directory TIFF inspection without decoding pixels.

/// A header inspection failure, distinguishing caller limits from unsupported decoder layouts.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Dimensions exceed the caller's pixel limit.
    #[error("TIFF dimensions {width}x{height} exceed the pixel limit")]
    TooLarge {
        /// Stored width.
        width: u32,
        /// Stored height.
        height: u32,
    },
    /// The shared TIFF decoder does not support this layout.
    #[error("unsupported TIFF: {0}")]
    Unsupported(&'static str),
    /// The file's header, directory or image-data bounds are malformed.
    #[error("malformed TIFF: {0}")]
    Malformed(String),
}

/// First-directory values needed to preflight decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeInfo {
    /// Stored width.
    pub width: u32,
    /// Stored height.
    pub height: u32,
    /// First sample's bit depth, defaulting to eight.
    pub bit_depth: u8,
    /// Raw orientation tag, if present.
    pub orientation: Option<u16>,
}

fn first_directory(bytes: &[u8], max_pixels: u64) -> Result<(craft_tiff::Ifd, craft_tiff::image::ImageInfo), Error> {
    let (tiff, complete) = craft_tiff::Tiff::parse_for_pixel_preflight(bytes, &Default::default()).map_err(|e| Error::Malformed(e.to_string()))?;
    if !complete {
        return Err(Error::Malformed("truncated TIFF".into()));
    }
    let ifd = tiff.ifds.into_iter().next().ok_or_else(|| Error::Malformed("no IFD".into()))?;
    let info = ifd.image().map_err(|e| Error::Malformed(e.to_string()))?;
    if info.width == 0 || info.height == 0 {
        return Err(Error::Malformed("zero dimension".into()));
    }
    if u64::from(info.width) * u64::from(info.height) > max_pixels {
        return Err(Error::TooLarge { width: info.width, height: info.height });
    }
    Ok((ifd, info))
}

/// Parse the first directory and enforce the pixel limit before decoding.
/// Unlike [`header`], this does not impose layout or strip checks ahead of the decoder.
pub fn decode_info(bytes: &[u8], max_pixels: u64) -> Result<DecodeInfo, Error> {
    let (ifd, info) = first_directory(bytes, max_pixels)?;
    Ok(DecodeInfo {
        width: info.width,
        height: info.height,
        bit_depth: info.bits_per_sample.first().copied().unwrap_or(8) as u8,
        orientation: ifd.u16(craft_tiff::tags::ORIENTATION),
    })
}

/// Stored dimensions and orientation of the first directory, after checking the layouts and
/// image-data bounds required by the TIFF decoder. Compressed strips are not decompressed.
pub fn header(bytes: &[u8], max_pixels: u64) -> Result<(u32, u32, u16), Error> {
    let (ifd, info) = first_directory(bytes, max_pixels)?;
    let bits = info.bits_per_sample.first().copied().unwrap_or(1);
    if bits < 8 && info.planar == 2 && info.samples_per_pixel > 1 {
        return Err(Error::Unsupported("planar TIFF with samples narrower than a byte"));
    }
    if !(matches!(info.photometric, 0 | 1 | 2 | 3 | 5) || info.photometric == 6 && info.compression == 7) {
        return Err(Error::Unsupported("colour type"));
    }
    if !matches!(info.compression, 1 | 4 | 5 | 7 | 8 | 32773 | 32946) {
        return Err(Error::Unsupported("compression method"));
    }
    let len = bytes.len() as u64;
    if info.offsets.is_empty()
        || info.offsets.iter().zip(&info.byte_counts).any(|(&o, &c)| c > 0 && (o >= len || (info.compression == 1 && o.saturating_add(c) > len)))
    {
        return Err(Error::Malformed("truncated: image data past the end of the file".into()));
    }
    let orientation = ifd.u16(craft_tiff::tags::ORIENTATION).filter(|o| (1..=8).contains(o)).unwrap_or(1);
    Ok((info.width, info.height, orientation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_tiff::{ByteOrder, Ifd, IfdBuilder, ImageData, Tiff, TiffWriter, Value, tags};

    #[test]
    fn pixel_preflight_accepts_skipped_child_next_links() {
        let child = IfdBuilder::new().with(tags::MAKE, Value::Ascii("Camera".into()));
        let mut image = IfdBuilder::new()
            .with(tags::IMAGE_WIDTH, Value::Long(vec![2]))
            .with(tags::IMAGE_LENGTH, Value::Long(vec![3]))
            .with(tags::BITS_PER_SAMPLE, Value::Short(vec![8]));
        image.set_image(ImageData::Strips { rows_per_strip: 3, strips: vec![vec![0; 6]] });
        image.set_child(tags::EXIF_IFD, child.clone());
        image.add_sub_ifd(child.clone());
        let mut bytes = TiffWriter::new(ByteOrder::Little, false).write(&[image, child]).unwrap();
        let (parsed, complete) = Tiff::parse_with_status(&bytes, &Default::default()).unwrap();
        assert!(complete);
        let first = &parsed.ifds[0];
        let next_pointer = |ifd: &Ifd| ifd.offset as usize + 2 + 12 * ifd.entries.len();
        let first_next = next_pointer(first);
        // Leave the second IFD in the file so only the child next link can refer to it.
        bytes[first_next..first_next + 4].fill(0);
        let expected_header = header(&bytes, 6).unwrap();
        let expected_info = decode_info(&bytes, 6).unwrap();

        for child in [&first.sub_ifds[0], first.exif.as_deref().unwrap()] {
            let mut linked = bytes.clone();
            let next = next_pointer(child);
            linked[next..next + 4].copy_from_slice(&(parsed.ifds[1].offset as u32).to_le_bytes());
            assert!(!Tiff::parse_with_status(&linked, &Default::default()).unwrap().1);
            assert_eq!(header(&linked, 6).unwrap(), expected_header);
            assert_eq!(decode_info(&linked, 6).unwrap(), expected_info);
        }

        for pointer in [first_next, first.get(tags::EXIF_IFD).unwrap().offset as usize] {
            let mut truncated = bytes.clone();
            truncated[pointer..pointer + 4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            assert!(matches!(header(&truncated, 6), Err(Error::Malformed(_))));
            assert!(matches!(decode_info(&truncated, 6), Err(Error::Malformed(_))));
        }
    }

    #[test]
    fn reads_first_directory_and_enforces_limits_and_bounds() {
        let mut out = std::io::Cursor::new(Vec::new());
        tiff::encoder::TiffEncoder::new(&mut out).unwrap().write_image::<tiff::encoder::colortype::RGB8>(2, 3, &[42; 18]).unwrap();
        let bytes = out.into_inner();
        assert_eq!(header(&bytes, 6).unwrap(), (2, 3, 1));
        let info = decode_info(&bytes, 6).unwrap();
        assert_eq!((info.width, info.height, info.bit_depth), (2, 3, 8));
        assert!(matches!(decode_info(&bytes, 5), Err(Error::TooLarge { width: 2, height: 3 })));
        assert!(matches!(header(&bytes, 5), Err(Error::TooLarge { width: 2, height: 3 })));
        assert!(header(&bytes[..8], 6).is_err());
    }
}
