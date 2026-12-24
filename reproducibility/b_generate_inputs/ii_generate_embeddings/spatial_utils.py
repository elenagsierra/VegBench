"""Native-resolution center crops shared by imagery encoders."""


def center_crop(image, size=224):
    """Crop the last two dimensions without resizing or padding."""
    height, width = image.shape[-2:]
    if size < 1 or height < size or width < size:
        raise ValueError(f'Cannot center-crop {height}x{width} to {size}x{size}')
    top, left = (height - size) // 2, (width - size) // 2
    return image[..., top:top + size, left:left + size]
