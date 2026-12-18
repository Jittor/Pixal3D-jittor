import jittor as jt


def pixel_shuffle_3d(x: jt.Var, scale_factor: int) -> jt.Var:
    """
    3D pixel shuffle.
    """
    B, C, H, W, D = x.shape
    C_ = C // (scale_factor ** 3)
    x = x.reshape(B, C_, scale_factor, scale_factor, scale_factor, H, W, D)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
    x = x.reshape(B, C_, H * scale_factor, W * scale_factor, D * scale_factor)
    return x


def patchify(x: jt.Var, patch_size: int) -> jt.Var:
    """
    Patchify a tensor (N, C, *spatial).
    """
    DIM = x.ndim - 2
    for d in range(2, DIM + 2):
        assert x.shape[d] % patch_size == 0, (
            f"Dimension {d} of input tensor must be divisible by patch size, "
            f"got {x.shape[d]} and {patch_size}"
        )
    new_shape = list(x.shape[:2])
    for d in range(2, DIM + 2):
        new_shape.extend([x.shape[d] // patch_size, patch_size])
    x = x.reshape(*new_shape)
    perm = [0, 1] + [2 * i + 3 for i in range(DIM)] + [2 * i + 2 for i in range(DIM)]
    x = x.permute(*perm)
    x = x.reshape(x.shape[0], x.shape[1] * (patch_size ** DIM), *(x.shape[-DIM:]))
    return x


def unpatchify(x: jt.Var, patch_size: int) -> jt.Var:
    """
    Unpatchify a tensor.
    """
    DIM = x.ndim - 2
    assert x.shape[1] % (patch_size ** DIM) == 0, (
        f"Second dimension of input tensor must be divisible by patch size to unpatchify, "
        f"got {x.shape[1]} and {patch_size ** DIM}"
    )
    x = x.reshape(x.shape[0], x.shape[1] // (patch_size ** DIM), *([patch_size] * DIM), *(x.shape[-DIM:]))
    perm = [0, 1]
    for i in range(DIM):
        perm.extend([2 + DIM + i, 2 + i])
    x = x.permute(*perm)
    x = x.reshape(x.shape[0], x.shape[1], *[x.shape[2 + 2 * i] * patch_size for i in range(DIM)])
    return x
