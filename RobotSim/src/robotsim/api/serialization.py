from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from robotsim.rendering import (
    BinaryArray,
    MeshAsset,
    TextureAsset,
)


def to_jsonable(value):

    if isinstance(value, Enum):

        return to_jsonable(value.value)

    if isinstance(value, BinaryArray):

        return value.to_numpy().tolist()

    if isinstance(value, np.ndarray):

        return value.tolist()

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(value, Path):

        return str(value)

    if is_dataclass(value):

        return {

            field.name: to_jsonable(
                getattr(value, field.name)
            )

            for field in fields(value)

            if not field.name.startswith("_")
        }

    if isinstance(value, Mapping):

        return {

            str(key): to_jsonable(item)

            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            to_jsonable(item)
            for item in value
        ]

    if isinstance(value, bytes):

        raise TypeError(
            "Binary data must use a binary endpoint"
        )

    return value


def describe_array(
    array: BinaryArray,
) -> dict:

    return {

        "dtype": array.dtype,

        "shape": list(array.shape),

        "byte_count": array.byte_count,
    }


def get_asset_arrays(
    asset: MeshAsset | TextureAsset,
) -> dict[str, BinaryArray]:

    if isinstance(asset, MeshAsset):

        return {

            "vertices": asset.vertices,

            "faces": asset.faces,

            "normals": asset.normals,

            "normal_indices": asset.normal_indices,

            "texcoords": asset.texcoords,

            "texcoord_indices": asset.texcoord_indices,
        }

    if isinstance(asset, TextureAsset):

        return {
            "pixels": asset.pixels
        }

    raise TypeError(
        "Unsupported rendering asset"
    )


def describe_asset(
    asset: MeshAsset | TextureAsset,
    content_hash: str,
) -> dict:

    arrays = get_asset_arrays(asset)

    result = {

        "type": asset.type.value,

        "content_hash": content_hash,

        "byte_count": asset.byte_count,

        "arrays": {

            name: describe_array(array)

            for name, array in arrays.items()
        },
    }

    if isinstance(asset, MeshAsset):

        result.update({

            "vertex_count": asset.vertex_count,

            "face_count": asset.face_count,

            "normal_count": asset.normal_count,

            "texcoord_count": asset.texcoord_count,
        })

    elif isinstance(asset, TextureAsset):

        result.update({

            "width": asset.width,

            "height": asset.height,

            "channels": asset.channels,

            "texture_type": asset.texture_type,

            "colourspace": asset.colourspace,
        })

    return result
