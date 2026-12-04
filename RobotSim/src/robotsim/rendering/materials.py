from dataclasses import dataclass
from math import sqrt

from .metadata import (
    Colour,
    GeometryInfo,
    RenderingMetadata,
)


@dataclass(frozen=True, slots=True)
class ResolvedMaterial:

    rgba: Colour

    metallic: float
    roughness: float

    emission: float
    specular: float

    texture_ids: tuple[int | None, ...]

    texture_repeat: tuple[float, float]

    texture_uniform: bool

    @property
    def transparent(self) -> bool:

        return self.rgba[3] < 1.0

    @property
    def opacity(self) -> float:

        return self.rgba[3]


def clamp01(value: float) -> float:

    return max(
        0.0,
        min(1.0, float(value)),
    )


def resolve_material(
    geometry: GeometryInfo,
    metadata: RenderingMetadata,
) -> ResolvedMaterial:

    if geometry.material_id is None:

        return ResolvedMaterial(

            rgba=geometry.rgba,

            metallic=0.0,

            roughness=0.7,

            emission=0.0,

            specular=0.5,

            texture_ids=(),

            texture_repeat=(1.0, 1.0),

            texture_uniform=False,
        )

    material = metadata.get_material(
        geometry.material_id
    )

    default_geometry_rgba = (
        0.5,
        0.5,
        0.5,
        1.0,
    )

    rgba = (

        material.rgba

        if geometry.rgba == default_geometry_rgba

        else geometry.rgba
    )

    metallic = (

        clamp01(material.metallic)

        if material.metallic >= 0.0

        else 0.0
    )

    if material.roughness >= 0.0:

        roughness = clamp01(
            material.roughness
        )

    else:

        # Approximate conversion from legacy
        # shininess to a PBR roughness parameter.

        exponent = (
            clamp01(material.shininess)
            * 128.0
        )

        roughness = clamp01(
            sqrt(
                2.0 / (exponent + 2.0)
            )
        )

    return ResolvedMaterial(

        rgba=tuple(
            clamp01(value)
            for value in rgba
        ),

        metallic=metallic,

        roughness=roughness,

        emission=max(
            0.0,
            material.emission,
        ),

        specular=clamp01(
            material.specular
        ),

        texture_ids=material.texture_ids,

        texture_repeat=material.texture_repeat,

        texture_uniform=material.texture_uniform,
    )

