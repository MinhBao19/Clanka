"""Regression checks for high-contrast, non-colour-only thesis plots."""
import unittest

from evaluation.plot_style import (
    STAGE_COLOURS, STAGE_LINESTYLES, STAGE_MARKERS,
    contrast_on_white, line_style, bar_style,
)


class TestPlotAccessibility(unittest.TestCase):
    def test_all_stage_colours_exceed_wcag_aa_text_contrast(self):
        for stage, colour in STAGE_COLOURS.items():
            with self.subTest(stage=stage):
                self.assertGreaterEqual(contrast_on_white(colour), 4.5)

    def test_palette_excludes_green(self):
        # Green/blue combinations are intentionally avoided in this thesis palette.
        from matplotlib.colors import to_rgb
        for stage, colour in STAGE_COLOURS.items():
            r, g, b = to_rgb(colour)
            with self.subTest(stage=stage):
                # For this deliberately selected palette, no hue is green-dominant.
                self.assertFalse(g > r * 1.2 and g > b * 1.2)

    def test_stage_identification_does_not_rely_on_colour_alone(self):
        encodings = [(STAGE_LINESTYLES[k], STAGE_MARKERS[k]) for k in STAGE_COLOURS]
        self.assertEqual(len(encodings), len(set(encodings)))
        for stage in STAGE_COLOURS:
            self.assertGreaterEqual(line_style(stage, 100)['linewidth'], 1.8)

    def test_bars_use_distinct_hatches(self):
        self.assertEqual(len({bar_style(i)['hatch'] for i in range(5)}), 5)


if __name__ == '__main__':
    unittest.main()
