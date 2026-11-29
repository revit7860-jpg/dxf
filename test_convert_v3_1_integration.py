"""Tests d'intégration de la conversion image -> DXF."""
from pathlib import Path
import tempfile
import unittest

import cv2
import ezdxf
import numpy as np

import convert_v3_1


class ConvertV31IntegrationTests(unittest.TestCase):
    def test_complete_plan_conversion_writes_valid_dxf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "synthetic_plan.png"
            dxf_path = root / "converted.dxf"

            # Dessin technique minimal : silhouette rectangulaire et couture/trait
            # intérieur. Le fond blanc permet au pipeline de créer son masque.
            image = np.full((240, 320, 3), 255, dtype=np.uint8)
            cv2.rectangle(image, (35, 30), (285, 205), (0, 0, 0), 5)
            cv2.line(image, (80, 115), (240, 115), (0, 0, 0), 3)
            self.assertTrue(cv2.imwrite(str(image_path), image))

            convert_v3_1.run([
                str(image_path),
                str(dxf_path),
                "--mode", "plan",
                "--preset", "draft",
                "--width-cm", "100",
                "--name", "TEST_SOFA",
                "--no-subpixel",
            ])

            self.assertTrue(dxf_path.is_file(), "Le DXF n'a pas été créé")
            self.assertGreater(dxf_path.stat().st_size, 0, "Le DXF est vide")

            doc = ezdxf.readfile(dxf_path)
            self.assertEqual(doc.units, ezdxf.units.CM)
            self.assertTrue(doc.layers.has_entry("TEST_SOFA"))
            self.assertTrue(doc.layers.has_entry("ASSISE"))
            self.assertTrue(doc.layers.has_entry("DETAIL"))
            self.assertTrue(doc.layers.has_entry("COTATION"))
            self.assertTrue(doc.layers.has_entry("TEXTE"))

            modelspace = doc.modelspace()
            inserts = list(modelspace.query("INSERT"))
            dimensions = list(modelspace.query("DIMENSION"))
            texts = list(modelspace.query("TEXT"))
            self.assertEqual(len(inserts), 1, "Le bloc principal doit être inséré")
            self.assertGreaterEqual(len(dimensions), 2, "Les deux cotes doivent être écrites")
            self.assertEqual(len(texts), 1, "L'étiquette du dessin doit être écrite")
            self.assertEqual(inserts[0].dxf.name, "TEST_SOFA")

            block = doc.blocks.get("TEST_SOFA")
            outlines = [entity for entity in block.query("LWPOLYLINE")
                        if entity.dxf.layer == "TEST_SOFA"]
            self.assertEqual(len(outlines), 1, "Le contour extérieur doit être dans le bloc")
            self.assertTrue(outlines[0].closed, "Le contour extérieur doit être fermé")
            self.assertGreaterEqual(len(outlines[0]), 4)

            # Le trait intérieur synthétique doit être conservé comme détail DXF.
            detail_entities = [entity for entity in block
                               if entity.dxf.layer == "DETAIL"]
            self.assertTrue(detail_entities, "Le trait intérieur n'a pas été exporté")


if __name__ == "__main__":
    unittest.main()
