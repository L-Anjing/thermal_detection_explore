"""Check Fortress adaptation preserves the downloaded scene's geometry/layout."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from prepare_small_house import ASSETS, COMMIT, adapt


@unittest.skipUnless((ASSETS / 'UPSTREAM_COMMIT').exists(), 'prepare pinned Small House assets first')
class SmallHouseTests(unittest.TestCase):
    def test_existing_layout_collision_and_materials_are_preserved(self):
        self.assertEqual((ASSETS / 'UPSTREAM_COMMIT').read_text().strip(), COMMIT)
        source = ET.parse(ASSETS / 'worlds/small_house.world').getroot().find('world')
        with tempfile.TemporaryDirectory() as folder:
            world = ET.parse(adapt(output=Path(folder) / 'scene.world')).getroot().find('world')
        self.assertFalse(world.findall('.//include'))
        models = {m.get('name'): m for m in world.findall('model')}
        self.assertEqual(len(models), len(source.findall('model')) + 6)
        for original in source.findall('model'):
            actual = models[original.get('name')]
            self.assertEqual(actual.findtext('pose'), original.findtext('pose'))
            asset = ET.parse(ASSETS / 'models' / original.findtext('include/uri')[8:] / 'model.sdf').getroot()
            for tag in ('collision', 'visual'):
                expected = copy.deepcopy(asset.findall('.//' + tag))
                got = actual.findall('.//' + tag)
                self.assertEqual(len(got), len(expected))
                for before, after in zip(expected, got):
                    before = copy.deepcopy(before.find('geometry'))
                    after = copy.deepcopy(after.find('geometry'))
                    for geometry in (before, after):
                        for uri in geometry.findall('.//uri'):
                            uri.text = Path(uri.text).name
                    for geometry in (before, after):
                        for e in geometry.iter():
                            e.text=(e.text or '').strip() or None;e.tail=None
                    self.assertEqual(ET.tostring(before), ET.tostring(after))
        for uri in world.findall('.//uri'):
            self.assertTrue(uri.text.startswith('file://'))
            self.assertTrue(Path(uri.text[7:]).is_file())
            mesh=Path(uri.text[7:])
            if mesh.suffix.lower()=='.dae':
                ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
                for image in ET.parse(mesh).findall('.//c:library_images/c:image/c:init_from',ns):
                    self.assertTrue((mesh.parent/image.text).is_file(),(mesh,image.text))
        people = [m for m in models.values() if m.get('name').startswith('person_')]
        self.assertEqual(len(people), 6)
        self.assertTrue(all(m.findall('.//visual/plugin/temperature') for m in people))


if __name__ == '__main__':
    unittest.main()
