#!/usr/bin/env python3
"""Adapt pinned AWS Small House assets to Fortress without changing its layout."""
import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'https://github.com/aws-robotics/aws-robomaker-small-house-world.git'
COMMIT = 'ff9631ca6d1db9c1ba656498151464b5ab74aafe'
ASSETS = ROOT / 'assets/aws_small_house'
OUTPUT = ROOT / '.runtime/small_house_people.world'
# Scene placement only. These coordinates are never supplied to perception/planning.
PEOPLE = [(0., 2.5, 0.), (6., -3., 1.2), (-6., -3., .5),
          (-8., 0., -.5), (3., 1.5, 2.4), (8., 2.5, 3.1)]


def download():
    with tempfile.TemporaryDirectory(prefix='thermalnav_small_house_') as folder:
        repo = Path(folder)
        subprocess.run(['git', 'init', '-q', str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'fetch', '--depth', '1', UPSTREAM, COMMIT], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', '-q', '--detach', 'FETCH_HEAD'], check=True)
        ASSETS.mkdir(parents=True, exist_ok=True)
        for name in ('models', 'worlds', 'photos'):
            shutil.copytree(repo / name, ASSETS / name, dirs_exist_ok=True)
        for name in ('LICENSE', 'README.md'):
            shutil.copy2(repo / name, ASSETS / name)
        (ASSETS / 'UPSTREAM_COMMIT').write_text(COMMIT + '\n')


def adapt(assets=ASSETS, output=OUTPUT):
    if not (assets / 'UPSTREAM_COMMIT').exists() or (assets / 'UPSTREAM_COMMIT').read_text().strip() != COMMIT:
        raise RuntimeError('Small House resources missing or wrong version. Run: bash start_gazebo.sh --prepare-small-house')
    # Upstream portrait meshes climb one directory too far to reach photos.
    # Repair resource paths only, retaining the actual upstream image content.
    for dae in (assets / 'models').rglob('*.DAE'):
        text = dae.read_text()
        if '../../../../photos/' in text:
            dae.write_text(text.replace('../../../../photos/', '../../../photos/'))
    tree = ET.parse(assets / 'worlds/small_house.world')
    tree.getroot().set('version', '1.7')
    world = tree.getroot().find('world')
    # Expand Classic model:// includes so native thermal assignment reaches
    # every visual. Collision geometry, model poses, DAE materials stay intact.
    for model in world.findall('model'):
        include = model.find('include')
        if include is None:
            continue
        uri = include.findtext('uri')
        if not uri.startswith('model://'):
            raise ValueError('Unsupported include: ' + uri)
        asset = ET.parse(assets / 'models' / uri[8:] / 'model.sdf').getroot().find('model')
        for child in asset:
            if child.tag != 'static':
                model.append(copy.deepcopy(child))
        model.remove(include)
        # Upstream explicitly documents inconsistent inertias in its static
        # furniture. Fortress validates them; static geometry needs none.
        if model.findtext('static', '').strip() in ('true', '1'):
            for link in model.findall('link'):
                for inertial in link.findall('inertial'):
                    link.remove(inertial)
    for uri in world.findall('.//uri'):
        if uri.text.startswith('model://'):
            path = assets / 'models' / uri.text[8:]
            if not path.is_file():
                raise FileNotFoundError(path)
            uri.text = path.resolve().as_uri()
    for element in world.iter():
        if element.get('frame') == '':
            del element.attrib['frame']
        for meta in list(element.findall('meta')):
            element.remove(meta)  # Classic GUI layer metadata, not geometry.
    reference = ET.parse(ROOT / 'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world').getroot().find('world')
    for plugin in reference.findall('plugin'):
        world.append(copy.deepcopy(plugin))
    people = [m for m in reference.findall('model') if m.get('name', '').startswith('person_')]
    for i, (x, y, yaw) in enumerate(PEOPLE):
        person = copy.deepcopy(people[i % len(people)])
        person.set('name', f'person_{i+1}')
        person.find('pose').text = f'{x} {y} 0 0 0 {yaw}'
        world.append(person)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space='  ')
    tree.write(output, encoding='unicode', xml_declaration=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download and not (ASSETS / 'UPSTREAM_COMMIT').exists():
        download()
    print(adapt())
