"""Apply material-separated original DAE geometry to the current Baxter MJCF."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json, copy, shutil

rootdir = Path(__file__).resolve().parents[1]
assetdir = rootdir / 'assets/robots/baxter'
path = assetdir / 'baxter.xml'
backup = assetdir / 'baxter.pre_visual.xml'
manifest = json.loads((assetdir/'meshes/visual/manifest.json').read_text())
tree = ET.parse(path)
root = tree.getroot()
assets = root.find('asset')
if any(m.get('name','').startswith('baxter_visual_') for m in assets.findall('mesh')):
    raise SystemExit('Visual update already installed; no changes made.')
links = {}
for relative in ('baxter_description/urdf/baxter_base/baxter_base.urdf.xacro', 'baxter_description/urdf/pedestal/pedestal.xacro'):
    links.update({l.get('name'):l for l in ET.parse(assetdir/'source'/relative).getroot().findall('link')})
added = set()
count = 0
for body in root.find('worldbody').iter('body'):
    name = body.get('name')
    if name not in links: continue
    for i, visual in enumerate(links[name].findall('visual')):
        geom = next((g for g in body.findall('geom') if g.get('name') == f'{name}_visual_{i}'), None)
        if geom is None: raise RuntimeError(f'Missing original visual {name}/{i}')
        if geom.get('contype') != '0' or geom.get('conaffinity') != '0' or geom.get('mass') != '0':
            raise RuntimeError(f'Unexpected visual physics settings: {geom.attrib}')
        mesh = visual.find('geometry/mesh')
        if mesh is None:
            color = visual.find('material/color')
            if color is not None: geom.set('rgba', color.get('rgba'))
            continue
        stem = Path(mesh.get('filename')).stem
        if mesh.get('scale','1 1 1').split() != ['1','1','1']: raise RuntimeError('Unexpected mesh scale')
        parts = manifest[stem]
        index = list(body).index(geom)
        body.remove(geom)
        for j, part in enumerate(parts):
            mn = 'baxter_visual_' + part['name']
            if mn not in added:
                file = 'visual/' + part['name'] + '.obj'
                if not (assetdir/'meshes'/file).is_file(): raise RuntimeError(file)
                ET.SubElement(assets,'mesh',name=mn,file=file)
                added.add(mn)
            new = copy.deepcopy(geom)
            new.set('name',geom.get('name') if j==0 else geom.get('name')+f'_part{j}')
            new.set('mesh',mn)
            new.set('rgba',part['rgba'])
            body.insert(index+j,new)
            count += 1
if not count: raise RuntimeError('No visuals replaced')
if backup.exists(): raise RuntimeError(f'Backup already exists: {backup}; inspect before retrying')
shutil.copy2(path,backup)
ET.indent(tree,space='  ')
tmp = path.with_suffix('.xml.tmp')
tree.write(tmp,encoding='unicode')
tmp.replace(path)
print(f'Installed {count} visual geoms using {len(added)} material meshes. Backup: {backup}')
