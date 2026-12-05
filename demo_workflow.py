"""Record human demonstration, interpret it, submit to existing Clanka planner."""
import argparse
import base64
import json
import os
from pathlib import Path
import time
import uuid
from urllib.request import Request, urlopen, build_opener
from reasoning._http import NoRedirect, post_json

ROOT = Path(__file__).resolve().parent / 'recordings' / 'demonstrations'
MARKER = ROOT / 'active.json'


def api(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(f'http://127.0.0.1:{port}{path}', data=data,
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def start():
    ROOT.mkdir(parents=True, exist_ok=True)
    session = uuid.uuid4().hex
    folder = ROOT / session
    folder.mkdir()
    with MARKER.open('x') as out:
        json.dump({'id': session, 'start': time.time()}, out)
    print(folder)


def stop():
    meta = json.loads(MARKER.read_text())
    MARKER.unlink()
    folder = ROOT / meta['id']
    meta['stop'] = time.time()
    (folder / 'metadata.json').write_text(json.dumps(meta, indent=2))
    print(folder)


def interpret(folder, scene):
    meta = json.loads((folder / 'metadata.json').read_text())
    rows = [json.loads(line) for line in (folder / 'poses.jsonl').read_text().splitlines() if line.strip()]
    rows = [r for r in rows if meta['start'] <= r['timestamp'] <= meta['stop']]
    if len(rows) < 3:
        raise ValueError('Too few captured frames; check demonstration perception process.')
    if len(rows) > 32:
        rows = [rows[round(i*(len(rows)-1)/31)] for i in range(32)]
    content = [{'type':'input_text','text': 'Interpret this chronological human demonstration as a tabletop command. Use only objects in this robot scene: '+json.dumps(scene)+'. Supported tasks: place, drop, pour, wave, mix, relative move, reach, tilt, press. Preserve action order using then. Do not invent objects or actions. If uncertain return UNSUPPORTED. Return only the command, max 500 characters.'}]
    for row in rows:
        content.append({'type':'input_text','text':f"Time {row['timestamp']-meta['start']:.2f} seconds"})
        encoded = base64.b64encode((folder / row['image']).read_bytes()).decode()
        content.append({'type':'input_image','image_url':'data:image/jpeg;base64,'+encoded})
    key = os.environ.get('OPENAI_API_KEY','')
    if not key:
        raise ValueError('Set OPENAI_API_KEY or use --command for manual interpretation.')
    result = post_json(build_opener(NoRedirect()), 'https://api.openai.com/v1/responses',
        {'model':os.getenv('CLANKA_VISION_MODEL','gpt-5.4-mini'), 'input':[{'role':'user','content':content}]},
        api_key=key, timeout=120, provider='OpenAI', error_type=RuntimeError)
    command = ' '.join(c['text'] for item in result.get('output',[]) for c in item.get('content',[]) if c.get('type')=='output_text').strip()
    if not command or len(command)>500 or 'UNSUPPORTED' in command.upper():
        raise ValueError('Demonstration not confidently interpreted.')
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['start','stop','plan'])
    p.add_argument('--episode', type=Path)
    p.add_argument('--command')
    p.add_argument('--port', type=int, default=8775)
    p.add_argument('--mode', choices=['offline','openai','jev'], default='offline')
    p.add_argument('--hardware', action='store_true')
    a = p.parse_args()
    if a.action == 'start':
        return start()
    if a.action == 'stop':
        return stop()
    if MARKER.exists():
        raise ValueError('Stop demonstration before planning.')
    folder = a.episode or max((f.parent for f in ROOT.glob('*/metadata.json')), key=lambda f: (f/'metadata.json').stat().st_mtime)
    state = api(a.port, '/api/state')
    if state.get('running'):
        raise ValueError('Controller is busy.')
    command = a.command or interpret(folder, state['scene'])
    print('Interpreted command:', command)
    (folder/'command.txt').write_text(command+'\n')
    if input('Submit to existing planner? [y/N] ').lower() != 'y':
        return
    result = api(a.port, '/api/hardware/preview' if a.hardware else '/api/run',
                 {'revision':state['revision'], 'command':command, 'mode':a.mode})
    (folder/'planner_response.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result.get('event',result), indent=2))
    if a.hardware:
        print('Review preview in Clanka UI and confirm execution there. No hardware execution sent.')


if __name__ == '__main__':
    main()
