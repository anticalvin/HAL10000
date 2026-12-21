"""Check HAL's pinned inference contract and compare real native PNGs, not previews.

This tool is deliberately offline. Run evidence (such as seed and timing) is
operator-supplied, whereas dimensions and pixel statistics are read from PNGs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

REVISION = '1ddd730293a25d47a4393a372c21c18f00c16dfa'
NATIVE = (512, 512)
CHECKLIST = ('subject_count', 'relative_position', 'requested_traits')
RATINGS = {'pass', 'fail', 'unclear', 'not_applicable'}
BENCHMARK = Path(__file__).with_name('image_benchmark.json')


def audit_contract(html_path, manifest_path):
    data = json.loads(Path(manifest_path).read_text())
    if (data.get('format'), data.get('modelId')) != ('sdxs-webgpu-v1', 'IDKiro/sdxs-512-dreamshaper'):
        raise ValueError('Not the pinned NanoDiffuser export manifest.')
    source = Path(html_path).read_text()
    snippet = source[source.index('async function diffusion('):]
    scheduler = data['scheduler']
    sample, output = map(float, re.search(
        r'latent=Float32Array\.from\(noise,\(x,i\)=>([0-9.]+)\*x([+-][0-9.]+)\*', snippet
    ).groups())
    ts = float(re.search(r'/time/i\.test\(n\)\?new ort\.Tensor\(\'float32\',Float32Array\.of\(([0-9.]+)\)', snippet)[1])
    values = {
        'fixed_revision': f'/resolve/{REVISION}/' in snippet,
        'clip_int32_77': data['maxPromptTokens'] == 77 and all(x in snippet for x in [
            "padding:'max_length',max_length:77,truncation:true", "new ort.Tensor('int32',ids,[1,77])",
        ]),
        'latent_shape': data['latentShape'] == [1,4,64,64] and 'fp16(noise,[1,4,64,64])' in snippet,
        'one_unet_call': snippet.count("await run('unet_mixed_q4q8.onnx'") == 1,
        'exported_deis': (ts, sample, output, scheduler['initNoiseSigma'], scheduler['modelInputScale']) ==
                         (scheduler['timestep'], scheduler['sampleCoefficient'], scheduler['outputCoefficient'], 1, 1),
        'native_size': [data['width'], data['height']] == list(NATIVE) and 'canvas.width=canvas.height=512' in snippet,
        'decoder_names_match': all(name in snippet for name in data['models'].values()),
        'js_clamps_decoder_to_unit_range': '255*Math.max(0,Math.min(1,' in snippet,
    }
    if not all(values.values()):
        raise ValueError('HAL and manifest disagree: ' + ', '.join(k for k, v in values.items() if not v))
    return {'revision': REVISION, 'checks': values, 'scheduler': scheduler,
            'verification': 'Static contract only; no neural inference measured.'}


def png_record(path):
    try:
        from PIL import Image, ImageStat
    except ImportError as error:
        raise ValueError('PNG comparison requires Pillow (python -m pip install Pillow).') from error
    path = Path(path)
    with Image.open(path) as p:
        if p.format != 'PNG' or p.size != NATIVE:
            raise ValueError(f'{path.name}: expected native 512 × 512 PNG, got {p.format} {p.size}.')
        if p.mode not in ['RGB','RGBA'] or ('A' in p.getbands() and p.getchannel('A').getextrema()[0] < 255):
            raise ValueError(f'{path.name}: non-opaque PNG; use the native generated image.')
        im = p.convert('RGB')
        pixels = im.tobytes()
        lg = im.convert('L')
        lum = lg.tobytes()
        bins = lg.histogram()
        st = ImageStat.Stat(lg)
    line = NATIVE[0]
    neighbor_count = len(lum) - line
    edge = (sum(abs(lum[i]-lum[i+1]) for i in range(len(lum)-1) if (i+1)%line)
            + sum(abs(a-b) for a,b in zip(lum,lum[line:]))) / (neighbor_count*2)
    info = {'path': path.name, 'dimensions': list(NATIVE), 'png_bytes': path.stat().st_size,
            'pixel_sha256': hashlib.sha256(pixels).hexdigest(), 'luma_mean': round(st.mean[0], 4),
            'luma_standard_deviation': round(st.stddev[0], 4), 'neighbor_edge_luma': round(edge, 4),
            'near_black_fraction': round(sum(bins[:3])/len(lum), 6),
            'near_white_fraction': round(sum(bins[253:])/len(lum), 6)}
    return info, pixels


def run_record(item, root, expected_seed, fixture):
    if item.get('seed') != expected_seed or item.get('revision') != REVISION:
        raise ValueError('Both records must declare the exact NanoDiffuser revision and paired seed.')
    if item.get('steps') != 1 or item.get('cfg') != 0:
        raise ValueError('Pinned runs use one step and CFG off.')
    accepted = {'fixture'} if fixture else {'webgpu', 'onnxruntime-cpu'}
    if item.get('backend') not in accepted or item.get('stage') != 'native_512':
        raise ValueError('Pair accepts native pinned inference PNGs only; fixtures require --fixture.')
    if not all(isinstance(item.get(k), str) and item[k].strip() for k in ['png', 'device', 'runtime', 'input_text']):
        raise ValueError('Record the PNG path, exact model-input text, device and runtime.')
    for k in ['latency_ms', 'peak_memory_mib', 'tokens']:
        if k in item and (type(item[k]) not in [int, float] or not math.isfinite(item[k]) or item[k] < 0):
            raise ValueError(f'Invalid {k}.')
    if 'peak_memory_mib' in item and not item.get('memory_method'):
        raise ValueError('A peak-memory number needs its measurement method, not a browser memory hint.')
    if item.get('model_weight_bytes') is not None and item['model_weight_bytes'] != 400453031:
        raise ValueError('Weight byte count does not match the eight pinned HAL assets.')
    info, pixels = png_record(root / item['png'])
    meta = {key: item[key] for key in ['seed','revision','backend','stage','steps','cfg','runtime','device','input_text',
                                     'postprocess','cache_state','latency_ms','peak_memory_mib','memory_method',
                                     'tokens','model_weight_bytes'] if key in item}
    return {'run': meta, 'png': info}, pixels


def review_record(review):
    if review is None:
        return {'status':'Not reviewed; pixel metrics do not measure quality or prompt fidelity.'}
    for side in ['baseline','candidate']:
        checks = review.get(side, {})
        if any(checks.get(k) not in RATINGS for k in CHECKLIST) or type(checks.get('details')) is not int or not 0 <= checks['details'] <= 3:
            raise ValueError(f'{side}: score count, position, requested traits and visible details (0–3).')
    return {'status':'Human review supplied; not an automatic quality release gate.',
            'baseline':review['baseline'],'candidate':review['candidate']}


def pair(manifest_path, fixture=False):
    src = Path(manifest_path)
    pair = json.loads(src.read_text())
    cases = json.loads(BENCHMARK.read_text())
    case = next((c for c in cases['cases'] if c['id'] == pair.get('case')), None)
    if case is None:
        raise ValueError('Use a case ID from research/image_benchmark.json.')
    seed = pair.get('seed')
    if type(seed) is not int or not 0 <= seed <= 0xffffffff:
        raise ValueError('Pair needs a UINT32 seed.')
    axis = pair.get('axis')
    if axis not in ['prompt', 'postprocess', 'repeat']:
        raise ValueError('Specify one changed axis: prompt, postprocess, or repeat.')
    base, a = run_record(pair['baseline'], src.parent, seed, fixture)
    test, b = run_record(pair['candidate'], src.parent, seed, fixture)
    r1,r2 = base['run'],test['run']
    if any(r1.get(k) != r2.get(k) for k in ('backend','device','runtime','cache_state')):
        raise ValueError('Compare the same runtime, device, provider and cache state within a pair.')
    if axis != 'prompt' and r1['input_text'] != r2['input_text']:
        raise ValueError('A non-prompt pair must retain identical input text.')
    if axis == 'prompt' and r1['input_text'] == r2['input_text']:
        raise ValueError('The prompt axis needs different input text; use repeat otherwise.')
    if axis != 'postprocess' and r1.get('postprocess') != r2.get('postprocess'):
        raise ValueError('A non-postprocess pair must retain identical finishing.')
    diffs = [abs(x-y) for x,y in zip(a,b)]
    report = {'schema':'hal-nanodiffuser-native-pair/1','fixture':fixture,'case':case,'seed':seed,
              'predeclared_seed':seed in cases['seeds'],'axis':axis,'metadata_status':'Operator recorded, not embedded proof of inference.',
              'baseline':base,'candidate':test,'pixels':{
                  'identical':a==b, 'changed_fraction':round(sum(any(diffs[i:i+3]) for i in range(0,len(diffs),3))/len(a)*3,6),
                  'rms_channel_delta':round(math.sqrt(statistics.fmean(v*v for v in diffs)),4),
              },'review':review_record(pair.get('review'))}
    if 'latency_ms' in r1 and 'latency_ms' in r2:
        report['latency_delta_ms'] = round(r2['latency_ms'] - r1['latency_ms'], 4)
    if 'peak_memory_mib' in r1 and 'peak_memory_mib' in r2:
        report['memory_comparable'] = r1['memory_method'] == r2['memory_method']
        if report['memory_comparable']:
            report['peak_memory_delta_mib'] = round(r2['peak_memory_mib'] - r1['peak_memory_mib'], 4)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    contract = commands.add_parser('contract')
    contract.add_argument('html', type=Path)
    contract.add_argument('manifest', type=Path)
    comparison = commands.add_parser('pair')
    comparison.add_argument('record', type=Path)
    comparison.add_argument('--fixture', action='store_true', help='Explicitly mark synthetic proof fixtures, never actual generation.')
    a = cli.parse_args()
    try:
        report = audit_contract(a.html,a.manifest) if a.command=='contract' else pair(a.record,a.fixture)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
        cli.error(str(error))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
