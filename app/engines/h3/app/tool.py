import sys
from installation_ui import configure as configure_storage
configure_storage()
import json
import random
from pathlib import Path

from cytools_core import CyToolError, Runtime, load_manifest
from cytools_core.transports.cli import run_cli

APP = Path(__file__).resolve().parent
ROOT = APP.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from h3tool import connection, film, generation, license_gate, media, scene, workflow  # noqa: E402
from h3tool.bridge_client import BridgeError  # noqa: E402
from h3_bridge import BRIDGE_VERSION, spec  # noqa: E402

GENERATION_FILES = ['first_frame', 'last_frame', 'guides.*.file', 'references.images.*',
                    'references.videos.*.file', 'references.audios.*', 'control.video', 'control.mask',
                    'control.source_video']


def _with_seed(parameters):
    parameters = dict(parameters)
    if parameters.get('seed', -1) in (-1, None):
        parameters['seed'] = random.randrange(2 ** 31)
    return parameters


def generate_video(context, parameters):
    parameters = _with_seed(parameters)
    return generation.run(context, parameters, output_name=parameters.get('output_name') or 'h3')


def run_workflow(context, parameters):
    try:
        return workflow.run(context, parameters)
    except workflow.WorkflowError as exc:
        raise CyToolError('InvalidParameters', str(exc)) from None


def generate_from_unreal_scene(context, parameters):
    try:
        return scene.run(context, parameters)
    except workflow.WorkflowError as exc:
        raise CyToolError('InvalidParameters', str(exc)) from None


def interpret_unreal_scene(context, parameters):
    return scene.interpret_operation(context, parameters)


def edit_scene_prompt(context, parameters):
    data = scene.save_prompt(parameters['scene'], parameters['shot'], parameters['prompt'])
    return {'shots': data['shots']}


def list_llm_providers(context, parameters):
    from h3tool import llm, llm_settings
    registry = llm.registry()
    providers = registry.descriptors()
    if parameters.get('detect'):
        found = {row['id']: row for row in (registry.detect(p['id']) for p in providers)}
        for provider in providers:
            provider['detected'] = found.get(provider['id'])
    for provider in providers:
        provider['credential'] = llm.credentials.status(provider['id']) if provider.get('requiresApiKey') else None
    return {'providers': providers, 'settings': llm_settings.load()}


def spatial_memory(context, parameters):
    from h3tool import memory
    loaded, _ = scene.load(parameters['scene'])
    store = memory.Memory.for_scene(loaded)
    action = parameters.get('action', 'list')
    if action in ('pin', 'unpin', 'delete') and not parameters.get('entry'):
        raise CyToolError('InvalidParameters', f'{action} needs an entry id.')
    if action == 'pin':
        store.pin(parameters['entry'], True)
    elif action == 'unpin':
        store.pin(parameters['entry'], False)
    elif action == 'delete':
        store.delete(parameters['entry'])
    elif action == 'clear':
        store.clear(parameters.get('place', ''))
    return store.summary()


def validate_request(context, parameters):
    parameters = _with_seed(parameters)
    request = generation.build_request(parameters)
    try:
        normalized = spec.normalize(request, image_size=lambda f: media.image_size(f))
    except spec.RequestError as exc:
        raise CyToolError('InvalidParameters', str(exc)) from None
    except OSError as exc:
        raise CyToolError('InvalidParameters', f'Cannot read an input image: {exc}') from None
    warnings = []
    for file in spec.request_files(normalized):
        if not Path(file).is_file():
            warnings.append(f'{file} does not exist.')
    if not license_gate.confirmed():
        warnings.append('The MiniMax H3 licence is not confirmed in the application yet; generation will be refused.')
    bridge = None
    if parameters.get('check_bridge', True):
        try:
            name, client = generation.client_for(parameters.get('connection', ''))
            placeholder = {f: f'cytools/{"0" * 64}{Path(f).suffix.lower()}' for f in spec.request_files(normalized)}
            health = client.health()
            bridge = {'connection': name, 'gpus': health.get('gpus'), 'profile': health.get('profile', {}).get('name')}
            if not placeholder:
                checked = client.validate(normalized)
                bridge.update(missing=checked['missing'], models=checked['models'],
                              estimatedSeconds=checked['estimatedSeconds'])
            else:
                from h3_bridge import graph
                _, info = graph.build(spec.replace_files(normalized, placeholder), health['profile'])
                models = client.models()
                states = {row['path']: row['state'] for row in models['files']}
                bridge.update(models=info['files'], missing=[p for p in sorted(set(info['files'].values()))
                                                             if states.get(p) not in ('installed', 'unverified')],
                              estimatedSeconds=spec.estimate_seconds(normalized, (health.get('gpus') or [{}])[0].get('name', '')))
            if bridge.get('missing'):
                warnings.append('Missing on the GPU machine: ' + ', '.join(bridge['missing']))
        except CyToolError as exc:
            warnings.append(exc.message)
        except BridgeError as exc:
            warnings.append(str(exc))
    return {'request': normalized, 'bridge': bridge, 'warnings': warnings}


def validate_film(context, parameters):
    _, summary = film.check(parameters)
    warnings = []
    if not license_gate.confirmed():
        warnings.append('The MiniMax H3 licence is not confirmed in the application yet; generation will be refused.')
    for segment in summary['segments']:
        if segment['frames'] / spec.FPS > spec.MAX_DURATION + 0.05:
            warnings.append(f'Segment {segment["number"]} lasts {segment["frames"] / spec.FPS:.1f} s, beyond the '
                            f'{spec.MAX_DURATION:.0f} s H3 was trained on.')
    return dict(summary, warnings=warnings)


def generate_film(context, parameters):
    parameters = dict(parameters)
    if parameters.get('seed', -1) in (-1, None):
        parameters['seed'] = random.randrange(2 ** 31)
    return film.run(context, parameters, output_name=parameters.get('output_name') or 'film')


def extract_frame(context, parameters):
    target = context.path('outputs/frame.png')
    try:
        media.extract_frame(parameters['video'], target, time_seconds=parameters.get('time'),
                            frame=parameters.get('frame'), cancelled=context.cancellation.event.is_set)
    except media.MediaError as exc:
        context.cancellation.check()
        raise CyToolError('InvalidParameters', str(exc)) from None
    return {'image': str(target)}


def concat_videos(context, parameters):
    target = context.path('outputs/joined.mp4')
    try:
        media.concat(parameters['videos'], target, parameters.get('transition', 'cut'),
                     float(parameters.get('crossfade', 0.5)), cancelled=context.cancellation.event.is_set)
    except media.MediaError as exc:
        context.cancellation.check()
        raise CyToolError('InvalidParameters', str(exc)) from None
    return {'video': str(target), 'duration': media.probe(target)['duration']}


def bridge_status(context, parameters):
    name, client = generation.client_for(parameters.get('connection', ''))
    try:
        return {'connection': name, 'url': client.url, 'health': client.health(), 'models': client.models()}
    except BridgeError as exc:
        raise generation._bridge_error(exc) from None


def list_workflows(context, parameters):
    return {'workflows': workflow.library()}


def inspect_environment(context, parameters):
    import platform
    try:
        ffmpeg = media.ffmpeg()
    except Exception as exc:  # reported, not raised: this is a diagnostic
        ffmpeg = f'unavailable: {exc}'
    return {'tool': load_manifest(APP / 'CyTool.json')['version'], 'bridgeProtocol': BRIDGE_VERSION,
            'python': platform.python_version(), 'platform': platform.platform(), 'ffmpeg': ffmpeg,
            'license': license_gate.state(), 'connections': connection.describe(),
            'workflows': len(workflow.library())}


def _estimate(parameters, backend, model):
    return {'ramBytes': 768 * 1024 ** 2, 'diskBytes': 3 * 1024 ** 3}


def create_runtime(data_dir, **options):
    runtime = Runtime(load_manifest(APP / 'CyTool.json'), data_dir, **options)
    runtime.configure_inputs(ROOT / 'data/inputs', fields={
        'generate_video': GENERATION_FILES, 'validate_request': GENERATION_FILES,
        'extract_frame': ['video'], 'concat_videos': ['videos.*']})
    runtime.register('generate_video', generate_video, estimate=_estimate)
    runtime.register('run_workflow', run_workflow, estimate=_estimate)
    runtime.register('generate_from_unreal_scene', generate_from_unreal_scene, estimate=_estimate)
    runtime.register('validate_request', validate_request)
    runtime.register('generate_film', generate_film, estimate=_estimate)
    runtime.register('validate_film', validate_film)
    runtime.register('interpret_unreal_scene', interpret_unreal_scene)
    runtime.register('edit_scene_prompt', edit_scene_prompt)
    runtime.register('list_llm_providers', list_llm_providers)
    runtime.register('spatial_memory', spatial_memory)
    runtime.register('extract_frame', extract_frame)
    runtime.register('concat_videos', concat_videos)
    runtime.register('bridge_status', bridge_status)
    runtime.register('list_workflows', list_workflows)
    runtime.register('inspect_environment', inspect_environment)
    from cytools_core.shared_installation import register_operations
    register_operations(runtime, ROOT)
    return runtime


def connect_command(argv):
    """`tool.py connect [--name NAME]` reads the cyh3:... string from stdin (never from argv)."""
    import argparse
    import getpass
    parser = argparse.ArgumentParser(prog='tool.py connect')
    parser.add_argument('--name', default='colab')
    parser.add_argument('--check', action='store_true', help='call the bridge after saving')
    args = parser.parse_args(argv)
    text = sys.stdin.readline() if not sys.stdin.isatty() else getpass.getpass('Connection string (hidden): ')
    try:
        url, token = connection.parse(text)
        connection.save(args.name, url, token)
    except connection.ConnectionError_ as exc:
        print(json.dumps({'error': str(exc)}), file=sys.stderr)
        return 1
    result = {'saved': args.name, 'url': url, 'secretStore': connection.secret_store()}
    if args.check:
        from h3tool.bridge_client import BridgeClient
        try:
            health = BridgeClient(url, token).health()
            result['bridge'] = {'version': health['bridgeVersion'], 'gpus': health['gpus'],
                                'profile': health['profile']['name']}
        except BridgeError as exc:
            result['bridgeError'] = str(exc)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    argv = sys.argv[1:]
    if argv[:1] == ['connect']:
        raise SystemExit(connect_command(argv[1:]))
    if '--data-dir' not in argv:
        argv = ['--data-dir', str(ROOT / 'data/jobs'), *argv]
    raise SystemExit(run_cli(create_runtime, argv))
