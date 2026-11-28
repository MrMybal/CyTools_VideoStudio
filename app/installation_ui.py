"""Optional ImGui storage controls. Core owns the implementation, not this UI."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
_storage = None
_draft = None
_message = ''
_cuda_path = ''
_future = None
_executor = None


def configure():
    global _message
    from cytools_core.shared_installation import InstallationStorage
    storage = InstallationStorage(ROOT)
    try: storage.apply_environment()
    except Exception as exc:
        # Keep Options available so a removed Toolkit or malformed setting can be repaired.
        _message = str(exc)
    return storage


def panel(native, tr, label):
    global _storage, _draft, _message, _cuda_path, _future, _executor
    from cytools_core.shared_installation import InstallationStorage
    if _storage is None: _storage = InstallationStorage(ROOT)
    native.separator()
    native.text(tr('Installation storage'))
    try:
        if _draft is None: _draft = _storage.configuration()
        modes = ('local','shared')
        changed, index = native.combo(label('Download cache'), modes.index(_draft['downloadMode']),
                                      [tr('Local to this Tool'),tr('Shared folder')])
        if changed: _draft['downloadMode'] = modes[index]
        _, _draft['sharedRoot'] = native.input_text(label('Shared installation folder'), _draft['sharedRoot'])
        native.text_wrapped(tr('The shared folder preference applies to this Windows/Linux user. Each Tool chooses whether to use it.'))
        if native.button(label('Save storage settings')):
            _storage.configure(download_mode=_draft['downloadMode'], shared_root=_draft['sharedRoot'])
            _message = 'Saved. Restart the Tool after current jobs finish.'
        native.text_wrapped(tr('Download cache: avoids repeated transfers. Python, PyTorch CUDA libraries and existing model installations remain local. No files are moved.'))
        native.text_wrapped(str(_storage.cache_root()))
        native.text(tr('Shared CUDA Toolkit'))
        native.text_wrapped(tr('Register an installed Toolkit to reuse its compiler. Select a version compatible with the engine. This does not replace the NVIDIA driver or PyTorch libraries.'))
        _, _cuda_path = native.input_text(label('CUDA Toolkit directory'), _cuda_path)
        native.begin_disabled(_future is not None)
        if native.button(label('Verify and register CUDA Toolkit')):
            if _executor is None: _executor = ThreadPoolExecutor(max_workers=1)
            _future = _executor.submit(_storage.register_cuda, _cuda_path)
        native.end_disabled()
        native.same_line()
        if native.button(label('Official CUDA downloads')):
            import webbrowser
            webbrowser.open('https://developer.nvidia.com/cuda-downloads')
        if _future is not None and _future.done():
            try:
                record = _future.result()
                _message = tr('Registered CUDA Toolkit')+' '+record['version']
            except Exception as exc: _message = str(exc)
            _future = None
        status = _storage.status()
        components = status['components']
        keys = ['']+[item['key'] for item in components]
        labels = [tr('Use engine defaults')]+[item['version']+' — '+item['path'] for item in components]
        selected = status['cudaComponent']
        if selected and selected not in keys:
            keys.append(selected); labels.append(tr('Selected CUDA Toolkit is unavailable'))
        changed, index = native.combo(label('CUDA Toolkit for this Tool'), keys.index(selected) if selected in keys else 0, labels)
        if changed:
            _storage.select_cuda(keys[index]); _message = 'Saved. Restart the Tool after current jobs finish.'
        native.text_wrapped(tr('Gated models still require your own account and license acceptance. Use the model installation tab; credentials never enter this shared folder.'))
    except Exception as exc:
        _message = str(exc)
    if _message: native.text_wrapped(tr(_message))
    model_hub_panel(native, tr, label)


def cli():
    import argparse
    from cytools_core.shared_installation import InstallationStorage
    parser = argparse.ArgumentParser(description='CyTools local/shared installation storage')
    sub = parser.add_subparsers(dest='action',required=True)
    sub.add_parser('status')
    config = sub.add_parser('configure'); config.add_argument('--mode',choices=['local','shared'],required=True); config.add_argument('--shared-root')
    register = sub.add_parser('register-cuda'); register.add_argument('path')
    select = sub.add_parser('select-cuda'); select.add_argument('key',help='Registered key, or default')
    args = parser.parse_args(); storage = InstallationStorage(ROOT)
    try:
        if args.action == 'status': result = storage.status()
        elif args.action == 'configure': result = storage.configure(download_mode=args.mode,shared_root=args.shared_root)
        elif args.action == 'register-cuda': result = storage.register_cuda(args.path)
        else: result = storage.select_cuda('' if args.key=='default' else args.key)
        print(json.dumps(result,ensure_ascii=True)); return 0
    except Exception as exc:
        print(json.dumps({'state':'Failed','code':getattr(exc,'code',type(exc).__name__),'message':str(exc)},ensure_ascii=True)); return 1


if __name__ == '__main__': raise SystemExit(cli())


def model_hub_panel(native, tr, label):
    from engine_peer import draw_panel
    draw_panel(native, tr, label)
    from shared_models import assets
    if assets.hub is None:
        return
    sync = assets.hub.local_models
    report = sync.snapshot()
    native.separator()
    native.text(tr('Shared models'))
    message = {'Unavailable': 'Waiting for CyModelHub', 'Running': 'Synchronizing local models',
               'Completed': 'Synchronization complete', 'CompletedWithErrors': 'Synchronization complete',
               'Failed': 'Synchronization failed'}.get(report['state'])
    if message:
        native.text(tr(message))
    for key, title in (('registered', 'Models registered'), ('alreadyRegistered', 'Models already registered'),
                       ('failed', 'Models with errors')):
        if key in report:
            native.text(f'{tr(title)} · {report[key]}')
    if report.get('error'):
        native.text_wrapped(report['error']['message'])
    for model in report.get('models', []):
        if model.get('error'):
            native.text_wrapped(model['path'] + ' · ' + model['error']['message'])
    if native.button(label('Refresh shared model catalogue')):
        sync.start()


# ---- CyUI pages for the VideoStudio Options page ---------------------------------------------

def _notify(text, tone='success'):
    import cyui
    cyui.notify(text, tone)


def _wrapped(text):
    from imgui_bundle import imgui
    imgui.push_text_wrap_pos(0.0)
    imgui.text_unformatted(text)
    imgui.pop_text_wrap_pos()


def _picked(key):
    """The result of a folder picker stored in the draft, once it is ready."""
    picker = _draft.get(key) if _draft else None
    if picker is None or not picker.ready(0):
        return None
    _draft.pop(key, None)
    return picker.result() or None


def storage_page(tr, label):
    """Download cache and CUDA Toolkit selection as CyUI cards (same Core calls as panel())."""
    global _storage, _draft, _message, _cuda_path, _future, _executor
    import webbrowser
    import cyui
    from imgui_bundle import imgui
    import studio_ui as sui
    from cytools_core.shared_installation import InstallationStorage
    if _storage is None: _storage = InstallationStorage(ROOT)
    if _future is not None and _future.done():
        try:
            record = _future.result()
            _message = tr('Registered CUDA Toolkit') + ' ' + record['version']
            _notify(_message)
        except Exception as exc:
            _message = str(exc)
        _future = None
    try:
        if _draft is None: _draft = _storage.configuration()
        chosen = _picked('_shared_picker')
        if chosen: _draft['sharedRoot'] = chosen
        chosen = _picked('_cuda_picker')
        if chosen: _cuda_path = chosen
        with sui.Card('##storage', tr('Installation storage')):
            sui.wrapped_dim(tr('Download cache: avoids repeated transfers. Python, PyTorch CUDA libraries and existing model installations remain local. No files are moved.'))
            cyui.space(4.0)
            with sui.Properties('##storage-table') as shown:
                if shown:
                    sui.row(tr('Download cache'))
                    _, _draft['downloadMode'] = sui.combo_row('##mode', ('local', 'shared'), _draft['downloadMode'],
                                                              [tr('Local to this Tool'), tr('Shared folder')])
                    sui.row(tr('Shared installation folder'),
                            'The shared folder preference applies to this Windows/Linux user. Each Tool chooses whether to use it.')
                    _, _draft['sharedRoot'], picker = sui.path_input('##shared', _draft['sharedRoot'] or '', folder=True)
                    if picker is not None: _draft['_shared_picker'] = picker
                    sui.row(tr('Cache location'))
                    _wrapped(str(_storage.cache_root()))
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save storage settings'), 'primary'):
                _storage.configure(download_mode=_draft['downloadMode'], shared_root=_draft['sharedRoot'])
                _message = 'Saved. Restart the Tool after current jobs finish.'
                _notify(tr(_message))
        with sui.Card('##cuda', tr('Shared CUDA Toolkit')):
            sui.wrapped_dim(tr('Register an installed Toolkit to reuse its compiler. Select a version compatible with the engine. This does not replace the NVIDIA driver or PyTorch libraries.'))
            cyui.space(4.0)
            status = _storage.status()
            components = status['components']
            keys = [''] + [item['key'] for item in components]
            labels = [tr('Use engine defaults')] + [item['version'] + ' — ' + item['path'] for item in components]
            selected = status['cudaComponent']
            if selected and selected not in keys:
                keys.append(selected); labels.append(tr('Selected CUDA Toolkit is unavailable'))
            with sui.Properties('##cuda-table') as shown:
                if shown:
                    sui.row(tr('CUDA Toolkit for this Tool'))
                    changed, value = sui.combo_row('##cuda-select', keys, selected if selected in keys else '', labels)
                    if changed:
                        _storage.select_cuda(value)
                        _message = 'Saved. Restart the Tool after current jobs finish.'
                        _notify(tr(_message))
                    sui.row(tr('CUDA Toolkit directory'))
                    _, _cuda_path, picker = sui.path_input('##cuda-path', _cuda_path, folder=True)
                    if picker is not None: _draft['_cuda_picker'] = picker
            cyui.space(4.0)
            with cyui.scoped_disabled(_future is not None or not _cuda_path):
                if cyui.icon_text_button(cyui.icon.check, label('Verify and register CUDA Toolkit')):
                    if _executor is None: _executor = ThreadPoolExecutor(max_workers=1)
                    _future = _executor.submit(_storage.register_cuda, _cuda_path)
            imgui.same_line()
            if cyui.icon_text_button(cyui.icon.link, label('Official CUDA downloads')):
                webbrowser.open('https://developer.nvidia.com/cuda-downloads')
            cyui.space(4.0)
            sui.wrapped_dim(tr('Gated models still require your own account and license acceptance. Use the model installation tab; credentials never enter this shared folder.'), faint=True)
    except Exception as exc:
        _message = str(exc)
    if _message:
        from error_text import translate
        sui.message(translate(_message))


def model_hub_page(tr, label):
    import cyui
    from imgui_bundle import imgui
    import studio_ui as sui
    from shared_models import assets
    with sui.Card('##hub', tr('Shared models')):
        if assets.hub is None:
            sui.wrapped_dim(tr('CyModelHub is not available. Install it separately to share verified model weights between Tools.'))
            return
        sync = assets.hub.local_models
        report = sync.snapshot()
        state = report['state']
        tone = {'Completed': 'success', 'CompletedWithErrors': 'warning', 'Failed': 'error',
                'Running': 'accent'}.get(state, 'neutral')
        message = {'Unavailable': 'Waiting for CyModelHub', 'Running': 'Synchronizing local models',
                   'Completed': 'Synchronization complete', 'CompletedWithErrors': 'Synchronization complete',
                   'Failed': 'Synchronization failed'}.get(state, state)
        with sui.Properties('##hub-table') as shown:
            if shown:
                sui.row(tr('State'))
                if state == 'Running':
                    cyui.spinner('##hub-spin', 6.0)
                else:
                    cyui.status_dot(cyui.tone_colour(tone) if tone != 'neutral' else cyui.palette().textDim)
                imgui.same_line()
                _wrapped(tr(message))
                for key, title in (('registered', 'Models registered'), ('alreadyRegistered', 'Models already registered'),
                                   ('failed', 'Models with errors')):
                    if key in report:
                        sui.row(tr(title))
                        _wrapped(str(report[key]))
        if report.get('error'):
            sui.message(report['error']['message'], 'error')
        for model in report.get('models', []):
            if model.get('error'):
                sui.message(model['path'] + ' · ' + model['error']['message'], 'warning')
        cyui.space(4.0)
        with cyui.scoped_disabled(state == 'Running'):
            if cyui.icon_text_button(cyui.icon.refresh, label('Refresh shared model catalogue')):
                sync.start()
