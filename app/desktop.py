"""Dear ImGui / CyUI interface for the VideoStudio runtime.

Layout: a top bar (title, job activity), a status bar (components), a navigation sidebar and
one workspace page. Studio pages show the section's operations, a schema-driven form and an
inspector with the job queue, the selected job and the frame comparison.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import cyui
from imgui_bundle import hello_imgui, imgui, immvision
from cytools_core import validate_parameters

from components_ui import ComponentsPanel
from restoration_spec import MODEL_SUFFIXES as RESTORATION_SUFFIXES, STAGES as RESTORATION_STAGES
from studio_manifest import MEDIA_EXTENSIONS, TERMINAL
from studio_settings import ROOT, binary
from tool import PERMISSIONS, create_runtime
from error_text import translate as error_text
import studio_ui as sui
import ui_common as ui

ImVec2 = imgui.ImVec2
SECTIONS = {
    'Video': ('transcode_video', 'probe_video', 'preview_frame', 'h3_extract_frame', 'h3_concat_videos', 'inspect_studio'),
    'Generation': ('h3_generate_video', 'h3_generate_film', 'h3_run_workflow', 'h3_generate_from_unreal_scene',
                   'h3_interpret_unreal_scene', 'h3_edit_scene_prompt', 'h3_spatial_memory', 'h3_list_llm_providers',
                   'h3_validate_request', 'h3_validate_film', 'h3_bridge_status', 'h3_list_workflows', 'h3_inspect_environment'),
    'Motion': ('animate_still', 'comfy_run'),
    'ComfyUI': ('comfy_run', 'comfy_catalog', 'workflow_import_workflow', 'workflow_inspect_workflow',
                'workflow_run_workflow', 'workflow_list_workflows', 'workflow_extract_workflow',
                'workflow_export_bundle', 'workflow_remove_workflow', 'workflow_server_status'),
    'Stereo': ('stereo_convert_stereo3d', 'stereo_estimate_depth', 'stereo_package_stereo', 'stereo_analyze_video',
               'stereo_diagnose_backend', 'stereo_model_library_list', 'stereo_model_library_register'),
    'Enhance': ('restore_video_gpu', 'inspect_restoration_devices', 'enhance_nvidia', 'stereo_upscale_video'),
    'Gaussian': ('gaussian_reconstruct_scene', 'gaussian_generate_four_d_views', 'gaussian_generate_sharp_video',
                 'gaussian_generate_c4g_video', 'gaussian_analyze_video', 'gaussian_backend_status',
                 'gaussian_four_d_anyone_status', 'gaussian_sharp_status', 'gaussian_c4g_status'),
}
SECTION_INFO = {
    'Video': ('video', 'Inspect, preview, trim, resize and encode video files with FFmpeg.'),
    'Generation': ('lightbulb', 'MiniMax H3 video generation, films, Unreal scenes and prompt tools.'),
    'Motion': ('play', 'Animate still images and run motion graphs on ComfyUI.'),
    'ComfyUI': ('connect', 'Import, inspect and run ComfyUI workflows on the configured server.'),
    'Stereo': ('view', 'Depth estimation, stereoscopic 3D conversion and stereo packaging.'),
    'Enhance': ('brightness', 'GPU restoration, RTX Video / DLSS effects and upscaling.'),
    'Gaussian': ('grid', 'Gaussian scenes: analysis, reconstruction, 4D views and temporal sequences.'),
}
TOOL_PAGES = (('Viewer', 'camera', '3D Viewer'), ('Advanced', 'code', 'Advanced operations'))
SYSTEM_PAGES = (('Components', 'repair', 'Components'), ('Log', 'document', 'Application log'),
                ('Options', 'settings', 'Options'))
REFERENCE_FIELDS = {'checkpoint_path', 'depth_model_path', 'mhr70_regressor_path', 'path',
                    'reshade_preset', 'scene', 'film', *RESTORATION_STAGES}
SOURCE_KEYS = ('source', 'video', 'video_file')
UNITS = {'percent': ' %%', 'frames': ' img', 'pixels': ' px'}


def icon(name):
    return getattr(cyui.icon, name, '') if cyui.icons_available() else ''


def apply_style():
    values = ui.preferences.values
    cyui.set_locale(values['language'])
    cyui.apply(values['theme'], values.get('density', 'comfortable'))
    imgui.get_style().font_scale_main = values['font_scale']


def open_local(path):
    if os.name == 'nt':
        os.startfile(path)
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def first_video(obj, base):
    if isinstance(obj, dict):
        obj = obj.values()
    elif isinstance(obj, str):
        path = Path(obj)
        if path.suffix.lower() in MEDIA_EXTENSIONS and path.is_file() and path.resolve().is_relative_to(base):
            return str(path)
        return ''
    elif not isinstance(obj, (list, tuple)) and not hasattr(obj, '__iter__'):
        return ''
    return next((match for value in obj if (match := first_video(value, base))), '')


def schema_type(field):
    """The JSON type of a field and whether it accepts null: ['number', 'null'] -> ('number', True)."""
    kind = field.get('type')
    if isinstance(kind, list):
        concrete = [value for value in kind if value != 'null']
        nullable = len(concrete) != len(kind)
        if 'string' in concrete and len(concrete) > 1:
            return 'string', nullable
        return (concrete[0] if concrete else 'string'), nullable
    return kind, False


def convert(value, field):
    """Text typed into a field, converted to the field's JSON type."""
    kind, nullable = schema_type(field)
    if not isinstance(value, str):
        return value
    if value.strip() == '' and nullable:
        return None
    if kind == 'integer':
        return int(value)
    if kind == 'number':
        return float(value)
    if kind in ('object', 'array') or (isinstance(field.get('type'), list) and value.lstrip().startswith(('{', '['))):
        return json.loads(value)
    return value


class Studio:
    def __init__(self, runtime, actor, session):
        self.runtime, self.actor, self.session = runtime, actor, session
        self.operations = {entry['id']: entry for entry in runtime.descriptor['operations']}
        self.version = runtime.descriptor.get('version', '')
        self.page = self.section = 'Video'
        self.operation = 'transcode_video'
        self.last_operation = {}
        self.drafts = {}
        self.jobs = {}
        self.active = None
        self.error = ''
        self.components = ComponentsPanel()
        self.advanced = None
        self.mesh = None
        self.dialog = None
        self.selection = {'source': '', 'result': ''}
        self.image_cache = {}
        self.preview_dirty = set()
        self.preview_session = runtime.create_session(actor, temporary=True, retention_seconds=86400)['sessionId']
        self.preview_imports = {}
        self.preview_worker = ThreadPoolExecutor(max_workers=1)
        self.preview_pending = None
        self.frame_time = 0.0
        self.seek_jobs = {}
        self.last_finished = None
        self.server = None
        self.mcp_port = 8767
        self.mcp_profile = 0
        self.next_poll = 0
        self.status_cache = (0.0, {})

    # ---- lifecycle ---------------------------------------------------------------------------

    def close(self):
        self.close_server()
        self.preview_worker.shutdown(wait=True, cancel_futures=True)
        self.runtime.finish_task(self.actor, self.preview_session, cancel_running=True)
        self.components.close()

    def report(self, error):
        text = str(error)
        if text and text != self.error:
            cyui.notify(error_text(text), 'error', 6.0)
        self.error = text

    def submit_previews(self, selections, timestamp):
        submitted = {}
        self.runtime.keep_task_alive(self.actor, self.preview_session)
        for key, value in selections.items():
            if not value:
                continue
            source = Path(value).expanduser()
            if not source.is_absolute():
                source = ROOT / 'data/inputs' / source
            source = source.resolve()
            stat = source.stat()
            signature = (str(source), stat.st_mtime_ns, stat.st_size)
            staged = self.preview_imports.get(signature)
            if not staged or not Path(staged).is_file():
                staged = self.runtime.import_file(self.actor, self.preview_session, str(source))['path']
                self.preview_imports[signature] = staged
            job = self.runtime.submit(self.actor, self.preview_session, 'preview_frame',
                                      {'source': staged, 'time': timestamp})
            submitted[key] = job['jobId']
        return submitted

    def close_server(self):
        if self.server:
            self.server.server_close()
            self.server = None

    # ---- drafts and recipes -----------------------------------------------------------------

    def draft(self):
        if self.operation not in self.drafts:
            self.drafts[self.operation] = {'values': {}, 'backend': '', 'model': ''}
        return self.drafts[self.operation]

    def payload(self):
        op = self.operations[self.operation]
        data = self.draft()
        schema = op['inputSchema']
        properties = schema.get('properties', {})
        values = {}
        for key, value in data['values'].items():
            if value == '' and key not in schema.get('required', []):
                continue
            try:
                value = convert(value, properties.get(key, {}))
            except ValueError as error:
                title = properties.get(key, {}).get('title', key)
                raise ValueError(f"{ui.tr(title)}: {error}") from error
            if value is None and key not in schema.get('required', []):
                continue
            values[key] = value
        return validate_parameters(values, schema)

    def capture(self):
        data = self.draft()
        return {'operationId': self.operation, 'parameters': self.payload(), 'backendId': data['backend'],
                'modelId': data['model']}

    def restore(self, recipe):
        operation = recipe['operationId']
        section = next((key for key, ids in SECTIONS.items() if operation in ids), None)
        if section is None:
            # Operations without a studio form open in the complete JSON editor.
            if self.advanced is not None:
                self.advanced.restore(recipe)
                self.page = 'Advanced'
            return
        self.operation, self.section, self.page = operation, section, section
        self.last_operation[section] = operation
        self.drafts[operation] = {'values': dict(recipe['parameters']), 'backend': recipe.get('backendId', ''),
                                  'model': recipe.get('modelId', '')}

    def queue_job(self):
        try:
            payload = self.capture()
        except Exception as error:
            self.report(error)
            return
        job = self.runtime.submit(self.actor, self.session, self.operation, payload['parameters'],
                                  backend_id=payload['backendId'], model_id=payload['modelId'])
        self.jobs[job['jobId']] = job
        self.active = job['jobId']
        source = next((payload['parameters'][key] for key in SOURCE_KEYS
                       if isinstance(payload['parameters'].get(key), str)), '')
        if source and source != self.selection['source']:
            self.selection['source'] = source
            self.image_cache.pop('source', None)
        self.error = ''
        cyui.notify(ui.tr('Job queued: ') + sui.short_name(ui.tr(self.operations[self.operation]['name'])), 'accent')

    # ---- polling ----------------------------------------------------------------------------

    def refresh(self):
        if self.dialog and self.dialog[0].ready(0):
            dialog, values, key, folder = self.dialog
            result = dialog.result()
            chosen = result if folder else (result[0] if result else '')
            if chosen:
                values[key] = chosen
                if key in SOURCE_KEYS:
                    self.selection['source'] = chosen
                    self.image_cache.pop('source', None)
            self.dialog = None
        if time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + 0.15
        if self.preview_pending is not None and self.preview_pending.done():
            pending, self.preview_pending = self.preview_pending, None
            try:
                self.seek_jobs.update(pending.result())
            except Exception as error:
                self.report(error)
        for job_id, job in self.jobs.items():
            if job['state'] not in TERMINAL:
                self.jobs[job_id] = self.runtime.get_job(self.actor, job_id)
                if self.jobs[job_id]['state'] in TERMINAL:
                    self.announce(self.jobs[job_id])
        for source, job_id in list(self.seek_jobs.items()):
            job = self.runtime.get_job(self.actor, job_id)
            if job['state'] in TERMINAL:
                self.seek_jobs.pop(source)
                outputs = job.get('outputs') or {}
                if outputs.get('image_file'):
                    from PIL import Image
                    import numpy as np
                    with Image.open(outputs['image_file']) as image:
                        self.image_cache[source] = np.array(image.convert('RGB'))
                    self.preview_dirty.add(source)
                elif job.get('error'):
                    self.report(job['error']['message'])
        active = self.jobs.get(self.active)
        if active and active['state'] == 'Completed' and active['jobId'] != self.last_finished:
            output = active.get('outputs') or {}
            result = first_video(output, Path(active['workspace']).resolve())
            if result:
                self.selection['result'] = result
                self.image_cache.pop('result', None)
            self.last_finished = active['jobId']

    def announce(self, job):
        name = sui.short_name(ui.tr(self.operations[job['operationId']]['name']))
        tone = {'Completed': 'success', 'Failed': 'error', 'Cancelled': 'warning'}[job['state']]
        cyui.notify(f"{name} · {ui.tr(job['state'])}", tone, 5.0)

    def activity(self):
        running = sum(1 for job in self.jobs.values() if job['state'] == 'Running')
        waiting = sum(1 for job in self.jobs.values() if job['state'] not in TERMINAL and job['state'] != 'Running')
        return running, waiting

    def active_count(self, operations):
        return sum(1 for job in self.jobs.values() if job['state'] not in TERMINAL and job['operationId'] in operations)

    def environment(self):
        """Component availability for the status bar, refreshed every few seconds."""
        stamp, cached = self.status_cache
        if time.monotonic() - stamp < 4.0:
            return cached
        settings = self.components.settings
        try:
            ffmpeg = binary('ffmpeg', settings)
        except Exception:
            ffmpeg = None
        comfy = settings.get('comfy', {})
        cached = {'ffmpeg': ffmpeg, 'comfy_mode': comfy.get('mode', ''),
                  'comfy_url': comfy.get('url', '') if comfy.get('mode') != 'managed' else ''}
        self.status_cache = (time.monotonic(), cached)
        return cached

    # ---- components: local MCP server ------------------------------------------------------

    def mcp_panel(self):
        with sui.Card('##mcp', ui.tr('Local MCP and SDK')):
            sui.wrapped_dim(ui.tr('Share this desktop queue with AI clients and SDK scripts through a loopback HTTP server.'))
            cyui.space(4.0)
            if self.server:
                with sui.Properties('##mcp-running'):
                    sui.row(ui.tr('State'))
                    cyui.status_dot(cyui.palette().success)
                    imgui.same_line()
                    imgui.text(ui.tr('Running'))
                    sui.row(ui.tr('MCP address'))
                    sui.text_row('##mcp-url', self.server.mcp_url)
                cyui.space(4.0)
                if cyui.icon_text_button(cyui.icon.copy, ui.label('Copy MCP address')):
                    imgui.set_clipboard_text(self.server.mcp_url)
                    cyui.notify(ui.tr('MCP address copied'), 'success')
                imgui.same_line()
                if cyui.button(ui.label('Stop local server'), 'danger'):
                    self.close_server()
            else:
                profiles = ('free', 'local_controlled', 'token_only', 'protected_access')
                with sui.Properties('##mcp-settings'):
                    sui.row(ui.tr('Loopback port'))
                    _, self.mcp_port = imgui.input_int('##mcp-port', self.mcp_port)
                    self.mcp_port = max(1024, min(65535, self.mcp_port))
                    sui.row(ui.tr('Access profile'))
                    _, self.mcp_profile = cyui.combo('##mcp-profile', self.mcp_profile, [ui.tr(p) for p in profiles])
                cyui.space(4.0)
                if cyui.icon_text_button(cyui.icon.power, ui.label('Start local MCP server'), 'primary'):
                    try:
                        from cytools_core.transports.http import make_server
                        self.server = make_server(self.runtime, self.mcp_port, access_profile=profiles[self.mcp_profile],
                                                  local_permissions=PERMISSIONS)
                        cyui.notify(ui.tr('Local MCP server started'), 'success')
                    except Exception as error:
                        self.report(error)

    # ---- studio pages ------------------------------------------------------------------------

    def section_page(self, section):
        glyph_name, subtitle = SECTION_INFO[section]
        sui.page_header(ui.tr(section), ui.tr(subtitle), icon(glyph_name))
        ids = SECTIONS[section]
        if self.section != section or self.operation not in ids:
            self.section = section
            self.operation = self.last_operation.get(section, ids[0])
        flags = imgui.TableFlags_.resizable | imgui.TableFlags_.no_saved_settings
        if not imgui.begin_table('##section-layout', 3, flags, ImVec2(0.0, imgui.get_content_region_avail().y)):
            return
        try:
            imgui.table_setup_column('operations', imgui.TableColumnFlags_.width_fixed, cyui.dp(230.0))
            imgui.table_setup_column('form', imgui.TableColumnFlags_.width_stretch, 1.0)
            imgui.table_setup_column('inspector', imgui.TableColumnFlags_.width_fixed, cyui.dp(380.0))
            imgui.table_next_row()
            imgui.table_next_column()
            self.operation_list(ids)
            imgui.table_next_column()
            self.operation_form()
            imgui.table_next_column()
            with sui.child('##inspector', (0.0, 0.0)):
                self.queue_panel()
                self.job_panel()
                self.preview_panel()
        finally:
            imgui.end_table()

    def operation_list(self, ids):
        processing = [key for key in ids if not sui.is_diagnostic(key)]
        diagnostics = [key for key in ids if sui.is_diagnostic(key)]
        items = []
        for title, group in (('Processing', processing), ('Diagnostics and tools', diagnostics)):
            if not group:
                continue
            items.append(('#group', ui.tr(title)))
            for key in group:
                count = self.active_count((key,))
                items.append((key, '', sui.short_name(ui.tr(self.operations[key]['name'])), str(count) if count else ''))
        chosen = sui.nav_list('##operations', items, self.operation, 0.0)
        if chosen != self.operation:
            self.operation = chosen
            self.last_operation[self.section] = chosen
            self.error = ''

    def operation_form(self):
        op = self.operations[self.operation]
        schema = op['inputSchema']
        draft = self.draft()
        paths = op.get('extensions', {}).get('videoStudio', {}).get('inputFiles', [])
        required = schema.get('required', [])
        footer = imgui.get_frame_height() + cyui.dp(22.0)
        with sui.child('##form', (0.0, -footer)):
            cyui.heading(sui.short_name(ui.tr(op['name'])), 2)
            if sui.is_diagnostic(self.operation):
                imgui.same_line()
                cyui.badge(ui.tr('DIAGNOSTIC'), 'info')
            sui.wrapped_dim(ui.tr(op['description']))
            cyui.space(8.0)
            if self.error:
                sui.message(error_text(self.error), 'error')
            fields = list(schema.get('properties', {}).items())
            is_path = lambda key, field: (field.get('x-cy-kind') in sui.FILE_KINDS or key in paths
                                          or key in REFERENCE_FIELDS)
            advanced = [(k, f) for k, f in fields if f.get('x-cy-ui', {}).get('advanced')]
            simple = [(k, f) for k, f in fields if not f.get('x-cy-ui', {}).get('advanced')]
            inputs = [(k, f) for k, f in simple if is_path(k, f)]
            settings = [(k, f) for k, f in simple if not is_path(k, f)]
            if inputs:
                with sui.Card('##inputs', sui.glyph(cyui.icon.open_file, ui.tr('Inputs'))):
                    self.parameter_table('##inputs-table', inputs, draft['values'], required, paths)
            if op.get('supportedBackends'):
                with sui.Card('##engine', sui.glyph(cyui.icon.settings, ui.tr('Engine'))):
                    self.engine_table(op, draft)
            if settings:
                with sui.Card('##settings', sui.glyph(cyui.icon.equalizer, ui.tr('Settings'))):
                    self.parameter_table('##settings-table', settings, draft['values'], required, paths)
            if advanced:
                if cyui.begin_section(ui.label('Advanced settings') + '##advanced-' + self.operation, False):
                    with sui.Card('##advanced'):
                        self.parameter_table('##advanced-table', advanced, draft['values'], required, paths)
                    cyui.end_section()
            if not fields and not op.get('supportedBackends'):
                sui.small_empty(ui.tr('No settings'), ui.tr('This operation runs without parameters.'),
                                cyui.icon.check)
        self.form_footer(op, draft, required)

    def form_footer(self, op, draft, required):
        cyui.divider(3.0)
        if cyui.icon_text_button(cyui.icon.play, ui.label('Queue job'), 'primary', (cyui.dp(170.0), 0.0)):
            self.queue_job()
        imgui.same_line()
        if cyui.icon_text_button(cyui.icon.undo, ui.label('Reset values'), 'ghost'):
            draft['values'].clear()
            self.error = ''
        imgui.same_line()
        if cyui.icon_button(cyui.icon.copy if cyui.icons_available() else 'JSON', ui.tr('Copy parameters as JSON')):
            try:
                imgui.set_clipboard_text(json.dumps(self.payload(), indent=2, ensure_ascii=False))
                cyui.notify(ui.tr('Parameters copied'), 'success')
            except Exception as error:
                self.report(error)
        if required:
            text = ui.tr('* required')
            imgui.same_line()
            cyui.align_right(imgui.calc_text_size(text).x)
            imgui.align_text_to_frame_padding()
            cyui.text_faint(text)

    def engine_table(self, op, draft):
        options = op['supportedBackends']
        if draft['backend'] not in options:
            draft['backend'] = options[0]
        backends = {row['id']: row for row in self.runtime.descriptor.get('backends', [])}
        with sui.Properties('##engine-table') as shown:
            if not shown:
                return
            sui.row(ui.tr('Backend'))
            changed, value = sui.combo_row('##backend', options, draft['backend'],
                                           [ui.tr(backends.get(x, {}).get('name', x)) for x in options])
            if changed:
                draft.update(backend=value, model='')
            backend = backends.get(draft['backend'], {})
            available = [model for model in backend.get('models', [])
                         if model.get('installed') or model.get('location') == 'Remote']
            known = [model['id'] for model in available]
            names = [ui.tr(model.get('name') or model['id']) for model in available]
            if known:
                sui.row(ui.tr('Model'))
                changed, value = sui.combo_row('##model', ['', *known], draft['model'], [ui.tr('Default'), *names])
                if changed:
                    draft['model'] = value

    def parameter_table(self, identifier, fields, state, required, paths):
        with sui.Properties(identifier) as shown:
            if not shown:
                return
            for key, field in fields:
                imgui.push_id(key)
                try:
                    self.draw_parameter(key, field, state, required=key in required,
                                        path=field.get('x-cy-kind') in sui.FILE_KINDS or key in paths
                                        or key in REFERENCE_FIELDS)
                finally:
                    imgui.pop_id()

    def draw_parameter(self, key, field, state, *, required, path):
        title = ui.tr(field.get('title', key.replace('_', ' ').capitalize()))
        sui.row(title + (' *' if required else ''), field.get('description', ''))
        current = state.get(key, field.get('default'))
        kind, nullable = schema_type(field)
        meta = field.get('x-cy-ui', {})
        if field.get('enum'):
            choices = list(field['enum'])
            optional = not required and 'default' not in field
            options = ([None] if optional else []) + choices
            titles = meta.get('enumLabels') or meta.get('labels') or {}
            labels = [ui.tr('Default') if x is None else ui.tr(titles[str(x)]) if str(x) in titles else sui.value_label(x)
                      for x in options]
            changed, value = sui.combo_row('##value', options, current if current in options else options[0], labels)
            if changed or (required and key not in state):
                if value is None:
                    state.pop(key, None)
                else:
                    state[key] = value
        elif kind == 'boolean':
            changed, value = sui.toggle_row('##value', current)
            if changed:
                state[key] = value
        elif path and kind not in ('object', 'array'):
            folder = field.get('x-cy-kind') == 'Directory'
            filters = (sui.VIDEO_FILTER if field.get('x-cy-kind') == 'Video' else
                       sui.IMAGE_FILTER if field.get('x-cy-kind') == 'Image' else None)
            if filters:
                filters = [ui.tr(filters[0]), filters[1], ui.tr('All files'), '*']
            text = current if isinstance(current, str) else '' if current is None else json.dumps(current)
            changed, value, picker = sui.path_input('##value', text, hint='Absolute path', folder=folder,
                                                    filters=filters, title=title)
            if changed:
                state[key] = value
                if key in SOURCE_KEYS and value != self.selection['source']:
                    self.selection['source'] = value
                    self.image_cache.pop('source', None)
            if picker is not None:
                self.dialog = (picker, state, key, folder)
            if self.operation == 'restore_video_gpu' and key in RESTORATION_STAGES:
                self.registered_models(key, state, current)
        elif kind in ('object', 'array') or field.get('x-cy-kind') == 'MultilineString' or (
                key == 'workflow' and kind != 'string'):
            text = '' if current is None else current if isinstance(current, str) else json.dumps(
                current, ensure_ascii=False, indent=2)
            changed, value = sui.text_row('##value', text, multiline=True)
            if changed:
                state[key] = value
            if path and cyui.button(ui.label('Browse') + '##file'):
                from imgui_bundle import portable_file_dialogs as pfd
                self.dialog = (pfd.open_file(title, '', [ui.tr('All files'), '*']), state, key, False)
        elif kind in ('integer', 'number') and isinstance(current, (int, float)) and not isinstance(current, bool):
            self.number_control(key, field, state, current, kind == 'integer', meta)
        else:
            text = '' if current is None else current if isinstance(current, str) else json.dumps(current)
            hint = 'Automatic' if kind in ('integer', 'number') or nullable else ''
            changed, value = sui.text_row('##value', text, hint)
            if changed:
                state[key] = value

    @staticmethod
    def number_control(key, field, state, current, integer, meta):
        low, high = field.get('minimum'), field.get('maximum')
        step = meta.get('step') or field.get('multipleOf')
        unit = UNITS.get(meta.get('unit'), '')
        bounded = low is not None and high is not None
        span = (high - low) if bounded else 0
        if bounded and ((integer and span <= 64) or (not integer and span <= 10)):
            decimals = 0 if integer else 1 if step and step >= 0.1 else 2
            fmt = ('%d' if integer else '%.' + str(decimals) + 'f') + unit
            changed, value = cyui.slider_bar('##value', float(current), low, high, fmt, -1.0)
            if changed:
                if integer:
                    value = int(round(value))
                elif step:
                    value = round(round(value / step) * step, 6)
                else:
                    value = round(value, 4)
                state[key] = value
            return
        imgui.set_next_item_width(-1.17549435e-38)
        if integer:
            changed, value = imgui.input_int('##value', int(current), int(step or 1), int(step or 1) * 10)
        else:
            changed, value = imgui.input_double('##value', float(current), float(step or 0.0),
                                                float(step or 0.0) * 10, '%.4g')
        if changed:
            if low is not None:
                value = max(low, value)
            if high is not None:
                value = min(high, value)
            state[key] = value

    def registered_models(self, key, state, current):
        locations = [Path(row['path']) for row in self.components.settings['modelLocations']
                     if Path(row['path']).suffix.lower() in RESTORATION_SUFFIXES]
        if not locations:
            return
        imgui.set_next_item_width(-1.17549435e-38)
        if imgui.begin_combo('##registered', ui.tr('Choose a registered model')):
            for index, checkpoint in enumerate(locations):
                chosen, _ = imgui.selectable(f'{checkpoint.name}##{index}', str(checkpoint) == current)
                if chosen:
                    state[key] = str(checkpoint)
                if imgui.is_item_hovered():
                    imgui.set_tooltip(str(checkpoint))
            imgui.end_combo()

    # ---- inspector -------------------------------------------------------------------------

    def queue_panel(self):
        cyui.overline(ui.tr('Job queue').upper())
        if self.jobs:
            imgui.same_line()
            cyui.badge(str(len(self.jobs)))
            finished = [key for key, job in self.jobs.items() if job['state'] in TERMINAL]
            if finished:
                imgui.same_line()
                cyui.align_right(imgui.get_frame_height())
                if cyui.icon_button(cyui.icon.trash if cyui.icons_available() else 'x', ui.tr('Clear finished jobs')):
                    for key in finished:
                        self.jobs.pop(key)
                    if self.active not in self.jobs:
                        self.active = next(reversed(self.jobs), None)
        cyui.space(2.0)
        if not self.jobs:
            sui.small_empty(ui.tr('No jobs yet'), ui.tr('Queue an operation to see its progress here.'),
                            cyui.icon.list)
            return
        ids = list(reversed(self.jobs))
        if self.active not in self.jobs:
            self.active = ids[0]
        row_height = imgui.get_text_line_height() * 2.0 + cyui.dp(16.0) + imgui.get_style().item_spacing.y
        height = min(len(ids), 4.5) * row_height + cyui.dp(4.0)
        with sui.child('##jobs', (0.0, height)):
            for key in ids:
                job = self.jobs[key]
                name = sui.short_name(ui.tr(self.operations[job['operationId']]['name']))
                progress = job.get('progress') or {}
                step = progress.get('currentStep') or ''
                if sui.job_row('##job-' + key, name, job['state'], (progress.get('percent') or 0) / 100.0,
                               key == self.active, ui.tr(step) if step else job['jobId'][:12]):
                    self.active = key
        cyui.space(6.0)

    def job_panel(self):
        job = self.jobs.get(self.active)
        if not job:
            return
        name = sui.short_name(ui.tr(self.operations[job['operationId']]['name']))
        with sui.Card('##selected-job'):
            cyui.heading(name, 3)
            imgui.same_line()
            cyui.badge(ui.tr(job['state']), sui.state_tone(job['state']))
            progress = job.get('progress') or {}
            percent = progress.get('percent') or 0
            if job['state'] not in TERMINAL:
                cyui.space(2.0)
                cyui.progress_bar(percent / 100.0 if percent else -1.0, (-1.0, 0.0), f'{percent:.0f}%')
                if progress.get('currentStep'):
                    cyui.text_dim(ui.tr(progress['currentStep']))
                if cyui.button(ui.label('Cancel job'), 'danger'):
                    self.runtime.cancel(self.actor, job['jobId'])
            if job.get('error'):
                cyui.space(2.0)
                sui.message(error_text(job['error']['message']), 'error')
            outputs = job.get('outputs') or {}
            if outputs:
                self.output_summary(job, outputs)
            cyui.space(2.0)
            if cyui.icon_text_button(sui.FOLDER, ui.label('Open job folder')):
                open_local(job['workspace'])
            if outputs and imgui.tree_node(ui.label('Output details')):
                sui.json_view('##outputs', json.dumps(outputs, indent=2, ensure_ascii=False), 150.0)
                imgui.tree_pop()

    def output_summary(self, job, outputs):
        with sui.Properties('##summary') as shown:
            if shown:
                if outputs.get('width') and outputs.get('height'):
                    sui.row(ui.tr('Actual video'))
                    imgui.text(f"{outputs['width']} × {outputs['height']}")
                if job['operationId'] == 'restore_video_gpu' and isinstance(outputs.get('device'), dict):
                    device = outputs['device']
                    sui.row(ui.tr('Device'))
                    imgui.text(f"{device.get('name', '')} · {device.get('backend', '')}")
                    if outputs.get('processing_fps') is not None:
                        sui.row(ui.tr('Speed'))
                        imgui.text(f"{outputs['processing_fps']} fps")
                    if outputs.get('peak_allocated_bytes') is not None:
                        sui.row(ui.tr('Peak VRAM'))
                        imgui.text(f"{outputs['peak_allocated_bytes'] / 1024 ** 3:.2f} GiB")
        result = first_video(outputs, Path(job['workspace']).resolve())
        if result:
            cyui.text_faint(Path(result).name)
            if cyui.icon_text_button(cyui.icon.play, ui.label('Open video')):
                open_local(result)
            imgui.same_line()
            if cyui.button(ui.label('Compare frames')):
                self.selection['result'] = result
                self.image_cache.pop('result', None)
            source_key = next((key for key in SOURCE_KEYS
                               if key in self.operations[self.operation]['inputSchema'].get('properties', {})), None)
            if source_key:
                imgui.same_line()
                if cyui.button(ui.label('Use as source')):
                    self.draft()['values'][source_key] = result
                    self.selection['source'] = result
                    self.image_cache.pop('source', None)
        scene = outputs.get('scene_file')
        if isinstance(scene, str) and scene.lower().endswith('.json') and Path(scene).is_file():
            if cyui.icon_text_button(cyui.icon.camera, ui.label('Open Gaussian scene')):
                from mesh_viewer_ui import open_scene
                open_scene(scene)
                self.page = 'Viewer'

    def preview_panel(self):
        with sui.Card('##preview', sui.glyph(cyui.icon.photo, ui.tr('Frame comparison'))):
            with sui.Properties('##preview-time') as shown:
                if shown:
                    sui.row(ui.tr('Time (seconds)'))
                    imgui.set_next_item_width(-1.17549435e-38)
                    _, self.frame_time = imgui.input_float('##time', self.frame_time, 0.1, 1.0, '%.3f')
            busy = bool(self.seek_jobs or self.preview_pending)
            with cyui.scoped_disabled(busy or not any(self.selection.values())):
                if cyui.icon_text_button(cyui.icon.refresh, ui.label('Decode frames'), 'outline', (-1.0, 0.0)):
                    self.preview_pending = self.preview_worker.submit(self.submit_previews, dict(self.selection),
                                                                      max(0.0, self.frame_time))
            if busy:
                cyui.spinner('##decoding')
                imgui.same_line()
                cyui.text_dim(ui.tr('Decoding frames...'))
            if not any(self.selection.values()):
                cyui.space(2.0)
                sui.wrapped_dim(ui.tr('Choose a source file or finish a job to compare frames.'), faint=True)
            for key, title in (('source', 'Source frame'), ('result', 'Result frame')):
                value = self.selection[key]
                if not value:
                    continue
                imgui.push_id(key)
                try:
                    cyui.space(4.0)
                    cyui.overline(ui.tr(title).upper())
                    cyui.text_faint(Path(value).name)
                    if key in self.image_cache:
                        array = self.image_cache[key]
                        width = min(imgui.get_content_region_avail().x, 680)
                        height = min(280, width * array.shape[0] / array.shape[1])
                        width = height * array.shape[1] / array.shape[0]
                        immvision.image_display('##preview', array, image_display_size=(int(width), int(height)),
                                                refresh_image=key in self.preview_dirty)
                        self.preview_dirty.discard(key)
                finally:
                    imgui.pop_id()

    # ---- other pages -----------------------------------------------------------------------

    def components_page(self):
        status = self.runtime.status()
        self.components.allow_switch = not (status['runningJobs'] or status['queuedJobs'])
        self.components.draw(self.mcp_panel, bool(self.server))

    def missing_viewer(self):
        sui.page_header(ui.tr('3D Viewer'), '', icon('camera'))
        cyui.empty_state(ui.tr('3D viewer disabled'), ui.tr('Enable it in app/mesh-viewer.json.'), icon('camera'))


class Shell:
    """Top bar, status bar, sidebar and the workspace window around the current page."""

    def __init__(self, studio, advanced, mesh):
        self.studio, self.advanced, self.mesh = studio, advanced, mesh

    def draw(self):
        studio = self.studio
        if self.mesh is not None and self.mesh.reveal:
            self.mesh.reveal = False
            studio.page = 'Viewer'
        self.top_bar()
        self.status_bar()
        self.sidebar()
        viewport = imgui.get_main_viewport()
        imgui.set_next_window_pos(viewport.work_pos)
        imgui.set_next_window_size(viewport.work_size)
        flags = (imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_saved_settings
                 | imgui.WindowFlags_.no_bring_to_front_on_focus)
        with cyui.scoped_var(imgui.StyleVar_.window_padding, cyui.dp2(20.0, 16.0),
                             imgui.StyleVar_.window_rounding, 0.0, imgui.StyleVar_.window_border_size, 0.0):
            imgui.begin('##studio-workspace', None, flags)
        try:
            self.page()
        except Exception as error:
            studio.report(error)
        finally:
            imgui.end()

    def page(self):
        studio = self.studio
        page = studio.page
        if page in SECTIONS:
            studio.section_page(page)
        elif page == 'Viewer':
            if self.mesh is None:
                studio.missing_viewer()
            else:
                self.mesh.draw_page()
        elif page == 'Advanced':
            self.advanced.draw_page()
        elif page == 'Components':
            studio.components_page()
        elif page == 'Log':
            ui.journal.draw_page()
        else:
            import options_ui
            options_ui.draw_page()

    def top_bar(self):
        studio = self.studio
        shown = cyui.begin_top_bar('##studio-top')
        try:
            if not shown:
                return
            if cyui.icons_available():
                with cyui.scoped_color(imgui.Col_.text, cyui.palette().accent):
                    imgui.align_text_to_frame_padding()
                    imgui.text_unformatted(cyui.icon.video)
                imgui.same_line(0.0, cyui.dp(8.0))
            imgui.align_text_to_frame_padding()
            with cyui.scoped_font(cyui.bold_font(), 1.08):
                imgui.text_unformatted('CyTools VideoStudio')
            if studio.version:
                imgui.same_line(0.0, cyui.dp(8.0))
                imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + cyui.dp(3.0))
                cyui.badge('v' + studio.version)
            imgui.same_line()
            cyui.toolbar_separator()
            imgui.align_text_to_frame_padding()
            cyui.text_dim(self.breadcrumb())
            running, waiting = studio.activity()
            if running or waiting:
                text = f"{running} {ui.tr('running')} · {waiting} {ui.tr('queued')}"
            else:
                text = ui.tr('Ready')
            width = imgui.calc_text_size(text).x + cyui.dp(24.0) + imgui.get_frame_height() * 2.0 + cyui.dp(16.0)
            imgui.same_line()
            cyui.align_right(width)
            imgui.align_text_to_frame_padding()
            if running or waiting:
                cyui.spinner('##activity', 6.0)
            else:
                cyui.status_dot(cyui.palette().success, ui.tr('No job running'))
            imgui.same_line(0.0, cyui.dp(6.0))
            imgui.align_text_to_frame_padding()
            imgui.text_unformatted(text)
            imgui.same_line(0.0, cyui.dp(10.0))
            if cyui.icon_button(sui.FOLDER if cyui.icons_available() else 'D', ui.tr('Open the jobs folder')):
                folder = ROOT / 'data/jobs'
                folder.mkdir(parents=True, exist_ok=True)
                open_local(folder)
            imgui.same_line(0.0, cyui.dp(2.0))
            from help_docs import draw_button
            draw_button(studio.page, ui.preferences.values["language"], ui.tr)
            imgui.same_line(0.0, cyui.dp(2.0))
            if cyui.icon_button(cyui.icon.settings if cyui.icons_available() else 'O', ui.tr('Options'),
                                studio.page == 'Options'):
                studio.page = 'Options'
        finally:
            cyui.end_top_bar()

    def breadcrumb(self):
        page = self.studio.page
        if page in SECTIONS:
            op = self.studio.operations.get(self.studio.operation, {})
            name = sui.short_name(ui.tr(op.get('name', ''))) if self.studio.operation in SECTIONS[page] else ''
            return ui.tr('Studio') + '  ›  ' + ui.tr(page) + ('  ›  ' + name if name else '')
        names = {key: title for key, _, title in TOOL_PAGES + SYSTEM_PAGES}
        return ui.tr(names.get(page, page))

    def status_bar(self):
        studio = self.studio
        shown = cyui.begin_status_bar('##studio-status')
        try:
            if not shown:
                return
            env = studio.environment()
            cyui.status_text('success' if env['ffmpeg'] else 'warning',
                             'FFmpeg · ' + ui.tr('available' if env['ffmpeg'] else 'not found'))
            imgui.same_line(0.0, cyui.dp(18.0))
            mode = {'installed': 'existing installation', 'network': 'network server',
                    'managed': 'private instance'}.get(env['comfy_mode'], env['comfy_mode'])
            cyui.status_text('neutral', 'ComfyUI · ' + ui.tr(mode) + (' · ' + env['comfy_url'] if env['comfy_url'] else ''))
            imgui.same_line(0.0, cyui.dp(18.0))
            if studio.server:
                cyui.status_text('success', 'MCP · ' + studio.server.mcp_url)
            else:
                cyui.status_text('neutral', 'MCP · ' + ui.tr('stopped'))
            done = sum(1 for job in studio.jobs.values() if job['state'] == 'Completed')
            failed = sum(1 for job in studio.jobs.values() if job['state'] == 'Failed')
            text = f"{done} {ui.tr('completed')} · {failed} {ui.tr('failed')}"
            imgui.same_line()
            with cyui.scoped_font(None, 0.86):
                cyui.align_right(imgui.calc_text_size(text).x + cyui.dp(4.0))
            cyui.status_text('error' if failed else 'neutral', text)
        finally:
            cyui.end_status_bar()

    def sidebar(self):
        studio = self.studio
        shown = cyui.begin_sidebar('##studio-nav', 214.0)
        try:
            if not shown:
                return
            cyui.sidebar_group(ui.tr('Studio').upper())
            for section in SECTIONS:
                count = studio.active_count(SECTIONS[section])
                if cyui.sidebar_item(icon(SECTION_INFO[section][0]), ui.tr(section) + '##nav-' + section,
                                     studio.page == section, str(count) if count else ''):
                    studio.page = section
            cyui.sidebar_group(ui.tr('Tools').upper())
            for key, glyph_name, title in TOOL_PAGES:
                if cyui.sidebar_item(icon(glyph_name), ui.tr(title) + '##nav-' + key, studio.page == key):
                    studio.page = key
            cyui.sidebar_group(ui.tr('System').upper())
            for key, glyph_name, title in SYSTEM_PAGES:
                if cyui.sidebar_item(icon(glyph_name), ui.tr(title) + '##nav-' + key, studio.page == key):
                    studio.page = key
        finally:
            cyui.end_sidebar()


def initial_page():
    for flag, page in (('--ui-test-options', 'Options'), ('--ui-test-logs', 'Log'),
                       ('--ui-test-advanced', 'Advanced'), ('--ui-test-viewer=', 'Viewer')):
        if any(arg.startswith(flag) for arg in sys.argv):
            return page
    section = next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--smoke-section=')), '')
    pages = (*SECTIONS, *(key for key, _, _ in TOOL_PAGES + SYSTEM_PAGES))
    return section if section in pages else ''


def main():
    from installation_ui import configure
    configure()
    ui.apply_style = apply_style
    immvision.use_rgb_color_order()
    runner = hello_imgui.RunnerParams()
    runner.app_window_params.window_title = 'CyTools VideoStudio'
    runner.app_window_params.window_geometry.size = (1440, 900)
    runner.app_window_params.restore_previous_geometry = '--smoke-test' not in sys.argv
    runner.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
    runner.callbacks.load_additional_fonts = cyui.load_fonts
    runner.fps_idling.fps_max = 60
    (ROOT / 'data/settings').mkdir(parents=True, exist_ok=True)
    runner.ini_filename = str(ROOT / 'data/settings/imgui.ini')
    frames = 0
    smoke_section = initial_page()
    with create_runtime(ROOT / 'data/jobs') as runtime:
        actor = runtime.authenticate(runtime.create_client('VideoStudio desktop', permissions=PERMISSIONS)['token'])
        session = runtime.create_session(actor, temporary=False)['sessionId']
        studio = Studio(runtime, actor, session)
        if smoke_section:
            studio.page = smoke_section
        smoke_language = next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--smoke-language=')), '')
        if smoke_language in ('en', 'fr'):
            ui.preferences.values['language'] = smoke_language
        ui.configure_generation(runtime, studio.capture, studio.restore)
        ui.journal.bind(runtime, actor, only=actor)
        from advanced_ui import Panel
        from mesh_viewer_ui import install as install_viewer
        advanced = Panel(runtime, actor)
        mesh = install_viewer(runtime, ROOT, actor)
        studio.advanced, studio.mesh = advanced, mesh
        shell = Shell(studio, advanced, mesh)

        def gui():
            nonlocal frames
            frames += 1
            if frames == 1:
                apply_style()
            ui.journal.poll()
            if mesh is not None:
                mesh.poll()
            try:
                studio.refresh()
            except Exception as error:
                studio.report(error)
            from help_docs import poll_shortcut

            shell.draw()
            poll_shortcut(studio.page, ui.preferences.values["language"])
            cyui.render_notifications()
            if studio.components.restart:
                runner.app_shall_exit = True
            if '--smoke-test' in sys.argv and frames >= 16:
                runner.app_shall_exit = True
            if mesh is not None and mesh.test:
                mesh.check_test(runner)

        runner.callbacks.show_gui = gui
        ui.bind_runtime(gui, actor)
        try:
            hello_imgui.run(runner)
            if '--smoke-test' in sys.argv:
                from standalone_log import save_screenshot
                path = ROOT / 'data/reports' / ('desktop-smoke-' + smoke_section.lower() + '.png'
                                                if smoke_section else 'desktop-smoke.png')
                path.parent.mkdir(parents=True, exist_ok=True)
                save_screenshot(path, hello_imgui.final_app_window_screenshot())
        finally:
            studio.close()
            if mesh is not None:
                mesh.close()
            advanced.close()
            runtime.finish_task(actor, session, cancel_running=True)


if __name__ == '__main__':
    main()
