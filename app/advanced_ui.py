"""Complete operation access for standalone users; no UI imports in the runtime."""
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

PRIORITIES = ['Interactive', 'Critical', 'High', 'Normal', 'Background', 'Low']


class Panel:
    def __init__(self, runtime, principal=None):
        self.runtime = runtime
        self.index = 0
        self.drafts = {}
        self.job = None
        self.message = ''
        self.message_tone = 'neutral'
        self.frames = 0
        self.filter = ''
        self.picker = None
        self.test = '--ui-test-advanced' in sys.argv
        self.future = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        if runtime is not None:
            from cytools_core.transports.api import LocalClient
            from model_options_ui import submit_exact
            self.submit = lambda *args, **kwargs: submit_exact(runtime, *args, **kwargs)
            self.principal = principal or runtime.authenticate(runtime.create_client('Standalone advanced')['token'])
            self.client = LocalClient(runtime, self.principal)
            self.session = runtime.create_session(self.principal, temporary=False)['sessionId']
            from ui_common import journal
            journal.bind(runtime, self.principal)

    def state(self):
        operation = self.runtime.descriptor['operations'][self.index]
        if operation['id'] not in self.drafts:
            defaults = {k: v['default'] for k, v in operation['inputSchema'].get('properties', {}).items() if 'default' in v}
            self.drafts[operation['id']] = {'text': json.dumps(defaults, indent=2), 'backend': '', 'model': '',
                                            'priority': 3, 'queue': '', 'execution': '', 'path': ''}
        return operation, self.drafts[operation['id']]

    def payload(self):
        operation, state = self.state()
        from cytools_core import validate_parameters
        return validate_parameters(json.loads(state['text']), operation['inputSchema'])

    def restore(self, value):
        self.index = next(i for i, o in enumerate(self.runtime.descriptor['operations']) if o['id'] == value['operationId'])
        _, state = self.state()
        state.update(text=json.dumps(value['parameters'], indent=2, ensure_ascii=False),
                     backend=value.get('backendId', ''), model=value.get('modelId', ''))
        for key in ('priority', 'queue', 'execution'):
            if key in value.get('uiState', {}).get('invocation', {}):
                state[key] = value['uiState']['invocation'][key]

    def say(self, text, tone='neutral'):
        if tone == 'error':
            from error_text import translate
            text = translate(text)
        self.message, self.message_tone = text, tone

    # ---- legacy tab entry point (generic CyTools template) ---------------------------------

    def draw_tab(self):
        from ui_common import raw, label
        ui = raw()
        opened, _ = ui.begin_tab_item(label('Advanced operations'), flags=ui.TabItemFlags_.set_selected if self.test else 0)
        if not opened:
            return
        try:
            self.draw_page()
        finally:
            ui.end_tab_item()

    # ---- CyUI page ---------------------------------------------------------------------------

    def draw_page(self):
        import cyui
        from imgui_bundle import imgui
        import studio_ui as sui
        from ui_common import tr
        self.frames += 1
        sui.page_header(tr('Advanced operations'),
                        tr('All declared parameters are available here. This JSON takes precedence over the simplified form and model preferences.'),
                        cyui.icon.code if cyui.icons_available() else '')
        if self.runtime is None:
            cyui.empty_state(tr('Runtime unavailable'))
            return
        if self.future and self.future.done():
            try:
                self.say(json.dumps(self.future.result(), indent=2, ensure_ascii=False), 'success')
            except Exception as exc:
                self.say(str(exc), 'error')
            self.future = None
        if self.job:
            self.job = self.runtime.get_job(self.principal, self.job['jobId'])
        if not imgui.begin_table('##advanced-layout', 2, imgui.TableFlags_.resizable | imgui.TableFlags_.no_saved_settings,
                                 imgui.ImVec2(0.0, imgui.get_content_region_avail().y)):
            return
        try:
            imgui.table_setup_column('operations', imgui.TableColumnFlags_.width_fixed, cyui.dp(300.0))
            imgui.table_setup_column('editor', imgui.TableColumnFlags_.width_stretch, 1.0)
            imgui.table_next_row()
            imgui.table_next_column()
            self.operation_list(cyui, imgui, sui, tr)
            imgui.table_next_column()
            with sui.child('##advanced-editor', (0.0, 0.0)):
                try:
                    self.editor(cyui, imgui, sui, tr)
                except Exception as exc:
                    self.say(str(exc), 'error')
        finally:
            imgui.end_table()

    def operation_list(self, cyui, imgui, sui, tr):
        operations = self.runtime.descriptor['operations']
        _, self.filter = cyui.search_field('##advanced-filter', self.filter, tr('Filter operations'), -1.0)
        cyui.space(4.0)
        needle = self.filter.casefold()
        p = cyui.palette()
        with cyui.scoped_color(imgui.Col_.child_bg, p.bg0), \
                cyui.scoped_var(imgui.StyleVar_.window_padding, cyui.dp2(6.0, 6.0)):
            imgui.begin_child('##advanced-operations', imgui.ImVec2(0.0, 0.0),
                              imgui.ChildFlags_.borders | imgui.ChildFlags_.always_use_window_padding)
        try:
            for index, operation in enumerate(operations):
                name = tr(operation['name'])
                if needle and needle not in (operation['id'] + ' ' + name).casefold():
                    continue
                imgui.push_id(index)
                try:
                    if imgui.selectable('##op', index == self.index, 0,
                                        imgui.ImVec2(0.0, imgui.get_text_line_height() * 2.0 + cyui.dp(6.0)))[0]:
                        self.index = index
                    origin = imgui.get_item_rect_min()
                    width = imgui.get_item_rect_size().x
                    draw = imgui.get_window_draw_list()
                    cyui.clipped_text(draw, imgui.ImVec2(origin.x + cyui.dp(6.0), origin.y + cyui.dp(3.0)),
                                      width - cyui.dp(12.0), p.text, name)
                    with cyui.scoped_font(cyui.mono_font(), 0.85):
                        cyui.clipped_text(draw, imgui.ImVec2(origin.x + cyui.dp(6.0),
                                                             origin.y + cyui.dp(5.0) + imgui.get_text_line_height() / 0.85),
                                          width - cyui.dp(12.0), p.textFaint, operation['id'])
                finally:
                    imgui.pop_id()
        finally:
            imgui.end_child()

    def editor(self, cyui, imgui, sui, tr):
        from ui_common import ROOT, current_recipe, label
        if self.picker is not None and self.picker[0].ready(0):
            picker, target = self.picker
            self.picker = None
            result = picker.result()
            if result:
                target['path'] = result[0]
        operation, state = self.state()
        cyui.heading(tr(operation['name']), 2)
        with cyui.scoped_font(cyui.mono_font(), 0.9):
            cyui.text_faint(operation['id'])
        sui.wrapped_dim(tr(operation['description']))
        cyui.space(4.0)
        if cyui.icon_text_button(cyui.icon.copy, label('Copy operation contract')):
            imgui.set_clipboard_text(json.dumps(operation, indent=2, ensure_ascii=False))
            cyui.notify(tr('Operation contract copied'), 'success')
        imgui.same_line()
        if cyui.icon_text_button(cyui.icon.import_file, label('Import current form')):
            self.restore(current_recipe())
            operation, state = self.state()
        cyui.space(6.0)
        if cyui.begin_section(label('Full input and output schemas'), False):
            sui.json_view('##contract', json.dumps(operation, indent=2, ensure_ascii=False), 200.0)
            cyui.end_section()
        with sui.Card('##parameters', tr('Parameters JSON')):
            with cyui.scoped_font(cyui.mono_font(), 0.95):
                _, state['text'] = imgui.input_text_multiline('##parameters-json', state['text'],
                                                              imgui.ImVec2(-1.0, cyui.dp(220.0)))
        with sui.Card('##invocation', tr('Invocation')):
            with sui.Properties('##invocation-table') as shown:
                if shown:
                    sui.row(tr('Backend ID'))
                    _, state['backend'] = sui.text_row('##backend', state['backend'], 'Default')
                    sui.row(tr('Model ID'))
                    _, state['model'] = sui.text_row('##model', state['model'], 'Default')
                    sui.row(tr('Priority'))
                    imgui.set_next_item_width(-1.17549435e-38)
                    _, state['priority'] = cyui.combo('##priority', state['priority'], [tr(x) for x in PRIORITIES])
                    sui.row(tr('Queue timeout (seconds, empty = default)'))
                    _, state['queue'] = sui.text_row('##queue', state['queue'], 'Default')
                    sui.row(tr('Execution timeout (seconds, empty = default)'))
                    _, state['execution'] = sui.text_row('##execution', state['execution'], 'Default')
        active = bool(self.job and self.job['state'] not in ('Completed', 'Cancelled', 'Failed'))
        with cyui.scoped_disabled(active):
            if cyui.icon_text_button(cyui.icon.play, label('Run exact parameters'), 'primary'):
                options = {key: float(state[field]) for key, field in (('queue_timeout', 'queue'), ('execution_timeout', 'execution'))
                           if state[field].strip()}
                self.job = self.submit(self.principal, self.session, operation['id'], self.payload(),
                                       backend_id=state['backend'], model_id=state['model'],
                                       priority=PRIORITIES[state['priority']], **options)
                self.message = ''
                cyui.notify(tr('Job queued: ') + tr(operation['name']), 'accent')
        imgui.same_line()
        with cyui.scoped_disabled(self.future is not None):
            if cyui.icon_text_button(cyui.icon.check, label('Validate and estimate')):
                self.future = self.executor.submit(self.client.call, 'CanRun', operationId=operation['id'],
                                                   parameters=self.payload(), backendId=state['backend'],
                                                   modelId=state['model'])
        if active:
            imgui.same_line()
            if cyui.button(label('Cancel'), 'danger'):
                self.runtime.cancel(self.principal, self.job['jobId'])
        cyui.space(6.0)
        with sui.Card('##advanced-config', tr('Exact configuration')):
            with sui.Properties('##config-table') as shown:
                if shown:
                    sui.row(tr('Configuration path'))
                    _, state['path'], picker = sui.path_input('##config-path', state['path'],
                                                              filters=['JSON', '*.json'], title='Configuration path')
                    if picker is not None:
                        self.picker = (picker, state)
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save exact configuration')):
                from generation_config import recipe, save
                path = Path(state['path']) if state['path'] else ROOT / 'data/configurations' / (operation['id'] + '-advanced.json')
                save(path, recipe(self.runtime.descriptor, operation['id'], self.payload(), backend=state['backend'],
                                  model=state['model'],
                                  ui_state={'invocation': {k: state[k] for k in ('priority', 'queue', 'execution')}}))
                state['path'] = str(path)
                self.say(str(path), 'success')
                cyui.notify(tr('Configuration saved'), 'success')
            imgui.same_line()
            with cyui.scoped_disabled(not state['path']):
                if cyui.icon_text_button(cyui.icon.open_file, label('Load configuration')):
                    from generation_config import load
                    self.restore(load(state['path'], self.runtime.descriptor))
        if self.job:
            import studio_ui
            with sui.Card('##advanced-job', tr('Job')):
                cyui.badge(tr(self.job['state']), studio_ui.state_tone(self.job['state']))
                imgui.same_line()
                with cyui.scoped_font(cyui.mono_font(), 0.9):
                    cyui.text_faint(self.job['jobId'])
                progress = self.job.get('progress') or {}
                if active:
                    percent = progress.get('percent') or 0
                    cyui.progress_bar(percent / 100.0 if percent else -1.0, (-1.0, 0.0), f'{percent:.0f}%')
                if cyui.icon_text_button(cyui.icon.copy, label('Copy job and outputs')):
                    imgui.set_clipboard_text(json.dumps(self.job, indent=2, ensure_ascii=False))
                sui.json_view('##job', json.dumps(self.job, indent=2, ensure_ascii=False), 180.0)
        if self.message:
            tone = self.message_tone
            if tone == 'error':
                sui.message(self.message, 'error')
            else:
                with sui.Card('##advanced-result', tr('Result')):
                    sui.json_view('##result', self.message, 140.0)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.runtime is not None:
            try:
                self.runtime.close_session(self.principal, self.session)
            except Exception:
                pass
