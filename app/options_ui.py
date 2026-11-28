"""The Options page of the VideoStudio desktop: preferences, configurations, storage and licenses."""
import re
import uuid
import webbrowser

import cyui
from imgui_bundle import imgui

from error_text import translate
import studio_ui as sui
import ui_common as uc
from ui_common import label, tr

_state = {'page': 'interface', 'licenses': '', 'dependencies': '', 'dialog': None}
_records = {}


def icon(name):
    return getattr(cyui.icon, name, '') if cyui.icons_available() else ''


def interface():
    values = uc.preferences.values

    def store():
        uc.preferences.save()
        uc.apply_style()

    with sui.Card('##prefs', tr('Interface preferences')):
        with sui.Properties('##prefs-table') as shown:
            if shown:
                sui.row(tr('Language'))
                changed, index = cyui.segmented('##language', ['English', 'Français'],
                                                ('en', 'fr').index(values['language']))
                if changed:
                    values['language'] = ('en', 'fr')[index]
                    store()
                sui.row(tr('Theme'))
                changed, theme = sui.combo_row('##theme', uc.THEMES, values['theme'], [tr(x) for x in uc.THEME_NAMES])
                if changed:
                    values['theme'] = theme
                    store()
                sui.row(tr('Density'))
                changed, index = cyui.segmented('##density', [tr('Compact'), tr('Comfortable')],
                                                ('compact', 'comfortable').index(values['density']))
                if changed:
                    values['density'] = ('compact', 'comfortable')[index]
                    store()
                sui.row(tr('Text size'))
                changed, scale = cyui.slider_bar('##scale', values['font_scale'], 0.8, 1.6, '%.2fx', -1.0)
                if changed:
                    values['font_scale'] = round(scale, 2)
                    store()
        cyui.space(4.0)
        if cyui.icon_text_button(cyui.icon.undo, label('Reset interface preferences'), 'ghost'):
            uc.preferences.values = dict(uc.DEFAULTS)
            store()
        sui.wrapped_dim(tr('Preferences are saved for this Tool. Model settings and files are not changed.'), faint=True)


def configurations():
    from generation_config import save
    with sui.Card('##configs', tr('Generation configurations')):
        sui.wrapped_dim(tr('Save current settings as versioned JSON. Loading never starts generation. '
                           'Autosaves contain the exact submitted parameters and can be replayed by an AI.'))
        cyui.space(4.0)
        with sui.Properties('##configs-table') as shown:
            if shown:
                sui.row(tr('Autosave on generation'))
                changed, enabled = sui.toggle_row('##autosave', uc.preferences.values.get('autosave_generation'))
                if changed:
                    uc.preferences.values['autosave_generation'] = enabled
                    uc.preferences.save()
                if uc._runtime is not None:
                    operations = uc._runtime.descriptor['operations']
                    candidates = [o['id'] for o in operations if uc.is_generation(o['id'])]
                    names = {o['id']: o['name'] for o in operations}
                    sui.row(tr('Configuration operation'))
                    changed, value = sui.combo_row('##operation', ['', *candidates], uc._configuration_operation,
                                                   [tr('Automatic')] + [tr(names[x]) for x in candidates])
                    if changed:
                        uc._configuration_operation = value
                sui.row(tr('Configuration name'))
                _, uc._configuration_name = sui.text_row('##name', uc._configuration_name)
        cyui.space(4.0)
        if cyui.icon_text_button(cyui.icon.save, label('Save configuration'), 'primary'):
            try:
                name = re.sub(r'[^A-Za-z0-9_.-]+', '_', uc._configuration_name).strip('.') or 'configuration'
                path = uc.ROOT / 'data/configurations' / (name + '-' + uuid.uuid4().hex[:8] + '.json')
                save(path, uc.current_recipe())
                uc._configuration_path = str(path)
                uc._configuration_message = tr('Configuration saved: ') + str(path)
                cyui.notify(tr('Configuration saved'), 'success')
            except Exception as exc:
                uc._configuration_message = tr('Configuration save failed: ') + translate(exc)
                cyui.notify(uc._configuration_message, 'error')
    with sui.Card('##load-config', tr('Load configuration')):
        dialog = _state['dialog']
        if dialog is not None and dialog.ready(0):
            files = dialog.result()
            if files:
                uc._configuration_path = files[0]
            _state['dialog'] = None
        with sui.Properties('##load-table') as shown:
            if shown:
                sui.row(tr('Configuration file'))
                _, uc._configuration_path, picker = sui.path_input(
                    '##config-path', uc._configuration_path, filters=['JSON', '*.json'], title='Load configuration')
                if picker is not None:
                    _state['dialog'] = picker
        cyui.space(4.0)
        with cyui.scoped_disabled(not uc._configuration_path):
            if cyui.icon_text_button(cyui.icon.open_file, label('Load configuration')):
                try:
                    uc.load_current(uc._configuration_path)
                    uc._configuration_message = tr('Configuration loaded. Review the settings before generating.')
                    cyui.notify(uc._configuration_message, 'success')
                except Exception as exc:
                    uc._configuration_message = tr('Configuration load failed: ') + translate(exc)
                    cyui.notify(uc._configuration_message, 'error')
    if uc._configuration_message:
        sui.message(uc._configuration_message)


def record_table(identifier, records, columns, search):
    needle = search.casefold()
    rows = [r for r in records if not needle or needle in ' '.join(str(r.get(k, '')) for k, _ in columns).casefold()]
    if not rows:
        cyui.text_faint(tr('No match'))
        return
    flags = (imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.scroll_y
             | imgui.TableFlags_.sizing_stretch_prop | imgui.TableFlags_.resizable)
    if not imgui.begin_table(identifier, len(columns) + 1, flags, imgui.ImVec2(0.0, imgui.get_content_region_avail().y)):
        return
    try:
        imgui.table_setup_scroll_freeze(0, 1)
        for _, title in columns:
            imgui.table_setup_column(tr(title))
        imgui.table_setup_column('##link', imgui.TableColumnFlags_.width_fixed, imgui.get_frame_height())
        imgui.table_headers_row()
        clipper = imgui.ListClipper()
        clipper.begin(len(rows))
        while clipper.step():
            for index in range(clipper.display_start, clipper.display_end):
                record = rows[index]
                imgui.push_id(index)
                try:
                    imgui.table_next_row()
                    for key, _ in columns:
                        imgui.table_next_column()
                        value = str(record.get(key) or '')
                        imgui.align_text_to_frame_padding()
                        imgui.text_unformatted(tr(value) if value in ('Not declared', 'Tool', 'Engine', 'Model') else value)
                        if key == 'license' and record.get('notes'):
                            cyui.tooltip(str(record['notes']))
                    imgui.table_next_column()
                    url = record.get('url', '')
                    if isinstance(url, str) and url.startswith(('https://', 'http://')):
                        if cyui.icon_button(cyui.icon.link if cyui.icons_available() else '>',
                                            tr('Open official page / license')):
                            webbrowser.open(url)
                finally:
                    imgui.pop_id()
    finally:
        imgui.end_table()


def licenses():
    sui.wrapped_dim(tr('Application, engine and model licenses are separate. Missing information does not grant usage '
                       'rights. See the original license for its exact terms; translated interface labels are not a '
                       'legal translation.'))
    cyui.space(4.0)
    if 'licenses' not in _records:
        _records['licenses'] = uc.license_records()
    _, _state['licenses'] = cyui.search_field('##license-filter', _state['licenses'], tr('Filter licenses'), -1.0)
    cyui.space(4.0)
    record_table('##licenses', _records['licenses'], (('kind', 'Type'), ('name', 'Name'), ('license', 'License')),
                 _state['licenses'])


def dependencies():
    sui.wrapped_dim(tr('License information comes from installed package metadata. A missing or incomplete '
                       'declaration must be checked with the publisher.'))
    cyui.space(4.0)
    if 'dependencies' not in _records:
        _records['dependencies'] = uc.dependency_records()
    _, _state['dependencies'] = cyui.search_field('##dependency-filter', _state['dependencies'],
                                                  tr('Filter packages'), -1.0)
    cyui.space(4.0)
    record_table('##dependencies', _records['dependencies'],
                 (('name', 'Package'), ('version', 'Version'), ('license', 'License')), _state['dependencies'])


def draw_page():
    from installation_ui import model_hub_page, storage_page
    sui.page_header(tr('Options'), tr('Interface, saved configurations, installation storage and licenses.'),
                    icon('settings'))
    items = [('#group', tr('Application')),
             ('interface', icon('colour'), tr('Interface')),
             ('configurations', icon('save'), tr('Configurations')),
             ('storage', icon('folder'), tr('Storage and CUDA')),
             ('models', icon('library'), tr('Shared models')),
             ('#group', tr('Legal')),
             ('licenses', icon('document'), tr('Licenses')),
             ('dependencies', icon('code'), tr('Installed dependencies'))]
    pages = {'interface': interface, 'configurations': configurations,
             'storage': lambda: storage_page(tr, label), 'models': lambda: model_hub_page(tr, label),
             'licenses': licenses, 'dependencies': dependencies}
    if not imgui.begin_table('##options-layout', 2, imgui.TableFlags_.no_saved_settings,
                             imgui.ImVec2(0.0, imgui.get_content_region_avail().y)):
        return
    try:
        imgui.table_setup_column('nav', imgui.TableColumnFlags_.width_fixed, cyui.dp(240.0))
        imgui.table_setup_column('content', imgui.TableColumnFlags_.width_stretch, 1.0)
        imgui.table_next_row()
        imgui.table_next_column()
        _state['page'] = sui.nav_list('##options-nav', items, _state['page'], 0.0)
        imgui.table_next_column()
        with sui.child('##options-content', (0.0, 0.0)):
            pages[_state['page']]()
    finally:
        imgui.end_table()
