"""VideoStudio presentation helpers built on CyUI. Application code only, never imported by the runtime.

CyUI provides the widgets and the theme; this module assembles them into the studio's own
patterns: page headers, secondary navigation lists, schema-driven property rows, file fields
and job rows. Every visible string goes through ui_common.tr (see locales/studio.json).
"""
from pathlib import Path

import cyui
from imgui_bundle import imgui

from ui_common import tr

ImVec2 = imgui.ImVec2
# Segoe MDL2 'OpenFolderHorizontal': reads as a folder on every Windows 10/11 build.
FOLDER = chr(0xED25)
TERMINAL_STATES = ('Completed', 'Failed', 'Cancelled')
FILE_KINDS = ('File', 'Video', 'Image', 'Directory')
DIAGNOSTIC_PREFIXES = ('inspect_', 'probe_', 'list_', 'diagnose_')
DIAGNOSTIC_WORDS = ('_status', '_list_', '_inspect_', '_validate_', '_diagnose_', '_catalog', 'list_workflows',
                    'list_llm_providers', 'model_library_list', 'server_status')
VIDEO_FILTER = ['Videos', '*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.ts']
IMAGE_FILTER = ['Images', '*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.exr']


class child:
    """with child('##id', (w, h)): a child window that is always ended, even on error."""

    def __init__(self, identifier, size=(0.0, 0.0), child_flags=0, window_flags=0):
        self.args = (identifier, ImVec2(*size), child_flags, window_flags)

    def __enter__(self):
        return imgui.begin_child(*self.args)

    def __exit__(self, *_):
        imgui.end_child()
        return False


def glyph(value, text=''):
    """An icon then a label when the icon font is loaded, the label alone otherwise."""
    if value and cyui.icons_available():
        return value + '  ' + text if text else value
    return text


def value_label(value):
    """The display label of a raw option value: the catalog entry 'enum:<value>' (English base,
    French translation) or the value itself. The value sent to engines never changes."""
    import ui_common
    text = str(value)
    key = 'enum:' + text
    entry = ui_common.catalog.get(key)
    if entry:
        return entry.get(ui_common.preferences.values['language'], entry.get('en', text))
    return text


def state_tone(state):
    return {'Completed': 'success', 'Failed': 'error', 'Cancelled': 'warning', 'Running': 'accent',
            'Queued': 'info', 'Pending': 'info'}.get(state, 'neutral')


def state_colour(state):
    return cyui.tone_colour(state_tone(state)) if state_tone(state) != 'neutral' else cyui.palette().textDim


def is_diagnostic(operation_id):
    return operation_id.startswith(DIAGNOSTIC_PREFIXES) or any(word in operation_id for word in DIAGNOSTIC_WORDS)


def short_name(name):
    """'MiniMax H3 - Generate video' -> 'Generate video': the section already names the family."""
    head, separator, tail = name.partition(' - ')
    return tail if separator and len(head) < 32 else name


def wrapped_dim(text, faint=False):
    if not text:
        return
    p = cyui.palette()
    imgui.push_text_wrap_pos(0.0)
    imgui.text_colored(cyui.vec(p.textFaint if faint else p.textDim), text)
    imgui.pop_text_wrap_pos()


def page_header(title, subtitle='', glyph_value=''):
    """The title of a page: large heading, a short explanation and a divider."""
    if glyph_value and cyui.icons_available():
        with cyui.scoped_font(cyui.ui_font(), 1.5), cyui.scoped_color(imgui.Col_.text, cyui.palette().accent):
            imgui.text_unformatted(glyph_value)
        imgui.same_line(0.0, cyui.dp(10.0))
    cyui.heading(title, 1)
    if subtitle:
        wrapped_dim(subtitle, faint=True)
    cyui.divider(6.0)


def nav_list(identifier, items, current, width=230.0):
    """A secondary navigation column: items are (key, glyph, label, badge) or ('#group', label).

    Returns the key of the selected item. Draws inside its own scrolling child.
    """
    selected = current
    p = cyui.palette()
    with cyui.scoped_color(imgui.Col_.child_bg, p.bg0), \
            cyui.scoped_var(imgui.StyleVar_.child_rounding, cyui.dp(cyui.metrics().rounding_large + 2.0),
                            imgui.StyleVar_.window_padding, cyui.dp2(8.0, 10.0)):
        imgui.begin_child(identifier, ImVec2(cyui.dp(width) if width else 0.0, 0.0),
                          imgui.ChildFlags_.borders | imgui.ChildFlags_.always_use_window_padding)
    try:
        for item in items:
            if item[0] == '#group':
                cyui.sidebar_group(item[1].upper())
                continue
            key, icon_value, text, badge = (*item, '')[:4]
            if cyui.sidebar_item(icon_value, text + '##' + key, key == selected, badge):
                selected = key
    finally:
        imgui.end_child()
    return selected


class Card:
    """with Card('##id', 'Title'): ... a CyUI card that is always closed."""

    def __init__(self, identifier, title='', tone='neutral', height=0.0):
        self.args = (identifier, title, height, tone)

    def __enter__(self):
        identifier, title, height, tone = self.args
        return cyui.begin_card(identifier, title, height, tone)

    def __exit__(self, *_):
        cyui.end_card()
        cyui.space(6.0)
        return False


class Properties:
    """with Properties('##id') as shown: rows of cyui.property(label) + control."""

    def __init__(self, identifier, label_width=0.0):
        self.identifier, self.label_width, self.shown = identifier, label_width, False

    def __enter__(self):
        self.shown = cyui.begin_properties(self.identifier, self.label_width)
        return self.shown

    def __exit__(self, *_):
        if self.shown:
            cyui.end_properties()
        return False


def row(label, help_text=''):
    """A property row; the control that follows fills the value column."""
    cyui.property(label, tr(help_text) if help_text else '')


def path_input(identifier, value, *, hint='', folder=False, filters=None, title=''):
    """A path text field with a folder button. Returns (changed, value, picker or None)."""
    picker = None
    button = imgui.get_frame_height() + cyui.dp(2.0)
    imgui.set_next_item_width(max(cyui.dp(60.0), imgui.get_content_region_avail().x - button
                                  - imgui.get_style().item_spacing.x))
    changed, value = imgui.input_text_with_hint(identifier, tr(hint) if hint else '', value or '')
    imgui.same_line()
    with cyui.scoped_id(identifier):
        if cyui.icon_button(FOLDER if cyui.icons_available() else '...',
                            tr('Select a folder') if folder else tr('Browse')):
            from imgui_bundle import portable_file_dialogs as pfd
            start = str(Path(value).parent) if value and Path(value).parent.is_dir() else ''
            caption = tr(title) if title else tr('Select a folder' if folder else 'Select a file')
            picker = (pfd.select_folder(caption, start) if folder
                      else pfd.open_file(caption, start, filters or [tr('All files'), '*']))
    return changed, value, picker


def text_row(identifier, value, hint='', password=False, multiline=False, height=90.0):
    imgui.set_next_item_width(-1.17549435e-38)
    if multiline:
        with cyui.scoped_font(cyui.mono_font(), 0.95):
            return imgui.input_text_multiline(identifier, value or '', ImVec2(-1.0, cyui.dp(height)))
    flags = imgui.InputTextFlags_.password if password else 0
    return imgui.input_text_with_hint(identifier, tr(hint) if hint else '', value or '', flags)


def combo_row(identifier, options, current, labels=None):
    """A combo over `options` (values); labels are already translated. Returns (changed, value)."""
    options = list(options)
    labels = list(labels) if labels is not None else [str(x) for x in options]
    index = options.index(current) if current in options else 0
    imgui.set_next_item_width(-1.17549435e-38)
    changed, index = cyui.combo(identifier, index, labels)
    return changed, options[index] if options else current


def toggle_row(identifier, value):
    return cyui.toggle_switch(identifier, bool(value))


def json_view(identifier, text, height=160.0):
    with cyui.scoped_font(cyui.mono_font(), 0.92):
        imgui.input_text_multiline(identifier, text, ImVec2(-1.0, cyui.dp(height)),
                                   imgui.InputTextFlags_.read_only)


def message(text, tone='neutral'):
    """A standing message: a callout in the given tone, nothing when empty."""
    if text:
        cyui.callout(tone, text)
        cyui.space(4.0)


def job_row(identifier, title, state, fraction, selected, subtitle=''):
    """A selectable job line: status dot, title, state and a thin progress bar. Returns clicked."""
    p = cyui.palette()
    line = imgui.get_text_line_height()
    height = line * 2.0 + cyui.dp(16.0)
    origin = imgui.get_cursor_screen_pos()
    width = imgui.get_content_region_avail().x
    clicked = imgui.selectable(identifier, selected, 0, ImVec2(width, height))[0]
    draw = imgui.get_window_draw_list()
    colour = state_colour(state)
    pad = cyui.dp(10.0)
    centre = ImVec2(origin.x + pad + cyui.dp(3.0), origin.y + cyui.dp(8.0) + line * 0.5)
    draw.add_circle_filled(centre, cyui.dp(4.0), colour, 16)
    if state == 'Running':
        draw.add_circle(centre, cyui.dp(7.0), cyui.alpha(colour, 0.45), 16, 1.5)
    text_x = origin.x + pad + cyui.dp(14.0)
    state_text = tr(state)
    state_width = imgui.calc_text_size(state_text).x
    cyui.clipped_text(draw, ImVec2(text_x, origin.y + cyui.dp(8.0)),
                      width - (text_x - origin.x) - state_width - pad * 2.0, p.text, title)
    draw.add_text(ImVec2(origin.x + width - pad - state_width, origin.y + cyui.dp(8.0)), colour, state_text)
    if subtitle:
        cyui.clipped_text(draw, ImVec2(text_x, origin.y + cyui.dp(9.0) + line),
                          width - (text_x - origin.x) - pad, p.textFaint, subtitle)
    bar_y = origin.y + height - cyui.dp(6.0)
    bar_min, bar_max = ImVec2(text_x, bar_y), ImVec2(origin.x + width - pad, bar_y + cyui.dp(3.0))
    if state not in TERMINAL_STATES:
        draw.add_rect_filled(bar_min, bar_max, p.bg4, cyui.dp(2.0))
        if fraction > 0.0:
            draw.add_rect_filled(bar_min, ImVec2(bar_min.x + (bar_max.x - bar_min.x) * min(1.0, fraction), bar_max.y),
                                 colour, cyui.dp(2.0))
    return clicked


def small_empty(title, text, glyph_value=''):
    """A compact empty notice for a region that has more content below it."""
    p = cyui.palette()
    with Card('##empty-' + title):
        if glyph_value and cyui.icons_available():
            with cyui.scoped_font(cyui.ui_font(), 1.6), cyui.scoped_color(imgui.Col_.text, p.textFaint):
                imgui.text_unformatted(glyph_value)
            imgui.same_line(0.0, cyui.dp(12.0))
        imgui.begin_group()
        with cyui.scoped_font(cyui.bold_font(), 1.0), cyui.scoped_color(imgui.Col_.text, p.textDim):
            imgui.text_unformatted(title)
        wrapped_dim(text, faint=True)
        imgui.end_group()
