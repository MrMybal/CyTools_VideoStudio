"""The operator's model, engine and component settings, as a CyUI settings page."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
import webbrowser

from cytools_core.runtime import CancellationToken
from imgui_bundle import imgui, portable_file_dialogs as pfd
import cyui

import engine_setup
import model_setup
from restoration_spec import MODEL_PRESETS
from studio_settings import MODEL_CATEGORIES, ROOT, binary, load, restoration_python, save
import studio_ui as sui
from ui_common import label, tr

GAUSSIAN_OPTIONS = (
    ('Reconstruction runtime', 'reconstruction', 'https://github.com/nerfstudio-project/gsplat'),
    ('Temporal depth', 'depth', 'https://huggingface.co/depth-anything/Video-Depth-Anything-Small'),
    ('Inpainting models', 'inpaint', 'https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting'),
    ('SHARP runtime', 'sharp-runtime', 'https://github.com/apple/ml-sharp'),
    ('SHARP checkpoint', 'sharp-model', 'https://github.com/apple/ml-sharp'),
    ('C4G runtime', 'c4g-runtime', 'https://github.com/cvlab-kaist/C4G'),
    ('C4G checkpoint', 'c4g-model', 'https://huggingface.co/mungyeom011/T4GS'),
    ('4DAnyone runtime', '4d-runtime', 'https://github.com/ant-research/4DAnyone'),
    ('4DAnyone checkpoints', '4d-model', 'https://huggingface.co/AntResearch/4DAnyone'),
    ('Register SMPL-X file', '4d-smplx', 'https://smpl-x.is.tue.mpg.de/'),
)
COMFY_MODES = ('installed', 'network', 'managed')
COMFY_MODE_LABELS = ('Existing installation', 'Network server', 'Private instance')


def icon(name):
    return getattr(cyui.icon, name, '') if cyui.icons_available() else ''


def link_button(text, url):
    """A secondary button that opens an official page in the browser."""
    if cyui.icon_text_button(cyui.icon.link, label(text)):
        webbrowser.open(url)


class ComponentsPanel:
    def __init__(self):
        self.settings = load()
        self.draft = {'path': '', 'folder': '', 'url': '', 'name': '', 'hash': '',
                      'category': 0, 'tag': 'v0.36.0', 'torch': 0, 'update_url': '', 'update_hash': '',
                      'restore_build': 0, 'restore_weights': 0, 'restore_folder': '', 'depth_engine': 0,
                      'depth_build': 1, 'depth_pack': 0, 'gaussian': 0, 'smplx': '',
                      'h3_basis': 0, 'h3_secret': '', 'notebook_folder': '', 'prompt_provider': 0, 'prompt_secret': ''}
        self.accepted_model = False
        self.accepted_engine = False
        self.accepted_restore = False
        self.accepted_restore_weights = False
        self.accepted_video_assets = False
        self.confirm_h3 = False
        self.message = ''
        self.message_tone = 'neutral'
        self.dialog = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.cancel = None
        self.downloaded = (0, None)
        self.restart = False
        self.allow_switch = True
        self.page = 'comfy'

    def close(self):
        if self.cancel:
            self.cancel.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)

    # ---- helpers -----------------------------------------------------------------------------

    def say(self, text, tone='success'):
        if tone == 'error':
            from error_text import translate
            text = translate(text)
        self.message, self.message_tone = text, tone
        cyui.notify(text, tone)

    def path_row(self, state, field, text, *, folder=True, filters=None):
        """A property row: label, path field and browse button."""
        sui.row(tr(text))
        changed, state[field], picker = sui.path_input('##' + field, state.get(field, ''), folder=folder,
                                                       filters=filters, title=text)
        if picker is not None:
            self.dialog = (picker, state, field, folder)
        return changed

    def combo_row(self, text, state, key, options, labels=None):
        sui.row(tr(text))
        labels = [tr(x) for x in labels] if labels else [sui.value_label(x) for x in options]
        changed, value = sui.combo_row('##' + key, options, state[key], labels)
        state[key] = value
        return changed

    def index_row(self, text, key, options, labels=None):
        """A combo storing an index in self.draft[key]."""
        sui.row(tr(text))
        imgui.set_next_item_width(-1.17549435e-38)
        _, self.draft[key] = cyui.combo('##' + key, min(self.draft[key], len(options) - 1),
                                        [tr(x) for x in (labels or options)])
        return options[self.draft[key]]

    def accept_row(self, text, value, key):
        sui.row(tr(text))
        return sui.toggle_row('##' + key, value)[1]

    def add_model(self, result):
        locations = self.settings['modelLocations']
        if result not in locations:
            locations.append(result)
        save(self.settings)
        from shared_models import assets
        if assets.hub is not None:
            assets.hub.local_models.start()
        self.say(tr('Model location saved'))

    def start(self, mode, fn, *args):
        self.cancel = CancellationToken()
        self.downloaded = (0, None)
        self.pending = (mode, self.executor.submit(fn, *args, self.cancel, self.progress))
        self.message = ''

    def progress(self, done, total):
        self.downloaded = (done, total)

    def busy(self):
        return self.pending is not None

    # ---- frame -------------------------------------------------------------------------------

    def poll(self):
        if self.dialog and self.dialog[0].ready(0):
            picker, state, key, folder = self.dialog
            selection = picker.result()
            if selection:
                state[key] = selection if folder else selection[0]
            self.dialog = None
        if self.pending and self.pending[1].done():
            mode, future = self.pending
            self.pending = None
            try:
                result = future.result()
                if mode == 'model':
                    self.add_model(result)
                elif mode == 'comfy':
                    self.settings['comfy'].update(result)
                    save(self.settings)
                    self.say(tr('ComfyUI installation ready'))
                elif mode == 'restoration':
                    self.settings['restorationPython'] = result
                    save(self.settings)
                    self.say(tr('GPU restoration environment ready'))
                elif mode == 'engine':
                    self.say(tr(result))
                else:
                    self.say(f"{tr('Update staged')} · {result}")
            except Exception as error:
                self.say(str(error), 'error')

    def transfer(self):
        if not self.pending:
            return
        with sui.Card('##transfer', sui.glyph(cyui.icon.download, tr('Installation in progress')), 'accent'):
            done, total = self.downloaded
            overlay = f'{done / 1024 ** 2:.1f} MiB' + (f' / {total / 1024 ** 2:.1f} MiB' if total else '')
            cyui.progress_bar(done / total if total else -1.0, (-1.0, 0.0), overlay)
            cyui.space(2.0)
            if cyui.button(label('Cancel transfer'), 'danger'):
                self.cancel.cancel()

    def pages(self, mcp_running):
        nvidia = os.name == 'nt'
        ffmpeg = bool(binary('ffmpeg', self.settings))
        restoration = bool(restoration_python(self.settings))
        dot = lambda ok: '' if ok else '!'
        count = len(self.settings['modelLocations'])
        return [
            ('#group', tr('Connections')),
            ('mcp', icon('connect'), tr('Local MCP and SDK'), tr('ON') if mcp_running else ''),
            ('comfy', icon('code'), tr('ComfyUI connection')),
            ('models', icon('library'), tr('Model locations'), str(count) if count else ''),
            ('#group', tr('Engines')),
            ('media', icon('video'), tr('FFmpeg and RTX Video') if nvidia else 'FFmpeg', dot(ffmpeg)),
            ('restoration', icon('brightness'), tr('GPU restoration'), dot(restoration)),
            ('stereo', icon('view'), tr('Depth and stereoscopy')),
            ('gaussian', icon('grid'), tr('Gaussian scenes')),
            ('h3', icon('lightbulb'), tr('MiniMax H3')),
            ('#group', tr('Application')),
            ('updates', icon('sync'), tr('Application updates')),
        ]

    def draw(self, mcp_panel=None, mcp_running=False):
        self.poll()
        sui.page_header(tr('Components'), tr('Connect servers, install optional engines and register model locations. '
                                             'Nothing is downloaded without your explicit action.'), icon('repair'))
        items = self.pages(mcp_running)
        if not imgui.begin_table('##components-layout', 2, imgui.TableFlags_.no_saved_settings,
                                 imgui.ImVec2(0.0, imgui.get_content_region_avail().y)):
            return
        try:
            imgui.table_setup_column('nav', imgui.TableColumnFlags_.width_fixed, cyui.dp(240.0))
            imgui.table_setup_column('content', imgui.TableColumnFlags_.width_stretch, 1.0)
            imgui.table_next_row()
            imgui.table_next_column()
            self.page = sui.nav_list('##components-nav', items, self.page, 0.0)
            imgui.table_next_column()
            with sui.child('##components-content', (0.0, 0.0)):
                self.transfer()
                sui.message(self.message, self.message_tone if self.message_tone != 'success' else 'neutral')
                try:
                    if self.page == 'mcp':
                        if mcp_panel is not None:
                            mcp_panel()
                    else:
                        getattr(self, 'page_' + self.page)()
                except (ValueError, OSError, RuntimeError) as error:
                    self.say(str(error), 'error')
        finally:
            imgui.end_table()

    # ---- pages -------------------------------------------------------------------------------

    def page_comfy(self):
        config = self.settings['comfy']
        with sui.Card('##comfy', sui.glyph(cyui.icon.connect, tr('ComfyUI connection'))):
            sui.wrapped_dim(tr('Use an installed local server, a network endpoint or a private instance managed by VideoStudio.'))
            cyui.space(4.0)
            with sui.Properties('##comfy-props') as shown:
                if shown:
                    self.combo_row('Mode', config, 'mode', list(COMFY_MODES), list(COMFY_MODE_LABELS))
                    if config['mode'] == 'managed':
                        self.path_row(config, 'root', 'ComfyUI checkout')
                        self.path_row(config, 'python', 'Private Python executable', folder=False)
                        self.combo_row('Compute device', config, 'device', ['auto', 'cpu', 'cuda'])
                        self.combo_row('VRAM policy', config, 'memory', ['auto', 'low', 'none'])
                        sui.row(tr('Load installed custom nodes'))
                        _, config['customNodes'] = sui.toggle_row('##custom-nodes', config['customNodes'])
                        for key, title in (('gpuIndex', 'GPU index'), ('ramGiB', 'RAM budget (GiB)'),
                                           ('vramGiB', 'VRAM budget (GiB)')):
                            sui.row(tr(title))
                            imgui.set_next_item_width(-1.17549435e-38)
                            _, config[key] = imgui.input_int('##' + key, int(config[key]))
                            config[key] = max(0, config[key])
                    else:
                        sui.row(tr('Server address'))
                        _, config['url'] = sui.text_row('##url', config['url'], 'http://127.0.0.1:8188')
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save connection'), 'primary'):
                save(self.settings)
                self.say(tr('Settings saved'))
            if config['mode'] != 'managed':
                imgui.same_line()
                if cyui.icon_text_button(cyui.icon.globe, label('Open ComfyUI editor')):
                    from studio_settings import endpoint
                    webbrowser.open(endpoint(config['url'], loopback=config['mode'] == 'installed'))
        with sui.Card('##comfy-install', sui.glyph(cyui.icon.download, tr('Install private ComfyUI'))):
            sui.wrapped_dim(tr('Downloads an official tagged source release and creates a separate Python environment.'))
            cyui.space(4.0)
            torch = list(model_setup.TORCH_OPTIONS)
            with sui.Properties('##comfy-install-props') as shown:
                if shown:
                    sui.row(tr('Release tag'))
                    _, self.draft['tag'] = sui.text_row('##tag', self.draft['tag'])
                    self.index_row('PyTorch build', 'torch', torch)
                    self.accepted_engine = self.accept_row('I accept the engine and dependency licenses',
                                                           self.accepted_engine, 'accept-engine')
            cyui.space(4.0)
            with cyui.scoped_disabled(self.busy() or not self.accepted_engine):
                if cyui.icon_text_button(cyui.icon.download, label('Download and install ComfyUI'), 'primary'):
                    self.start('comfy', model_setup.install_comfy, self.draft['tag'],
                               torch[self.draft['torch']], self.accepted_engine)
            imgui.same_line()
            link_button('Official ComfyUI releases', model_setup.COMFY_REPOSITORY + '/releases')

    def page_models(self):
        categories = ('library', *MODEL_CATEGORIES)
        category = categories[self.draft['category']]
        with sui.Card('##locations', sui.glyph(cyui.icon.library, tr('Model locations'))):
            sui.wrapped_dim(tr('Managed ComfyUI searches these locations when it starts. External servers use their own model libraries.'))
            cyui.space(4.0)
            with sui.Properties('##location-props') as shown:
                if shown:
                    category = self.index_row('Model category', 'category', list(categories))
                    self.path_row(self.draft, 'path', 'Existing model or folder', folder=category == 'library')
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.add, label('Register location'), 'primary'):
                self.add_model(model_setup.model_location(self.draft['path'], category))
            if category != 'library':
                imgui.same_line()
                if cyui.icon_text_button(sui.FOLDER, label('Select folder') + '##model'):
                    self.dialog = (pfd.select_folder(tr('Select folder')), self.draft, 'path', True)
        with sui.Card('##registered', sui.glyph(cyui.icon.list, tr('Registered locations'))):
            locations = self.settings['modelLocations']
            if not locations:
                sui.wrapped_dim(tr('No model location registered yet.'), faint=True)
            elif imgui.begin_table('##locations-table', 3, imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_h
                                   | imgui.TableFlags_.sizing_stretch_prop):
                try:
                    imgui.table_setup_column(tr('Category'), imgui.TableColumnFlags_.width_fixed, cyui.dp(130.0))
                    imgui.table_setup_column(tr('Path'), imgui.TableColumnFlags_.width_stretch)
                    imgui.table_setup_column('##actions', imgui.TableColumnFlags_.width_fixed, imgui.get_frame_height())
                    imgui.table_headers_row()
                    for index, location in enumerate(list(locations)):
                        imgui.push_id(index)
                        try:
                            imgui.table_next_row()
                            imgui.table_next_column()
                            imgui.align_text_to_frame_padding()
                            cyui.badge(location['category'])
                            imgui.table_next_column()
                            imgui.align_text_to_frame_padding()
                            imgui.text_unformatted(location['path'])
                            cyui.tooltip(location['path'])
                            imgui.table_next_column()
                            if cyui.icon_button(cyui.icon.trash if cyui.icons_available() else 'x', tr('Unlink')):
                                locations.pop(index)
                                save(self.settings)
                                break
                        finally:
                            imgui.pop_id()
                finally:
                    imgui.end_table()
        with sui.Card('##download-model', sui.glyph(cyui.icon.download, tr('Download model'))):
            sui.wrapped_dim(tr('Transfers an HTTPS file into the selected folder, resumes interrupted transfers and registers the result.'))
            cyui.space(4.0)
            with sui.Properties('##download-props') as shown:
                if shown:
                    for key, title in (('url', 'Direct HTTPS URL'), ('name', 'Model filename'),
                                       ('hash', 'SHA-256 (optional)')):
                        sui.row(tr(title))
                        _, self.draft[key] = sui.text_row('##' + key, self.draft[key])
                    self.path_row(self.draft, 'folder', 'Download folder (optional)')
                    self.accepted_model = self.accept_row('I accept the model license', self.accepted_model,
                                                          'accept-model')
            if category == 'library':
                sui.message(tr('Choose a model category other than library to download a file.'), 'warning')
            cyui.space(4.0)
            with cyui.scoped_disabled(self.busy() or not self.accepted_model or category == 'library'):
                if cyui.icon_text_button(cyui.icon.download, label('Download and register')):
                    self.start('model', model_setup.download_model, *(self.draft[key] for key in ('url', 'name', 'folder')),
                               category, self.draft['hash'], self.accepted_model)
        with sui.Card('##workflow-links', sui.glyph(cyui.icon.document, tr('Official workflows'))):
            link_button('Wan video workflows', 'https://docs.comfy.org/tutorials/video/wan/wan2_2')
            imgui.same_line()
            link_button('LTX video workflows', 'https://docs.comfy.org/tutorials/video/ltxv/ltxv')

    def license_switch(self):
        with sui.Properties('##accept-assets') as shown:
            if shown:
                self.accepted_video_assets = self.accept_row('I accept the licenses for the component I install',
                                                             self.accepted_video_assets, 'accept-assets')

    def install_button(self, title, function, *args, primary=True):
        with cyui.scoped_disabled(self.busy() or not self.accepted_video_assets):
            if cyui.icon_text_button(cyui.icon.download, label(title), 'primary' if primary else 'secondary'):
                self.start('engine', function, *args, self.accepted_video_assets)

    def page_media(self):
        ffmpeg = binary('ffmpeg', self.settings)
        with sui.Card('##ffmpeg', sui.glyph(cyui.icon.video, 'FFmpeg'), 'neutral' if ffmpeg else 'warning'):
            with sui.Properties('##ffmpeg-props') as shown:
                if shown:
                    self.path_row(self.settings, 'ffmpegBin', 'FFmpeg binaries folder')
                    sui.row(tr('Detected executable'))
                    if ffmpeg:
                        cyui.status_dot(cyui.palette().success)
                        imgui.same_line()
                        imgui.text_wrapped(ffmpeg)
                    else:
                        cyui.status_dot(cyui.palette().warning)
                        imgui.same_line()
                        imgui.text_wrapped(tr('Install FFmpeg or select its existing binaries folder.'))
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save video component settings'), 'primary'):
                save(self.settings)
                self.say(tr('Settings saved'))
            imgui.same_line()
            link_button('Official FFmpeg downloads', 'https://ffmpeg.org/download.html')
            imgui.same_line()
            link_button('FFmpeg license', 'https://ffmpeg.org/legal.html')
        if os.name != 'nt':
            return
        with sui.Card('##nvidia', sui.glyph(cyui.icon.brightness, tr('RTX Video / DLSS and FFmpeg'))):
            sui.wrapped_dim(tr('Availability depends on the GPU and the driver. Each package installs into the private runtime folder.'))
            cyui.space(4.0)
            self.license_switch()
            cyui.space(4.0)
            for title, group in (('Install FFmpeg', 'media'), ('Install RTX Video and CUDA libraries', 'vsr'),
                                 ('Install DLSS and effects', 'effects')):
                self.install_button(title, engine_setup.install_nvidia, group, primary=False)
            cyui.space(4.0)
            link_button('RTX Video SDK', 'https://www.nvidia.com/en-us/geforce/rtx-video-sdk/')
            imgui.same_line()
            link_button('DLSS effects source', 'https://github.com/Merserk/dlss5-visual-enhancer')

    def page_restoration(self):
        linked = restoration_python(self.settings)
        with sui.Card('##restoration', sui.glyph(cyui.icon.brightness, tr('GPU restoration')),
                      'neutral' if linked else 'warning'):
            with sui.Properties('##restoration-props') as shown:
                if shown:
                    self.path_row(self.settings, 'restorationPython', 'Restoration Python executable', folder=False)
                    sui.row(tr('State'))
                    cyui.status_dot(cyui.palette().success if linked else cyui.palette().warning)
                    imgui.same_line()
                    imgui.text_wrapped(str(linked) if linked else tr('Installation required'))
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save restoration environment')):
                save(self.settings)
                self.say(tr('Settings saved'))
            imgui.same_line()
            link_button('Open Google Colab', 'https://colab.research.google.com/')
        with sui.Card('##restoration-install', sui.glyph(cyui.icon.download, tr('Install GPU restoration engine'))):
            builds = list(model_setup.RESTORATION_TORCH_OPTIONS)
            with sui.Properties('##restoration-install-props') as shown:
                if shown:
                    self.index_row('PyTorch build', 'restore_build', builds)
                    self.accepted_restore = self.accept_row('I accept the engine and dependency licenses',
                                                            self.accepted_restore, 'accept-restore')
            cyui.space(4.0)
            with cyui.scoped_disabled(self.busy() or not self.accepted_restore):
                if cyui.icon_text_button(cyui.icon.download, label('Install GPU restoration engine'), 'primary'):
                    self.start('restoration', model_setup.install_restoration, builds[self.draft['restore_build']],
                               self.accepted_restore)
        with sui.Card('##restoration-weights', sui.glyph(cyui.icon.library, tr('Restoration checkpoints'))):
            names = list(MODEL_PRESETS)
            with sui.Properties('##restoration-weight-props') as shown:
                if shown:
                    chosen = self.index_row('Checkpoint', 'restore_weights', names)
                    self.path_row(self.draft, 'restore_folder', 'Download folder (optional)')
                    self.accepted_restore_weights = self.accept_row('I accept the model license',
                                                                    self.accepted_restore_weights, 'accept-weights')
            name, url, digest, license_url = MODEL_PRESETS[names[self.draft['restore_weights']]]
            cyui.space(4.0)
            with cyui.scoped_disabled(self.busy() or not self.accepted_restore_weights):
                if cyui.icon_text_button(cyui.icon.download, label('Download and register')):
                    self.start('model', model_setup.download_model, url, name, self.draft['restore_folder'],
                               'upscale_models', digest, self.accepted_restore_weights)
            imgui.same_line()
            link_button('Open official page / license', license_url)

    def page_stereo(self):
        packs = engine_setup.stereo_packs()
        pack_names = list(packs)
        builds = tuple(engine_setup.STEREO_TORCH)
        pack = pack_names[min(self.draft['depth_pack'], len(pack_names) - 1)] if pack_names else ''
        with sui.Card('##stereo', sui.glyph(cyui.icon.view, tr('Depth and stereoscopy'))):
            with sui.Properties('##stereo-props') as shown:
                if shown:
                    self.path_row(self.settings, 'stereoModelDir', 'Depth and stereo model folder')
                    self.index_row('Depth engine', 'depth_engine', list(engine_setup.DEPTH_ENGINES))
                    self.index_row('PyTorch build', 'depth_build', list(builds))
                    pack = self.index_row('Model pack', 'depth_pack', pack_names) if pack_names else ''
            if pack:
                metadata = packs[pack]
                cyui.space(2.0)
                cyui.text_dim(f"{metadata.get('name', pack)} · {metadata.get('license', '')}")
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save model folders')):
                save(self.settings)
                self.say(tr('Settings saved'))
        with sui.Card('##stereo-install', sui.glyph(cyui.icon.download, tr('Installation'))):
            self.license_switch()
            cyui.space(4.0)
            settings = deepcopy(self.settings)
            build = builds[self.draft['depth_build']]
            self.install_button('Install depth and stereo runtime', engine_setup.install_stereo, 'engine-install',
                                engine_setup.DEPTH_ENGINES[self.draft['depth_engine']], build, settings)
            if pack:
                imgui.same_line()
                self.install_button('Download selected model pack', engine_setup.install_stereo, 'models', pack, build,
                                    settings, primary=False)
            cyui.space(4.0)
            if pack and packs[pack].get('licenseLink'):
                link_button('Selected model license', packs[pack]['licenseLink'])
                imgui.same_line()
            link_button('Depth and stereo source licenses', 'https://github.com/DepthAnything/Video-Depth-Anything')

    def page_gaussian(self):
        with sui.Card('##gaussian', sui.glyph(cyui.icon.grid, tr('Gaussian scenes'))):
            with sui.Properties('##gaussian-props') as shown:
                if shown:
                    self.path_row(self.settings, 'gaussianModelDir', 'Gaussian model folder')
                    self.index_row('Gaussian component', 'gaussian', GAUSSIAN_OPTIONS,
                                   [row[0] for row in GAUSSIAN_OPTIONS])
                    _, action, url = GAUSSIAN_OPTIONS[self.draft['gaussian']]
                    if action == '4d-smplx':
                        self.path_row(self.draft, 'smplx', 'SMPL-X model file', folder=False)
                    self.accepted_video_assets = self.accept_row('I accept the licenses for the component I install',
                                                                 self.accepted_video_assets, 'accept-assets')
            _, action, url = GAUSSIAN_OPTIONS[self.draft['gaussian']]
            cyui.space(4.0)
            if cyui.icon_text_button(cyui.icon.save, label('Save model folders')):
                save(self.settings)
                self.say(tr('Settings saved'))
            imgui.same_line()
            with cyui.scoped_disabled(self.busy() or not self.accepted_video_assets):
                if cyui.icon_text_button(cyui.icon.download, label('Install selected Gaussian component'), 'primary'):
                    self.start('engine', engine_setup.install_gaussian, action, deepcopy(self.settings),
                               self.accepted_video_assets, self.draft['smplx'])
            imgui.same_line()
            link_button('Open official page / license', url)

    def page_h3(self):
        with sui.Card('##h3-bridge', sui.glyph(cyui.icon.cloud, tr('Compute bridge'))):
            sui.wrapped_dim(tr('MiniMax H3 runs on a remote GPU through the bundled notebook. Export it, run it, then paste the bridge connection here.'))
            cyui.space(4.0)
            with sui.Properties('##h3-props') as shown:
                if shown:
                    self.path_row(self.draft, 'notebook_folder', 'Notebook export folder')
                    sui.row(tr('Bridge connection'))
                    _, self.draft['h3_secret'] = sui.text_row('##h3-secret', self.draft['h3_secret'], password=True)
            cyui.space(4.0)
            with cyui.scoped_disabled(not self.draft['notebook_folder']):
                if cyui.icon_text_button(cyui.icon.export_file, label('Export compute notebook')):
                    self.say(str(engine_setup.export_h3_notebook(self.draft['notebook_folder'])))
            imgui.same_line()
            with cyui.scoped_disabled(self.busy() or not self.draft['h3_secret']):
                if cyui.icon_text_button(cyui.icon.save, label('Save bridge connection'), 'primary'):
                    self.start('engine', engine_setup.h3_settings, 'connect', self.draft['h3_secret'])
                    self.draft['h3_secret'] = ''
            imgui.same_line()
            link_button('MiniMax H3 license', 'https://huggingface.co/MiniMaxAI/MiniMax-H3')
        with sui.Card('##h3-license', sui.glyph(cyui.icon.lock, tr('License confirmation'))):
            options = ('Separate MiniMax license covering both locations', 'User and GPU are in the licensed territory')
            with sui.Properties('##h3-license-props') as shown:
                if shown:
                    self.index_row('License basis', 'h3_basis', options)
                    self.confirm_h3 = self.accept_row('I confirm that the selected license basis applies',
                                                      self.confirm_h3, 'confirm-h3')
            cyui.space(4.0)
            with cyui.scoped_disabled(self.busy()):
                with cyui.scoped_disabled(not self.confirm_h3):
                    if cyui.button(label('Save license confirmation')):
                        basis = ('minimax_license', 'applicable_territory')[self.draft['h3_basis']]
                        self.start('engine', engine_setup.h3_settings, 'license', basis)
                        self.confirm_h3 = False
                imgui.same_line()
                if cyui.button(label('Revoke license confirmation'), 'danger'):
                    self.start('engine', engine_setup.h3_settings, 'revoke', '')
        with sui.Card('##h3-prompt', sui.glyph(cyui.icon.edit, tr('Prompt rewriting credentials'))):
            providers = engine_setup.PROMPT_PROVIDERS
            with sui.Properties('##h3-prompt-props') as shown:
                if shown:
                    provider = self.index_row('Prompt provider', 'prompt_provider', list(providers))
                    sui.row(tr('Provider API key'))
                    _, self.draft['prompt_secret'] = sui.text_row('##prompt-secret', self.draft['prompt_secret'],
                                                                  password=True)
            provider = providers[self.draft['prompt_provider']]
            cyui.space(4.0)
            with cyui.scoped_disabled(self.busy()):
                with cyui.scoped_disabled(not self.draft['prompt_secret']):
                    if cyui.button(label('Save provider credentials')):
                        self.start('engine', engine_setup.h3_settings, 'provider-store',
                                   {'provider': provider, 'secret': self.draft['prompt_secret']})
                        self.draft['prompt_secret'] = ''
                imgui.same_line()
                if cyui.button(label('Clear provider credentials'), 'danger'):
                    self.start('engine', engine_setup.h3_settings, 'provider-clear', {'provider': provider})

    def page_updates(self):
        from cyinstaller_bridge import draw
        draw(tr, enabled=not self.busy())
