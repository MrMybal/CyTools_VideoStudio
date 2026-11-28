"""Dear ImGui mesh viewport; bound only to this UI's authenticated runtime calls."""
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import time
import uuid

_instance=None
FORMATS={'.glb','.gltf','.obj','.ply','.stl','.off'}


def mesh_outputs(value):
    if not isinstance(value,dict):return []
    result=[]
    scene=value.get('scene_file')
    if isinstance(scene,str) and Path(scene).suffix.lower()=='.json' and Path(scene).is_file():
        result.append(scene)
    # Prefer the material/rigged mesh over auxiliary point clouds or source files.
    for key in ('gaussian_file','material_mesh_file','rigged_mesh','mesh_file','mesh','file'):
        path=value.get(key)
        if isinstance(path,str) and Path(path).suffix.lower() in FORMATS and Path(path).is_file():result.append(path)
    result.extend(path for path in value.get('ply_files', [])
                  if isinstance(path, str) and Path(path).suffix.lower() == '.ply' and Path(path).is_file())
    report=value.get('report_file')
    if not result and isinstance(report,str):
        candidate=Path(report).parent/'preview.glb'
        if candidate.is_file():result.append(str(candidate))
    return list(dict.fromkeys(result))


class MeshPanel:
    def __init__(self,runtime,root,actor=None):
        self.runtime=runtime;self.root=Path(root);self.renderer=None;self.pending=False
        self.path='';self.error='';self.mode=0;self.keyboard=0;self.scene=0;self.lighting=0
        self.grid=True;self.wire=False;self.exposure=0.;self.dialog=None;self.focused=False
        self.splat_playing=False;self.reveal=False;self.show_settings=False
        self.tracked={};self.finished=set();self.last_poll=0.;self.test_started=time.monotonic();self.loaded_test_frames=0
        self.settings=self.root/'data/settings/mesh-viewer.json'
        self.test_path=next((arg.split('=',1)[1] for arg in sys.argv if arg.startswith('--ui-test-viewer=')),'')
        self.test=bool(self.test_path)
        try:
            settings=json.loads(self.settings.read_text('utf-8'))
            self.path=settings.get('file','');self.scene=int(settings.get('scene',0));self.lighting=int(settings.get('lighting',0))
            self.keyboard=int(settings.get('keyboard',0))
        except (OSError,ValueError,TypeError):pass
        self.scene=max(0,min(2,self.scene));self.lighting=max(0,min(3,self.lighting));self.keyboard=max(0,min(1,self.keyboard))
        if not self.path:
            try:
                saved=json.loads((self.root/'data/settings/desktop.json').read_text('utf-8'))
                matches=mesh_outputs(saved.get('last_outputs',{})) or mesh_outputs(saved.get('outputs',{}))
                if matches:self.path=matches[0]
            except (OSError,ValueError):pass
        if self.test_path:self.path=self.test_path
        self.pending=bool(self.path)
        if runtime is not None:
            original_submit=runtime.submit;original_get=runtime.get_job
            def submit(principal,session_id,operation_id,parameters,**kwargs):
                if operation_id == 'preview_frame' or (actor is not None and principal.client_id != actor.client_id):
                    return original_submit(principal,session_id,operation_id,parameters,**kwargs)
                if self.renderer:self.renderer.close();self.renderer=None
                job=original_submit(principal,session_id,operation_id,parameters,**kwargs)
                self.tracked[job['jobId']]=principal
                return job
            def get(principal,job_id,*args,**kwargs):
                job=original_get(principal,job_id,*args,**kwargs)
                if actor is None or principal.client_id == actor.client_id:
                    self.observe(job)
                return job
            runtime.submit=submit;runtime.get_job=get

    def observe(self,job):
        if job['state'] not in ('Completed','Failed','Cancelled'):return
        self.tracked.pop(job['jobId'],None)
        if job['jobId'] in self.finished:return
        self.finished.add(job['jobId'])
        if job['state']=='Completed':
            matches=mesh_outputs(job.get('outputs',{}))
            if matches:self.open(matches[0])

    def poll(self):
        if time.monotonic()-self.last_poll<.2:return
        self.last_poll=time.monotonic()
        for job_id,principal in list(self.tracked.items()):
            try:self.runtime.get_job(principal,job_id)
            except Exception as exc:self.error=str(exc)

    def save(self):
        if self.test:return
        self.settings.parent.mkdir(parents=True,exist_ok=True)
        temp=self.settings.with_name(self.settings.name+'.'+uuid.uuid4().hex+'.tmp')
        temp.write_text(json.dumps({'file':self.path,'scene':self.scene,'lighting':self.lighting,'keyboard':self.keyboard}),'utf-8')
        temp.replace(self.settings)

    def open(self,path):
        path=str(Path(path).resolve())
        if self.renderer:
            self.renderer.close();self.renderer=None
        self.path=path;self.error='';self.pending=True;self.reveal=True;self.splat_playing=False
        self.save()

    def tab(self):
        from ui_common import raw,tr,label
        ui=raw()
        flags=ui.TabItemFlags_.set_selected if self.pending or self.test else 0
        opened,_=ui.begin_tab_item(label('3D Viewer'),flags=flags)
        if not opened:return
        self.pending=False
        try:self.draw(ui,tr,label)
        finally:ui.end_tab_item()

    def draw_page(self):
        """The 3D Viewer page of the CyUI desktop."""
        import cyui
        import studio_ui as sui
        from ui_common import raw,tr,label
        self.pending=False
        sui.page_header(tr('3D Viewer'),tr('Inspect meshes and Gaussian scenes. Finished results open here automatically.'),
                        cyui.icon.camera if cyui.icons_available() else '')
        self.draw(raw(),tr,label,styled=True)

    def draw(self,ui,tr,label,styled=False):
        from imgui_bundle import immvision,portable_file_dialogs as pfd
        immvision.use_rgb_color_order()
        if self.dialog is not None and self.dialog.ready(0):
            files=self.dialog.result();self.dialog=None
            if files:self.open(files[0])
        splat=Path(self.path).suffix.lower()=='.json'
        if styled:
            self.toolbar(ui,tr,label,splat)
        else:
            self.plain_controls(ui,tr,label,splat)
        self.viewport(ui,tr,label,splat,styled)

    def plain_controls(self,ui,tr,label,splat):
        if ui.button(label('Open 3D file')):
            self.open_dialog(tr)
        ui.same_line()
        if ui.button(label('Frame mesh (F)')) and self.renderer:
            if splat:self.renderer.reset()
            else:self.renderer.camera.reset()
        if not splat:
            ui.same_line();_,self.wire=ui.checkbox(label('Wireframe'),self.wire)
            ui.same_line();_,self.grid=ui.checkbox(label('Ground / grid'),self.grid)
        ui.set_next_item_width(160);_,self.mode=ui.combo(label('Navigation'),self.mode,[tr('Orbit'),tr('Free camera')])
        ui.same_line();ui.set_next_item_width(150)
        changed,self.scene=ui.combo(label('Scene'),self.scene,[tr('Dark studio'),tr('Light studio'),tr('Outdoor')])
        if changed:self.save()
        if not splat:
            ui.same_line();ui.set_next_item_width(180)
            changed,self.lighting=ui.combo(label('Lighting'),self.lighting,[tr('Studio: three lights'),tr('Sun'),tr('Camera light'),tr('Unlit')])
            if changed:self.save()
        if ui.collapsing_header(label('Lighting and controls')):
            ui.set_next_item_width(160)
            changed,self.keyboard=ui.combo(label('Keyboard layout'),self.keyboard,['WASD','ZQSD'])
            if changed:self.save()
            if not splat:_,self.exposure=ui.slider_float(label('Exposure'),self.exposure,-6.,6.,'%.1f EV')
            if self.renderer and not splat:
                for i in range(1 if self.lighting in (1,2) else 3):
                    ui.push_id('light'+str(i));ui.text(tr(('Key light','Fill light','Rim light')[i]))
                    _,self.renderer.light_positions[i]=ui.drag_float3(label('Direction' if self.lighting==1 else 'Position'),self.renderer.light_positions[i],.05)
                    _,self.renderer.light_colors[i]=ui.color_edit3(label('Color'),self.renderer.light_colors[i])
                    _,self.renderer.light_energy[i]=ui.slider_float(label('Intensity'),self.renderer.light_energy[i],0.,20.)
                    ui.pop_id()
            ui.text_wrapped(tr('WASD / ZQSD or arrows: move. Space / Ctrl: up/down. Q/E (A/E on AZERTY): roll. Shift: faster. Alt: precision. F: frame mesh.'))
        ui.text_wrapped(tr('Left drag: orbit. Right drag: look. Middle drag or Shift+left: pan. Wheel: zoom. Double-click a surface: orbit around that point.'))

    def open_dialog(self,tr):
        from imgui_bundle import portable_file_dialogs as pfd
        self.dialog=pfd.open_file(tr('Open 3D file'),str(self.root/'data'),
                                 [tr('Meshes and Gaussian scenes'),'*.glb *.gltf *.obj *.ply *.stl *.off *.json'])

    def toolbar(self,ui,tr,label,splat):
        import cyui
        import studio_ui as sui
        has_icons=cyui.icons_available()
        if cyui.begin_toolbar('##viewer-toolbar'):
            if cyui.icon_button(chr(0xED25) if has_icons else 'O',tr('Open 3D file')):self.open_dialog(tr)
            ui.same_line()
            if cyui.icon_button(cyui.icon.full_screen if has_icons else 'F',tr('Frame mesh (F)')) and self.renderer:
                if splat:self.renderer.reset()
                else:self.renderer.camera.reset()
            if not splat:
                cyui.toolbar_separator()
                if cyui.icon_button(cyui.icon.tiles if has_icons else 'W',tr('Wireframe'),self.wire):self.wire=not self.wire
                ui.same_line()
                if cyui.icon_button(cyui.icon.grid if has_icons else 'G',tr('Ground / grid'),self.grid):self.grid=not self.grid
            cyui.toolbar_separator()
            _,self.mode=cyui.segmented('##navigation',[tr('Orbit'),tr('Free camera')],self.mode)
            cyui.toolbar_separator()
            changed,self.scene=cyui.combo('##scene',self.scene,[tr('Dark studio'),tr('Light studio'),tr('Outdoor')],cyui.dp(150.0))
            if changed:self.save()
            if not splat:
                ui.same_line()
                changed,self.lighting=cyui.combo('##lighting',self.lighting,[tr('Studio: three lights'),tr('Sun'),tr('Camera light'),tr('Unlit')],cyui.dp(190.0))
                if changed:self.save()
            cyui.toolbar_separator()
            if cyui.icon_button(cyui.icon.settings if has_icons else 'S',tr('Lighting and controls'),self.show_settings):
                self.show_settings=not self.show_settings
            if self.path:
                ui.same_line()
                cyui.align_right(ui.calc_text_size(Path(self.path).name).x+cyui.dp(8.0))
                ui.align_text_to_frame_padding();cyui.text_faint(Path(self.path).name)
        cyui.end_toolbar()
        if self.show_settings:
            cyui.space(4.0)
            with sui.Card('##viewer-settings',tr('Lighting and controls')):
                with sui.Properties('##viewer-props') as shown:
                    if shown:
                        sui.row(tr('Keyboard layout'))
                        changed,self.keyboard=cyui.segmented('##keyboard',['WASD','ZQSD'],self.keyboard)
                        if changed:self.save()
                        if not splat:
                            sui.row(tr('Exposure'))
                            _,self.exposure=cyui.slider_bar('##exposure',self.exposure,-6.,6.,'%.1f EV',-1.0)
                if self.renderer and not splat:
                    for i in range(1 if self.lighting in (1,2) else 3):
                        ui.push_id('light'+str(i));cyui.overline(tr(('Key light','Fill light','Rim light')[i]).upper())
                        _,self.renderer.light_positions[i]=ui.drag_float3(label('Direction' if self.lighting==1 else 'Position'),self.renderer.light_positions[i],.05)
                        _,self.renderer.light_colors[i]=ui.color_edit3(label('Color'),self.renderer.light_colors[i])
                        _,self.renderer.light_energy[i]=ui.slider_float(label('Intensity'),self.renderer.light_energy[i],0.,20.)
                        ui.pop_id()
                sui.wrapped_dim(tr('WASD / ZQSD or arrows: move. Space / Ctrl: up/down. Q/E (A/E on AZERTY): roll. Shift: faster. Alt: precision. F: frame mesh.'),faint=True)
                sui.wrapped_dim(tr('Left drag: orbit. Right drag: look. Middle drag or Shift+left: pan. Wheel: zoom. Double-click a surface: orbit around that point.'),faint=True)
        cyui.space(4.0)

    def viewport(self,ui,tr,label,splat,styled):
        from imgui_bundle import immvision
        if not self.path:
            if styled:
                import cyui
                cyui.empty_state(tr('No 3D file open'),tr('Generate a mesh or open an existing file. Finished meshes open here automatically.'),
                                 cyui.icon.camera if cyui.icons_available() else '')
            else:ui.text_wrapped(tr('Generate a mesh or open an existing file. Finished meshes open here automatically.'))
            return
        if not styled:ui.text_disabled(Path(self.path).name)
        # Release the preview GPU context while this UI is running a model job.
        if self.tracked:
            if self.renderer:self.renderer.close();self.renderer=None
            ui.text_wrapped(tr('Preview paused while a job is running.'));return
        if self.renderer is None and not self.error:
            try:
                if splat:
                    source=self.root/'app/engines/gaussian/app/splat_viewer.py'
                    spec=spec_from_file_location('_studio_splats',source)
                    module=module_from_spec(spec);spec.loader.exec_module(module)
                    self.renderer=module.SplatRenderer(self.path)
                else:
                    from mesh_viewer import Viewer
                    self.renderer=Viewer(self.path)
            except Exception as exc:self.error=str(exc)
        viewer=self.renderer
        if self.error or (viewer and viewer.error):
            from error_text import translate
            ui.text_wrapped(tr('Preview failed: ')+translate(self.error or viewer.error));return
        if viewer is None or viewer.image is None:
            ui.text(tr('Loading 3D model...'));return
        if splat and viewer.is_temporal:
            if ui.button(label('Pause' if self.splat_playing else 'Play')):
                self.splat_playing=not self.splat_playing
            ui.same_line()
            duration=max(.001, viewer.meta.get('duration_seconds', 1.))
            if self.splat_playing:viewer.time=(viewer.time+ui.get_io().delta_time/duration)%1.
            _, seconds=ui.slider_float(label('Time (seconds)'), viewer.time*duration, 0., duration)
            viewer.time=seconds/duration
        avail=ui.get_content_region_avail()
        width=max(240,int(avail.x));height=max(220,int(avail.y)-38)
        scale=min(1.,1600/width,1100/height)
        viewer.size=(max(1,int(width*scale)),max(1,int(height*scale)))
        if splat:viewer.background=((.025,.03,.04),(.6,.64,.68),(.15,.23,.30))[self.scene]
        else:viewer.wireframe=self.wire;viewer.grid=self.grid;viewer.scene=self.scene;viewer.lighting=self.lighting;viewer.exposure=self.exposure
        mouse=immvision.image_display('##cytools-mesh-viewport',viewer.image,image_display_size=(width,height),refresh_image=True)
        hovered=mouse[0]>=0;io=ui.get_io()
        if ui.is_mouse_clicked(0) or ui.is_mouse_clicked(1) or ui.is_mouse_clicked(2):self.focused=hovered
        if hovered:
            ui.set_item_key_owner(ui.Key.mouse_wheel_y)
            if not splat and ui.is_mouse_double_clicked(0):viewer.pick(*mouse)
            if ui.is_mouse_down(2) or (ui.is_mouse_down(0) and io.key_shift):viewer.camera.pan(io.mouse_delta.x,io.mouse_delta.y,height)
            elif ui.is_mouse_down(1):viewer.camera.turn(io.mouse_delta.x,io.mouse_delta.y,in_place=True)
            elif ui.is_mouse_down(0):viewer.camera.turn(io.mouse_delta.x,io.mouse_delta.y,in_place=self.mode==1)
            if io.mouse_wheel:viewer.camera.zoom(io.mouse_wheel,free=self.mode==1)
        if (hovered or self.focused) and not io.want_text_input:
            keys=ui.Key
            down=lambda name: int(ui.is_key_down(getattr(keys,name)))
            forward='w' if self.keyboard==0 else 'z';left='a' if self.keyboard==0 else 'q';roll='q' if self.keyboard==0 else 'a'
            dt=min(io.delta_time,.1);speed=max(viewer.camera.distance,.00001)*dt*(3. if io.key_shift else .15 if io.key_alt else .7)
            viewer.camera.move((down('d')+down('right_arrow')-down(left)-down('left_arrow'))*speed,
                               (down('space')-int(io.key_ctrl))*speed,
                               (down(forward)+down('up_arrow')-down('s')-down('down_arrow'))*speed)
            viewer.camera.roll((down(roll)-down('e'))*dt)
            if ui.is_key_pressed(keys.f):
                if splat:viewer.reset()
                else:viewer.camera.reset()
        if not splat:
            viewer.request()
            ui.text(tr('Triangles: ')+str(viewer.triangles));ui.same_line()
        if viewer.points: ui.text_disabled(f"{tr('Points')}: {viewer.points}")
        if self.test:self.loaded_test_frames+=1

    def check_test(self,runner):
        if not self.test:return
        if self.renderer and self.renderer.error:raise RuntimeError(self.renderer.error)
        if self.error:raise RuntimeError(self.error)
        if time.monotonic()-self.test_started>45:raise RuntimeError('Mesh viewport test timed out')
        if self.loaded_test_frames>=8:
            report=self.root/'data/reports/mesh-viewer-test.json';report.parent.mkdir(parents=True,exist_ok=True)
            report.write_text(json.dumps({'file':self.path,'triangles':self.renderer.triangles,'frames':self.renderer.frames,'viewportFrames':self.loaded_test_frames}),'utf-8')
            runner.app_shall_exit=True

    def close(self):
        if self.dialog:self.dialog.kill()
        if self.renderer:self.renderer.close();self.renderer=None


def install(runtime,root,actor=None):
    global _instance
    config=Path(root)/'app/mesh-viewer.json'
    if not config.is_file():return None
    if not json.loads(config.read_text('utf-8')).get('enabled'):return None
    _instance=MeshPanel(runtime,root,actor)
    return _instance


def draw_tab():
    if _instance is not None:_instance.tab()


def open_scene(path):
    if _instance is not None:_instance.open(path)
