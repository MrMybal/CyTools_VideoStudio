"""Extract the ComfyUI workflow/prompt embedded in an image or video produced by ComfyUI.

PNG: tEXt/iTXt chunks "workflow"/"prompt" (SaveImage). WebP/JPEG: EXIF strings "workflow:{...}" /
"prompt:{...}" (SaveAnimatedWEBP, VHS). MP4/WebM/MKV/GIF: container "comment" tag written by
VHS_VideoCombine (save_metadata). Fallback: scan the raw bytes for a graph object.
"""
import json
import re
from pathlib import Path

IMAGE_EXT = {'.png', '.webp', '.jpg', '.jpeg', '.tif', '.tiff', '.apng', '.avif'}
VIDEO_EXT = {'.mp4', '.webm', '.mkv', '.mov', '.gif', '.m4v', '.avi'}


def parse_json(value):
    if isinstance(value, (bytes, bytearray)):
        for encoding in ('utf-8', 'utf-16', 'latin-1'):
            try: value = value.decode(encoding); break
            except UnicodeDecodeError: continue
    if not isinstance(value, str): return None
    text = value.strip().lstrip('\x00')
    for prefix in ('workflow:', 'prompt:', 'Workflow:', 'Prompt:'):
        if text.startswith(prefix): text = text[len(prefix):].strip()
    try: data = json.loads(text)
    except ValueError: return None
    if isinstance(data, str):
        try: data = json.loads(data)
        except ValueError: return None
    return data if isinstance(data, dict) else None


def classify(found, key, value, source):
    data = parse_json(value)
    if data is None: return
    from comfy_workflow import detect_format
    try: fmt = detect_format(data)
    except ValueError:
        if key == 'workflow' and 'nodes' in data: fmt = 'ui'
        else: return
    slot = 'workflow' if fmt == 'ui' else 'prompt'
    if slot not in found: found[slot] = {'data': data, 'source': source, 'key': str(key)}


def from_image(path, found):
    from PIL import Image, ExifTags
    with Image.open(path) as image:
        for key, value in (getattr(image, 'text', None) or {}).items(): classify(found, key, value, 'png-text')
        for key in ('workflow', 'prompt'):
            if key in image.info and isinstance(image.info[key], (str, bytes)): classify(found, key, image.info[key], 'image-info')
        try: exif = image.getexif()
        except Exception: exif = None
        if exif:
            items = list(exif.items())
            try: items += list(exif.get_ifd(ExifTags.IFD.Exif).items())
            except Exception: pass
            for tag, value in items:
                if isinstance(value, (str, bytes)) and len(value) > 20:
                    text = value.decode('utf-8', 'ignore') if isinstance(value, bytes) else value
                    text = text.replace('UNICODE\x00', '').replace('ASCII\x00\x00\x00', '')
                    classify(found, 'exif:%s' % tag, text, 'exif')
        xmp = image.info.get('xmp')
        if xmp: scan_text(xmp.decode('utf-8', 'ignore') if isinstance(xmp, bytes) else xmp, found, 'xmp')


def from_video(path, found):
    import os
    import subprocess

    ffprobe = os.environ.get('VIDEOSTUDIO_FFPROBE') or 'ffprobe'
    output = subprocess.run([ffprobe, '-v', 'error', '-show_entries', 'format_tags:stream_tags',
                             '-of', 'json', str(path)], capture_output=True, check=True, timeout=30,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    info = json.loads(output.stdout)
    metadata = info.get('format', {}).get('tags', {})
    for stream in info.get('streams', []):
        metadata.update({f'{stream.get("index", "")}:{k}': v for k, v in stream.get('tags', {}).items()})
    for key, value in metadata.items():
        data = parse_json(value)
        if isinstance(data, dict) and ('workflow' in data or 'prompt' in data) and 'nodes' not in data:
            for inner in ('workflow', 'prompt'):
                if inner in data: classify(found, inner, data[inner], 'video-comment')
        else: classify(found, key, value, 'video-metadata')


def scan_text(text, found, source):
    decoder = json.JSONDecoder()
    for marker in ('{"last_node_id"', '{"id":', '{"nodes"'):
        start = 0
        while 'workflow' not in found:
            index = text.find(marker, start)
            if index < 0: break
            try:
                data, _ = decoder.raw_decode(text[index:index + 50 * 1024 * 1024])
                if isinstance(data, dict) and isinstance(data.get('nodes'), list): classify(found, 'workflow', json.dumps(data), source)
            except ValueError: pass
            start = index + 1
    match = re.search(r'"prompt"\s*:\s*"', text)
    if match and 'prompt' not in found:
        try:
            value, _ = decoder.raw_decode(text[match.end() - 1:])
            classify(found, 'prompt', value, source)
        except ValueError: pass


def extract(path, *, max_scan_bytes=256 * 1024 ** 2):
    """Return {'workflow': {...}|None, 'prompt': {...}|None, 'sources': {...}}."""
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(str(path))
    found, errors = {}, []
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXT:
        try: from_image(path, found)
        except Exception as exc: errors.append('image: ' + str(exc))
    if suffix in VIDEO_EXT or (suffix not in IMAGE_EXT and not found):
        try: from_video(path, found)
        except Exception as exc: errors.append('video: ' + str(exc))
    if 'workflow' not in found and path.stat().st_size <= max_scan_bytes:
        try: scan_text(path.read_bytes().decode('latin-1'), found, 'raw-scan')
        except Exception as exc: errors.append('scan: ' + str(exc))
    return {'workflow': found.get('workflow', {}).get('data'), 'prompt': found.get('prompt', {}).get('data'),
            'sources': {k: {'source': v['source'], 'key': v['key']} for k, v in found.items()}, 'errors': errors, 'file': str(path)}
