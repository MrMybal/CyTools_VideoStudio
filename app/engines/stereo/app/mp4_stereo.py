"""Write the stereo layout of an MP4 file as a real `st3d` box.

ffmpeg tags the layout in Matroska but not in MP4, and most headsets read the `st3d` box
defined by the spherical video v2 metadata specification. This module inserts that box
into the visual sample entry of the video track and repairs every parent size, plus the
chunk offset table when the moov box precedes the media data.

Pure standard library: it is imported by the front-end and by the worker. Every function
either succeeds and returns a description, or raises Mp4Error and changes nothing.
"""
import os
import shutil
import struct

#: st3d stereo_indication_type values from the specification.
MONOSCOPIC, TOP_BOTTOM, LEFT_RIGHT, STEREO_CUSTOM = 0, 1, 2, 3
STEREO_NAMES = {MONOSCOPIC: 'monoscopic', TOP_BOTTOM: 'top-bottom',
                LEFT_RIGHT: 'left-right', STEREO_CUSTOM: 'stereo-custom'}

#: Visual sample entry types that carry child boxes after the 78 byte header.
VISUAL_ENTRIES = (b'avc1', b'avc3', b'hvc1', b'hev1', b'av01', b'vp09', b'mp4v', b'encv')
VISUAL_ENTRY_HEADER = 78  # bytes after the 8 byte box header, before the child boxes
ST3D_SIZE = 13


class Mp4Error(RuntimeError):
    """The file is not a shape this writer understands; nothing was modified."""


def _boxes(data, start=0, end=None):
    """Yield (type, header_size, box_start, box_end) for one level of boxes."""
    end = len(data) if end is None else end
    offset = start
    while offset + 8 <= end:
        size = struct.unpack('>I', data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        header = 8
        if size == 1:
            if offset + 16 > end:
                raise Mp4Error('Truncated 64 bit box header')
            size = struct.unpack('>Q', data[offset + 8:offset + 16])[0]
            header = 16
        elif size == 0:
            size = end - offset
        if size < header or offset + size > end:
            raise Mp4Error('Box ' + kind.decode('latin-1') + ' declares an impossible size')
        yield kind, header, offset, offset + size
        offset += size


def _find(data, path, start=0, end=None):
    """Resolve a nested path such as (b'moov', b'trak'), returning the first match."""
    for kind, header, box_start, box_end in _boxes(data, start, end):
        if kind != path[0]:
            continue
        if len(path) == 1:
            return header, box_start, box_end
        found = _find(data, path[1:], box_start + header, box_end)
        if found:
            return found
    return None


def _set_size(data, box_start, header, new_size):
    if header == 16:
        data[box_start:box_start + 4] = struct.pack('>I', 1)
        data[box_start + 8:box_start + 16] = struct.pack('>Q', new_size)
    else:
        if new_size > 0xFFFFFFFF:
            raise Mp4Error('A 32 bit box would overflow after the insertion')
        data[box_start:box_start + 4] = struct.pack('>I', new_size)


def _content_start(data, offset=0):
    """Offset of the first child of the box that starts at `offset`."""
    return offset + (16 if struct.unpack('>I', data[offset:offset + 4])[0] == 1 else 8)


def _video_trak(moov):
    """The trak whose media handler is `vide`."""
    for kind, header, start, end in _boxes(moov, _content_start(moov), len(moov)):
        if kind != b'trak':
            continue
        hdlr = _find(moov, (b'mdia', b'hdlr'), start + header, end)
        if not hdlr:
            continue
        handler_header, handler_start, handler_end = hdlr
        payload = moov[handler_start + handler_header:handler_end]
        if len(payload) >= 12 and payload[8:12] == b'vide':
            return header, start, end
    raise Mp4Error('No video track was found in moov')


def _shift_chunk_offsets(moov, delta):
    """Move every chunk offset of every track, once the moov box grew before mdat."""
    moved = 0
    for kind, header, start, end in _boxes(moov, _content_start(moov), len(moov)):
        if kind != b'trak':
            continue
        stbl = _find(moov, (b'mdia', b'minf', b'stbl'), start + header, end)
        if not stbl:
            continue
        stbl_header, stbl_start, stbl_end = stbl
        for child, child_header, child_start, child_end in _boxes(moov, stbl_start + stbl_header,
                                                                  stbl_end):
            body = child_start + child_header
            if child in (b'stco', b'co64'):
                count = struct.unpack('>I', moov[body + 4:body + 8])[0]
                cursor = body + 8
                width = 4 if child == b'stco' else 8
                if cursor + count * width > child_end:
                    raise Mp4Error('Chunk offset table is truncated')
                for index in range(count):
                    position = cursor + index * width
                    if width == 4:
                        value = struct.unpack('>I', moov[position:position + 4])[0] + delta
                        if value > 0xFFFFFFFF:
                            raise Mp4Error('A 32 bit chunk offset would overflow')
                        moov[position:position + 4] = struct.pack('>I', value)
                    else:
                        value = struct.unpack('>Q', moov[position:position + 8])[0] + delta
                        moov[position:position + 8] = struct.pack('>Q', value)
                    moved += 1
    return moved


def _insert_st3d(moov, stereo_mode):
    """Return the patched moov bytes and the number of bytes added.

    The whole chain of parents is resolved on the untouched buffer first. Their start
    offsets do not move, because the insertion happens at the very end of the innermost
    box, so every size can then be repaired in one pass.
    """
    trak_header, trak_start, trak_end = _video_trak(moov)
    chain = []
    cursor_start, cursor_end = trak_start + trak_header, trak_end
    for name in (b'mdia', b'minf', b'stbl', b'stsd'):
        found = _find(moov, (name,), cursor_start, cursor_end)
        if not found:
            raise Mp4Error('The video track has no ' + name.decode('latin-1') + ' box')
        header, start, end = found
        chain.append((start, header, end))
        cursor_start, cursor_end = start + header, end
    stsd_start, stsd_header, stsd_end = chain[-1]
    entry = None
    for kind, header, start, end in _boxes(moov, stsd_start + stsd_header + 8, stsd_end):
        if kind in VISUAL_ENTRIES:
            entry = (header, start, end)
            break
    if entry is None:
        raise Mp4Error('No known visual sample entry in stsd')
    entry_header, entry_start, entry_end = entry
    if entry_start + entry_header + VISUAL_ENTRY_HEADER > entry_end:
        raise Mp4Error('The visual sample entry is too short to carry child boxes')
    for child, _h, _s, _e in _boxes(moov, entry_start + entry_header + VISUAL_ENTRY_HEADER,
                                    entry_end):
        if child == b'st3d':
            raise Mp4Error('This file already carries an st3d box')
    box = struct.pack('>I4sBBBBB', ST3D_SIZE, b'st3d', 0, 0, 0, 0, int(stereo_mode))
    patched = bytearray(moov[:entry_end]) + bytearray(box) + bytearray(moov[entry_end:])
    for start, header, end in [(entry_start, entry_header, entry_end), *chain,
                               (trak_start, trak_header, trak_end)]:
        _set_size(patched, start, header, (end - start) + ST3D_SIZE)
    _set_size(patched, 0, 16 if struct.unpack('>I', patched[0:4])[0] == 1 else 8, len(patched))
    return bytes(patched), ST3D_SIZE


def read_stereo_mode(path):
    """The stereo_mode already written in the file, or None when there is no st3d box."""
    with open(path, 'rb') as stream:
        head = stream.read(4 * 1024 * 1024)
    try:
        index = head.index(b'st3d')
    except ValueError:
        return None
    return head[index + 8] if index + 9 <= len(head) else None


def write_stereo_mode(path, stereo_mode):
    """Insert the st3d box in place. Returns a description of what was written."""
    path = str(path)
    size = os.path.getsize(path)
    with open(path, 'rb') as stream:
        data = stream.read()
    top = list(_boxes(bytearray(data)))
    moov = next((box for box in top if box[0] == b'moov'), None)
    if moov is None:
        raise Mp4Error('No moov box: this is not a readable MP4 file')
    _kind, _header, moov_start, moov_end = moov
    media_after = any(kind == b'mdat' and start > moov_start for kind, _h, start, _e in top)
    patched = bytearray(data[moov_start:moov_end])
    if media_after:
        _shift_chunk_offsets(patched, ST3D_SIZE)
    patched, delta = _insert_st3d(patched, stereo_mode)
    temporary = path + '.st3d.tmp'
    with open(temporary, 'wb') as out:
        out.write(data[:moov_start])
        out.write(patched)
        out.write(data[moov_end:])
    shutil.move(temporary, path)
    written = read_stereo_mode(path)
    if written != int(stereo_mode):
        raise Mp4Error('The st3d box could not be read back after writing')
    return {'box': 'st3d', 'stereoMode': STEREO_NAMES.get(int(stereo_mode), str(stereo_mode)),
            'value': int(stereo_mode), 'bytesAdded': delta,
            'chunkOffsetsShifted': bool(media_after), 'sizeBefore': size,
            'sizeAfter': os.path.getsize(path)}
