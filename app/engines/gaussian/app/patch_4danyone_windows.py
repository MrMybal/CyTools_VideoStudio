from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'runtime/sources/4DAnyone/fdanyone/io.py'
s=p.read_text()
if 'Exclusive kernel handle' in s:raise SystemExit(0)
s=s.replace('import fcntl','try:\n    import fcntl\nexcept ImportError:\n    fcntl = None')
needle='    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o666)'
replacement="""    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes = [wintypes.HANDLE]
        # Exclusive kernel handle; open the reparse point itself, never follow it.
        handle = create(str(lock_path),0xC0000000,0,None,4,0x00200000,None)
        if handle == ctypes.c_void_p(-1).value:
            code=ctypes.get_last_error()
            if code in (32,33):raise FourDAnyoneError(f'Another inference run is using {path}.')
            raise ctypes.WinError(code)
        try:
            if lock_path.lstat().st_file_attributes & 0x400:
                raise FourDAnyoneError('Output lock may not be a reparse point.')
            yield
        finally:close(handle)
        return
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o666)"""
if needle in s:s=s.replace(needle,replacement)
p.write_text(s)
