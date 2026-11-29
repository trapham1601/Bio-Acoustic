"""Keep a single live hardware owner per Windows login / POSIX machine.

Opening two instances may make USB video devices black or frozen.
Locks are released by the OS when the process exits, including on crashes.
"""
import os
import tempfile
from pathlib import Path


class AlreadyRunning(RuntimeError):
    pass


class SingleInstance:
    def __init__(self, name='BIO_ACOUSTIC_2_0_CAPTURE'):
        if not name.isascii() or not name.replace('_','').isalnum():
            raise ValueError('Only safe alphanumeric lock names supported')
        self.name = name
        self.handle = None
        self.file = None

    def __enter__(self):
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.CreateMutexW.argtypes = (ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR)
            kernel.CreateMutexW.restype = wintypes.HANDLE
            self.handle = kernel.CreateMutexW(None,False,'Local\\'+self.name)
            if not self.handle:
                raise OSError(ctypes.get_last_error(), 'Could not create singleton mutex')
            if ctypes.get_last_error()==183:  # ERROR_ALREADY_EXISTS
                kernel.CloseHandle(self.handle)
                self.handle=None
                raise AlreadyRunning('Another BIO-ACOUSTIC instance already owns the camera')
        else:
            import fcntl
            lockfile = Path(tempfile.gettempdir())/(self.name+'.lock')
            self.file=open(lockfile,'a+b')
            try:fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                self.file.close();self.file=None
                raise AlreadyRunning('Another BIO-ACOUSTIC instance is running')
        return self

    def __exit__(self,exc_type,exc,tb):
        if self.handle is not None:
            import ctypes
            ctypes.WinDLL('kernel32').CloseHandle(self.handle)
            self.handle=None
        if self.file is not None:
            import fcntl
            fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
            self.file.close();self.file=None
        return False
