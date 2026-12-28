"""예측 실행이 쓰는 메모리에 상한을 건다.

CPU에서 큰 묶음을 한 번에 넣으면 메모리를 다 써서 컴퓨터 전체가 느려진다. 상한을 넘는
할당은 실패하게 해서, 그 전에 작업이 오류로 끝나게 한다.
"""

import ctypes
import sys


def total_memory() -> int:
    """물리 메모리의 전체 크기(바이트)."""
    if sys.platform == "win32":

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("rest", ctypes.c_ulonglong * 6),
            ]

        status = Status()
        status.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("메모리 크기를 읽지 못함")
        return int(status.total)
    import os

    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def limit_memory(fraction: float) -> int:
    """이 프로세스가 할당할 수 있는 메모리를 전체의 fraction으로 제한한다. 상한(바이트)을 돌려준다.

    Windows에서는 작업 개체(Job Object)의 프로세스 메모리 상한을, 그 밖에서는 주소 공간
    상한을 쓴다. 상한을 넘는 할당은 MemoryError로 실패한다.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction은 0보다 크고 1 이하여야 함")
    limit = int(total_memory() * fraction)
    if sys.platform != "win32":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        return limit

    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x00000100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = limit
    # 9 = JobObjectExtendedLimitInformation
    if not kernel.SetInformationJobObject(
        job, 9, ctypes.byref(info), ctypes.sizeof(info)
    ) or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise OSError(f"메모리 상한을 걸지 못함: {ctypes.get_last_error()}")
    return limit
