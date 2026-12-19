"""MIT. Serialize Unreal jobs (renders, commandlets, builds) between parallel agents, first come first served.

Usage: ue_lock.py [--label NAME] -- <command ...>
Takes a ticket in $TT_WORK_ROOT\\ue_queue (creation-ordered); waits until it is the oldest live ticket, then takes the
exclusive OS file lock ($TT_WORK_ROOT\\ue_job.lock) and waits until no UnrealEditor/UnrealBuildTool process is running
(covers jobs started without the lock), runs the command and releases. Exit code = the command's.
Wrap several related steps (author -> test renders -> restore) in ONE call (e.g. bash -c "...") so they run atomically.
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(str(WORK_ROOT / 'ue_job.lock'))
QUEUE = Path(str(WORK_ROOT / 'ue_queue'))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def unreal_running():
    from run_coastal_optical_checks import processes
    return any(p['Name'].startswith(('UnrealEditor', 'UnrealBuildTool')) for p in processes())


def alive(pid):
    import ctypes
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)); ctypes.windll.kernel32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def my_turn(ticket):
    for t in sorted(QUEUE.glob('*.ticket')):
        if t == ticket:
            return True
        try:
            pid = int(t.stem.split('_')[1])
        except (IndexError, ValueError):
            continue
        if alive(pid):
            return False
        t.unlink(missing_ok=True)  # stale ticket of a dead waiter
    return True


def main():
    args = sys.argv[1:]
    label = 'job'
    if args[:1] == ['--label']:
        label, args = args[1], args[2:]
    if args[:1] == ['--']:
        args = args[1:]
    QUEUE.mkdir(parents=True, exist_ok=True)
    ticket = QUEUE / f'{time.time_ns():020d}_{os.getpid()}_{"".join(c for c in label if c.isalnum())[:20]}.ticket'
    ticket.write_text(label)
    fh = open(LOCK, 'a+')
    t0 = time.time()
    try:
        while not my_turn(ticket):
            time.sleep(3)
        while True:
            try:
                fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1); break
            except OSError:
                time.sleep(3)
        while unreal_running():
            time.sleep(5)
        ticket.unlink(missing_ok=True)
        print(f'[ue_lock] {label} acquired after {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
        exe = Path(args[0])
        if not exe.is_absolute() and exe.exists():  # CreateProcess does not resolve relative paths with '/'
            args = [str(exe.resolve())] + args[1:]
        code = subprocess.run(args, cwd=os.getcwd(), env=dict(os.environ, TT_UE_LOCK_HELD='1')).returncode
    finally:
        ticket.unlink(missing_ok=True)
        try:
            fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        fh.close()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
