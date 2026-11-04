#!/usr/bin/env python3
"""
Limit the host DRAM that the operating system can use as a file cache, by locking (mlock) most of it.

Why: the expert weights of Qwen3-30B-A3B take about 57 GB on the SSD. If the machine has more free RAM than that, the
operating system keeps the expert files in its page cache after the first read, expert "loads from SSD" are then served
from RAM, and the benefit of CECAR (fewer expert loads) is hardly visible. The paper emulates an on-device system by
leaving only about 1 GB of DRAM to the OS; this script does the same on a bigger machine.

    sudo python3 Src/Demo/lock_dram.py --keep-free-gb 4          # lock everything except ~4 GB (asks for confirmation)
    python3 Src/Demo/lock_dram.py --dry-run                      # only show what would happen

Keep this script running in its own terminal while you use the demo; press Ctrl-C (or kill it) to give the memory back.
The memory is released automatically when the script ends. Locking needs root, or a memlock limit that is high enough
(ulimit -l). Everything else on the machine will have only the remaining memory, so close other programs first.
"""
import argparse
import ctypes
import ctypes.util
import mmap
import os
import signal
import sys
import time

GB = 1024 ** 3
CHUNK = 256 * 1024 ** 2


def meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, value = line.split(":", 1)
            info[key] = int(value.split()[0]) * 1024
    return info


def main():
    ap = argparse.ArgumentParser(description="Lock most of the host DRAM so that the OS cannot cache the expert files.")
    ap.add_argument("--keep-free-gb", type=float, default=4.0,
                    help="memory (GB) that stays available to the system and to the demo itself (default 4; the paper used about 1)")
    ap.add_argument("--lock-gb", type=float, default=None, help="lock exactly this many GB instead (never goes below --keep-free-gb)")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()

    mi = meminfo()
    total, avail = mi["MemTotal"] / GB, mi["MemAvailable"] / GB
    target = args.lock_gb if args.lock_gb is not None else avail - args.keep_free_gb
    target = max(0.0, min(target, avail - args.keep_free_gb))

    print(f"Memory now: total {total:.1f} GB, available {avail:.1f} GB, already locked {mi.get('Mlocked', 0) / GB:.1f} GB")
    print(f"Plan: lock {target:.1f} GB, leaving about {avail - target:.1f} GB for everything else.")
    if args.dry_run or target <= 0:
        print("Nothing locked (dry run)." if args.dry_run else "Nothing to lock: not enough free memory above --keep-free-gb.")
        return
    if not args.yes:
        if input("Everything else on this machine will have only that memory. Continue? [y/N] ").strip().lower() != "y":
            print("Aborted.")
            return

    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    held = []                                                    # (mmap object, address)
    locked = 0
    try:
        while locked < target * GB and not stop["flag"]:
            if meminfo()["MemAvailable"] - CHUNK < args.keep_free_gb * GB:      # never go below the reserve
                print("Reached the reserve limit; stopping the allocation here.")
                break
            m = mmap.mmap(-1, CHUNK)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
            ctypes.memset(addr, 1, CHUNK)                        # touch every page so that it really is resident
            if libc.mlock(addr, CHUNK) != 0:
                err = ctypes.get_errno()
                m.close()
                print(f"mlock failed: {os.strerror(err)}.")
                print("Run this script with sudo, or raise the limit first (as root: ulimit -l unlimited).")
                break
            held.append((m, addr))
            locked += CHUNK
            print(f"\rlocked {locked / GB:6.1f} / {target:.1f} GB", end="", flush=True)
        print()
        if locked == 0:
            return
        print(f"Locked {locked / GB:.1f} GB. Keep this terminal open while you use the demo; Ctrl-C releases the memory.")
        while not stop["flag"]:
            time.sleep(1)
    finally:
        for m, addr in held:
            libc.munlock(addr, CHUNK)
            m.close()
        if held:
            print("Memory released.")


if __name__ == "__main__":
    sys.exit(main())
