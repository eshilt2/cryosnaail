import sys
import time
import random
import os
from contextlib import contextmanager
import shutil
import signal

# def progressbar(it, prefix="", size=60, out=sys.stdout): # Python3.6+
#     count = len(it)
#     start = time.time() # time estimate start
#     def show(j):
#         x = int(size*j/count)
#         # time estimate calculation and string
#         remaining = ((time.time() - start) / j) * (count - j)        
#         mins, sec = divmod(remaining, 60) # limited to minutes
#         time_str = f"{int(mins):02}:{sec:03.1f}"
#         print(f"{prefix}[{u'█'*x}{('.'*(size-x))}] {j}/{count} Est wait {time_str}", end='\r', file=out, flush=True)
#     show(0.1) # avoid div/0 
#     for i, item in enumerate(it):
#         yield item
#         show(i+1)
#     print("\n", flush=True, file=out)

snails = ['_@_/"', 'ˍ@ژ', 'ϊ@','ˍ@у', 'ˍ@ʃ', 'ϊΩ','Ωﻻ', '_@_/', 'Ҩﻻ', 'ˍ@ﻻ']

# def progress_bar(progress, total, snail_type = 'random', length=30):
#     if snail_type == 'random':
#         snail_type = snails[np.random.randint(0,len(snails))]

#     def make_bar():
#         percent = progress / total
#         filled = int(length * percent)
#         if snail_type in ['ϊ@','ϊΩ']:
#             bar = "ꕤ " * (length - filled)  + snail_type + ". " * filled 
#         else:
#             bar = " ." * filled + snail_type + " ꕤ" * (length - filled)

#         sys.stdout.write(f"\r|{bar}| {percent:.0%}")
#         sys.stdout.flush()
#         sys.stdout.write(f"\r|{bar}| {percent:.0%}")
#         sys.stdout.flush()

#         if progress == total:
#             print()  # Move to the next line
#     make_bar()
# total = 100

# for i in range(total + 1):
#     progress_bar(i, total)
#     time.sleep(0.05)

#     import sys
# import time
# import random

class ProgressBar:
    def __init__(self, total, snail_type="random", length=30):
        self.total = total
        self.length = length

        if snail_type == "random":
            self.snail = random.choice(snails)
        else:
            self.snail = snails[snail_type]

    def update(self, progress):
        percent = progress / self.total
        filled = int(self.length * percent)

        if self.snail in ['ϊ@','ϊΩ']:
            bar = "ꕤ " * (self.length - filled) + self.snail + ". " * filled
        else:
            bar = " ." * filled + self.snail + " ꕤ" * (self.length - filled)

        sys.stdout.write(f"\r|{bar}| {percent:.0%}")
        sys.stdout.flush()

        if progress == self.total:
            print()

class ProgressBarTest:
    def __init__(self, total, snail_type="random", length=30):
        self.total = total
        self.length = length
        self._real_stdout = sys.stdout
        if snail_type == "random":
            self.snail = random.choice(snails)
        else:
            self.snail = snails[snail_type]
        self._setup_scroll_region()

    def _setup_scroll_region(self):
        rows = shutil.get_terminal_size().lines
        self._bottom_row = rows
        out = self._real_stdout
        # reserve bottom line: scroll region is rows 1..(rows-1)
        out.write(f"\x1b[1;{rows - 1}r")
        # move cursor into the scrollable area
        out.write(f"\x1b[{rows - 1};1H")
        out.flush()

    def update(self, progress):
        percent = progress / self.total
        filled = int(self.length * percent)
        if self.snail in ['ϊ@', 'ϊΩ']:
            bar = "ꕤ " * (self.length - filled) + self.snail + ". " * filled
        else:
            bar = " ." * filled + self.snail + " ꕤ" * (self.length - filled)

        out = self._real_stdout
        out.write("\x1b7")                      # save cursor position
        out.write(f"\x1b[{self._bottom_row};1H") # jump to bottom row
        out.write("\x1b[2K")                     # clear that line
        out.write(f"|{bar}| {percent:.0%}")
        out.write("\x1b8")                       # restore cursor position
        out.flush()

        if progress == self.total:
            self.reset_scroll_region()

    def reset_scroll_region(self):
        rows = shutil.get_terminal_size().lines
        out = self._real_stdout
        out.write(f"\x1b[1;{rows}r")  # restore full-height scroll region
        out.write(f"\x1b[{rows};1H\n")
        out.flush()

    @contextmanager
    def suppress_output(self):
        # only needed now if you want to silence specific noisy calls;
        # normal prints/subprocess output will just scroll above the bar
        devnull = open(os.devnull, "w")
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            devnull.close()

import time

class ProgressBarTest2:
    def __init__(self, total, snail_type="random", length=30):
        self.total = total
        self.length = length
        self._real_stdout = sys.stdout
        self._start_time = time.time()
        self._active = False
 
        if snail_type == "random":
            self.snail = random.choice(snails)
        else:
            self.snail = snails[snail_type]
 
        self._setup_scroll_region()
        self._install_sigint_handler()
 
    # ---------- terminal / scroll region management ----------
 
    def _setup_scroll_region(self):
        rows = shutil.get_terminal_size().lines
        self._bottom_row = rows
        out = self._real_stdout
        # reserve the bottom line: scrollable region is rows 1..(rows-1)
        out.write(f"\x1b[1;{rows - 1}r")
        out.write(f"\x1b[{rows - 1};1H")
        out.flush()
        self._active = True
 
    def reset_scroll_region(self):
        if not self._active:
            return
        rows = shutil.get_terminal_size().lines
        out = self._real_stdout
        out.write(f"\x1b[1;{rows}r")   # restore full-height scroll region
        out.write(f"\x1b[{rows};1H\n")
        out.flush()
        self._active = False
 
    def _install_sigint_handler(self):
        def handler(signum, frame):
            self.reset_scroll_region()
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, handler)
 
    # ---------- formatting ----------
 
    def _format_eta(self, seconds):
        if seconds < 0 or seconds == float("inf"):
            return "--:--"
        seconds = int(seconds)
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        if h:
            return f"{h:d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"
 
    # ---------- main update ----------
 
    def update(self, progress):
        percent = progress / self.total
        filled = int(self.length * percent)
        if self.snail in ['ϊ@', 'ϊΩ']:
            bar = "ꕤ " * (self.length - filled) + self.snail + ". " * filled
        else:
            bar = " ." * filled + self.snail + " ꕤ" * (self.length - filled)
 
        elapsed = time.time() - self._start_time
        if progress > 0:
            rate = elapsed / progress
            remaining = rate * (self.total - progress)
            eta_str = self._format_eta(remaining)
        else:
            eta_str = "--:--"
 
        line = f"|{bar}| {percent:.0%}  ETA {eta_str}"
 
        out = self._real_stdout
        out.write("\x1b7")                       # save cursor position
        out.write(f"\x1b[{self._bottom_row};1H")  # jump to bottom row
        out.write("\x1b[2K")                      # clear that line
        out.write(line)
        out.write("\x1b8")                        # restore cursor position
        out.flush()
 
        if progress == self.total:
            elapsed_str = self._format_eta(elapsed)
            self.reset_scroll_region()
            out.write(f"|{bar}| {percent:.0%}  (done in {elapsed_str})\n")
            out.flush()
 
    @contextmanager
    def suppress_output(self):
        devnull = open(os.devnull, "w")
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            devnull.close()
