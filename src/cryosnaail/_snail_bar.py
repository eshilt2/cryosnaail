import sys
import time
import random
import os
from contextlib import contextmanager
import shutil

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

class SnailBar:
    """A progress bar with a snail that crawls from left to right.

    The bar is redrawn on a single line of the terminal each time
    [`update`][cryosnaail.SnailBar.update] is called, and a newline is printed
    when the work is finished.

    Parameters
    ----------
    total : int
        Number of steps that make up 100%.
    snail_type : {"random"} or int, default "random"
        Which snail to draw: ``"random"`` picks one at each start, or give an
        index from 0 to 9 into the list of ten snails.
    length : int, default 30
        Number of steps drawn in the bar.

    Examples
    --------
    >>> import time, cryosnaail
    >>> bar = cryosnaail.SnailBar(total=100)
    >>> for i in range(101):
    ...     bar.update(i)
    ...     time.sleep(0.05)
    """
    def __init__(self, total, snail_type="random", length=30):
        self.total = total
        self.length = length

        if snail_type == "random":
            self.snail = random.choice(snails)
        else:
            self.snail = snails[snail_type]

    def update(self, progress):
        """Redraw the bar.

        Parameters
        ----------
        progress : int
            Number of steps done so far, between 0 and ``total``. A newline is
            printed once it equals ``total``.
        """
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

class SnailBarStaysInTerminal:
    """A snail progress bar pinned to the bottom line of the terminal.

    Other output, such as ``print`` calls and subprocess output, scrolls above
    the bar instead of pushing it away. It works by reserving the bottom terminal
    line with ANSI escape codes, so it needs a real terminal (not a file or a
    notebook). The bar is created already active: the scroll region is reserved as
    soon as the object is made.

    Parameters
    ----------
    total : int
        Number of steps that make up 100%.
    snail_type : {"random"} or int, default "random"
        Which snail to draw: ``"random"`` or an index from 0 to 9 into the list of
        ten snails [see SnailBar Options].
    length : int, default 30
        Number of steps drawn in the bar.

    Notes
    -----
    The terminal is restored when ``update`` reaches ``total``. If the program
    stops before that, call
    [`reset_scroll_region`][cryosnaail.SnailBarStaysInTerminal.reset_scroll_region]
    or run ``reset`` in the terminal to get the normal scrolling back.

    SnailBar Options
    ----------------

    | `snail_type` | Snail |
    |---|---|
    | 0 | `_@_/"` |
    | 1 | `ˍ@ژ` |
    | 2 | `ϊ@` |
    | 3 | `ˍ@у` |
    | 4 | `ˍ@ʃ` |
    | 5 | `ϊΩ` |
    | 6 | `Ωﻻ` |
    | 7 | `_@_/` |
    | 8 | `[o-hook]ﻻ` |
    | 9 | `ˍ@ﻻ` |

    Examples
    --------
    >>> import time, cryosnaail
    >>> bar = cryosnaail.SnailBarStaysInTerminal(total=100)
    >>> for i in range(101):
    ...     print(f"working on item {i}")
    ...     bar.update(i)
    ...     time.sleep(0.05)
    """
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
        """Redraw the bar on the bottom line.

        Parameters
        ----------
        progress : int
            Number of steps done so far, between 0 and ``total``. When it equals
            ``total`` the terminal's scroll region is restored.
        """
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
        """Give the terminal its full height back for scrolling."""
        rows = shutil.get_terminal_size().lines
        out = self._real_stdout
        out.write(f"\x1b[1;{rows}r")  # restore full-height scroll region
        out.write(f"\x1b[{rows};1H\n")
        out.flush()

    @contextmanager
    def suppress_output(self):
        """Context manager that hides everything printed to ``sys.stdout``.

        Use it with ``with bar.suppress_output():`` around noisy calls.
        """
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
