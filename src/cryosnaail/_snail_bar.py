import sys
import time
import random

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

pb = ProgressBar(total=100, snail_type='random')

for i in range(101):
    pb.update(i)
    time.sleep(0.05)
