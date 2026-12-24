"""One run per task id. The OS drops the lock if the process crashes."""
import os
from pathlib import Path


class TaskLocked(RuntimeError):
    pass


class RunLock:
    def __init__(self, directory, task_id):
        self.path = Path(directory) / f"{task_id}.lock"
        self.file = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            self.file = None
            raise TaskLocked(f"task {self.path.stem} is already running")
        return self

    def release(self):
        if self.file:
            self.file.close()       # closing releases the lock; the file itself stays
            self.file = None
