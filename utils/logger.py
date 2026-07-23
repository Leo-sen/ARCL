import os
import numpy as np
import torch
from datetime import datetime

class TeeLogger:
    def __init__(self, file_path, stream):
        self.file_path = file_path
        self.stream = stream
        self.file = open(file_path, 'w', encoding='utf-8')
        self._buf = ""
        self._skip_cr_lines = True

    def write(self, data):
        self.stream.write(data)
        if not data:
            return

        if not self._skip_cr_lines:
            self.file.write(data)
            self.flush()
            return

        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            # If line contains progress bar patterns, discard (don't write to file)
            # progress_bar typically contains: '[', 'Step:', 'Tot:', and many \b backspaces
            if ('Step:' in line) or ('Tot:' in line) or ('\b' in line):
                continue

            if "\r" in line:
                line = line.split("\r")[-1]
            self.file.write(line + "\n")
        self.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def close(self):
        # flush remaining buffered content
        try:
            if self._buf:
                line = self._buf
                if "\r" in line:
                    line = line.split("\r")[-1]
                self.file.write(line)
                self._buf = ""
        except Exception:
            pass
        try:
            self.file.close()
        except Exception:
            pass
