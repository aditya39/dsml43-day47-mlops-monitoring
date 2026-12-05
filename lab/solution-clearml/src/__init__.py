"""Paket pipeline ML harga rumah (Day 47, versi ClearML)."""
import os

os.environ.setdefault("DO_NOT_TRACK", "true")
# Laptop/container tanpa git: jangan banjiri layar dengan warning GitPython.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
