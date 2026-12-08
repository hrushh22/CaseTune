"""Synthetic sources with complete labels: every value written into a source becomes a gold item.

Two pools exist for wording, layout and names. Training uses only the "train" pool; the reporting splits use
only the "unseen" pool, so a model cannot score by remembering a template or a name.
"""
