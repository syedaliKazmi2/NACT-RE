"""Paths used by every script. Override with environment variables if needed."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))                       # repository root
HF_CACHE = os.environ.get("HF_CACHE", os.path.join(ROOT, "hf_cache"))     # Hugging Face download cache
# Fine-tuned control checkpoints and GGUF files are referenced by absolute paths in the result files
# (e.g. /home/user/ft/ctl-domain); create those folders, or a symlink to them, when re-running the controls.
