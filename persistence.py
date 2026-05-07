# persistence.py

import json
import os

SAVE_PATH = "bot_state.json"

def load_data():
    """Load the entire saved bot state from disk."""
    if os.path.exists(SAVE_PATH):
        with open(SAVE_PATH, "r") as f:
            return json.load(f)
    return {}

def save_data(data):
    """Overwrite the saved bot state with updated data."""
    with open(SAVE_PATH, "w") as f:
        json.dump(data, f, indent=4)
