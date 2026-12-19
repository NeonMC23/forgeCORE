# Import-only stub for gguf-py metadata when PyYAML is unavailable; fixture writing does not use YAML.
def safe_load(*args, **kwargs):
    return {}
