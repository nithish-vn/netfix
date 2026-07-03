# Dynamic mock module for pyarrow.compute

def dummy_func(*args, **kwargs):
    return None

def __getattr__(name):
    # Dynamically return a dummy function for any requested attribute
    return dummy_func
