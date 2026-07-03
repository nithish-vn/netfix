import sys
import types

__version__ = "10.0.0"

_mock_classes = {}

def get_mock_class(name):
    if name not in _mock_classes:
        class MockClass:
            def __init__(self, *args, **kwargs):
                pass
            def __getattr__(self, attr):
                return get_mock_class(attr)
            def __call__(self, *args, **kwargs):
                return self
            def __repr__(self):
                return f"MockClass({name})"
            def __str__(self):
                return f"MockClass({name})"
        MockClass.__name__ = name
        _mock_classes[name] = MockClass
    return _mock_classes[name]

def __getattr__(name):
    # Dynamically resolve any other attribute/submodule as a class
    return get_mock_class(name)

# Metaclass to make isinstance(anything, DataType) always return True
class DataTypeMeta(type):
    def __instancecheck__(cls, instance):
        return True

class DataType(metaclass=DataTypeMeta):
    pass

# Retain specific classes that Streamlit checks
class Table:
    @staticmethod
    def from_pandas(*args, **kwargs):
        return Table()
    def to_pandas(self, *args, **kwargs):
        import pandas as pd
        return pd.DataFrame()
    @property
    def schema(self):
        return get_mock_class("Schema")()

class Schema:
    pass

class MockBuffer:
    def to_pybytes(self):
        return b""

class BufferOutputStream:
    def __init__(self, *args, **kwargs):
        pass
    def getvalue(self):
        return MockBuffer()

class RecordBatchStreamWriter:
    def __init__(self, *args, **kwargs):
        pass
    def write_table(self, *args, **kwargs):
        pass
    def close(self):
        pass

class RecordBatchStreamReader:
    def __init__(self, *args, **kwargs):
        pass
    def read_all(self):
        return Table()

class ArrowTypeError(TypeError):
    pass

class ArrowInvalid(Exception):
    pass

class lib:
    pass

# Dynamic Mock Importer for submodules (e.g. pyarrow.parquet)
class MockModule(types.ModuleType):
    def __getattr__(self, name):
        if name == "compute":
            try:
                import pyarrow.compute as compute
                return compute
            except ImportError:
                pass
        return get_mock_class(name)
    def __call__(self, *args, **kwargs):
        return self

class MockImporter:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("pyarrow."):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return MockModule(spec.name)

    def exec_module(self, module):
        pass

sys.meta_path.append(MockImporter())
