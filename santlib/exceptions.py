class FileNotFoundError(Exception):
    pass

class InvalidArgumentError(Exception):
    pass

class UnimplementedModuleError(Exception):
    def __init__(self):
        super().__init__('Module function not implemented by module.')