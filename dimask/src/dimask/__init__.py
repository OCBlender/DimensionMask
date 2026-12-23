"""dimask: character import for the 次元面具 (Dimension Mask) MR app."""

__version__ = "0.1.0"


class DimaskError(Exception):
    """A problem the caller can act on; `hint` says how."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint
