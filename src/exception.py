"""Custom exception that records the file and line where an error happened."""
import sys


class CustomException(Exception):
    def __init__(self, error, detail=sys):
        _, _, tb = detail.exc_info()
        where = f"{tb.tb_frame.f_code.co_filename}:{tb.tb_lineno}" if tb else "unknown"
        super().__init__(f"Error in {where} -> {error}")
