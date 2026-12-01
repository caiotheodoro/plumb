from .schema import (  # noqa: F401
    ChangeOrder,
    ContractContext,
    ExceptionType,
    Exception_,
    PayApplication,
    Severity,
    SOVLine,
    Task,
    Verdict,
)

# Benchmark version. 0.1: gold figures printed with `:g` (lossy).
# 0.2: gold figures at cent precision. Tasks, signatures, images and
# exception types are identical between the two; only the free-text
# `observed` / `corrected` / `correction` strings differ.
BENCHMARK_VERSION = "0.2"

__all__ = ["BENCHMARK_VERSION", "ChangeOrder", "ContractContext", "ExceptionType", "Exception_",
           "PayApplication", "Severity", "SOVLine", "Task", "Verdict"]