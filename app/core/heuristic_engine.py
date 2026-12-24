import re
from typing import Dict, Any, Optional

class HeuristicDiagnosticEngine:
    """
    Offline Rule-Based Diagnostic Engine for Orbit Guardian.
    Provides instant, deterministic root-cause analysis and code fixes
    without requiring external LLM API credits.
    """

    @staticmethod
    def diagnose(error_type: str, message: str, culprit: Optional[str]) -> Dict[str, str]:
        culprit_str = culprit or "unknown_file:unknown_function"
        combined = f"{error_type} {message}".lower()

        if "division" in combined or "zero" in combined:
            return {
                "root_cause": f"Division by zero evaluated inside `{culprit_str}`.",
                "explanation": (
                    "A mathematical division operation (`/` or `//`) was executed where the denominator evaluated to 0. "
                    "In most runtime engines (Python, Java, Node.js), this triggers an unhandled arithmetic exception."
                ),
                "code_fix": (
                    "```python\n"
                    "# Safe Division Check:\n"
                    "def calculate_ratio(numerator, denominator, default=0.0):\n"
                    "    if not denominator or denominator == 0:\n"
                    "        return default\n"
                    "    return numerator / denominator\n"
                    "```"
                )
            }

        elif any(k in combined for k in ["nullpointer", "none", "attributeerror", "undefined"]):
            return {
                "root_cause": f"Null / None reference dereference in `{culprit_str}`.",
                "explanation": (
                    "Code attempted to read a property or call a method on a variable that evaluated to null or None. "
                    "This commonly happens when a database query, API response, or cache lookup returns empty/None."
                ),
                "code_fix": (
                    "```python\n"
                    "# Defensive Null/None Guard:\n"
                    "record = fetch_record_from_source(record_id)\n"
                    "if record is not None:\n"
                    "    value = record.get_property()\n"
                    "else:\n"
                    "    logger.warning(f'Record not found for {record_id}')\n"
                    "    value = default_fallback\n"
                    "```"
                )
            }

        elif any(k in combined for k in ["keyerror", "indexerror", "index out of range"]):
            return {
                "root_cause": f"Missing key or out-of-bounds offset lookup in `{culprit_str}`.",
                "explanation": (
                    "A dictionary key or list index was accessed directly without verifying that the index or key exists. "
                    "In collections with dynamic sizes, unvalidated indexing causes abrupt application crashes."
                ),
                "code_fix": (
                    "```python\n"
                    "# For Dictionary Lookups:\n"
                    "target_value = collection.get('key_name', default_fallback)\n\n"
                    "# For Array/List Indexing:\n"
                    "if target_index < len(items_list):\n"
                    "    target_value = items_list[target_index]\n"
                    "```"
                )
            }

        elif any(k in combined for k in ["timeout", "deadline", "timed out"]):
            return {
                "root_cause": f"Downstream service network connection or socket timeout in `{culprit_str}`.",
                "explanation": (
                    "A network call or database query exceeded its configured deadline before receiving a response. "
                    "This indicates downstream network saturation, deadlocks, or slow unindexed queries."
                ),
                "code_fix": (
                    "```python\n"
                    "# Resilience with Retries & Circuit Breaking:\n"
                    "import httpx\n"
                    "transport = httpx.AsyncHTTPTransport(retries=3)\n"
                    "async with httpx.AsyncClient(timeout=5.0, transport=transport) as client:\n"
                    "    response = await client.get(service_url)\n"
                    "```"
                )
            }

        elif any(k in combined for k in ["database is locked", "connection refused", "operationalerror"]):
            return {
                "root_cause": f"Database lock contention or pool exhaustion in `{culprit_str}`.",
                "explanation": (
                    "Multiple concurrent workers attempted to acquire exclusive write locks or saturated the connection pool. "
                    "Typical in SQLite under high concurrency or PostgreSQL pool exhaustion without pooling."
                ),
                "code_fix": (
                    "```python\n"
                    "# Use Connection Pooling & Async Queueing:\n"
                    "# Route telemetry writes through an async batch queue rather than direct synchronous commits.\n"
                    "```"
                )
            }

        else:
            return {
                "root_cause": f"Unhandled runtime `{error_type}` in `{culprit_str}`.",
                "explanation": f"An unhandled exception was captured during execution: {message}",
                "code_fix": (
                    "```python\n"
                    "try:\n"
                    "    execute_guarded_operation()\n"
                    "except Exception as exc:\n"
                    "    logger.error(f'Handled failure in {culprit_str}: {exc}', exc_info=True)\n"
                    "    # Graceful degradation logic\n"
                    "```"
                )
            }
