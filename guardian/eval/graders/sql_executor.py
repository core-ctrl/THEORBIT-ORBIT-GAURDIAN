"""
Orbit Guardian Evaluation Engine - Executable SQL Grader
Runs candidate SQL queries against an in-memory SQLite database and compares
output rows with reference answers.
"""

import sqlite3
import re
from typing import Dict, Any, List

class ExecutableSQLGrader:
    @staticmethod
    def grade(
        student_sql: str,
        setup_script: str,
        reference_sql: str
    ) -> Dict[str, Any]:
        """
        Executes setup_script, runs student_sql and reference_sql on SQLite in-memory DB,
        and verifies identical row results.
        """
        # Extract SQL query from markdown if present
        sql_clean = student_sql
        if "```sql" in student_sql:
            sql_clean = student_sql.split("```sql")[1].split("```")[0]
        elif "```" in student_sql:
            sql_clean = student_sql.split("```")[1]

        # Extract only the SELECT or actionable query statement
        matches = re.findall(r"(SELECT\s+[\s\S]+?;)", sql_clean, re.IGNORECASE)
        query_to_run = matches[0] if matches else sql_clean.strip()

        conn = sqlite3.connect(":memory:")
        cursor = conn.cursor()

        try:
            # 1. Run schema and seed script
            cursor.executescript(setup_script)

            # 2. Run reference query to obtain gold standard rows
            cursor.execute(reference_sql)
            expected_rows = cursor.fetchall()

            # 3. Run candidate query
            cursor.execute(query_to_run)
            actual_rows = cursor.fetchall()

            passed = (actual_rows == expected_rows)
            return {
                "passed": passed,
                "score": 20.0 if passed else 0.0,
                "expected": expected_rows,
                "actual": actual_rows,
                "error": None if passed else "Query output does not match expected result"
            }
        except Exception as e:
            return {
                "passed": False,
                "score": 0.0,
                "error": f"{type(e).__name__}: {str(e)}"
            }
        finally:
            conn.close()
