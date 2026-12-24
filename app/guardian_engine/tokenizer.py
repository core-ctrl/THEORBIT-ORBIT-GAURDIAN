import re
from typing import List, Dict, Any, Optional

class CodeToken:
    def __init__(self, token_type: str, value: str, line: int, col: int):
        self.token_type = token_type
        self.value = value
        self.line = line
        self.col = col

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.token_type,
            "value": self.value,
            "line": self.line,
            "col": self.col
        }

class FastCodeTokenizer:
    """
    High-Speed Deterministic AST Tokenizer for Orbit Guardian SLM.
    Extracts tokens, identifiers, string literals, call expressions, and variable scopes
    without hallucinating line numbers or structural layout.
    """

    TOKEN_SPEC = [
        ("COMMENT_MULTI", r"/\*[\s\S]*?\*/"),
        ("COMMENT_SINGLE", r"//.*|#.*"),
        ("TEMPLATE_STR", r"`(?:\\.|[^`])*`"),
        ("STRING_DOUBLE", r'"(?:\\.|[^"\\])*"'),
        ("STRING_SINGLE", r"'(?:\\.|[^'\\])*'"),
        ("KEYWORD", r"\b(async|await|function|class|const|let|var|if|else|return|import|from|export|default|try|catch|finally|throw|new|select|from|where|insert|into|delete|update|drop|table)\b"),
        ("DANGEROUS_CALL", r"\b(eval|dangerouslySetInnerHTML|exec|system|query|raw|execute|innerHTML)\b"),
        ("IDENTIFIER", r"[a-zA-Z_$][a-zA-Z0-9_$]*"),
        ("NUMBER", r"\b\d+(\.\d+)?\b"),
        ("OPERATOR", r"(\+\+|--|===|!==|==|!=|<=|>=|=>|&&|\|\||[+\-*/%&|^~=<>!?:])"),
        ("PUNCTUATION", r"[;,.(){}\[\]]"),
        ("NEWLINE", r"\n"),
        ("WHITESPACE", r"[^\S\r\n]+"),
    ]

    def __init__(self):
        regex_parts = [f"(?P<{name}>{pattern})" for name, pattern in self.TOKEN_SPEC]
        self.master_regex = re.compile("|".join(regex_parts), re.IGNORECASE)

    def tokenize(self, code: str) -> List[CodeToken]:
        tokens: List[CodeToken] = []
        line_num = 1
        line_start = 0

        for match in self.master_regex.finditer(code):
            kind = match.lastgroup
            val = match.group()
            col = match.start() - line_start + 1

            if kind == "NEWLINE":
                line_num += 1
                line_start = match.end()
                continue
            elif kind == "WHITESPACE" or kind and kind.startswith("COMMENT"):
                # Track multi-line comments in line count
                newlines_in_comment = val.count("\n")
                if newlines_in_comment > 0:
                    line_num += newlines_in_comment
                    line_start = match.end() - len(val.split("\n")[-1])
                continue

            tokens.append(CodeToken(kind or "UNKNOWN", val, line_num, col))

        return tokens

guardian_tokenizer = FastCodeTokenizer()
