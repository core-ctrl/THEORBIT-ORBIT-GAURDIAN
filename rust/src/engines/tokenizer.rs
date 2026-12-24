use fancy_regex::Regex;
use serde::Serialize;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CodeToken {
    #[serde(rename = "type")]
    pub token_type: String,
    pub value: String,
    pub line: usize,
    pub col: usize,
}

const TOKEN_SPEC: &[(&str, &str)] = &[
    ("COMMENT_MULTI", r"/\*[\s\S]*?\*/"),
    ("COMMENT_SINGLE", r"//[^\n]*|#[^\n]*"),
    ("TEMPLATE_STR", r"`(?:\\.|[^`])*`"),
    ("STRING_DOUBLE", r#""(?:\\.|[^"\\])*""#),
    ("STRING_SINGLE", r"'(?:\\.|[^'\\])*'"),
    (
        "KEYWORD",
        r"\b(?:async|await|function|class|const|let|var|if|else|return|import|from|export|default|try|catch|finally|throw|new|select|where|insert|into|delete|update|drop|table)\b",
    ),
    (
        "DANGEROUS_CALL",
        r"\b(?:eval|dangerouslySetInnerHTML|exec|system|query|raw|execute|innerHTML)\b",
    ),
    ("IDENTIFIER", r"[a-zA-Z_$][a-zA-Z0-9_$]*"),
    ("NUMBER", r"\b\d+(?:\.\d+)?\b"),
    (
        "OPERATOR",
        r"(?:\+\+|--|===|!==|==|!=|<=|>=|=>|&&|\|\||[+\-*/%&|^~=<>!?:])",
    ),
    ("PUNCTUATION", r"[;,.(){}\[\]]"),
    ("NEWLINE", r"\n"),
    ("WHITESPACE", r"[^\S\r\n]+"),
];

fn compiled_specs() -> &'static Vec<(&'static str, Regex)> {
    static SPECS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    SPECS.get_or_init(|| {
        TOKEN_SPEC
            .iter()
            .map(|(name, pat)| {
                let anchored = format!("(?i)\\A{pat}");
                (*name, Regex::new(&anchored).unwrap())
            })
            .collect()
    })
}

/// Deterministic AST code tokenizer matching Python `FastCodeTokenizer`.
pub fn tokenize(code: &str) -> Vec<CodeToken> {
    let specs = compiled_specs();
    let mut tokens = Vec::new();
    let mut pos = 0usize;
    let mut line_num = 1usize;
    let mut line_start = 0usize;

    while pos < code.len() {
        let slice = &code[pos..];
        let mut matched_any = false;
        for (kind, re) in specs {
            if let Ok(Some(m)) = re.find(slice) {
                let val = m.as_str();
                let col = code[line_start..pos].chars().count() + 1;
                pos += m.end();

                if *kind == "NEWLINE" {
                    line_num += 1;
                    line_start = pos;
                } else if *kind == "WHITESPACE" || kind.starts_with("COMMENT") {
                    let nl_count = val.bytes().filter(|&b| b == b'\n').count();
                    if nl_count > 0 {
                        line_num += nl_count;
                        let tail = val.rsplit('\n').next().unwrap_or("");
                        line_start = pos - tail.len();
                    }
                } else {
                    tokens.push(CodeToken {
                        token_type: (*kind).to_string(),
                        value: val.to_string(),
                        line: line_num,
                        col,
                    });
                }
                matched_any = true;
                break;
            }
        }
        if !matched_any {
            if let Some(ch) = slice.chars().next() {
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    tokens
}

/// Stable 64-bit FNV-1a token hash (replaces Python's randomized `abs(hash(...))`).
pub fn fnv1a_token_id(token: &str, vocab_size: usize) -> usize {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in token.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    (hash as usize) % vocab_size.max(1)
}
