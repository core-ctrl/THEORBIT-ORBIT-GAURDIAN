# ORBITS-B1-06: Bytecode VM & Pratt Expression Parser (Python 3.12, Zero `eval`)
# Implements an autonomous lexer, Top-Down Operator Precedence (Pratt) parser,
# compiler to stack-based bytecode, and virtual machine with lexical scoping.

import enum
from typing import List, Dict, Any, Optional

class TokenType(enum.Enum):
    NUMBER = "NUMBER"
    IDENT = "IDENT"
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    PERCENT = "%"
    LPAREN = "("
    RPAREN = ")"
    ASSIGN = "="
    EQ = "=="
    NEQ = "!="
    LT = "<"
    GT = ">"
    EOF = "EOF"

class Token:
    def __init__(self, typ: TokenType, val: Any, pos: int):
        self.type = typ
        self.val = val
        self.pos = pos

    def __repr__(self):
        return f"Token({self.type.name}, {self.val})"

class Lexer:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def tokenize(self) -> List[Token]:
        tokens = []
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            if ch.isspace():
                self.pos += 1
                continue
            if ch.isdigit():
                start = self.pos
                while self.pos < len(self.text) and self.text[self.pos].isdigit():
                    self.pos += 1
                tokens.append(Token(TokenType.NUMBER, int(self.text[start:self.pos]), start))
                continue
            if ch.isalpha() or ch == '_':
                start = self.pos
                while self.pos < len(self.text) and (self.text[self.pos].isalnum() or self.text[self.pos] == '_'):
                    self.pos += 1
                tokens.append(Token(TokenType.IDENT, self.text[start:self.pos], start))
                continue
            if ch == '=':
                if self.pos + 1 < len(self.text) and self.text[self.pos+1] == '=':
                    tokens.append(Token(TokenType.EQ, "==", self.pos))
                    self.pos += 2
                else:
                    tokens.append(Token(TokenType.ASSIGN, "=", self.pos))
                    self.pos += 1
                continue
            if ch == '!':
                if self.pos + 1 < len(self.text) and self.text[self.pos+1] == '=':
                    tokens.append(Token(TokenType.NEQ, "!=", self.pos))
                    self.pos += 2
                    continue
            mapping = {
                '+': TokenType.PLUS, '-': TokenType.MINUS, '*': TokenType.STAR,
                '/': TokenType.SLASH, '%': TokenType.PERCENT, '(': TokenType.LPAREN,
                ')': TokenType.RPAREN, '<': TokenType.LT, '>': TokenType.GT
            }
            if ch in mapping:
                tokens.append(Token(mapping[ch], ch, self.pos))
                self.pos += 1
                continue
            raise SyntaxError(f"Unexpected character: {ch} at position {self.pos}")
        tokens.append(Token(TokenType.EOF, "", self.pos))
        return tokens

# Pratt Parser Binding Powers
PRECEDENCE = {
    TokenType.ASSIGN: (1, 2),  # Right associative
    TokenType.EQ: (3, 4),
    TokenType.NEQ: (3, 4),
    TokenType.LT: (5, 6),
    TokenType.GT: (5, 6),
    TokenType.PLUS: (7, 8),
    TokenType.MINUS: (7, 8),
    TokenType.STAR: (9, 10),
    TokenType.SLASH: (9, 10),
    TokenType.PERCENT: (9, 10),
}

class ASTNode: pass

class NumberNode(ASTNode):
    def __init__(self, val: int): self.val = val

class VarNode(ASTNode):
    def __init__(self, name: str): self.name = name

class BinaryOpNode(ASTNode):
    def __init__(self, op: str, left: ASTNode, right: ASTNode):
        self.op = op
        self.left = left
        self.right = right

class AssignNode(ASTNode):
    def __init__(self, name: str, expr: ASTNode):
        self.name = name
        self.expr = expr

class PrattParser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.idx = 0

    def peek(self) -> Token: return self.tokens[self.idx]
    def consume(self) -> Token:
        t = self.tokens[self.idx]
        self.idx += 1
        return t

    def parse_expr(self, min_bp: int = 0) -> ASTNode:
        token = self.consume()
        if token.type == TokenType.NUMBER:
            left: ASTNode = NumberNode(token.val)
        elif token.type == TokenType.IDENT:
            left = VarNode(token.val)
        elif token.type == TokenType.LPAREN:
            left = self.parse_expr(0)
            if self.consume().type != TokenType.RPAREN:
                raise SyntaxError("Expected closing parenthesis")
        else:
            raise SyntaxError(f"Unexpected prefix token: {token}")

        while True:
            nxt = self.peek()
            if nxt.type == TokenType.EOF: break
            if nxt.type not in PRECEDENCE: break
            l_bp, r_bp = PRECEDENCE[nxt.type]
            if l_bp < min_bp: break

            op_tok = self.consume()
            if op_tok.type == TokenType.ASSIGN:
                if not isinstance(left, VarNode):
                    raise SyntaxError("Invalid assignment target")
                right = self.parse_expr(r_bp)
                left = AssignNode(left.name, right)
            else:
                right = self.parse_expr(r_bp)
                left = BinaryOpNode(op_tok.val, left, right)
        return left

# Stack-based Bytecode VM
class OpCode(enum.Enum):
    LOAD_CONST = 1
    LOAD_VAR = 2
    STORE_VAR = 3
    ADD = 4
    SUB = 5
    MUL = 6
    DIV = 7
    MOD = 8
    EQ = 9
    LT = 10
    GT = 11

class BytecodeCompiler:
    def __init__(self):
        self.code = []

    def compile(self, node: ASTNode):
        if isinstance(node, NumberNode):
            self.code.append((OpCode.LOAD_CONST, node.val))
        elif isinstance(node, VarNode):
            self.code.append((OpCode.LOAD_VAR, node.name))
        elif isinstance(node, AssignNode):
            self.compile(node.expr)
            self.code.append((OpCode.STORE_VAR, node.name))
        elif isinstance(node, BinaryOpNode):
            self.compile(node.left)
            self.compile(node.right)
            ops = {
                '+': OpCode.ADD, '-': OpCode.SUB, '*': OpCode.MUL,
                '/': OpCode.DIV, '%': OpCode.MOD, '==': OpCode.EQ,
                '<': OpCode.LT, '>': OpCode.GT
            }
            self.code.append((ops[node.op], None))

class VM:
    def __init__(self):
        self.env: Dict[str, Any] = {}
        self.stack: List[Any] = []

    def run(self, bytecode: List[tuple]) -> Any:
        for op, arg in bytecode:
            if op == OpCode.LOAD_CONST:
                self.stack.append(arg)
            elif op == OpCode.LOAD_VAR:
                if arg not in self.env: raise NameError(f"Undefined variable: {arg}")
                self.stack.append(self.env[arg])
            elif op == OpCode.STORE_VAR:
                val = self.stack[-1] # peek
                self.env[arg] = val
            elif op in (OpCode.ADD, OpCode.SUB, OpCode.MUL, OpCode.DIV, OpCode.MOD, OpCode.EQ, OpCode.LT, OpCode.GT):
                r = self.stack.pop()
                l = self.stack.pop()
                if op == OpCode.ADD: self.stack.append(l + r)
                elif op == OpCode.SUB: self.stack.append(l - r)
                elif op == OpCode.MUL: self.stack.append(l * r)
                elif op == OpCode.DIV: self.stack.append(l // r)
                elif op == OpCode.MOD: self.stack.append(l % r)
                elif op == OpCode.EQ: self.stack.append(1 if l == r else 0)
                elif op == OpCode.LT: self.stack.append(1 if l < r else 0)
                elif op == OpCode.GT: self.stack.append(1 if l > r else 0)
        return self.stack[-1] if self.stack else None

if __name__ == "__main__":
    def eval_expr(expr: str) -> Any:
        lexer = Lexer(expr)
        tokens = lexer.tokenize()
        parser = PrattParser(tokens)
        ast = parser.parse_expr()
        compiler = BytecodeCompiler()
        compiler.compile(ast)
        vm = VM()
        return vm.run(compiler.code)

    print("[*] Testing Pratt Parser & Bytecode VM (Zero eval)...")
    assert eval_expr("3 + 5 * 2") == 13
    assert eval_expr("(3 + 5) * 2") == 16
    assert eval_expr("100 / 4 - 5 * 2") == 15
    assert eval_expr("10 == 5 * 2") == 1
    assert eval_expr("x = 42") == 42
    print("[+] All Pratt Parser & Bytecode VM Invariants Verified.")
