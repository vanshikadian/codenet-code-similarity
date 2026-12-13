"""Per-program feature extraction.

Baseline views reproduce the original pipeline (features.py, FEATURE_VERSION
"python-lexical-ast-v2"): identical decoding, tokenization, docstring removal,
raw / identifier-masked token values and AST counts (node, literal_type, edge,
path2).

New views (this work):
  api      API-aware masking: mask only names the programmer chose (variables,
           parameters, user functions/classes, user attributes); keep builtins,
           imported modules/members (aliases canonicalised), library attribute
           and method names, and keyword-argument names of library calls.
  *_pr     the same token view computed after unused-template pruning
           (unused imports, never-called helper functions/classes, unused pure
           assignments are removed iteratively) and ast.unparse normalisation.
  *_np     unparse normalisation only (no pruning) - ablation control.
  wl       Weisfeiler-Lehman AST subtree features (h = 0..H) whose node labels
           carry API spellings (Name:print, Attr:append, kw:key) and constant
           types, with user identifiers abstracted.
  lit      literal view: normalised string literals and constant-folded numbers
           (10**9+7, 1000000007 and int(1e9+7) map to the same feature).
  ident    identifier sub-word view: user-chosen names split on snake/camel case.
"""
from __future__ import annotations

import ast
import hashlib
import io
import keyword
import math
import re
import tokenize
import warnings
from collections import Counter

LAYOUT = frozenset((tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT))
IGNORED = frozenset((tokenize.ENCODING, tokenize.ENDMARKER, tokenize.COMMENT, tokenize.NL))
DOC_CONTAINERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
TOK_NAME = tokenize.tok_name

# Fixed list (not dir(builtins)) so results do not depend on the Python build or on `site`.
BUILTIN_NAMES = frozenset("""
abs aiter all anext any ascii bin bool breakpoint bytearray bytes callable chr classmethod
compile complex delattr dict dir divmod enumerate eval exec exit filter float format
frozenset getattr globals hasattr hash help hex id input int isinstance issubclass iter len
list locals map max memoryview min next object oct open ord pow print property quit range
repr reversed round set setattr slice sorted staticmethod str sum super tuple type vars zip
__import__ __name__ __file__ NotImplemented Ellipsis ArithmeticError AssertionError
AttributeError BaseException EOFError Exception IndexError KeyError KeyboardInterrupt
LookupError MemoryError NameError NotImplementedError OSError OverflowError RecursionError
RuntimeError StopIteration SyntaxError SystemExit TypeError ValueError ZeroDivisionError
""".split())

# Calls treated as side-effect free when deciding whether an unused assignment can go.
PURE_CALLS = frozenset("""
float int str list tuple set dict frozenset range abs pow max min ord chr bool complex
divmod len sorted reversed enumerate zip
""".split())


class ExtractionError(Exception):
    def __init__(self, status: str, error: Exception):
        super().__init__(f"{status}: {type(error).__name__}: {error}")
        self.status = status
        self.error = error


# ----------------------------------------------------------------------------- parsing
def decode(raw: bytes) -> tuple[str, str]:
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    text = raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
    return text, encoding


def tokenize_text(text: str) -> list[tokenize.TokenInfo]:
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    for token in tokens:
        if token.type == tokenize.ERRORTOKEN:
            raise tokenize.TokenError(f"Invalid token {token.string!r}", token.start)
    return tokens


def parse(text: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(text, mode="exec")


def docstring_statements(tree: ast.AST) -> set:
    statements = set()
    for node in ast.walk(tree):
        if not isinstance(node, DOC_CONTAINERS) or not node.body:
            continue
        first = node.body[0]
        if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)):
            statements.add(first)
    return statements


def without_docstrings(tokens, statements, text):
    """Same rule as the original pipeline: drop docstring tokens and their separator."""
    if not statements:
        return tokens
    lines = text.split("\n")

    def position(line, byte_column):
        return (line, len(lines[line - 1].encode("utf-8")[:byte_column].decode("utf-8")))

    spans = sorted((position(s.lineno, s.col_offset), position(s.end_lineno, s.end_col_offset))
                   for s in statements)
    removed = set()
    index = 0
    for start, end in spans:
        while index < len(tokens) and tokens[index].end <= start:
            index += 1
        while index < len(tokens) and tokens[index].start < end:
            removed.add(index)
            index += 1
        following = index
        while following < len(tokens) and tokens[following].type in (tokenize.COMMENT, tokenize.NL):
            following += 1
        if following < len(tokens):
            token = tokens[following]
            if token.type == tokenize.NEWLINE or (token.type == tokenize.OP and token.string == ";"):
                removed.add(following)
    return [token for i, token in enumerate(tokens) if i not in removed]


def comparison_tokens(tokens, docstrings, text):
    return [t for t in without_docstrings(tokens, docstrings, text) if t.type not in IGNORED]


# ----------------------------------------------------------------------------- baseline views
def token_value(token, mask: bool = False) -> str:
    if token.type in LAYOUT:
        return TOK_NAME[token.type]
    value = token.string
    if (mask and token.type == tokenize.NAME and not keyword.iskeyword(value)
            and not keyword.issoftkeyword(value)):
        value = "ID"
    return f"{TOK_NAME[token.type]}:{value}"


def baseline_ast_features(tree, docstrings) -> list[str]:
    """Node types, literal types, field-labelled edges and two-edge paths (baseline definition)."""
    out = []
    stack = [(tree, None, None, None, None)]
    while stack:
        node, parent, field, grandparent, parent_field = stack.pop()
        if node in docstrings:
            continue
        node_type = type(node).__name__
        out.append("node\x1f" + node_type)
        if isinstance(node, ast.Constant):
            out.append("literal_type\x1f" + type(node.value).__name__)
        if parent is not None:
            out.append(f"edge\x1f{parent}\x1f{field}\x1f{node_type}")
        if grandparent is not None:
            out.append(f"path2\x1f{grandparent}\x1f{parent_field}\x1f{parent}\x1f{field}\x1f{node_type}")
        for child_field, value in ast.iter_fields(node):
            children = value if isinstance(value, list) else (value,)
            for child in children:
                if isinstance(child, ast.AST):
                    stack.append((child, node_type, child_field, parent, field))
    return out


# ----------------------------------------------------------------------------- name roles
class Roles:
    """Which names in a program were chosen by the programmer and which are APIs."""
    __slots__ = ("user", "params", "imports", "attrs", "funcs")

    def __init__(self, tree: ast.AST):
        user, params, attrs, funcs = set(), set(), set(), set()
        imports: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if not isinstance(node.ctx, ast.Load):
                    user.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                user.add(node.name)
                funcs.add(node.name)
            elif isinstance(node, ast.ClassDef):
                user.add(node.name)
                funcs.add(node.name)
                for statement in node.body:
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        attrs.add(statement.name)
                    elif isinstance(statement, ast.Assign):
                        for target in statement.targets:
                            for sub in ast.walk(target):
                                if isinstance(sub, ast.Name):
                                    attrs.add(sub.id)
                    elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                        attrs.add(statement.target.id)
            elif isinstance(node, ast.arg):
                user.add(node.arg)
                params.add(node.arg)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                user.update(node.names)
            elif isinstance(node, ast.ExceptHandler):
                if node.name:
                    user.add(node.name)
            elif isinstance(node, ast.Attribute):
                if not isinstance(node.ctx, ast.Load):
                    attrs.add(node.attr)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        imports[alias.asname] = alias.name.split(".")[-1]
                    else:
                        top = alias.name.split(".")[0]
                        imports[top] = top
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        imports[alias.asname or alias.name] = alias.name
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
                if node.name:
                    user.add(node.name)
            elif isinstance(node, ast.MatchMapping):
                if node.rest:
                    user.add(node.rest)
        self.user, self.params, self.imports, self.attrs, self.funcs = user, params, imports, attrs, funcs

    def name(self, name: str) -> str | None:
        """Canonical spelling for a loaded/stored name, or None when it is user-chosen."""
        if name in self.imports:
            return self.imports[name]
        if name in BUILTIN_NAMES:
            return name
        if name in self.user:
            return None
        return name  # unbound and not builtin: star-imported or undefined API name


def api_token_values(tokens, roles: Roles) -> list[str]:
    """API-aware masking over comparison tokens (see module docstring)."""
    out = []
    stack = []
    prev = prev2 = None
    count = len(tokens)
    for i, token in enumerate(tokens):
        kind = token.type
        if kind == tokenize.NAME:
            value = token.string
            if keyword.iskeyword(value) or keyword.issoftkeyword(value):
                out.append("NAME:" + value)
            else:
                following = tokens[i + 1] if i + 1 < count else None
                if prev is not None and prev.type == tokenize.OP and prev.string == ".":
                    canonical = None if value in roles.attrs else value
                elif prev is not None and prev.type == tokenize.NAME and prev.string in ("def", "class"):
                    canonical = None
                elif (following is not None and following.type == tokenize.OP and following.string == "="
                      and stack and stack[-1] == "call"):
                    canonical = None if value in roles.params else value
                else:
                    canonical = roles.name(value)
                out.append("NAME:" + ("ID" if canonical is None else canonical))
        elif kind == tokenize.OP:
            value = token.string
            if value in ("(", "[", "{"):
                bracket = "other"
                if value == "(" and prev is not None:
                    if prev.type == tokenize.NAME:
                        if prev2 is not None and prev2.type == tokenize.NAME and prev2.string in ("def", "class"):
                            bracket = "def"
                        elif not keyword.iskeyword(prev.string):
                            bracket = "call"
                    elif prev.type == tokenize.OP and prev.string in (")", "]"):
                        bracket = "call"
                stack.append(bracket)
            elif value in (")", "]", "}"):
                if stack:
                    stack.pop()
            out.append("OP:" + value)
        elif kind in LAYOUT:
            out.append(TOK_NAME[kind])
        else:
            out.append(f"{TOK_NAME[kind]}:{token.string}")
        prev2, prev = prev, token
    return out


_SPLIT = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def identifier_words(tokens, roles: Roles) -> list[str]:
    """Sub-words of user-chosen identifiers (length >= 2), e.g. is_prime -> is, prime."""
    words = []
    prev = None
    for token in tokens:
        if token.type == tokenize.NAME and not keyword.iskeyword(token.string):
            name = token.string
            user_chosen = (name in roles.attrs) if (prev is not None and prev.string == ".") else (
                name in roles.user and name not in roles.imports and name not in BUILTIN_NAMES)
            if user_chosen:
                for piece in _SPLIT.findall(name):
                    piece = piece.lower()
                    if len(piece) >= 2 and not piece.isdigit():
                        words.append("w\x1f" + piece)
        prev = token
    return words


# ----------------------------------------------------------------------------- literal view
class _NotConstant(Exception):
    pass


_MAX_INT = 10 ** 30


def _fold(node):
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _NotConstant
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _fold(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _fold(node.left), _fold(node.right)
        op = node.op
        try:
            if isinstance(op, ast.Add):
                value = left + right
            elif isinstance(op, ast.Sub):
                value = left - right
            elif isinstance(op, ast.Mult):
                value = left * right
            elif isinstance(op, ast.Div):
                value = left / right
            elif isinstance(op, ast.FloorDiv):
                value = left // right
            elif isinstance(op, ast.Mod):
                value = left % right
            elif isinstance(op, ast.Pow):
                if abs(right) > 128 or abs(left) > 10 ** 6:
                    raise _NotConstant
                value = left ** right
            else:
                raise _NotConstant
        except (ZeroDivisionError, OverflowError, TypeError, ValueError):
            raise _NotConstant
        if isinstance(value, complex) or (isinstance(value, int) and abs(value) > _MAX_INT):
            raise _NotConstant
        return value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("int", "float")
            and len(node.args) == 1 and not node.keywords):
        argument = node.args[0]
        if (node.func.id == "float" and isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                and argument.value.strip().lower() in ("inf", "+inf", "-inf", "infinity", "-infinity")):
            return float(argument.value)
        value = _fold(argument)
        try:
            return int(value) if node.func.id == "int" else float(value)
        except (OverflowError, ValueError):
            raise _NotConstant
    raise _NotConstant


def _number_key(value) -> str:
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return "nan"
        if value.is_integer() and abs(value) < 1e18:
            return str(int(value))
        return repr(round(value, 9))
    return str(value)


def literal_features(tree, docstrings) -> list[str]:
    out = []
    stack = [tree]
    while stack:
        node = stack.pop()
        if node in docstrings:
            continue
        if isinstance(node, ast.expr) and not isinstance(node, ast.Constant):
            try:
                value = _fold(node)
            except _NotConstant:
                pass
            else:
                out.append("num\x1f" + _number_key(value))
                continue
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, str):
                out.append("str\x1f" + value[:64])
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                out.append("num\x1f" + _number_key(value))
            continue
        stack.extend(ast.iter_child_nodes(node))
    return out


# ----------------------------------------------------------------------------- WL subtree view
def _short(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def _wl_label(node, roles: Roles) -> str:
    if isinstance(node, ast.Name):
        canonical = roles.name(node.id)
        return "Name" if canonical is None else "Name:" + canonical
    if isinstance(node, ast.Attribute):
        return "Attr" if node.attr in roles.attrs else "Attr:" + node.attr
    if isinstance(node, ast.Constant):
        return "Const:" + type(node.value).__name__
    if isinstance(node, ast.keyword):
        return "kw" if (node.arg is None or node.arg in roles.params) else "kw:" + node.arg
    if isinstance(node, ast.alias):
        return "alias:" + node.name
    if isinstance(node, ast.ImportFrom):
        return "ImportFrom:" + (node.module or "")
    return type(node).__name__


def wl_features(tree, docstrings, roles: Roles, depth: int = 2) -> list[str]:
    nodes, parents, fields = [], [], []
    stack = [(tree, -1, "")]
    while stack:
        node, parent, field = stack.pop()
        if node in docstrings or isinstance(node, ast.expr_context):
            continue
        index = len(nodes)
        nodes.append(node)
        parents.append(parent)
        fields.append(field)
        children = []
        for child_field, value in ast.iter_fields(node):
            if isinstance(value, list):
                children.extend((child_field, child) for child in value if isinstance(child, ast.AST))
            elif isinstance(value, ast.AST):
                children.append((child_field, value))
        for child_field, child in reversed(children):
            stack.append((child, index, child_field))
    kids = [[] for _ in nodes]
    for index in range(1, len(nodes)):
        kids[parents[index]].append(index)
    labels = [_wl_label(node, roles) for node in nodes]
    out = ["0\x1f" + label for label in labels]
    for level in range(1, depth + 1):
        labels = [_short(labels[i] + "(" + ",".join(fields[j] + "=" + labels[j] for j in kids[i]) + ")")
                  for i in range(len(nodes))]
        out.extend(f"{level}\x1f{label}" for label in labels)
    return out


# ----------------------------------------------------------------------------- template pruning
def _is_pure(expression) -> bool:
    stack = [expression]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
            return False
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in PURE_CALLS):
                return False
        stack.extend(ast.iter_child_nodes(node))
    return True


_BLOCK_OWNERS = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.If, ast.For, ast.AsyncFor,
                 ast.While, ast.With, ast.AsyncWith, ast.Try, ast.ExceptHandler)
if hasattr(ast, "TryStar"):
    _BLOCK_OWNERS = _BLOCK_OWNERS + (ast.TryStar,)


def prune_unused(tree: ast.Module, max_rounds: int = 20) -> tuple[ast.Module, int]:
    """Iteratively remove unused imports, never-referenced functions/classes and unused pure
    assignments (class bodies are left intact). Returns (tree, removed statement count)."""
    removed_total = 0
    for _ in range(max_rounds):
        loads = Counter(node.id for node in ast.walk(tree)
                        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))
        owners = [node for node in ast.walk(tree) if isinstance(node, _BLOCK_OWNERS)]
        removed = 0
        for owner in owners:
            for field in ("body", "orelse", "finalbody"):
                body = getattr(owner, field, None)
                if not isinstance(body, list) or not body or not isinstance(body[0], ast.stmt):
                    continue
                kept = []
                for statement in body:
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        inner = sum(1 for node in ast.walk(statement)
                                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                                    and node.id == statement.name)
                        if loads[statement.name] - inner <= 0:
                            removed += 1
                            continue
                    elif isinstance(statement, ast.Import):
                        names = [a for a in statement.names if loads[a.asname or a.name.split(".")[0]] > 0]
                        if not names:
                            removed += 1
                            continue
                        statement.names = names
                    elif isinstance(statement, ast.ImportFrom):
                        if not any(a.name == "*" for a in statement.names):
                            names = [a for a in statement.names if loads[a.asname or a.name] > 0]
                            if not names:
                                removed += 1
                                continue
                            statement.names = names
                    elif isinstance(statement, ast.Assign):
                        if (all(isinstance(t, ast.Name) and loads[t.id] == 0 for t in statement.targets)
                                and _is_pure(statement.value)):
                            removed += 1
                            continue
                    elif isinstance(statement, ast.AnnAssign):
                        if (isinstance(statement.target, ast.Name) and loads[statement.target.id] == 0
                                and (statement.value is None or _is_pure(statement.value))):
                            removed += 1
                            continue
                    elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
                        removed += 1  # bare string/number statement, e.g. commented-out code in quotes
                        continue
                    kept.append(statement)
                if len(kept) != len(body):
                    setattr(owner, field, kept if kept else [ast.Pass()])
        removed_total += removed
        if not removed:
            break
    return tree, removed_total


# ----------------------------------------------------------------------------- template inlining
class _Substitute(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.mapping:
            return copy_location_tree(self.mapping[node.id], node)
        return node


def copy_location_tree(expression, anchor):
    import copy
    new = copy.deepcopy(expression)
    for sub in ast.walk(new):
        if hasattr(sub, "lineno"):
            ast.copy_location(sub, anchor)
    return new


def _simple_helpers(tree) -> dict:
    """Module-level helpers whose body is one `return <expr>` (or `name = lambda ...: <expr>`) with
    plain positional parameters, e.g. `def MI(): return map(int, input().split())`."""
    helpers = {}
    for statement in tree.body:
        if (isinstance(statement, ast.FunctionDef) and not statement.decorator_list
                and len(statement.body) == 1 and isinstance(statement.body[0], ast.Return)
                and statement.body[0].value is not None):
            args, body = statement.args, statement.body[0].value
        elif (isinstance(statement, ast.Assign) and len(statement.targets) == 1
              and isinstance(statement.targets[0], ast.Name) and isinstance(statement.value, ast.Lambda)):
            args, body = statement.value.args, statement.value.body
        else:
            continue
        if args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.posonlyargs:
            continue
        name = statement.name if isinstance(statement, ast.FunctionDef) else statement.targets[0].id
        params = [a.arg for a in args.args]
        recursive = any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(body))
        if not recursive:
            helpers[name] = (params, body)
    return helpers


class _Inline(ast.NodeTransformer):
    def __init__(self, helpers):
        self.helpers = helpers
        self.count = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in self.helpers and not node.keywords:
            params, body = self.helpers[node.func.id]
            if len(params) == len(node.args) and not any(isinstance(a, ast.Starred) for a in node.args):
                self.count += 1
                return _Substitute(dict(zip(params, node.args))).visit(copy_location_tree(body, node))
        return node


def inline_helpers(tree: ast.Module, rounds: int = 3) -> tuple[ast.Module, int]:
    """Inline trivial one-expression helpers at their call sites (template normalisation)."""
    total = 0
    for _ in range(rounds):
        helpers = _simple_helpers(tree)
        if not helpers:
            break
        inliner = _Inline(helpers)
        tree = inliner.visit(tree)
        total += inliner.count
        if not inliner.count:
            break
    return ast.fix_missing_locations(tree), total


class _FoldConstants(ast.NodeTransformer):
    def generic_visit(self, node):
        super().generic_visit(node)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        return self._fold(node)

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        return self._fold(node)

    @staticmethod
    def _fold(node):
        try:
            value = _fold(node)
        except _NotConstant:
            return node
        if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
            return node
        if isinstance(value, int) and value < 0:
            return ast.copy_location(ast.UnaryOp(op=ast.USub(), operand=ast.Constant(-value)), node)
        return ast.copy_location(ast.Constant(value), node)


def fold_constants(tree: ast.Module) -> ast.Module:
    return ast.fix_missing_locations(_FoldConstants().visit(tree))


def _reads_stdin(expression) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr in ("readline", "stdin") for n in ast.walk(expression))


class _CanonicalInput(ast.NodeTransformer):
    def __init__(self, aliases):
        self.aliases = aliases

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        is_alias = isinstance(func, ast.Name) and func.id in self.aliases
        owner = func.value if isinstance(func, ast.Attribute) else None
        is_readline = (isinstance(func, ast.Attribute) and func.attr == "readline" and (
            (isinstance(owner, ast.Name) and owner.id == "stdin")
            or (isinstance(owner, ast.Attribute) and owner.attr in ("stdin", "buffer"))))
        if (is_alias or is_readline) and not node.args and not node.keywords:
            return ast.copy_location(ast.Call(func=ast.Name("input", ast.Load()), args=[], keywords=[]), node)
        return node


def canonicalize_input(tree: ast.Module) -> ast.Module:
    """Rewrite fast-I/O idioms to plain input(): drops module-level `input = sys.stdin.readline`,
    `readline = sys.stdin.buffer.readline`, `def input(): return sys.stdin.readline().rstrip()` etc.,
    and replaces calls to them (or to sys.stdin.readline directly) by input()."""
    aliases, body = set(), []
    for statement in tree.body:
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name) and _reads_stdin(statement.value)
                and isinstance(statement.value, (ast.Attribute, ast.Lambda))):
            aliases.add(statement.targets[0].id)
            continue
        if (isinstance(statement, ast.FunctionDef) and not statement.args.args and len(statement.body) == 1
                and isinstance(statement.body[0], ast.Return) and statement.body[0].value is not None
                and _reads_stdin(statement.body[0].value) and statement.name in ("input", "readline", "read_line")):
            aliases.add(statement.name)
            continue
        body.append(statement)
    aliases.discard("read")  # sys.stdin.read returns the whole input; keep it distinct
    tree.body = body or [ast.Pass()]
    return ast.fix_missing_locations(_CanonicalInput(aliases).visit(tree))


# ----------------------------------------------------------------------------- one program
def analyse_text(text: str, *, wl_depth: int = 2) -> dict:
    """All views of one source text (already decoded). Raises ExtractionError."""
    try:
        tokens = tokenize_text(text)
    except (tokenize.TokenError, IndentationError, SyntaxError) as error:
        raise ExtractionError("tokenize_error", error)
    try:
        tree = parse(text)
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ExtractionError("parse_error", error)
    docstrings = docstring_statements(tree)
    compare = comparison_tokens(tokens, docstrings, text)
    roles = Roles(tree)
    return {
        "raw": [token_value(t) for t in compare],
        "masked": [token_value(t, mask=True) for t in compare],
        "api": api_token_values(compare, roles),
        "ast": baseline_ast_features(tree, docstrings),
        "wl": wl_features(tree, docstrings, roles, wl_depth),
        "lit": literal_features(tree, docstrings),
        "ident": identifier_words(compare, roles),
        "_tree": tree,
    }


def normalised_views(tree: ast.Module, *, prune: bool, wl_depth: int = 2, inline: bool = False,
                     fold: bool = False) -> tuple[dict, int]:
    """Views of ast.unparse(tree) after optional helper inlining, constant folding and pruning
    (the tree is modified in place)."""
    removed = 0
    if inline:
        tree = canonicalize_input(tree)
        tree, _ = inline_helpers(tree)
    if fold:
        tree = fold_constants(tree)
    if prune:
        tree, removed = prune_unused(tree)
    text = ast.unparse(tree) + "\n"
    tokens = tokenize_text(text)
    new_tree = parse(text)
    docstrings = docstring_statements(new_tree)
    compare = comparison_tokens(tokens, docstrings, text)
    roles = Roles(new_tree)
    views = {"masked": [token_value(t, mask=True) for t in compare],
             "api": api_token_values(compare, roles)}
    if prune:
        views["wl"] = wl_features(new_tree, docstrings, roles, wl_depth)
        views["ast"] = baseline_ast_features(new_tree, docstrings)
    return views, removed
