#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chess Deep Analyzer — локальный анализ партий (включая Chess960) с классификацией
ходов в стиле Chess.com на основе Expected Points (Win%).

Установка:
    pip install python-chess PySide6

Запуск:
    python main.py

Особенности реализации:
  * Движок запускается через chess.engine.SimpleEngine.popen_uci() внутри QThread
    и ГАРАНТИРОВАННО завершается (engine.quit()) в блоке finally — при обычном
    завершении, отмене, ошибке или закрытии окна.
  * Кэш позиций: каждая позиция анализируется один раз (ключ — EPD + параметры
    анализа). Повторный запуск анализа той же партии (или позиции, встречающиеся
    повторно / транспозиции) берутся из кэша; отменённый анализ можно продолжить.
  * Позиция после хода N является позицией «до хода» N+1, поэтому для партии из
    N ходов движок анализирует ровно N+1 позицию (а не 2N).
  * Точность (Accuracy%) считается по схеме Lichess: поэтапная точность хода,
    взвешенная по волатильности партии, усреднённая с гармоническим средним.
"""
from __future__ import annotations

import io
import math
import os
import shutil
import statistics
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess
import chess.engine
import chess.pgn
import chess.svg

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSettings, Qt, QThread, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPolygonF,
    QShortcut,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QAbstractItemView,
)

# ============================================================================
#                              КОНСТАНТЫ И МАТЕМАТИКА
# ============================================================================

MATE_CP = 100000  # «сантипешки» для оценки мата

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
SEE_VALUES = dict(PIECE_VALUES)
SEE_VALUES[chess.KING] = 1000  # король как «атакующий» никогда не выгоден при размене

# key: (символ, цвет, название)
CATEGORIES: List[Tuple[str, str, str, str]] = [
    ("brilliant", "!!", "#1baca6", "Бриллиантовый"),
    ("best", "★", "#96bc4b", "Лучший"),
    ("excellent", "!", "#81b64c", "Отличный"),
    ("good", "✓", "#97af8b", "Хороший"),
    ("inaccuracy", "?!", "#f7c631", "Неточность"),
    ("mistake", "?", "#ffa459", "Ошибка"),
    ("blunder", "??", "#fa412d", "Зевок"),
]
CAT: Dict[str, Tuple[str, str, str]] = {k: (s, c, n) for k, s, c, n in CATEGORIES}


def win_percent(cp: float) -> float:
    """Вероятность победы белых (0..100) по оценке в сантипешках (с позиции белых)."""
    cp = max(-4000.0, min(4000.0, float(cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def mover_pov(win_white: float, color: bool) -> float:
    return win_white if color == chess.WHITE else 100.0 - win_white


def move_accuracy(loss: float) -> float:
    """Точность одного хода (формула Lichess) по потере Win%."""
    acc = 103.1668100711649 * math.exp(-0.04354415386753951 * loss) - 3.166924740191411 + 1.0
    return max(0.0, min(100.0, acc))


def fmt_eval(cp: int, mate: Optional[int]) -> str:
    if mate is not None:
        return ("#%d" % mate) if mate > 0 else ("-#%d" % abs(mate))
    if cp >= MATE_CP - 1000:
        return "1-0"
    if cp <= -MATE_CP + 1000:
        return "0-1"
    return "%+.2f" % (cp / 100.0)


def material(board: chess.Board, color: bool) -> int:
    return sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values() if p.color == color)


def shown_target(board: chess.Board, move: chess.Move) -> int:
    """Клетка, куда фактически приходит фигура (для рокировки/Chess960 — клетка короля)."""
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        file_ = 6 if board.is_kingside_castling(move) else 2
        return chess.square(file_, rank)
    return move.to_square


# ============================================================================
#                              СТРУКТУРЫ ДАННЫХ
# ============================================================================


@dataclass
class Line:
    move: chess.Move
    pv: List[chess.Move]
    cp: int  # с позиции белых
    mate: Optional[int]  # с позиции белых
    win: float  # Win% белых
    depth: int = 0


@dataclass
class MoveInfo:
    ply: int  # 1-based
    san: str
    color: bool
    category: str
    loss: float
    win_before: float  # Win% игрока для лучшего хода
    win_after: float  # Win% игрока после сыгранного хода
    best_move: Optional[chess.Move]
    best_san: str
    accuracy: float


@dataclass
class AnalysisResult:
    evals: List[List[Line]]
    infos: List[Optional[MoveInfo]]
    white_win: List[float]
    white_cp: List[int]
    mates: List[Optional[int]]
    accuracy: Tuple[Optional[float], Optional[float]]
    counts: Dict[bool, Dict[str, int]] = field(default_factory=dict)


# ============================================================================
#                      SEE / ЖЕРТВЫ / БРИЛЛИАНТЫ
# ============================================================================


def see_gain(board: chess.Board, square: int, color: bool) -> int:
    """
    Статический обмен на клетке: сколько материала выигрывает сторона `color`,
    начиная взятие на `square`, с учётом всех возможных перевзятий (>= 0).
    """
    target = board.piece_at(square)
    if target is None:
        return 0
    attackers = board.attackers(color, square)
    if not attackers:
        return 0
    from_sq = min(attackers, key=lambda s: SEE_VALUES[board.piece_at(s).piece_type])
    attacker = board.piece_at(from_sq)
    b = board.copy(stack=False)
    b.remove_piece_at(from_sq)
    b.set_piece_at(square, attacker)
    gain = SEE_VALUES[target.piece_type] - see_gain(b, square, not color)
    return max(0, gain)


def captured_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_castling(move):
        return 0
    if board.is_en_passant(move):
        return 1
    p = board.piece_at(move.to_square)
    return PIECE_VALUES[p.piece_type] if p else 0


def detect_sacrifice(board: chess.Board, move: chess.Move, pv: List[chess.Move]) -> bool:
    """
    Ход считается жертвой, если:
      (a) сходившая фигура остаётся под боем и по итогам размена на её клетке
          игрок теряет >= 2 пунктов материала (1-3-3-5-9), либо
      (b) по основному варианту движка (до 5 полуходов) материальный баланс игрока
          становится хуже как минимум на 2 пункта относительно позиции до хода.
    """
    mover = board.turn
    piece = board.piece_at(move.from_square)
    if piece is None or board.is_castling(move):
        return False
    after = board.copy(stack=False)
    after.push(move)
    cap = captured_value(board, move)

    if piece.piece_type != chess.KING and not move.promotion:
        if see_gain(after, move.to_square, not mover) - cap >= 2:
            return True

    seq = list(pv[:5])
    if len(seq) % 2 == 0:
        seq = seq[:-1]
    if seq and seq[0] == move:
        b = board.copy(stack=False)
        before_bal = material(b, mover) - material(b, not mover)
        for m in seq:
            if m not in b.legal_moves:
                return False
            b.push(m)
        after_bal = material(b, mover) - material(b, not mover)
        if after_bal <= before_bal - 2:
            return True
    return False


def sacrifice_hurts_opponent(after: chess.Board, nxt_lines: List[Line], dest: int) -> bool:
    """
    «Принятие жертвы ухудшает оценку соперника»: взятие на клетке хода не должно
    быть лучшим ответом соперника (т.е. не первая линия MultiPV).
    Если взятие вообще не входит в топ-N линий — оно заведомо хуже.
    """
    for idx, line in enumerate(nxt_lines):
        if after.is_capture(line.move) and line.move.to_square == dest:
            return idx > 0
    return True


def is_brilliant(
    board: chess.Board,
    move: chess.Move,
    lines: List[Line],
    idx: Optional[int],
    nxt_lines: List[Line],
    wb: float,
    wa: float,
    loss: float,
) -> bool:
    if loss > 2.0:  # 1. лучший или почти лучший
        return False
    if wa < 45.0:  # 2. позиция не проиграна
        return False
    if wb >= 95.0:  # доп. защита: в уже полностью выигранной позиции «брильянтов» не бывает
        return False
    if idx not in (0, None) or len(lines) < 2:
        return False
    second = mover_pov(lines[1].win, board.turn)
    if wb - second < 8.0:  # 4. единственный сильный (неочевидный) ход
        return False
    pv = lines[idx].pv if idx is not None else [move] + (nxt_lines[0].pv if nxt_lines else [])
    if not detect_sacrifice(board, move, pv):  # 3. тактическая жертва
        return False
    after = board.copy(stack=False)
    after.push(move)
    return sacrifice_hurts_opponent(after, nxt_lines, move.to_square)


# ============================================================================
#                               КЛАССИФИКАЦИЯ
# ============================================================================


def classify_loss(loss: float, is_top: bool) -> str:
    if is_top or loss <= 1.0:
        return "best"
    if loss <= 3.0:
        return "excellent"
    if loss <= 6.0:
        return "good"
    if loss <= 12.0:
        return "inaccuracy"
    if loss <= 22.0:
        return "mistake"
    return "blunder"


def position_values(board: chess.Board, lines: List[Line]) -> Tuple[float, int, Optional[int]]:
    """Win% белых, cp белых, мат (с позиции белых) для позиции."""
    if lines:
        l = lines[0]
        return l.win, l.cp, l.mate
    if board.is_checkmate():
        white_lost = board.turn == chess.WHITE
        return (0.0, -MATE_CP, None) if white_lost else (100.0, MATE_CP, None)
    return 50.0, 0, None


def compute_accuracy(
    infos: List[Optional[MoveInfo]], white_wins: List[float]
) -> Tuple[Optional[float], Optional[float]]:
    n = len(infos)
    if n == 0:
        return None, None
    win_size = max(2, min(8, len(white_wins) // 10))
    weights: List[float] = []
    for i in range(n):
        window = white_wins[i : i + win_size]
        if len(window) < 2:
            window = white_wins[max(0, len(white_wins) - 2) :]
        sd = statistics.pstdev(window) if len(window) > 1 else 0.5
        weights.append(max(0.5, min(12.0, sd)))

    out: List[Optional[float]] = []
    for color in (chess.WHITE, chess.BLACK):
        pairs = [(inf.accuracy, weights[i]) for i, inf in enumerate(infos) if inf and inf.color == color]
        if not pairs:
            out.append(None)
            continue
        wsum = sum(w for _, w in pairs)
        wmean = sum(a * w for a, w in pairs) / wsum
        hmean = len(pairs) / sum(1.0 / max(a, 0.5) for a, _ in pairs)
        out.append(max(0.0, min(100.0, (wmean + hmean) / 2.0)))
    return out[0], out[1]


def classify_game(
    boards: List[chess.Board],
    moves: List[chess.Move],
    sans: List[str],
    evals: List[List[Line]],
) -> AnalysisResult:
    white_win: List[float] = []
    white_cp: List[int] = []
    mates: List[Optional[int]] = []
    for b, lines in zip(boards, evals):
        w, cp, m = position_values(b, lines)
        white_win.append(w)
        white_cp.append(cp)
        mates.append(m)

    infos: List[Optional[MoveInfo]] = []
    for i, mv in enumerate(moves):
        board = boards[i]
        mover = board.turn
        lines = evals[i]
        nxt = evals[i + 1]
        if not lines:
            infos.append(None)
            continue
        best = lines[0]
        wb = mover_pov(best.win, mover)
        idx = next((k for k, l in enumerate(lines) if l.move == mv), None)
        if idx is not None:
            wa = mover_pov(lines[idx].win, mover)  # та же итерация поиска — сравнение корректно
        else:
            wa = mover_pov(white_win[i + 1], mover)
        loss = 0.0 if idx == 0 else max(0.0, wb - wa)
        cat = classify_loss(loss, idx == 0)
        if loss <= 2.0 and cat in ("best", "excellent"):
            if is_brilliant(board, mv, lines, idx, nxt, wb, wa, loss):
                cat = "brilliant"
        try:
            best_san = board.san(best.move)
        except Exception:
            best_san = best.move.uci()
        infos.append(
            MoveInfo(
                ply=i + 1,
                san=sans[i],
                color=mover,
                category=cat,
                loss=loss,
                win_before=wb,
                win_after=min(wa, wb) if idx == 0 else wa,
                best_move=best.move,
                best_san=best_san,
                accuracy=move_accuracy(loss),
            )
        )

    counts: Dict[bool, Dict[str, int]] = {
        chess.WHITE: {k: 0 for k, *_ in CATEGORIES},
        chess.BLACK: {k: 0 for k, *_ in CATEGORIES},
    }
    for inf in infos:
        if inf:
            counts[inf.color][inf.category] += 1
    return AnalysisResult(
        evals=evals,
        infos=infos,
        white_win=white_win,
        white_cp=white_cp,
        mates=mates,
        accuracy=compute_accuracy(infos, white_win),
        counts=counts,
    )


# ============================================================================
#                           ПОТОК АНАЛИЗА (QThread)
# ============================================================================


class _Cancelled(Exception):
    pass


class AnalysisWorker(QThread):
    progress = Signal(int, int, int)  # сделано, всего, из кэша
    result_ready = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        engine_path: str,
        boards: List[chess.Board],
        moves: List[chess.Move],
        sans: List[str],
        cache: Dict[str, List[Line]],
        depth: int,
        movetime_ms: int,
        threads: int,
        hash_mb: int,
        multipv: int,
        parent=None,
    ):
        super().__init__(parent)
        self.engine_path = engine_path
        self.boards = boards
        self.moves = moves
        self.sans = sans
        self.cache = cache
        self.depth = depth
        self.movetime_ms = movetime_ms
        self.threads = threads
        self.hash_mb = hash_mb
        self.multipv = multipv
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    # ---------------------------------------------------------------- engine
    @staticmethod
    def _set_option(engine: chess.engine.SimpleEngine, name: str, value) -> None:
        lowered = {k.lower(): k for k in engine.options}
        real = lowered.get(name.lower())
        if real is None:
            return
        opt = engine.options[real]
        if isinstance(value, int) and opt.min is not None and opt.max is not None:
            value = max(opt.min, min(opt.max, value))
        try:
            engine.configure({real: value})
        except Exception:
            pass

    def _analyse(self, engine: chess.engine.SimpleEngine, board: chess.Board, mpv: Optional[int]) -> List[Line]:
        depth = self.depth if self.depth > 0 else None
        tm = self.movetime_ms / 1000.0 if self.movetime_ms > 0 else None
        if depth is None and tm is None:
            depth = 14
        limit = chess.engine.Limit(depth=depth, time=tm)
        with engine.analysis(board.copy(stack=False), limit, multipv=mpv) as an:
            for _ in an:
                if self._cancel:
                    break
            raw = list(an.multipv)
        lines: List[Line] = []
        for info in raw:
            score = info.get("score")
            pv = info.get("pv")
            if score is None or not pv:
                continue
            w = score.white()
            cp = w.score(mate_score=MATE_CP)
            lines.append(
                Line(
                    move=pv[0],
                    pv=list(pv[:8]),
                    cp=cp,
                    mate=w.mate(),
                    win=win_percent(cp),
                    depth=int(info.get("depth", 0) or 0),
                )
            )
        if not lines and not self._cancel:
            raise RuntimeError("Движок не вернул оценку позиции: " + board.fen())
        return lines

    # ------------------------------------------------------------------- run
    def run(self) -> None:
        engine: Optional[chess.engine.SimpleEngine] = None
        try:
            engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
            self._set_option(engine, "Threads", int(self.threads))
            self._set_option(engine, "Hash", int(self.hash_mb))
            self._set_option(engine, "UCI_AnalyseMode", True)
            has_mpv = any(k.lower() == "multipv" for k in engine.options)
            mpv = self.multipv if has_mpv else None

            total = len(self.boards)
            evals: List[List[Line]] = []
            cached = 0
            for i, b in enumerate(self.boards):
                if self._cancel:
                    raise _Cancelled()
                lines: List[Line] = []
                if not b.is_game_over():
                    key = b.epd()
                    if key in self.cache:
                        lines = self.cache[key]
                        cached += 1
                    else:
                        lines = self._analyse(engine, b, mpv)
                        if self._cancel:
                            raise _Cancelled()
                        self.cache[key] = lines
                evals.append(lines)
                self.progress.emit(i + 1, total, cached)

            result = classify_game(self.boards, self.moves, self.sans, evals)
            self.result_ready.emit(result)
        except _Cancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            if self._cancel:
                self.cancelled.emit()
            else:
                self.failed.emit("%s: %s" % (type(exc).__name__, exc))
        finally:
            if engine is not None:
                try:
                    engine.quit()
                except Exception:
                    try:
                        engine.close()
                    except Exception:
                        pass


# ============================================================================
#                                 ПАРСИНГ ВВОДА
# ============================================================================

_VARIANT_960 = {"chess960", "fischerandom", "freestyle", "fischerandomchess", "fischerrandom", "fischerrandomchess"}


def _is_960_header(headers) -> bool:
    v = str(headers.get("Variant", "")).lower().replace(" ", "").replace("_", "").replace("-", "")
    return v in _VARIANT_960


def _board_has_960_rights(b: chess.Board) -> bool:
    f = getattr(b, "has_chess960_castling_rights", None)
    return bool(b.chess960 or (f() if f else False))


@dataclass
class ParsedGame:
    start_board: chess.Board
    moves: List[chess.Move]
    headers: Dict[str, str]
    chess960: bool
    warning: str = ""


def parse_input(text: str, force960: bool) -> ParsedGame:
    text = text.replace("\ufeff", "").strip()
    if not text:
        raise ValueError("Пустой ввод.")

    # ---- чистый FEN (X-FEN / Shredder-FEN) -------------------------------
    first_line = text.splitlines()[0].strip()
    if len(text.splitlines()) == 1 and "[" not in text and first_line.count("/") == 7:
        fen = " ".join(first_line.split())
        try:
            b = chess.Board(fen, chess960=force960)
        except ValueError:
            b = chess.Board(fen, chess960=True)
        is960 = force960 or _board_has_960_rights(b)
        if is960 and not b.chess960:
            b = chess.Board(fen, chess960=True)
        if not b.is_valid():
            raise ValueError("FEN задаёт недопустимую позицию.")
        return ParsedGame(b, [], {"Event": "Позиция из FEN"}, is960)

    # ---- PGN ---------------------------------------------------------------
    def read(src: str):
        return chess.pgn.read_game(io.StringIO(src))

    game = read(text)
    if game is None:
        raise ValueError("Не удалось распознать PGN.")
    is960 = _is_960_header(game.headers)
    if not is960:
        fen_h = game.headers.get("FEN")
        if fen_h:
            try:
                if _board_has_960_rights(chess.Board(fen_h)):
                    is960 = True
            except ValueError:
                pass
    if (force960 or is960) and not _is_960_header(game.headers):
        is960 = True
        sep = "\n" if text.lstrip().startswith("[") else "\n\n"
        game = read('[Variant "Chess960"]' + sep + text)
        if game is None:
            raise ValueError("Не удалось распознать PGN (Chess960).")
    is960 = is960 or force960

    fen = game.headers.get("FEN")
    try:
        board = chess.Board(fen, chess960=is960) if fen else chess.Board(chess960=is960)
    except ValueError as exc:
        raise ValueError("Некорректный FEN в заголовке PGN: %s" % exc)

    moves = list(game.mainline_moves())
    check = board.copy(stack=False)
    for m in moves:
        if m not in check.legal_moves:
            raise ValueError("Недопустимый ход в PGN: %s" % m.uci())
        check.push(m)
    warning = ""
    if game.errors:
        warning = "В PGN обнаружены ошибки, загружена часть партии (%d ходов)." % len(moves)
    if not moves and not game.errors and not fen and len(game.headers) == 0:
        raise ValueError("В тексте не найдено ни ходов, ни заголовков PGN.")
    return ParsedGame(board, moves, dict(game.headers), is960, warning)


# ============================================================================
#                                  ВИДЖЕТЫ
# ============================================================================


class BoardWidget(QWidget):
    """SVG-доска (chess.svg) с наложением значка качества хода и стрелки."""

    LIGHT = QColor("#f0d9b5")
    DARK = QColor("#b58863")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(380, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._board = chess.Board()
        self._orientation = chess.WHITE
        self._last: Optional[Tuple[int, int]] = None
        self._arrow: Optional[Tuple[int, int, QColor]] = None
        self._badge: Optional[Tuple[int, str]] = None
        self._renderer: Optional[QSvgRenderer] = None
        self._rebuild()

    @property
    def orientation(self) -> bool:
        return self._orientation

    def set_orientation(self, color: bool) -> None:
        self._orientation = color
        self.update()
        self._rebuild()

    def set_position(self, board, last, arrow, badge) -> None:
        self._board = board
        self._last = last
        self._arrow = arrow
        self._badge = badge
        self._rebuild()

    def _rebuild(self) -> None:
        b = self._board
        check = b.king(b.turn) if b.is_check() else None
        lm = chess.Move(self._last[0], self._last[1]) if self._last else None
        svg = chess.svg.board(
            b,
            lastmove=lm,
            check=check,
            orientation=self._orientation,
            coordinates=False,
        )
        self._renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        self.update()

    # ------------------------------------------------------------- геометрия
    def _geom(self) -> Tuple[float, float, float]:
        side = float(min(self.width(), self.height()))
        return (self.width() - side) / 2.0, (self.height() - side) / 2.0, side / 8.0

    def square_rect(self, sq: int) -> QRectF:
        ox, oy, s = self._geom()
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if self._orientation == chess.WHITE:
            col, row = f, 7 - r
        else:
            col, row = 7 - f, r
        return QRectF(ox + col * s, oy + row * s, s, s)

    # ----------------------------------------------------------- отрисовка
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        ox, oy, s = self._geom()
        if self._renderer is not None:
            self._renderer.render(p, QRectF(ox, oy, s * 8, s * 8))
        self._draw_coords(p, ox, oy, s)
        if self._arrow:
            self._draw_arrow(p, *self._arrow)
        if self._badge:
            self._draw_badge(p, *self._badge)
        p.end()

    def _draw_coords(self, p: QPainter, ox: float, oy: float, s: float) -> None:
        font = QFont("Segoe UI")
        font.setBold(True)
        font.setPixelSize(max(9, int(s * 0.17)))
        p.setFont(font)
        white = self._orientation == chess.WHITE
        bottom_rank = 0 if white else 7
        left_file = 0 if white else 7
        for i in range(8):
            # буквы файлов — нижний ряд (клетка тёмная, если file+rank чётно)
            f = i if white else 7 - i
            rect = QRectF(ox + i * s, oy + 7 * s, s, s)
            dark = (f + bottom_rank) % 2 == 0
            p.setPen(self.LIGHT if dark else self.DARK)
            p.drawText(rect.adjusted(0, 0, -s * 0.06, -s * 0.03), Qt.AlignRight | Qt.AlignBottom, chr(97 + f))
            # цифры рангов — левая колонка
            r = 7 - i if white else i
            rect = QRectF(ox, oy + i * s, s, s)
            dark = (left_file + r) % 2 == 0
            p.setPen(self.LIGHT if dark else self.DARK)
            p.drawText(rect.adjusted(s * 0.06, s * 0.03, 0, 0), Qt.AlignLeft | Qt.AlignTop, str(r + 1))

    def _draw_arrow(self, p: QPainter, frm: int, to: int, color: QColor) -> None:
        ra, rb = self.square_rect(frm), self.square_rect(to)
        a, b = ra.center(), rb.center()
        s = ra.width()
        dx, dy = b.x() - a.x(), b.y() - a.y()
        length = math.hypot(dx, dy)
        if length < 1:
            return
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        hw = s * 0.085
        head_len = min(s * 0.42, length * 0.8)
        head_w = s * 0.21
        tip = QPointF(b.x() - ux * s * 0.06, b.y() - uy * s * 0.06)
        base = QPointF(tip.x() - ux * head_len, tip.y() - uy * head_len)
        pts = [
            QPointF(a.x() + nx * hw, a.y() + ny * hw),
            QPointF(base.x() + nx * hw, base.y() + ny * hw),
            QPointF(base.x() + nx * head_w, base.y() + ny * head_w),
            tip,
            QPointF(base.x() - nx * head_w, base.y() - ny * head_w),
            QPointF(base.x() - nx * hw, base.y() - ny * hw),
            QPointF(a.x() - nx * hw, a.y() - ny * hw),
        ]
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(color))
        p.drawPolygon(QPolygonF(pts))

    def _draw_badge(self, p: QPainter, sq: int, cat: str) -> None:
        sym, col, _ = CAT[cat]
        rect = self.square_rect(sq)
        s = rect.width()
        r = s * 0.23
        c = QPointF(rect.right() - r * 0.78, rect.top() + r * 0.78)
        p.setPen(QPen(QColor(255, 255, 255, 230), max(1.5, s * 0.025)))
        p.setBrush(QColor(col))
        p.drawEllipse(c, r, r)
        font = QFont("Segoe UI")
        font.setBold(True)
        font.setPixelSize(max(8, int(r * (0.95 if len(sym) == 1 else 0.85))))
        p.setFont(font)
        p.setPen(QColor("#ffffff"))
        p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignCenter, sym)


class EvalBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(22)
        self._win = 50.0
        self._white_bottom = True

    def set_value(self, win_white: float, white_bottom: bool) -> None:
        self._win = win_white
        self._white_bottom = white_bottom
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor("#403d39"))
        h = r.height() * self._win / 100.0
        if self._white_bottom:
            p.fillRect(QRectF(0, r.height() - h, r.width(), h), QColor("#f2f2f2"))
        else:
            p.fillRect(QRectF(0, 0, r.width(), h), QColor("#f2f2f2"))
        p.setPen(QPen(QColor("#e07a1f"), 1))
        p.drawLine(0, r.height() // 2, r.width(), r.height() // 2)
        p.end()


class EvalGraph(QWidget):
    plySelected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._wins: List[float] = []
        self._cats: List[Optional[str]] = []
        self._cur = 0
        self.setMouseTracking(False)
        self.setCursor(Qt.PointingHandCursor)

    def set_data(self, wins: List[float], cats: List[Optional[str]]) -> None:
        self._wins = list(wins)
        self._cats = list(cats)
        self.update()

    def clear(self) -> None:
        self._wins, self._cats = [], []
        self.update()

    def set_current(self, ply: int) -> None:
        self._cur = ply
        self.update()

    PADX, PADY = 12, 10

    def _x(self, i: int) -> float:
        n = len(self._wins)
        w = self.width() - 2 * self.PADX
        return self.PADX + (i * w / (n - 1) if n > 1 else w / 2)

    def _y(self, win: float) -> float:
        h = self.height() - 2 * self.PADY
        return self.PADY + (1 - win / 100.0) * h

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        p.fillRect(r, QColor("#262421"))
        n = len(self._wins)
        if n < 2:
            p.setPen(QColor("#8b8987"))
            p.drawText(r, Qt.AlignCenter, "График оценки появится после анализа партии")
            p.end()
            return
        bottom = self.height() - self.PADY
        path = QPainterPath(QPointF(self._x(0), bottom))
        for i, w in enumerate(self._wins):
            path.lineTo(self._x(i), self._y(w))
        path.lineTo(self._x(n - 1), bottom)
        path.closeSubPath()
        p.fillPath(path, QColor("#d7d7d7"))

        pen = QPen(QColor("#e07a1f"), 1, Qt.DashLine)
        p.setPen(pen)
        p.drawLine(QPointF(self.PADX, self._y(50)), QPointF(self.width() - self.PADX, self._y(50)))

        line_pen = QPen(QColor("#7a7a7a"), 1.5)
        p.setPen(line_pen)
        for i in range(1, n):
            p.drawLine(QPointF(self._x(i - 1), self._y(self._wins[i - 1])), QPointF(self._x(i), self._y(self._wins[i])))

        # маркеры важных ходов
        for i, cat in enumerate(self._cats):
            if cat in ("brilliant", "mistake", "blunder"):
                p.setPen(QPen(QColor("#ffffff"), 1))
                p.setBrush(QColor(CAT[cat][1]))
                p.drawEllipse(QPointF(self._x(i), self._y(self._wins[i])), 4.0, 4.0)

        # текущий ход
        cx = self._x(max(0, min(n - 1, self._cur)))
        p.setPen(QPen(QColor("#ffcc33"), 2))
        p.drawLine(QPointF(cx, 2), QPointF(cx, self.height() - 2))
        p.setBrush(QColor("#ffcc33"))
        p.setPen(QPen(QColor("#262421"), 1))
        p.drawEllipse(QPointF(cx, self._y(self._wins[max(0, min(n - 1, self._cur))])), 5.0, 5.0)
        p.end()

    def _select_at(self, x: float) -> None:
        n = len(self._wins)
        if n < 2:
            return
        w = self.width() - 2 * self.PADX
        ply = int(round((x - self.PADX) / w * (n - 1)))
        self.plySelected.emit(max(0, min(n - 1, ply)))

    def mousePressEvent(self, e) -> None:
        self._select_at(e.position().x())

    def mouseMoveEvent(self, e) -> None:
        if e.buttons() & Qt.LeftButton:
            self._select_at(e.position().x())


class PasteDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Вставить PGN или FEN")
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Вставьте текст PGN (с заголовками или без) либо одну строку FEN / X-FEN / Shredder-FEN:"))
        self.edit = QPlainTextEdit()
        self.edit.setFont(QFont("Consolas", 10))
        lay.addWidget(self.edit, 1)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def text(self) -> str:
        return self.edit.toPlainText()


# ============================================================================
#                                ГЛАВНОЕ ОКНО
# ============================================================================


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chess Deep Analyzer")
        self.resize(1280, 860)
        self.settings = QSettings("ChessDeepAnalyzer", "Local")

        # состояние партии
        self.start_board = chess.Board()
        self.moves: List[chess.Move] = []
        self.sans: List[str] = []
        self.boards: List[chess.Board] = [chess.Board()]
        self.headers: Dict[str, str] = {}
        self.source_text = ""
        self.ply = 0

        # состояние анализа
        self.result: Optional[AnalysisResult] = None
        self.worker: Optional[AnalysisWorker] = None
        self.caches: Dict[tuple, Dict[str, List[Line]]] = {}

        self._build_ui()
        self._load_settings()
        self._setup_shortcuts()
        self._rebuild_table()
        self._refresh_view()

    # ================================================================ UI ===
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        split = QSplitter(Qt.Vertical)
        root.addWidget(split)

        top = QWidget()
        top_l = QHBoxLayout(top)
        top_l.setContentsMargins(0, 0, 0, 0)
        split.addWidget(top)

        # ---------------- левая часть: доска ----------------
        left = QVBoxLayout()
        self.lbl_title = QLabel("Новая позиция")
        self.lbl_title.setStyleSheet("font-size:15px; font-weight:600;")
        left.addWidget(self.lbl_title)

        board_row = QHBoxLayout()
        self.eval_bar = EvalBar()
        self.board_w = BoardWidget()
        board_row.addWidget(self.eval_bar)
        board_row.addWidget(self.board_w, 1)
        left.addLayout(board_row, 1)

        nav = QHBoxLayout()
        self.btn_first = QPushButton("⏮")
        self.btn_prev = QPushButton("◀")
        self.btn_next = QPushButton("▶")
        self.btn_last = QPushButton("⏭")
        self.btn_flip = QPushButton("⇅ Перевернуть")
        for b in (self.btn_first, self.btn_prev, self.btn_next, self.btn_last):
            b.setFixedWidth(52)
        self.btn_first.clicked.connect(lambda: self.set_ply(0))
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        self.btn_last.clicked.connect(lambda: self.set_ply(len(self.moves)))
        self.btn_flip.clicked.connect(self.flip_board)
        self.chk_arrow = QCheckBox("Стрелка лучшего хода")
        self.chk_arrow.setChecked(True)
        self.chk_arrow.toggled.connect(lambda _=None: self._refresh_view())
        nav.addWidget(self.btn_first)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.btn_next)
        nav.addWidget(self.btn_last)
        nav.addSpacing(10)
        nav.addWidget(self.btn_flip)
        nav.addStretch(1)
        nav.addWidget(self.chk_arrow)
        left.addLayout(nav)

        self.lbl_eval = QLabel("")
        self.lbl_eval.setStyleSheet("font-size:14px; font-weight:600;")
        self.lbl_comment = QLabel("")
        self.lbl_comment.setWordWrap(True)
        self.lbl_comment.setMinimumHeight(40)
        left.addWidget(self.lbl_eval)
        left.addWidget(self.lbl_comment)
        top_l.addLayout(left, 3)

        # ---------------- правая часть ----------------
        right = QVBoxLayout()
        btns = QHBoxLayout()
        self.btn_open = QPushButton("📂 Загрузить PGN…")
        self.btn_paste = QPushButton("📋 Вставить PGN/FEN…")
        self.btn_open.clicked.connect(self.open_pgn)
        self.btn_paste.clicked.connect(self.paste_text)
        btns.addWidget(self.btn_open)
        btns.addWidget(self.btn_paste)
        right.addLayout(btns)

        act = QHBoxLayout()
        self.btn_analyze = QPushButton("▶ Анализировать")
        self.btn_analyze.setStyleSheet("font-weight:700; padding:6px;")
        self.btn_cancel = QPushButton("✖ Отмена")
        self.btn_cancel.setEnabled(False)
        self.btn_analyze.clicked.connect(self.start_analysis)
        self.btn_cancel.clicked.connect(self.cancel_analysis)
        act.addWidget(self.btn_analyze, 2)
        act.addWidget(self.btn_cancel, 1)
        right.addLayout(act)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.lbl_status = QLabel("Готово. Загрузите партию и укажите путь к UCI-движку (вкладка «Настройки»).")
        self.lbl_status.setWordWrap(True)
        right.addWidget(self.progress)
        right.addWidget(self.lbl_status)

        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        top_l.addLayout(right, 2)

        # --- вкладка: ходы ---
        tab_moves = QWidget()
        tm = QVBoxLayout(tab_moves)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["№", "Белые", "Чёрные"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.cellClicked.connect(self._on_cell_clicked)
        tm.addWidget(self.table, 1)
        tm.addWidget(QLabel("Линии движка для текущей позиции:"))
        self.txt_lines = QPlainTextEdit()
        self.txt_lines.setReadOnly(True)
        self.txt_lines.setFont(QFont("Consolas", 9))
        self.txt_lines.setFixedHeight(120)
        tm.addWidget(self.txt_lines)
        self.tabs.addTab(tab_moves, "Ходы")

        # --- вкладка: итоги ---
        tab_sum = QWidget()
        sl = QVBoxLayout(tab_sum)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.addWidget(QLabel(""), 0, 0)
        hw, hb = QLabel("<b>Белые</b>"), QLabel("<b>Чёрные</b>")
        hw.setAlignment(Qt.AlignCenter)
        hb.setAlignment(Qt.AlignCenter)
        grid.addWidget(hw, 0, 1)
        grid.addWidget(hb, 0, 2)
        grid.addWidget(QLabel("<b>Точность</b>"), 1, 0)
        self.lbl_acc_w = QLabel("—")
        self.lbl_acc_b = QLabel("—")
        for l in (self.lbl_acc_w, self.lbl_acc_b):
            l.setAlignment(Qt.AlignCenter)
            l.setStyleSheet("font-size:20px; font-weight:700;")
        grid.addWidget(self.lbl_acc_w, 1, 1)
        grid.addWidget(self.lbl_acc_b, 1, 2)
        self.count_labels: Dict[Tuple[bool, str], QLabel] = {}
        for r, (key, sym, col, name) in enumerate(CATEGORIES, start=2):
            tag = QLabel("<span style='color:%s; font-weight:700'>%s</span>  %s" % (col, sym, name))
            grid.addWidget(tag, r, 0)
            for c, color in ((1, chess.WHITE), (2, chess.BLACK)):
                lab = QLabel("—")
                lab.setAlignment(Qt.AlignCenter)
                self.count_labels[(color, key)] = lab
                grid.addWidget(lab, r, c)
        sl.addLayout(grid)
        sl.addStretch(1)
        self.tabs.addTab(tab_sum, "Итоги")

        # --- вкладка: настройки ---
        tab_set = QWidget()
        self.tab_settings = tab_set
        form = QFormLayout(tab_set)
        path_row = QHBoxLayout()
        self.ed_engine = QLineEdit()
        self.ed_engine.setPlaceholderText("Путь к UCI-движку (например, stockfish)")
        btn_browse = QPushButton("Обзор…")
        btn_browse.clicked.connect(self.browse_engine)
        path_row.addWidget(self.ed_engine, 1)
        path_row.addWidget(btn_browse)
        form.addRow("Движок:", path_row)

        cpu = os.cpu_count() or 2
        self.sp_depth = QSpinBox()
        self.sp_depth.setRange(0, 99)
        self.sp_depth.setSpecialValueText("выкл")
        self.sp_depth.setValue(16)
        self.sp_time = QSpinBox()
        self.sp_time.setRange(0, 600000)
        self.sp_time.setSingleStep(100)
        self.sp_time.setSuffix(" мс")
        self.sp_time.setSpecialValueText("выкл")
        self.sp_threads = QSpinBox()
        self.sp_threads.setRange(1, 1024)
        self.sp_threads.setValue(max(1, cpu // 2))
        self.sp_hash = QSpinBox()
        self.sp_hash.setRange(1, 1048576)
        self.sp_hash.setSuffix(" МБ")
        self.sp_hash.setValue(256)
        self.sp_mpv = QSpinBox()
        self.sp_mpv.setRange(2, 10)
        self.sp_mpv.setValue(3)
        self.chk960 = QCheckBox("Chess960 (Fischer Random)")
        self.chk960.setToolTip("Определяется автоматически из [Variant \"Chess960\"] / FEN; можно включить вручную.")
        self.chk960.toggled.connect(self._on_960_toggled)

        form.addRow("Глубина (Depth):", self.sp_depth)
        form.addRow("Время на ход (Movetime):", self.sp_time)
        form.addRow("Потоки (Threads):", self.sp_threads)
        form.addRow("Хеш (Hash):", self.sp_hash)
        form.addRow("Линии (MultiPV):", self.sp_mpv)
        form.addRow("", self.chk960)
        note = QLabel(
            "Если заданы и глубина, и время — поиск остановится по тому лимиту, который наступит раньше. "
            "MultiPV ≥ 2 нужен для определения «бриллиантовых» ходов."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#9a9896;")
        form.addRow(note)
        self.tabs.addTab(tab_set, "Настройки")

        # ---------------- график ----------------
        self.graph = EvalGraph()
        self.graph.plySelected.connect(self.set_ply)
        split.addWidget(self.graph)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 1)
        split.setSizes([700, 150])

    def _setup_shortcuts(self) -> None:
        for key, fn in (
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("Home", lambda: self.set_ply(0)),
            ("End", lambda: self.set_ply(len(self.moves))),
        ):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(fn)

    # ======================================================== настройки ===
    def _load_settings(self) -> None:
        s = self.settings
        path = s.value("engine_path", "", type=str)
        if not path:
            found = shutil.which("stockfish")
            path = found or ""
        self.ed_engine.setText(path)
        self.sp_depth.setValue(int(s.value("depth", 16)))
        self.sp_time.setValue(int(s.value("movetime", 0)))
        self.sp_threads.setValue(int(s.value("threads", max(1, (os.cpu_count() or 2) // 2))))
        self.sp_hash.setValue(int(s.value("hash", 256)))
        self.sp_mpv.setValue(int(s.value("multipv", 3)))
        self.last_dir = s.value("last_dir", "", type=str)

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("engine_path", self.ed_engine.text().strip())
        s.setValue("depth", self.sp_depth.value())
        s.setValue("movetime", self.sp_time.value())
        s.setValue("threads", self.sp_threads.value())
        s.setValue("hash", self.sp_hash.value())
        s.setValue("multipv", self.sp_mpv.value())
        s.setValue("last_dir", self.last_dir)
        s.sync()

    def browse_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Выберите UCI-движок", self.last_dir or "")
        if path:
            self.ed_engine.setText(path)
            self.last_dir = os.path.dirname(path)
            self._save_settings()

    # ============================================================ ввод ===
    def open_pgn(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть PGN", self.last_dir or "", "PGN (*.pgn *.txt);;Все файлы (*)"
        )
        if not path:
            return
        self.last_dir = os.path.dirname(path)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as exc:
            QMessageBox.warning(self, "Ошибка", "Не удалось прочитать файл:\n%s" % exc)
            return
        self.load_text(text)

    def paste_text(self) -> None:
        dlg = PasteDialog(self)
        if dlg.exec() == QDialog.Accepted:
            self.load_text(dlg.text())

    def _on_960_toggled(self, _checked: bool) -> None:
        if self.source_text and not (self.worker and self.worker.isRunning()):
            self.load_text(self.source_text, quiet=True)

    def load_text(self, text: str, quiet: bool = False) -> None:
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Анализ выполняется", "Дождитесь окончания анализа или отмените его.")
            return
        try:
            parsed = parse_input(text, self.chk960.isChecked())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Ошибка загрузки", str(exc))
            return
        self.source_text = text
        self.chk960.blockSignals(True)
        self.chk960.setChecked(parsed.chess960)
        self.chk960.blockSignals(False)

        self.start_board = parsed.start_board
        self.moves = parsed.moves
        self.headers = parsed.headers
        b = parsed.start_board.copy(stack=False)
        self.boards = [b.copy(stack=False)]
        self.sans = []
        for m in self.moves:
            self.sans.append(b.san(m))
            b.push(m)
            self.boards.append(b.copy(stack=False))

        self.result = None
        self.graph.clear()
        self._reset_summary()
        self.progress.setValue(0)
        w = self.headers.get("White", "?")
        bl = self.headers.get("Black", "?")
        res = self.headers.get("Result", "")
        title = "%s — %s   %s" % (w, bl, res) if self.headers.get("White") or self.headers.get("Black") else (
            self.headers.get("Event", "Позиция")
        )
        if parsed.chess960:
            title += "   [Chess960]"
        self.lbl_title.setText(title)
        msg = "Загружено ходов: %d." % len(self.moves)
        if parsed.warning:
            msg += " " + parsed.warning
        self.lbl_status.setText(msg)
        self.ply = 0
        self._rebuild_table()
        self._refresh_view()

    # ======================================================== навигация ===
    def step(self, delta: int) -> None:
        self.set_ply(self.ply + delta)

    def set_ply(self, ply: int) -> None:
        ply = max(0, min(len(self.moves), int(ply)))
        self.ply = ply
        self._refresh_view()

    def flip_board(self) -> None:
        self.board_w.set_orientation(not self.board_w.orientation)
        self._refresh_view()

    def _on_cell_clicked(self, r: int, c: int) -> None:
        it = self.table.item(r, c)
        if it is None:
            return
        data = it.data(Qt.UserRole)
        if data is not None:
            self.set_ply(int(data))

    # ========================================================= просмотр ===
    def _cell_for_ply(self, ply: int) -> Tuple[int, int]:
        off = 1 if self.start_board.turn == chess.BLACK else 0
        idx = ply - 1 + off
        return idx // 2, 1 + idx % 2

    def _rebuild_table(self) -> None:
        t = self.table
        t.clearContents()
        off = 1 if self.start_board.turn == chess.BLACK else 0
        rows = (len(self.moves) + off + 1) // 2
        t.setRowCount(rows)
        start_num = self.start_board.fullmove_number
        for r in range(rows):
            it = QTableWidgetItem(str(start_num + r))
            it.setForeground(QColor("#9a9896"))
            t.setItem(r, 0, it)
        if off and rows:
            t.setItem(0, 1, QTableWidgetItem("…"))
        infos = self.result.infos if self.result else None
        for i, san in enumerate(self.sans):
            r, c = self._cell_for_ply(i + 1)
            text = san
            item = QTableWidgetItem()
            info = infos[i] if infos else None
            if info:
                sym, col, _ = CAT[info.category]
                text = "%s  %s" % (san, sym)
                item.setForeground(QColor(col))
                if info.category in ("brilliant", "mistake", "blunder"):
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
            item.setText(text)
            item.setData(Qt.UserRole, i + 1)
            t.setItem(r, c, item)

    def _refresh_view(self) -> None:
        p = self.ply
        board = self.boards[p]
        prev = self.boards[p - 1] if p > 0 else None
        last = None
        badge = None
        arrow = None
        info: Optional[MoveInfo] = None
        if p > 0:
            mv = self.moves[p - 1]
            to = shown_target(prev, mv)
            last = (mv.from_square, to)
            if self.result and self.result.infos[p - 1]:
                info = self.result.infos[p - 1]
                badge = (to, info.category)
        if self.chk_arrow.isChecked() and self.result:
            if info and info.category not in ("best", "brilliant") and info.best_move is not None:
                bm = info.best_move
                arrow = (bm.from_square, shown_target(prev, bm), QColor(60, 160, 70, 200))
            else:
                lines = self.result.evals[p]
                if lines:
                    bm = lines[0].move
                    arrow = (bm.from_square, shown_target(board, bm), QColor(40, 120, 200, 190))
        self.board_w.set_position(board, last, arrow, badge)

        # оценка
        if self.result:
            ww = self.result.white_win[p]
            self.lbl_eval.setText(
                "Оценка: %s   (Win% белых: %.1f)" % (fmt_eval(self.result.white_cp[p], self.result.mates[p]), ww)
            )
            self.eval_bar.set_value(ww, self.board_w.orientation == chess.WHITE)
        else:
            self.lbl_eval.setText("")
            self.eval_bar.set_value(50.0, self.board_w.orientation == chess.WHITE)

        # комментарий
        if p == 0:
            self.lbl_comment.setText("Начальная позиция. Ходов: %d. Используйте ← → Home End." % len(self.moves))
        else:
            num = prev.fullmove_number
            dots = "." if prev.turn == chess.WHITE else "..."
            txt = "<b>%d%s %s</b>" % (num, dots, self.sans[p - 1])
            if info:
                sym, col, name = CAT[info.category]
                txt += " — <span style='color:%s; font-weight:700'>%s %s</span>" % (col, sym, name)
                txt += "  (потеря Win%%: %.1f)" % info.loss
                if info.category not in ("best", "brilliant") and info.best_san != self.sans[p - 1]:
                    txt += "<br>Лучше было: <b>%s</b>" % info.best_san
            self.lbl_comment.setText(txt)

        self._update_lines(board, p)

        # таблица и график
        if p > 0:
            r, c = self._cell_for_ply(p)
            self.table.setCurrentCell(r, c)
            self.table.scrollToItem(self.table.item(r, c))
        else:
            self.table.clearSelection()
        self.graph.set_current(p)

    def _update_lines(self, board: chess.Board, p: int) -> None:
        if not self.result:
            self.txt_lines.setPlainText("Анализ не выполнен.")
            return
        lines = self.result.evals[p]
        if not lines:
            self.txt_lines.setPlainText("Партия окончена." if board.is_game_over() else "Нет данных.")
            return
        out = []
        for i, l in enumerate(lines, start=1):
            try:
                var = board.variation_san(l.pv[:6])
            except Exception:
                var = " ".join(m.uci() for m in l.pv[:6])
            out.append("%d) %7s  d%-2d %s" % (i, fmt_eval(l.cp, l.mate), l.depth, var))
        self.txt_lines.setPlainText("\n".join(out))

    # ========================================================== итоги ===
    def _reset_summary(self) -> None:
        self.lbl_acc_w.setText("—")
        self.lbl_acc_b.setText("—")
        for lab in self.count_labels.values():
            lab.setText("—")

    def _show_summary(self, res: AnalysisResult) -> None:
        aw, ab = res.accuracy
        self.lbl_acc_w.setText("%.1f%%" % aw if aw is not None else "—")
        self.lbl_acc_b.setText("%.1f%%" % ab if ab is not None else "—")
        for (color, key), lab in self.count_labels.items():
            lab.setText(str(res.counts[color][key]))

    # ========================================================= анализ ===
    def _set_busy(self, busy: bool) -> None:
        self.btn_analyze.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_open.setEnabled(not busy)
        self.btn_paste.setEnabled(not busy)
        self.tab_settings.setEnabled(not busy)

    def start_analysis(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        path = self.ed_engine.text().strip()
        if not path or not os.path.isfile(path):
            found = shutil.which(path) if path else None
            if not found:
                QMessageBox.warning(self, "Движок не найден", "Укажите корректный путь к исполняемому файлу UCI-движка.")
                self.tabs.setCurrentWidget(self.tab_settings)
                return
            path = found
        depth, movetime = self.sp_depth.value(), self.sp_time.value()
        if depth == 0 and movetime == 0:
            depth = 14
            self.sp_depth.setValue(14)
        self._save_settings()

        sig = (depth, movetime, self.sp_mpv.value(), self.chk960.isChecked())
        cache = self.caches.setdefault(sig, {})
        self.worker = AnalysisWorker(
            path,
            self.boards,
            self.moves,
            self.sans,
            cache,
            depth,
            movetime,
            self.sp_threads.value(),
            self.sp_hash.value(),
            self.sp_mpv.value(),
            self,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.result_ready.connect(self._on_result)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.finished.connect(self._on_worker_finished)
        self.progress.setValue(0)
        self.lbl_status.setText("Запуск движка…")
        self._set_busy(True)
        self.worker.start()

    def cancel_analysis(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText("Отмена анализа, завершаю движок…")

    def _on_progress(self, done: int, total: int, cached: int) -> None:
        self.progress.setValue(int(done * 100 / max(1, total)))
        extra = " (из кэша: %d)" % cached if cached else ""
        self.lbl_status.setText("Анализ позиции %d / %d%s" % (done, total, extra))

    def _on_result(self, res: AnalysisResult) -> None:
        self.result = res
        self.progress.setValue(100)
        self._show_summary(res)
        cats = [None] + [i.category if i else None for i in res.infos]
        self.graph.set_data(res.white_win, cats)
        self._rebuild_table()
        self._refresh_view()
        self.lbl_status.setText("Анализ завершён.")
        if res.accuracy[0] is not None:
            self.tabs.setCurrentIndex(1)

    def _on_failed(self, msg: str) -> None:
        self.lbl_status.setText("Ошибка анализа.")
        QMessageBox.critical(self, "Ошибка движка", msg)

    def _on_cancelled(self) -> None:
        self.lbl_status.setText("Анализ отменён (проанализированные позиции сохранены в кэше).")

    def _on_worker_finished(self) -> None:
        self._set_busy(False)
        w = self.worker
        self.worker = None
        if w is not None:
            w.deleteLater()

    # ========================================================== выход ===
    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(60000)  # поток сам вызывает engine.quit() в finally
        self._save_settings()
        event.accept()


# ============================================================================
#                                    MAIN
# ============================================================================


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#2b2926"))
    pal.setColor(QPalette.WindowText, QColor("#e6e4e1"))
    pal.setColor(QPalette.Base, QColor("#211f1c"))
    pal.setColor(QPalette.AlternateBase, QColor("#2b2926"))
    pal.setColor(QPalette.ToolTipBase, QColor("#2b2926"))
    pal.setColor(QPalette.ToolTipText, QColor("#e6e4e1"))
    pal.setColor(QPalette.Text, QColor("#e6e4e1"))
    pal.setColor(QPalette.Button, QColor("#3a3733"))
    pal.setColor(QPalette.ButtonText, QColor("#e6e4e1"))
    pal.setColor(QPalette.BrightText, QColor("#ff5555"))
    pal.setColor(QPalette.Highlight, QColor("#5d8f2f"))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#7a7876"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#7a7876"))
    app.setPalette(pal)


def main() -> None:
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
