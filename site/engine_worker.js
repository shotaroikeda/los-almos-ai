/* Los Alamos AlphaZero — Self-Contained Browser Engine Web Worker
 *
 * Includes:
 * - Inline WebAssembly f32x4 SIMD sgemm4x4 kernel (zero CDN, zero COOP/COEP headers)
 * - Exact LAZ1 fp16 binary decoder & LosAlamosTransformerNet forward pass (v4 coord_mlp + draw2 + qknorm + sandwich_norm + spatial_tanh)
 * - Exact 6x6 Los Alamos Chess rules (King-capture, auto-Queen, 2-fold repetition, non-adjacent K vs K draw, 200-ply limit)
 * - BranchingMCTS with piece-scaled FPU, gamma=0.99 discounted backup, virtual-loss batching, win-in-1 leaf backup, subtree reuse
 * - StaticGameSessionManager matching FastAPI /api/* state payloads
 */

"use strict";

if (typeof importScripts === "function" && typeof globalThis.LAZ_TABLES === "undefined") {
  importScripts("./engine_tables.js");
}

const TABLES = globalThis.LAZ_TABLES;

// Verified inline WASM module: exports mem (640 pages = 40 MiB) and sgemm4x4(M, N, K, aPtr, bTPtr, cPtr)
// C[M, N] = A[M, K] * BT[N, K]^T with 4x4 v128 f32x4 register blocking. Requires M,N,K % 4 === 0.
const SGEMM_WASM_B64 =
  "AGFzbQEAAAABCgFgBn9/f39/fwADAgEABQQBAIAFBxICA21lbQIACHNnZW1tNHg0AAAKlAgBkQgCDn8VeyACQQJ0IQkgAUECdCETQQAhBgJAA0AgBiAATw0BIAMgBiAJbGoiCiAJaiILIAlqIgwgCWohDUEAIQcCQANAIAcgAU8NASAEIAcgCWxqIg4gCWoiDyAJaiIQIAlqIRFBAP0RIRRBAP0RIRVBAP0RIRZBAP0RIRdBAP0RIRhBAP0RIRlBAP0RIRpBAP0RIRtBAP0RIRxBAP0RIR1BAP0RIR5BAP0RIR9BAP0RISBBAP0RISFBAP0RISJBAP0RISNBACEIAkADQCAIIAlPDQEgCiAIav0AAgAhJCALIAhq/QACACElIAwgCGr9AAIAISYgDSAIav0AAgAhJyAOIAhq/QACACEoIBQgJCAo/eYB/eQBIRQgGCAlICj95gH95AEhGCAcICYgKP3mAf3kASEcICAgJyAo/eYB/eQBISAgDyAIav0AAgAhKCAVICQgKP3mAf3kASEVIBkgJSAo/eYB/eQBIRkgHSAmICj95gH95AEhHSAhICcgKP3mAf3kASEhIBAgCGr9AAIAISggFiAkICj95gH95AEhFiAaICUgKP3mAf3kASEaIB4gJiAo/eYB/eQBIR4gIiAnICj95gH95AEhIiARIAhq/QACACEoIBcgJCAo/eYB/eQBIRcgGyAlICj95gH95AEhGyAfICYgKP3mAf3kASEfICMgJyAo/eYB/eQBISMgCEEQaiEIDAALCyAFIAYgE2xqIAdBAnRqIRIgEiAU/R8AIBT9HwGSIBT9HwKSIBT9HwOSOAIAIBIgFf0fACAV/R8BkiAV/R8CkiAV/R8DkjgCBCASIBb9HwAgFv0fAZIgFv0fApIgFv0fA5I4AgggEiAX/R8AIBf9HwGSIBf9HwKSIBf9HwOSOAIMIBIgE2ohEiASIBj9HwAgGP0fAZIgGP0fApIgGP0fA5I4AgAgEiAZ/R8AIBn9HwGSIBn9HwKSIBn9HwOSOAIEIBIgGv0fACAa/R8BkiAa/R8CkiAa/R8DkjgCCCASIBv9HwAgG/0fAZIgG/0fApIgG/0fA5I4AgwgEiATaiESIBIgHP0fACAc/R8BkiAc/R8CkiAc/R8DkjgCACASIB39HwAgHf0fAZIgHf0fApIgHf0fA5I4AgQgEiAe/R8AIB79HwGSIB79HwKSIB79HwOSOAIIIBIgH/0fACAf/R8BkiAf/R8CkiAf/R8DkjgCDCASIBNqIRIgEiAg/R8AICD9HwGSICD9HwKSICD9HwOSOAIAIBIgIf0fACAh/R8BkiAh/R8CkiAh/R8DkjgCBCASICL9HwAgIv0fAZIgIv0fApIgIv0fA5I4AgggEiAj/R8AICP9HwGSICP9HwKSICP9HwOSOAIMIAdBBGohBwwACwsgBkEEaiEGDAALCws=";

function decodeBase64(b64) {
  if (typeof atob === "function") {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(b64, "base64"));
}

// ============================================================
// 1. Constants, Types, Zobrist & Action Geometry Tables
// ============================================================

const WIDTH = 6;
const HEIGHT = 6;
const NUM_SQUARES = 36;
const NUM_ACTIONS = 740;
const NUM_PIECE_TYPES = 5;
const MAX_DEPTH = 200;
const EMPTY = 0;

const WHITE = 0;
const BLACK = 1;

const PT_KING = 0;
const PT_QUEEN = 1;
const PT_ROOK = 2;
const PT_KNIGHT = 3;
const PT_PAWN = 4;

const WHITE_KING_VAL = 1;
const BLACK_KING_VAL = 6;
const WHITE_QUEEN_VAL = 2;
const BLACK_QUEEN_VAL = 7;
const WHITE_PAWN_VAL = 5;
const BLACK_PAWN_VAL = 10;

const FILES = "abcdef";
const RANKS = "123456";
const PIECE_CHARS_UPPER = ["K", "Q", "R", "N", "P"];
const PIECE_CHAR_BY_VAL = [".", "K", "Q", "R", "N", "P", "k", "q", "r", "n", "p"];
const KEY_CHAR_BY_VAL = "0123456789a";
const CHAR_TO_PT = { k: 0, q: 1, r: 2, n: 3, p: 4 };
const BACK_RANK_TYPES = [PT_ROOK, PT_KNIGHT, PT_QUEEN, PT_KING, PT_KNIGHT, PT_ROOK];
const MATERIAL_WEIGHTS = [0.0, 9.0, 5.0, 3.0, 1.0];

const MASK64 = 0xffffffffffffffffn;
const PIECE_KEYS = TABLES.PIECE_KEYS_HEX.map((row) => row.map((h) => BigInt(h)));
const BLACK_TO_MOVE_KEY = BigInt(TABLES.BLACK_TO_MOVE_KEY_HEX);
const ACTION_FROM_SQ = Int16Array.from(TABLES.ACTION_FROM_SQ);
const ACTION_TO_SQ = Int16Array.from(TABLES.ACTION_TO_SQ);
const ACTION_FLAT_IDX = Int32Array.from(
  TABLES.ACTION_FROM_SQ.map((f, i) => f * NUM_SQUARES + TABLES.ACTION_TO_SQ[i])
);
const MOVE_TO_ACTION = Int16Array.from(TABLES.MOVE_TO_ACTION_FLAT);

function sqToAlg(sq) {
  return FILES[sq % WIDTH] + RANKS[(sq / WIDTH) | 0];
}

function flipSqY(sq) {
  const x = sq % WIDTH;
  const y = (sq / WIDTH) | 0;
  return (HEIGHT - 1 - y) * WIDTH + x;
}

function moveUci(fromSq, toSq) {
  return sqToAlg(fromSq) + sqToAlg(toSq);
}

function moveKey(fromSq, toSq) {
  return fromSq * 36 + toSq;
}

function moveToCanonicalAction(fromSq, toSq, player) {
  const cf = player === WHITE ? fromSq : flipSqY(fromSq);
  const ct = player === WHITE ? toSq : flipSqY(toSq);
  return MOVE_TO_ACTION[cf * 36 + ct];
}

// Precomputed move tables
function inBounds(x, y) {
  return x >= 0 && x < WIDTH && y >= 0 && y < HEIGHT;
}

function buildLeaperTargets(dirs) {
  const tbl = new Array(NUM_SQUARES);
  for (let sq = 0; sq < NUM_SQUARES; sq++) {
    const x = sq % WIDTH;
    const y = (sq / WIDTH) | 0;
    const out = [];
    for (const [dx, dy] of dirs) {
      if (inBounds(x + dx, y + dy)) out.push((y + dy) * WIDTH + (x + dx));
    }
    tbl[sq] = out;
  }
  return tbl;
}

function buildRays(dirs) {
  const tbl = new Array(NUM_SQUARES);
  for (let sq = 0; sq < NUM_SQUARES; sq++) {
    const x = sq % WIDTH;
    const y = (sq / WIDTH) | 0;
    const rays = [];
    for (const [dx, dy] of dirs) {
      const ray = [];
      let nx = x + dx;
      let ny = y + dy;
      while (inBounds(nx, ny)) {
        ray.push(ny * WIDTH + nx);
        nx += dx;
        ny += dy;
      }
      if (ray.length) rays.push(ray);
    }
    tbl[sq] = rays;
  }
  return tbl;
}

const KING_DIRS = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]];
const KNIGHT_DIRS = [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];
const ROOK_DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const BISHOP_DIRS = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const QUEEN_DIRS = ROOK_DIRS.concat(BISHOP_DIRS);

const KING_TARGETS = buildLeaperTargets(KING_DIRS);
const KING_TARGET_SETS = KING_TARGETS.map((arr) => new Set(arr));
const KNIGHT_TARGETS = buildLeaperTargets(KNIGHT_DIRS);
const ROOK_RAYS = buildRays(ROOK_DIRS);
const BISHOP_RAYS = buildRays(BISHOP_DIRS);
const QUEEN_RAYS = buildRays(QUEEN_DIRS);

const PAWN_PUSH = [new Int8Array(NUM_SQUARES), new Int8Array(NUM_SQUARES)];
const PAWN_CAPTURES = [new Array(NUM_SQUARES), new Array(NUM_SQUARES)];
for (let p = 0; p < 2; p++) {
  const dy = p === WHITE ? 1 : -1;
  for (let sq = 0; sq < NUM_SQUARES; sq++) {
    const x = sq % WIDTH;
    const y = (sq / WIDTH) | 0;
    const ny = y + dy;
    if (ny >= 0 && ny < HEIGHT) {
      PAWN_PUSH[p][sq] = ny * WIDTH + x;
      const caps = [];
      if (x - 1 >= 0) caps.push(ny * WIDTH + (x - 1));
      if (x + 1 < WIDTH) caps.push(ny * WIDTH + (x + 1));
      PAWN_CAPTURES[p][sq] = caps;
    } else {
      PAWN_PUSH[p][sq] = -1;
      PAWN_CAPTURES[p][sq] = [];
    }
  }
}

// ============================================================
// 2. Board, BoardState, Move Generation & Termination Rules
// ============================================================

class Board {
  constructor(squares, kingSqWhite, kingSqBlack, pieceCount, zobrist) {
    this.squares = squares; // Uint8Array(36)
    this.kingSqWhite = kingSqWhite; // int | null
    this.kingSqBlack = kingSqBlack; // int | null
    this.pieceCount = pieceCount;
    this.zobrist = zobrist; // BigInt
  }

  static fromSquares(arr) {
    const sqs = Uint8Array.from(arr);
    let kw = null;
    let kb = null;
    let cnt = 0;
    let z = 0n;
    for (let sq = 0; sq < NUM_SQUARES; sq++) {
      const val = sqs[sq];
      if (val !== EMPTY) {
        cnt += 1;
        z = (z ^ PIECE_KEYS[val][sq]) & MASK64;
        if (val === WHITE_KING_VAL) kw = sq;
        else if (val === BLACK_KING_VAL) kb = sq;
      }
    }
    return new Board(sqs, kw, kb, cnt, z);
  }

  static losAlamos() {
    const arr = new Uint8Array(NUM_SQUARES);
    for (let x = 0; x < WIDTH; x++) {
      const pt = BACK_RANK_TYPES[x];
      arr[x] = 1 + pt;
      arr[WIDTH + x] = WHITE_PAWN_VAL;
      arr[(HEIGHT - 2) * WIDTH + x] = BLACK_PAWN_VAL;
      arr[(HEIGHT - 1) * WIDTH + x] = 1 + NUM_PIECE_TYPES + pt;
    }
    return Board.fromSquares(arr);
  }

  static fromFen6(fen) {
    const parts = fen.trim().split(/\s+/);
    if (parts.length !== 1 && parts.length !== 2) {
      throw new Error(`Invalid fen6 string: ${fen}`);
    }
    const rows = parts[0].split("/");
    if (rows.length !== HEIGHT) {
      throw new Error(`Expected ${HEIGHT} ranks in fen6: ${fen}`);
    }
    const arr = new Uint8Array(NUM_SQUARES);
    for (let ri = 0; ri < rows.length; ri++) {
      const row = rows[ri];
      const y = HEIGHT - 1 - ri;
      let x = 0;
      for (let i = 0; i < row.length; i++) {
        const ch = row[i];
        if (ch >= "0" && ch <= "9") {
          x += Number(ch);
        } else {
          const pt = CHAR_TO_PT[ch.toLowerCase()];
          if (pt === undefined) throw new Error(`Unsupported piece char: ${ch}`);
          const p = ch === ch.toUpperCase() ? WHITE : BLACK;
          if (x >= WIDTH) throw new Error(`Rank overflow in fen6 row: ${row}`);
          arr[y * WIDTH + x] = 1 + p * NUM_PIECE_TYPES + pt;
          x += 1;
        }
      }
      if (x !== WIDTH) throw new Error(`Rank width mismatch in fen6 row: ${row}`);
    }
    let player = WHITE;
    if (parts.length === 2) {
      if (parts[1] === "w") player = WHITE;
      else if (parts[1] === "b") player = BLACK;
      else throw new Error(`Invalid side to move: ${parts[1]}`);
    }
    return [Board.fromSquares(arr), player];
  }

  kingSq(player) {
    return player === WHITE ? this.kingSqWhite : this.kingSqBlack;
  }

  makeMove(fromSq, toSq) {
    const moving = this.squares[fromSq];
    const captured = this.squares[toSq];
    const player = moving <= NUM_PIECE_TYPES ? WHITE : BLACK;
    const pt = moving <= NUM_PIECE_TYPES ? moving - 1 : moving - 1 - NUM_PIECE_TYPES;
    const toY = (toSq / WIDTH) | 0;
    let placed = moving;
    if (pt === PT_PAWN && (toY === 0 || toY === HEIGHT - 1)) {
      placed = player === WHITE ? WHITE_QUEEN_VAL : BLACK_QUEEN_VAL;
    }

    const next = new Uint8Array(this.squares);
    next[fromSq] = EMPTY;
    next[toSq] = placed;

    let z = this.zobrist ^ PIECE_KEYS[moving][fromSq];
    if (captured !== EMPTY) z ^= PIECE_KEYS[captured][toSq];
    z = (z ^ PIECE_KEYS[placed][toSq]) & MASK64;

    const pc = this.pieceCount - (captured !== EMPTY ? 1 : 0);
    let kw = this.kingSqWhite;
    let kb = this.kingSqBlack;
    if (captured === WHITE_KING_VAL) kw = null;
    else if (captured === BLACK_KING_VAL) kb = null;
    if (moving === WHITE_KING_VAL) kw = toSq;
    else if (moving === BLACK_KING_VAL) kb = toSq;

    return new Board(next, kw, kb, pc, z);
  }

  toFen6(player) {
    const rows = [];
    for (let y = HEIGHT - 1; y >= 0; y--) {
      let empty = 0;
      let r = "";
      for (let x = 0; x < WIDTH; x++) {
        const v = this.squares[y * WIDTH + x];
        if (v === EMPTY) {
          empty += 1;
        } else {
          if (empty) {
            r += String(empty);
            empty = 0;
          }
          r += PIECE_CHAR_BY_VAL[v];
        }
      }
      if (empty) r += String(empty);
      rows.push(r);
    }
    return `${rows.join("/")} ${player === WHITE ? "w" : "b"}`;
  }

  pieceCountsBySide() {
    const w = { K: 0, Q: 0, R: 0, N: 0, P: 0 };
    const b = { K: 0, Q: 0, R: 0, N: 0, P: 0 };
    for (let sq = 0; sq < NUM_SQUARES; sq++) {
      const v = this.squares[sq];
      if (v === EMPTY) continue;
      if (v <= NUM_PIECE_TYPES) w[PIECE_CHARS_UPPER[v - 1]] += 1;
      else b[PIECE_CHARS_UPPER[v - 1 - NUM_PIECE_TYPES]] += 1;
    }
    return { white: w, black: b };
  }
}

function buildStateKey(squares, player) {
  let s = player === WHITE ? "w" : "b";
  for (let i = 0; i < NUM_SQUARES; i++) s += KEY_CHAR_BY_VAL[squares[i]];
  return s;
}

class BoardState {
  constructor(board, player) {
    this.board = board;
    this.player = player;
    this.stateHash = (board.zobrist ^ (player === BLACK ? BLACK_TO_MOVE_KEY : 0n)) & MASK64;
    this.hashHex = this.stateHash.toString(16).padStart(16, "0");
    this.key = buildStateKey(board.squares, player);
  }

  makeMove(fromSq, toSq) {
    return new BoardState(this.board.makeMove(fromSq, toSq), this.player ^ 1);
  }
}

function allLegalMoves(board, player) {
  const moves = [];
  const sqs = board.squares;
  const ownLo = player === WHITE ? 1 : 1 + NUM_PIECE_TYPES;
  const ownHi = ownLo + NUM_PIECE_TYPES;
  const oppLo = player === WHITE ? 1 + NUM_PIECE_TYPES : 1;
  const oppHi = oppLo + NUM_PIECE_TYPES;

  for (let sq = 0; sq < NUM_SQUARES; sq++) {
    const val = sqs[sq];
    if (val < ownLo || val >= ownHi) continue;
    const pt = val - ownLo;
    if (pt === PT_KING) {
      const targets = KING_TARGETS[sq];
      for (let i = 0; i < targets.length; i++) {
        const t = targets[i];
        const tv = sqs[t];
        if (tv === EMPTY || (tv >= oppLo && tv < oppHi)) moves.push({ fromSq: sq, toSq: t });
      }
    } else if (pt === PT_KNIGHT) {
      const targets = KNIGHT_TARGETS[sq];
      for (let i = 0; i < targets.length; i++) {
        const t = targets[i];
        const tv = sqs[t];
        if (tv === EMPTY || (tv >= oppLo && tv < oppHi)) moves.push({ fromSq: sq, toSq: t });
      }
    } else if (pt === PT_ROOK || pt === PT_QUEEN) {
      const rays = pt === PT_ROOK ? ROOK_RAYS[sq] : QUEEN_RAYS[sq];
      for (let r = 0; r < rays.length; r++) {
        const ray = rays[r];
        for (let i = 0; i < ray.length; i++) {
          const t = ray[i];
          const tv = sqs[t];
          if (tv === EMPTY) {
            moves.push({ fromSq: sq, toSq: t });
          } else if (tv >= oppLo && tv < oppHi) {
            moves.push({ fromSq: sq, toSq: t });
            break;
          } else {
            break;
          }
        }
      }
    } else {
      const pushSq = PAWN_PUSH[player][sq];
      if (pushSq >= 0 && sqs[pushSq] === EMPTY) moves.push({ fromSq: sq, toSq: pushSq });
      const caps = PAWN_CAPTURES[player][sq];
      for (let i = 0; i < caps.length; i++) {
        const t = caps[i];
        const tv = sqs[t];
        if (tv >= oppLo && tv < oppHi) moves.push({ fromSq: sq, toSq: t });
      }
    }
  }
  return moves;
}

function isSquareAttacked(board, targetSq, byPlayer) {
  const sqs = board.squares;
  const off = 1 + byPlayer * NUM_PIECE_TYPES;
  const atkK = off + PT_KING;
  const atkQ = off + PT_QUEEN;
  const atkR = off + PT_ROOK;
  const atkN = off + PT_KNIGHT;
  const atkP = off + PT_PAWN;

  const kt = KING_TARGETS[targetSq];
  for (let i = 0; i < kt.length; i++) if (sqs[kt[i]] === atkK) return true;
  const nt = KNIGHT_TARGETS[targetSq];
  for (let i = 0; i < nt.length; i++) if (sqs[nt[i]] === atkN) return true;
  const rr = ROOK_RAYS[targetSq];
  for (let r = 0; r < rr.length; r++) {
    const ray = rr[r];
    for (let i = 0; i < ray.length; i++) {
      const tv = sqs[ray[i]];
      if (tv === EMPTY) continue;
      if (tv === atkR || tv === atkQ) return true;
      break;
    }
  }
  const br = BISHOP_RAYS[targetSq];
  for (let r = 0; r < br.length; r++) {
    const ray = br[r];
    for (let i = 0; i < ray.length; i++) {
      const tv = sqs[ray[i]];
      if (tv === EMPTY) continue;
      if (tv === atkQ) return true;
      break;
    }
  }
  const pc = PAWN_CAPTURES[byPlayer ^ 1][targetSq];
  for (let i = 0; i < pc.length; i++) if (sqs[pc[i]] === atkP) return true;
  return false;
}

function isKingAttacked(board, player) {
  const ksq = board.kingSq(player);
  if (ksq === null) return false;
  return isSquareAttacked(board, ksq, player ^ 1);
}

function makeTermination(winner, drawReason = null) {
  let label = "Draw";
  if (winner !== null) label = `${winner === WHITE ? "White" : "Black"} wins (King captured)`;
  else if (drawReason === "king_vs_king") label = "Draw (King vs. King stalemate)";
  else if (drawReason === "repetition") label = "Draw (Repetition)";
  else if (drawReason === "move_limit") label = "Draw (Move limit reached)";
  else if (drawReason === "stalemate_flagged") label = "Draw (0 moves — flagged for manual review)";
  return {
    winner,
    drawReason,
    isDraw: winner === null,
    label,
    valueFor(player) {
      if (winner === null) return 0.0;
      return winner === player ? 1.0 : -1.0;
    },
    toDict() {
      return {
        winner: winner === null ? null : winner === WHITE ? "white" : "black",
        draw_reason: drawReason,
        label,
      };
    },
  };
}

function evaluateTermination(state, visitedKeys, legalMoves = null) {
  const ownK = state.board.kingSq(state.player);
  if (ownK === null) return makeTermination(state.player ^ 1, null);
  if (visitedKeys.size >= MAX_DEPTH) return makeTermination(null, "move_limit");
  if (visitedKeys.has(state.key)) return makeTermination(null, "repetition");
  const oppK = state.board.kingSq(state.player ^ 1);
  if (state.board.pieceCount === 2 && oppK !== null && !KING_TARGET_SETS[ownK].has(oppK)) {
    return makeTermination(null, "king_vs_king");
  }
  const moves = legalMoves !== null ? legalMoves : allLegalMoves(state.board, state.player);
  if (moves.length === 0) return makeTermination(null, "stalemate_flagged");
  return null;
}

function formatMoveNotation(board, fromSq, toSq) {
  const moving = board.squares[fromSq];
  const captured = board.squares[toSq];
  const pt = moving <= NUM_PIECE_TYPES ? moving - 1 : moving - 1 - NUM_PIECE_TYPES;
  const toAlg = sqToAlg(toSq);
  const isCap = captured !== EMPTY;
  const toY = (toSq / WIDTH) | 0;
  const isPromo = pt === PT_PAWN && (toY === 0 || toY === HEIGHT - 1);
  const capSym = isCap ? "x" : "";
  const promoSym = isPromo ? "=Q" : "";
  if (pt === PT_PAWN) {
    const fromFile = FILES[fromSq % WIDTH];
    return isCap ? `${fromFile}x${toAlg}${promoSym}` : `${toAlg}${promoSym}`;
  }
  return `${PIECE_CHARS_UPPER[pt]}${capSym}${toAlg}`;
}

function encodeStateInto(board, player, out, offset) {
  const flip = player === BLACK;
  const sqs = board.squares;
  out.fill(0, offset, offset + 360);
  for (let sq = 0; sq < NUM_SQUARES; sq++) {
    const val = sqs[sq];
    if (val === EMPTY) continue;
    let y = (sq / WIDTH) | 0;
    const x = sq % WIDTH;
    if (flip) y = HEIGHT - 1 - y;
    let plane;
    if (val <= NUM_PIECE_TYPES) {
      const pt = val - 1;
      plane = flip ? pt + NUM_PIECE_TYPES : pt;
    } else {
      const pt = val - 1 - NUM_PIECE_TYPES;
      plane = flip ? pt : pt + NUM_PIECE_TYPES;
    }
    const sqIdx = y * WIDTH + x;
    out[offset + sqIdx * 10 + plane] = 1.0;
  }
}

// ============================================================
// 3. LAZ1 fp16 Model Loader + WASM SIMD Transformer Runtime
// ============================================================

const FP16_LUT = new Float32Array(65536);
(function buildFp16Lut() {
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) << 16;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x03ff;
    let bits;
    if (e === 0) {
      if (m === 0) {
        bits = s;
      } else {
        let exp = -14;
        let mant = m;
        while ((mant & 0x0400) === 0) {
          mant <<= 1;
          exp -= 1;
        }
        mant &= 0x03ff;
        bits = s | ((exp + 127) << 23) | (mant << 13);
      }
    } else if (e === 0x1f) {
      bits = s | 0x7f800000 | (m << 13);
    } else {
      bits = s | ((e + 112) << 23) | (m << 13);
    }
    u32[0] = bits;
    FP16_LUT[h] = f32[0];
  }
})();

const COORD_GRID = new Float32Array(NUM_SQUARES * 2);
for (let sq = 0; sq < NUM_SQUARES; sq++) {
  COORD_GRID[sq * 2] = ((sq % WIDTH) - 2.5) / 2.5;
  COORD_GRID[sq * 2 + 1] = (((sq / WIDTH) | 0) - 2.5) / 2.5;
}

class EvalCache {
  constructor(maxSize = 25000) {
    this.maxSize = maxSize;
    this.store = new Map();
    this.hits = 0;
    this.misses = 0;
  }

  get(key) {
    const v = this.store.get(key);
    if (v !== undefined) {
      this.store.delete(key);
      this.store.set(key, v);
      this.hits += 1;
      return v;
    }
    this.misses += 1;
    return null;
  }

  put(key, logits, value) {
    if (this.maxSize <= 0) return;
    if (this.store.has(key)) this.store.delete(key);
    this.store.set(key, { logits, value });
    if (this.store.size > this.maxSize) {
      const oldest = this.store.keys().next().value;
      this.store.delete(oldest);
    }
  }

  clear() {
    this.store.clear();
    this.hits = 0;
    this.misses = 0;
  }
}

function sgemmFallback(f32, M, N, K, aByteOff, bTByteOff, cByteOff) {
  const a0 = aByteOff >>> 2;
  const b0 = bTByteOff >>> 2;
  const c0 = cByteOff >>> 2;
  for (let m = 0; m < M; m++) {
    const am = a0 + m * K;
    const cm = c0 + m * N;
    for (let n = 0; n < N; n++) {
      const bn = b0 + n * K;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let k = 0;
      for (; k + 3 < K; k += 4) {
        s0 += f32[am + k] * f32[bn + k];
        s1 += f32[am + k + 1] * f32[bn + k + 1];
        s2 += f32[am + k + 2] * f32[bn + k + 2];
        s3 += f32[am + k + 3] * f32[bn + k + 3];
      }
      let s = s0 + s1 + s2 + s3;
      for (; k < K; k++) s += f32[am + k] * f32[bn + k];
      f32[cm + n] = s;
    }
  }
}

class TransformerRuntime {
  constructor(arrayBuffer) {
    const bytes = new Uint8Array(arrayBuffer);
    if (
      bytes.length < 8 ||
      bytes[0] !== 0x4c || // L
      bytes[1] !== 0x41 || // A
      bytes[2] !== 0x5a || // Z
      bytes[3] !== 0x31 // 1
    ) {
      throw new Error("Invalid LAZ1 model binary header");
    }
    const dv = new DataView(arrayBuffer);
    const headerLen = dv.getUint32(4, true);
    const headerStart = 8;
    const dataStart = headerStart + headerLen;
    const headerJson = new TextDecoder().decode(bytes.subarray(headerStart, dataStart));
    const header = JSON.parse(headerJson);

    this.header = header;
    this.cfg = header.model_config;
    this.iteration = header.iteration;
    this.numLayers = this.cfg.num_layers;
    this.dModel = this.cfg.d_model;
    this.numHeads = this.cfg.num_heads;
    this.headDim = (this.dModel / this.numHeads) | 0;
    this.ffnDim = this.cfg.ffn_dim;
    this.policyDim = this.cfg.policy_dim;
    this.valueChannels = this.cfg.value_channels || 32;
    this.valueHidden = this.cfg.value_hidden || 128;
    this.stemHidden = this.cfg.stem_hidden || 64;
    this.inChannels = this.cfg.in_channels || 10;
    this.drawInput = Boolean(this.cfg.draw_input);
    this.attnScale = 1.0 / Math.sqrt(this.headDim);
    this.policyScale = 1.0 / Math.sqrt(this.policyDim);

    // Initialize WASM SIMD kernel (40 MiB linear memory), or fall back to pure JS
    this.simdEnabled = false;
    this.wasmMemory = null;
    this.sgemmFn = null;
    try {
      const wasmBytes = decodeBase64(SGEMM_WASM_B64);
      const mod = new WebAssembly.Module(wasmBytes);
      const inst = new WebAssembly.Instance(mod);
      this.wasmMemory = inst.exports.mem;
      this.f32 = new Float32Array(this.wasmMemory.buffer);
      this.sgemmFn = inst.exports.sgemm4x4;
      this.simdEnabled = true;
    } catch (_err) {
      this.f32 = new Float32Array(10 * 1024 * 1024); // 40 MiB fallback buffer
      this.sgemmFn = (M, N, K, aB, bB, cB) => sgemmFallback(this.f32, M, N, K, aB, bB, cB);
    }

    // Unpack all fp16 tensors into contiguous 16-byte-aligned float32 regions at start of memory
    const f16Data = new Uint16Array(arrayBuffer, dataStart);
    this.weights = {};
    let cursorFloats = 0;
    for (const meta of header.tensors) {
      cursorFloats = (cursorFloats + 3) & ~3;
      const srcOff = meta.byte_offset >>> 1;
      const dstOff = cursorFloats;
      const n = meta.numel;
      const f32 = this.f32;
      for (let i = 0; i < n; i++) f32[dstOff + i] = FP16_LUT[f16Data[srcOff + i]];
      this.weights[meta.name] = {
        floatOff: dstOff,
        byteOff: dstOff * 4,
        shape: meta.shape,
        numel: n,
      };
      cursorFloats += n;
    }

    // Reserve scratch buffers after weights (supports batches up to MAX_BATCH = 16)
    const scratchStart = Math.max(cursorFloats + 64, 6 * 1024 * 1024);
    this.maxBatch = 16;
    const Mmax = this.maxBatch * NUM_SQUARES;
    let sc = (scratchStart + 3) & ~3;
    const alloc = (len) => {
      const fOff = sc;
      sc = (sc + len + 3) & ~3;
      return { floatOff: fOff, byteOff: fOff * 4, len };
    };
    this.bufH = alloc(Mmax * this.dModel);
    this.bufNorm = alloc(Mmax * this.dModel);
    this.bufQ = alloc(Mmax * this.dModel);
    this.bufK = alloc(Mmax * this.dModel);
    this.bufV = alloc(Mmax * this.dModel);
    this.bufCtx = alloc(Mmax * this.dModel);
    this.bufOut = alloc(Mmax * this.dModel);
    this.bufFFN = alloc(Mmax * this.ffnDim);
    this.bufStem = alloc(Mmax * this.stemHidden);
    this.bufPFrom = alloc(Mmax * this.policyDim);
    this.bufPTo = alloc(Mmax * this.policyDim);
    this.bufVSq = alloc(Mmax * this.valueChannels);

    this.stemInBuf = new Float32Array(Mmax * 15);
    this.tokensBuf = new Float32Array(Mmax * 10);
    this.attnScores = new Float32Array(NUM_SQUARES * NUM_SQUARES);
    this.valueHiddenBuf = new Float32Array(this.valueHidden);
    this.drawFromBuf = new Uint8Array(NUM_SQUARES);
    this.drawToBuf = new Uint8Array(NUM_SQUARES);

    // Pre-cache block tensor handles
    this.blocks = [];
    for (let i = 0; i < this.numLayers; i++) {
      const p = `blocks.${i}.`;
      this.blocks.push({
        norm1: this.weights[p + "norm1.weight"].floatOff,
        posBias: this.weights[p + "attn.pos_bias"].floatOff,
        qW: this.weights[p + "attn.q_proj.weight"].byteOff,
        kW: this.weights[p + "attn.k_proj.weight"].byteOff,
        vW: this.weights[p + "attn.v_proj.weight"].byteOff,
        oW: this.weights[p + "attn.o_proj.weight"].byteOff,
        qNorm: this.weights[p + "attn.q_norm.weight"].floatOff,
        kNorm: this.weights[p + "attn.k_norm.weight"].floatOff,
        postAttnNorm: this.weights[p + "post_attn_norm.weight"].floatOff,
        norm2: this.weights[p + "norm2.weight"].floatOff,
        upW: this.weights[p + "ffn.up_proj.weight"].byteOff,
        downW: this.weights[p + "ffn.down_proj.weight"].byteOff,
        postFfnNorm: this.weights[p + "post_ffn_norm.weight"].floatOff,
      });
    }
  }

  _rmsNorm(srcOff, dstOff, wOff, rows, dim) {
    const f = this.f32;
    const eps = 1e-5;
    for (let r = 0; r < rows; r++) {
      const sBase = srcOff + r * dim;
      const dBase = dstOff + r * dim;
      let sumSq = 0.0;
      for (let c = 0; c < dim; c++) {
        const v = f[sBase + c];
        sumSq += v * v;
      }
      const inv = 1.0 / Math.sqrt(sumSq / dim + eps);
      for (let c = 0; c < dim; c++) {
        f[dBase + c] = f[sBase + c] * inv * f[wOff + c];
      }
    }
  }

  _rmsNormHeadInPlace(bufOff, wOff, totalTokens, numHeads, headDim) {
    const f = this.f32;
    const eps = 1e-5;
    const rowStride = numHeads * headDim;
    for (let t = 0; t < totalTokens; t++) {
      const tBase = bufOff + t * rowStride;
      for (let h = 0; h < numHeads; h++) {
        const base = tBase + h * headDim;
        let sumSq = 0.0;
        for (let c = 0; c < headDim; c++) {
          const v = f[base + c];
          sumSq += v * v;
        }
        const inv = 1.0 / Math.sqrt(sumSq / headDim + eps);
        for (let c = 0; c < headDim; c++) {
          f[base + c] = f[base + c] * inv * f[wOff + c];
        }
      }
    }
  }

  _addBias(bufOff, biasOff, rows, cols) {
    const f = this.f32;
    for (let r = 0; r < rows; r++) {
      const base = bufOff + r * cols;
      for (let c = 0; c < cols; c++) f[base + c] += f[biasOff + c];
    }
  }

  forwardChunk(requests) {
    const B = requests.length;
    const M = B * NUM_SQUARES;
    const d = this.dModel;
    const H = this.numHeads;
    const hd = this.headDim;
    const f = this.f32;
    const sgemm = this.sgemmFn;

    // 1. Canonicalize boards & build [B, 36, 15] coord_mlp+draw2 stem input
    const tokBuf = this.tokensBuf;
    const stemIn = this.stemInBuf;
    const df = this.drawFromBuf;
    const dt = this.drawToBuf;

    for (let b = 0; b < B; b++) {
      const req = requests[b];
      encodeStateInto(req.board, req.player, tokBuf, b * 360);
      df.fill(0);
      dt.fill(0);
      if (this.drawInput && req.drawActions && req.drawActions.length) {
        for (let i = 0; i < req.drawActions.length; i++) {
          const a = req.drawActions[i];
          df[ACTION_FROM_SQ[a]] = 1;
          dt[ACTION_TO_SQ[a]] = 1;
        }
      }
      for (let sq = 0; sq < NUM_SQUARES; sq++) {
        const tOff = (b * NUM_SQUARES + sq) * 10;
        const sOff = (b * NUM_SQUARES + sq) * 15;
        let sum = 0.0;
        for (let c = 0; c < 10; c++) {
          const val = tokBuf[tOff + c];
          stemIn[sOff + 1 + c] = val;
          sum += val;
        }
        stemIn[sOff] = 1.0 - sum;
        stemIn[sOff + 11] = COORD_GRID[sq * 2];
        stemIn[sOff + 12] = COORD_GRID[sq * 2 + 1];
        stemIn[sOff + 13] = df[sq];
        stemIn[sOff + 14] = dt[sq];
      }
    }

    // 2. stem_fc1 (15 -> 64) + SiLU + stem_fc2 (64 -> 256)
    const wStem1 = this.weights["stem_fc1.weight"].floatOff;
    const bStem1 = this.weights["stem_fc1.bias"].floatOff;
    const stemOutOff = this.bufStem.floatOff;
    const sh = this.stemHidden;
    for (let m = 0; m < M; m++) {
      const sOff = m * 15;
      const dOff = stemOutOff + m * sh;
      for (let n = 0; n < sh; n++) {
        const wn = wStem1 + n * 15;
        let acc = f[bStem1 + n];
        for (let k = 0; k < 15; k++) acc += stemIn[sOff + k] * f[wn + k];
        f[dOff + n] = acc / (1.0 + Math.exp(-acc));
      }
    }
    sgemm(M, d, sh, this.bufStem.byteOff, this.weights["stem_fc2.weight"].byteOff, this.bufH.byteOff);
    this._addBias(this.bufH.floatOff, this.weights["stem_fc2.bias"].floatOff, M, d);

    // 3. 8 Sandwich-Norm Bidirectional Self-Attention Blocks
    const scores = this.attnScores;
    const attnScale = this.attnScale;
    const hOff = this.bufH.floatOff;
    const nOff = this.bufNorm.floatOff;
    const qOff = this.bufQ.floatOff;
    const kOff = this.bufK.floatOff;
    const vOff = this.bufV.floatOff;
    const cOff = this.bufCtx.floatOff;
    const oOff = this.bufOut.floatOff;
    const fOff = this.bufFFN.floatOff;
    const ffnLen = M * this.ffnDim;
    const hLen = M * d;

    for (let li = 0; li < this.numLayers; li++) {
      const blk = this.blocks[li];
      this._rmsNorm(hOff, nOff, blk.norm1, M, d);
      sgemm(M, d, d, this.bufNorm.byteOff, blk.qW, this.bufQ.byteOff);
      sgemm(M, d, d, this.bufNorm.byteOff, blk.kW, this.bufK.byteOff);
      sgemm(M, d, d, this.bufNorm.byteOff, blk.vW, this.bufV.byteOff);

      this._rmsNormHeadInPlace(qOff, blk.qNorm, M, H, hd);
      this._rmsNormHeadInPlace(kOff, blk.kNorm, M, H, hd);

      for (let b = 0; b < B; b++) {
        const bTokOff = b * NUM_SQUARES * d;
        for (let h = 0; h < H; h++) {
          const hdOff = h * hd;
          const biasBase = blk.posBias + h * NUM_SQUARES * NUM_SQUARES;

          // Compute scaled QK^T + pos_bias & row-wise softmax
          for (let i = 0; i < NUM_SQUARES; i++) {
            const qi = qOff + bTokOff + i * d + hdOff;
            const sRow = i * NUM_SQUARES;
            const bRow = biasBase + sRow;
            let rowMax = -Infinity;
            for (let j = 0; j < NUM_SQUARES; j++) {
              const kj = kOff + bTokOff + j * d + hdOff;
              let dot = 0.0;
              for (let c = 0; c < hd; c++) dot += f[qi + c] * f[kj + c];
              const sc = dot * attnScale + f[bRow + j];
              scores[sRow + j] = sc;
              if (sc > rowMax) rowMax = sc;
            }
            let sumExp = 0.0;
            for (let j = 0; j < NUM_SQUARES; j++) {
              const e = Math.exp(scores[sRow + j] - rowMax);
              scores[sRow + j] = e;
              sumExp += e;
            }
            const invSum = 1.0 / sumExp;
            for (let j = 0; j < NUM_SQUARES; j++) scores[sRow + j] *= invSum;

            // Weighted sum over V
            const oi = cOff + bTokOff + i * d + hdOff;
            for (let c = 0; c < hd; c++) f[oi + c] = 0.0;
            for (let j = 0; j < NUM_SQUARES; j++) {
              const a = scores[sRow + j];
              const vj = vOff + bTokOff + j * d + hdOff;
              for (let c = 0; c < hd; c++) f[oi + c] += a * f[vj + c];
            }
          }
        }
      }

      sgemm(M, d, d, this.bufCtx.byteOff, blk.oW, this.bufOut.byteOff);
      this._rmsNorm(oOff, oOff, blk.postAttnNorm, M, d);
      for (let i = 0; i < hLen; i++) f[hOff + i] += f[oOff + i];

      this._rmsNorm(hOff, nOff, blk.norm2, M, d);
      sgemm(M, this.ffnDim, d, this.bufNorm.byteOff, blk.upW, this.bufFFN.byteOff);
      for (let i = 0; i < ffnLen; i++) {
        const u = f[fOff + i];
        f[fOff + i] = u / (1.0 + Math.exp(-u));
      }
      sgemm(M, d, this.ffnDim, this.bufFFN.byteOff, blk.downW, this.bufOut.byteOff);
      this._rmsNorm(oOff, oOff, blk.postFfnNorm, M, d);
      for (let i = 0; i < hLen; i++) f[hOff + i] += f[oOff + i];
    }

    // 4. Final RMSNorm
    this._rmsNorm(hOff, hOff, this.weights["final_norm.weight"].floatOff, M, d);

    // 5. Bilinear Policy Head
    const pd = this.policyDim;
    sgemm(M, pd, d, this.bufH.byteOff, this.weights["policy_from.weight"].byteOff, this.bufPFrom.byteOff);
    this._addBias(this.bufPFrom.floatOff, this.weights["policy_from.bias"].floatOff, M, pd);
    sgemm(M, pd, d, this.bufH.byteOff, this.weights["policy_to.weight"].byteOff, this.bufPTo.byteOff);
    this._addBias(this.bufPTo.floatOff, this.weights["policy_to.bias"].floatOff, M, pd);

    // 6. Spatial Tanh Value Head
    const vc = this.valueChannels;
    sgemm(M, vc, d, this.bufH.byteOff, this.weights["value_sq_proj.weight"].byteOff, this.bufVSq.byteOff);
    const vSqOff = this.bufVSq.floatOff;
    const vSqBias = this.weights["value_sq_proj.bias"].floatOff;
    for (let m = 0; m < M; m++) {
      const base = vSqOff + m * vc;
      for (let c = 0; c < vc; c++) {
        const u = f[base + c] + f[vSqBias + c];
        f[base + c] = u / (1.0 + Math.exp(-u));
      }
    }

    const pFromOff = this.bufPFrom.floatOff;
    const pToOff = this.bufPTo.floatOff;
    const actionBiasOff = this.weights["action_bias"].floatOff;
    const vFc1W = this.weights["value_fc1.weight"].floatOff;
    const vFc1B = this.weights["value_fc1.bias"].floatOff;
    const vFc2W = this.weights["value_fc2.weight"].floatOff;
    const vFc2B = this.weights["value_fc2.bias"].floatOff;
    const vDim = NUM_SQUARES * vc; // 1152
    const vh = this.valueHidden;
    const vhBuf = this.valueHiddenBuf;
    const pScale = this.policyScale;

    const outputs = new Array(B);
    for (let b = 0; b < B; b++) {
      const logits = new Float32Array(NUM_ACTIONS);
      const pfB = pFromOff + b * NUM_SQUARES * pd;
      const ptB = pToOff + b * NUM_SQUARES * pd;
      for (let a = 0; a < NUM_ACTIONS; a++) {
        const qBase = pfB + ACTION_FROM_SQ[a] * pd;
        const kBase = ptB + ACTION_TO_SQ[a] * pd;
        let dot = 0.0;
        for (let c = 0; c < pd; c++) dot += f[qBase + c] * f[kBase + c];
        logits[a] = dot * pScale + f[actionBiasOff + a];
      }

      const vFlatOff = vSqOff + b * vDim;
      for (let n = 0; n < vh; n++) {
        const wn = vFc1W + n * vDim;
        let acc = f[vFc1B + n];
        for (let k = 0; k < vDim; k++) acc += f[vFlatOff + k] * f[wn + k];
        vhBuf[n] = acc / (1.0 + Math.exp(-acc));
      }
      let vLogit = f[vFc2B];
      for (let n = 0; n < vh; n++) vLogit += vhBuf[n] * f[vFc2W + n];
      const value = Math.tanh(vLogit);
      outputs[b] = { logits, value };
    }
    return outputs;
  }

  forwardBatch(requests) {
    if (requests.length <= this.maxBatch) return this.forwardChunk(requests);
    const out = [];
    for (let i = 0; i < requests.length; i += this.maxBatch) {
      const chunk = requests.slice(i, i + this.maxBatch);
      const res = this.forwardChunk(chunk);
      for (let j = 0; j < res.length; j++) out.push(res[j]);
    }
    return out;
  }
}

class NeuralEvaluator {
  constructor(runtime, modelId, maxCache = 25000) {
    this.runtime = runtime;
    this.modelId = modelId;
    this.cache = new EvalCache(maxCache);
    this.isNeural = true;
  }

  clearCache() {
    this.cache.clear();
  }

  evaluateBatch(requests) {
    const n = requests.length;
    if (n === 0) return [];
    const results = new Array(n);
    const missIdx = [];
    const missKeys = [];
    const missReqs = [];

    for (let i = 0; i < n; i++) {
      const req = requests[i];
      const dKey = req.drawActions && req.drawActions.length ? req.drawActions.join(",") : "";
      const key = `${req.board.zobrist.toString(16)}_${req.player}_${dKey}`;
      const cached = this.cache.get(key);
      if (cached !== null) {
        results[i] = cached;
      } else {
        missIdx.push(i);
        missKeys.push(key);
        missReqs.push(req);
      }
    }

    if (missReqs.length) {
      const outs = this.runtime.forwardBatch(missReqs);
      for (let j = 0; j < outs.length; j++) {
        this.cache.put(missKeys[j], outs[j].logits, outs[j].value);
        results[missIdx[j]] = outs[j];
      }
    }
    return results;
  }
}

function materialHeuristic(board, player) {
  let diff = 0.0;
  const sqs = board.squares;
  for (let i = 0; i < NUM_SQUARES; i++) {
    const v = sqs[i];
    if (v === EMPTY) continue;
    if (v <= NUM_PIECE_TYPES) diff += MATERIAL_WEIGHTS[v - 1];
    else diff -= MATERIAL_WEIGHTS[v - 1 - NUM_PIECE_TYPES];
  }
  if (player === BLACK) diff = -diff;
  return Math.tanh(diff / 10.0);
}

class UniformEvaluator {
  constructor() {
    this.zeroLogits = new Float32Array(NUM_ACTIONS);
    this.cache = new EvalCache(0);
    this.isNeural = false;
  }

  clearCache() {}

  evaluateBatch(requests) {
    return requests.map((req) => ({
      logits: this.zeroLogits,
      value: materialHeuristic(req.board, req.player),
    }));
  }
}

// ============================================================
// 4. BranchingMCTS (matches los_alamos/alphazero/mcts.py)
// ============================================================

function maskedSoftmaxPriors(logits, legalMoves, player) {
  const priors = new Map();
  if (!legalMoves.length) return priors;
  const raw = new Float64Array(legalMoves.length);
  let maxV = -Infinity;
  for (let i = 0; i < legalMoves.length; i++) {
    const m = legalMoves[i];
    const idx = moveToCanonicalAction(m.fromSq, m.toSq, player);
    let v = Number(logits[idx]);
    if (!Number.isFinite(v)) v = 0.0;
    raw[i] = v;
    if (v > maxV) maxV = v;
  }
  let total = 0.0;
  for (let i = 0; i < legalMoves.length; i++) {
    const e = Math.exp(raw[i] - maxV);
    raw[i] = e;
    total += e;
  }
  if (total <= 0 || !Number.isFinite(total)) {
    const u = 1.0 / legalMoves.length;
    for (let i = 0; i < legalMoves.length; i++) priors.set(moveKey(legalMoves[i].fromSq, legalMoves[i].toSq), u);
    return priors;
  }
  for (let i = 0; i < legalMoves.length; i++) {
    priors.set(moveKey(legalMoves[i].fromSq, legalMoves[i].toSq), raw[i] / total);
  }
  return priors;
}

function scanImmediateMoveOutcomes(state, legalMoves, visitedKeys) {
  const board = state.board;
  const player = state.player;
  const sqs = board.squares;
  const oppK = board.kingSq(player ^ 1);
  const ownK = board.kingSq(player);
  const hitLimit = visitedKeys.size + 1 >= MAX_DEPTH;

  const drawSet = new Set();
  const immediate = new Map(); // moveKey -> { termVal, term }

  for (let i = 0; i < legalMoves.length; i++) {
    const m = legalMoves[i];
    const mk = moveKey(m.fromSq, m.toSq);
    if (oppK !== null && m.toSq === oppK) {
      immediate.set(mk, { termVal: -1.0, term: makeTermination(player, null) });
    } else if (hitLimit) {
      immediate.set(mk, { termVal: 0.0, term: makeTermination(null, "move_limit") });
      drawSet.add(moveToCanonicalAction(m.fromSq, m.toSq, player));
    } else if (sqs[m.toSq] === EMPTY) {
      const mv = sqs[m.fromSq];
      const pt = mv <= NUM_PIECE_TYPES ? mv - 1 : mv - 1 - NUM_PIECE_TYPES;
      if (pt !== PT_PAWN && visitedKeys.size > 0) {
        const cState = state.makeMove(m.fromSq, m.toSq);
        if (visitedKeys.has(cState.key)) {
          immediate.set(mk, { termVal: 0.0, term: makeTermination(null, "repetition") });
          drawSet.add(moveToCanonicalAction(m.fromSq, m.toSq, player));
        }
      }
    } else if (board.pieceCount === 3 && ownK !== null && oppK !== null) {
      const ownKAfter = m.fromSq === ownK ? m.toSq : ownK;
      if (!KING_TARGET_SETS[ownKAfter].has(oppK)) {
        immediate.set(mk, { termVal: 0.0, term: makeTermination(null, "king_vs_king") });
        drawSet.add(moveToCanonicalAction(m.fromSq, m.toSq, player));
      }
    }
  }

  const drawActions = Array.from(drawSet).sort((a, b) => a - b);
  return { drawActions, immediate };
}

function winningImmediateMoves(immediate) {
  const wins = [];
  for (const [mk, info] of immediate.entries()) {
    if (info.termVal === -1.0) wins.push(mk);
  }
  return wins;
}

class MCTSNode {
  constructor(state, ply) {
    this.state = state;
    this.ply = ply;
    this.visitCount = 0;
    this.valueSum = 0.0;
    this.virtualLoss = 0;
    this.isExpanded = false;
    this.hasNnPriors = true;
    this.isTerminal = false;
    this.isNoisyRoot = false;
    this.terminalValue = 0.0;
    this.termination = null;
    this.priors = new Map();
    this.rawPriors = new Map();
    this.legalByKey = new Map();
    this.children = new Map();
  }

  meanValue() {
    if (this.isTerminal) return this.terminalValue;
    if (this.visitCount === 0) return 0.0;
    return this.valueSum / this.visitCount;
  }

  childMeanValueFromParent(gamma = 0.99) {
    if (this.isTerminal) return -this.terminalValue;
    if (this.visitCount === 0) return 0.0;
    return -gamma * (this.valueSum / this.visitCount);
  }
}

function attachImmediateTerminals(node, immediate) {
  for (const [mk, info] of immediate.entries()) {
    let child = node.children.get(mk);
    if (child !== undefined) {
      child.isTerminal = true;
      child.terminalValue = info.termVal;
      child.termination = info.term;
    } else {
      const fromSq = (mk / 36) | 0;
      const toSq = mk % 36;
      child = new MCTSNode(node.state.makeMove(fromSq, toSq), node.ply + 1);
      child.isTerminal = true;
      child.terminalValue = info.termVal;
      child.termination = info.term;
      node.children.set(mk, child);
    }
  }
}

function expandWinInOneLeaf(node, legalMoves, immediate, winMoves) {
  const winSet = new Set(winMoves);
  const wProb = 1.0 / winMoves.length;
  const priors = new Map();
  node.legalByKey.clear();
  for (let i = 0; i < legalMoves.length; i++) {
    const m = legalMoves[i];
    const mk = moveKey(m.fromSq, m.toSq);
    node.legalByKey.set(mk, m);
    priors.set(mk, winSet.has(mk) ? wProb : 0.0);
  }
  node.rawPriors = new Map(priors);
  node.priors = new Map(priors);
  node.isExpanded = true;
  node.hasNnPriors = false;
  attachImmediateTerminals(node, immediate);
}

function pieceScaledFpuReduction(pieceCount, cOpen = 0.20, cEnd = 0.50, maxPcs = 24, minPcs = 2) {
  const clamped = Math.min(maxPcs, Math.max(minPcs, pieceCount));
  const frac = (maxPcs - clamped) / (maxPcs - minPcs);
  return cOpen + frac * (cEnd - cOpen);
}

class BranchingMCTS {
  constructor(evaluator, opts = {}) {
    this.evaluator = evaluator;
    this.cPuct = opts.cPuct !== undefined ? opts.cPuct : 1.5;
    this.batchSize = Math.max(1, opts.batchSize || 8);
    this.gamma = opts.gamma !== undefined ? opts.gamma : 0.99;
    this.fpuOpen = opts.fpuOpen !== undefined ? opts.fpuOpen : 0.20;
    this.fpuEnd = opts.fpuEnd !== undefined ? opts.fpuEnd : 0.50;
    this.rootFpuOpen = opts.rootFpuOpen !== undefined ? opts.rootFpuOpen : 0.0;
    this.rootFpuEnd = opts.rootFpuEnd !== undefined ? opts.rootFpuEnd : 0.0;
  }

  fpuReductionFor(node, isCurrentBoard = false) {
    const np = node.state.board.pieceCount;
    if (isCurrentBoard || node.isNoisyRoot) return pieceScaledFpuReduction(np, this.rootFpuOpen, this.rootFpuEnd);
    return pieceScaledFpuReduction(np, this.fpuOpen, this.fpuEnd);
  }

  makeRoot(state, ply = 0) {
    return new MCTSNode(state, ply);
  }

  _selectChildMove(parent, isCurrentBoard = false) {
    const effParentN = Math.max(1, parent.visitCount + parent.virtualLoss);
    const sqrtParent = Math.sqrt(effParentN);
    const cPuct = this.cPuct;
    const gamma = this.gamma;
    const parentV = parent.visitCount > 0 ? parent.valueSum / parent.visitCount : 0.0;
    const rawBase = parent.rawPriors.size > 0 ? parent.rawPriors : parent.priors;
    let visitedPriorSum = 0.0;
    for (const [mk, ch] of parent.children.entries()) {
      if (ch.visitCount > 0) visitedPriorSum += rawBase.get(mk) || 0.0;
    }
    const cFpu = this.fpuReductionFor(parent, isCurrentBoard);
    const qFpu = Math.max(-1.0, parentV - cFpu * Math.sqrt(Math.min(1.0, Math.max(0.0, visitedPriorSum))));

    let bestMk = -1;
    let bestScore = -Infinity;
    for (const [mk, prior] of parent.priors.entries()) {
      const child = parent.children.get(mk);
      let effN = 0;
      let qFromParent = qFpu;
      if (child !== undefined) {
        effN = child.visitCount + child.virtualLoss;
        if (child.isTerminal) {
          qFromParent = -child.terminalValue;
        } else if (effN > 0) {
          qFromParent = (-gamma * child.valueSum - child.virtualLoss) / effN;
        }
      }
      const score = qFromParent + cPuct * prior * sqrtParent / (1.0 + effN * effN);
      if (score > bestScore) {
        bestScore = score;
        bestMk = mk;
      }
    }
    return bestMk;
  }

  _expandRootIfNeeded(root, gameVisitedKeys) {
    if (root.isTerminal || (root.isExpanded && root.hasNnPriors)) return 0;

    if (root.isExpanded && !root.hasNnPriors) {
      const legal = allLegalMoves(root.state.board, root.state.player);
      const { drawActions, immediate } = scanImmediateMoveOutcomes(root.state, legal, gameVisitedKeys);
      const out = this.evaluator.evaluateBatch([{ board: root.state.board, player: root.state.player, drawActions }])[0];
      const priors = maskedSoftmaxPriors(out.logits, legal, root.state.player);
      root.legalByKey.clear();
      for (const m of legal) root.legalByKey.set(moveKey(m.fromSq, m.toSq), m);
      root.rawPriors = new Map(priors);
      root.priors = new Map(priors);
      root.hasNnPriors = true;
      attachImmediateTerminals(root, immediate);
      return 1;
    }

    const legal = allLegalMoves(root.state.board, root.state.player);
    const term = evaluateTermination(root.state, gameVisitedKeys, legal);
    if (term !== null) {
      root.isTerminal = true;
      root.terminalValue = term.valueFor(root.state.player);
      root.termination = term;
      root.visitCount += 1;
      root.valueSum += root.terminalValue;
      return 0;
    }

    const { drawActions, immediate } = scanImmediateMoveOutcomes(root.state, legal, gameVisitedKeys);
    const out = this.evaluator.evaluateBatch([{ board: root.state.board, player: root.state.player, drawActions }])[0];
    const priors = maskedSoftmaxPriors(out.logits, legal, root.state.player);
    const initVal = winningImmediateMoves(immediate).length > 0 ? this.gamma : out.value;
    root.legalByKey.clear();
    for (const m of legal) root.legalByKey.set(moveKey(m.fromSq, m.toSq), m);
    root.rawPriors = new Map(priors);
    root.priors = new Map(priors);
    root.isExpanded = true;
    root.hasNnPriors = true;
    root.visitCount += 1;
    root.valueSum += initVal;
    attachImmediateTerminals(root, immediate);
    return 1;
  }

  _backupPath(path, leafValue) {
    let v = leafValue;
    const g = this.gamma;
    for (let i = path.length - 1; i >= 0; i--) {
      const node = path[i];
      node.visitCount += 1;
      node.valueSum += v;
      v = -g * v;
    }
  }

  _releaseVirtualLoss(path) {
    for (let i = 0; i < path.length; i++) {
      if (path[i].virtualLoss > 0) path[i].virtualLoss -= 1;
    }
  }

  search(root, gameVisitedKeys, numSimulations) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const hitsBefore = this.evaluator.cache.hits;
    const missesBefore = this.evaluator.cache.misses;

    let nnLeafEvals = this._expandRootIfNeeded(root, gameVisitedKeys);
    let terminalLeafHits = 0;
    let depthSum = 0;
    let maxDepth = 0;

    if (root.isTerminal || numSimulations <= 0) {
      const elapsed = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
      return {
        simulations: 0,
        totalRootVisits: root.visitCount,
        elapsedMs: elapsed,
        simsPerSec: 0,
        rootValue: root.meanValue(),
        cacheHits: this.evaluator.cache.hits - hitsBefore,
        cacheMisses: this.evaluator.cache.misses - missesBefore,
        nnLeafEvals,
        terminalLeafHits: root.isTerminal ? 1 : 0,
        depthSum: 0,
        maxDepth: 0,
      };
    }

    let remaining = numSimulations;
    let done = 0;

    while (remaining > 0) {
      const curBatch = Math.min(this.batchSize, remaining);
      const pendingPaths = [];
      const pendingReqs = [];
      const pendingLegal = [];
      const pendingImm = [];
      const inFlightPaths = [];
      const pendingLeafSet = new Set();

      for (let s = 0; s < curBatch; s++) {
        let node = root;
        const path = [root];
        const pathVisited = new Set();
        node.virtualLoss += 1;
        inFlightPaths.push(path);

        while (node.isExpanded && !node.isTerminal) {
          const mk = this._selectChildMove(node, node === root);
          pathVisited.add(node.state.key);
          let child = node.children.get(mk);
          if (child === undefined) {
            const fromSq = (mk / 36) | 0;
            const toSq = mk % 36;
            child = new MCTSNode(node.state.makeMove(fromSq, toSq), node.ply + 1);
            node.children.set(mk, child);
          }
          child.virtualLoss += 1;
          path.push(child);
          node = child;
        }

        if (node.isTerminal) {
          this._releaseVirtualLoss(path);
          inFlightPaths.pop();
          this._backupPath(path, node.terminalValue);
          const d = path.length - 1;
          depthSum += d;
          if (d > maxDepth) maxDepth = d;
          terminalLeafHits += 1;
          done += 1;
          continue;
        }

        if (pendingLeafSet.has(node)) {
          continue;
        }

        const legal = allLegalMoves(node.state.board, node.state.player);
        const combined = new Set(gameVisitedKeys);
        for (const k of pathVisited) combined.add(k);
        const term = evaluateTermination(node.state, combined, legal);
        if (term !== null) {
          node.isTerminal = true;
          node.terminalValue = term.valueFor(node.state.player);
          node.termination = term;
          this._releaseVirtualLoss(path);
          inFlightPaths.pop();
          this._backupPath(path, node.terminalValue);
          const d = path.length - 1;
          depthSum += d;
          if (d > maxDepth) maxDepth = d;
          terminalLeafHits += 1;
          done += 1;
          continue;
        }

        const { drawActions, immediate } = scanImmediateMoveOutcomes(node.state, legal, combined);
        const winMoves = winningImmediateMoves(immediate);
        if (winMoves.length > 0) {
          expandWinInOneLeaf(node, legal, immediate, winMoves);
          this._releaseVirtualLoss(path);
          inFlightPaths.pop();
          this._backupPath(path, this.gamma);
          const d = path.length - 1;
          depthSum += d;
          if (d > maxDepth) maxDepth = d;
          terminalLeafHits += 1;
          done += 1;
          continue;
        }

        pendingLeafSet.add(node);
        pendingPaths.push(path);
        pendingReqs.push({ board: node.state.board, player: node.state.player, drawActions });
        pendingLegal.push(legal);
        pendingImm.push(immediate);
      }

      if (pendingReqs.length > 0) {
        const outputs = this.evaluator.evaluateBatch(pendingReqs);
        nnLeafEvals += outputs.length;
        for (let i = 0; i < outputs.length; i++) {
          const path = pendingPaths[i];
          const leaf = path[path.length - 1];
          const legal = pendingLegal[i];
          const imm = pendingImm[i];
          const priors = maskedSoftmaxPriors(outputs[i].logits, legal, leaf.state.player);
          leaf.legalByKey.clear();
          for (const m of legal) leaf.legalByKey.set(moveKey(m.fromSq, m.toSq), m);
          leaf.rawPriors = new Map(priors);
          leaf.priors = new Map(priors);
          leaf.isExpanded = true;
          attachImmediateTerminals(leaf, imm);
          this._backupPath(path, outputs[i].value);
          const d = path.length - 1;
          depthSum += d;
          if (d > maxDepth) maxDepth = d;
          done += 1;
        }
      }

      for (let i = 0; i < inFlightPaths.length; i++) {
        this._releaseVirtualLoss(inFlightPaths[i]);
      }

      remaining -= curBatch;
    }

    const elapsed = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    return {
      simulations: done,
      totalRootVisits: root.visitCount,
      elapsedMs: elapsed,
      simsPerSec: elapsed > 0 ? done / (elapsed / 1000.0) : 0,
      rootValue: root.meanValue(),
      cacheHits: this.evaluator.cache.hits - hitsBefore,
      cacheMisses: this.evaluator.cache.misses - missesBefore,
      nnLeafEvals,
      terminalLeafHits,
      depthSum,
      maxDepth,
    };
  }
}

function advanceTree(root, fromSq, toSq) {
  if (!root) return null;
  const child = root.children.get(moveKey(fromSq, toSq));
  if (child !== undefined) {
    child.isNoisyRoot = false;
    if (child.rawPriors.size > 0) child.priors = new Map(child.rawPriors);
    return child;
  }
  return null;
}

function selectAction(root, temperature = 0.0, gamma = 0.99) {
  const entries = Array.from(root.priors.entries());
  if (!entries.length) throw new Error("Cannot select action from empty priors");

  const visits = entries.map(([mk]) => {
    const ch = root.children.get(mk);
    return ch ? ch.visitCount : 0;
  });
  const totalVisits = visits.reduce((a, b) => a + b, 0);

  if (temperature <= 1e-3) {
    let bestIdx = 0;
    for (let i = 1; i < entries.length; i++) {
      const [mkA, pA] = entries[bestIdx];
      const [mkB, pB] = entries[i];
      const chA = root.children.get(mkA);
      const chB = root.children.get(mkB);
      const nA = chA ? chA.visitCount : 0;
      const nB = chB ? chB.visitCount : 0;
      const qA = chA ? chA.childMeanValueFromParent(gamma) : -Infinity;
      const qB = chB ? chB.childMeanValueFromParent(gamma) : -Infinity;
      if (nB > nA || (nB === nA && (qB > qA || (qB === qA && pB > pA)))) {
        bestIdx = i;
      }
    }
    const bestMk = entries[bestIdx][0];
    return { fromSq: (bestMk / 36) | 0, toSq: bestMk % 36 };
  }

  const weights = totalVisits > 0
    ? visits.map((n) => Math.pow(Math.max(0, n), 1.0 / temperature))
    : entries.map(([, p]) => p);
  const wSum = weights.reduce((a, b) => a + b, 0);
  let r = Math.random() * wSum;
  for (let i = 0; i < entries.length; i++) {
    r -= weights[i];
    if (r <= 0 || i === entries.length - 1) {
      const mk = entries[i][0];
      return { fromSq: (mk / 36) | 0, toSq: mk % 36 };
    }
  }
  const lastMk = entries[entries.length - 1][0];
  return { fromSq: (lastMk / 36) | 0, toSq: lastMk % 36 };
}

function extractPV(node, maxPlies = 5, gamma = 0.99) {
  const pv = [];
  let cur = node;
  for (let p = 0; p < maxPlies; p++) {
    if (!cur.children.size) break;
    let bestMk = -1;
    let bestCh = null;
    for (const [mk, ch] of cur.children.entries()) {
      if (
        bestCh === null ||
        ch.visitCount > bestCh.visitCount ||
        (ch.visitCount === bestCh.visitCount &&
          ch.childMeanValueFromParent(gamma) > bestCh.childMeanValueFromParent(gamma))
      ) {
        bestMk = mk;
        bestCh = ch;
      }
    }
    if (!bestCh || bestCh.visitCount === 0) break;
    pv.push(formatMoveNotation(cur.state.board, (bestMk / 36) | 0, bestMk % 36));
    cur = bestCh;
  }
  return pv;
}

function serializeChildren(node, depth, maxDepth, topK, gamma = 0.99) {
  if (depth >= maxDepth || !node.priors.size) return [];
  let totalChildVisits = 0;
  for (const mk of node.priors.keys()) {
    const ch = node.children.get(mk);
    if (ch) totalChildVisits += ch.visitCount;
  }
  const items = Array.from(node.priors.entries()).sort((a, b) => {
    const chA = node.children.get(a[0]);
    const chB = node.children.get(b[0]);
    const nA = chA ? chA.visitCount : 0;
    const nB = chB ? chB.visitCount : 0;
    if (nB !== nA) return nB - nA;
    const qA = chA ? chA.childMeanValueFromParent(gamma) : -Infinity;
    const qB = chB ? chB.childMeanValueFromParent(gamma) : -Infinity;
    if (qB !== qA) return qB - qA;
    return b[1] - a[1];
  });

  const out = [];
  const limit = Math.min(topK, items.length);
  for (let i = 0; i < limit; i++) {
    const [mk, prior] = items[i];
    const fromSq = (mk / 36) | 0;
    const toSq = mk % 36;
    const ch = node.children.get(mk);
    const visits = ch ? ch.visitCount : 0;
    const qVal = ch ? ch.childMeanValueFromParent(gamma) : 0.0;
    const winProb = 0.5 * (qVal + 1.0);
    const visitShare = totalChildVisits > 0 ? visits / totalChildVisits : 0.0;
    const nota = formatMoveNotation(node.state.board, fromSq, toSq);
    const pv = [nota];
    if (ch) pv.push(...extractPV(ch, 4, gamma));
    const subChildren = ch && ch.visitCount > 0 && depth + 1 < maxDepth
      ? serializeChildren(ch, depth + 1, maxDepth, Math.max(3, topK - 1), gamma)
      : [];
    out.push({
      move_uci: moveUci(fromSq, toSq),
      notation: nota,
      from_sq: fromSq,
      to_sq: toSq,
      from_alg: sqToAlg(fromSq),
      to_alg: sqToAlg(toSq),
      player: node.state.player === WHITE ? "white" : "black",
      visits,
      visit_share: round4(visitShare),
      q_value: round4(qVal),
      win_prob: round4(winProb),
      prior: round4(prior),
      is_terminal: ch ? ch.isTerminal : false,
      termination_label: ch && ch.termination ? ch.termination.label : null,
      pv,
      children: subChildren,
    });
  }
  return out;
}

function serializeMctsTree(root, stats, checkpoint, maxDepth = 3, topK = 6, gamma = 0.99) {
  const rootQ = root.meanValue();
  const rootQWhite = root.state.player === WHITE ? rootQ : -rootQ;
  return {
    fen6: root.state.board.toFen6(root.state.player),
    player_to_move: root.state.player === WHITE ? "white" : "black",
    checkpoint,
    root_visits: root.visitCount,
    root_value: round4(rootQ),
    root_value_white: round4(rootQWhite),
    root_win_prob_white: round4(0.5 * (rootQWhite + 1.0)),
    is_terminal: root.isTerminal,
    termination: root.termination ? root.termination.toDict() : null,
    stats: stats
      ? {
          simulations: stats.simulations,
          elapsed_ms: Math.round(stats.elapsedMs * 10) / 10,
          sims_per_sec: Math.round(stats.simsPerSec * 10) / 10,
          cache_hits: stats.cacheHits,
          cache_misses: stats.cacheMisses,
        }
      : null,
    branches: serializeChildren(root, 0, maxDepth, topK, gamma),
  };
}

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

// ============================================================
// 5. StaticGameSessionManager (matches los_alamos/server/app.py)
// ============================================================

class StaticGameSessionManager {
  constructor() {
    this.humanSide = "white";
    this.checkpointName = "uniform-mcts";
    this.simulations = 100;
    this.cPuct = 1.5;
    this.temperature = 0.0;

    this.checkpoints = [];
    this.evaluators = new Map();
    this.evaluators.set("uniform-mcts", new UniformEvaluator());
    this.loadedNeuralIds = [];
    this.simdEnabled = null;

    this.nodes = new Map();
    this.rootId = "";
    this.currentNodeId = "";
    this.nodeSeq = 0;
    this.mctsRoots = new Map(); // nodeId -> { ckpt, root }
    this.flaggedStates = [];

    this.newGame({});
  }

  initManifest(manifest) {
    this.checkpoints = manifest.checkpoints || [];
    if (manifest.default_checkpoint) {
      this.checkpointName = manifest.default_checkpoint;
    }
    return this.getStatePayload();
  }

  loadModelBuffer(modelId, arrayBuffer) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const runtime = new TransformerRuntime(arrayBuffer);
    const ev = new NeuralEvaluator(runtime, modelId, 25000);
    this.evaluators.set(modelId, ev);
    if (!this.loadedNeuralIds.includes(modelId)) this.loadedNeuralIds.push(modelId);
    this.simdEnabled = runtime.simdEnabled;
    this.checkpointName = modelId;
    // Drop cached MCTS trees for older evaluators when loading this model id
    for (const [nid, entry] of Array.from(this.mctsRoots.entries())) {
      if (entry.ckpt === modelId) this.mctsRoots.delete(nid);
    }
    const loadMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    return {
      model_id: modelId,
      iteration: runtime.iteration,
      simd_enabled: runtime.simdEnabled,
      unpack_ms: Math.round(loadMs * 10) / 10,
      state: this.getStatePayload(),
    };
  }

  _getEvaluator(requested) {
    if (requested !== "uniform-mcts" && this.evaluators.has(requested)) {
      return { effectiveCkpt: requested, evaluator: this.evaluators.get(requested) };
    }
    return { effectiveCkpt: "uniform-mcts", evaluator: this.evaluators.get("uniform-mcts") };
  }

  newGame(opts = {}) {
    if (opts.human_side) this.humanSide = opts.human_side;
    if (opts.checkpoint) this.checkpointName = opts.checkpoint;
    if (opts.simulations) this.simulations = Number(opts.simulations);
    if (opts.c_puct) this.cPuct = Number(opts.c_puct);
    if (opts.temperature !== undefined) this.temperature = Number(opts.temperature);

    const [board, player] = opts.fen6 ? Board.fromFen6(opts.fen6) : [Board.losAlamos(), WHITE];
    const state = new BoardState(board, player);
    const visitedKeys = new Set();
    const term = evaluateTermination(state, visitedKeys);

    this.nodes.clear();
    this.mctsRoots.clear();
    this.nodeSeq = 0;

    const rootNode = {
      id: "n0",
      parentId: null,
      move: null,
      moveUci: null,
      moveLabel: "Start",
      ply: 0,
      state,
      visitedKeys,
      termination: term,
      mctsSnapshot: null,
      nnValueWhite: null,
      onePlyValueWhite: null,
      childrenIds: [],
      byMoveUci: new Map(),
    };
    this.nodes.set("n0", rootNode);
    this.rootId = "n0";
    this.currentNodeId = "n0";
    return this.getStatePayload();
  }

  _createOrReuseChild(parent, fromSq, toSq) {
    const uci = moveUci(fromSq, toSq);
    if (parent.byMoveUci.has(uci)) {
      return this.nodes.get(parent.byMoveUci.get(uci));
    }
    const nextPly = parent.ply + 1;
    const moveNo = ((parent.ply / 2) | 0) + 1;
    const nota = formatMoveNotation(parent.state.board, fromSq, toSq);
    const moveLabel = parent.state.player === WHITE ? `${moveNo}. ${nota}` : `${moveNo}... ${nota}`;

    const nextVisited = new Set(parent.visitedKeys);
    nextVisited.add(parent.state.key);
    const nextState = parent.state.makeMove(fromSq, toSq);
    const term = evaluateTermination(nextState, nextVisited);

    this.nodeSeq += 1;
    const id = `n${this.nodeSeq}`;
    const child = {
      id,
      parentId: parent.id,
      move: { fromSq, toSq },
      moveUci: uci,
      moveLabel,
      ply: nextPly,
      state: nextState,
      visitedKeys: nextVisited,
      termination: term,
      mctsSnapshot: null,
      nnValueWhite: null,
      onePlyValueWhite: null,
      childrenIds: [],
      byMoveUci: new Map(),
    };
    this.nodes.set(id, child);
    parent.childrenIds.push(id);
    parent.byMoveUci.set(uci, id);

    const parentMcts = this.mctsRoots.get(parent.id);
    if (parentMcts) {
      const nextRoot = advanceTree(parentMcts.root, fromSq, toSq);
      if (nextRoot) this.mctsRoots.set(id, { ckpt: parentMcts.ckpt, root: nextRoot });
    }
    return child;
  }

  applyMove(req) {
    const node = this.nodes.get(req.node_id || this.currentNodeId);
    if (!node) throw new Error("Node not found");
    if (node.termination) throw new Error("Position is already terminal");
    const legal = allLegalMoves(node.state.board, node.state.player);
    const ok = legal.some((m) => m.fromSq === req.from_sq && m.toSq === req.to_sq);
    if (!ok) throw new Error(`Illegal move ${moveUci(req.from_sq, req.to_sq)}`);
    const child = this._createOrReuseChild(node, req.from_sq, req.to_sq);
    this.currentNodeId = child.id;
    return this.getStatePayload();
  }

  selectNode(nodeId) {
    if (!this.nodes.has(nodeId)) throw new Error(`Node ${nodeId} not found`);
    this.currentNodeId = nodeId;
    return this.getStatePayload();
  }

  updateSettings(req) {
    if (req.human_side !== undefined) this.humanSide = req.human_side;
    if (req.checkpoint !== undefined) this.checkpointName = req.checkpoint;
    if (req.simulations !== undefined) this.simulations = Number(req.simulations);
    if (req.c_puct !== undefined) this.cPuct = Number(req.c_puct);
    if (req.temperature !== undefined) this.temperature = Number(req.temperature);
    return this.getStatePayload();
  }

  _runMctsOnNode(node, checkpoint, simulations, cPuct, reuseSufficient = false) {
    const { effectiveCkpt, evaluator } = this._getEvaluator(checkpoint);
    const mcts = new BranchingMCTS(evaluator, { cPuct, batchSize: 8 });
    const cached = this.mctsRoots.get(node.id);
    const root = cached && cached.ckpt === effectiveCkpt ? cached.root : mcts.makeRoot(node.state, node.ply);
    let simsToRun = simulations;
    if (reuseSufficient && root.isExpanded && root.hasNnPriors) {
      const existingSims = Math.max(0, root.visitCount - 1);
      simsToRun = Math.max(0, simulations - existingSims);
    }
    const fen = node.state.board.toFen6(node.state.player);
    let stats;
    if (simsToRun > 0 || !root.isExpanded || !root.hasNnPriors) {
      stats = mcts.search(root, node.visitedKeys, simsToRun);
    } else {
      stats = node.mctsSnapshot && node.mctsSnapshot.fen6 === fen ? node.mctsSnapshot.stats : null;
    }
    this.mctsRoots.set(node.id, { ckpt: effectiveCkpt, root });
    const snapshot = serializeMctsTree(root, stats, effectiveCkpt, 3, 6, mcts.gamma);
    node.mctsSnapshot = snapshot;
    return { effectiveCkpt, root, snapshot, gamma: mcts.gamma };
  }

  analyze(req) {
    const node = this.nodes.get(req.node_id || this.currentNodeId);
    if (!node) throw new Error("Node not found");
    if (req.checkpoint !== undefined) this.checkpointName = req.checkpoint;
    if (req.simulations !== undefined) this.simulations = Number(req.simulations);
    if (req.c_puct !== undefined) this.cPuct = Number(req.c_puct);
    this._runMctsOnNode(node, this.checkpointName, this.simulations, this.cPuct, false);
    return this.getStatePayload();
  }

  aiMove(req) {
    const node = this.nodes.get(req.node_id || this.currentNodeId);
    if (!node) throw new Error("Node not found");
    if (node.termination) return this.getStatePayload();
    if (req.checkpoint !== undefined) this.checkpointName = req.checkpoint;
    if (req.simulations !== undefined) this.simulations = Number(req.simulations);
    if (req.c_puct !== undefined) this.cPuct = Number(req.c_puct);
    if (req.temperature !== undefined) this.temperature = Number(req.temperature);

    const { root, snapshot, gamma } = this._runMctsOnNode(node, this.checkpointName, this.simulations, this.cPuct, true);
    if (root.isTerminal) {
      node.termination = root.termination;
      return this.getStatePayload();
    }
    const move = selectAction(root, this.temperature, gamma);
    const child = this._createOrReuseChild(node, move.fromSq, move.toSq);
    child.mctsSnapshot = Object.assign({}, snapshot, { played_move_uci: moveUci(move.fromSq, move.toSq) });
    this.currentNodeId = child.id;
    return this.getStatePayload();
  }

  _activeLineIds(nodeId) {
    const line = [];
    let cur = nodeId;
    while (cur !== null) {
      line.push(cur);
      cur = this.nodes.get(cur).parentId;
    }
    line.reverse();
    return line;
  }

  _computePositionDebug(node, legal) {
    const { effectiveCkpt, evaluator } = this._getEvaluator(this.checkpointName);
    const board = node.state.board;
    const player = node.state.player;
    const playerStr = player === WHITE ? "white" : "black";

    if (node.termination !== null || legal.length === 0) {
      const tv = node.termination ? node.termination.valueFor(player) : 0.0;
      const tvw = player === WHITE ? tv : -tv;
      node.nnValueWhite = tvw;
      node.onePlyValueWhite = tvw;
      return {
        checkpoint: effectiveCkpt,
        player_to_move: playerStr,
        nn_value: round4(tv),
        nn_value_white: round4(tvw),
        one_ply_value: round4(tv),
        one_ply_value_white: round4(tvw),
        inherited_mcts_q: null,
        inherited_mcts_visits: 0,
        mcts_root_q: node.mctsSnapshot ? node.mctsSnapshot.root_value : null,
        mcts_root_visits: node.mctsSnapshot ? node.mctsSnapshot.root_visits : 0,
        ai_pick_uci: null,
        mcts_is_inherited: false,
        q_source: "terminal",
        policy_entropy: 0.0,
        moves: [],
      };
    }

    const { drawActions: rootDraw } = scanImmediateMoveOutcomes(node.state, legal, node.visitedKeys);
    const reqs = [{ board, player, drawActions: rootDraw }];
    const childTermVals = new Map();
    const childReqIdx = new Map();

    for (let i = 0; i < legal.length; i++) {
      const m = legal[i];
      const cState = node.state.makeMove(m.fromSq, m.toSq);
      const cVisited = new Set(node.visitedKeys);
      cVisited.add(node.state.key);
      const cLegal = allLegalMoves(cState.board, cState.player);
      const cTerm = evaluateTermination(cState, cVisited, cLegal);
      if (cTerm !== null) {
        childTermVals.set(i, cTerm.valueFor(player));
      } else {
        const { drawActions: cDraw, immediate: cImm } = scanImmediateMoveOutcomes(cState, cLegal, cVisited);
        if (winningImmediateMoves(cImm).length > 0) {
          childTermVals.set(i, -(0.99 * 0.99));
        } else {
          childReqIdx.set(i, reqs.length);
          reqs.push({ board: cState.board, player: cState.player, drawActions: cDraw });
        }
      }
    }

    const outputs = evaluator.evaluateBatch(reqs);
    const rootOut = outputs[0];
    const priors = maskedSoftmaxPriors(rootOut.logits, legal, player);
    const rootVal = rootOut.value;
    const rootValWhite = player === WHITE ? rootVal : -rootVal;
    node.nnValueWhite = rootValWhite;

    let entropy = 0.0;
    for (const p of priors.values()) entropy -= p * Math.log(Math.max(p, 1e-12));

    const fen = board.toFen6(player);
    let hasExplicitMcts = false;
    let mctsRootQ = null;
    let mctsRootVisits = 0;
    const mctsByUci = new Map();
    if (node.mctsSnapshot && node.mctsSnapshot.fen6 === fen) {
      hasExplicitMcts = true;
      mctsRootQ = node.mctsSnapshot.root_value;
      mctsRootVisits = node.mctsSnapshot.root_visits || 0;
      for (const br of node.mctsSnapshot.branches || []) mctsByUci.set(br.move_uci, br);
    }

    const cachedEntry = this.mctsRoots.get(node.id);
    const cachedRoot =
      cachedEntry && cachedEntry.ckpt === effectiveCkpt && cachedEntry.root.isExpanded
        ? cachedEntry.root
        : null;
    let totalChildVisits = 0;
    if (cachedRoot) {
      for (const m of legal) {
        const ch = cachedRoot.children.get(moveKey(m.fromSq, m.toSq));
        if (ch) totalChildVisits += ch.visitCount;
      }
    }
    const hasInheritedMcts = !hasExplicitMcts && totalChildVisits > 0;
    const hasAnyMcts = hasExplicitMcts || hasInheritedMcts;

    let inhQ = null;
    let inhVisits = 0;
    if (hasInheritedMcts && cachedRoot) {
      inhQ = cachedRoot.meanValue();
      inhVisits = cachedRoot.visitCount;
    }

    const moves = [];
    let onePlyVal = 0.0;
    for (let i = 0; i < legal.length; i++) {
      const m = legal[i];
      const mk = moveKey(m.fromSq, m.toSq);
      const uci = moveUci(m.fromSq, m.toSq);
      const p = priors.get(mk) || 0.0;
      let nnQ;
      let isTermMove;
      if (childTermVals.has(i)) {
        nnQ = childTermVals.get(i);
        isTermMove = true;
      } else {
        nnQ = -0.99 * outputs[childReqIdx.get(i)].value;
        isTermMove = false;
      }
      onePlyVal += p * nnQ;

      let mVisits = null;
      let mShare = null;
      let mQ = null;
      if (cachedRoot && hasAnyMcts) {
        const ch = cachedRoot.children.get(mk);
        mVisits = ch ? ch.visitCount : 0;
        mShare = totalChildVisits > 0 ? mVisits / totalChildVisits : 0.0;
        mQ = ch && mVisits > 0 ? ch.childMeanValueFromParent(0.99) : null;
      } else if (hasExplicitMcts) {
        const minfo = mctsByUci.get(uci);
        mVisits = minfo ? minfo.visits : null;
        mShare = minfo ? minfo.visit_share : null;
        mQ = minfo && minfo.visits > 0 ? minfo.q_value : null;
      }
      const effQ = mQ !== null ? mQ : nnQ;
      moves.push({
        move_uci: uci,
        notation: formatMoveNotation(board, m.fromSq, m.toSq),
        from_sq: m.fromSq,
        to_sq: m.toSq,
        policy_prob: round4(p),
        nn_q_value: round4(nnQ),
        mcts_visits: mVisits,
        mcts_visit_share: mShare !== null ? round4(mShare) : null,
        mcts_q_value: mQ !== null ? round4(mQ) : null,
        effective_q: round4(effQ),
        is_terminal_move: isTermMove,
      });
    }

    const onePlyValWhite = player === WHITE ? onePlyVal : -onePlyVal;
    node.onePlyValueWhite = onePlyValWhite;

    let aiPickUci = null;
    const anyVisitedMove = moves.some((mv) => (mv.mcts_visits || 0) > 0);
    if (hasAnyMcts && anyVisitedMove) {
      moves.sort((a, b) => {
        const na = a.mcts_visits !== null ? a.mcts_visits : -1;
        const nb = b.mcts_visits !== null ? b.mcts_visits : -1;
        if (nb !== na) return nb - na;
        const qa = a.mcts_q_value !== null ? a.mcts_q_value : -Infinity;
        const qb = b.mcts_q_value !== null ? b.mcts_q_value : -Infinity;
        if (qb !== qa) return qb - qa;
        return b.policy_prob - a.policy_prob;
      });
      aiPickUci = moves[0].move_uci;
    } else {
      moves.sort((a, b) => b.policy_prob - a.policy_prob);
    }

    return {
      checkpoint: effectiveCkpt,
      player_to_move: playerStr,
      nn_value: round4(rootVal),
      nn_value_white: round4(rootValWhite),
      one_ply_value: round4(onePlyVal),
      one_ply_value_white: round4(onePlyValWhite),
      inherited_mcts_q: inhQ !== null ? round4(inhQ) : null,
      inherited_mcts_visits: inhVisits,
      mcts_root_q: mctsRootQ,
      mcts_root_visits: mctsRootVisits,
      ai_pick_uci: aiPickUci,
      mcts_is_inherited: hasInheritedMcts,
      q_source: hasExplicitMcts
        ? `MCTS (N=${mctsRootVisits})`
        : hasInheritedMcts
          ? `Inherited MCTS (N=${inhVisits})`
          : "Direct Net Eval (-γV(s'))",
      policy_entropy: round4(entropy),
      moves,
    };
  }

  _buildEvalHistory(activeLineIds) {
    const history = [];
    for (const nid of activeLineIds) {
      const n = this.nodes.get(nid);
      const fen = n.state.board.toFen6(n.state.player);
      const nnRawW = n.termination ? n.termination.valueFor(WHITE) : n.nnValueWhite;
      const onePlyW = n.termination ? n.termination.valueFor(WHITE) : n.onePlyValueWhite;
      let evalW = null;
      let source = "none";
      let visits = null;
      if (n.termination) {
        evalW = n.termination.valueFor(WHITE);
        source = "terminal";
      } else if (n.mctsSnapshot && n.mctsSnapshot.fen6 === fen && n.mctsSnapshot.root_value_white !== null) {
        evalW = n.mctsSnapshot.root_value_white;
        source = "mcts";
        visits = n.mctsSnapshot.root_visits || 0;
      } else {
        const cached = this.mctsRoots.get(n.id);
        if (cached && cached.ckpt === this.checkpointName && cached.root.visitCount >= 2) {
          const mv = cached.root.meanValue();
          evalW = n.state.player === WHITE ? mv : -mv;
          source = "mcts-reuse";
          visits = cached.root.visitCount;
        } else if (n.onePlyValueWhite !== null) {
          evalW = n.onePlyValueWhite;
          source = "1-ply";
        } else if (n.nnValueWhite !== null) {
          evalW = n.nnValueWhite;
          source = "nn";
        }
      }
      history.push({
        node_id: n.id,
        ply: n.ply,
        move_label: n.moveLabel,
        eval_white: evalW !== null ? round4(evalW) : null,
        nn_raw_white: nnRawW !== null ? round4(nnRawW) : null,
        one_ply_white: onePlyW !== null ? round4(onePlyW) : null,
        source,
        visits,
      });
    }
    return history;
  }

  getStatePayload() {
    const node = this.nodes.get(this.currentNodeId);
    const board = node.state.board;
    const player = node.state.player;
    const legal = node.termination ? [] : allLegalMoves(board, player);
    const legalPayload = legal.map((m) => ({
      from_sq: m.fromSq,
      to_sq: m.toSq,
      uci: moveUci(m.fromSq, m.toSq),
      notation: formatMoveNotation(board, m.fromSq, m.toSq),
    }));
    const lastMove = node.move
      ? { from_sq: node.move.fromSq, to_sq: node.move.toSq, uci: moveUci(node.move.fromSq, node.move.toSq) }
      : null;

    const debugEval = this._computePositionDebug(node, legal);
    const activeLineIds = this._activeLineIds(node.id);
    const evalHistory = this._buildEvalHistory(activeLineIds);

    const nodesObj = {};
    for (const [nid, n] of this.nodes.entries()) {
      nodesObj[nid] = {
        id: n.id,
        parent_id: n.parentId,
        move_uci: n.moveUci,
        move_label: n.moveLabel,
        ply: n.ply,
        player_to_move: n.state.player === WHITE ? "white" : "black",
        fen6: n.state.board.toFen6(n.state.player),
        children_ids: n.childrenIds.slice(),
        has_mcts: n.mctsSnapshot !== null,
        root_win_prob_white: n.mctsSnapshot ? n.mctsSnapshot.root_win_prob_white : null,
        termination: n.termination ? n.termination.toDict() : null,
      };
    }

    const { effectiveCkpt } = this._getEvaluator(this.checkpointName);
    return {
      current_node_id: node.id,
      root_id: this.rootId,
      ply: node.ply,
      player_to_move: player === WHITE ? "white" : "black",
      fen6: board.toFen6(player),
      squares: Array.from(board.squares, (v) => PIECE_CHAR_BY_VAL[v]),
      piece_counts: board.pieceCountsBySide(),
      king_in_danger: {
        white: isKingAttacked(board, WHITE),
        black: isKingAttacked(board, BLACK),
      },
      king_sq: {
        white: board.kingSq(WHITE),
        black: board.kingSq(BLACK),
      },
      legal_moves: legalPayload,
      last_move: lastMove,
      termination: node.termination ? node.termination.toDict() : null,
      settings: {
        human_side: this.humanSide,
        checkpoint: this.checkpointName,
        simulations: this.simulations,
        c_puct: this.cPuct,
        temperature: this.temperature,
      },
      mcts: node.mctsSnapshot,
      debug_eval: debugEval,
      eval_history: evalHistory,
      variation_tree: {
        root_id: this.rootId,
        active_line_ids: activeLineIds,
        nodes: nodesObj,
      },
      checkpoints: this.checkpoints,
      flagged_states: this.flaggedStates,
      model_status: {
        loaded_ids: this.loadedNeuralIds.slice(),
        active_evaluator: effectiveCkpt,
        selected_checkpoint: this.checkpointName,
        simd_enabled: this.simdEnabled,
      },
    };
  }
}

// ============================================================
// 6. Web Worker RPC & Node.js Test Export
// ============================================================

const manager = new StaticGameSessionManager();

if (typeof self !== "undefined" && typeof self.postMessage === "function" && typeof module === "undefined") {
  self.onmessage = (evt) => {
    const { id, action, payload } = evt.data || {};
    try {
      let result;
      switch (action) {
        case "init_manifest":
          result = manager.initManifest(payload || {});
          break;
        case "load_model":
          result = manager.loadModelBuffer(payload.model_id, payload.buffer);
          break;
        case "get_state":
          result = manager.getStatePayload();
          break;
        case "new_game":
          result = manager.newGame(payload || {});
          break;
        case "move":
          result = manager.applyMove(payload || {});
          break;
        case "ai_move":
          result = manager.aiMove(payload || {});
          break;
        case "analyze":
          result = manager.analyze(payload || {});
          break;
        case "select_node":
          result = manager.selectNode(payload.node_id);
          break;
        case "settings":
          result = manager.updateSettings(payload || {});
          break;
        default:
          throw new Error(`Unknown worker action: ${action}`);
      }
      self.postMessage({ id, ok: true, result });
    } catch (err) {
      self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
    }
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    WHITE,
    BLACK,
    Board,
    BoardState,
    allLegalMoves,
    evaluateTermination,
    formatMoveNotation,
    scanImmediateMoveOutcomes,
    winningImmediateMoves,
    maskedSoftmaxPriors,
    TransformerRuntime,
    NeuralEvaluator,
    UniformEvaluator,
    BranchingMCTS,
    StaticGameSessionManager,
  };
}
