import numpy as np

def get_column_heights(board):
    # Calcola l'altezza di ogni colonna
    mask = board > 0
    first_block_idx = np.argmax(mask, axis=0)
    has_blocks = np.any(mask, axis=0)

    heights = np.zeros(board.shape[1], dtype=np.int32)
    heights[has_blocks] = board.shape[0] - first_block_idx[has_blocks]
    return heights

def get_max_height(board):
    # Restituisce l'altezza massima della board
    h = get_column_heights(board)
    return np.max(h) if h.size > 0 else 0

def count_holes(board):
    # Conta i buchi nella board (spazi vuoti sotto blocchi pieni)
    cumulative = np.cumsum(board > 0, axis=0)
    holes_mask = (cumulative > 0) & (board == 0)
    return np.sum(holes_mask)

def calculate_bumpiness(heights):
    # Calcola la 'bumpiness' (differenza di altezza tra colonne adiacenti)
    return np.sum(np.abs(np.diff(heights)))

def get_shaped_reward(old_board, new_board, lines_cleared, done, weights):
    # Calcola la reward basata sulla differenza tra stato precedente e attuale (ad eccezione della altezza)
    # Vecchia board
    old_h = get_column_heights(old_board)
    old_holes = count_holes(old_board)
    old_max_h = np.max(old_h) if len(old_h) > 0 else 0
    old_bump = calculate_bumpiness(old_h)

    # Nuova board
    new_h = get_column_heights(new_board)
    new_holes = count_holes(new_board)
    new_max_h = np.max(new_h) if len(new_h) > 0 else 0
    new_bump = calculate_bumpiness(new_h)

    # Reward linee
    reward = weights["lines"][min(lines_cleared, 4)]

    # Penalità per buchi, altezza, bumpiness
    reward -= weights["holes"] * (new_holes - old_holes)
    reward -= weights["height"] * (new_max_h) # - old_max_h
    reward -= weights["bumpiness"] * (new_bump - old_bump)

    # Penalità morte
    if done and lines_cleared == 0:
        reward -= weights["death"]

    return float(reward)