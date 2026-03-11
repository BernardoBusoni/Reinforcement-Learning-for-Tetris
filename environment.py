import numpy as np

class TetrisEnv:
    def __init__(self, height=20, width=10, seed=None, reward_per_line=1.0):
        self.height = height
        self.width = width
        self.reward_per_line = float(reward_per_line)
        self.rng = np.random.default_rng(seed)

        # Pezzi standard
        shapes = {
            "I": [[0,0,0,0], [1,1,1,1], [0,0,0,0], [0,0,0,0]],
            "O": [[0,1,1,0], [0,1,1,0], [0,0,0,0], [0,0,0,0]],
            "T": [[0,1,0,0], [1,1,1,0], [0,0,0,0], [0,0,0,0]],
            "S": [[0,1,1,0], [1,1,0,0], [0,0,0,0], [0,0,0,0]],
            "Z": [[1,1,0,0], [0,1,1,0], [0,0,0,0], [0,0,0,0]],
            "J": [[1,0,0,0], [1,1,1,0], [0,0,0,0], [0,0,0,0]],
            "L": [[0,0,1,0], [1,1,1,0], [0,0,0,0], [0,0,0,0]],
        }
        self.pieces = {k: np.array(v, dtype=np.int8) for k, v in shapes.items()}
        self.piece_names = list(self.pieces.keys())

        self.reset(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board = np.zeros((self.height, self.width), dtype=np.int8)
        self.score = 0
        self.done = False
        self._spawn_piece()
        return self._get_obs(), {}

    def _spawn_piece(self):
        self.current_name = self.rng.choice(self.piece_names)
        self.current_base_piece = self.pieces[self.current_name].copy()
        self.current_piece = self.current_base_piece.copy()
        self.current_rotation = 0
        self.current_pos = (0, (self.width // 2) - 2)

        if self._check_collision(self.current_piece, self.current_pos):
            self.done = True

    def _check_collision(self, piece, pos, board=None):
        if board is None: board = self.board
        pr, pc = pos
        for r in range(4):
            for c in range(4):
                if piece[r, c] == 0: continue
                br, bc = pr + r, pc + c
                if bc < 0 or bc >= self.width or br >= self.height: return True
                if br >= 0 and board[br, bc] > 0: return True
        return False

    def _lock_and_clear(self):
        pr, pc = self.current_pos
        for r in range(4):
            for c in range(4):
                if self.current_piece[r, c] == 1:
                    if 0 <= pr + r < self.height and 0 <= pc + c < self.width:
                        self.board[pr + r, pc + c] = 1

        lines = 0
        full_rows = np.all(self.board == 1, axis=1)
        if np.any(full_rows):
            lines = np.sum(full_rows)
            self.board = np.vstack((
                np.zeros((lines, self.width), dtype=np.int8),
                self.board[~full_rows]
            ))

        self._spawn_piece()
        return lines * self.reward_per_line

    def _get_drop_height(self, board, piece, x):
        # Serve per capire a che altezza si fermerebbe un pezzo se lo lasciassimo cadere in quella colonna
        if self._check_collision(piece, (0, x), board): return None
        y = 0
        while not self._check_collision(piece, (y + 1, x), board):
            y += 1
        return y

    def _get_obs(self):
        display = self.board.copy()
        pr, pc = self.current_pos
        for r in range(4):
            for c in range(4):
                if self.current_piece[r, c] == 1:
                    if 0 <= pr + r < self.height and 0 <= pc + c < self.width:
                        display[pr + r, pc + c] = 2
        return display

    # ------------------------------------------------------------------
    # METODI PER L'AI (MACRO-ACTIONS)
    # ------------------------------------------------------------------
    
    def execute_placement(self, rot, x):
        if self.done: return self._get_obs(), 0, True, {}

        piece = np.rot90(self.current_base_piece, -rot)
        y = self._get_drop_height(self.board, piece, x)

        if y is None:
            self.done = True
            return self._get_obs(), 0, True, {"invalid": True}

        self.current_piece = piece
        self.current_rotation = rot
        self.current_pos = (y, x)

        reward = self._lock_and_clear()
        return self._get_obs(), reward, self.done, {"lines": int(reward)}

    def get_valid_placements(self, board_fixed, piece):
        placements = []
        for rot_id in range(4):
            rot_piece = np.rot90(piece, -rot_id)
            cols = np.where(rot_piece == 1)[1]
            if cols.size == 0: continue 
            min_x, max_x = -int(cols.min()), self.width - 1 - int(cols.max())

            for x in range(min_x, max_x + 1):
                y = self._get_drop_height(board_fixed, rot_piece, x)
                if y is not None:
                    placements.append({
                        "rot": rot_id, "x": x, "y": y,
                        "piece": rot_piece,
                        "action_id": rot_id * self.width + x
                    })
        return placements
        
    def get_current_piece_id(self):
        return self.piece_names.index(self.current_name)

    def get_piece_by_id(self, pid):
        return self.pieces[self.piece_names[pid]]

    def simulate_board_after_placement(self, board, piece, pos):
        new_board = board.copy()
        pr, pc = pos
        for r in range(4):
             for c in range(4):
                 if piece[r, c] == 1 and 0 <= pr + r < self.height:
                     new_board[pr + r, pc + c] = 1
        return new_board

    # ------------------------------------------------------------------
    # METODI PER L'UMANO (MICRO-ACTIONS)
    # ------------------------------------------------------------------

    def _try_move(self, dy, dx):
        y, x = self.current_pos
        new_pos = (y + dy, x + dx)
        if not self._check_collision(self.current_piece, new_pos):
            self.current_pos = new_pos
            return True
        return False

    def _try_rotate(self):
        new_rot = (self.current_rotation + 1) % 4
        new_piece = np.rot90(self.current_base_piece, -new_rot)
        if not self._check_collision(new_piece, self.current_pos):
            self.current_piece = new_piece
            self.current_rotation = new_rot
            return True
        return False

    def human_move(self, dx):
        if not self.done:
            self._try_move(0, dx)

    def human_rotate(self):
        if not self.done:
            self._try_rotate()

    def human_down(self):
        if self.done: return True
        
        if self._try_move(1, 0):
            return False
        else:
            # Non può scendere, bloccare il pezzo
            self._lock_and_clear()
            return True

    def human_hard_drop(self):
        if self.done: return
        # Continua a scendere finché human_down non ritorna True (bloccato)
        while not self.human_down():
            pass
    
    def render(self, cell_size=20):
        # Restituisce un'immagine RGB della board per il video
        obs = self._get_obs()
        
        colors = np.array([
            [0, 0, 0],       # 0: Sfondo (Nero)
            [150, 150, 150], # 1: Blocchi Fissi (Grigio)
            [220, 50, 50]    # 2: Pezzo Corrente (Rosso)
        ], dtype=np.uint8)
        
        img = colors[obs]
        
        img_resized = img.repeat(cell_size, axis=0).repeat(cell_size, axis=1)
        
        return img_resized