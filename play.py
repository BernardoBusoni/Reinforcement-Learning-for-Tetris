import pygame
import numpy as np
from src.environment import TetrisEnv

# Configurazione Grafica
CELL_SIZE = 30
COLS = 10
ROWS = 20
FPS = 60
DROP_SPEED = 600  # Millisecondi per la gravità automatica

# Colori (R, G, B)
COLORS = [
    (0, 0, 0),       # 0: Sfondo
    (128, 128, 128), # 1: Blocchi fissi (Grigio)
    (255, 0, 0)      # 2: Pezzo corrente (Rosso)
]

def main():
    pygame.init()
    screen = pygame.display.set_mode((COLS * CELL_SIZE, ROWS * CELL_SIZE))
    pygame.display.set_caption("Tetris Human Play")
    clock = pygame.time.Clock()
    
    # Inizializza Ambiente
    env = TetrisEnv()
    env.reset()

    # Timer per la gravità
    DROP_EVENT = pygame.USEREVENT + 1
    pygame.time.set_timer(DROP_EVENT, DROP_SPEED)

    running = True
    while running:
        # 1. Gestione Eventi (Input)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            elif event.type == DROP_EVENT:
                if not env.done:
                    env.human_down()

            elif event.type == pygame.KEYDOWN:
                if env.done:
                    # Riavvia con SPAZIO se game over
                    if event.key == pygame.K_SPACE:
                        env.reset()
                else:
                    if event.key == pygame.K_LEFT:
                        env.human_move(-1)
                    elif event.key == pygame.K_RIGHT:
                        env.human_move(1)
                    elif event.key == pygame.K_UP:
                        env.human_rotate()
                    elif event.key == pygame.K_DOWN:
                        env.human_down()
                    elif event.key == pygame.K_SPACE:
                        env.human_hard_drop()

        # 2. Rendering
        screen.fill(COLORS[0])
        
        # Ottieni stato visivo
        display_board = env._get_obs() 

        for r in range(ROWS):
            for c in range(COLS):
                val = display_board[r, c]
                if val > 0:
                    color = COLORS[val] if val < len(COLORS) else (255, 255, 255)
                    rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE - 1, CELL_SIZE - 1)
                    pygame.draw.rect(screen, color, rect)

        # Game Over Overlay
        if env.done:
            font = pygame.font.SysFont('Arial', 30)
            text = font.render("GAME OVER", True, (255, 255, 255))
            screen.blit(text, (COLS*CELL_SIZE//2 - 80, ROWS*CELL_SIZE//2 - 20))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()