import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import imageio

def set_seed(seed=42):
    # Seed per riproducibilità
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    # Selezione device (CPU o CUDA)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def plot_final_comparison(all_results, save_path):
    # Genera e salva il grafico comparativo delle performance
    plt.figure(figsize=(12, 8))
    for label, history in all_results.items():
        cumulative_lines = np.cumsum(history)
        plt.plot(cumulative_lines, label=label, linewidth=1.5)

    plt.title("Confronto Performance: Linee Totali Cancellate (Cumulativo)")
    plt.xlabel("Episodi")
    plt.ylabel("Linee Totali Accumulate")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, "comparison_cumulative.png"))
    plt.close()

def save_checkpoint_video(env, policy_net, device, filename):
    # Gioca una partita completa usando la policy corrente e salva il video
    from src.agent import select_action
    
    frames = []
    state_np, _ = env.reset()
    done = False
    
    # Esegue una partita completa
    while not done:
        # Rendering del frame corrente (RGB)
        frame = env.render(cell_size=20) 
        frames.append(frame)

        current_piece = env.get_piece_by_id(env.get_current_piece_id())
        placements = env.get_valid_placements(state_np, current_piece)
        
        if not placements:
            break
            
        action = select_action(env, policy_net, placements, 0.0, device)
        
        if action is None:
            break
            
        state_np, _, done, _ = env.execute_placement(action["rot"], action["x"])

    # Aggiungiamo l'ultimo frame (game over)
    frames.append(env.render(cell_size=20))
    
    # Salvataggio video MP4
    try:
        imageio.mimsave(filename, frames, fps=5)
        print(f"--> Video salvato correttamente: {filename}")
    except Exception as e:
        print(f"Errore salvataggio video: {e}")