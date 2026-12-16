import json
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    history_path = Path('models/training_history.json')
    if not history_path.exists():
        print('Training history not found:', history_path)
        return
    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    train = history.get('train_loss', [])
    val = history.get('val_loss', [])
    epochs = range(1, len(train) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train, label='Training loss')
    plt.plot(epochs, val, label='Validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('CTC Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    out_path = Path('models/training_loss.png')
    plt.tight_layout()
    plt.savefig(out_path)
    print(f'Saved loss plot to {out_path}')

if __name__ == '__main__':
    main()
