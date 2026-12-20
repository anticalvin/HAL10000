"""HAL game-policy training: isolated ViZDoom benchmark, not language-model training."""
import json
from pathlib import Path
import numpy as np
import vizdoom as vzd

def features(state):
    frame = np.asarray(state.screen_buffer, dtype=np.float32)
    if frame.ndim == 3:
        frame = frame.mean(axis=0)
    h, w = frame.shape
    return np.array([frame[y*h//8:(y+1)*h//8, x*w//12:(x+1)*w//12].mean()/255
                     for y in range(8) for x in range(12)], dtype=np.float32)

def episode(game, seed, weights=None):
    game.set_seed(seed)
    game.new_episode()
    rng = np.random.default_rng(seed)
    steps = 0
    while not game.is_episode_finished() and steps < 150:
        state = game.get_state()
        if state is None:
            break
        n = game.get_available_buttons_size()
        idx = int(rng.integers(n+1)) if weights is None else int(np.argmax(np.tanh(features(state) @ weights[0]) @ weights[1]))
        action = [False] * n
        if idx < n:
            action[idx] = True
        game.make_action(action, 4)
        steps += 1
    return float(game.get_total_reward())

def main():
    game = vzd.DoomGame()
    game.load_config(str(vzd.scenarios_path) + "/basic.cfg")
    game.set_window_visible(False)
    game.init()
    rng = np.random.default_rng(42)
    train = [101, 102, 103, 104]
    holdout = list(range(901, 921))
    try:
        n = game.get_available_buttons_size()+1
        weights = [rng.normal(0, .1, (96, 32)).astype(np.float32),
                   rng.normal(0, .1, (32, n)).astype(np.float32)]
        def score(candidate):
            return np.mean([episode(game, s, candidate) for s in train])
        initial = [w.copy() for w in weights]
        best = score(weights)
        for trial in range(48):
            candidate = [w + rng.normal(0, .08, w.shape).astype(np.float32) for w in weights]
            reward = score(candidate)
            if reward > best:
                weights, best = candidate, reward
        out = Path("doom-policy")
        out.mkdir(exist_ok=True)
        np.savez_compressed(out/"candidate.npz", w1=weights[0], w2=weights[1])
        # Reload the actual serialized model before independent evaluation.
        with np.load(out/"candidate.npz", allow_pickle=False) as saved:
            weights = [saved["w1"], saved["w2"]]
        rows = []
        for seed in holdout:
            row = {"seed":seed,"random_reward":episode(game,seed),
                   "initial_reward":episode(game,seed,initial),
                   "trained_reward":episode(game,seed,weights)}
            rows.append(row)
            print(json.dumps(row))
        means = {k:float(np.mean([r[k] for r in rows])) for k in ("random_reward","initial_reward","trained_reward")}
        passed = means["trained_reward"] > max(means["random_reward"],means["initial_reward"])
        (out/"report.json").write_text(json.dumps({"means":means,"holdout":rows,"training_seeds":train,"gate_passed":passed,"promotion":"experimental; manual review required"},indent=2))
    finally:
        game.close()

if __name__ == "__main__":
    main()
