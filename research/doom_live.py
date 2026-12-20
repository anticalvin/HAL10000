"""Stream a real ViZDoom episode using an explicitly supplied HAL checkpoint."""
import base64
import hashlib
import json
import os
import time
import numpy as np
import vizdoom as vzd
from doom_probe import features

def emit(**event):
    print(json.dumps(event), flush=True)

def main():
    path = os.environ["HAL_DOOM_WEIGHTS"]
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with np.load(path, allow_pickle=False) as model:
        w1, w2 = model["w1"], model["w2"]
    game = vzd.DoomGame()
    game.load_config(str(vzd.scenarios_path) + "/basic.cfg")
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.CRCGCB)
    game.init()
    try:
        n = game.get_available_buttons_size()
        if w1.shape != (96, 32) or w2.shape != (32, n+1) or not np.isfinite(w1).all() or not np.isfinite(w2).all():
            raise ValueError("Incompatible HAL checkpoint")
        game.new_episode()
        emit(type="start", model="HAL neural game policy", sha256=digest)
        steps = 0
        while not game.is_episode_finished() and steps < 1500:
            state = game.get_state()
            if state is None:
                break
            frame = np.asarray(state.screen_buffer, dtype=np.uint8)
            rgb = np.moveaxis(frame, 0, -1).copy()
            idx = int(np.argmax(np.tanh(features(state) @ w1) @ w2))
            emit(type="frame", width=rgb.shape[1], height=rgb.shape[0],
                 pixels=base64.b64encode(rgb.tobytes()).decode(), step=steps,
                 reward=float(game.get_total_reward()))
            action = [False]*n
            if idx < n:
                action[idx] = True
            game.make_action(action, 4)
            steps += 1
            time.sleep(0.1)
        emit(type="end", steps=steps, reward=float(game.get_total_reward()),
             reason="death" if game.is_player_dead() else "episode ended" if game.is_episode_finished() else "step limit")
    finally:
        game.close()

if __name__ == "__main__":
    main()
