"""Run in isolated research environment: pip install vizdoom numpy."""
import json
import numpy as np
import vizdoom as vzd

def main():
    game = vzd.DoomGame()
    game.load_config(str(vzd.scenarios_path) + "/basic.cfg")
    game.set_window_visible(False)
    game.init()
    rng = np.random.default_rng(42)
    try:
        for episode in range(10):
            game.new_episode()
            steps = 0
            while not game.is_episode_finished() and steps < 500:
                state = game.get_state()
                if state is None:
                    break
                action = [False] * game.get_available_buttons_size()
                action[int(rng.integers(len(action)))] = True
                game.make_action(action)
                steps += 1
            print(json.dumps({"episode":episode,"steps":steps,"reward":game.get_total_reward(),"policy":"random baseline"}))
    finally:
        game.close()

if __name__ == "__main__":
    main()
