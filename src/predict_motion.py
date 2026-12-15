"""Run a causal 150-feature READ forecast from SportVU tracking data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

import forecast as f
from dynamics import FEATURE_NAMES, augment
from forecast_tracking import load as load_game


GEOMETRY_FEATURES = 93
TOTAL_FEATURES = GEOMETRY_FEATURES + len(FEATURE_NAMES)


def _frame_at_cutoff(game, cutoff_seconds):
    cutoff = float(cutoff_seconds)
    if not np.isfinite(cutoff):
        raise ValueError("Cutoff seconds must be finite.")
    frame = int(np.searchsorted(game.time, cutoff, side="right") - 1)
    if frame < 0:
        raise ValueError("The cutoff precedes the first tracking frame.")
    current_time = game.time[frame]
    if cutoff - current_time > .09 or not game.live[frame]:
        raise ValueError("There is no live tracking observation within 90 ms before the cutoff.")

    handler = f.recent_owner(game, frame)
    if handler < 0:
        raise ValueError("Tracking cannot establish a ball handler at the cutoff.")
    previous = int(np.searchsorted(game.time, current_time - .5, side="right") - 1)
    if (
        previous < 0 or game.segment[frame] != game.segment[previous]
        or current_time - game.time[previous] > .65
    ):
        raise ValueError("The cutoff requires approximately half a second of uninterrupted tracking history.")

    lineup = game.team[frame]
    offense = lineup == lineup[handler]
    locations = game.pos[frame]
    history = game.pos[previous]
    if offense.sum() != 5 or not (np.isfinite(locations).all() and np.isfinite(history).all()):
        raise ValueError("The cutoff requires two complete five-player lineups.")
    offensive_x = locations[offense, 0]
    handler_x = locations[handler, 0]
    if np.median(offensive_x) > 47:
        offensive_x = 94 - offensive_x
        handler_x = 94 - handler_x
    if np.median(offensive_x) > 42 or handler_x > 55:
        raise ValueError("There is no clear offensive half-court at the cutoff.")
    return frame, previous, handler


def _assemble(game, frame, previous, handler):
    geometry = f.scale_features(
        game.pos[frame], game.pos[previous], game.team[frame], handler,
        game.time[frame] - game.time[previous],
    )
    # The training row schema reserves its last two fields for annotations. The
    # dynamics module does not use these values.
    sample = np.array([[frame, handler, -1, -1]], dtype=int)
    temporal = augment(game, sample)[0]
    features = np.concatenate((geometry, temporal))
    if features.shape != (TOTAL_FEATURES,) or not np.isfinite(features).all():
        raise ValueError(f"Expected {TOTAL_FEATURES} finite features at the cutoff.")
    return features


def features_at_cutoff(game, cutoff_seconds):
    """Return one float32 vector in training feature order at the requested time.

    The cutoff uses the Game.time timeline in seconds since the first raw tracking
    frame. Its most recent valid tracking frame is used, with a maximum gap of
    90 ms. The recorded future is unnecessary.
    """
    return _assemble(game, *_frame_at_cutoff(game, cutoff_seconds))


def _validate_weights(weights):
    if not isinstance(weights, dict):
        raise ValueError("Weights must be a JSON object.")
    if weights.get("labels") is not None and tuple(weights["labels"]) != tuple(f.LABELS):
        raise ValueError("The weights have a different label order from READ.")
    for field in ("mean", "spread"):
        values = np.asarray(weights[field], dtype=float)
        if values.shape != (TOTAL_FEATURES,) or not np.isfinite(values).all():
            raise ValueError(f"Weights need {TOTAL_FEATURES} finite values for {field}.")
        if field == "spread" and np.any(values <= 0):
            raise ValueError("Weights spread values must be positive.")
    width = TOTAL_FEATURES
    for layer in weights["layers"]:
        matrix = np.asarray(layer["weight"], dtype=float)
        bias = np.asarray(layer["bias"], dtype=float)
        if (
            matrix.ndim != 2 or matrix.shape[0] != width or matrix.shape[1] == 0
            or bias.shape != (matrix.shape[1],)
            or not (np.isfinite(matrix).all() and np.isfinite(bias).all())
        ):
            raise ValueError("Weights contain an incompatible or non-finite layer.")
        width = matrix.shape[1]
    if width != len(f.LABELS):
        raise ValueError("Weights must output the five READ action scores.")


def _load_weights(path, early_path):
    raw_weights = path.read_bytes()
    weights = json.loads(raw_weights)
    if early_path is None:
        return weights

    settings = json.loads(early_path.read_bytes())
    if not isinstance(settings, dict) or settings.get("weightsSHA256") != sha256(raw_weights).hexdigest():
        raise ValueError("Early settings weightsSHA256 does not match the supplied weights file.")
    if (not isinstance(weights, dict) or weights.get("features") != "motion"
            or not isinstance(weights.get("mix"), dict) or not isinstance(weights["mix"].get("trees"), list)):
        raise ValueError("Early settings require hybrid-motion weights.")
    alpha = settings.get("alpha")
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
        raise ValueError("Early settings alpha must be a number between 0 and 1.")
    offset = settings.get("offset")
    if (not isinstance(offset, list) or len(offset) != len(f.LABELS)
            or any(type(value) not in (int, float) for value in offset)
            or not np.isfinite(np.asarray(offset, dtype=float)).all()):
        raise ValueError("Early settings offset must contain five finite numbers in READ label order.")

    from early import model_for
    return model_for(settings, weights)


def predict(game, cutoff_seconds, weights):
    """Return a forecast and the exact observed frame and handler."""
    _validate_weights(weights)
    frame, previous, handler = _frame_at_cutoff(game, cutoff_seconds)
    features = _assemble(game, frame, previous, handler)
    from hybrid import infer
    scores = infer(weights, features[None, :])[0]
    if not np.isfinite(scores).all():
        raise ValueError("The model returned non-finite action probabilities.")
    player_id = int(game.ids[frame, handler])
    return {
        "gameId": game.game_id,
        "cutoffSeconds": float(cutoff_seconds),
        "inputEndFrame": frame,
        "inputEndTime": float(game.time[frame]),
        "handler": str(player_id),
        "handlerName": game.players.get(player_id, {}).get("name"),
        "horizonSeconds": f.HORIZON,
        "prediction": f.LABELS[int(np.argmax(scores))],
        "probabilities": dict(zip(f.LABELS, map(float, scores))),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True, help="Raw SportVU game JSON or cached Game NPZ file.")
    parser.add_argument("--cutoff", type=float, required=True, help="Seconds since the first tracking frame.")
    parser.add_argument("--weights", type=Path, required=True, help="150-feature READ weights JSON.")
    parser.add_argument("--early-settings", type=Path, help="Apply an early operating point for the matching hybrid-motion weights.")
    parser.add_argument("--export", type=Path, help="Write an input-only JSON for the browser motion model.")
    args = parser.parse_args(argv)

    try:
        if args.game.suffix.lower() not in (".json", ".npz"):
            raise ValueError("Pass a SportVU .json or .npz tracking file.")
        if args.game.suffix.lower() == ".npz":
            if not args.game.is_file():
                raise FileNotFoundError(args.game)
            game = load_game(args.game, cached=args.game)
        else:
            game = load_game(args.game)
        weights = _load_weights(args.weights, args.early_settings)
        output = predict(game, args.cutoff, weights)
        if args.export:
            snapshot = {key: output[key] for key in ("gameId","cutoffSeconds","inputEndTime","handlerName")}
            snapshot.update(schema="read-motion-v2", features=features_at_cutoff(game, args.cutoff).tolist())
            with args.export.open("x", encoding="utf-8") as stream:
                json.dump(snapshot, stream, separators=(",",":"), allow_nan=False)
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(2, f"Cannot forecast: {error}\n")


if __name__ == "__main__":
    main()
